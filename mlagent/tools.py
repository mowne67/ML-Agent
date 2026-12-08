"""The fixed toolset the worker exposes: profile, build, train, evaluate, explain, package.

Nothing here takes free-form code. Every entry point takes typed arguments and
returns plain data, which is what makes the evidence trustworthy.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .planner import ExperimentPlan

LEAKAGE_THRESHOLD = 0.999
LEAKAGE_SCAN_ROWS = 20_000
MAX_CATEGORIES_IN_SCHEMA = 50


# --------------------------------------------------------------------------- load


def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def infer_task(y: pd.Series) -> str:
    if is_bool_dtype(y) or not is_numeric_dtype(y):
        return "classification"
    nunique = y.nunique(dropna=True)
    integral = np.allclose(y.dropna() % 1, 0)
    return "classification" if integral and nunique <= 20 else "regression"


def default_metric(task: str, y: pd.Series) -> str:
    if task == "regression":
        return "neg_root_mean_squared_error"
    return "roc_auc" if y.nunique(dropna=True) == 2 else "accuracy"


# ------------------------------------------------------------------------ profile


def check_target(df: pd.DataFrame, target: str) -> None:
    if target not in df.columns:
        raise ValueError(f"target column {target!r} not in data (columns: {list(df.columns)})")
    if df[target].isna().any():
        raise ValueError(f"target column {target!r} has {int(df[target].isna().sum())} missing values")


def split_holdout(df: pd.DataFrame, target: str, frac: float, seed: int = 0):
    """Set rows aside before anything looks at the data. Returns (dev, holdout or None).

    Profiling, the leakage scan, the planner and the search all see only `dev`, so the
    holdout score is the one number nothing in the run was tuned against.
    """
    check_target(df, target)
    if not frac:
        return df, None
    stratify = df[target] if infer_task(df[target]) == "classification" else None
    dev, hold = train_test_split(df, test_size=frac, random_state=seed, stratify=stratify)
    return dev, hold


def score_holdout(pipe, X, y, hold: pd.DataFrame, target: str, metric: str) -> float:
    """Fit on the dev rows, score once on the holdout. Raw scorer value (higher is better)."""
    fitted = clone(pipe).fit(X, y)
    return float(get_scorer(metric)(fitted, hold.drop(columns=[target]), hold[target]))


def profile(df: pd.DataFrame, target: str, seed: int = 0) -> dict:
    """Schema, missingness, cardinality, imbalance and leakage candidates."""
    check_target(df, target)
    y = df[target]
    X = df.drop(columns=[target])

    task = infer_task(y)
    columns = {
        c: {
            "dtype": "numeric" if is_numeric_dtype(X[c]) and not is_bool_dtype(X[c]) else "categorical",
            "missing_frac": round(float(X[c].isna().mean()), 4),
            "n_unique": int(X[c].nunique(dropna=True)),
        }
        for c in X.columns
    }

    identifiers = [c for c in X.columns if _is_identifier(X[c], columns[c], len(df))]
    constants = [c for c, i in columns.items() if i["n_unique"] <= 1]
    leakage = _leakage_scan(X, y, task, columns, skip=set(identifiers) | set(constants), seed=seed)

    prof = {
        "target": target,
        "task": task,
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "columns": columns,
        "identifiers": identifiers,
        "constants": constants,
        "leakage_candidates": leakage,
        "excluded": sorted(set(identifiers) | set(constants) | set(leakage)),
    }
    if task == "classification":
        counts = y.value_counts(dropna=False)
        prof["classes"] = [_jsonable(v) for v in counts.index.tolist()]
        prof["class_balance"] = {str(_jsonable(k)): int(v) for k, v in counts.items()}
        prof["imbalance_ratio"] = round(float(counts.max() / max(counts.min(), 1)), 2)
    else:
        prof["target_stats"] = {
            "mean": float(y.mean()), "std": float(y.std()),
            "min": float(y.min()), "max": float(y.max()),
        }
    return prof


def _is_identifier(series: pd.Series, info: dict, n_rows: int) -> bool:
    """One distinct value per row, and not merely a continuous measurement.

    A float column with all-distinct values is a normal continuous feature; only
    discrete columns that never repeat are actually row identifiers.
    """
    if n_rows <= 1 or info["n_unique"] != n_rows:
        return False
    if info["dtype"] != "numeric":
        return True
    values = series.dropna()
    return bool(len(values) and np.all(np.mod(values, 1) == 0))


def _leakage_scan(X, y, task, columns, skip, seed) -> dict[str, float]:
    """Flag columns that predict the target almost perfectly on their own.

    ponytail: one shallow tree per column, O(n_cols) fits. Rows are subsampled
    above LEAKAGE_SCAN_ROWS. If a dataset is wide enough for this to hurt,
    sample the columns too.
    """
    if len(X) > LEAKAGE_SCAN_ROWS:
        idx = X.sample(LEAKAGE_SCAN_ROWS, random_state=seed).index
        X, y = X.loc[idx], y.loc[idx]

    scoring = "r2" if task == "regression" else ("roc_auc" if y.nunique() == 2 else "accuracy")
    cv = _cv(task, folds=3, seed=seed)
    flagged: dict[str, float] = {}

    for c in X.columns:
        if c in skip:
            continue
        est = (
            DecisionTreeRegressor(max_depth=3, random_state=seed)
            if task == "regression"
            else DecisionTreeClassifier(max_depth=3, random_state=seed)
        )
        steps = [("impute", SimpleImputer(strategy="median"))] if columns[c]["dtype"] == "numeric" else [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
        pipe = Pipeline(steps + [("model", est)])
        try:
            score = float(np.mean(cross_val_score(pipe, X[[c]], y, cv=cv, scoring=scoring)))
        except Exception:
            continue  # a column the detector cannot handle is not evidence of a leak
        if np.isfinite(score) and score >= LEAKAGE_THRESHOLD:
            flagged[c] = round(score, 4)
    return flagged


def _cv(task: str, folds: int, seed: int):
    cls = StratifiedKFold if task == "classification" else KFold
    return cls(n_splits=folds, shuffle=True, random_state=seed)


# -------------------------------------------------------------------------- build


def build(plan: ExperimentPlan, prof: dict, seed: int = 0) -> Pipeline:
    """A reproducible sklearn pipeline. Preprocessing lives inside it on purpose:
    that is what makes it fit per CV fold, so fit-before-split leakage is structurally
    impossible rather than something the gate has to catch."""
    drop = set(plan.drop_columns)
    numeric = [c for c, i in prof["columns"].items() if i["dtype"] == "numeric" and c not in drop]
    categorical = [c for c, i in prof["columns"].items() if i["dtype"] == "categorical" and c not in drop]

    num_steps = [("impute", SimpleImputer(strategy=plan.impute_numeric))]
    if plan.scale == "standard":
        num_steps.append(("scale", StandardScaler()))

    encoder = (
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if plan.encode_categorical == "onehot"
        else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    )
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")), ("encode", encoder)]

    pre = ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", Pipeline(cat_steps), categorical)],
        remainder="drop",
    )
    return Pipeline([("pre", pre), ("model", _estimator(plan, prof["task"], seed))])


def _estimator(plan: ExperimentPlan, task: str, seed: int):
    hp = dict(plan.hyperparams)
    classify = task == "classification"

    if plan.model == "hist_gbdt":
        cls = HistGradientBoostingClassifier if classify else HistGradientBoostingRegressor
        return cls(random_state=seed, **_ints(hp, "max_depth", "max_iter", "min_samples_leaf"))
    if plan.model == "rf":
        cls = RandomForestClassifier if classify else RandomForestRegressor
        return cls(random_state=seed, n_jobs=-1, **_ints(hp, "n_estimators", "max_depth", "min_samples_leaf"))
    if plan.model == "logreg":
        return LogisticRegression(random_state=seed, **_ints(hp, "max_iter"))
    if plan.model == "ridge":
        return RidgeClassifier(random_state=seed, **hp) if classify else Ridge(random_state=seed, **hp)
    if plan.model == "linear_svc":
        cls = LinearSVC if classify else LinearSVR
        return cls(random_state=seed, **_ints(hp, "max_iter"))
    raise ValueError(f"unknown model {plan.model!r}")  # unreachable: the plan type is a closed enum


def _ints(hp: dict, *keys: str) -> dict:
    return {k: (int(v) if k in keys else v) for k, v in hp.items()}


# ----------------------------------------------------------------- train/evaluate


def train(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Fit on all available data. Only the winner earns this; candidates are
    measured by cross-validation, never by a fit they also get scored on."""
    return clone(pipe).fit(X, y)


def evaluate(pipe, X, y, task, metric, seed=0, folds=5) -> dict:
    """The fixed validation protocol. Same splits, same seed, same metric for
    every candidate in a run, so the leaderboard compares like with like."""
    out = cross_validate(
        pipe, X, y,
        cv=_cv(task, folds, seed),
        scoring=metric,
        return_estimator=True,
        error_score="raise",
    )
    fold_model = out["estimator"][0]
    sample = X.iloc[: min(1000, len(X))]

    start = time.perf_counter()
    fold_model.predict(sample)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return {
        "score": float(np.mean(out["test_score"])),
        "score_std": float(np.std(out["test_score"])),
        "fold_scores": [round(float(s), 6) for s in out["test_score"]],
        "fit_time_s": round(float(np.mean(out["fit_time"])), 3),
        "predict_ms_per_1k_rows": round(elapsed_ms / len(sample) * 1000, 3),
        "n_features_out": int(len(fold_model[:-1].get_feature_names_out())),
    }


def explain(pipe, X, y, task, metric, seed=0, top=15) -> list[dict]:
    """Permutation importance over the raw input columns, on a held-out split.

    ponytail: n_repeats=5 over every column. Cap the column set if this ever
    dominates run time on a wide dataset.
    """
    stratify = y if task == "classification" else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=stratify)
    fitted = clone(pipe).fit(X_tr, y_tr)
    result = permutation_importance(
        fitted, X_te, y_te, scoring=metric, n_repeats=5, random_state=seed, n_jobs=1
    )
    ranked = sorted(
        (
            {"column": c, "importance": round(float(m), 6), "std": round(float(s), 6)}
            for c, m, s in zip(X.columns, result.importances_mean, result.importances_std)
        ),
        key=lambda r: -r["importance"],
    )
    return ranked[:top]


# ------------------------------------------------------------------------ package


def make_schema(df: pd.DataFrame, prof: dict, metric: str) -> dict:
    """The inference contract. Written once at package time, enforced at predict time."""
    columns = []
    for name, info in prof["columns"].items():
        series = df[name]
        entry = {
            "name": name,
            "dtype": info["dtype"],
            "nullable": bool(info["missing_frac"] > 0),
            "used": name not in prof["excluded"],
        }
        if info["dtype"] == "numeric":
            entry["min"] = _jsonable(series.min())
            entry["max"] = _jsonable(series.max())
        elif info["n_unique"] <= MAX_CATEGORIES_IN_SCHEMA:
            entry["categories"] = sorted(_jsonable(v) for v in series.dropna().unique())
        columns.append(entry)

    return {
        "target": prof["target"],
        "task": prof["task"],
        "metric": metric,
        "columns": columns,
        "classes": prof.get("classes"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def package(fitted: Pipeline, schema: dict, run: dict, leaderboard: list[dict], out_dir: Path) -> dict:
    """Model, preprocessing, schema and environment lock in one versioned directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, out_dir / "predictor.joblib")
    (out_dir / "schema.json").write_text(json.dumps(schema, indent=2))
    (out_dir / "run.json").write_text(json.dumps(run, indent=2, default=_jsonable))
    pd.DataFrame(leaderboard).to_csv(out_dir / "leaderboard.csv", index=False)
    (out_dir / "requirements.lock").write_text(_env_lock())
    return {name: str(out_dir / name) for name in
            ("predictor.joblib", "schema.json", "run.json", "leaderboard.csv", "requirements.lock")}


def load_predictor(run_dir: str | Path):
    """ponytail: joblib is pickle, so this only ever loads artifacts this tool wrote.
    Before any endpoint accepts an uploaded predictor, this needs a signature check.
    """
    return joblib.load(Path(run_dir) / "predictor.joblib")


def _env_lock() -> str:
    packages = sorted(
        f"{d.metadata['Name']}=={d.version}"
        for d in distributions()
        if d.metadata.get("Name")
    )
    return "\n".join([f"# python {platform.python_version()} on {platform.platform()}", *packages]) + "\n"


# --------------------------------------------------------------- prediction boundary


def validate_X(df: pd.DataFrame, schema: dict) -> list[str]:
    """Validate an inference frame against the contract.

    Raises ValueError on anything that makes the prediction meaningless (missing
    columns, unknown columns, uncoercible types). Returns warnings for things that
    are merely suspicious (out-of-range values, unseen categories), because real
    traffic drifts and refusing to score it is worse than flagging it.
    """
    errors: list[str] = []
    warnings: list[str] = []
    expected = {c["name"]: c for c in schema["columns"]}

    missing = sorted(set(expected) - set(df.columns))
    if missing:
        errors.append(f"missing columns: {missing}")
    unknown = sorted(set(df.columns) - set(expected) - {schema["target"]})
    if unknown:
        errors.append(f"unknown columns: {unknown}")

    for name, spec in expected.items():
        if name not in df.columns:
            continue
        series = df[name]
        if spec["dtype"] == "numeric" and not is_numeric_dtype(series):
            coerced = pd.to_numeric(series, errors="coerce")
            bad = int((coerced.isna() & series.notna()).sum())
            if bad:
                errors.append(f"column {name!r} expects numeric, {bad} value(s) are not numeric")
        if not spec["nullable"] and series.isna().any():
            warnings.append(f"column {name!r} has missing values but never did in training")
        if spec["dtype"] == "numeric" and is_numeric_dtype(series):
            out_of_range = int(((series < spec["min"]) | (series > spec["max"])).sum())
            if out_of_range:
                warnings.append(
                    f"column {name!r}: {out_of_range} value(s) outside the training range "
                    f"[{spec['min']}, {spec['max']}]"
                )
        if "categories" in spec:
            unseen = sorted({_jsonable(v) for v in series.dropna().unique()} - set(spec["categories"]))
            if unseen:
                warnings.append(f"column {name!r}: categories unseen in training: {unseen[:10]}")

    if errors:
        raise ValueError("; ".join(errors))
    return warnings


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.ndarray, pd.Series)):
        return value.tolist()
    return value
