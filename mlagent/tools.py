"""The fixed toolset the worker exposes: profile, build, train, evaluate, explain, package.

Nothing here takes free-form code. Every entry point takes typed arguments and
returns plain data, which is what makes the evidence trustworthy.
"""

from __future__ import annotations

import csv
import json
import platform
import time
from datetime import date, datetime, timezone
from importlib.metadata import distributions
from itertools import islice
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_float_dtype, is_numeric_dtype
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, f1_score, get_scorer, jaccard_score, log_loss,
                             precision_score, recall_score)
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.metaestimators import available_if

from .planner import MAX_ONEHOT_CARDINALITY, ExperimentPlan, text_inputs
from .text import Encoder, ReadRow, TextVectors, strings, unspaced, vectorizer

LEAKAGE_THRESHOLD = 0.999
LEAKAGE_SCAN_ROWS = 20_000
MAX_CATEGORIES_IN_SCHEMA = 50


# --------------------------------------------------------------------------- load


def load_data(path: str | Path, numbers=lambda name: True) -> pd.DataFrame:
    """`numbers` says which columns may be read as numbers when only blank cells kept them text."""
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return _blanks(pd.read_excel(path) if path.suffix.lower() == ".xlsx" else _load_csv(path), numbers)


def _blanks(frame: pd.DataFrame, numbers) -> pd.DataFrame:
    """One cell with a space in it turns a whole column of numbers into text. Such cells are missing
    values. `attrs` keeps how many each column had, so the app can say so."""
    found = {}
    for name in frame.select_dtypes(exclude=["number", "bool", "datetime", "datetimetz"]):
        if not numbers(name):
            continue
        text = frame[name].dropna().astype(str).str.strip()
        blank = text == ""
        if not blank.any() or blank.all():
            continue
        values = pd.to_numeric(text[~blank], errors="coerce")
        if values.notna().all():
            frame[name] = values.astype(float).reindex(frame.index)
            found[str(name)] = int(blank.sum())
    if found:
        frame.attrs["blanks"] = found
    return frame


def number_share(series: pd.Series) -> float:
    """How much of a text column reads as numbers, blank cells aside."""
    text = series.dropna().astype(str).str.strip()
    text = text[text != ""]
    return float(pd.to_numeric(text, errors="coerce").notna().mean()) if len(text) else 0.0


def reads_numbers(schema: dict):
    """For `load_data`: a model that learned a column as text gets it as text."""
    text = {c["name"] for c in schema["columns"] if c["dtype"] != "numeric"}
    return lambda name: name not in text


def _load_csv(path: Path) -> pd.DataFrame:
    """A CSV as spreadsheets and databases really write it. A plain UTF-8 file with commas is
    read exactly as pandas reads it, because saved runs recognise their data by its contents."""
    if path.suffix.lower() not in {".csv", ".tsv", ".txt"}:   # compressed, for one
        return pd.read_csv(path)
    with path.open("rb") as stream:
        wide = stream.read(2) in (b"\xff\xfe", b"\xfe\xff")
    sep = _separator(path, "utf-16" if wide else "utf-8-sig")
    try:
        frame = pd.read_csv(path, sep=sep, encoding="utf-16" if wide else None)
    except UnicodeDecodeError:
        # ponytail: anything else is taken as Western European Windows text. Other alphabets come out
        # as wrong letters, the same ones each time. Ask for the encoding if people bring such files.
        frame = pd.read_csv(path, sep=sep, encoding="cp1252", encoding_errors="replace")
    if sep != ",":
        # The comma is free to mark decimals here, as in 1.234,50.
        for name in frame.select_dtypes(exclude=["number", "bool"]):
            text = frame[name].dropna().astype(str).str.strip()
            if text.str.contains(",").any() and text.str.fullmatch(r"[+-]?(\d+|\d{1,3}(\.\d{3})+)(,\d+)?").all():
                plain = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
                frame[name] = plain.astype(float).reindex(frame.index)
    return frame


def _separator(path: Path, encoding: str) -> str:
    """The first of , ; tab and | that splits the opening rows into equally many fields. A comma otherwise."""
    for sep in ",;\t|":
        try:
            with path.open(encoding=encoding, errors="replace", newline="") as stream:
                widths = {len(row) for row in islice(csv.reader(stream, delimiter=sep), 20) if row}
        except (csv.Error, UnicodeError):   # an unclosed quote, for one
            continue
        if len(widths) == 1 and widths.pop() > 1:
            return sep
    return ","


def infer_task(y: pd.Series) -> str:
    if is_bool_dtype(y) or not is_numeric_dtype(y):
        return "classification"
    nunique = y.nunique(dropna=True)
    integral = np.allclose(y.dropna() % 1, 0)
    return "classification" if integral and nunique <= 20 else "regression"


def resolve_task(y: pd.Series, chosen: str | None = None) -> str:
    """What the target is, or what the user says it is when the values allow that."""
    task, name = chosen or infer_task(y), repr(y.name)
    number = is_numeric_dtype(y) and not is_bool_dtype(y)
    if task == "regression":
        if not number:
            raise ValueError(f"{name} holds no numbers, so it cannot be predicted as a number.")
        return task
    if number and (y.dropna() % 1 != 0).any():
        raise ValueError(f"{name} holds fractions, so it cannot be predicted as categories.")
    counts = y.value_counts()
    if 2 * (counts == 1).sum() > counts.sum():
        raise ValueError(f"Most values of {name} appear in one row only, so there are no categories to learn. "
                         + ("Predict it as a number instead." if number else "Choose another column to predict."))
    return task


def default_metric(task: str, y: pd.Series) -> str:
    if task == "regression":
        return "neg_root_mean_squared_error"
    return "roc_auc" if y.nunique(dropna=True) == 2 else "accuracy"


# Scores of one class out of two. scikit-learn's own scorers count the class called 1.
ONE_CLASS = {"f1": f1_score, "precision": precision_score, "recall": recall_score, "jaccard": jaccard_score}


def outcomes(prof: dict) -> list[str]:
    """The names of a two-class target's classes, in the order scikit-learn keeps them. Empty otherwise."""
    classes = prof.get("classes") or []
    return [str(c) for c in sorted(classes)] if len(classes) == 2 else []


def caught(prof: dict) -> int | None:
    """Where the outcome a run was asked to catch sits among its two classes. None when nobody
    asked: the second class then counts, and for the scores in ONE_CLASS the class called 1."""
    return None if prof.get("positive") is None else outcomes(prof).index(prof["positive"])


def scorer(metric, positive: int | None = None):
    """scikit-learn's scorer for a metric name, repaired where ordinary labels break it, and
    counting the class at `positive` when a run asked for one. A scorer passes through as it is."""
    base = get_scorer(metric)
    k = 1 if positive is None else positive

    def average_precision(model, X, y):
        # The stock scorer only accepts a positive class called 1.
        if len(model.classes_) != 2:
            return base(model, X, y)
        if hasattr(model, "decision_function"):
            p = model.decision_function(X) * (1 if k else -1)   # it rises with the second class
        else:
            p = model.predict_proba(X)[:, k]
        return average_precision_score(np.asarray(y) == model.classes_[k], p)

    def one_class(model, X, y):
        if positive is None or len(model.classes_) != 2:
            return base(model, X, y)
        return float(ONE_CLASS[metric](y, model.predict(X), pos_label=model.classes_[positive]))

    def neg_log_loss(model, X, y):
        # The stock scorer fails on a fold that happens to miss a class. A class the model never
        # met has no column of its own: the model gave it no chance, and is charged for that.
        labels = np.union1d(model.classes_, y)
        p = pd.DataFrame(model.predict_proba(X), columns=model.classes_).reindex(columns=labels, fill_value=0)
        return -log_loss(y, p.to_numpy(), labels=labels)

    return {"average_precision": average_precision, "neg_log_loss": neg_log_loss,
            **dict.fromkeys(ONE_CLASS, one_class)}.get(metric, base)


# ------------------------------------------------------------------------ profile


def check_target(df: pd.DataFrame, target: str) -> None:
    if target not in df.columns:
        raise ValueError(f"target column {target!r} not in data (columns: {list(df.columns)})")
    if df[target].isna().any():
        raise ValueError(f"target column {target!r} has {int(df[target].isna().sum())} missing values")


def labeled(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """The rows whose answer is known. The others cannot teach or test a model. Rows keep
    their index, which is how a saved prediction finds its source row."""
    if target not in df.columns or not df[target].isna().any():
        return df
    df = df[df[target].notna()].copy()
    if df.empty:
        raise ValueError(f"target column {target!r} is empty")
    # Blanks turned whole numbers into decimals and true/false into objects.
    y = df[target].infer_objects()
    df[target] = y.astype("int64") if is_float_dtype(y) and (y % 1 == 0).all() and y.abs().max() < 2**53 else y
    return df


def split_holdout(df: pd.DataFrame, target: str, frac: float, seed: int = 0,
                  group_col: str | None = None, time_col: str | None = None, task: str | None = None):
    """Set rows aside before anything looks at the data. Returns (dev, holdout or None).

    Profiling, the leakage scan, the planner and the search all see only `dev`, so the
    holdout score is the one number nothing in the run was tuned against. With
    `time_col` the rows come back in time order and the holdout is the most recent
    slice; with `group_col` no group straddles the two sides.
    """
    check_target(df, target)
    if group_col and time_col:
        # ponytail: grouped *and* time-ordered splits are not supported; pick the one that leaks worse.
        raise ValueError("use a group column or a time column, not both")
    for col in filter(None, (group_col, time_col)):
        if col not in df.columns or col == target:
            raise ValueError(f"split column {col!r} must be a non-target column in the data")
        if df[col].isna().any():
            raise ValueError(f"split column {col!r} has {int(df[col].isna().sum())} missing values")
    if time_col:
        order = df[time_col] if is_numeric_dtype(df[time_col]) else pd.to_datetime(df[time_col])
        df = df.iloc[np.argsort(order.to_numpy(), kind="stable")]
    if not frac:
        return df, None
    groups = df[group_col].to_numpy() if group_col else None
    dev, hold = _split_once(resolve_task(df[target], task), df[target], frac, seed, groups, bool(time_col))
    return df.iloc[dev], df.iloc[hold]


def _split_once(task, y, frac, seed, groups=None, ordered=False):
    """One train/test split as positions: the last `frac` of rows when ordered,
    whole groups when grouped, stratified on the target otherwise. A class with a single
    row stays in training: the other side could only ever get it wrong."""
    idx = np.arange(len(y))
    if ordered:
        cut = len(y) - max(1, round(len(y) * frac))
        return idx[:cut], idx[cut:]
    if groups is not None:
        # ponytail: not stratified, and frac is a share of groups rather than rows.
        # A StratifiedGroupKFold fold would fix both if class balance drifts.
        return next(GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed).split(idx, groups=groups))
    if task != "classification":
        return train_test_split(idx, test_size=frac, random_state=seed)
    codes, classes = pd.factorize(y)
    single = np.bincount(codes)[codes] == 1
    idx, alone = idx[~single], idx[single]
    # Every class needs a row on both sides, which a small table with many classes cannot give.
    n_test = int(np.ceil(len(idx) * frac))
    room = min(n_test, len(idx) - n_test) >= len(classes) - len(alone)
    train, test = train_test_split(idx, test_size=frac, random_state=seed, stratify=y.iloc[idx] if room else None)
    return np.concatenate([train, alone]), test


RANGE_LEVEL = .9


def prediction_range(saved: pd.DataFrame, level: float = RANGE_LEVEL) -> dict | None:
    """How far the truth tends to fall from a prediction, from errors on rows each fold never
    saw. `level` of new rows like these should land inside. Errors tend to grow with the
    prediction, so with enough rows it is measured per band of similar predictions.

    ponytail: rows in one band share a width. Fit quantile models if they still differ
    widely in how predictable they are.
    """
    pred = saved.pred.astype(float).to_numpy()
    error = saved.actual.astype(float).to_numpy() - pred
    if len(error) < 40:   # below this the 5% tails hold a single row
        return None

    def tails(errors):
        n, tail = len(errors), (1 - level) / 2
        # The usual finite-sample correction: one more row than was measured.
        low, high = int(np.floor((n + 1) * tail)) - 1, int(np.ceil((n + 1) * (1 - tail))) - 1
        ranked = np.sort(errors)
        return float(ranked[max(0, low)]), float(ranked[min(n - 1, high)])

    low, high = tails(error)
    spread = {"level": level, "low": low, "high": high, "rows": len(error)}
    parts = min(5, len(error) // 100)
    if parts > 1:
        spread["bands"] = [[float(pred[rows].max()), *tails(error[rows])]
                           for rows in np.array_split(np.argsort(pred, kind="stable"), parts)]
    return spread


def run_range(folder, record: dict, schema: dict) -> dict | None:
    """The range saved with a run, or worked out from its validation predictions for runs older than that."""
    if schema["task"] != "regression" or "range" in schema:
        return schema.get("range")
    saved = Path(folder) / f"oof-{record['winner']['id']}.parquet"
    return prediction_range(pd.read_parquet(saved)) if saved.is_file() else None


def score_holdout(pipe, X, y, hold: pd.DataFrame, target: str, metric: str, seed: int = 0, spread: dict | None = None) -> dict:
    """Fit on the dev rows, score once on the holdout. Raw scorer values (higher is better).
    With a prediction range, also the share of holdout rows that fell inside it."""
    fitted = clone(pipe).fit(X, y)
    rows = hold.drop(columns=[target])
    score = float(scorer(metric)(fitted, rows, hold[target]))
    try:
        proba = fitted.predict_proba(rows) if hasattr(fitted, "predict_proba") else None
        span = bootstrap(metric, hold[target], fitted.predict(rows), proba, getattr(fitted, "classes_", None), seed=seed)
    except Exception:  # the interval is a courtesy; the score above is the result
        span = None
    result = {"score": score, "interval": span}
    if spread:
        from .serving import with_range   # kept there because an exported service carries that file alone
        low, high = with_range(fitted.predict(rows), spread)
        result["covered"] = float(hold[target].astype(float).between(low, high).mean())
    return result


class _Saved(BaseEstimator):
    """Answers a scorer from saved outputs. Its `X` is row positions."""
    def __init__(self, pred, proba=None, classes=None):
        self.pred, self.proba, self.classes_ = pred, proba, classes

    def predict(self, rows):
        return self.pred[rows]

    @available_if(lambda self: self.proba is not None)
    def predict_proba(self, rows):
        return self.proba[rows]


class _SavedClassifier(ClassifierMixin, _Saved):
    pass


class _SavedRegressor(RegressorMixin, _Saved):
    pass


def bootstrap(metric, y, pred, proba=None, classes=None, draws=200, seed=0):
    """A 95% percentile interval for the scorer over resampled rows, in the scorer's
    raw sign. None when the metric cannot be recomputed from saved predictions.

    ponytail: rows are resampled one at a time and capped at 20,000. Grouped or
    time-ordered rows are not independent, so their interval is too narrow.
    Resample whole groups if that distinction starts to drive decisions.
    """
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(seed)
    if len(y) > 20_000:
        keep = rng.choice(len(y), 20_000, replace=False)
        y, pred, proba = y[keep], pred[keep], None if proba is None else np.asarray(proba)[keep]
    saved = (_SavedRegressor(pred) if classes is None
             else _SavedClassifier(pred, None if proba is None else np.asarray(proba), np.asarray(classes)))
    measure = scorer(metric)
    scores = []
    for _ in range(draws):
        rows = rng.integers(0, len(y), len(y))
        try:
            scores.append(float(measure(saved, rows, y[rows])))
        except Exception:  # a draw can miss a class, or the metric needs more than predictions
            continue
    scores = [s for s in scores if np.isfinite(s)]
    if len(scores) < draws / 2:
        return None
    return [round(float(v), 6) for v in np.quantile(scores, [0.025, 0.975])]


def profile(df: pd.DataFrame, target: str, seed: int = 0, groups=None, ordered: bool = False,
            task: str | None = None) -> dict:
    """Schema, missingness, cardinality, imbalance and leakage candidates."""
    check_target(df, target)
    y = df[target]
    X = df.drop(columns=[target])

    task = resolve_task(y, task)
    columns = {
        c: {
            "dtype": "numeric" if is_numeric_dtype(X[c]) and not is_bool_dtype(X[c]) else "categorical",
            "missing_frac": round(float(X[c].isna().mean()), 4),
            "n_unique": int(X[c].nunique(dropna=True)),
        }
        for c in X.columns
    }
    for c, info in columns.items():
        kind = info["dtype"] == "categorical" and _kind(X[c])
        if kind:
            info |= {"kind": kind, "offer": _parts(X[c], kind)}
        elif info["dtype"] == "categorical" and not is_bool_dtype(X[c]) and number_share(X[c]) >= .9:
            info["numbers_as_text"] = True

    constants = [c for c, i in columns.items() if i["n_unique"] <= 1]
    texts = [c for c, i in columns.items() if i.get("kind") == "text" and c not in constants]
    identifiers = [c for c in X.columns if c not in texts and _is_identifier(X[c], columns[c], len(df))]
    # A shallow regression tree can underfit even a verbatim copy of the target.
    # Compare all rows before the statistical scan takes a sample.
    copies = {c for c in X if X[c].equals(y) or (
        is_numeric_dtype(X[c]) and is_numeric_dtype(y) and not X[c].hasnans
        and np.array_equal(X[c].to_numpy(), y.to_numpy())
    )}
    leakage = _leakage_scan(X, y, task, columns, skip=set(identifiers) | set(constants) | copies,
                            seed=seed, groups=groups, ordered=ordered)
    leakage.update({c: 1.0 for c in sorted(copies)})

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
        **({"text": [c for c in texts if c not in leakage]} if set(texts) - set(leakage) else {}),
        # What each flagged column does to the target, so a person can judge it. Never sent to a planner.
        "evidence": {c: _evidence(X[c], y, task, columns[c].get("kind") == "text" and c not in copies) for c in leakage},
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


DATE = (r"^\s*(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}[ -][A-Za-z]{3,9}[ ,-]+\d{2,4}"
        r"|[A-Za-z]{3,9} \d{1,2},? \d{4})")


def _kind(series: pd.Series) -> str | None:
    """`date` or `text` when a column is more than a set of categories. Judged on 200 values."""
    if is_bool_dtype(series):
        return None
    if is_datetime64_any_dtype(series):
        return "date"
    values = series.dropna()
    if values.empty:
        return None
    sample = values.iloc[np.linspace(0, len(values) - 1, min(200, len(values))).astype(int)].astype(str)
    if (sample.str.contains(DATE).mean() >= .95
            and pd.to_datetime(sample, errors="coerce", format="mixed", utc=True).notna().mean() >= .95):
        return "date"
    # Sentences rarely repeat. Names and addresses of a few words that do are categories.
    if ((sample.str.count(r"\S+").median() >= 4 or unspaced(sample.tolist()) and sample.str.len().median() >= 8)
            and values.nunique() >= len(values) / 2):
        return "text"
    return None


def _parts(series: pd.Series, kind: str) -> list[str]:
    """The feature steps worth offering for a date or text column: the parts that differ between rows."""
    if kind == "text":
        return ["length", "words"]
    stamps = pd.to_datetime(series.dropna(), errors="coerce", format="mixed", utc=True).dt
    return [part for part in ("month", "dayofweek", "hour") if getattr(stamps, part).nunique() > 1]


def why_excluded(prof: dict, column: str) -> str:
    if column in prof["leakage_candidates"]:
        return f"leakage candidate, single-column score {prof['leakage_candidates'][column]}"
    if column in prof["identifiers"]:
        kind = prof["columns"][column].get("kind")
        return {"date": "dates that hardly repeat", "text": "free text that hardly repeats"}.get(kind, "one distinct value per row")
    return "constant"


def _evidence(x: pd.Series, y: pd.Series, task: str, text: bool = False) -> dict:
    """The target inside each value of one column: [value, answer, share or None, rows]."""
    missing = x.isna()
    if text:
        # No two texts are alike, so compare the rows with and without the word that gives the answer away.
        terms = vectorizer(strings(x), ngram_range=(1, 1), max_features=2000, binary=True)
        tree = (DecisionTreeRegressor if task == "regression" else DecisionTreeClassifier)(max_depth=1, random_state=0)
        at = max(0, tree.fit(terms.transform(strings(x)), y).tree_.feature[0])
        word = terms.get_feature_names_out()[at]
        group = pd.Series((terms.transform(strings(x))[:, [at]].toarray()[:, 0] > 0).astype(int), index=x.index)
        order, label = [1, 0], {1: f"contains “{word}”", 0: "does not"}
    elif is_numeric_dtype(x) and not is_bool_dtype(x) and x.nunique() > 6:
        # Cut where a small tree would, so the groups show the pattern that raised the flag.
        tree = (DecisionTreeRegressor if task == "regression" else DecisionTreeClassifier)(max_leaf_nodes=5, random_state=0)
        tree.fit(x[~missing].to_frame().to_numpy(float), y[~missing])
        cuts = np.sort(tree.tree_.threshold[tree.tree_.feature >= 0])
        names = [f"up to {cuts[0]:.4g}", *(f"{a:.4g} to {b:.4g}" for a, b in zip(cuts, cuts[1:])), f"above {cuts[-1]:.4g}"] if len(cuts) else ["any"]
        group = pd.Series(np.searchsorted(cuts, x.fillna(0).to_numpy(float)), index=x.index)
        order = list(range(len(names)))
        label = dict(enumerate(names))
    else:
        group = x.astype("string")
        order = list(group.value_counts().index[:6])
        label = {v: str(v)[:60] for v in order}
    labels = sorted(y.unique()) if task == "classification" else []
    rows = []

    def add(name, inside):
        part = y[inside]
        if part.empty:
            return
        if task == "regression":
            rows.append([name, float(part.mean()), None, len(part)])
        else:
            answer = labels[1] if len(labels) == 2 else part.mode().iloc[0]
            rows.append([name, _jsonable(answer), float((part == answer).mean()), len(part)])

    add("missing", missing)
    for value in order:
        add(label[value], (group == value).fillna(False) & ~missing)
    add("other values", ~group.isin(order) & ~missing)
    return {"kind": "mean" if task == "regression" else "share" if len(labels) == 2 else "common", "rows": rows}


def _is_identifier(series: pd.Series, info: dict, n_rows: int) -> bool:
    """One distinct value per row, and not merely a continuous measurement.

    A float column with all-distinct values is a normal continuous feature; only
    discrete columns that never repeat are actually row identifiers. A date or a
    sentence need not be unique to be useless as a category: new rows bring new ones.
    """
    if info.get("kind") and (info["n_unique"] * 2 >= n_rows or info["n_unique"] > MAX_ONEHOT_CARDINALITY):
        return n_rows > 1
    if n_rows <= 1 or info["n_unique"] != n_rows:
        return False
    if info["dtype"] != "numeric":
        return True
    values = series.dropna()
    return bool(len(values) and np.all(np.mod(values, 1) == 0))


def _leakage_scan(X, y, task, columns, skip, seed, groups=None, ordered=False) -> dict[str, float]:
    """Flag columns that predict the target almost perfectly on their own.

    ponytail: one shallow tree per column, O(n_cols) fits. Rows are subsampled
    above LEAKAGE_SCAN_ROWS. If a dataset is wide enough for this to hurt,
    sample the columns too.
    """
    if len(X) > LEAKAGE_SCAN_ROWS:
        # Sorted positions keep time order intact for an ordered run.
        pos = np.sort(np.random.default_rng(seed).choice(len(X), LEAKAGE_SCAN_ROWS, replace=False))
        X, y = X.iloc[pos], y.iloc[pos]
        groups = None if groups is None else groups[pos]

    scoring = "r2" if task == "regression" else ("roc_auc" if y.nunique() == 2 else "accuracy")
    cv = _cv(task, 3, seed, y, groups, ordered)
    flagged: dict[str, float] = {}

    for c in X.columns:
        if c in skip:
            continue
        text = columns[c].get("kind") == "text"
        est = (
            DecisionTreeRegressor(max_depth=3, random_state=seed)
            if task == "regression"
            else DecisionTreeClassifier(max_depth=3, random_state=seed)
        )
        # A text can hold the answer too, such as a note that starts with "Cancelled:".
        steps = [("words", TextVectors())] if text else [("impute", SimpleImputer(strategy="median"))] if columns[c]["dtype"] == "numeric" else [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
        pipe = Pipeline(steps + [("model", est)])
        try:
            score = float(np.mean(cross_val_score(pipe, X[c] if text else X[[c]], y, cv=cv, scoring=scoring)))
        except Exception:
            continue  # a column the detector cannot handle is not evidence of a leak
        if np.isfinite(score) and score >= LEAKAGE_THRESHOLD:
            flagged[c] = round(score, 4)
    return flagged


def _cv(task: str, folds: int, seed: int, y, groups=None, ordered: bool = False) -> list:
    """Fold positions, materialised so sklearn needs no `groups` argument downstream.

    Ordered rows get forward-only folds (train on the past, score the future).
    Grouped rows never have one group on both sides of a fold.
    """
    classify = task == "classification"
    if ordered:
        splitter, groups = TimeSeriesSplit(n_splits=folds), None
    elif groups is not None:
        splitter = (StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
                    if classify else GroupKFold(n_splits=folds))
    else:
        cls = StratifiedKFold if classify else KFold
        splitter = cls(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


# -------------------------------------------------------------------------- build


def build(plan: ExperimentPlan, prof: dict, seed: int = 0) -> Pipeline:
    """A reproducible sklearn pipeline. Preprocessing lives inside it on purpose:
    that is what makes it fit per CV fold, so fit-before-split leakage is structurally
    impossible rather than something the gate has to catch."""
    if plan.members:
        # Each member keeps its own preprocessing. Classifiers average class
        # probabilities, regressors average predictions.
        from sklearn.ensemble import VotingClassifier, VotingRegressor
        parts = [(f"m{i}", build(m.plan, prof, seed)) for i, m in enumerate(plan.members, 1)]
        weights = [m.weight for m in plan.members]
        return Pipeline([("model", VotingClassifier(parts, voting="soft", weights=weights)
                          if prof["task"] == "classification" else VotingRegressor(parts, weights=weights))])
    drop = set(plan.drop_columns)
    texts = text_inputs(prof, plan) if plan.encode_text != "category" or plan.model == "transformer" else []
    numeric = [c for c, i in prof["columns"].items() if i["dtype"] == "numeric" and c not in drop]
    categorical = [c for c, i in prof["columns"].items() if i["dtype"] == "categorical" and c not in drop and c not in texts]

    from .features import Engineer, SelectBest, derived_only, sources
    recipe = prof.get("features") or {}
    steps = [*recipe.get("steps", []), *(f.step() for f in plan.features)]
    pipeline = []
    if steps:
        conflicts = drop.intersection(c for step in steps for c in sources(step))
        if conflicts:
            raise ValueError(f"Feature set needs dropped inputs: {sorted(conflicts)}")
        pipeline.append(("features", Engineer(steps, prof.get("clock"))))
        hidden = derived_only(steps)
        numeric = [c for c in numeric if c not in hidden]
        categorical = [c for c in categorical if c not in hidden]
        numeric.extend(step["name"] for step in steps)
    if plan.model == "transformer":
        pipeline.append(("pre", ReadRow([*texts, *numeric, *categorical])))
        model = _estimator(plan, prof["task"], seed)
        if plan.balance != "none":
            from .models import ManagedClassifier
            model = ManagedClassifier(model, plan.balance, seed)
        return Pipeline([*pipeline, ("model", model)])
    num_steps = [("impute", SimpleImputer(strategy=plan.impute_numeric, keep_empty_features=bool(steps)))]
    if plan.scale == "standard":
        num_steps.append(("scale", StandardScaler()))

    encoder = (
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if plan.encode_categorical == "onehot"
        else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    )
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")), ("encode", encoder)]

    pre = ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", Pipeline(cat_steps), categorical),
         *((f"text{i}", TextVectors(plan.encode_text, plan.model not in SPARSE, seed), c) for i, c in enumerate(texts))],
        remainder="drop",
    )
    pipeline.append(("pre", pre))
    if recipe.get("keep"):
        pipeline.append(("select", SelectBest(recipe["keep"], prof["task"])))
    model = _estimator(plan, prof["task"], seed)
    if prof["task"] == "classification" and (plan.balance != "none" or plan.model in ("xgboost", "catboost", "lightgbm", "blending")):
        from .models import ManagedClassifier
        model = ManagedClassifier(model, plan.balance, seed)
    pipeline.append(("model", model))
    return Pipeline(pipeline)


SPARSE = ("logreg", "ridge", "linear_svc")   # take a column for every word as it is


def _estimator(plan: ExperimentPlan, task: str, seed: int):
    hp = dict(plan.hyperparams)
    classify = task == "classification"

    if plan.model == "transformer":
        from .text import FineTunedClassifier, FineTunedRegressor
        return (FineTunedClassifier if classify else FineTunedRegressor)(seed=seed, **_ints(hp, "max_iter", "batch_size"))

    if plan.model == "hist_gbdt":
        cls = HistGradientBoostingClassifier if classify else HistGradientBoostingRegressor
        return cls(random_state=seed, **_ints(hp, "max_depth", "max_iter", "min_samples_leaf"))
    if plan.model == "rf":
        from .models import OrderedForestClassifier, OrderedForestRegressor
        cls = OrderedForestClassifier if classify else OrderedForestRegressor
        return cls(random_state=seed, n_jobs=-1, **_ints(hp, "n_estimators", "max_depth", "min_samples_leaf"))
    if plan.model == "logreg":
        return LogisticRegression(random_state=seed, **_ints(hp, "max_iter"))
    if plan.model == "ridge":
        return RidgeClassifier(random_state=seed, **hp) if classify else Ridge(random_state=seed, **hp)
    if plan.model == "linear_svc":
        cls = LinearSVC if classify else LinearSVR
        return cls(random_state=seed, **_ints(hp, "max_iter"))
    if plan.model == "mlp":
        from .models import neural_network
        return neural_network(plan.network, _ints(hp, "max_iter", "batch_size"), classify, seed)
    from .models import extra_model
    return extra_model(plan.model, _ints(hp, "n_estimators", "max_depth", "min_samples_leaf", "n_neighbors"), classify, seed)


def _ints(hp: dict, *keys: str) -> dict:
    return {k: (int(v) if k in keys else v) for k, v in hp.items()}


# ----------------------------------------------------------------- train/evaluate


def train(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Fit on all available data. Only the winner earns this; candidates are
    measured by cross-validation, never by a fit they also get scored on."""
    return clone(pipe).fit(X, y)


class _SizeCounter:
    """Count uncompressed joblib bytes without retaining another model in memory."""
    def __init__(self):
        self.position = 0

    def write(self, data):
        n = memoryview(data).nbytes
        self.position += n
        return n

    def tell(self):
        return self.position


def evaluate(pipe, X, y, task, metric, seed=0, folds=5, groups=None, ordered=False, predictions=None, prune=None, splits=None) -> dict:
    """The fixed validation protocol. Same splits, same seed, same metric for
    every candidate in a run, so the leaderboard compares like with like."""
    if splits is None:
        splits = _cv(task, folds, seed, y, groups, ordered)
    if prune is None:
        out = cross_validate(pipe, X, y, cv=splits, scoring=scorer(metric), return_estimator=True, error_score="raise")
    else:
        measure = scorer(metric)
        out = {"test_score": [], "fit_time": [], "estimator": []}
        for train_rows, test_rows in splits:
            started = time.perf_counter()
            model = train(pipe, X.iloc[train_rows], y.iloc[train_rows])
            out["fit_time"].append(time.perf_counter() - started)
            out["estimator"].append(model)
            score = float(measure(model, X.iloc[test_rows], y.iloc[test_rows]))
            if not np.isfinite(score):
                raise ValueError("Non-finite validation score")
            out["test_score"].append(score)
            if len(out["test_score"]) < len(splits):
                prune(out["test_score"])
    fold_model = out["estimator"][0]
    sample = X.iloc[: min(1000, len(X))]

    start = time.perf_counter()
    with Encoder.fresh():
        fold_model.predict(sample)
    elapsed_ms = (time.perf_counter() - start) * 1000

    # Measure a fitted fold pipeline, without fitting on the holdout.
    buffer = _SizeCounter()
    joblib.dump(fold_model, buffer)
    diagnostics = {"fold_bytes": buffer.tell()}
    if predictions is not None:
        # Each validation row is scored only by its own fold's estimator. The
        # initial training window of forward CV deliberately has no prediction.
        labels = sorted(y.unique()) if task == "classification" else []
        parts = []
        for fold, ((_, test), model) in enumerate(zip(splits, out["estimator"]), 1):
            rows = X.iloc[test]
            part = pd.DataFrame({"row": rows.index.to_numpy() + 1, "fold": fold,
                                 "actual": y.iloc[test].to_numpy(), "pred": model.predict(rows)})
            if labels and hasattr(model, "predict_proba"):
                # A group or early time fold can lack a class entirely.
                probs = pd.DataFrame(model.predict_proba(rows), columns=model.classes_)
                probs = probs.reindex(columns=labels, fill_value=0)
                probs.columns = [f"p{i}" for i in range(len(labels))]
                part = pd.concat([part, probs], axis=1)
            parts.append(part)
        table = pd.concat(parts, ignore_index=True).sort_values("row")
        tmp = predictions.with_suffix(".tmp")
        try:
            table.to_parquet(tmp, index=False)
            tmp.replace(predictions)
        finally:
            tmp.unlink(missing_ok=True)
        from .persistence import dataset_id
        diagnostics["oof"] = dict(rows=len(table), labels=[_jsonable(v) for v in labels],
                                  fingerprint=dataset_id(table.reset_index(drop=True)))
        proba = table[[f"p{i}" for i in range(len(labels))]].to_numpy() if "p0" in table else None
        diagnostics["interval"] = bootstrap(metric, table.actual.to_numpy(), table.pred.to_numpy(), proba,
                                            labels or None, seed=seed)

    try:
        width = len(fold_model[:-1].get_feature_names_out())
    except (AttributeError, TypeError):
        # Third-party transformers need not implement feature naming, and an
        # ensemble has no shared preprocessing to name.
        width = getattr(fold_model[-1], "n_features_in_", None)
    return {
        **diagnostics,
        "score": float(np.mean(out["test_score"])),
        "score_std": float(np.std(out["test_score"])),
        "fold_scores": [round(float(s), 6) for s in out["test_score"]],
        "fit_time_s": round(float(np.mean(out["fit_time"])), 3),
        "predict_ms_per_1k_rows": round(elapsed_ms / len(sample) * 1000, 3),
        "n_features_out": int(width) if width is not None else None,
    }


def explain(pipe, X, y, task, metric, seed=0, top=15, groups=None, ordered=False) -> list[dict]:
    """Permutation importance over the raw input columns, on a held-out split.

    ponytail: n_repeats=5 over every column. Cap the column set if this ever
    dominates run time on a wide dataset.
    """
    tr, te = _split_once(task, y, 0.25, seed, groups, ordered)
    X_te, y_te = X.iloc[te], y.iloc[te]
    fitted = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
    result = permutation_importance(
        fitted, X_te, y_te, scoring=scorer(metric), n_repeats=5, random_state=seed, n_jobs=1
    )
    ranked = sorted(
        (
            {"column": c, "importance": round(float(m), 6), "std": round(float(s), 6)}
            for c, m, s in zip(X.columns, result.importances_mean, result.importances_std)
        ),
        key=lambda r: -r["importance"],
    )
    return ranked[:top]


def telling_words(X, y, prof: dict, columns, top: int = 10) -> dict:
    """The words that lean most towards each class, or towards a high and a low number. They come from a
    linear model of its own on each text column, so they describe the data rather than the winner."""
    found = {}
    for column in columns:
        texts = strings(X[column])
        terms = vectorizer(texts, max_features=20_000)
        if terms is None:
            continue
        table, words = terms.transform(texts), terms.get_feature_names_out()
        if prof["task"] == "regression":
            weights, names = Ridge(random_state=0).fit(table, y).coef_.reshape(1, -1), ["higher"]
        else:
            model = LogisticRegression(max_iter=500, random_state=0).fit(table, y)
            weights, names = model.coef_, [str(c) for c in model.classes_]
        if len(weights) == 1:   # one direction: its two ends are the two answers
            weights = np.vstack((-weights[0], weights[0]))
            names = ["lower", "higher"] if prof["task"] == "regression" else names
        size = prof.get("class_balance", {})
        rows = sorted(range(len(names)), key=lambda i: -size.get(names[i], 0))[:8]   # the largest classes
        found[column] = [[names[i], [str(words[j]) for j in np.argsort(-weights[i], kind="stable")[:top] if weights[i][j] > 0]]
                         for i in rows]
    return found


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
        if info.get("kind"):
            # Every new row brings a new value, so a list of the known ones would only raise false alarms.
            entry |= {"kind": info["kind"], "example": str(series.dropna().iloc[-1])[:200]}
        elif info["dtype"] == "numeric":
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


def dump(model, path: Path, by_value: bool = False) -> None:
    """Classes from a local component have no import path, so they travel inside
    the file. joblib.load reads both forms."""
    if not by_value:
        joblib.dump(model, path)
        return
    import cloudpickle
    with Path(path).open("wb") as stream:
        cloudpickle.dump(model, stream)


def package(fitted: Pipeline, schema: dict, run: dict, leaderboard: list[dict], out_dir: Path,
            by_value: bool = False) -> dict:
    """Model, preprocessing, schema and environment lock in one versioned directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dump(fitted, out_dir / "predictor.joblib", by_value)
    (out_dir / "schema.json").write_text(json.dumps(schema, indent=2))
    from .persistence import write_json

    write_json(out_dir / "run.json", run)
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
    unknown = sorted(set(df.columns) - set(expected) - {schema["target"], *schema.get("split_columns", [])})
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
    return str(value) if isinstance(value, date) else value   # a Timestamp is a date too
