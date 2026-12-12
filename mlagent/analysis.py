"""Project analyses with task-specific evaluation and durable result tables."""
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd

from .persistence import dataset_id, environment, write_json


def _series(frame, time, target):
    if time == target or time not in frame or target not in frame:
        raise ValueError("Choose separate time and value columns.")
    t = frame[time]
    numeric = pd.api.types.is_numeric_dtype(t)
    if not numeric:
        t = pd.to_datetime(t, utc=True, format="mixed")
    if t.isna().any() or t.duplicated().any() or len(t) < 6:
        raise ValueError("Use at least six unique, nonmissing timestamps.")
    y = pd.Series(pd.to_numeric(frame[target]).to_numpy(dtype=float), index=t).sort_index()
    if not np.isfinite(y).all():
        raise ValueError("Provide a finite numeric value at every timestamp.")
    if numeric:
        delta = np.diff(y.index.to_numpy(dtype=float))
        if not np.isfinite(delta).all() or delta[0] <= 0 or not np.allclose(delta, delta[0], atol=0):
            raise ValueError("Numeric timestamps must be evenly spaced.")
        step = delta[0]
    else:
        freq = pd.infer_freq(y.index)
        if not freq:
            raise ValueError("Use a regular time series. Fill missing periods and remove gaps.")
        step = pd.tseries.frequencies.to_offset(freq)
    return y, step


def forecast(frame, folder, time, target, horizon=5, period=0, folds=3):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y, step = _series(frame, time, target)
    if not (1 <= horizon <= 1000 and 2 <= folds <= 10 and (period == 0 or 2 <= period <= 1000)):
        raise ValueError("Choose a horizon of 1–1000, 2–10 backtests and period 0 or 2–1000.")
    first = len(y) - horizon * folds
    if first < max(6, 2 * period):
        raise ValueError("Leave six training rows and at least two seasons before the first backtest.")
    candidates = ["Last value", "Damped trend"]
    if period:
        candidates += ["Seasonal naive", "Holt-Winters"]

    def predict(name, train):
        if name == "Last value":
            return np.repeat(train[-1], horizon)
        if name == "Seasonal naive":
            return np.resize(train[-period:], horizon)
        seasonal = {"seasonal": "add", "seasonal_periods": period} if name == "Holt-Winters" else {}
        fitted = ExponentialSmoothing(train, trend="add", damped_trend=True, **seasonal).fit()
        return np.asarray(fitted.forecast(horizon))

    scores, records = [], []
    for name in candidates:
        errors = []
        for start in range(first, len(y), horizon):
            actual = y.iloc[start:start+horizon]
            pred = predict(name, y.iloc[:start].to_numpy())
            if not np.isfinite(pred).all():
                raise ValueError(f"{name} produced nonfinite values. Check the series scale.")
            errors.append(float(np.mean(np.abs(pred - actual.to_numpy()))))
            records.extend((name, len(errors), y.index[start-1], t, v, p)
                           for (t, v), p in zip(actual.items(), pred))
        scores.append(dict(model=name, score=float(np.mean(errors)), folds=errors))
    scores.sort(key=lambda s: s["score"])
    best = scores[0]["model"]
    future = [y.index[-1] + step*i for i in range(1, horizon+1)]
    result = pd.DataFrame({"time": future, "forecast": predict(best, y.to_numpy())})
    result.to_csv(folder / "forecast.csv", index=False)
    pd.DataFrame(records, columns=["model","fold","origin","time","actual","prediction"]).to_csv(
        folder / "backtests.csv", index=False)
    season = []
    if period:
        for offset in range(period):
            season.append(float(y.iloc[offset:first:period].mean()))
        pd.DataFrame({"phase": np.arange(period)+1, "mean": season}).to_csv(folder / "season.csv", index=False)
    if not np.isfinite(result["forecast"]).all():
        raise ValueError("The final forecast is nonfinite. Check the series scale.")
    return dict(task="forecast", metric="MAE", winner=best, scores=scores, season=season,
                preview=[[str(t), float(v)] for t, v in result.head(100).values.tolist()],
                training=first, recent=y.tail(50).tolist())


def cluster(frame, folder, columns, algorithm="kmeans", k=0, seed=42):
    from sklearn.cluster import KMeans
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from .tools import make_schema

    if not columns or len(set(columns)) != len(columns) or set(columns)-set(frame):
        raise ValueError("Choose at least one valid, distinct input.")
    if algorithm not in ("kmeans", "mixture") or (k != 0 and not 2 <= k <= 30):
        raise ValueError("Choose K-means or Gaussian mixture and 2–30 clusters or auto.")
    X = frame[columns]
    nums = list(X.select_dtypes(include="number"))
    cats = [c for c in columns if c not in nums]
    if X.isna().all().any() or len(X) < max(4, k+1):
        raise ValueError("Remove empty columns and provide more rows than clusters (at least four).")
    if (len(nums) + sum(X[c].nunique() for c in cats))*len(X) > 20_000_000:
        raise ValueError("Too many encoded values. Remove identifiers or reduce the input size.")
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cats)])
    data = pre.fit_transform(X)
    if len(data) * min(30, k or 8) > 20_000_000:
        raise ValueError("Reduce the number of clusters or sample fewer rows.")
    scores, best, winner = [], -np.inf, None
    for count in ([k] if k else range(2, min(9, len(X)))):
        model = (KMeans(n_clusters=count, random_state=seed, n_init=10) if algorithm == "kmeans"
                 else GaussianMixture(n_components=count, covariance_type="diag", random_state=seed, n_init=3))
        model.fit(data)
        labels = model.predict(data)
        if len(np.unique(labels)) != count:
            continue
        idx = np.random.default_rng(seed).choice(len(data), min(3000, len(data)), replace=False)
        if len(np.unique(labels[idx])) < 2:
            continue
        score = float(silhouette_score(data[idx], labels[idx]))
        scores.append(dict(model=str(count), score=score))
        if score > best:
            best, winner = score, model
    if winner is None:
        raise ValueError("No distinct groups found. Choose more varied inputs or fewer clusters.")
    labels = winner.predict(data)
    pipe = Pipeline([("pre", pre), ("model", winner)])
    joblib.dump(pipe, folder / "predictor.joblib")
    target = "cluster"
    while target in frame:
        target = "_" + target
    specs = {c:dict(dtype="numeric" if c in nums else "categorical",
                    missing_frac=X[c].isna().mean(), n_unique=X[c].nunique()) for c in columns}
    schema = make_schema(X, dict(task="clustering", target=target, columns=specs, excluded=[]), "silhouette")
    schema["split_columns"] = [c for c in frame if c not in columns]
    write_json(folder / "schema.json", schema)
    pd.DataFrame({"row":np.arange(len(X))+1, target:labels}).to_csv(folder / "assignments.csv", index=False)
    groups = []
    for label in sorted(np.unique(labels)):
        part = X.loc[labels == label]
        stats = [int(label), len(part)]
        for c in columns:
            values = part[c].dropna()
            stats.append(None if values.empty else float(values.mean()) if c in nums else str(values.mode().iloc[0]))
        groups.append(stats)
    pd.DataFrame(groups, columns=["cluster_id","rows",*columns]).to_csv(folder / "profiles.csv", index=False)
    return dict(task="cluster", metric="Silhouette", winner=str(len(groups)), scores=scores,
                preview=[row[:10] for row in groups], columns=columns[:8])


def analyze(frame, source, task, options, out):
    folder = Path(out)
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        raise ValueError("Choose a new output directory.")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "analysis"
        staged.mkdir()
        result = {"cluster":cluster, "forecast":forecast}[task](frame, staged, **options)
        result.update(data=source, dataset_id=dataset_id(frame), rows=len(frame), options=options,
                      environment=environment())
        write_json(staged / "analysis.json", result)
        staged.rename(folder)
    return result
