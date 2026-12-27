"""Project analyses with task-specific evaluation and durable result tables."""
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd

from .persistence import dataset_id, environment, write_json


MAX_SERIES = 500
MAX_GAPS = .25    # share of periods that may be missing from a series


def _axis(t):
    """The evenly spaced axis under sorted times that may skip some periods, where each time
    sits on it, and its step."""
    n = len(t)
    most = int(n / (1 - MAX_GAPS))   # how long the axis may be
    if pd.api.types.is_numeric_dtype(t):
        values = t.to_numpy(dtype=float)
        delta = np.diff(values)
        if np.isfinite(delta).all():
            if np.allclose(delta, delta[0], atol=0):
                return t, np.arange(n), delta[0]
            step = delta.min()
            place = (values - values[0]) / step
            if place[-1] < most and np.allclose(place, place.round(), rtol=0, atol=1e-6):
                place = place.round().astype(int)
                return pd.Index(values[0] + step * np.arange(place[-1] + 1)).astype(t.dtype), place, step
    else:
        freq = pd.infer_freq(t)
        if freq:
            return t, np.arange(n), pd.tseries.frequencies.to_offset(freq)
        # A stretch without a gap gives the spacing away. Longer ones also tell weekdays from days.
        found = {pd.infer_freq(t[i:i + size]) for size in (8, 5, 3) if size <= n
                 for i in np.unique(np.linspace(0, n - size, 12).astype(int))}
        fits = []
        for freq in sorted(found - {None}):
            try:
                axis = pd.date_range(t[0], periods=most, freq=freq)
            except (ValueError, OverflowError):   # runs past the last date pandas can hold
                continue
            place = axis.get_indexer(t)
            if (place >= 0).all():
                fits.append((place[-1], freq, axis[:place[-1] + 1], place))
        if fits:
            _, freq, axis, place = min(fits, key=lambda fit: fit[:2])   # the fewest periods missing
            return axis, place, pd.tseries.frequencies.to_offset(freq)
    raise ValueError(f"Use a regular time series. Times must be evenly spaced, with at most {MAX_GAPS:.0%} of the periods missing.")


def _series(frame, time, target, inputs=(), period=0, gaps="repeat"):
    """One value per evenly spaced time, its outside inputs, the inputs already known for later
    times, and which values were missing.

    A missing value repeats the one a season earlier, or the last one. Both are in its past, so a
    backtest never learns from what came after it."""
    if time == target or time not in frame or target not in frame:
        raise ValueError("Choose separate time and value columns.")
    t = frame[time]
    if not pd.api.types.is_numeric_dtype(t):
        t = pd.to_datetime(t, utc=True, format="mixed")
    if t.isna().any() or t.duplicated().any() or len(t) < 6:
        raise ValueError("Use at least six unique, nonmissing timestamps.")
    order = np.argsort(t.to_numpy(), kind="stable")
    axis, place, step = _axis(pd.Index(t.iloc[order]))
    values = np.full(len(axis), np.nan)
    values[place] = pd.to_numeric(frame[target]).to_numpy(dtype=float)[order]
    if np.isinf(values).any() or np.isnan(values).all():
        raise ValueError("Provide finite numeric values.")
    # Rows after the last known value can carry inputs that are already planned, such as a price.
    first, known = np.flatnonzero(~np.isnan(values))[[0, -1]]
    known += 1
    x = None
    if inputs:
        x = frame[list(inputs)].iloc[order]
        words = [c for c in x if not pd.api.types.is_numeric_dtype(x[c])]
        if any(x[c].nunique() > 50 for c in words):
            raise ValueError("Choose outside inputs that are numbers or have at most 50 categories.")
        x = pd.get_dummies(x, columns=words, dtype=float).astype(float)
        if not np.isfinite(x).all(axis=None) or not np.isin(np.arange(known, len(axis)), place).all():
            raise ValueError("Fill in every outside input, in past and future rows.")
        x = x.set_axis(place).reindex(np.arange(len(axis))).ffill().set_axis(axis)
    y = values[first:known]
    missing = np.isnan(y)
    if len(y) < 6 or missing.mean() > MAX_GAPS:
        raise ValueError(f"Provide at least six values, with at most {MAX_GAPS:.0%} of the periods missing.")
    for i in np.flatnonzero(missing):
        y[i] = 0 if gaps == "zero" else y[i - period if period and i >= period else i - 1]
    y = pd.Series(y, index=axis[first:known])
    return y, step, None if x is None else x.iloc[first:known], None if x is None else x.iloc[known:], missing


def _forecast(y, step, x, ahead, missing, horizon, period, folds, gaps):
    """Backtest the candidates on one series and forecast with the best."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
    first = len(y) - horizon * folds
    if first < max(6, 2 * period):
        raise ValueError("Leave six training rows and at least two seasons before the first backtest.")
    if x is not None and len(ahead) < horizon:
        raise ValueError(f"Outside inputs need to be known for the {horizon} periods being forecast. Add those rows "
                         f"with the inputs filled in and the value left blank. Found {len(ahead)}.")
    # A value that was filled in is no evidence, unless a missing period means that nothing happened.
    real = np.ones(len(y), bool) if gaps == "zero" else ~missing
    if not all(real[start:start+horizon].any() for start in range(first, len(y), horizon)):
        raise ValueError("One backtest covers missing periods only. Use a longer horizon or fewer backtests.")
    candidates = ["Last value", "Damped trend"]
    if period:
        candidates += ["Seasonal naive", "Holt-Winters"]
    if x is not None:
        candidates.append("Outside inputs")

    def design(rows, start):
        """Inputs, a trend and one column per phase of the season."""
        n = np.arange(start, start + len(rows))
        parts = [rows.to_numpy(float), n[:, None] / len(y)]
        if period:
            parts.append(np.eye(period)[n % period])
        return np.hstack(parts)

    def predict(name, start, later):
        train = y.iloc[:start].to_numpy()
        if name == "Last value":
            return np.repeat(train[-1], horizon)
        if name == "Seasonal naive":
            return np.resize(train[-period:], horizon)
        if name == "Outside inputs":
            from sklearn.linear_model import RidgeCV
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            past, train = design(x.iloc[:start], 0)[real[:start]], train[real[:start]]
            model = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 13))).fit(past, train)
            # What the inputs leave unexplained drifts, so its latest level is carried forward.
            rest = SimpleExpSmoothing(train - model.predict(past), initialization_method="estimated").fit().forecast(horizon)
            return model.predict(design(later, start)) + rest
        seasonal = {"seasonal": "add", "seasonal_periods": period} if name == "Holt-Winters" else {}
        fitted = ExponentialSmoothing(train, trend="add", damped_trend=True, **seasonal).fit()
        return np.asarray(fitted.forecast(horizon))

    scores, records = [], []
    for name in candidates:
        errors = []
        for start in range(first, len(y), horizon):
            actual, seen = y.iloc[start:start+horizon], real[start:start+horizon]
            pred = predict(name, start, None if x is None else x.iloc[start:start+horizon])
            if not np.isfinite(pred).all():
                raise ValueError(f"{name} produced nonfinite values. Check the series scale.")
            actual, pred = actual[seen], pred[seen]
            errors.append(float(np.mean(np.abs(pred - actual.to_numpy()))))
            records.extend((name, len(errors), y.index[start-1], t, v, p)
                           for (t, v), p in zip(actual.items(), pred))
        scores.append(dict(model=name, score=float(np.mean(errors)), folds=errors))
    scores.sort(key=lambda s: s["score"])
    values = predict(scores[0]["model"], len(y), None if x is None else ahead.iloc[:horizon])
    if not np.isfinite(values).all():
        raise ValueError("The final forecast is nonfinite. Check the series scale.")
    result = pd.DataFrame({"time": [y.index[-1] + step*i for i in range(1, horizon+1)], "forecast": values})
    backtests = pd.DataFrame(records, columns=["model","fold","origin","time","actual","prediction"])
    return dict(winner=scores[0]["model"], scores=scores, training=first, filled=int(missing.sum()), recent=y.tail(50).tolist(),
                preview=[[str(t), float(v)] for t, v in result.head(100).values.tolist()]), result, backtests


def _attempt(name, part, options, **rest):
    try:
        return name, *_forecast(*_series(part, *options), **rest)
    except ValueError as exc:
        return name, str(exc), None, None


def forecast(frame, folder, time, target, horizon=5, period=0, folds=3, series=None, inputs=(), gaps="repeat"):
    if not (1 <= horizon <= 1000 and 2 <= folds <= 10 and (period == 0 or 2 <= period <= 1000)):
        raise ValueError("Choose a horizon of 1–1000, 2–10 backtests and period 0 or 2–1000.")
    if gaps not in ("repeat", "zero"):
        raise ValueError("Choose repeat or zero for missing periods.")
    if set(inputs) - set(frame) or {time, target, series} & set(inputs) or len(set(inputs)) != len(inputs):
        raise ValueError("Choose outside inputs that differ from the time, value and series columns.")
    options, settings = (time, target, list(inputs), period, gaps), dict(horizon=horizon, period=period, folds=folds, gaps=gaps)
    if series:
        return _many(frame, folder, series, options, settings)
    found = _series(frame, *options)
    y = found[0]
    summary, result, backtests = _forecast(*found, **settings)
    result.to_csv(folder / "forecast.csv", index=False)
    backtests.to_csv(folder / "backtests.csv", index=False)
    season = []
    if period:
        for offset in range(period):
            season.append(float(y.iloc[offset:summary["training"]:period].mean()))
        pd.DataFrame({"phase": np.arange(period)+1, "mean": season}).to_csv(folder / "season.csv", index=False)
    return dict(task="forecast", metric="MAE", season=season, **summary)


def _many(frame, folder, series, options, settings):
    """Every series gets its own backtest and its own winner. Errors are pooled as a share of
    the actual total, because the series can have very different sizes."""
    if series not in frame or series in options[:2]:
        raise ValueError("Choose a series column that differs from the time and value columns.")
    parts = [(str(name), part) for name, part in frame.groupby(series, sort=True)]
    if not 1 <= len(parts) <= MAX_SERIES:
        raise ValueError(f"Choose a column with 1 to {MAX_SERIES} series. This one has {len(parts):,}.")
    # ponytail: series are fitted one by one, so they learn nothing from each other. A single
    # model over all of them would help when each history is short.
    done = joblib.Parallel(n_jobs=4 if len(parts) > 20 else 1)(
        joblib.delayed(_attempt)(name, part, options, **settings) for name, part in parts)
    kept = [row for row in done if row[2] is not None]
    skipped = [[name, reason] for name, reason, result, _ in done if result is None]
    unnamed = int(frame[series].isna().sum())
    if unnamed:
        skipped.append(["(no name)", f"{unnamed:,} rows name no series."])
    if not kept:
        raise ValueError(f"No series could be forecast. {skipped[0][0]}: {skipped[0][1]}")
    results = pd.concat([r.assign(series=n, model=s["winner"]) for n, s, r, _ in kept], ignore_index=True)
    tests = pd.concat([b.assign(series=n) for n, _, _, b in kept], ignore_index=True)
    results[["series", "time", "forecast", "model"]].to_csv(folder / "forecast.csv", index=False)
    tests[["series", *(c for c in tests if c != "series")]].to_csv(folder / "backtests.csv", index=False)
    total = lambda t: float((t.actual - t.prediction).abs().sum() / (t.actual.abs().sum() or 1) * 100)
    winners = {n: s["winner"] for n, s, _, _ in kept}
    scores = [dict(model="Best for each series", score=total(tests[tests.model == tests.series.map(winners)]))]
    scores += sorted((dict(model=m, score=total(t)) for m, t in tests.groupby("model")), key=lambda s: s["score"])
    return dict(task="forecast", metric="Error % of total", winner="Best for each series", scores=scores, season=[],
                filled=sum(s["filled"] for _, s, _, _ in kept),
                # Enough of each series to draw it. The files hold the rest.
                groups=[dict(s, name=n, preview=s["preview"][:40], recent=s["recent"][-40:]) for n, s, _, _ in kept],
                skipped=skipped)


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
