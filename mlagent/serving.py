"""Self-contained inference runtime, also shipped in exported deployments."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify(folder, hashes):
    for name, expected in hashes.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Snapshot is missing or changed ({name}). Register a new version.")


def as_text(value):
    """A number as a table writes it, so 20, 20.0 and "20" mean the same to a model that learned the column as text."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        return value
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def table(rows, schema):
    """The records of one request as a frame. What is wrong with them is said by field name."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 1000:
        raise ValueError("Send an object with a rows array of 1–1000 records.")
    specs = {c["name"]: c for c in schema["columns"]}
    spare = {schema.get("target"), *schema.get("split_columns", [])} - specs.keys()
    ignored = []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Row {i} is not an object of field names and values.")
        missing = [name for name, c in specs.items() if c["used"] and name not in row]
        if missing:
            raise ValueError(f"Row {i} is missing {', '.join(missing)}. Send null for a value you do not have.")
        unknown = [name for name in row if name not in specs and name not in spare]
        if unknown:
            raise ValueError(f"Row {i} has fields the model does not know: {', '.join(unknown)}. GET /schema lists the names.")
        nested = [name for name, value in row.items() if isinstance(value, (dict, list))]
        if nested:
            raise ValueError(f"Row {i}: {', '.join(nested)} must be a single value or null.")
        ignored += [name for name in row if name in spare and name not in ignored]
    notes = [f"{name} is not an input of this model and was ignored" for name in ignored]
    return pd.DataFrame(rows).drop(columns=ignored), notes


def prepare(frame, schema):
    specs = {c["name"]: c for c in schema["columns"]}
    required = {name for name, col in specs.items() if col["used"]}
    missing, extra = sorted(required - set(frame)), sorted(set(frame) - specs.keys())
    if missing or extra:
        raise ValueError(f"Schema changed. Missing columns {missing}. Unexpected columns {extra}.")
    if frame.empty:
        raise ValueError("Provide at least one row.")
    frame = frame.reindex(columns=list(specs))
    warnings = []
    for name, spec in specs.items():
        if not spec["used"]:
            continue
        values = frame[name]
        if spec["dtype"] == "numeric":
            try:
                if not pd.api.types.is_numeric_dtype(values):   # an empty cell is a missing number
                    values = values.map(lambda v: np.nan if isinstance(v, str) and not v.strip() else v)
                values = pd.to_numeric(values, errors="raise").astype(float)
                if np.isinf(values).any():
                    raise ValueError()
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{name} requires finite numbers or null.") from None
            if spec.get("min") is not None and ((values < spec["min"]) | (values > spec["max"])).any():
                warnings.append(f"{name} outside training range")
        else:
            values = values.astype(object).where(values.notna(), np.nan)
            if spec.get("categories"):
                lookup = {str(v): v for v in spec["categories"]}
                worded = all(isinstance(v, str) for v in spec["categories"])
                values = values.map(lambda v: lookup.get(str(v), lookup.get(as_text(v), as_text(v) if worded else v)))
                if not values.dropna().isin(spec["categories"]).all():
                    warnings.append(f"{name} has unseen categories")
            elif not spec.get("kind"):
                values = values.map(as_text)
        if not spec["nullable"] and values.isna().any():
            warnings.append(f"{name} has new missing values")
        frame[name] = values
    return frame, warnings


def distribution(series, spec):
    data = series.dropna()
    if "edges" in spec:
        counts = np.bincount(np.searchsorted(spec["edges"], data, side="right"),
                             minlength=len(spec["edges"]) + 1).tolist()
    else:
        freq = data.astype(str).value_counts()
        counts = [int(freq.get(k, 0)) for k in spec["keys"]]
        counts.append(len(data) - sum(counts))
    return counts + [len(series) - len(data)]


def signals(frame, predictions, schema):
    for col in schema["columns"]:
        if col["used"] and not col.get("kind"):   # dates and free text are always new
            yield col["name"], frame[col["name"]], col["dtype"] == "numeric"
    yield None, pd.Series(predictions), schema["task"] == "regression"


def baseline(frame, predictions, schema):
    result = []
    for name, series, numeric in signals(frame, predictions, schema):
        values = series.dropna()
        spec = {"name": name}
        if numeric:
            edges = np.unique(np.quantile(values, np.linspace(0, 1, 11))) if len(values) else []
            spec["edges"] = [float(v) for v in edges]
        else:
            spec["keys"] = values.astype(str).value_counts().head(32).index.tolist()
        spec["counts"] = distribution(series, spec)
        result.append(spec)
    return result


def observe(frame, predictions, schema, reference):
    if not reference:
        return []
    pairs = zip(signals(frame, predictions, schema), reference, strict=True)
    return [distribution(series, spec) for (_, series, _), spec in pairs]


def compare(reference, counts):
    changes = []
    for spec, hist in zip(reference, counts):
        before = np.array(spec["counts"]) / sum(spec["counts"])
        after = np.array(hist) / sum(hist)
        changes.append({"name": spec["name"], "shift": float(np.abs(before - after).sum() / 2),
                        "missing": float(after[-1]), "prior": float(before[-1])})
    return sorted(changes, key=lambda x: -x["shift"])


def with_range(pred, spread: dict):
    """The low and high end of each prediction, from validation rows predicted about the same."""
    pred = np.asarray(pred, float)
    bands = np.array(spread.get("bands") or [[np.inf, spread["low"], spread["high"]]])
    at = np.minimum(np.searchsorted(bands[:, 0], pred), len(bands) - 1)
    return pred + bands[at, 1], pred + bands[at, 2]


class Runtime:
    def __init__(self, folder, hashes):
        verify(folder, hashes)
        self.model = joblib.load(folder / "predictor.joblib")
        self.schema = json.loads((folder / "schema.json").read_text())
        self.reference = json.loads((folder / "baseline.json").read_text())
        self.lock = threading.Lock()
        # Of two classes, the one a chance is about. Versions from before it was saved know it from their cut-off.
        classes = [str(c) for c in getattr(self.model, "classes_", [])]
        self.outcome = None
        if len(classes) == 2 and hasattr(self.model, "predict_proba"):
            self.outcome = self.schema.get("outcome") or classes[getattr(self.model, "positive", 1)]
            self.at = classes.index(self.outcome)

    def score(self, frame):
        clean, warnings = prepare(frame, self.schema)
        with self.lock:
            predictions = self.model.predict(clean)
            out = pd.DataFrame({"prediction": predictions})
            spread = self.schema.get("range")
            if spread:
                out["low"], out["high"] = with_range(predictions, spread)
            if hasattr(self.model, "predict_proba"):
                # Of the predicted class, which a reviewed threshold can move off the largest.
                p = self.model.predict_proba(clean)
                out["confidence"] = p[np.arange(len(p)), np.searchsorted(self.model.classes_, predictions)]
                if self.outcome is not None:
                    out["probability"] = p[:, self.at]
        return out, warnings, observe(clean, predictions, self.schema, self.reference)


def answer(runtime, out, warnings):
    """`probability` is the chance of `outcome`. `confidence` is about whatever was predicted."""
    return {"results": json.loads(out.to_json(orient="records", double_precision=15)), "warnings": warnings,
            **({"outcome": runtime.outcome} if runtime.outcome is not None else {})}


def application(runtime, token, record=None):
    from starlette.concurrency import run_in_threadpool

    if not token or len(token) < 24:
        raise ValueError("Set MLAGENT_TOKEN to a random token of at least 24 characters.")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def authorize(request):
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(),
                                   ("Bearer " + token).encode()):
            raise HTTPException(401, "Bearer token required.")

    @app.get("/")
    @app.get("/health")
    def health():
        return {"status": "ready", "endpoint": "POST /predict"}

    @app.get("/schema")
    def schema(request: Request):
        authorize(request)
        return runtime.schema

    @app.post("/predict")
    async def predict(request: Request):
        authorize(request)
        started = time.perf_counter()
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > 2_000_000:
                raise HTTPException(413, "Maximum request size is 2 MB.")
            body.extend(part)
        try:
            obj = json.loads(body)
            frame, notes = table(obj.get("rows") if isinstance(obj, dict) else None, runtime.schema)
            out, warnings, counts = await run_in_threadpool(runtime.score, frame)
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            if record:
                record(0, [], 0, 0)
            raise HTTPException(422, str(exc)[:400]) from None
        if record:
            record(len(out), counts, (time.perf_counter() - started) * 1000, len(warnings))
        return answer(runtime, out, notes + warnings)

    return app


def create_app():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text())
    return application(Runtime(root, manifest["hashes"]), os.environ.get("MLAGENT_TOKEN"))
