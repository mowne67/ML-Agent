"""Local evaluation of saved validation predictions and packaged winners."""
from functools import cached_property
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (confusion_matrix, precision_recall_curve, roc_curve,
                             roc_auc_score, average_precision_score)

from . import tools
from .cli import load_frame
from .persistence import dataset_id


def points(x, y, limit=240):
    ix = np.linspace(0, len(x) - 1, min(limit, len(x)), dtype=int)
    return np.column_stack((x, y))[ix].tolist()


def stats(df, classify):
    if classify:
        return {"Accuracy": (df.actual == df.pred).mean(), "Errors": int((df.actual != df.pred).sum())}
    delta = df.pred.astype(float) - df.actual.astype(float)
    return {"MAE": delta.abs().mean(), "RMSE": np.sqrt((delta ** 2).mean()), "Mean bias": delta.mean()}


class Evaluation:
    def __init__(self, folder):
        self.root = Path(folder)
        self.run = json.loads((self.root / "run.json").read_text())
        self.schema = json.loads((self.root / "schema.json").read_text())
        self.classify = self.schema["task"] == "classification"
        self.cache = {}

    @cached_property
    def source(self):
        path = self.run["config"].get("data")
        if not path:
            raise ValueError("The original data path was not recorded.")
        frame = load_frame(path)
        if dataset_id(frame) != self.run["dataset_id"]:
            raise ValueError("The source has changed. Restore the original dataset to inspect inputs.")
        return frame.reset_index(drop=True)

    @cached_property
    def predictor(self):
        return tools.load_predictor(self.root)

    def candidate(self, key):
        key = int(key)
        entry = next((e for e in self.run["experiments"] if e["id"] == key and e.get("oof")), None)
        if not entry:
            raise ValueError("Re-run training to record validation predictions for this candidate.")
        if key not in self.cache:
            if len(self.cache) >= 2:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = pd.read_parquet(self.root / f"oof-{key}.parquet")
        return self.cache[key], entry["oof"]["labels"]

    def inspect(self, opts):
        raw, labels = self.candidate(opts["id"])
        df = raw.copy(deep=False)
        compare = opts.get("compare")
        if compare:
            other, _ = self.candidate(compare)
            if not df[["row", "fold", "actual"]].equals(other[["row", "fold", "actual"]]):
                raise ValueError("Validation rows or folds differ between these candidates.")
            df["other"] = other.pred
        if opts.get("fold"):
            df = df[df.fold == int(opts["fold"])].copy()
        if df.empty:
            raise ValueError("No validation rows in this fold.")
        info = {"labels": labels, "count": len(df), "total": len(raw)}
        mode = opts.get("filter")
        if self.classify:
            if "p0" in df:
                probs = df[[f"p{i}" for i in range(len(labels))]].to_numpy()
                df["confidence"] = probs.max(axis=1)
                if len(labels) == 2:
                    info["binary"] = True
                    positive = df.actual == labels[1]
                    p = probs[:, 1]
                    df["positive"] = p
                    if opts.get("threshold") is not None:
                        choose = p >= float(opts["threshold"])
                        df["pred"] = np.where(choose, labels[1], labels[0])
                        df["confidence"] = np.where(choose, p, 1 - p)
                    if positive.nunique() == 2:
                        x, y, _ = roc_curve(positive, p)
                        precision, recall, _ = precision_recall_curve(positive, p)
                        observed, expected = calibration_curve(positive, p, n_bins=10)
                        info["curves"] = {"ROC": points(x, y), "Precision–recall": points(recall, precision),
                                          "Calibration": points(expected, observed)}
                        info["auc"] = {"ROC AUC": roc_auc_score(positive, p),
                                       "Avg precision": average_precision_score(positive, p)}
            if len(labels) <= 60:
                info["matrix"] = confusion_matrix(df.actual, df.pred, labels=labels).tolist()
            df["error"] = (df.pred != df.actual).astype(int)
        else:
            df["residual"] = df.actual.astype(float) - df.pred.astype(float)
            df["error"] = df.residual.abs()
            info["scatter"] = points(df.actual, df.pred, 600)
            bins, edges = np.histogram(df.residual, bins=20)
            info["hist"] = [edges.tolist(), bins.tolist()]
        info["metrics"] = stats(df, self.classify)
        if compare:
            alt = df.assign(pred=df.other)
            info["alternative"] = stats(alt, self.classify)
            info["difference"] = (df.pred != df.other).mean() if self.classify else (
                df.pred.astype(float) - df.other.astype(float)).abs().mean()
        group = opts.get("group")
        if group:
            values = df.actual if group == "@target" else self.source.iloc[df.row.to_numpy()-1][group[1:]].set_axis(df.index)
            if pd.api.types.is_numeric_dtype(values) and values.nunique() > 10:
                values = pd.qcut(values, 5, duplicates="drop")
            groups = df.groupby(values.astype("string").fillna("(missing)"), sort=False)
            common = set(groups.size().nlargest(12).index)
            info["groups"] = [[str(k), len(g), next(iter(stats(g, self.classify).values()))]
                              for k, g in groups if k in common]
        if mode == "errors":
            df = df[df.error > 0]
        elif mode == "different" and compare:
            df = df[df.pred != df.other]
        elif mode in ("over", "under") and not self.classify:
            df = df[df.residual < 0 if mode == "over" else df.residual > 0]
        elif mode == "cell":
            df = df[(df.actual == labels[int(opts["actual"])]) & (df.pred == labels[int(opts["pred"])])]
        if opts.get("row"):
            df = df[df.row == int(opts["row"])]
        cols = [k for k in ("row", "fold", "actual", "pred", "other", "confidence", "positive", "residual") if k in df]
        sort = ["error"] + (["confidence"] if "confidence" in df else [])
        start = max(0, int(opts.get("offset", 0)))
        page = df.sort_values(sort, ascending=False, kind="stable").iloc[start:start+30]
        return dict(info, matched=len(df), columns=cols, rows=page[cols].to_dict("records"))

    def predict(self, opts):
        batch = opts.get("input")
        cols = self.schema["columns"]
        if batch:
            frame = tools.load_data(batch).drop(columns=[self.schema["target"], *self.schema.get("split_columns", [])],
                                                 errors="ignore")
        else:
            frame = pd.DataFrame([opts["values"]]).replace("", np.nan)
            for spec in cols:
                name = spec["name"]
                if spec["dtype"] == "numeric" and name in frame:
                    frame[name] = pd.to_numeric(frame[name], errors="raise").astype(float)
                elif spec.get("categories") and name in frame:
                    lookup = {str(v): v for v in spec["categories"]}
                    frame[name] = frame[name].map(lambda v: lookup.get(str(v), v))
        warnings = tools.validate_X(frame, self.schema)
        out = pd.DataFrame({"prediction": self.predictor.predict(frame)})
        if hasattr(self.predictor, "predict_proba"):
            p = self.predictor.predict_proba(frame)
            out["confidence"] = p.max(axis=1)
            for i, label in enumerate(self.predictor.classes_):
                out[f"P({label})"] = p[:, i]
        if batch:
            dest = Path(opts["output"])
            if dest.resolve() == Path(batch).resolve():
                raise ValueError("Choose a different output file.")
            if dest.suffix.lower() not in {".csv", ".parquet"}:
                raise ValueError("Choose CSV or Parquet.")
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                staged = Path(tmp) / dest.name
                if dest.suffix.lower() == ".parquet":
                    out.to_parquet(staged, index=False)
                else:
                    out.to_csv(staged, index=False)
                staged.replace(dest)
        return dict(rows=len(out), preview=out.head(5).to_dict("records"), warnings=warnings)

    def request(self, opts):
        action = opts["action"]
        if action == "inspect":
            return self.inspect(opts)
        if action == "schema":
            return self.schema
        if action == "row":
            frame, _ = self.candidate(opts["id"])
            row = int(opts["row"])
            if row not in frame.row.values:
                raise ValueError("Choose a validation row.")
            return json.loads(self.source.iloc[[row-1]][[c["name"] for c in self.schema["columns"]]]
                              .to_json(orient="records", double_precision=15))[0]
        if action == "predict":
            return self.predict(opts)
        raise ValueError("Unknown evaluation action.")


if __name__ == "__main__":
    evaluation = Evaluation(sys.argv[1])
    for line in sys.stdin:
        try:
            result = evaluation.request(json.loads(line))
            print(json.dumps({"data": result}, default=tools._jsonable, allow_nan=False), flush=True)
        except (Exception, SystemExit) as exc:
            print(json.dumps({"error": str(exc)[:1500] or "Evaluation failed."}), flush=True)
