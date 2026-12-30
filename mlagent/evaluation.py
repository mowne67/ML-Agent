"""Local evaluation of saved validation predictions and packaged winners."""
from functools import cached_property
from itertools import combinations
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
from .serving import with_range


def cutoffs(positive, p):
    """[threshold, caught, false alarms, missed, correctly left alone] at every 0.01."""
    at = np.linspace(0, 1, 101).round(2)
    yes, no = np.sort(p[positive]), np.sort(p[~positive])
    tp, fp = len(yes) - np.searchsorted(yes, at), len(no) - np.searchsorted(no, at)
    return [[float(t), int(a), int(b), int(len(yes) - a), int(len(no) - b)] for t, a, b in zip(at, tp, fp)]


def points(x, y, limit=240):
    ix = np.linspace(0, len(x) - 1, min(limit, len(x)), dtype=int)
    return np.column_stack((x, y))[ix].tolist()


def stats(df, classify):
    if classify:
        return {"Accuracy": (df.actual == df.pred).mean(), "Errors": int((df.actual != df.pred).sum())}
    delta = df.pred.astype(float) - df.actual.astype(float)
    return {"MAE": delta.abs().mean(), "RMSE": np.sqrt((delta ** 2).mean()), "Mean bias": delta.mean()}


def bucket(values):
    """Quartiles for wide numeric columns, the length of free text, the eight most common values otherwise."""
    if not pd.api.types.is_numeric_dtype(values) and tools._kind(values) == "text":
        # No text comes twice, but a model is often worse on short or on long ones.
        words = values.astype("string").str.count(r"\S+")
        edges = np.unique(words.dropna().quantile([0, .25, .5, .75, 1]).round().astype(int))
        if len(edges) < 3:
            return words.map(lambda n: f"{n} words", na_action="ignore").fillna("(missing)").to_numpy()
        names = [f"{a if i == 0 else a + 1} to {b} words" for i, (a, b) in enumerate(zip(edges, edges[1:]))]
        return pd.cut(words.astype("Float64").astype(float), edges, labels=names, include_lowest=True).astype("string").fillna("(missing)").to_numpy()
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values) and values.nunique() > 10:
        out = pd.qcut(values, 4, duplicates="drop").astype("string")
    else:
        out = values.astype("string")
        out = out.where(out.isin(out.value_counts().index[:8]) | out.isna(), "(other)")
    return out.fillna("(missing)").to_numpy()


def isotonic(p, positive):
    """Map scores to observed rates. Fitted on out-of-fold scores only."""
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, positive)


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
        frame = load_frame(path, self.run["dataset_id"])
        if dataset_id(frame) != self.run["dataset_id"]:
            raise ValueError("The source has changed. Restore the original dataset to inspect inputs.")
        return frame.reset_index(drop=True)

    @cached_property
    def predictor(self):
        return tools.load_predictor(self.root)

    @cached_property
    def caught(self):
        """Where the outcome to catch sits among two classes: the second, unless the run chose the first."""
        k = tools.caught(self.run["profile"])
        return 1 if k is None else k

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

    def inputs(self, rows, names=None):
        """Source columns for saved validation rows, in the same order."""
        names = names or [c["name"] for c in self.schema["columns"]]
        return self.source.iloc[np.asarray(rows) - 1][names]

    def rebuilt(self, key):
        """Development rows, folds and the unfitted pipeline behind one candidate."""
        from .developer import attach, component_source, load_component, reference
        entry = next(e for e in self.run["experiments"] if e["id"] == int(key))
        X, y, folds, pipe = reference(self.run["config"], self.run["dataset_id"], entry["plan"])
        if entry.get("component"):
            part = component_source(self.run, entry["component"]["version"])
            attach(pipe, load_component(part["name"], part["source"])[0])
        return X, y, folds, pipe

    def entered(self, values):
        """One typed row from the text a person entered."""
        frame = pd.DataFrame([values]).replace("", np.nan)
        for spec in self.schema["columns"]:
            name = spec["name"]
            if spec["dtype"] == "numeric" and name in frame:
                frame[name] = pd.to_numeric(frame[name], errors="raise").astype(float)
            elif spec.get("categories") and name in frame:
                lookup = {str(v): v for v in spec["categories"]}
                frame[name] = frame[name].map(lambda v: lookup.get(str(v), v))
        return frame

    @cached_property
    def typical(self):
        """A filled-in row to start from, and what the model does with each input."""
        entry = next(e for e in self.run["experiments"] if e["id"] == self.run["winner"]["id"])
        # A local component replaces parts of the pipeline, so its plan does not say what it ignores.
        ignored = set() if entry.get("component") else set(entry["plan"]["drop_columns"])
        try:
            source = self.source
        except (ValueError, OSError, SystemExit):
            source = None
        weight = {r["column"]: r["importance"] for r in self.run.get("importances", [])}
        row, inputs = {}, []
        for spec in self.schema["columns"]:
            values = source[spec["name"]].dropna() if source is not None else pd.Series(dtype=object)
            whole = spec["dtype"] == "numeric" and len(values) > 0 and bool((values.astype(float) % 1 == 0).all())
            if spec["dtype"] == "numeric":
                middle = values.median() if len(values) else ((spec.get("min") or 0) + (spec.get("max") or 0)) / 2
                value = round(float(middle)) if whole else float(f"{float(middle):.4g}")
            elif spec.get("kind") or not len(values):
                value = spec.get("example") or (spec.get("categories") or [""])[0]
            else:
                counts = values.value_counts()
                value = tools._jsonable(next((v for v in counts.index if str(v).strip()), counts.index[0]))
            row[spec["name"]] = value
            inputs.append({**spec, "whole": whole, "ignored": spec["name"] in ignored, "weight": weight.get(spec["name"], 0)})
        # What matters most comes first, so a wide table opens on the inputs worth moving.
        return {"row": row, "inputs": sorted(inputs, key=lambda i: (i["ignored"], -i["weight"]))}

    def whatif(self, opts):
        """Score one edited row, and say what moves it away from a typical one."""
        frame = self.entered(opts["values"])
        warnings = tools.validate_X(frame, self.schema)
        result = self.explain({"values": opts["values"], "positive": True})
        spread = tools.run_range(self.root, self.run, self.schema)
        if spread:
            low, high = with_range([result["output"]], spread)
            result |= {"low": float(low[0]), "high": float(high[0])}
        return {**result, "warnings": warnings}

    def explain(self, opts):
        """Why the packaged model scored one row the way it did."""
        names = [c["name"] for c in self.schema["columns"]]
        if opts.get("row"):
            index = int(opts["row"])
            if not 1 <= index <= len(self.source):
                raise ValueError("Choose a row of the training table.")
            row = self.source.iloc[[index - 1]][names]
        else:
            row = self.entered(opts["values"])
            tools.validate_X(row, self.schema)
            row = row[names]
        model = self.predictor
        prediction = model.predict(row)[0]
        if hasattr(model, "predict_proba"):
            # A what-if follows one class, so the number moves smoothly when the prediction flips.
            k = self.caught if opts.get("positive") and len(model.classes_) == 2 else list(model.classes_).index(prediction)
            score, of = (lambda X: model.predict_proba(X)[:, k]), f"P({model.classes_[k]})"
        elif self.classify:
            score, of = (lambda X: (model.predict(X) == prediction).astype(float)), f"share predicted {prediction}"
        else:
            score, of = (lambda X: np.asarray(model.predict(X), dtype=float)), "prediction"
        # ponytail: one input at a time is swapped for values from 100 other rows, so
        # effects ignore interactions and do not add up to the prediction. Use exact
        # TreeSHAP per model family if additive attributions are needed.
        try:
            back = self.source[names].sample(min(100, len(self.source)), random_state=0)
        except (ValueError, OSError, SystemExit):
            if not opts.get("positive"):
                raise
            back = self.entered(self.typical["row"])[names]
        cols = names[:60]
        base = pd.concat([row] * len(back), ignore_index=True)
        parts = []
        for name in cols:
            part = base.copy()
            part[name] = back[name].to_numpy()
            parts.append(part)
        output = float(score(row)[0])
        effects = output - score(pd.concat(parts, ignore_index=True)).reshape(len(cols), len(back)).mean(axis=1)
        shown = json.loads(row.to_json(orient="records", double_precision=15))[0]
        # Inside a text, each word is taken out in turn. What the output loses is what the word brought.
        from .text import unspaced
        read = set(self.run.get("words", {}))
        words = []
        for name in read & set(names):
            text = row[name].iloc[0]
            if not isinstance(text, str) or unspaced([text]):
                continue
            tokens = text.split()
            unique = list(dict.fromkeys(tokens))[:80]
            trial = pd.concat([row] * len(unique), ignore_index=True)
            trial[name] = [" ".join(t for t in tokens if t != w) for w in unique]
            words += [{"name": name, "word": w, "effect": float(e)} for w, e in zip(unique, output - score(trial))]
        words = sorted((w for w in words if abs(w["effect"]) > 1e-9 * max(1, abs(output))), key=lambda w: -abs(w["effect"]))[:12]
        return {"prediction": prediction, "of": of, "output": output, "typical": float(score(back).mean()),
                "effects": [{"name": cols[i], "value": shown[cols[i]], "effect": float(effects[i])}
                            for i in np.argsort(-np.abs(effects))[:12] if abs(effects[i]) > 1e-9 * max(1, abs(output))],
                "skipped": len(names) - len(cols), **({"words": words} if read else {})}

    def slices(self, opts):
        """Groups of validation rows where the candidate is most wrong."""
        raw, _ = self.candidate(opts["id"])
        df = raw if len(raw) <= 50_000 else raw.sample(50_000, random_state=0)
        error = ((df.pred != df.actual) if self.classify else
                 (df.actual.astype(float) - df.pred.astype(float)).abs()).to_numpy(dtype=float)
        names = [c["name"] for c in self.schema["columns"]][:40]
        inputs = self.inputs(df.row)
        table = pd.DataFrame({name: bucket(inputs[name]) for name in names}).assign(**{"@error": error})
        overall, least = error.mean(), max(20, int(len(df) * .02))
        # ponytail: a group must sit two standard errors above the overall error, with
        # no correction for how many groups were searched. Confirm a finding on new rows.
        excess = lambda n, mean: (mean - overall) * n ** .5 / (error.std() or 1)

        def groups(keys):
            stat = table.groupby(keys)["@error"].agg(["size", "mean"])
            return [(key if isinstance(key, tuple) else (key,), n, mean)
                    for key, n, mean in stat.itertuples() if n >= least and excess(n, mean) >= 2]

        single = {(name, value): (n, mean) for name in names for (value,), n, mean in groups([name])}
        rank = lambda item: -excess(*item[1])
        found = {(key,): stat for key, stat in single.items()}
        # ponytail: pairs are searched only among the eight columns with the worst
        # single groups, so a pure interaction between two flat columns is missed.
        worst = list(dict.fromkeys(name for (name, _), _ in sorted(single.items(), key=rank)))[:8]
        for a, b in combinations(worst, 2):
            for (x, y), n, mean in groups([a, b]):
                parents = max(single.get((a, x), (0, overall))[1], single.get((b, y), (0, overall))[1])
                if mean >= parents * 1.1:
                    found[((a, x), (b, y))] = (n, mean)
        return {"metric": "Error rate" if self.classify else "Mean absolute error", "overall": overall,
                "rows": len(df), "least": least,
                "slices": [{"where": [list(part) for part in where], "rows": int(n), "error": mean,
                            "lift": mean / overall} for where, (n, mean) in sorted(found.items(), key=rank)[:12]]}

    def learning(self, opts):
        """Refit one candidate on growing shares of its training folds."""
        from sklearn.model_selection import learning_curve
        cfg = self.run["config"]
        metric = cfg["metric"]
        X, y, folds, pipe = self.rebuilt(opts["id"])
        sizes, train, valid = learning_curve(pipe, X, y, cv=folds[:3], error_score=np.nan,
                                             scoring=tools.scorer(metric, tools.caught(self.run["profile"])),
                                             train_sizes=[.1, .25, .5, .75, 1.0], shuffle=not cfg.get("time_col"),
                                             random_state=cfg["seed"])
        keep = ~np.isnan(valid).all(axis=1)
        if keep.sum() < 2:
            raise ValueError("Too few rows to fit this candidate on smaller samples.")
        sizes, train, valid = sizes[keep], train[keep], valid[keep]
        mean, fit = np.nanmean(valid, axis=1), np.nanmean(train, axis=1)
        gain, noise, gap = mean[-1] - mean[-2], float(np.nanstd(valid[-1])), fit[-1] - mean[-1]
        step = f"the last step from {sizes[-2]} to {sizes[-1]} rows"
        verdict = (f"Still improving: {step} gained {gain:.4g}, more than the fold spread ({noise:.4g}). "
                   "More rows are likely to help." if gain > noise else
                   f"Levelled off: {step} gained {gain:.4g} against a fold spread of {noise:.4g}. "
                   "More rows of the same kind are unlikely to help.")
        if gap > 3 * noise and gap > 0:
            verdict += f" Training is {gap:.4g} ahead of validation, so the model fits noise: regularise or simplify."
        sign = -1 if metric.startswith("neg_") else 1
        return {"metric": metric.removeprefix("neg_"), "sizes": sizes.tolist(), "train": (fit * sign).tolist(),
                "validation": (mean * sign).tolist(), "spread": np.nanstd(valid, axis=1).tolist(),
                "folds": len(folds[:3]), "verdict": verdict}

    def inspect(self, opts):
        raw, labels = self.candidate(opts["id"])
        df = raw.copy(deep=False)
        k = self.caught
        if opts.get("calibrate"):
            if not (self.classify and len(labels) == 2 and "p1" in df and df.fold.nunique() > 1):
                raise ValueError("Calibration needs saved probabilities for two classes.")
            # Each fold is mapped by a curve fitted on the other folds.
            positive, scores = (df.actual == labels[k]).to_numpy(), df[f"p{k}"].to_numpy()
            fixed = scores.copy()
            for fold in df.fold.unique():
                inside = (df.fold == fold).to_numpy()
                fixed[inside] = isotonic(scores[~inside], positive[~inside]).predict(scores[inside])
            df[f"p{k}"], df[f"p{1 - k}"] = fixed, 1 - fixed
        info = {"labels": labels, "caught": k, "total": len(raw)}
        if self.classify and len(labels) == 2 and "p1" in df and df.actual.nunique() == 2:
            # Every row counts here, whatever is filtered below: a cut-off belongs to the model, not to a view.
            info["cutoffs"] = cutoffs((df.actual == labels[k]).to_numpy(), df[f"p{k}"].to_numpy())
        for name, value in opts.get("where") or []:
            df = df[bucket(self.inputs(raw.row, [name])[name])[raw.row.isin(df.row)] == value]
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
        info["count"] = len(df)
        mode = opts.get("filter")
        if self.classify:
            if "p0" in df:
                probs = df[[f"p{i}" for i in range(len(labels))]].to_numpy()
                df["confidence"] = probs.max(axis=1)
                if len(labels) == 2:
                    info["binary"] = True
                    positive = df.actual == labels[k]
                    p = probs[:, k]
                    df["positive"] = p
                    if opts.get("threshold") is not None or opts.get("calibrate"):
                        choose = p >= float(.5 if opts.get("threshold") is None else opts["threshold"])
                        df["pred"] = np.where(choose, labels[k], labels[1 - k])
                        df["confidence"] = np.where(choose, p, 1 - p)
                    if positive.nunique() == 2:
                        x, y, _ = roc_curve(positive, p)
                        precision, recall, _ = precision_recall_curve(positive, p)
                        observed, expected = calibration_curve(positive, p, n_bins=10)
                        info["curves"] = {"ROC": points(x, y), "Precision–recall": points(recall, precision),
                                          "Calibration": points(expected, observed)}
                        info["auc"] = {"ROC AUC": roc_auc_score(positive, p),
                                       "Avg precision": average_precision_score(positive, p),
                                       "Brier score": float(((p - positive) ** 2).mean())}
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
        if batch:
            frame = tools.load_data(batch, tools.reads_numbers(self.schema)).drop(
                columns=[self.schema["target"], *self.schema.get("split_columns", [])], errors="ignore")
        else:
            frame = self.entered(opts["values"])
        warnings = tools.validate_X(frame, self.schema)
        out = pd.DataFrame({"prediction": self.predictor.predict(frame)})
        spread = tools.run_range(self.root, self.run, self.schema)
        if spread:
            out["low"], out["high"] = with_range(out.prediction, spread)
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
        if action == "typical":
            return self.typical
        if action in ("explain", "slices", "learning", "whatif"):
            return getattr(self, action)(opts)
        raise ValueError("Unknown evaluation action.")


if __name__ == "__main__":
    evaluation = Evaluation(sys.argv[1])
    for line in sys.stdin:
        try:
            result = evaluation.request(json.loads(line))
            print(json.dumps({"data": result}, default=tools._jsonable, allow_nan=False), flush=True)
        except (Exception, SystemExit) as exc:
            print(json.dumps({"error": str(exc)[:1500] or "Evaluation failed."}), flush=True)
