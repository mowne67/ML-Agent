"""Project-owned model snapshots, review history and local deployment lifecycle."""
from __future__ import annotations

import json
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from itertools import accumulate
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
import uvicorn

from . import checks, reproduce, serving, tools
from .cli import load_frame
from .persistence import dataset_id, run_lease, write_json
from .serving import Runtime, compare, digest, now, prepare, verify


def read(path, default=None):
    if not path.exists() and default is not None:
        return default
    return json.loads(path.read_text())


def example(schema, baseline=()):
    """One ordinary row to try: the middle of each number and the most common category in training."""
    seen, row = {b["name"]: b for b in baseline}, {}
    for c in schema["columns"]:
        if not c["used"]:
            continue
        spec = seen.get(c["name"], {})
        if c["dtype"] == "numeric" and spec.get("edges"):
            counts = spec["counts"][:-1]   # the last one counts missing values
            half = next(i for i, total in enumerate(accumulate(counts)) if 2 * total >= sum(counts))
            value = float(f"{spec['edges'][max(half - 1, 0)]:.6g}")
        elif c["dtype"] == "numeric":
            low, high = c.get("min"), c.get("max")
            value = 0 if low is None else (low + high) / 2
            value = round(value) if low is not None and float(low).is_integer() and float(high).is_integer() else value
        else:
            known = [*([c["example"]] if c.get("example") else []), *spec.get("keys", []), *(c.get("categories") or [])]
            value = next((v for v in known if str(v).strip()), "example")
        row[c["name"]] = value
    return {"rows": [row]}


def training_reference(record, schema, folder):
    source = record["config"].get("data")
    if not source or source.startswith("kaggle:"):
        return [], "Original local training data unavailable."
    if not source.startswith("demo:") and not Path(source).is_file():
        return [], "Source file is unavailable."
    frame = load_frame(source, record.get("dataset_id"))
    if dataset_id(frame) != record.get("dataset_id"):
        return [], "Source fingerprint changed. Drift comparison disabled."
    features, _ = prepare(frame[[c["name"] for c in schema["columns"]]], schema)
    predictions = joblib.load(folder / "predictor.joblib").predict(features)
    return serving.baseline(features, predictions, schema), ""


def facts(run):
    """What the project checks read from one completed run."""
    run = Path(run)
    record, schema = read(run / "run.json"), read(run / "schema.json")
    if record.get("status") != "completed" or not record.get("winner"):
        raise ValueError("Choose a completed run with a packaged winner.")
    entry = next(e for e in record["experiments"] if e["id"] == record["winner"]["id"])
    return dict(metric=record["config"]["metric"], task=schema["task"], score=entry["score"],
                folds=entry["fold_scores"], partitions=(record.get("partitions") or {}).get("validation"),
                latency=entry["predict_ms_per_1k_rows"], size=(run / "predictor.joblib").stat().st_size,
                columns={c["name"]: c["dtype"] for c in schema["columns"]
                         if c["name"] not in entry["plan"]["drop_columns"]},
                folder=str(run.resolve()), winner=entry["id"])


def decided(run, folder, record, schema, decision):
    """Wrap the registered copy in the reviewed threshold and calibration."""
    from .evaluation import isotonic
    from .models import Decided

    threshold, calibrate = float(decision.get("threshold", .5)), bool(decision.get("calibrate"))
    model = joblib.load(folder / "predictor.joblib")
    if schema["task"] != "classification" or len(model.classes_) != 2 or not hasattr(model, "predict_proba"):
        raise ValueError("A threshold needs a two-class model with probabilities.")
    if not 0 <= threshold <= 1:
        raise ValueError("Choose a threshold between 0 and 1.")
    curve, k = None, tools.caught(record["profile"])
    k = 1 if k is None else k   # the cut-off was chosen for this class
    if calibrate:
        # Only predictions the model made for rows it had not seen.
        saved = pd.read_parquet(run / f"oof-{record['winner']['id']}.parquet")
        curve = isotonic(saved[f"p{k}"].to_numpy(), (saved.actual == model.classes_[k]).to_numpy())
    tools.dump(Decided(model, threshold, curve, k), folder / "predictor.joblib", by_value=schema.get("model") == "custom")
    # Named only when the run chose it, so a version says what its threshold is on.
    chosen = record["profile"].get("positive")
    return {"threshold": threshold, "calibrate": calibrate, **({"outcome": chosen} if chosen else {})}


def report(reference, stats):
    rows = stats.get("rows", 0)
    changes = compare(reference, stats.get("counts", []))
    moved = [c["name"] or "Predictions" for c in changes
             if c["shift"] >= 0.2 or c["missing"] - c["prior"] >= 0.1] if rows >= 50 else []
    if not changes:
        advice = "No distribution comparison available."
    elif rows < 50:
        advice = "Collect at least 50 rows before interpreting distribution changes."
    elif moved:
        advice = "Investigate changes and check labeled performance before retraining."
    else:
        advice = "No large distribution changes at the current thresholds."
    return {**{k: v for k, v in stats.items() if k != "counts"}, "rows": rows,
            "changes": changes, "advice": advice, "moved": moved, "alert": bool(moved)}


def performance(target, out, task):
    labeled = target.notna()
    if not labeled.any():
        return None
    y, pred = target[labeled], out.prediction[labeled]
    if task == "regression":
        error = (pd.to_numeric(y, errors="raise") - pred).abs()
        return dict(metric="MAE", value=float(error.mean()), rows=len(y))
    if pd.api.types.is_numeric_dtype(pred):
        y = pd.to_numeric(y, errors="raise")
    else:
        y, pred = y.astype(str), pred.astype(str)
    return dict(metric="Accuracy", value=float((y == pred).mean()), rows=len(y))


def atomic_output(dest, writer):
    dest = Path(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        writer(staged)
        staged.replace(dest)


class Registry:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "registry.json"
        self.live = None
        self.lock = threading.Lock()

    def versions(self):
        return read(self.index, [])

    @staticmethod
    def find(versions, key):
        for v in versions:
            if v["id"] == key:
                return v
        raise ValueError("Choose a registered version in this project.")

    def rules(self):
        return read(self.root / "checks.json", [])

    def verdict(self, about, versions, name, key=None):
        """Judge one model against the project's checks and the production version of its name."""
        rules = self.rules()
        if not about:
            return [{"rule": "Project checks", "status": "skip",
                     "detail": "Registered before checks existed. Register the run again to check it."}] if rules else []
        current = next((v for v in versions if v["stage"] == "production" and v["id"] != key and v.get("facts")
                        and v["name"].casefold() == (name or "").casefold()), None)
        opened = []

        def groups(column):
            from .evaluation import Evaluation
            opened[:] = opened or [Evaluation(about["folder"])]
            return opened[0].inspect({"id": about["winner"], "group": ":" + column})["groups"]

        return checks.run(rules, about, current and current["facts"], groups)

    def assess(self, run, name=None):
        """The checks for a run that is not registered yet."""
        versions = self.versions()
        names = {v["name"] for v in versions}
        return self.verdict(facts(run), versions, name or (names.pop() if len(names) == 1 else None))

    def register(self, run, name, note, decision=None):
        run = Path(run)
        name = name.strip()
        if not name or len(name) > 80:
            raise ValueError("Enter a model name of up to 80 characters.")
        if not run.is_dir() or run.is_symlink():
            raise ValueError("Invalid run folder.")
        record = read(run / "run.json")
        if record.get("status") != "completed" or not record.get("winner"):
            raise ValueError("Choose a completed run with a packaged winner.")
        proof = record.get("evidence")
        if proof:
            _, _, checks = reproduce.check_run(run)
            failed = [name for name, status in checks.items() if status != "matched"]
            if failed:
                raise ValueError("Run integrity check failed for " + ", ".join(failed))
        schema = read(run / "schema.json")
        winner = record["winner"]
        plan = next(e["plan"] for e in record["experiments"] if e["id"] == winner["id"])
        for c in schema["columns"]:
            c["used"] = c["name"] not in plan["drop_columns"]
        if named := tools.outcomes(record["profile"]):
            k = tools.caught(record["profile"])
            schema["outcome"] = named[1 if k is None else k]
        spread = tools.run_range(run, record, schema)
        if spread:
            schema["range"] = spread
        with run_lease(self.root):
            versions = self.versions()
            group = [v for v in versions if v["name"].casefold() == name.casefold()]
            if group:
                name = group[0]["name"]
                # A run that tried more models can come back with another winner.
                def cut(d):
                    return d and (float(d.get("threshold", .5)), bool(d.get("calibrate")))
                if any(v["run"] == run.name and v["winner"]["id"] == winner["id"] and cut(v.get("decision")) == cut(decision)
                       for v in group):
                    raise ValueError("This run is already registered under that model name, with the same cut-off.")
                if (group[0]["target"], group[0]["task"]) != (schema["target"], schema["task"]):
                    raise ValueError("Choose a new model name for a different target or task.")
            key = uuid4().hex
            folder = self.root / key
            folder.mkdir()
            try:
                for filename in ("predictor.joblib", "requirements.lock"):
                    src = run / filename
                    if src.is_symlink() or not src.is_file():
                        raise ValueError(f"Missing or invalid artifact {filename}.")
                    shutil.copyfile(src, folder / filename)
                    if proof and digest(folder / filename) != proof["files"][filename]:
                        raise ValueError(f"File changed during registration: {filename}")
                write_json(folder / "schema.json", schema)
                choice = decided(run, folder, record, schema, decision) if decision else None
                baseline, reason = training_reference(record, schema, folder)
                write_json(folder / "baseline.json", baseline)
                env = read(run / "recipe.json", {}).get("environment", {})
                entry = dict(id=key, name=name, version=len(group) + 1, stage="candidate", run=run.name,
                             fingerprint=proof["spec"] if proof else None, replay=record.get("replay"),
                             parent=record["config"].get("parent_run"), dataset=record.get("dataset_id"),
                             task=schema["task"], target=schema["target"], winner=winner, plan=plan,
                             holdout=record.get("holdout"), environment=env, source=record["config"].get("data"),
                             size=(folder / "predictor.joblib").stat().st_size, baselineNote=reason,
                             created=now(), history=[dict(at=now(), action="register", note=note)],
                             hashes={p.name: digest(p) for p in folder.iterdir()})
                entry["facts"] = {**facts(run), "size": entry["size"]}
                if choice:
                    entry["decision"] = choice
                entry["checks"] = self.verdict(entry["facts"], versions, name, key)
                write_json(self.index, [entry, *versions])
            except BaseException:
                shutil.rmtree(folder)
                raise
            return key

    def transition(self, key, action, note):
        with run_lease(self.root):
            versions = self.versions()
            v = self.find(versions, key)
            group = [row for row in versions if row["name"] == v["name"]]
            current = next((row for row in group if row["stage"] == "production"), None)
            if action == "rollback":
                if current != v or not v.get("previous"):
                    raise ValueError("No previous production version.")
                v = self.find(group, v["previous"])
            choices = {"candidate": {"approve": "approved", "archive": "archived"},
                       "approved": {"promote": "production", "rollback": "production", "archive": "archived"},
                       "archived": {"restore": "candidate"}, "production": {"retire": "archived"}}
            stage = choices[v["stage"]].get(action)
            if not stage:
                raise ValueError("This change requires an eligible version. Restore and approve archived versions first.")
            if action not in ("archive", "retire"):
                verify(self.root / v["id"], v["hashes"])
            if action == "promote":
                # Judged again here: the rules or the production version may have changed.
                v["checks"] = self.verdict(v.get("facts"), versions, v["name"], v["id"])
                failed = [c["rule"] for c in v["checks"] if c["status"] == "fail"]
                if failed:
                    write_json(self.index, versions)
                    raise ValueError("Checks failed: " + "; ".join(failed)
                                     + ". Train a model that passes, or change the project checks.")
            if current and (stage == "production" or action == "retire"):
                if self.live and self.live["id"] == current["id"]:
                    self.stop()
                if stage == "production":
                    current["stage"] = "approved"
                    current["history"].append(dict(at=now(), action="superseded", note=f"Replaced by v{v['version']}"))
                    v["previous"] = current["id"]
            v["stage"] = stage
            v["history"].append(dict(at=now(), action=action, note=note))
            if stage == "production" or action == "retire":
                # Results that compared against the old production version are stale.
                for row in group:
                    if row is not v:
                        row.pop("checks", None)
            write_json(self.index, versions)
            return v["id"]

    def recheck(self, key=None, rules=None):
        """Store fresh results for one version. New rules clear every stored result."""
        with run_lease(self.root):
            versions = self.versions()
            if rules is not None:
                write_json(self.root / "checks.json", checks.validate(rules))
                for v in versions:
                    v.pop("checks", None)
            if key:
                v = self.find(versions, key)
                v["checks"] = self.verdict(v.get("facts"), versions, v["name"], key)
            write_json(self.index, versions)

    def history(self, versions, name):
        """Every batch check of one model, oldest first, across its versions."""
        checked = []
        for v in versions:
            path = self.root / v["id"] / "history.jsonl"
            if v["name"] != name or not path.exists():
                continue
            for line in path.read_text().splitlines():
                try:
                    checked.append({**json.loads(line), "version": v["version"]})
                except ValueError:   # a crash can cut the last line short
                    continue
        return sorted(checked, key=lambda c: c["at"])

    def runtime(self, v):
        return Runtime(self.root / v["id"], v["hashes"])

    def record(self, folder, rows, counts, ms, warnings):
        with self.lock:
            path = folder / "traffic.json"
            stats = read(path, dict(requests=0, rows=0, errors=0, warnings=0, elapsed=0, counts=[]))
            stats["requests"] += 1
            stats["rows"] += rows
            stats["warnings"] += warnings
            stats["elapsed"] += ms
            stats["errors"] += int(not rows)
            stats["last"] = now()
            if counts:
                stats["counts"] = [[a + b for a, b in zip(old, new, strict=True)]
                                   for old, new in zip(stats["counts"], counts, strict=True)] if stats["counts"] else counts
            write_json(path, stats)

    def start(self, v):
        if v["stage"] != "production":
            raise ValueError("Approve and promote this version first.")
        if self.live:
            raise ValueError("Stop the current project server first.")
        token = secrets.token_urlsafe(32)
        folder = self.root / v["id"]
        app = serving.application(self.runtime(v), token, lambda *args: self.record(folder, *args))
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error", proxy_headers=False,
                                                timeout_graceful_shutdown=3))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        for _ in range(500):
            if server.started:
                self.live = dict(id=v["id"], url=url, token=token, server=server, thread=thread)
                # For the assistant, which is told where the server is and never its token.
                write_json(self.root / "live.json", {"id": v["id"], "url": url})
                return
            if not thread.is_alive():
                break
            time.sleep(.01)
        server.should_exit = True
        sock.close()
        raise ValueError("The inference server did not start.")

    def stop(self):
        if self.live:
            self.live["server"].should_exit = True
            self.live["thread"].join(timeout=6)
            if self.live["thread"].is_alive():
                raise ValueError("Server still stopping. Try again.")
            self.live = None
            (self.root / "live.json").unlink(missing_ok=True)

    def go_live(self, key, note):
        """From a registered version to a running server. Each step keeps its own checks."""
        stage = self.find(self.versions(), key)["stage"]
        for step in {"candidate": ("approve", "promote"), "approved": ("promote",)}.get(stage, ()):
            self.transition(key, step, note)
        if self.live and self.live["id"] != key:
            self.stop()
        if not self.live:
            self.start(self.find(self.versions(), key))

    def serving(self):
        """Where another process can find the running server, or None. A crash leaves the file behind, so the server is asked."""
        where = read(self.root / "live.json", {})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(where["url"] + "/health", timeout=2) as reply:
                return where if json.load(reply).get("status") == "ready" else None
        except (KeyError, OSError, ValueError):
            return None

    def test(self, key, body):
        if not self.live or self.live["id"] != key:
            raise ValueError("Start this version first.")
        req = urllib.request.Request(self.live["url"] + "/predict", data=body.encode(),
                                     headers={"Authorization": "Bearer " + self.live["token"],
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise ValueError(json.load(exc)["detail"]) from None

    def batch(self, v, opts):
        source = Path(opts["input"])
        runtime = self.runtime(v)
        schema = runtime.schema
        frame = tools.load_data(source, tools.reads_numbers(schema)).reset_index(drop=True)
        x = frame.drop(columns=[schema["target"], *schema.get("split_columns", [])], errors="ignore")
        out, warnings, counts = runtime.score(x)
        result = report(runtime.reference, dict(rows=len(out), warnings=warnings, counts=counts,
                                                 at=now(), file=source.name))
        target = v["target"]
        if target in frame:
            result["score"] = performance(frame[target], out, v["task"])
        if opts.get("challenger"):
            other = self.find(self.versions(), opts["challenger"])
            if other["name"] != v["name"] or other == v or other["stage"] == "archived":
                raise ValueError("Choose a different active version of this model.")
            alt, _, _ = self.runtime(other).score(x)
            result["challenger"] = dict(version=other["version"], score=performance(frame[target], alt, v["task"])
                                        if target in frame else None,
                                        disagreement=float((alt.prediction != out.prediction).mean())
                                        if v["task"] == "classification" else float((alt.prediction - out.prediction).abs().mean()))
            out["challenger_prediction"] = alt.prediction
        if opts.get("output"):
            dest = Path(opts["output"])
            if dest.resolve() == source.resolve() or dest.suffix.lower() != ".csv":
                raise ValueError("Choose a separate CSV output.")
            atomic_output(dest, lambda p: out.rename(columns={"probability": f"P({runtime.outcome})"}).to_csv(p, index=False))
        # Under 50 rows a shift is noise, so only the score is kept.
        line = json.dumps(dict(at=result["at"], file=source.name, rows=len(out), score=result.get("score"),
                               shift=result["changes"][0]["shift"] if result["changes"] and len(out) >= 50 else None,
                               moved=result["moved"], scheduled=bool(opts.get("model"))),
                          default=tools._jsonable, allow_nan=False)
        # Appended, because the scheduler and the app can check the same version at once.
        with (self.root / v["id"] / "history.jsonl").open("a") as log:
            log.write(line + "\n")
        write_json(self.root / v["id"] / "batch.json", result)

    def request(self, opts):
        action, key = opts["action"], opts.get("id")
        note = (opts.get("note") or "").strip()[:500]
        result = None
        if self.live and not self.live["thread"].is_alive():
            self.live = None
        if opts.get("model"):   # a schedule names the model and takes whichever version is in production
            key = next((v["id"] for v in self.versions() if v["name"] == opts["model"] and v["stage"] == "production"), None)
            if not key:
                raise ValueError(f"No version of {opts['model']} is in production.")
        if action == "register":
            key = self.register(opts["run"], opts["name"], note, opts.get("decision"))
        elif action == "stop":
            self.stop()
        elif action == "assess":
            result = self.assess(opts["run"], opts.get("name"))
        elif action in ("rules", "check"):
            self.recheck(key, opts["rules"] if action == "rules" else None)
        elif action != "list":
            v = self.find(self.versions(), key)
            if action == "start":
                self.start(v)
            elif action == "golive":
                self.go_live(key, note)
            elif action == "test":
                result = self.test(key, opts["body"])
            elif action == "batch":
                self.batch(v, opts)
            elif action in ("export", "onnx"):
                from .deployment import bundle, onnx_model
                if v["stage"] not in ("approved", "production"):
                    raise ValueError("Approve this version before exporting.")
                folder = self.root / key
                verify(folder, v["hashes"])
                writer = bundle if action == "export" else onnx_model
                atomic_output(opts["output"], lambda p: writer(folder, v, p))
            else:
                key = self.transition(key, action, note)
        versions = self.versions()
        data = dict(versions=versions, live=None, result=result, rules=self.rules())
        if self.live:
            data["live"] = {k: self.live[k] for k in ("id", "url", "token")}
        if versions:
            v = self.find(versions, key) if key else versions[0]
            folder = self.root / v["id"]
            schema = read(folder / "schema.json")
            reference = read(folder / "baseline.json")
            data.update(id=v["id"], schema=schema, sample=example(schema, reference),
                        traffic=report(reference, read(folder / "traffic.json", {})),
                        batch=read(folder / "batch.json", {}), history=self.history(versions, v["name"]))
        return data


if __name__ == "__main__":
    registry = Registry(sys.argv[1])
    try:
        for line in sys.stdin:
            try:
                data = registry.request(json.loads(line))
                print(json.dumps({"data": data}, default=tools._jsonable, allow_nan=False), flush=True)
            except (Exception, SystemExit) as exc:
                print(json.dumps({"error": str(exc)[:1200] or "Production operation failed."}), flush=True)
    finally:
        registry.stop()
