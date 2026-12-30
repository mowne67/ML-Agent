"""Replay a winning plan offline and compare independent validation evidence."""
from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import tools
from .experiments import Candidate, ManualPlanner
from .engines import INSTALLED, NAMES
from .persistence import dataset_id, environment, write_json
from .planner import ExperimentPlan


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def partition_ids(dev, hold, folds):
    """Hash the original row positions, including training windows for forward CV."""
    def positions(rows):
        return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()

    pairs = [(positions(dev.index[train]), positions(dev.index[test])) for train, test in folds]
    return {"validation": hashlib.sha256(json.dumps(pairs).encode()).hexdigest(),
            "holdout": positions(sorted(hold.index)) if hold is not None else None}


class Replay(BaseModel):
    """An allowlist. An imported recipe never chooses paths, code, providers or commands."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    format: Literal[1]
    dataset: str = Field(pattern=r"^[0-9a-f]{64}$")
    target: str
    metric: str
    seed: int = Field(ge=0, le=2**32-1)
    folds: int = Field(ge=2)
    holdout: float = Field(ge=0, lt=1)
    group_col: str | None
    time_col: str | None
    allow: list[str]
    features: dict | None = None
    task: Literal["classification", "regression"] | None = None   # set only when the user overrode the guess
    positive: str | None = None   # the outcome to catch, set only when the user chose one
    # The hash of a local component. Its text stays in the run folder.
    component: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    plan: ExperimentPlan
    scores: list[float]
    partitions: dict[str, str | None] | None
    predictions: str | None
    environment: dict[str, str]

    @model_validator(mode="after")
    def validate_evidence(self):
        if len(self.scores) != self.folds:
            raise ValueError("Invalid fold count.")
        if self.partitions is not None:
            if (not self.partitions.get("validation") or
                    bool(self.partitions.get("holdout")) != bool(self.holdout)):
                raise ValueError("Incomplete partition fingerprints.")
        if not self.environment.get("python") or not self.environment.get("mlagent"):
            raise ValueError("Missing replay environment.")
        return self

    def absent(self):
        """Options nobody used. They stay out of the fingerprint, so earlier runs keep theirs,
        and out of the ZIP, so versions that do not know them can still read it."""
        return {k for k in ("features", "task", "positive", "component") if getattr(self, k) is None}

    def fingerprint(self):
        body = self.model_dump(exclude=self.absent())
        if self.plan.balance == "none":
            body["plan"].pop("balance")
        content = json.dumps(body, sort_keys=True, allow_nan=False)
        return hashlib.sha256(content.encode()).hexdigest()


def specification(record, env):
    experiment = next(row for row in record["experiments"] if row["id"] == record["winner"]["id"])
    cfg = record["config"]
    return Replay(format=1, dataset=record["dataset_id"], environment={**env, **experiment.get("engine", {})},
                  features=cfg.get("features"), task=cfg.get("task"), plan={**experiment["plan"], "rationale": ""},
                  positive=record["profile"].get("positive"),
                  component=experiment.get("component", {}).get("version"),
                  scores=experiment["fold_scores"], partitions=record.get("partitions"),
                  predictions=experiment.get("oof", {}).get("fingerprint"),
                  **{k: cfg[k] for k in ("target", "metric", "folds", "seed", "holdout", "group_col", "time_col", "allow")})


def artifacts(record):
    return ("predictor.joblib", "schema.json", "requirements.lock", "recipe.json",
            f"oof-{int(record['winner']['id'])}.parquet")


def result_id(record):
    fields = {key: record.get(key) for key in ("winner", "holdout", "replay")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def seal(folder, record, env):
    return {"spec": specification(record, env).fingerprint(), "result": result_id(record),
            "files": {name: checksum(folder / name) for name in artifacts(record)}}


def compare(spec, record, env):
    actual = specification(record, env)
    if spec.partitions and spec.partitions != actual.partitions:
        raise ValueError("Validation or holdout rows changed. Restore the original training environment.")
    sign = -1 if spec.metric.startswith("neg_") else 1
    values = [{"expected": a * sign, "actual": b * sign} for a, b in zip(spec.scores, actual.scores, strict=True)]
    predictions = spec.predictions == actual.predictions if spec.predictions else None
    match = spec.scores == actual.scores and predictions is not False
    status = "different" if not match else "matched" if spec.partitions and predictions else "scores only"
    return dict(status=status, origin=spec.fingerprint(), predictions=predictions,
                partitions=bool(spec.partitions), scores=values, environment=spec.environment == actual.environment)


def check_run(folder):
    if folder.is_symlink():
        raise ValueError("Choose a local run directory.")
    record = json.loads((folder / "run.json").read_text())
    if record.get("status") != "completed" or not record.get("winner"):
        raise ValueError("Choose a completed run.")
    recipe = json.loads((folder / "recipe.json").read_text())
    spec = specification(record, recipe["environment"])
    proof = record.get("evidence")
    checks = {}
    for name in artifacts(record):
        file = folder / name
        if not file.is_file() or file.is_symlink():
            # Early releases did not save out-of-fold predictions.
            if not proof and name.startswith("oof-") and not spec.predictions:
                checks[name] = "unverified"
            else:
                checks[name] = "missing"
        elif proof:
            checks[name] = "matched" if checksum(file) == proof["files"].get(name) else "changed"
        else:
            checks[name] = "unverified"
    if proof:
        checks["Recorded results"] = "matched" if proof.get("result") == result_id(record) else "changed"
        checks["Winning plan and scores"] = "matched" if proof["spec"] == spec.fingerprint() else "changed"
    return spec, record["config"].get("data"), checks


def _archive(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or set(names) - {"replay.json", "README.md", "requirements.txt", "data.parquet"}:
            raise ValueError("Unexpected files in replay archive.")
        if "replay.json" not in names or archive.getinfo("replay.json").file_size > 4_000_000:
            raise ValueError("Choose a valid MLAgent replay archive.")
        spec = Replay.model_validate_json(archive.read("replay.json"))
        if spec.folds > 1000:
            raise ValueError("Portable archives support up to 1,000 folds.")
        if spec.component:
            raise ValueError("Portable archives never carry code. Reproduce this run from its folder.")
        return spec, "data.parquet" in names


def _export(dest, spec, frame):
    if spec.component:
        raise ValueError("This run uses a local Python component, and portable archives never carry code. "
                         "Reproduce it from the run folder instead.")
    if spec.folds > 1000 or len(spec.model_dump_json(indent=2).encode()) > 4_000_000:
        raise ValueError("The replay recipe exceeds the portable archive limits.")
    if dest.suffix.lower() != ".zip":
        raise ValueError("Choose a ZIP destination.")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tmp = Path(temp)
        with zipfile.ZipFile(tmp / "replay.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("replay.json", spec.model_dump_json(indent=2, exclude=spec.absent()))
            packages = ["mlagent", "numpy", "pandas", "scikit-learn", "scipy", "joblib", "pyarrow", "torch", "transformers"]
            archive.writestr("requirements.txt", "".join(f"{k}=={spec.environment[k]}\n" for k in packages if k in spec.environment))
            command = "uv run mlagent reproduce replay.zip" + (" --data original.csv" if frame is None else "")
            archive.writestr("README.md", "# Rebuild the winning model\n\nUse the MLAgent checkout and Python "
                             + spec.environment["python"] + ". Compare the recorded versions before running.\n\n"
                             + "    " + command + " --out runs/rebuilt\n\n"
                             + ("Supply the exact original CSV or Parquet table." if frame is None else
                                "This archive contains the training rows and labels. Keep it private."))
            if frame is not None:
                file = tmp / "data.parquet"
                frame.to_parquet(file, index=True)
                if dataset_id(pd.read_parquet(file)) != spec.dataset:
                    raise ValueError("Parquet conversion changed the data. Export without training rows instead.")
                if file.stat().st_size > 2**31:
                    raise ValueError("Embedded table is over 2 GiB. Export without training rows.")
                archive.write(file, "data.parquet")
        (tmp / "replay.zip").replace(dest)


def _rebuild(dest, frame, source, spec, parent, component=None):
    from .controller import RunConfig, run

    if dest.exists():
        raise ValueError("Choose a new folder for the rebuilt run.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".replay-") as temporary:
        folder = Path(temporary) / "run"
        folder.mkdir()
        if not source:
            frame.to_parquet(folder / "input.parquet", index=True)
            if dataset_id(pd.read_parquet(folder / "input.parquet")) != spec.dataset:
                raise ValueError("Cannot preserve the original input table.")
            source = str(dest / "input.parquet")
        cfg = RunConfig(data=source, parent_run=parent, max_experiments=1, budget_s=86400,
                        **spec.model_dump(include={"target", "metric", "folds", "seed", "holdout",
                                                  "time_col", "group_col", "allow", "features", "task", "positive"}))
        planner = ManualPlanner(candidates=[Candidate(plan=spec.plan, source="Offline replay", component=component)])
        record = run(frame, cfg, planner, folder, replay=spec)
        record["out_dir"] = str(dest)
        record["artifacts"] = {name: str(dest / name) for name in record["artifacts"]}
        write_json(folder / "run.json", record)
        folder.rename(dest)
    return record["replay"]


def reproduce(path, *, data=None, out=None, export=None, include_data=False, expect=None):
    from .cli import load_frame

    path = Path(path).absolute()
    local = path.is_dir()
    if local:
        spec, source, files = check_run(path)
        embedded = False
    else:
        spec, embedded = _archive(path)
        source, files = None, {}
    if expect and spec.fingerprint() != expect:
        raise ValueError("The replay plan changed. Check it again before continuing.")
    if data:
        source = str(Path(data).resolve()) if not str(data).startswith("demo:") else str(data)
    if source and source.startswith("kaggle:"):
        source = None
    frame = None
    if source and (source.startswith("demo:") or Path(source).is_file()):
        frame = load_frame(source, spec.dataset)
    elif embedded and not data:
        with zipfile.ZipFile(path) as archive:
            if archive.getinfo("data.parquet").file_size > 2**31:
                raise ValueError("Embedded table is over 2 GiB. Use an external table.")
            with archive.open("data.parquet") as stream:
                frame = pd.read_parquet(stream)
    identity = "missing" if frame is None else "matched" if dataset_id(frame) == spec.dataset else "changed"
    env = environment()
    env |= {name: INSTALLED[name]() or "not installed" for name in spec.plan.engines()}
    drift = {k: [spec.environment.get(k), env.get(k)] for k in sorted(env.keys() | spec.environment.keys())
             if spec.environment.get(k) != env.get(k)}
    ready = identity == "matched" and not any(v in ("changed", "missing") for v in files.values())
    result = dict(spec=spec.model_dump(), fingerprint=spec.fingerprint(), data=identity, files=files,
                  differences=drift, ready=ready, embedded=embedded)
    if export or out:
        if not ready:
            raise ValueError("Restore the exact input table and unchanged run artifacts before continuing.")
        missing = [NAMES[name] for name in INSTALLED if env.get(name) == "not installed"]
        if out and missing:
            raise ValueError(f"This model was trained with {' and '.join(missing)}. Add it in Settings, under Engines, then rebuild.")
        if export:
            if not local or out:
                raise ValueError("Export one local run at a time.")
            dest = Path(export).absolute()
            if source and dest.resolve() == Path(source).resolve():
                raise ValueError("Choose a separate ZIP file.")
            _export(dest, spec, frame if include_data else None)
        if out:
            dest = Path(out).absolute()
            parent = path.name if local and path.parent == dest.parent else None
            component = None
            if spec.component:
                from .developer import component_source
                component = component_source(json.loads((path / "run.json").read_text()), spec.component)
            result["comparison"] = _rebuild(dest, frame, source, spec, parent, component)
    return result
