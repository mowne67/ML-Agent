"""Rebuild the development folds behind an exported Python experiment."""

from . import tools
from .cli import load_frame
from .controller import RunConfig, prepare
from .persistence import dataset_id
from .planner import ExperimentPlan


def reference(config, fingerprint, plan):
    """Return only development inputs, targets, splits and the unfitted pipeline."""
    cfg = RunConfig(**config)
    frame = load_frame(cfg.data, fingerprint)
    if dataset_id(frame) != fingerprint:
        raise ValueError("Dataset changed since training. Restore the original version.")
    dev, _, _, profile, groups, ordered, _ = prepare(frame.reset_index(drop=True), cfg)
    y = dev[cfg.target]
    X = dev.drop(columns=[cfg.target, *profile["excluded"]], errors="ignore")
    folds = tools._cv(profile["task"], cfg.folds, cfg.seed, y, groups, ordered)
    candidate = ExperimentPlan.model_validate(plan)
    if not set(profile["excluded"]).issubset(candidate.drop_columns):
        raise ValueError("Keep the required exclusions from the reference run.")
    return X, y, folds, tools.build(candidate, profile, cfg.seed)


def single(plan):
    """The one pipeline a component builds on: the plan itself, or the heaviest
    member when the winner is an ensemble."""
    members = plan.get("members")
    return max(members, key=lambda m: m["weight"])["plan"] if members else plan


def load_component(name, text):
    """Execute trusted local source once per version. Returns (module, sha256)."""
    import hashlib
    import sys
    from types import ModuleType

    import cloudpickle

    data = text if isinstance(text, bytes) else text.encode()
    version = hashlib.sha256(data).hexdigest()
    key = "mlagent_component_" + version
    module = sys.modules.get(key)
    if module is None:
        module = ModuleType(key)
        module.__file__ = str(name)
        sys.modules[key] = module
        try:
            exec(compile(data, str(name), "exec"), module.__dict__)
        except BaseException:
            del sys.modules[key]
            raise
        # A packaged predictor must load where this file does not exist.
        cloudpickle.register_pickle_by_value(module)
    return module, version


def attach(pipe, module):
    """Swap the module's estimator and transformer into a pipeline built from a plan.
    Returns whether the module supplied either."""
    estimator = getattr(module, "estimator", None)
    transform = getattr(module, "transformer", None)
    if estimator is not None:
        pipe.set_params(model=estimator)
    if transform is not None:
        pipe.steps.insert(-1, ("custom", transform))
    return estimator is not None or transform is not None


def component_source(record, version):
    """The saved text of a component that a run's own queue recorded."""
    import hashlib

    for item in record.get("queue", {}).get("candidates", []):
        part = item.get("component")
        if part and hashlib.sha256(part["source"].encode()).hexdigest() == version:
            return part
    raise ValueError("This run no longer holds the code of its custom component.")


def evaluate_component(record, source, version, dest):
    """Run an explicitly trusted local plugin, never a plan supplied by a provider."""
    import hashlib
    import math
    import sys
    import tempfile
    from pathlib import Path
    from .persistence import write_json, environment

    text = source.read_bytes()
    if hashlib.sha256(text).hexdigest() != version:
        raise ValueError("The module changed. Reload and review the saved code first.")
    cfg = record["config"]
    winner = next(e for e in record["experiments"] if e["id"] == record["winner"]["id"])
    X, y, splits, pipe = reference(cfg, record["dataset_id"], single(winner["plan"]))
    module, _ = load_component(source, text)
    metric = getattr(module, "scorer", None)
    if not attach(pipe, module) and metric is None:
        raise ValueError("Define estimator, transformer or scorer in the selected Python file.")
    if metric is not None and not callable(metric):
        raise ValueError("scorer must follow the sklearn scorer interface.")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        result = tools.evaluate(pipe, X, y, record["profile"]["task"],
                                tools.scorer(cfg["metric"], tools.caught(record["profile"])) if metric is None else metric,
                                splits=splits, predictions=stage / "predictions.parquet")
        if not math.isfinite(result["score"]):
            raise ValueError("The custom experiment produced a nonfinite validation score.")
        result.update(module=source.name, version=version, dataset=record["dataset_id"],
                      environment=environment(), interpreter=sys.executable,
                      metric=cfg["metric"] if metric is None else getattr(module, "metric_name", "Custom scorer"),
                      reference=winner["score"] if metric is None else None,
                      components=[k for k in ("estimator", "transformer", "scorer")
                                  if getattr(module, k, None) is not None])
        (stage / "source.py").write_bytes(text)
        write_json(stage / "result.json", result)
        stage.rename(dest)
    return result


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    folder, source, digest, out = sys.argv[1:]
    record = json.loads((Path(folder) / "run.json").read_text())
    evaluate_component(record, Path(source), digest, Path(out))
