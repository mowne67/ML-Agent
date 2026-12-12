"""Rebuild the development folds behind an exported Python experiment."""

from . import tools
from .cli import load_frame
from .controller import RunConfig, prepare
from .persistence import dataset_id
from .planner import ExperimentPlan


def reference(config, fingerprint, plan):
    """Return only development inputs, targets, splits and the unfitted pipeline."""
    cfg = RunConfig(**config)
    frame = load_frame(cfg.data)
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
