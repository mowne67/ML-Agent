"""Check the validation contract of a pipeline opened in the Code tab."""
from dataclasses import asdict

import numpy as np
import pytest

from mlagent import tools
from mlagent.cli import load_frame
from mlagent.controller import RunConfig, prepare
from mlagent.developer import reference
from mlagent.persistence import dataset_id
from mlagent.planner import baseline_plan


@pytest.mark.parametrize("split", ["group_col", "time_col"])
def test_development_only(tmp_path, split):
    path = tmp_path / "data.csv"
    source = load_frame("demo:diabetes")
    source["split"] = np.arange(len(source)) // (5 if split == "group_col" else 1)
    source["leak"] = source.target
    source.to_csv(path, index=False)
    frame = load_frame(str(path))
    cfg = RunConfig(target="target", data=str(path), folds=3, seed=42, **{split: "split"})
    dev, hold, _, profile, groups, ordered, _ = prepare(frame, cfg)
    plan = baseline_plan(profile).model_dump()
    fingerprint = dataset_id(frame)
    X, y, folds, pipeline = reference(asdict(cfg), fingerprint, plan)
    assert len(X) == len(frame) - len(hold)
    assert y.equals(dev.target)
    assert not {"leak", "target", "split"}.intersection(X)
    expected = tools._cv("regression", cfg.folds, cfg.seed, dev.target, groups, ordered)
    assert len(folds) == len(expected) == 3
    for actual, original in zip(folds, expected):
        for indices, saved in zip(actual, original):
            np.testing.assert_array_equal(indices, saved)
    assert not hasattr(pipeline, "n_features_in_")
    with pytest.raises(ValueError, match="exclusions"):
        reference(asdict(cfg), fingerprint, {**plan, "drop_columns": []})
    source.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Dataset changed"):
        reference(asdict(cfg), fingerprint, plan)
