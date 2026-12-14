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


def test_local_components_use_original_development_folds(tmp_path):
    import hashlib
    import pandas as pd
    from mlagent import FakePlanner, run
    from mlagent.developer import evaluate_component

    frame = load_frame("demo:wine")
    cfg = RunConfig(target="target", data="demo:wine", folds=3, max_experiments=1)
    record = run(frame, cfg, FakePlanner(), tmp_path / "base")
    module = tmp_path / "custom.py"
    module.write_text("""from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import make_scorer, balanced_accuracy_score
def transform(x):
    return x * 2
transformer = FunctionTransformer(transform)
estimator = ExtraTreesClassifier(n_estimators=5, random_state=1)
scorer = make_scorer(balanced_accuracy_score)
metric_name = "Balanced"
""")
    digest = hashlib.sha256(module.read_bytes()).hexdigest()
    out = tmp_path / "exp"
    result = evaluate_component(record, module, digest, out)
    assert result["metric"] == "Balanced" and result["reference"] is None
    assert len(result["fold_scores"]) == 3
    assert (out / "source.py").read_bytes() == module.read_bytes()
    old = pd.read_parquet(tmp_path / "base/oof-1.parquet")
    new = pd.read_parquet(out / "predictions.parquet")
    pd.testing.assert_frame_equal(old[["row", "fold"]], new[["row", "fold"]])
    module.write_text("raise RuntimeError()")
    with pytest.raises(ValueError, match="changed"):
        evaluate_component(record, module, digest, tmp_path / "other")


def test_component_becomes_a_run_that_loads_and_replays(tmp_path):
    import json
    import subprocess
    import sys
    from mlagent import run
    from mlagent.experiments import Candidate, Component, ManualPlanner
    from mlagent.reproduce import reproduce

    path = tmp_path / "wine.parquet"
    load_frame("demo:wine").to_parquet(path)
    frame = load_frame(str(path))
    cfg = RunConfig(target="target", data=str(path), folds=3)
    code = """from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
class Double(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X * 2
transformer = Double()
estimator = LogisticRegression(max_iter=500)
"""
    queue = ManualPlanner(candidates=[Candidate(plan=baseline_plan(prepare(frame, cfg)[3]),
                                                component=Component(name="double.py", source=code))])
    record = run(frame, cfg, queue, tmp_path / "run")
    assert record["winner"]["model"] == "custom · double.py" and record["experiments"][0]["stage"] == "custom"
    assert "source" not in record["experiments"][0]["component"]
    assert json.loads((tmp_path / "run/schema.json").read_text())["model"] == "custom"
    # A fresh interpreter has never seen the component's classes.
    load = ("import sys, joblib, pandas as pd; model = joblib.load(sys.argv[1]); "
            "print(len(model.predict(pd.read_parquet(sys.argv[2]).drop(columns='target'))))")
    done = subprocess.run([sys.executable, "-c", load, tmp_path / "run/predictor.joblib", path],
                          capture_output=True, text=True, check=True)
    assert done.stdout.strip() == str(len(frame))
    assert reproduce(tmp_path / "run", out=tmp_path / "again")["comparison"]["status"] == "matched"
    with pytest.raises(ValueError, match="never carry code"):
        reproduce(tmp_path / "run", export=tmp_path / "replay.zip")
