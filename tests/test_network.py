"""The person's own neural network: its limits, its scaling and its way into production."""
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mlagent import RunConfig, policy, run, tools
from mlagent.experiments import ManualPlanner
from mlagent.planner import ExperimentPlan
from mlagent.production import Registry
from mlagent.reproduce import reproduce

NET = {"layers": [{"units": 16}, {"units": 8}], "activation": "tanh", "early_stopping": False}


def frame(task, n=240):
    X = np.random.default_rng(3).normal(size=(n, 3))
    signal = X[:, 0] * X[:, 1] + X[:, 2]
    y = 250_000 + 90_000 * signal if task == "regression" else np.where(signal > 0, "yes", "no")
    return pd.DataFrame(X, columns=list("abc")).assign(y=y)


def plan(**kw):
    return ExperimentPlan(**{"model": "mlp", "network": NET, **kw})


def test_gate_and_saved_form():
    prof = tools.profile(frame("classification"), "y") | {"structured_split": False}
    assert policy.check(plan(), prof) == []
    assert plan().label() == "mlp(16-8 tanh)"
    # Every other model keeps the saved form and hash it had before networks existed.
    assert "network" not in ExperimentPlan(model="rf").model_dump()
    assert ExperimentPlan(model="rf", hyperparams={"max_depth": 5}).hash() == "93691ad81bd5"
    assert ExperimentPlan(**plan().model_dump()) == plan()
    for bad, reason in [(plan(network=None), "needs its layers"), (plan(model="rf"), "needs its layers"),
                        (plan(hyperparams={"learning_rate": 5}), "outside allowed range"),
                        (plan(hyperparams={"C": 1}), "unknown hyperparameter")]:
        assert any(reason in r for r in policy.check(bad, prof)), reason
    early = plan(network={**NET, "early_stopping": True})
    assert policy.check(early, prof) == []
    assert any("random rows" in r for r in policy.check(early, prof | {"structured_split": True}))
    for layers in ([], [{"units": 0}], [{"units": 513}], [{"units": 8}] * 9, [{"units": 8, "dropout": .1}]):
        with pytest.raises(ValidationError):
            plan(network={**NET, "layers": layers})


@pytest.mark.parametrize("balance", ["none", "weighted", "oversample"])
@pytest.mark.parametrize("early", [False, True])
def test_classes_and_balance(balance, early):
    df = frame("classification")
    df["c2"] = np.where(df.a > 0, "red", "blue")
    prof = tools.profile(df, "y")
    model = tools.build(plan(balance=balance, network={**NET, "early_stopping": early}), prof)
    model.fit(df.drop(columns="y"), df.y)
    assert model.predict_proba(df.head(3)).shape == (3, 2)
    if not early:
        assert (model.predict(df) == df.y).mean() > .85


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_network_runs_replays_and_ships(tmp_path, task):
    df = frame(task)
    table = tmp_path / "data.parquet"
    df.to_parquet(table)
    queue = ManualPlanner(workers=2, candidates=[
        {"plan": plan(hyperparams={"learning_rate": .01, "batch_size": 32}).model_dump()},
        {"plan": plan(network={**NET, "layers": [{"units": 4}]}).model_dump()}, {"plan": plan().model_dump()},
        {"plan": plan().model_dump()}])
    record = run(df, RunConfig(target="y", folds=3, data=str(table)), queue, tmp_path / "run")
    assert [e["status"] for e in record["experiments"]] == ["ok", "ok", "ok", "rejected"]
    assert record["winner"]["model"].startswith("mlp(")
    assert "Neural network (16-8 tanh" in (tmp_path / "run" / "report.html").read_text()
    if task == "regression":   # a target in the hundreds of thousands still trains
        assert record["winner"]["score"] < 45_000
    assert reproduce(tmp_path / "run", out=tmp_path / "again")["comparison"]["status"] == "matched"

    registry = Registry(tmp_path / "registry")
    key = registry.register(tmp_path / "run", "Example", "")
    registry.transition(key, "approve", "")
    registry.request(dict(action="export", id=key, output=str(tmp_path / "bundle.zip")))
    onnx = dict(action="onnx", id=key, output=str(tmp_path / "model.onnx"))
    if task == "classification":
        registry.request(onnx)
    else:
        with pytest.raises(ValueError, match="FastAPI"):
            registry.request(onnx)
