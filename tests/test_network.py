"""The person's own neural network: its limits, its scaling and its way into production."""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mlagent import RunConfig, engines, policy, run, tools
from mlagent.controller import extend
from mlagent.experiments import ManualPlanner
from mlagent.models import TorchClassifier, TorchRegressor
from mlagent.persistence import earlier_runs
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
    for layers in ([], [{"units": 0}], [{"units": 513}], [{"units": 8}] * 9, [{"units": 8, "dropout": 1}], [{"units": 8, "code": 1}]):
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


DEEP = {"engine": "pytorch", "activation": "gelu", "early_stopping": False,
        "layers": [{"units": 32, "batch_norm": True, "dropout": .1}, {"units": 16, "activation": "tanh"}]}
needs_torch = pytest.mark.skipif(not engines.torch_version(), reason="PyTorch is optional and not installed")


def test_pytorch_plans_and_gate(monkeypatch):
    prof = tools.profile(frame("classification"), "y") | {"structured_split": False}
    deep = plan(network=DEEP)
    assert ExperimentPlan(**deep.model_dump()) == deep
    assert deep.label() == "mlp(32-16 gelu/tanh dropout batch norm PyTorch)"
    assert plan().model_dump()["network"] == NET   # a built-in network keeps the saved form it had before
    monkeypatch.setattr(policy, "torch_version", lambda: "2")
    assert policy.check(deep, prof) == []
    for extra in ({"activation": "gelu"}, {"layers": [{"units": 8, "dropout": .1}]}, {"layers": [{"units": 8, "activation": "relu"}]}):
        assert any("need the PyTorch engine" in r for r in policy.check(plan(network={**NET, **extra}), prof))
    monkeypatch.setattr(policy, "torch_version", lambda: None)
    assert any("not installed" in r for r in policy.check(deep, prof))


@needs_torch
@pytest.mark.parametrize("activation", ["relu", "tanh", "logistic", "leaky_relu", "gelu", "silu"])
def test_numpy_predictions_match_pytorch(activation):
    """The worker reports what PyTorch itself predicts for an untouched copy of the same weights."""
    import json
    import subprocess
    X = np.random.default_rng(0).normal(size=(64, 3)).astype(np.float32)
    net = {**DEEP, "activation": activation}
    config = dict(layers=net["layers"], activation=activation, loss="classes", outputs=3, seed=1,
                  learning_rate=.01, alpha=0, max_iter=3, batch_size=16)
    model = TorchClassifier(net, max_iter=3, batch_size=16, learning_rate=.01, alpha=0, seed=1).fit(X, np.arange(64) % 3)
    code = f"""if 1:
        import sys, json, numpy as np
        sys.path.insert(0, {str(Path(engines.__file__).parent)!r})
        import torch_worker as w
        X = w.torch.from_numpy(np.random.default_rng(0).normal(size=(64, 3)).astype(np.float32))
        keep, build = [], w.build
        w.build = lambda *a: keep.append(build(*a)) or keep[0]
        w.train(json.loads({json.dumps(json.dumps(config))}), X, w.torch.arange(64) % 3, w.torch.ones(64))
        w.out.write(json.dumps(keep[0].eval()(X).tolist()).encode()); w.out.flush()"""
    seen = json.loads(subprocess.run([engines._python(), "-c", code], check=True, capture_output=True).stdout)
    np.testing.assert_allclose(model._scores(X), seen, atol=1e-5)


@needs_torch
@pytest.mark.parametrize("balance", ["none", "weighted", "oversample"])
def test_pytorch_classes(balance):
    df = frame("classification", 400).assign(c2=lambda d: np.where(d.a > 0, "red", "blue"))
    if balance == "none":
        df["y"] = np.select([df.a > .5, df.b > .5], ["one", "two"], "three")
    early = {**DEEP, "early_stopping": True}
    model = tools.build(plan(balance=balance, network=early, hyperparams={"learning_rate": .01}), tools.profile(df, "y"))
    model.fit(df.drop(columns="y"), df.y)
    p = model.predict_proba(df)
    assert p.shape == (400, df.y.nunique()) and np.allclose(p.sum(axis=1), 1)
    assert (model.predict(df) == df.y).mean() > .85


@needs_torch
def test_worker_errors_leave_the_next_network_alone():
    X, y = np.zeros((20, 2), np.float32), np.arange(20.)
    with pytest.raises(ValueError, match="diverged"):
        TorchRegressor(DEEP, learning_rate=.1).fit(X + 1, y * 1e30)
    worker = engines._idle[-1]
    TorchRegressor(DEEP, max_iter=2).fit(X, y)
    assert engines._idle[-1] is worker, "one process serves every network"
    worker.kill()
    worker.wait()
    TorchRegressor(DEEP, max_iter=2).fit(X, y)
    assert engines._idle[-1] is not worker


@needs_torch
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_pytorch_runs_replays_and_ships(tmp_path, task, monkeypatch):
    df = frame(task)
    table = tmp_path / "data.parquet"
    df.to_parquet(table)
    fast = {"learning_rate": .01, "max_iter": 60}
    # A booster in the same run is what PyTorch cannot share a process with.
    queue = ManualPlanner(workers=2, candidates=[
        {"plan": plan(network=DEEP, hyperparams=fast).model_dump()}, {"plan": {"model": "lightgbm", "hyperparams": {"n_estimators": 10}}},
        {"plan": plan(network={**DEEP, "layers": [{"units": 64}]}, hyperparams=fast).model_dump()}])
    record = run(df, RunConfig(target="y", folds=3, data=str(table)), queue, tmp_path / "run")
    assert [e["status"] for e in record["experiments"]] == ["ok"] * 3, record["experiments"]
    assert "PyTorch" in record["winner"]["model"]
    assert [bool(e.get("engine")) for e in record["experiments"]] == [True, False, True]
    assert "PyTorch" in (tmp_path / "run" / "report.html").read_text()
    if task == "regression":
        assert record["winner"]["score"] < 45_000
    seen = reproduce(tmp_path / "run", out=tmp_path / "again")
    assert seen["comparison"]["status"] == "matched" and seen["comparison"]["environment"] and not seen["differences"]

    registry = Registry(tmp_path / "registry")
    key = registry.register(tmp_path / "run", "Example", "")
    registry.transition(key, "approve", "")
    registry.request(dict(action="export", id=key, output=str(tmp_path / "bundle.zip")))
    with zipfile.ZipFile(tmp_path / "bundle.zip") as bundle:
        assert "torch" not in bundle.read("requirements.txt").decode()
    with pytest.raises(ValueError, match="FastAPI"):
        registry.request(dict(action="onnx", id=key, output=str(tmp_path / "model.onnx")))
    # Other models can join without PyTorch, but not beside scores from another version of it.
    tree = {"plan": {"model": "rf", "hyperparams": {"n_estimators": 60}}}
    monkeypatch.setattr("mlagent.controller.torch_version", lambda: "9.9")
    with pytest.raises(ValueError, match="torch .* is now 9.9"):
        extend(df, ManualPlanner(candidates=[tree]), tmp_path / "run")
    for module in ("controller", "persistence", "policy", "reproduce"):
        monkeypatch.setattr(f"mlagent.{module}.torch_version", lambda: None)
    assert len(extend(df, ManualPlanner(candidates=[tree]), tmp_path / "run")["experiments"]) == 4
    known = earlier_runs(tmp_path, RunConfig(target="y", folds=3, data=str(table)), record["config"]["metric"], record["dataset_id"])
    assert {p["plan"]["model"] for p in known["plans"]} == {"lightgbm", "rf"}
    with pytest.raises(ValueError, match="Add it in Settings"):
        reproduce(tmp_path / "run", out=tmp_path / "third")
