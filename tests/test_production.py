"""Offline production workflow checks. Use ASGI directly so tests need no open ports."""
import json
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlagent.controller import RunConfig, run
from mlagent.planner import FakePlanner
from mlagent.production import Registry
from mlagent.serving import application


@pytest.fixture(scope="module")
def training(tmp_path_factory):
    root = tmp_path_factory.mktemp("production")
    x = np.random.default_rng(8).normal(size=(180, 2))
    frame = pd.DataFrame(dict(a=x[:, 0], b=x[:, 1], target=(x.sum(axis=1) > 0).astype(int)))
    path = root / "train.parquet"
    frame.to_parquet(path)
    run(frame, RunConfig(target="target", data=str(path), folds=2, max_experiments=1), FakePlanner(), root / "run")
    return root


@pytest.fixture
def registry(tmp_path, training):
    r = Registry(tmp_path / "registry")
    r.register(training / "run", "Example", "First version")
    return r


def test_review_retire_rollback_and_isolation(registry, training, tmp_path):
    r = registry
    v = r.versions()[0]
    with pytest.raises(ValueError, match="Approve"):
        r.start(v)
    with pytest.raises(ValueError, match="eligible"):
        r.transition(v["id"], "promote", "")
    with pytest.raises(ValueError, match="already"):
        r.register(training / "run", "example", "")
    with pytest.raises(ValueError, match="project"):
        Registry(tmp_path / "other").transition(v["id"], "approve", "")
    shutil.copytree(training / "run", tmp_path / "second")
    second = r.register(tmp_path / "second", "Example", "")
    for key in [v["id"], second]:
        r.transition(key, "approve", "Reviewed")
        r.transition(key, "promote", "")
    assert [v["stage"] for v in r.versions()] == ["production", "approved"]
    assert r.transition(second, "rollback", "Regression") == v["id"]
    assert [v["stage"] for v in Registry(r.root).versions()] == ["approved", "production"]
    r.transition(second, "archive", "")
    r.transition(second, "restore", "")
    assert r.versions()[0]["stage"] == "candidate"
    assert r.versions()[1]["history"][-1]["note"] == "Regression"


def test_contract_telemetry_and_drift(registry):
    r = registry
    v = r.versions()[0]
    folder = r.root / v["id"]
    token = "t" * 32
    client = TestClient(application(r.runtime(v), token, lambda *a: r.record(folder, *a)))
    assert client.get("/health").status_code == 200
    assert client.get("/schema").status_code == 401
    assert client.post("/predict", json={}).status_code == 401
    client.headers["Authorization"] = "Bearer " + token
    assert client.get("/schema").json()["target"] == "target"
    for rows in ([], [{"a": 1}], [{"a": 2, "b": 1}, {"a": 1}], [{"a": "bad", "b": None}]):
        assert client.post("/predict", json={"rows": rows}).status_code == 422
    reply = client.post("/predict", json={"rows": [{"a": 12345, "b": None}] * 60})
    assert len(reply.json()["results"]) == 60
    assert reply.json()["warnings"]
    stats = r.request({"action": "list"})["traffic"]
    assert stats["requests"] == 5 and stats["errors"] == 4
    assert stats["alert"] and stats["rows"] == 60
    assert any(c["name"] is None for c in stats["changes"])
    assert "12345" not in (folder / "traffic.json").read_text()


def test_requests_are_read_the_way_the_model_was_trained(tmp_path):
    """Problems are named by field, and a column learned as text answers alike for 20, 20.0 and "20"."""
    rng = np.random.default_rng(4)
    spent = rng.integers(200, 9000, 240) / 10
    frame = pd.DataFrame({"spent": pd.Series(spent.round(1)).map(lambda v: f"{v:g}"), "senior": rng.integers(0, 2, 240),
                          "tier": rng.choice([" ", "gold", "tin"], 240, p=[.6, .3, .1]),
                          "left": np.where(spent + rng.normal(0, 90, 240) > 450, "Yes", "No")})
    path = tmp_path / "t.parquet"
    frame.to_parquet(path)
    run(frame, RunConfig(target="left", data=str(path), folds=2, max_experiments=2, positive="No"), FakePlanner(), tmp_path / "run")
    r = Registry(tmp_path / "registry")
    r.register(tmp_path / "run", "Churn", "", dict(threshold=.2))
    data = r.request({"action": "golive", "id": r.versions()[0]["id"], "note": "Ready"})
    try:
        v = r.versions()[0]
        assert v["stage"] == "production" and [h["action"] for h in v["history"]] == ["register", "approve", "promote"]
        [row] = data["sample"]["rows"]
        assert row["senior"] in (0, 1) and row["tier"] == "gold" and float(row["spent"])
        whole = next(s for s in frame.spent if "." not in s)
        ask = lambda *rows: r.test(v["id"], json.dumps({"rows": rows}))
        said = ask(*[{**row, "spent": value} for value in (whole, int(whole), float(whole))])
        assert len({json.dumps(x) for x in said["results"]}) == 1 and not said["warnings"]
        assert said["outcome"] == "No"
        assert all((x["prediction"] == "No") == (x["probability"] >= .2) for x in said["results"])
        assert any("left is not an input" in w for w in ask({**row, "left": "Yes"})["warnings"])
        for bad, words in (({"senior": 1}, "missing spent, tier"), ({**row, "Senior": 1}, "does not know: Senior"),
                           ({**row, "senior": "old"}, "senior requires finite numbers"), ({**row, "tier": []}, "tier must be")):
            with pytest.raises(ValueError, match=words):
                ask(bad)
        assert ask({**row, "senior": " "})["results"]   # an empty cell is a missing number
    finally:
        r.stop()


def test_batch_challenger_and_missing_source(registry, training, tmp_path):
    r = registry
    v = r.versions()[0]
    second = tmp_path / "rerun"
    shutil.copytree(training / "run", second)
    record = json.loads((second / "run.json").read_text())
    record["config"]["data"] = str(tmp_path / "missing.csv")
    (second / "run.json").write_text(json.dumps(record))
    other = r.register(second, "Example", "")
    assert r.versions()[0]["baselineNote"]
    out = tmp_path / "predicted.csv"
    opts = dict(action="batch", id=v["id"], input=str(training / "train.parquet"), output=str(out), challenger=other)
    batch = r.request(opts)["batch"]
    assert batch["score"]["rows"] == 180
    assert batch["score"] == batch["challenger"]["score"]
    assert batch["challenger"]["disagreement"] == 0
    assert max(c["shift"] for c in batch["changes"]) == 0
    assert "challenger_prediction" in pd.read_csv(out)
    with pytest.raises(ValueError, match="Schema changed"):
        r.request({**opts, "input": str(out)})
    shown = r.request({"action": "list", "id": v["id"]})
    assert shown["batch"] == batch and len(shown["history"]) == 1


def test_checks_are_kept_across_versions(registry, training, tmp_path):
    r, table = registry, tmp_path / "new.csv"
    frame = pd.read_parquet(training / "train.parquet")
    shutil.copytree(training / "run", tmp_path / "second")
    second = r.register(tmp_path / "second", "Example", "")
    first = r.versions()[1]["id"]

    def check(key, rows):
        rows.to_csv(table, index=False)
        return r.request(dict(action="batch", id=key, input=str(table)))["history"]

    check(first, frame)
    check(first, frame.assign(a=2.0))
    with (r.root / first / "history.jsonl").open("a") as log:
        log.write('{"at": "2026-\n')   # cut short by a crash
    history = check(second, frame.drop(columns="target").head(20))
    # The sort is by second and stable, so compare what each check recorded rather than the order.
    good, moved, small = sorted(history, key=lambda c: (c["version"], c["shift"] or 0))
    assert [good["version"], moved["version"], small["version"]] == [1, 1, 2]
    assert good["score"]["value"] > moved["score"]["value"]
    assert good["shift"] < .05 and good["moved"] == [] and not good["scheduled"]
    assert moved["shift"] >= .2 and "a" in moved["moved"]
    assert small["score"] is None and small["shift"] is None and small["moved"] == []


def test_export_and_snapshot_integrity(registry, tmp_path):
    r = registry
    v = r.versions()[0]
    dest = tmp_path / "bundle.zip"
    opts = dict(action="export", id=v["id"], output=str(dest))
    with pytest.raises(ValueError, match="Approve"):
        r.request(opts)
    r.transition(v["id"], "approve", "")
    r.request(opts)
    with zipfile.ZipFile(dest) as archive:
        assert {"predictor.joblib", "serving.py", "schema.json", "manifest.json", "Dockerfile"} <= set(archive.namelist())
        assert "run.json" not in archive.namelist()
        assert "COPY --chown=65534:65534" in archive.read("Dockerfile").decode()
        assert ".dockerignore" in archive.namelist()
        assert str(tmp_path) not in archive.read("manifest.json").decode()
    (r.root / v["id"] / "predictor.joblib").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        r.request(opts)
    with pytest.raises(ValueError, match="changed"):
        r.transition(v["id"], "promote", "")


def test_regression_categorical_batch_and_optional_exclusions(tmp_path):
    rng = np.random.default_rng(81)
    frame = pd.DataFrame({"x": rng.normal(size=180), "category": ["a", "b"] * 90,
                          "id": np.arange(180), "y": rng.normal(size=180)})
    dataset = tmp_path / "train.parquet"
    frame.to_parquet(dataset)
    run(frame, RunConfig(target="y", data=str(dataset), folds=2, max_experiments=1), FakePlanner(), tmp_path / "run")
    r = Registry(tmp_path / "registry")
    key = r.register(tmp_path / "run", "Regression", "")
    data = r.request(dict(action="list"))
    assert "id" not in data["sample"]["rows"][0]
    frame = frame.drop(columns="id")
    frame.loc[1, "category"] = "new"
    frame.loc[5, "y"] = None
    path = tmp_path / "batch.parquet"
    frame.to_parquet(path)
    result = r.request(dict(action="batch", id=key, input=str(path)))["batch"]
    assert result["score"]["metric"] == "MAE" and result["score"]["rows"] == 179
    assert any("unseen" in warning for warning in result["warnings"])
    r.transition(key, "approve", "")
    with pytest.raises(ValueError, match="numeric pipelines"):
        r.request(dict(action="onnx", id=key, output=str(tmp_path / "model.onnx")))


def test_numeric_onnx_export(registry, tmp_path):
    import onnxruntime as ort
    r = registry
    key = r.versions()[0]["id"]
    r.transition(key, "approve", "")
    path = tmp_path / "model.onnx"
    r.request(dict(action="onnx", id=key, output=str(path)))
    model = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert json.loads(model.get_modelmeta().custom_metadata_map["feature_names"]) == ["a", "b"]


def test_forest_onnx_export(training, tmp_path):
    import onnxruntime as ort
    frame = pd.read_parquet(training / "train.parquet")
    record = run(frame, RunConfig(target="target", data=str(training / "train.parquet"), folds=2, max_experiments=2,
                                  ensemble=False), FakePlanner(), tmp_path / "run")
    assert record["winner"]["model"].startswith("rf(")   # the forest that sums its trees in order
    r = Registry(tmp_path / "registry")
    r.register(tmp_path / "run", "Example", "Forest")
    key = r.versions()[0]["id"]
    r.transition(key, "approve", "")
    r.request(dict(action="onnx", id=key, output=str(tmp_path / "model.onnx")))
    ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])


def test_checks_gate_promotion_and_decisions_stick(registry, training, tmp_path):
    r = registry
    first = r.versions()[0]
    assert first["checks"] == [] and len(first["facts"]["folds"]) == 2
    strict = [dict(kind="cv", limit=2), dict(kind="slice", column="a", limit=0), dict(kind="slice", column="nope", limit=0),
              dict(kind="regression"), dict(kind="schema"), dict(kind="latency", limit=1e9), dict(kind="size", limit=1e9)]
    shown = r.request(dict(action="rules", id=first["id"], rules=strict))
    assert [c["status"] for c in shown["versions"][0]["checks"]] == ["fail", "pass", "skip", "skip", "skip", "pass", "pass"]
    assert [c["status"] for c in r.assess(training / "run")] == ["fail", "pass", "skip", "skip", "skip", "pass", "pass"]
    r.transition(first["id"], "approve", "")
    with pytest.raises(ValueError, match="Checks failed: Validation"):
        r.transition(first["id"], "promote", "")
    assert r.versions()[0]["stage"] == "approved"
    with pytest.raises(ValueError, match="Unknown check"):
        r.request(dict(action="rules", rules=[dict(kind="shell", limit=1)]))
    r.request(dict(action="rules", rules=[dict(kind="cv", limit=.5), dict(kind="regression"), dict(kind="schema")]))
    assert "checks" not in r.versions()[0]
    r.transition(first["id"], "promote", "")

    shutil.copytree(training / "run", tmp_path / "second")
    key = r.register(tmp_path / "second", "Example", "", decision=dict(threshold=.99, calibrate=True))
    second = r.find(r.versions(), key)
    assert [c["status"] for c in second["checks"]] == ["pass", "pass", "pass"]
    assert second["decision"] == dict(threshold=.99, calibrate=True)
    frame = pd.read_parquet(training / "train.parquet").drop(columns="target")
    plain, _, _ = r.runtime(r.find(r.versions(), first["id"])).score(frame)
    moved, _, _ = r.runtime(second).score(frame)
    assert 0 < moved.prediction.sum() < plain.prediction.sum()
    # Confidence follows the predicted class, also where the threshold overrules the larger probability.
    assert moved.confidence.between(0, 1).all() and (moved.confidence[moved.prediction == 1] >= .99).all()
    r.transition(key, "approve", "")
    with pytest.raises(ValueError, match="threshold"):
        r.request(dict(action="onnx", id=key, output=str(tmp_path / "model.onnx")))


def test_scheduled_scoring_follows_production_and_reports_drift(registry, training, tmp_path):
    from mlagent import cli, scheduler
    root, table, output = tmp_path / "runs", tmp_path / "new.csv", tmp_path / "scored.csv"
    frame = pd.read_parquet(training / "train.parquet")
    frame.to_csv(table, index=False)
    args = ["schedule", "score", f"--root={root}", f"--registry={registry.root}", "--model=Example", f"--data={table}"]
    assert cli.main([*args, f"--output={output}", "--every=daily"]) == 0

    assert scheduler.tick(root)
    first = scheduler.entries(root)[0]
    assert first["last"]["failed"] and "No version of Example is in production" in first["last"]["text"]
    key = registry.versions()[0]["id"]
    registry.transition(key, "approve", "")
    registry.transition(key, "promote", "")
    assert scheduler.tick(root, now=first["next"])
    last = scheduler.entries(root)[0]["last"]
    assert last["text"].startswith("Scored 180 rows with Example v1. Accuracy") and not last["alert"]
    assert len(pd.read_csv(output)) == 180

    frame.assign(a=2.0).to_csv(table, index=False)
    assert scheduler.tick(root, now=scheduler.entries(root)[0]["next"])
    last = scheduler.entries(root)[0]["last"]
    assert last["alert"] and "shifted in a" in last["text"]
    history = registry.request({"action": "list"})["history"]
    assert len(history) == 2 and all(c["scheduled"] for c in history)
    # The schedule keeps its outcomes, failures included, also when it is saved again.
    cli.main([*args, f"--output={output}", "--every=weekly"])
    kept = scheduler.entries(root)[0]
    assert kept["last"] is None and kept["history"][-1] == last
    assert [bool(h.get("failed")) for h in kept["history"]] == [True, False, False]
    with pytest.raises(ValueError, match="separate CSV"):
        cli.main([*args, f"--output={table}"])
    cli.main([*args, "--every=off"])
    assert scheduler.entries(root) == []


def test_regression_versions_return_a_range(tmp_path):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.normal(size=200), "seen": pd.date_range("2024-01-01", periods=200).astype(str)})
    frame["y"] = frame.x * 3 + rng.normal(size=200)
    folder, data = tmp_path / "run", tmp_path / "data.parquet"
    frame.to_parquet(data)
    recipe = {"name": "parts", "steps": [{"op": "month", "column": "seen", "name": "month", "derived_only": True}]}
    run(frame, RunConfig(target="y", data=str(data), max_experiments=1, features=recipe), FakePlanner(), folder)
    registry = Registry(tmp_path / "registry")
    key = registry.register(folder, "Y", "")
    v = registry.find(registry.versions(), key)
    out, warnings, counts = registry.runtime(v).score(frame[["x", "seen"]])
    assert ((out.low < out.prediction) & (out.prediction < out.high)).all()
    # Dates are always new, so they are neither compared for drift nor warned about.
    assert not warnings and len(counts) == 2
