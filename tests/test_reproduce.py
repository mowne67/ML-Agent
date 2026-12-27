import json
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest

from mlagent import tools
from mlagent.controller import RunConfig, run
from mlagent.planner import FakePlanner
from mlagent.reproduce import reproduce


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("replay")
    x = np.random.default_rng(25).normal(size=180)
    df = pd.DataFrame(dict(x=x, y=2*x + np.sin(x), day=np.arange(len(x))[::-1]))
    table = root / "private-name.parquet"
    df.to_parquet(table)
    run(df, RunConfig(target="y", time_col="day", data=str(table), folds=3, max_experiments=1),
        FakePlanner(), root / "run")
    return root / "run"


def test_roundtrip_and_lineage(source, tmp_path, monkeypatch):
    original = (source / "run.json").read_bytes()
    spec = reproduce(source)
    assert spec["ready"] and spec["spec"]["partitions"]["holdout"]
    archive = tmp_path / "model.zip"
    reproduce(source, export=archive, include_data=True)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {"data.parquet", "requirements.txt", "replay.json", "README.md"}
    monkeypatch.setattr(tools, "score_holdout", lambda *a: pytest.fail("holdout scored twice"))
    monkeypatch.setattr(FakePlanner, "propose", lambda *a: pytest.fail("planner ran"))
    result = reproduce(archive, out=tmp_path / "copy")
    diff = result["comparison"]
    assert diff["origin"] == spec["fingerprint"] and diff["status"] == "matched"
    assert diff["predictions"] and diff["partitions"] and diff["environment"]
    assert all(x["actual"] == x["expected"] > 0 for x in diff["scores"])
    record = json.loads((tmp_path / "copy/run.json").read_text())
    assert "holdout" not in record and record["replay"] == diff
    assert all((tmp_path / "copy" / k).samefile(v) for k, v in record["artifacts"].items())
    assert reproduce(tmp_path / "copy")["ready"]
    assert (source / "run.json").read_bytes() == original
    with pytest.raises(ValueError, match="new folder"):
        reproduce(archive, out=tmp_path / "copy")


def test_no_data_export_and_stale_source(source, tmp_path):
    archive = tmp_path / "recipe.zip"
    reproduce(source, export=archive)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {"replay.json", "requirements.txt", "README.md"}
        assert b"private-name" not in z.read("replay.json")
        # A version that does not know an option refuses a file that names it.
        assert not {"features", "task", "positive", "component"} & set(json.loads(z.read("replay.json")))
    assert reproduce(archive)["data"] == "missing"
    table = source.parent / "private-name.parquet"
    assert reproduce(archive, data=table)["ready"]
    changed = tmp_path / "changed.parquet"
    pd.read_parquet(table).iloc[::-1].to_parquet(changed)
    assert reproduce(archive, data=changed)["data"] == "changed"
    with pytest.raises(ValueError, match="Restore"):
        reproduce(archive, data=changed, out=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_integrity_and_legacy(source, tmp_path):
    local = tmp_path / "original"
    shutil.copytree(source, local)
    record = json.loads((local / "run.json").read_text())
    record["experiments"][0]["fold_scores"][0] += 0.01
    (local / "run.json").write_text(json.dumps(record))
    assert not reproduce(local)["ready"]
    (local / "predictor.joblib").write_bytes(b"modified")
    assert reproduce(local)["files"]["predictor.joblib"] == "changed"
    record.pop("partitions")
    record.pop("evidence")
    record["experiments"][0]["oof"].pop("fingerprint")
    (local / "run.json").write_text(json.dumps(record))
    (local / f"oof-{record['winner']['id']}.parquet").unlink()
    old = reproduce(local)
    assert old["ready"] and old["files"]["predictor.joblib"] == "unverified"
    assert reproduce(local, out=tmp_path / "copy")["comparison"]["status"] == "different"


def test_changed_partitions_and_unexpected_files(source, tmp_path):
    path = tmp_path / "bad.zip"
    spec = reproduce(source)["spec"]
    spec["partitions"]["validation"] = "0"*64
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("replay.json", json.dumps(spec))
    with pytest.raises(ValueError, match="rows changed"):
        reproduce(path, data=source.parent / "private-name.parquet", out=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("../predictor.joblib", b"test")
    with pytest.raises(ValueError, match="Unexpected"):
        reproduce(path)


def test_changed_plan_and_prediction_mismatch(source, tmp_path):
    path = tmp_path / "replaced.zip"
    info = reproduce(source)
    spec = info["spec"]
    spec["predictions"] = "0"*64
    spec["environment"]["python"] = "3.10.0"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("replay.json", json.dumps(spec))
    data = source.parent / "private-name.parquet"
    with pytest.raises(ValueError, match="plan changed"):
        reproduce(path, data=data, out=tmp_path / "copy", expect=info["fingerprint"])
    result = reproduce(path, data=data, out=tmp_path / "copy")
    assert not result["comparison"]["environment"]
    assert result["comparison"]["status"] == "different"
    assert not result["comparison"]["predictions"]
    assert all(x["actual"] == x["expected"] for x in result["comparison"]["scores"])


def test_registration_requires_original_predictor(source, tmp_path):
    from mlagent.production import Registry

    local = tmp_path / "original"
    shutil.copytree(source, local)
    (local / "predictor.joblib").write_bytes(b"changed")
    registry = Registry(tmp_path / "registry")
    with pytest.raises(ValueError, match="integrity check failed for predictor.joblib"):
        registry.register(local, "Test", "")
    assert registry.versions() == []
