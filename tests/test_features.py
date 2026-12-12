import json
import zipfile
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine
from mlagent import FakePlanner, RunConfig, run, tools
from mlagent.features import Engineer, validate
from mlagent.reproduce import reproduce


def test_training_only_statistics_and_strict_history():
    frame = pd.DataFrame(dict(v=[1., 3., 5., 9.], time=[1, 2, 2, 4], cat=list("aabb")))
    steps = [dict(name=op, op=op, column="v", value=2) for op in ("lag", "rolling", "bins")]
    steps.append(dict(name="freq", op="frequency", column="cat"))
    tr = Engineer(steps, "time").fit(frame)
    test = pd.DataFrame(dict(v=[100., 200., 300.], time=[2, 3, 5], cat=list("aca")))
    out = tr.transform(test)
    np.testing.assert_allclose(out.lag, [np.nan, 3, 5], equal_nan=True)
    np.testing.assert_allclose(out["rolling"], [1, 4, 7])
    assert list(out.freq) == [.5, 0, .5]
    assert list(out.bins) == [1, 1, 1]
    pd.testing.assert_frame_equal(out.iloc[[2]], tr.transform(test.iloc[[2]]))


def test_expressions_dates_and_text():
    x = pd.DataFrame(dict(v=[1, 2], w=[0, 3], text=["two words", None], date=["2025-04-10", "bad"]))
    steps = [dict(name=k, op=k, column=c) for k, c in [('month','date'), ('words','text'), ('missing','text')]]
    steps += [dict(name="custom", op="formula", column="v", value="sqrt(x * x) + 2"),
              dict(name="r", op="ratio", column="v", other="w")]
    out = Engineer(steps).fit_transform(x)
    assert out.month.iloc[0] == 4 and pd.isna(out.month.iloc[1])
    assert out.words.iloc[0] == 2 and out.missing.iloc[1] == 1
    assert list(out.custom) == [3, 4] and pd.isna(out.r.iloc[0])
    with pytest.raises(ValueError):
        Engineer([dict(name="bad", op="formula", column="v", value="x.mean()")]).fit_transform(x)


def test_gate_protects_exclusions_and_target():
    profile = dict(columns={"id": {}, "x": {"dtype":"numeric"}}, excluded=["id"], target="label")
    for source in ("id", "label", "unknown"):
        with pytest.raises(ValueError):
            validate(dict(name="Test", steps=[dict(name="flag", column=source, op="missing")]), profile, None)


def test_features_replay_raw_input_and_selection(tmp_path):
    frame = load_wine(as_frame=True).frame
    path = tmp_path / "raw.parquet"
    frame.to_parquet(path)
    recipe = dict(name="Wine", steps=[dict(name="strength", column="alcohol", op="bins", value=5, derived_only=True),
                                     dict(name="interaction", column="alcohol", other="ash", op="product")], keep=6)
    cfg = RunConfig(data=str(path), target="target", features=recipe, folds=2, max_experiments=1)
    folder = tmp_path / "run"
    record = run(frame, cfg, FakePlanner(), folder)
    assert len(record["selected_features"]) == 6
    assert json.loads((folder / "schema.json").read_text())["features"] == recipe
    x = frame.drop(columns="target").head()
    assert "alcohol" not in tools.load_predictor(folder).named_steps["pre"].transformers_[0][2]
    result = tools.load_predictor(folder).predict(x)
    archive = tmp_path / "replay.zip"
    reproduce(folder, export=archive, include_data=True)
    assert json.loads(zipfile.ZipFile(archive).read("replay.json"))["features"] == recipe
    assert reproduce(archive, out=tmp_path / "copy")["comparison"]["status"] == "matched"
    np.testing.assert_array_equal(result, tools.load_predictor(tmp_path / "copy").predict(x))


def test_history_in_standalone_export(tmp_path):
    import subprocess
    import sys
    from mlagent.production import Registry
    from mlagent.deployment import bundle

    rng = np.random.default_rng(42)
    frame = pd.DataFrame(dict(t=np.arange(120), x=rng.normal(size=120), y=rng.normal(size=120)))
    path = tmp_path / "raw.parquet"
    frame.to_parquet(path)
    recipe = dict(name="History", steps=[dict(name="previous", column="x", op="lag", value=1)])
    cfg = RunConfig(data=str(path), target="y", time_col="t", features=recipe, folds=2, max_experiments=1)
    folder = tmp_path / "run"
    run(frame, cfg, FakePlanner(), folder)
    registry = Registry(tmp_path / "registry")
    key = registry.register(folder, "History", "")
    card = registry.versions()[0]
    archive = tmp_path / "predict.zip"
    bundle(registry.root / key, card, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp_path / "standalone")
    code = """
import sys, json
sys.path.insert(0, '.')
import serving, pandas as pd
from pathlib import Path
runtime = serving.Runtime(Path('.'), json.load(open('manifest.json'))['hashes'])
print(runtime.score(pd.DataFrame(dict(t=[121], x=[1.])))[0]["prediction"].iloc[0])
"""
    result = subprocess.check_output([sys.executable, "-I", "-c", code], cwd=tmp_path / "standalone")
    assert float(result) == pytest.approx(tools.load_predictor(folder).predict(pd.DataFrame(dict(t=[121], x=[1.])))[0])
