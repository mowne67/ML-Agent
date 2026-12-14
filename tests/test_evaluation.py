import json

import numpy as np
import pandas as pd
import pytest

from mlagent import tools
from mlagent.controller import RunConfig, run
from mlagent.evaluation import Evaluation
from mlagent.planner import FakePlanner


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    root = tmp_path_factory.mktemp("validation")
    rng = np.random.default_rng(42)
    x = rng.normal(size=240)
    frame = pd.DataFrame(dict(x=x, z=rng.normal(size=len(x)), group=np.repeat(range(60), 4),
                              target=np.where(x + rng.normal(size=len(x)) > 0, "yes", "no")))
    path = root / "training.parquet"
    frame.to_parquet(path)
    config = RunConfig(target="target", data=str(path), group_col="group", max_experiments=2, folds=3)
    run(frame, config, FakePlanner(), root / "run")
    return Evaluation(root / "run")


def test_only_fold_predictions_and_no_holdout(binary):
    df, labels = binary.candidate(1)
    assert labels == ["no", "yes"]
    dev, hold = tools.split_holdout(binary.source, "target", .2, group_col="group")
    assert set(df.row) == set(dev.index + 1)
    assert df.row.is_unique and not set(hold.index+1).intersection(df.row)
    assert np.allclose(df.p0 + df.p1, 1)
    for fold, (_, test) in enumerate(tools._cv("classification", 3, 0, dev.target, dev.group.values), 1):
        assert set(df[df.fold == fold].row) == set(dev.index[test] + 1)
    assert not {"x", "z", "group"}.intersection(df.columns)


def test_comparison_threshold_group_and_cells(binary):
    result = binary.inspect(dict(id=1, compare=2, threshold=0, group=":x"))
    assert len(result["groups"]) == 5 and result["alternative"]
    assert result["matrix"][0][0] == result["matrix"][1][0] == 0
    assert len(result["curves"]) == 3
    json.dumps(result, allow_nan=False)
    cell = binary.inspect(dict(id=1, threshold=0, filter="cell", actual=0, pred=1, fold=1))
    assert all(r["actual"] == "no" and r["pred"] == "yes" and r["fold"] == 1 for r in cell["rows"])
    assert binary.inspect(dict(id=1))["matrix"][0][0] > 0


def test_playground_and_batch(binary, tmp_path):
    row = int(binary.candidate(1)[0].row.iloc[0])
    values = binary.request(dict(action="row", id=1, row=row))
    assert set(values) == {"x", "z"}
    prediction = binary.predict(dict(values=values))["preview"][0]
    assert prediction["confidence"] == max(prediction["P(yes)"], prediction["P(no)"])
    with pytest.raises(ValueError, match="missing columns"):
        binary.predict(dict(values={"x": 1}))
    path = tmp_path / "results.csv"
    binary.predict(dict(input=binary.run["config"]["data"], output=path))
    assert pd.read_csv(path).iloc[row-1].prediction == prediction["prediction"]
    with pytest.raises(ValueError, match="different output"):
        binary.predict(dict(input=binary.run["config"]["data"], output=binary.run["config"]["data"]))


def test_forward_regression_and_changed_source(tmp_path):
    rng = np.random.default_rng(123)
    frame = pd.DataFrame(dict(x=rng.normal(size=150), target=rng.normal(size=150), time=rng.permutation(150)))
    frame.index = np.arange(150) + 17
    path = tmp_path / "input.parquet"
    frame.to_parquet(path)
    run(frame, RunConfig(target="target", time_col="time", folds=3, data=str(path), max_experiments=1),
        FakePlanner(), tmp_path / "run")
    ev = Evaluation(tmp_path / "run")
    raw, _ = ev.candidate(1)
    assert set(raw.row) == set(np.argsort(frame.time.to_numpy())[30:120]+1)
    report = ev.inspect(dict(id=1, filter="over", group="@target"))
    assert sum(report["hist"][1]) == 90
    assert report["metrics"]["MAE"] == pytest.approx((raw.actual-raw.pred).abs().mean())
    assert all(r["residual"] < 0 for r in report["rows"])
    frame.iloc[::-1].to_parquet(path)
    with pytest.raises(ValueError, match="source has changed"):
        ev.request(dict(action="row", id=1, row=int(raw.row.iloc[0])))


def test_predictions_come_from_the_estimator_for_that_fold(tmp_path):
    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = pd.DataFrame({"x": np.arange(30)})
    y = x.x ** 2
    path = tmp_path / "oof.parquet"
    tools.evaluate(make_pipeline(StandardScaler(), DummyRegressor()), x, y, "regression",
                   "neg_mean_absolute_error", folds=3, predictions=path)
    rows = pd.read_parquet(path)
    for fold, (train, test) in enumerate(tools._cv("regression", 3, 0, y), 1):
        part = rows[rows.fold == fold]
        assert set(part.row) == set(test + 1)
        assert np.allclose(part.pred, y.iloc[train].mean())
        assert not np.isclose(part.pred.iloc[0], y.mean())


def test_intervals_explanations_slices_learning_and_calibration(binary):
    for entry in binary.run["experiments"]:
        low, high = entry["interval"]
        assert low < high and low - .1 <= entry["score"] <= high + .1
    held = binary.run["holdout"]
    assert held["interval"][0] <= held["score"] <= held["interval"][1]
    row = int(binary.source.x.idxmax()) + 1
    why = binary.explain(dict(row=row))
    assert why["effects"][0]["name"] == "x" and why["of"] == "P(yes)"
    typed = binary.explain(dict(values=binary.source.iloc[row-1][["x", "z"]].astype(str).to_dict()))
    assert typed["output"] == pytest.approx(why["output"])
    found = binary.slices(dict(id=1))
    worst = found["slices"][0]
    assert worst["where"][0][0] == "x" and worst["error"] > found["overall"] and worst["rows"] >= found["least"]
    assert binary.inspect(dict(id=1, where=worst["where"]))["count"] == worst["rows"]
    curve = binary.learning(dict(id=1))
    assert len(curve["sizes"]) == len(curve["validation"]) >= 2 and curve["verdict"]
    plain, fixed = binary.inspect(dict(id=1)), binary.inspect(dict(id=1, calibrate=True))
    assert 0 < fixed["auc"]["Brier score"] < plain["auc"]["Brier score"] + .02
    json.dumps([why, found, curve, fixed], default=tools._jsonable, allow_nan=False)
