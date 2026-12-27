import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from mlagent import RunConfig, run, tools
from mlagent.analysis import analyze
from mlagent.planner import ExperimentPlan
from mlagent.search import OptunaPlanner, Pruned


@pytest.mark.parametrize("name", ["xgboost", "catboost", "lightgbm", "extra_trees",
                                  "knn", "voting", "stacking", "blending"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_extra_models(tmp_path, name, task):
    x, y = load_iris(return_X_y=True, as_frame=True)
    if task == "classification":
        y = y.map({0:"a", 1:"b", 2:"c"})
    prof = {"task":task, "columns":{c:{"dtype":"numeric"} for c in x}}
    model = tools.build(ExperimentPlan(model=name, scale="standard"), prof, seed=2)
    model.fit(x, y)
    joblib.dump(model, tmp_path / "model")
    saved = joblib.load(tmp_path / "model")
    np.testing.assert_array_equal(saved.predict(x), model.predict(x))
    if task == "classification":
        assert saved.predict_proba(x).shape == (len(x), 3)
        assert set(saved.predict(x)) <= set(y)


@pytest.mark.parametrize("balance", ["weighted", "oversample", "undersample"])
def test_balance_fold_only(balance):
    x, y = load_iris(return_X_y=True, as_frame=True)
    prof = {"task":"classification","columns":{c:{"dtype":"numeric"} for c in x}}
    model = tools.build(ExperimentPlan(model="rf", balance=balance), prof, seed=2)
    model.fit(x.iloc[:110], y.iloc[:110])
    assert model.predict(x.iloc[110:]).shape == (40,)
    assert len(x) == 150


def test_optuna_pruning_and_restore():
    planner = OptunaPlanner()
    prof = dict(task="classification",excluded=[])
    planner.start(2,prof,[])
    history = []
    for i in range(3):
        planner.propose(prof, history)
        planner.check([.9])
        row = dict(stage="iterate",status="ok",score=.9,fold_scores=[.9,.9])
        planner.finish(row)
        history.append(row)
    planner.propose(prof,history)
    with pytest.raises(Pruned):
        planner.check([.1])
    row = dict(stage="iterate",status="pruned",fold_scores=[.1])
    planner.finish(row)
    history.append(row)
    restored = OptunaPlanner()
    restored.start(2,prof,history)
    assert restored.propose(prof,history) == planner.propose(prof,history)


def test_sweep_records_holdout(tmp_path):
    frame = load_iris(as_frame=True).frame
    result = run(frame,RunConfig(target="target", folds=3, max_experiments=5, patience=1),
                 OptunaPlanner(),tmp_path)
    assert len(result["experiments"]) == 5
    assert result["holdout"]["rows"] == 30
    assert all(r["status"] in ("ok","pruned") for r in result["experiments"])


@pytest.mark.parametrize("algorithm", ["kmeans","mixture"])
def test_cluster_reload(tmp_path, algorithm):
    frame = pd.DataFrame(dict(x=[1.,2.,3.,4.,30.,31.,32.,33.],c=list("aaaabbbb")))
    folder = tmp_path / "a"
    result = analyze(frame,"test","cluster",dict(columns=["x","c"],algorithm=algorithm),folder)
    assert result["winner"] == "2"
    assignments = pd.read_csv(folder / "assignments.csv")
    np.testing.assert_array_equal(assignments.cluster,tools.load_predictor(folder).predict(frame))
    assert sum(row[1] for row in result["preview"]) == len(frame)
    with pytest.raises(ValueError):
        analyze(frame,"test","cluster",dict(columns=["x"]),folder)


def test_seasonality_and_forward_windows(tmp_path):
    frame = pd.DataFrame(dict(time=pd.date_range("2024-01-01", periods=60), value=np.tile([2,6,1,3],15)))
    options = dict(time="time", target="value", horizon=4, period=4, folds=3)
    folder = tmp_path / "forecast"
    result = analyze(frame.iloc[::-1],"test","forecast", options, folder)
    assert result["season"] == [2,6,1,3]
    assert result["scores"][0]["score"] == 0
    table = pd.read_csv(folder / "backtests.csv")
    assert (pd.to_datetime(table.origin)<pd.to_datetime(table.time)).all()
    np.testing.assert_array_equal(pd.read_csv(folder / "forecast.csv").forecast,[2,6,1,3])
    with pytest.raises(ValueError,match="regular"):
        analyze(frame.iloc[sorted({*range(0,60,3),*range(1,60,7)})],"test","forecast",options,tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("name", ["xgboost", "catboost", "lightgbm"])
def test_booster_pipeline_replay_and_bundle(tmp_path, name):
    import zipfile
    from mlagent.experiments import Candidate, ManualPlanner
    from mlagent.production import Registry
    from mlagent.deployment import bundle
    from mlagent.reproduce import reproduce

    frame = load_iris(as_frame=True).frame
    source = tmp_path / "iris.parquet"
    frame.to_parquet(source)
    plan = ExperimentPlan(model=name, hyperparams={"n_estimators": 20}, balance="weighted")
    planner = ManualPlanner(candidates=[Candidate(plan=plan)])
    folder = tmp_path / "training"
    cfg = RunConfig(target="target", data=str(source), folds=2)
    record = run(frame, cfg, planner, folder)
    assert record["winner"]["model"] == plan.label()
    assert reproduce(folder,out=tmp_path / "replay")["comparison"]["status"] == "matched"
    registry = Registry(tmp_path / "registry")
    key = registry.register(folder, "Iris", "")
    card = registry.versions()[0]
    archive = tmp_path / "model.zip"
    bundle(registry.root / key, card, archive)
    with zipfile.ZipFile(archive) as z:
        assert name + "==" in z.read("requirements.txt").decode()
        assert "mlagent/models.py" in z.namelist()
    assert len(registry.runtime(card).score(frame.drop(columns="target"))[0]) == len(frame)
