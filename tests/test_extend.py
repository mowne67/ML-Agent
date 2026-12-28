"""A finished run can try more models: one leaderboard, one winner, and nothing lost on the way."""
import json

import pytest
from sklearn.datasets import load_diabetes, load_iris

from mlagent import reproduce, tools
from mlagent.controller import ROUND, RunConfig, extend, run
from mlagent.experiments import Candidate, ManualPlanner
from mlagent.planner import ExperimentPlan, FakePlanner

FRAME = load_iris(as_frame=True).frame


class Scripted:
    """Proposes the given plans in order."""
    name = "scripted"
    patient = False

    def __init__(self, *plans):
        self.plans = list(plans)

    def propose(self, prof, history):
        return self.plans.pop(0) if self.plans else None


def finished(folder, frame=FRAME, experiments=2, data="demo:iris", **kw):
    cfg = RunConfig(target="target", folds=2, max_experiments=experiments, data=data, **kw)
    return run(frame, cfg, FakePlanner(), folder)


def queue(*plans, **kw):
    return ManualPlanner(candidates=[Candidate(plan=p) for p in plans], **kw)


def test_new_models_join_the_run_and_take_over_the_win(tmp_path):
    first = finished(tmp_path, ensemble=False)
    more = extend(FRAME, Scripted(ExperimentPlan(model="logreg", hyperparams={"C": 5}, scale="standard"),
                                  ExperimentPlan(model="knn", scale="standard")), tmp_path, max_experiments=2)
    assert more["experiments"][:2] == first["experiments"]
    assert [e["id"] for e in more["experiments"]] == [1, 2, 3, 4]
    assert more["winner"]["id"] > 2, "the added models are better on this table"
    assert more["holdout"]["uses"] == 2 and "uses" not in first["holdout"]
    assert [(r["planner"], r["from"], r["id"]) for r in more["rounds"]] == [
        ("fake", 0, first["winner"]["id"]), ("scripted", 2, more["winner"]["id"])]
    assert more["planner"] == "fake" and more["config"] == first["config"]
    assert more["limits"]["max_experiments"] == 4
    assert not {"recipe", "previous", "checkpoint"} & set(more)
    assert not (tmp_path / ROUND).exists() and not (tmp_path / ".next").exists()
    assert json.loads((tmp_path / "schema.json").read_text())["model"] == more["experiments"][more["winner"]["id"] - 1]["model"]
    assert set(reproduce.check_run(tmp_path)[2].values()) == {"matched"}
    assert len(tools.load_predictor(tmp_path).predict(FRAME.drop(columns="target"))) == len(FRAME)


def test_an_unbeaten_winner_keeps_its_one_holdout_score(tmp_path, monkeypatch):
    first = finished(tmp_path, ensemble=False)
    monkeypatch.setattr(tools, "score_holdout", lambda *a, **kw: pytest.fail("holdout scored again"))
    more = extend(FRAME, queue(ExperimentPlan(model="rf", hyperparams={"n_estimators": 20, "max_depth": 1})), tmp_path)
    assert more["winner"]["id"] == first["winner"]["id"] and more["holdout"] == first["holdout"]


def test_a_failed_or_empty_round_leaves_the_finished_run_alone(tmp_path):
    finished(tmp_path)
    before = {f.name: f.read_bytes() for f in tmp_path.iterdir() if f.suffix in (".json", ".joblib", ".parquet")}

    class Broken(Scripted):
        def propose(self, prof, history):
            raise RuntimeError("signed out")

    with pytest.raises(RuntimeError, match="No models were added.*signed out"):
        extend(FRAME, Broken(), tmp_path)
    with pytest.raises(RuntimeError, match="No models were added"):
        extend(FRAME, Scripted(), tmp_path)
    winner = json.loads((tmp_path / "run.json").read_text())["experiments"][0]["plan"]
    with pytest.raises(ValueError, match="already in this run"):
        extend(FRAME, queue(ExperimentPlan(**winner)), tmp_path)
    changed = FRAME.copy()
    changed.iloc[0, 0] += 1
    with pytest.raises(ValueError, match="data changed"):
        extend(changed, FakePlanner(), tmp_path)
    assert before == {f.name: f.read_bytes() for f in tmp_path.iterdir() if f.suffix in (".json", ".joblib", ".parquet")}


@pytest.mark.parametrize("crash", ["training", "packaging"])
def test_an_interrupted_round_keeps_the_old_result_and_resumes(tmp_path, monkeypatch, crash):
    first = finished(tmp_path, ensemble=False)
    predictor = (tmp_path / "predictor.joblib").read_bytes()
    plans = [ExperimentPlan(model="logreg", hyperparams={"C": 5}, scale="standard"), ExperimentPlan(model="knn", scale="standard")]

    def disconnect(event):
        if crash == "training" and event["event"] == "experiment":
            raise SystemExit("connection lost")

    train = tools.train
    if crash == "packaging":
        monkeypatch.setattr(tools, "train", lambda *a, **kw: (_ for _ in ()).throw(SystemExit()))
    with pytest.raises(SystemExit):
        extend(FRAME, queue(*plans), tmp_path, disconnect)
    monkeypatch.setattr(tools, "train", train)
    assert json.loads((tmp_path / "run.json").read_text()) == first
    assert (tmp_path / "predictor.joblib").read_bytes() == predictor
    assert set(reproduce.check_run(tmp_path)[2].values()) == {"matched"}

    from mlagent.cli import main
    assert main(["resume", str(tmp_path)]) == 0
    more = json.loads((tmp_path / "run.json").read_text())
    assert [e["model"] for e in more["experiments"][2:]] == ["logreg", "knn"]
    assert more["status"] == "completed" and more["holdout"]["uses"] == 2
    assert not (tmp_path / ROUND).exists()


def test_a_new_round_keeps_what_an_interrupted_one_measured(tmp_path):
    finished(tmp_path, ensemble=False)

    def disconnect(event):
        if event["event"] == "experiment":
            raise SystemExit()

    with pytest.raises(SystemExit):
        extend(FRAME, Scripted(ExperimentPlan(model="knn", scale="standard")), tmp_path, disconnect)
    more = extend(FRAME, Scripted(ExperimentPlan(model="logreg", scale="standard")), tmp_path, max_experiments=1)
    assert [e["model"] for e in more["experiments"][2:]] == ["knn", "logreg"]
    assert [r["from"] for r in more["rounds"]] == [0, 2, 3]


def test_offline_rounds_do_not_repeat_themselves(tmp_path):
    finished(tmp_path, experiments=3, ensemble=False)
    for _ in range(2):
        record = extend(FRAME, FakePlanner(), tmp_path, max_experiments=2)
    hashes = [e["plan_hash"] for e in record["experiments"]]
    assert len(hashes) == 7 == len(set(hashes)) and all(e["status"] == "ok" for e in record["experiments"])

    # Once every family has been tried, it varies the models it has.
    history = [{"status": "ok", "score": 1 - i / 100, "plan": p.model_dump(), "plan_hash": p.hash()}
               for i, p in enumerate(FakePlanner()._queue(record["profile"]))]
    planner = FakePlanner()
    planner.continue_from(record["profile"], history)
    assert planner.upcoming(record["profile"])[0].startswith("rf(max_depth=5")


def test_optuna_continues_its_own_trials_and_ignores_other_planners(tmp_path):
    from mlagent.search import OptunaPlanner
    diabetes = load_diabetes(as_frame=True).frame
    cfg = dict(target="target", folds=2, ensemble=False, data="demo:diabetes")
    whole = run(diabetes, RunConfig(max_experiments=5, **cfg), OptunaPlanner(), tmp_path / "whole")
    run(diabetes, RunConfig(max_experiments=3, **cfg), OptunaPlanner(), tmp_path / "parts")
    parts = extend(diabetes, OptunaPlanner(), tmp_path / "parts", max_experiments=2)
    assert [e["plan"] for e in parts["experiments"]] == [e["plan"] for e in whole["experiments"]]

    finished(tmp_path / "mixed", diabetes, data="demo:diabetes", ensemble=False)
    mixed = extend(diabetes, OptunaPlanner(), tmp_path / "mixed", max_experiments=2)
    assert mixed["experiments"][2]["plan"] == whole["experiments"][1]["plan"]


def test_goals_of_a_queue_judge_every_model(tmp_path):
    finished(tmp_path, ensemble=False)
    more = extend(FRAME, queue(ExperimentPlan(model="logreg", scale="standard"), size_mb=0.005), tmp_path)
    assert more["experiments"][more["winner"]["id"] - 1]["model"] == "logreg"
    assert [e["meets_goals"] for e in more["experiments"]] == [False, False, True]
    again = extend(FRAME, Scripted(ExperimentPlan(model="rf", hyperparams={"n_estimators": 100})), tmp_path)
    assert again["experiments"][-1]["meets_goals"] is False and "0.005 MB" in again["selection"]


def test_ensembles_are_looked_for_again(tmp_path):
    finished(tmp_path, load_diabetes(as_frame=True).frame, data="demo:diabetes")
    more = extend(load_diabetes(as_frame=True).frame, Scripted(ExperimentPlan(model="ridge", scale="standard"),
                  ExperimentPlan(model="extra_trees")), tmp_path)
    assert more["ensemble"]["status"] in ("measured", "no_gain")
    assert max(m["id"] for m in more["ensemble"]["members"]) > 2


def test_changed_libraries_need_a_new_run(tmp_path):
    finished(tmp_path)
    recipe = json.loads((tmp_path / "recipe.json").read_text())
    recipe["environment"]["scikit-learn"] = "0.1"
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="scikit-learn 0.1 is now"):
        extend(FRAME, FakePlanner(), tmp_path)


def test_command_line_and_registry(tmp_path, capsys, monkeypatch):
    import io
    from mlagent.cli import main
    from mlagent.production import Registry
    folder = tmp_path / "one"
    finished(folder, ensemble=False)
    registry = Registry(tmp_path / "registry")
    registry.root.mkdir(exist_ok=True)
    registry.register(folder, "Iris", "")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(folder, "Iris", "")
    given = {"candidates": [{"plan": {"model": "logreg", "hyperparams": {"C": 5}, "scale": "standard"}}]}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(given)))
    capsys.readouterr()
    assert main(["extend", "--events", "--manual-stdin", "--", str(folder)]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[0]["round"]["from"] == 2 and len(events[0]["experiments"]) == 2
    assert len(events[0]["round"]["queue"]["candidates"]) == 1
    registry.register(folder, "Iris", "")   # another winner, so another version
    assert main(["extend", "--planner", "fake", "--max-experiments", "1", str(folder)]) == 0
    assert len(json.loads((folder / "run.json").read_text())["rounds"]) == 3
    capsys.readouterr()
    assert main(["environment"]) == 0
    assert "scikit-learn" in json.loads(capsys.readouterr().out)
