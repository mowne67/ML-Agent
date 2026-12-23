import json

import numpy as np
import pandas as pd
import pytest

from mlagent import FakePlanner, RunConfig, cli, ensemble, policy, run, tools
from mlagent.planner import ExperimentPlan
from mlagent.production import Registry
from mlagent.reproduce import reproduce


def frame(seed=0, n=300):
    """A linear part and a step, so a tree model and a linear one each miss something."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    df = pd.DataFrame(X, columns=list("abcd"))
    df["y"] = 2 * X[:, 0] + np.where(X[:, 1] > 0, 2.0, -2.0) + rng.normal(size=n)
    return df


def saved(tmp_path, predictions, truth):
    """Experiment records with out-of-fold files, as a run leaves them."""
    records = []
    for i, pred in enumerate(predictions, 1):
        pd.DataFrame({"row": np.arange(len(truth)) + 1, "fold": np.arange(len(truth)) % 3 + 1,
                      "actual": truth, "pred": pred}).to_parquet(tmp_path / f"oof-{i}.parquet")
        records.append({"id": i, "status": "ok", "stage": "iterate", "label": f"m{i}", "oof": {"labels": []},
                        "score": -float(np.sqrt(np.mean((pred - truth) ** 2))),
                        "plan": ExperimentPlan(model="ridge", hyperparams={"alpha": i}).model_dump()})
    return records


def test_gate_takes_an_ensemble_only_for_a_cross_fitted_gain(tmp_path):
    rng = np.random.default_rng(0)
    truth = rng.normal(size=600)
    a, b = truth + rng.normal(size=600), truth + rng.normal(size=600)
    prof = {"task": "regression"}
    # Two candidates with independent errors: their average beats both.
    plan, note = ensemble.propose(saved(tmp_path, [a, b], truth), tmp_path, "neg_root_mean_squared_error", prof)
    assert note["status"] == "measured" and note["cross_fitted"] < note["best_single"]
    assert plan.model == "ensemble" and len(plan.members) == 2
    assert all(.3 <= m.weight <= .7 for m in plan.members) and abs(sum(m.weight for m in plan.members) - 1) < 1e-9
    # A candidate that only adds its own noise to the first one cannot help it.
    plan, note = ensemble.propose(saved(tmp_path, [a, a + rng.normal(size=600)], truth), tmp_path,
                                  "neg_root_mean_squared_error", prof)
    assert plan is None and note["status"] == "no_gain"
    plan, note = ensemble.propose(saved(tmp_path, [a], truth), tmp_path, "neg_root_mean_squared_error", prof)
    assert plan is None and note["status"] == "skipped"


def test_policy_judges_an_ensemble_by_its_members():
    df = cli.load_frame("demo:wine")
    prof = tools.profile(df, "target")
    member = lambda model, weight=.5, **kw: {"plan": {"model": model, **kw}, "weight": weight}
    good = ExperimentPlan(model="ensemble", members=[member("rf"), member("logreg")])
    assert policy.check(good, prof) == []
    assert tools.build(good, prof).fit(df.drop(columns="target"), df["target"]).predict_proba(df.head(3)).shape == (3, 3)
    # An ordinary plan keeps the saved form and hash it had before ensembles existed.
    assert "members" not in good.members[0].plan.model_dump()
    for members, reason in [
        ([member("rf", 1)], "at least two"),
        ([member("rf"), member("logreg", .4)], "sum to 1"),
        ([member("rf"), member("linear_svc")], "no class probabilities"),
        ([member("rf"), member("logreg", hyperparams={"C": 1e9})], "outside allowed range"),
        ([member("rf"), {"plan": good.model_dump(), "weight": .5}], "itself an ensemble"),
    ]:
        reasons = policy.check(ExperimentPlan(model="ensemble", members=members), prof)
        assert any(reason in r for r in reasons), (reason, reasons)
    assert policy.check(ExperimentPlan(model="rf", members=[member("rf"), member("logreg")]), prof)


def test_ensemble_wins_replays_and_can_be_switched_off(tmp_path):
    df = frame()
    table = tmp_path / "data.parquet"
    df.to_parquet(table)
    cfg = dict(target="y", folds=3, max_experiments=4, data=str(table))
    events = []
    record = run(df, RunConfig(**cfg), FakePlanner(), tmp_path / "on", on_event=events.append)
    won = record["experiments"][-1]
    assert record["winner"]["stage"] == "ensemble" and record["winner"]["id"] == won["id"] == 5
    assert record["ensemble"]["status"] == "measured"
    assert record["ensemble"]["cross_fitted"] < record["ensemble"]["best_single"]   # errors: lower is better
    assert [m["id"] for m in won["members"]] == [m["id"] for m in record["ensemble"]["members"]]
    weights = [m.weight for m in ExperimentPlan(**won["plan"]).members]
    assert abs(sum(weights) - 1) < 1e-9 and weights == sorted(weights, reverse=True)
    # It is not one of the planner's experiments, and the limit still stopped the search.
    assert record["stop_reason"] == "max_experiments"
    assert [e["budget"]["experiments"] for e in events if e["event"] == "experiment"][-2:] == [4, 4]
    assert "The winner averages" in (tmp_path / "on" / "report.md").read_text()
    predictor = tools.load_predictor(tmp_path / "on")
    assert len(predictor.predict(df.drop(columns="y").head(5))) == 5
    assert record["holdout"]["rows"] == 60

    replay = reproduce(tmp_path / "on", out=tmp_path / "rebuilt")["comparison"]
    assert replay["status"] == "matched" and replay["predictions"]

    registry = Registry(tmp_path / "registry")
    registry.register(tmp_path / "on", "Example", "An ensemble")
    key = registry.versions()[0]["id"]
    registry.transition(key, "approve", "")
    with pytest.raises(ValueError, match="one pipeline"):
        registry.request(dict(action="onnx", id=key, output=str(tmp_path / "model.onnx")))

    off = run(df, RunConfig(**cfg, ensemble=False), FakePlanner(), tmp_path / "off")
    assert "ensemble" not in off and off["winner"]["stage"] != "ensemble" and len(off["experiments"]) == 4


def test_ensemble_wins_with_a_feature_set(tmp_path):
    # Packaging must not ask the ensemble for one list of inputs: each member selects its own.
    df = frame()
    extra = dict(name="Extra", steps=[dict(name="no a", op="missing", column="a")])
    record = run(df, RunConfig(target="y", folds=3, max_experiments=4, features=extra), FakePlanner(), tmp_path)
    assert record["winner"]["stage"] == "ensemble" and "selected_features" not in record
    assert len(tools.load_predictor(tmp_path).predict(df.drop(columns="y").head(5))) == 5


def test_offline_sequence_runs_to_its_limit_despite_patience(tmp_path):
    record = run(frame(), RunConfig(target="y", folds=2, max_experiments=5, patience=1, ensemble=False),
                 FakePlanner(), tmp_path)
    assert len(record["experiments"]) == 5 and record["stop_reason"] == "max_experiments"


def test_cli_flag_and_recipe_carry_the_choice(tmp_path):
    assert cli.main(["run", "demo:wine", "--planner=fake", "--target=target", "--folds=2",
                     "--max-experiments=2", "--no-ensemble", "--out", str(tmp_path / "a")]) == 0
    recipe = json.loads((tmp_path / "a" / "recipe.json").read_text())
    assert recipe["config"]["ensemble"] is False
    assert cli.main(["run", "--recipe", str(tmp_path / "a" / "recipe.json"), "--out", str(tmp_path / "b")]) == 0
    assert "ensemble" not in json.loads((tmp_path / "b" / "run.json").read_text())
