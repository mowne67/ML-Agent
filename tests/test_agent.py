import json

import pytest

from mlagent.agent import propose
from mlagent.cli import load_frame
from mlagent.controller import RunConfig, run
from mlagent.experiments import ManualPlanner
from mlagent.planner import ExperimentPlan, FakePlanner, context


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    return run(load_frame("demo:wine"), RunConfig(target="target", folds=2, max_experiments=1),
               FakePlanner(), tmp_path_factory.mktemp("parent"))


def spec(**updates):
    return dict(objective="Identify cultivars", memory={"constraints":"pre-harvest only"},
                decisions=[], score_target=None, limit=3, focus="explore") | updates


def test_offline_uses_evidence_and_strategy(parent):
    other = {**parent, "dataset_id": "different"}
    result = propose([parent, other], spec(focus="refine"))
    assert result["measured"] == 1
    assert len(result["plans"]) == 3
    assert {p["hyperparams"]["max_depth"] for p in result["plans"]} == {3, 6, 9}
    fast = propose([parent], spec(focus="speed", limit=1))
    assert fast["plans"][0]["model"] == "logreg"


def test_provider_gets_goal_and_no_holdout_or_raw_rows(parent):
    class Stub:
        def __init__(self):
            self.plans = iter([
                ExperimentPlan.model_validate(parent["experiments"][0]["plan"]),
                ExperimentPlan(model="rf", hyperparams={"n_estimators": 1}),
                ExperimentPlan(model="ridge", drop_columns=parent["profile"]["excluded"]),
            ])

        def propose(self, profile, history):
            data = context(profile, history)
            assert data["agent_brief"]["memory"]["constraints"] == "pre-harvest only"
            assert data["agent_brief"]["objective"] == "Identify cultivars"
            assert not {"holdout", "rows", "data", "oof"}.intersection(data)
            return next(self.plans)

    result = propose([parent], spec(), Stub())
    assert len(result["skipped"]) == 2
    assert [p["model"] for p in result["plans"]] == ["ridge"]
    json.dumps(result)


@pytest.mark.parametrize("threshold, expected", [(9999,1),(0,2)])
def test_regression_goal_uses_display_units(tmp_path, threshold, expected):
    queue = ManualPlanner(score_target=threshold, candidates=[
        {"plan":{"model":"ridge"}}, {"plan":{"model":"ridge","hyperparams":{"alpha":2}}}])
    record = run(load_frame("demo:diabetes"), RunConfig(target="target", folds=2), queue, tmp_path)
    assert len(record["experiments"]) == expected
    assert (record["stop_reason"] == "goal_reached") == (expected == 1)


def test_declined_pipelines_are_skipped(parent):
    first = propose([parent], spec(limit=2))
    second = propose([parent], spec(limit=2, declined=first["plans"]))
    assert all(p not in first["plans"] for p in second["plans"])
    assert any("declined" in s for s in second["skipped"])


def test_target_reached_on_final_batch(tmp_path):
    queue = ManualPlanner(score_target=0.01, candidates=[{"plan": {"model": "ridge"}}])
    record = run(load_frame("demo:wine"), RunConfig(target="target", folds=2), queue, tmp_path)
    assert record["stop_reason"] == "goal_reached"
    assert record["queue"]["score_target"] == 0.01
