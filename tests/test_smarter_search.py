"""Planner features, prediction ranges, dates and text, earlier runs, screening, leak evidence and the report."""
import json

import numpy as np
import pandas as pd
import pytest

from mlagent import cli, features, policy, tools
from mlagent.controller import RunConfig, prepare, run
from mlagent.evaluation import Evaluation
from mlagent.serving import with_range
from mlagent.planner import (ExperimentPlan, FakePlanner, FeatureProposal, PlanProposal, _opening, _sequence,
                             baseline_plan, context)


@pytest.fixture(scope="module")
def orders():
    rng = np.random.default_rng(0)
    n = 400
    when = pd.Series(pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 500 * 24 * 60, n), unit="min"))
    fee, tenure = rng.normal(50, 10, n), rng.integers(1, 60, n)
    words = np.array("late delivery broken box great service slow refund happy".split())
    return pd.DataFrame({
        "created": when.dt.strftime("%Y-%m-%d %H:%M"), "fee": fee.round(2), "tenure": tenure,
        "area": rng.choice(["north", "south", "east"], n),
        "comment": [" ".join(rng.choice(words, rng.integers(5, 14))) for _ in range(n)],
        "price": (fee / tenure * 10 + when.dt.month * 2 + rng.normal(0, 1, n)).round(3)})


class Fixed:
    """Proposes the given plans, then stops."""
    name, patient = "fixed", False

    def __init__(self, *plans):
        self.plans = list(plans)

    def propose(self, prof, history):
        return self.plans.pop(0) if self.plans else None


def test_planner_features_run_inside_the_folds_and_reach_the_packaged_model(orders, tmp_path):
    proposal = PlanProposal(stop=False, rationale="", model="ridge", hyperparams=[], impute_numeric="median",
                            encode_categorical="onehot", encode_text="words", scale="standard", drop_columns=["comment", "created"],
                            new_features=[FeatureProposal(name="fee_per_month", op="ratio", column="fee", other="tenure", value=None),
                                          FeatureProposal(name="fee_bin", op="bins", column="fee", other="", value="4")])
    plan = proposal.to_plan(tools.profile(orders, "price"))
    assert plan.encode_text == "category"      # it drops the only text, so how to read one means nothing
    plain = plan.model_copy(update={"features": []})
    assert "features" not in plain.model_dump() and plan.hash() != plain.hash()
    assert ExperimentPlan.model_validate(plan.model_dump()).hash() == plan.hash()

    record = run(orders, RunConfig(target="price", ensemble=False), Fixed(plain, plan), tmp_path / "run")
    without, with_it = record["experiments"][1:]
    assert record["winner"]["id"] == with_it["id"] and "fee_per_month" in with_it["label"]
    assert with_it["score"] > without["score"] * .5      # a ratio no linear model can find by itself
    schema = json.loads((tmp_path / "run/schema.json").read_text())
    assert [s["name"] for s in schema["features"]["steps"]] == ["fee_per_month", "fee_bin"]
    rows = orders.drop(columns="price").head(5)
    assert np.isfinite(tools.load_predictor(tmp_path / "run").predict(rows)).all()


@pytest.mark.parametrize("step, reason", [
    ({"op": "ratio", "column": "fee", "other": "area"}, "requires numeric"),
    ({"op": "log", "column": "comment"}, "requires numeric"),
    ({"op": "log", "column": "created"}, "excluded"),
    ({"op": "log", "column": "nope"}, "unavailable"),
    ({"op": "lag", "column": "fee", "value": 1}, "history"),
    ({"op": "formula", "column": "fee", "value": "__import__('os')"}, "Use x"),
    ({"op": "log", "column": "fee", "name": "fee"}, "unique feature name"),
    ({"op": "log", "column": "tenure"}, "Keep the source"),
])
def test_the_gate_checks_planner_features(orders, step, reason):
    prof = prepare(orders, RunConfig(target="price"))[3]
    plan = ExperimentPlan(model="ridge", drop_columns=["comment", "created", "tenure"],
                          features=[{"name": "extra", **step}])
    assert any(reason in r for r in policy.check(plan, prof)), policy.check(plan, prof)


def test_dates_and_text_are_recognised_and_their_parts_can_be_used(orders, tmp_path):
    prof = tools.profile(orders, "price")
    assert {c: i["kind"] for c, i in prof["columns"].items() if "kind" in i} == {"created": "date", "comment": "text"}
    assert prof["excluded"] == ["created"] and prof["text"] == ["comment"]
    recipe = {"name": "parts", "steps": [
        {"op": "month", "column": "created", "name": "month", "derived_only": True},
        {"op": "words", "column": "comment", "name": "words", "derived_only": True}]}
    record = run(orders, RunConfig(target="price", features=recipe, max_experiments=2), FakePlanner(), tmp_path / "run")
    assert record["profile"]["excluded"] == []
    assert "created" in [r["column"] for r in record["importances"]]
    column = json.loads((tmp_path / "run/schema.json").read_text())["columns"][0]
    assert column["used"] and column["kind"] == "date" and "categories" not in column
    # The raw column would still be an identifier, so using it as it stands is refused.
    with pytest.raises(ValueError, match="excluded"):
        prepare(orders, RunConfig(target="price", features={"name": "x", "steps": [
            {"op": "month", "column": "created", "name": "month"}]}))


@pytest.mark.parametrize("values, kind", [
    (["2024-03-01", "2024-04-02"], "date"), (["3/1/2024", "12/31/24"], "date"), (["1 Mar 2024", "Mar 2, 2024"], "date"),
    (["10-20", "20-30"], None), (["1.2.3", "2.0.1"], None), (["12 Main St", "9 High Rd"], None),
    (["north", "south"], None), ([True, False], None)])
def test_kind(values, kind):
    assert tools._kind(pd.Series(values * 30)) == kind


def test_a_wide_category_no_longer_stops_the_offline_search(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=1500), "who": [f"u{i % 1400}" for i in range(1500)]})
    df["y"] = np.where(df.x > 0, "a", "b")
    record = run(df, RunConfig(target="y", max_experiments=2, holdout=0), FakePlanner(), tmp_path / "run")
    assert [e["status"] for e in record["experiments"][:2]] == ["ok", "ok"]


def test_ranges_hold_on_new_rows_and_follow_every_prediction(orders, tmp_path, capsys):
    orders.to_csv(tmp_path / "orders.csv", index=False)
    out = tmp_path / "run"
    cli.main(["run", str(tmp_path / "orders.csv"), "--target", "price", "--planner", "fake", "--max-experiments", "2",
              "--out", str(out)])
    record, schema = (json.loads((out / f"{n}.json").read_text()) for n in ("run", "schema"))
    assert schema["range"] == record["range"] and record["range"]["low"] < 0 < record["range"]["high"]
    assert .75 < record["holdout"]["covered"] <= 1
    # Rows that are harder to predict get a wider range: here the error grows with the prediction.
    pred = np.linspace(1, 100, 1000)
    wide = tools.prediction_range(pd.DataFrame({"pred": pred, "actual": pred * (1 + .1 * np.random.default_rng(0).normal(size=1000))}))
    low, high = with_range([5, 95], wide)
    assert high[0] - low[0] < 5 < 20 < high[1] - low[1]
    evaluation = Evaluation(out)
    row = evaluation.predict({"values": {c: str(v) for c, v in orders.iloc[0].items() if c != "price"}})["preview"][0]
    assert row["low"] < row["prediction"] < row["high"]
    # Runs from before ranges were saved work them out from the same predictions.
    del schema["range"]
    assert tools.run_range(out, record, schema) == record["range"]
    capsys.readouterr()
    cli.main(["predict", str(out), str(tmp_path / "orders.csv"), "--range"])
    assert capsys.readouterr().out.splitlines()[0] == "price,low,high"


def test_later_runs_start_from_the_best_plans_of_earlier_ones(orders, tmp_path):
    orders.to_csv(tmp_path / "orders.csv", index=False)
    base = ["run", str(tmp_path / "orders.csv"), "--target", "price", "--planner", "fake", "--no-ensemble"]
    cli.main([*base, "--max-experiments", "4", "--out", str(tmp_path / "runs/a")])
    first = json.loads((tmp_path / "runs/a/run.json").read_text())
    assert "earlier" not in first["profile"]
    cli.main([*base, "--max-experiments", "7", "--out", str(tmp_path / "runs/b")])
    second = json.loads((tmp_path / "runs/b/run.json").read_text())
    found = second["profile"]["earlier"]["plans"]
    assert [p["run"] for p in found] == ["a"] * 3 and all(p["clean"] for p in found)
    ranked = sorted(first["experiments"], key=lambda e: -e["score"])[:3]
    hashes = [e["plan_hash"] for e in second["experiments"]]
    best = [e["plan_hash"] for e in ranked if e["stage"] != "baseline"]
    assert hashes[1:1 + len(best)] == best and len(set(hashes)) == len(hashes)
    assert second["winner"]["score"] <= first["winner"]["score"]    # RMSE, and the old winner is measured again
    assert "started from the best plans of `a`" in (tmp_path / "runs/b/report.md").read_text()
    # What the search was told is saved, so a resumed run follows the same list.
    assert json.loads((tmp_path / "runs/b/recipe.json").read_text())["config"]["earlier"] == second["profile"]["earlier"]
    cli.main([*base, "--max-experiments", "1", "--no-reuse", "--out", str(tmp_path / "runs/c")])
    assert "earlier" not in json.loads((tmp_path / "runs/c/run.json").read_text())["profile"]


def test_opening_leaves_out_what_is_known(orders):
    prof = prepare(orders.drop(columns="comment"), RunConfig(target="price"))[3]
    plans = _sequence(prof)
    best = plans[1].model_dump() | {"drop_columns": ["gone"]}    # dropped by choice, and not in today's table
    prof["earlier"] = {"plans": [{"run": "a", "score": 1.0, "clean": True, "plan": best}],
                       "tried": [p.hash() for p in plans[:4]]}
    opening = _opening(prof)
    assert opening[0].hash() == plans[1].hash()
    assert [p.hyperparams["max_depth"] for p in opening[1:4]] == [3, 6, 9]
    assert [p.hash() for p in opening[4:]] == [p.hash() for p in plans[4:]]
    assert context(prof, [])["earlier_runs"] == [{"score": 1.0, "plan": best}]
    assert "evidence" not in json.dumps(context(prof, []))


def test_big_tables_are_screened_on_a_sample(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(3000, 4)), columns=list("abcd"))
    df["y"] = df.a * df.b * 3 + rng.normal(0, .1, len(df))      # nothing a linear model can use
    cfg = RunConfig(target="y", screen_rows=400, ensemble=False, max_experiments=5)
    plans = [ExperimentPlan(model="ridge"), ExperimentPlan(model="extra_trees")]
    record = run(df, cfg, Fixed(*plans), tmp_path / "run")
    tree, ridge, forest = record["experiments"]
    assert (tree["status"], ridge["status"], forest["status"]) == ("ok", "pruned", "ok")
    assert "sample of 400 rows" in ridge["error"] and "score" not in ridge
    cfg.screen_rows = 0
    record = run(df, cfg, Fixed(plans[0]), tmp_path / "off")
    assert record["experiments"][1]["status"] == "ok"


def test_leak_evidence_shows_what_the_column_gives_away():
    rng = np.random.default_rng(0)
    y = pd.Series(np.where(rng.random(400) < .3, "yes", "no"))
    df = pd.DataFrame({"x": rng.normal(size=400), "code": y.map({"yes": "R9", "no": "none"}),
                       "score": np.where(y == "yes", 1.0, 0) + rng.random(400) * .5, "y": y})
    evidence = tools.profile(df, "y")["evidence"]
    assert evidence["code"] == {"kind": "share", "rows": [["none", "yes", 0.0, int((y == "no").sum())],
                                                          ["R9", "yes", 1.0, int((y == "yes").sum())]]}
    low, high = evidence["score"]["rows"]
    assert low[0].startswith("up to") and high[0].startswith("above") and (low[2], high[2]) == (0, 1)


def test_report_is_one_file_without_rows_scripts_or_paths(orders, tmp_path):
    orders = orders.assign(area=orders.area.replace("north", "<script>north"))
    orders.to_csv(tmp_path / "orders.csv", index=False)
    cli.main(["run", str(tmp_path / "orders.csv"), "--target", "price", "--planner", "fake", "--max-experiments", "3",
              "--out", str(tmp_path / "run")])
    page = (tmp_path / "run/report.html").read_text()
    assert "Predicting price" in page and "orders.csv" in page and str(tmp_path) not in page
    assert "<script" not in page and "http" not in page.replace("http://www.w3.org", "")
    assert "baseline" in page and "landed between" in page
    (tmp_path / "run/report.html").unlink()
    cli.main(["report", str(tmp_path / "run")])
    assert (tmp_path / "run/report.html").read_text() == page


def test_what_if_starts_from_a_typical_row_and_follows_one_class(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"calls": rng.integers(0, 9, 400), "fee": rng.normal(50, 9, 400),
                       "plan": rng.choice(["a", "b", "b"], 400), "id": np.arange(400)})
    df["y"] = np.where(df.calls + rng.normal(size=400) > 4, "yes", "no")
    df.to_csv(tmp_path / "t.csv", index=False)
    cli.main(["run", str(tmp_path / "t.csv"), "--target", "y", "--planner", "fake", "--max-experiments", "1",
              "--out", str(tmp_path / "run")])
    evaluation = Evaluation(tmp_path / "run")
    start = evaluation.request({"action": "typical"})
    assert start["row"]["calls"] == df.calls.median() and start["row"]["plan"] == "b"
    assert start["inputs"][0]["name"] == "calls" and start["inputs"][0]["whole"]
    assert [i["name"] for i in start["inputs"] if i["ignored"]] == ["id"]
    texts = {k: str(v) for k, v in start["row"].items()}
    low, high = (evaluation.request({"action": "whatif", "values": {**texts, "calls": n}}) for n in ("0", "8"))
    assert low["of"] == high["of"] == "P(yes)" and low["output"] < .2 and high["output"] > .8
    assert high["effects"][0]["name"] == "calls" and high["effects"][0]["effect"] > 0
    # Without the source table the schema still gives a row to start from.
    (tmp_path / "t.csv").unlink()
    evaluation = Evaluation(tmp_path / "run")
    assert evaluation.request({"action": "whatif", "values": texts})["effects"] is not None
