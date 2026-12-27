"""Of a target's two classes, the one a run is asked to catch."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

from mlagent import RunConfig, cli, run, tools
from mlagent.controller import prepare
from mlagent.evaluation import Evaluation, isotonic
from mlagent.models import Decided
from mlagent.persistence import dataset_id, earlier_runs
from mlagent.planner import FakePlanner
from mlagent.production import Registry
from mlagent.reproduce import reproduce


def payments(n=400):
    """One payment in five is fraud, and "fraud" sorts before "legit"."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=n)
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n),
                         "kind": np.where(x + rng.normal(size=n) > 1.3, "fraud", "legit")})


def asked(root, positive):
    return RunConfig(target="kind", data=str(root / "payments.parquet"), metric="average_precision",
                     positive=positive, max_experiments=2, folds=3)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The same table and plans twice: as it always was, and asked to catch the rare first class."""
    root = tmp_path_factory.mktemp("outcome")
    payments().to_parquet(root / "payments.parquet")
    return root, {name: run(payments(), asked(root, positive), FakePlanner(), root / name)
                  for name, positive in (("second", None), ("fraud", "fraud"))}


def test_scores_of_one_class_count_the_one_asked_for():
    frame = payments()
    X, y = frame[["x", "noise"]], frame.kind
    # One model ranks with decision_function, which rises with the second class, and one with probabilities.
    for model in (LogisticRegression().fit(X, y), RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)):
        p = model.predict_proba(X)
        for k, name in enumerate(("fraud", "legit")):
            assert tools.scorer("average_precision", k)(model, X, y) == pytest.approx(average_precision_score(y == name, p[:, k]))
            assert tools.scorer("f1", k)(model, X, y) == f1_score(y, model.predict(X), pos_label=name)
        assert tools.scorer("average_precision")(model, X, y) == tools.scorer("average_precision", 1)(model, X, y)
        with pytest.raises(ValueError, match="pos_label"):   # as before: nobody chose, and no class is called 1
            tools.scorer("f1")(model, X, y)
        both = tools.scorer("roc_auc", 0)   # a score that treats both classes alike is left alone
        assert both(model, X, y) == tools.scorer("roc_auc")(model, X, y) and tools.scorer(both) is both


def test_a_run_scores_the_outcome_it_was_asked_to_catch(runs):
    root, records = runs
    assert "positive" not in records["second"]["profile"] and records["second"]["config"]["positive"] is None
    assert records["fraud"]["profile"]["positive"] == "fraud"
    for name, column, label in (("second", "p1", "legit"), ("fraud", "p0", "fraud")):
        for e in records[name]["experiments"]:
            saved = pd.read_parquet(root / name / f"oof-{e['id']}.parquet")
            assert e["fold_scores"] == [round(average_precision_score(part.actual == label, part[column]), 6)
                                        for _, part in saved.groupby("fold")]
            assert e["interval"][0] < e["score"] < e["interval"][1]
        assert ("Outcome to catch: `fraud`" in (root / name / "report.md").read_text()) == (name == "fraud")
        assert ("Outcome to catch" in (root / name / "report.html").read_text()) == (name == "fraud")
    # Four payments in five are legit, so finding those was the easy question.
    assert records["fraud"]["winner"]["score"] < records["second"]["winner"]["score"] - .2
    assert records["fraud"]["holdout"]["score"] < records["second"]["holdout"]["score"] - .2


@pytest.mark.parametrize("target, positive, message", [
    ("kind", "refund", "'refund' is not a value of 'kind'. Choose fraud or legit."),
    ("x", "fraud", "needs a target with two classes, and 'x' is a number."),
    ("three", "a", "needs a target with two classes, and 'three' has 3."),
])
def test_an_outcome_is_one_of_two_class_names(target, positive, message):
    frame = payments().assign(three=np.resize(list("abc"), 400))
    with pytest.raises(ValueError, match=message):
        prepare(frame, RunConfig(target=target, positive=positive))


def test_classes_that_are_numbers_are_chosen_by_how_they_are_written():
    frame = payments().assign(kind=lambda f: (f.kind == "legit").astype(int))
    prof = prepare(frame, RunConfig(target="kind", positive="0"))[3]
    assert tools.outcomes(prof) == ["0", "1"] and prof["positive"] == "0" and tools.caught(prof) == 0


def test_the_cut_off_and_try_it_follow_the_outcome(runs):
    root, _ = runs
    fraud, second = Evaluation(root / "fraud"), Evaluation(root / "second")
    saved, _ = fraud.candidate(1)
    real = saved.actual == "fraud"
    shown = fraud.inspect(dict(id=1, threshold=.3))
    assert shown["labels"] == ["fraud", "legit"] and shown["caught"] == 0
    # At a cut-off of 0 every payment is called fraud: the real ones are caught, the rest are false alarms.
    assert shown["cutoffs"][0] == [0, real.sum(), (~real).sum(), 0, 0]
    assert [row[0] for row in shown["matrix"]] == [(real & (saved.p0 >= .3)).sum(), (~real & (saved.p0 >= .3)).sum()]
    assert shown["auc"]["Avg precision"] == pytest.approx(average_precision_score(real, saved.p0))
    assert fraud.inspect(dict(id=1, calibrate=True))["cutoffs"][0][1:3] == [real.sum(), (~real).sum()]
    before = second.inspect(dict(id=1, threshold=.3))
    assert before["caught"] == 1 and before["cutoffs"][0] == [0, (~real).sum(), real.sum(), 0, 0]
    row = fraud.typical["row"]
    assert fraud.whatif(dict(values=row))["of"] == "P(fraud)" and second.whatif(dict(values=row))["of"] == "P(legit)"


def test_a_registered_threshold_is_on_the_outcome(runs, tmp_path):
    root, _ = runs
    frame = payments().drop(columns="kind")
    model = joblib.load(root / "fraud" / "predictor.joblib")
    p = model.predict_proba(frame)
    first = Decided(model, .2, None, 0)
    assert (first.predict(frame) == np.where(p[:, 0] >= .2, "fraud", "legit")).all()
    assert np.allclose(first.predict_proba(frame), p)
    # A version registered before the outcome could be chosen was saved without one.
    old = Decided(model, .2)
    del old.positive
    assert (old.predict(frame) == np.where(p[:, 1] >= .2, "legit", "fraud")).all()
    assert np.allclose(old.predict_proba(frame), p)

    r = Registry(tmp_path / "registry")
    key = r.register(root / "fraud", "Payments", "", decision=dict(threshold=.2, calibrate=True))
    version = r.find(r.versions(), key)
    assert version["decision"] == dict(threshold=.2, calibrate=True, outcome="fraud")
    scored, _, _ = r.runtime(version).score(frame)
    saved = pd.read_parquet(root / "fraud" / "oof-1.parquet")
    chance = isotonic(saved.p0.to_numpy(), (saved.actual == "fraud").to_numpy()).predict(p[:, 0])
    assert (scored.prediction == np.where(chance >= .2, "fraud", "legit")).all()
    assert 0 < (scored.prediction == "fraud").sum() < len(scored)
    assert (scored.confidence[scored.prediction == "fraud"] >= .2).all()


def test_earlier_runs_are_reused_only_for_the_same_outcome(runs):
    root, _ = runs
    for positive, name in ((None, "second"), ("fraud", "fraud")):
        found = earlier_runs(root, asked(root, positive), "average_precision", dataset_id(payments()))
        assert {plan["run"] for plan in found["plans"]} == {name}


def test_the_command_line_keeps_and_drops_the_choice(tmp_path, capsys):
    table = tmp_path / "payments.csv"
    payments().to_csv(table, index=False)
    few = ["--planner", "fake", "--folds", "3", "--max-experiments", "1", "--no-ensemble", "--no-reuse"]
    assert cli.main(["run", str(table), "--target", "kind", "--metric", "f1", "--positive", "fraud", *few,
                     "--out", str(tmp_path / "one")]) == 0
    assert "outcome to catch: kind = fraud" in capsys.readouterr().out
    record = json.loads((tmp_path / "one" / "run.json").read_text())
    saved = pd.read_parquet(tmp_path / "one" / "oof-1.parquet")
    assert record["experiments"][0]["fold_scores"] == [round(f1_score(part.actual, part.pred, pos_label="fraud"), 6)
                                                       for _, part in saved.groupby("fold")]
    assert cli.main(["profile", str(table), "--target", "kind"]) == 0
    assert json.loads(capsys.readouterr().out)["outcomes"] == ["fraud", "legit"]
    with pytest.raises(ValueError, match="Choose fraud or legit"):
        cli.main(["run", str(table), "--target", "kind", "--positive", "Fraud", *few, "--out", str(tmp_path / "typo")])

    # A fork inherits the choice, and an empty value takes it back.
    fork = ["run", "--recipe", str(tmp_path / "one" / "recipe.json"), *few]
    assert cli.main([*fork, "--out", str(tmp_path / "kept")]) == 0
    assert cli.main([*fork, "--positive=", "--metric", "average_precision", "--out", str(tmp_path / "dropped")]) == 0
    assert json.loads((tmp_path / "kept" / "run.json").read_text())["profile"]["positive"] == "fraud"
    assert "positive" not in json.loads((tmp_path / "dropped" / "run.json").read_text())["profile"]

    # A replay asks the same question, from the folder and from an archive that carries only the plan.
    assert reproduce(tmp_path / "one", out=tmp_path / "again")["comparison"]["status"] == "matched"
    reproduce(tmp_path / "one", export=tmp_path / "one.zip")
    assert reproduce(tmp_path / "one.zip")["spec"]["positive"] == "fraud"
    assert reproduce(tmp_path / "one.zip", data=table, out=tmp_path / "moved")["comparison"]["status"] == "matched"
    assert json.loads((tmp_path / "moved" / "run.json").read_text())["profile"]["positive"] == "fraud"
