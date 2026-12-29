"""Free text as a model input, and the jobs that read text without a target."""
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

from mlagent import analysis, engines, policy, tools
from mlagent.controller import RunConfig, extend, run
from mlagent.evaluation import Evaluation, bucket
from mlagent.experiments import Candidate, ManualPlanner
from mlagent.features import Engineer
from mlagent.planner import ExperimentPlan, FakePlanner, context, reading
from mlagent.production import Registry
from mlagent.report import _title
from mlagent.reproduce import reproduce

needs_encoder = pytest.mark.skipif(not engines.encoder_version(), reason="Text embeddings are optional and not installed")
needs_models = pytest.mark.skipif(not engines.text_version(), reason="Text models are optional and not installed")
FILL = "we took the late bus home after work and had a long talk about it with some old friends at the table".split()


@pytest.fixture
def notes():
    rng = np.random.default_rng(3)
    angry = rng.random(160) < .5
    text = [" ".join([*rng.choice(FILL, rng.integers(5, 15)), rng.choice(["broken", "refund", "awful"] if bad else ["lovely", "perfect", "thanks"]),
                      *rng.choice(FILL, 4)]) for bad in angry]
    return pd.DataFrame({"note": text, "age": rng.integers(18, 80, 160), "shop": rng.choice(["north", "south"], 160),
                         "mood": np.where(angry ^ (rng.random(160) < .06), "bad", "good"),
                         "cost": np.where(angry, 20.0, 60.0) + rng.normal(0, 4, 160)})


def plan(model, encoding="words", **more):
    return Candidate(plan=ExperimentPlan(model=model, encode_text=encoding, scale="standard", **more))


def train(frame, folder, target, *candidates, **settings):
    source = folder / "source.parquet"
    frame.to_parquet(source)
    cfg = RunConfig(target=target, data=str(source), ensemble=False, **{"folds": 3, **settings})
    return run(frame, cfg, ManualPlanner(candidates=list(candidates)), folder / "run")


def test_text_is_an_input_and_plans_say_how_to_read_it(notes):
    prof = tools.profile(notes.drop(columns="cost"), "mood")
    assert prof["text"] == ["note"] and not prof["excluded"]
    # A plan from before text could be read keeps its hash and its shape, and is turned away with a way out.
    old = ExperimentPlan(model="logreg")
    assert "encode_text" not in old.model_dump()
    assert any("set encode_text" in r for r in policy.check(old, prof))
    assert reading(old, prof).encode_text == "words" and not policy.check(reading(old, prof), prof)
    assert reading(ExperimentPlan(model="logreg", drop_columns=["note"]), prof).encode_text == "category"
    # The planner hears which columns are text and how they can be read, never what they say.
    sent = json.dumps(context(prof, []))
    assert '"text_columns": ["note"]' in sent and "lovely" not in sent
    assert "a transformer reads text" in " ".join(policy.check(ExperimentPlan(model="transformer", drop_columns=["note"]), prof))
    assert "text as words" in _title({"plan": reading(old, prof).model_dump(), "label": ""})


@pytest.mark.parametrize("missing", ["encoder_version", "text_version"])
def test_the_gate_names_a_missing_engine(notes, monkeypatch, missing):
    prof = tools.profile(notes.drop(columns="cost"), "mood")
    wanted = plan("logreg", "embeddings").plan if missing == "encoder_version" else ExperimentPlan(model="transformer")
    monkeypatch.setattr(policy, missing, lambda: None)
    assert any("Add them in Settings" in r for r in policy.check(wanted, prof))


def test_a_run_on_text_from_training_to_a_service(notes, tmp_path):
    frame = notes.drop(columns="cost")
    record = train(frame, tmp_path, "mood", plan("logreg"), plan("logreg", "characters"), plan("hist_gbdt"),
                   plan("logreg", drop_columns=["note"]))
    assert [e["status"] for e in record["experiments"]] == ["ok"] * len(record["experiments"])
    assert record["winner"]["score"] > .85
    assert max(e["score"] for e in record["experiments"] if "note" in e["plan"]["drop_columns"]) < .7
    said = {side: set(words) for side, words in record["words"]["note"]}
    assert {"broken", "refund", "awful"} <= said["bad"] and {"lovely", "perfect", "thanks"} <= said["good"]
    assert "Words in note" in (tmp_path / "run/report.html").read_text()
    assert reproduce(tmp_path / "run", out=tmp_path / "again")["comparison"]["status"] == "matched"
    assert len(extend(frame, ManualPlanner(candidates=[plan("linear_svc", hyperparams={"C": .5})]), tmp_path / "run")["experiments"]) \
        == len(record["experiments"]) + 1

    checks = Evaluation(tmp_path / "run")
    row = frame.iloc[[0]].drop(columns="mood").assign(note="the bus home was lovely")
    seen = checks.explain(dict(values=json.loads(row.to_json(orient="records"))[0]))
    assert seen["words"][0]["word"] == "lovely" and seen["words"][0]["effect"] > 0
    assert checks.slices(dict(id=record["winner"]["id"]))
    serve(tmp_path, row, "good")


def serve(tmp_path, row, expected=None):
    """Export the run and predict in a process that sees only what the bundle carries."""
    registry = Registry(tmp_path / "registry")
    key = registry.register(tmp_path / "run", "Notes", "")
    registry.transition(key, "approve", "")
    registry.request(dict(action="export", id=key, output=str(tmp_path / "bundle.zip")))
    home = tmp_path / "service"
    with zipfile.ZipFile(tmp_path / "bundle.zip") as bundle:
        bundle.extractall(home)
    code = ("import sys, json, joblib, pandas as pd; sys.path.insert(0, '.'); import mlagent; assert mlagent.__file__.startswith(sys.argv[1]), mlagent.__file__;"
            "print(joblib.load('predictor.joblib').predict(pd.DataFrame(json.loads(sys.argv[2]))).tolist())")
    done = subprocess.run([sys.executable, "-I", "-c", code, os.path.realpath(home), row.to_json(orient="records")],
                          cwd=os.path.realpath(home), capture_output=True, text=True)
    assert not done.returncode, done.stderr
    if expected:
        assert expected in done.stdout
    return (home / "requirements.txt").read_text()


def test_regression_optuna_and_the_offline_planner_read_text(notes, tmp_path):
    record = train(notes.drop(columns="mood"), tmp_path, "cost", plan("ridge", hyperparams={"alpha": .05}), plan("rf", hyperparams={"n_estimators": 40}))
    assert record["winner"]["score"] < 15      # the plain spread is about 20
    assert {side for side, _ in record["words"]["note"]} == {"lower", "higher"}
    found = run(notes.drop(columns="cost"), RunConfig(target="mood", folds=2, max_experiments=4), FakePlanner(), tmp_path / "auto")
    assert {"words", "characters"} <= {e["plan"].get("encode_text") for e in found["experiments"]}
    from mlagent.search import OptunaPlanner
    swept = run(notes.drop(columns="cost"), RunConfig(target="mood", folds=2, max_experiments=3), OptunaPlanner(), tmp_path / "sweep")
    assert all(e["status"] in ("ok", "pruned") and e["plan"].get("encode_text") for e in swept["experiments"]), swept["experiments"]


def test_a_text_that_holds_the_answer_is_flagged(notes):
    frame = notes.drop(columns="cost")
    frame["note"] = [("closed " if m == "bad" else "open ") + t for t, m in zip(frame["note"], frame["mood"])]
    prof = tools.profile(frame, "mood")
    assert "note" in prof["leakage_candidates"] and "note" not in prof.get("text", [])
    assert any("contains" in str(r[0]) for r in prof["evidence"]["note"]["rows"])


def test_two_texts_can_be_compared_and_grouped_by_length(notes):
    step = dict(op="similarity", column="a", other="b", name="same")
    pairs = pd.DataFrame({"a": ["red blue green", "one two three", None], "b": ["red blue green", "four five six", "x y z"]})
    same = Engineer([step]).fit(pairs).transform(pairs)["same"]
    assert same.round(6).tolist() == [1, 0, 0]
    assert all(str(b).endswith("words") for b in bucket(notes["note"])) and len(set(bucket(notes["note"]))) > 1


def test_languages_without_spaces_are_read_by_character():
    good, bad = ["这个产品非常好用我很喜欢", "质量很好服务也很好"], ["太差了我要退货", "坏了客服态度很差"]
    frame = pd.DataFrame({"t": [f"{t}第{i}次" for i in range(40) for t in (good[i % 2], bad[i % 2])], "y": ["g", "b"] * 40})
    prof = tools.profile(frame, "y")
    assert "t" in [*prof.get("text", []), *prof["leakage_candidates"]]
    pipe = tools.build(ExperimentPlan(model="logreg", encode_text="words"), {**prof, "excluded": [], "text": ["t"]}, 0)
    assert (pipe.fit(frame[["t"]], frame["y"]).predict(frame[["t"]]) == frame["y"]).all()


def test_text_jobs_that_need_no_model(notes, tmp_path, monkeypatch):
    monkeypatch.setattr(engines, "encoder_version", lambda: None)
    frame = notes[["note", "age"]].assign(topic="mine")
    frame.loc[4, "note"] = None
    def job(name, **options):
        return analysis.analyze(frame, "x.csv", "text", dict(column="note", job=name, **options), tmp_path / name)
    topics = job("topics", topics=3)
    rows = pd.read_csv(tmp_path / "topics" / topics["file"])
    assert topics["columns"][0] == "topic_" and (rows["topic"] == "mine").all()     # nothing of the table is overwritten
    assert sum(g[1] for g in topics["groups"]) == 159 and topics["empty"] == 1 and pd.isna(rows["topic_"][4])
    assert job("keywords")["groups"]
    found = job("search", query="refund awful")
    assert "refund" in found["preview"][0][1] or "awful" in found["preview"][0][1]
    near = job("similar")
    assert near["preview"][0][3] >= near["preview"][-1][3] and near["model"] == "shared words"
    with pytest.raises(ValueError, match="language"):
        job("translation")
    with pytest.raises(ValueError, match="2 to 30"):
        job("labels", labels=["one"])
    assert not (tmp_path / "labels").exists()
    grouped = analysis.analyze(frame, "x.csv", "cluster", dict(columns=["note", "age"], k=2), tmp_path / "cluster")
    assert grouped["winner"] == "2"


@needs_encoder
def test_embeddings_train_explain_and_travel(notes, tmp_path):
    record = train(notes.drop(columns="cost"), tmp_path, "mood", plan("logreg", "embeddings"))
    best = next(e for e in record["experiments"] if e["plan"].get("encode_text") == "embeddings")
    assert best["status"] == "ok" and best["score"] > .75 and "encoder" in best["engine"]
    vectors = engines.encoder()
    alone, many = vectors(["a lovely day"]), vectors(["x", "a lovely day", "a much longer text about a bus"])
    assert (alone[0] == many[1]).all()      # the company a text keeps never changes its numbers
    if record["winner"]["id"] == best["id"]:
        assert "onnxruntime==" in serve(tmp_path, notes.head(2).drop(columns=["cost", "mood"]))


@needs_models
def test_a_fine_tuned_model_trains_the_same_way_twice(notes, tmp_path):
    from mlagent.text import FineTunedClassifier, FineTunedRegressor
    X, y = notes[["note"]].to_numpy()[:48], notes["mood"].to_numpy()[:48]
    model, twin = (FineTunedClassifier(learning_rate=3e-4, max_iter=5).fit(X, y) for _ in range(2))
    assert model.encoder_.model == twin.encoder_.model and model.score(X, y) > .8
    record = train(notes.drop(columns="mood").head(40), tmp_path, "cost",
                   Candidate(plan=ExperimentPlan(model="transformer", hyperparams={"max_iter": 1})), folds=2)
    tuned = next(e for e in record["experiments"] if e["plan"]["model"] == "transformer")
    assert tuned["status"] == "ok" and tuned["engine"] == {"transformers": engines.text_version()}, tuned
    assert "tokenizers==" in serve(tmp_path, notes.head(2).drop(columns=["cost", "mood"]))


@needs_models
def test_ready_made_models_answer_for_each_text(tmp_path):
    frame = pd.DataFrame({"t": ["Terrible, the box was crushed and I want a refund.", "", "Maria from Spotify in Berlin was wonderful."]})
    mood = analysis.analyze(frame, "x.csv", "text", dict(column="t", job="sentiment"), tmp_path / "a")
    assert "negative" in mood["preview"][0][2] and "positive" in mood["preview"][1][2] and mood["empty"] == 1
    assert not any("nan" in g[0] for g in mood["groups"])
    names = analysis.analyze(frame, "x.csv", "text", dict(column="t", job="entities"), tmp_path / "b")
    assert "Maria" in names["preview"][1][2] and "Berlin" in names["preview"][1][4]
