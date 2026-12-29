"""One runnable check over the whole phase-1 loop. Offline: no API key, no network.

    uv run pytest -q          # or: uv run python tests/test_loop.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlagent import policy, tools
from mlagent.controller import RunConfig, run
from mlagent.planner import (
    ClaudePlanner, CodexPlanner, ExperimentPlan, FakePlanner, Hyperparam, LLMPlanner, OpenCodePlanner, PlanProposal,
)


def leaky_frame(n=400, seed=0):
    """A frame with a planted leak and a planted id column, so the gate has real work."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = ((x1 + 0.5 * x2 + rng.normal(scale=0.3, size=n)) > 0).astype(int)
    return pd.DataFrame({
        "row_id": [f"r{i}" for i in range(n)],       # identifier
        "x1": x1,
        "x2": x2,
        "colour": rng.choice(["red", "green", "blue"], size=n),
        "outcome_note": np.where(y == 1, "confirmed", "ruled out"),   # leak
        "y": y,
    })


def test_full_loop_packages_a_usable_predictor():
    df = load_breast_cancer(as_frame=True).frame
    cfg = RunConfig(target="target", budget_s=120, max_experiments=4, folds=3)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run"
        record = run(df, cfg, FakePlanner(), out)

        leaderboard = pd.read_csv(out / "leaderboard.csv")
        ok = [e for e in record["experiments"] if e["status"] == "ok"]
        assert len(leaderboard) == len(ok), "every scored experiment must appear on the leaderboard"
        assert len(ok) >= 2, "baseline plus at least one proposal must have scored"

        # The controller picks the winner, and it picks the best score. Nothing else may.
        assert leaderboard["score"].is_monotonic_decreasing
        assert record["winner"]["score"] == leaderboard["score"].iloc[0]
        assert record["winner"]["score"] == pytest.approx(max(e["score"] for e in ok), abs=1e-6)
        assert record["winner"]["score"] > 0.9, "roc_auc on breast_cancer should be high"

        for name in ("predictor.joblib", "schema.json", "run.json", "leaderboard.csv",
                     "requirements.lock", "report.md"):
            assert (out / name).exists(), f"missing artifact {name}"

        # The packaged artifact round-trips.
        predictor = tools.load_predictor(out)
        X = df.drop(columns=["target"])
        preds = predictor.predict(X.head(10))
        assert preds.shape == (10,)
        assert set(np.unique(preds)) <= set(df["target"].unique())

        schema = json.loads((out / "schema.json").read_text())
        assert tools.validate_X(X.head(10), schema) == []

        # Missing column and wrong type are both refused at the prediction boundary.
        with pytest.raises(ValueError, match="missing columns"):
            tools.validate_X(X.drop(columns=[X.columns[0]]).head(5), schema)
        with pytest.raises(ValueError, match="unknown columns"):
            tools.validate_X(X.head(5).assign(surprise=1), schema)
        with pytest.raises(ValueError, match="not numeric"):
            tools.validate_X(X.head(5).assign(**{X.columns[0]: "not a number"}), schema)

        # Out-of-range values warn rather than refuse: real traffic drifts.
        drifted = X.head(5).copy()
        drifted[X.columns[0]] = 1e9
        assert any("outside the training range" in w for w in tools.validate_X(drifted, schema))


def test_gate_rejects_leakage_and_identifier_columns():
    df = leaky_frame()
    prof = tools.profile(df, "y")

    assert "outcome_note" in prof["leakage_candidates"], "planted leak must be detected"
    assert "row_id" in prof["identifiers"]
    assert "x1" not in prof["leakage_candidates"], "a genuinely predictive feature is not a leak"

    assert "x1" not in prof["identifiers"], "an all-distinct float column is a feature, not an id"

    keeps_leak = ExperimentPlan(model="rf", drop_columns=["row_id"])
    reasons = policy.check(keeps_leak, prof)
    assert any("leakage candidates kept" in r for r in reasons)

    clean = ExperimentPlan(model="rf", drop_columns=prof["excluded"])
    assert policy.check(clean, prof) == []

    # The user can override the gate, but only explicitly.
    assert policy.check(keeps_leak, prof, allow=("outcome_note",)) == []


def test_gate_rejects_out_of_bounds_and_unknown_hyperparams():
    prof = tools.profile(leaky_frame(), "y")
    base = dict(drop_columns=prof["excluded"])

    assert any("outside allowed range" in r
               for r in policy.check(ExperimentPlan(model="hist_gbdt",
                                                    hyperparams={"learning_rate": 9.0}, **base), prof))
    assert any("unknown hyperparameter" in r
               for r in policy.check(ExperimentPlan(model="hist_gbdt",
                                                    hyperparams={"eval": 1}, **base), prof))
    assert any("whole number" in r
               for r in policy.check(ExperimentPlan(model="rf",
                                                    hyperparams={"n_estimators": 100.5}, **base), prof))
    assert any("drops every feature" in r
               for r in policy.check(ExperimentPlan(model="rf",
                                                    drop_columns=list(prof["columns"])), prof))


def test_leaky_column_is_excluded_end_to_end():
    df = leaky_frame()
    with tempfile.TemporaryDirectory() as tmp:
        record = run(df, RunConfig(target="y", max_experiments=2, folds=3), FakePlanner(), Path(tmp) / "r")
        schema = json.loads(Path(record["artifacts"]["schema.json"]).read_text())
        used = {c["name"] for c in schema["columns"] if c["used"]}
        assert "outcome_note" not in used and "row_id" not in used
        assert {"x1", "x2", "colour"} <= used


def test_allow_stop_and_events_for_the_gui():
    """An allowed column reaches the model, Stop keeps what was measured, and every
    experiment is streamed as it lands."""
    class StopAfterOne(FakePlanner):
        def propose(self, prof, history):
            if len(history) > 1:
                raise KeyboardInterrupt
            return super().propose(prof, history)

    events = []
    with tempfile.TemporaryDirectory() as tmp:
        record = run(leaky_frame(), RunConfig(target="y", folds=3, allow=("outcome_note",)),
                     StopAfterOne(), Path(tmp) / "r", on_event=events.append)
        schema = json.loads(Path(record["artifacts"]["schema.json"]).read_text())

    assert record["stop_reason"] == "stopped_by_user"
    assert [e["status"] for e in record["experiments"]] == ["ok", "ok"]
    assert "outcome_note" not in record["experiments"][0]["plan"]["drop_columns"]
    assert {c["name"]: c["used"] for c in schema["columns"]}["outcome_note"]
    assert record["profile"]["allowed"] == ["outcome_note"]
    assert [e["event"] for e in events if e["event"] != "status"] == ["start", "experiment", "experiment"]


def test_holdout_is_hidden_from_the_search_and_scored_once():
    df = leaky_frame()
    with tempfile.TemporaryDirectory() as tmp:
        record = run(df, RunConfig(target="y", max_experiments=2, folds=3), FakePlanner(), Path(tmp) / "r")
        report = Path(record["artifacts"]["report.md"]).read_text()

        assert record["holdout"]["rows"] == 80
        assert record["profile"]["n_rows"] == 320, "the profile and search must never see holdout rows"
        assert record["profile"]["class_balance"] and record["holdout"]["score"] > 0.8
        assert "Holdout (80 rows" in report

        off = run(df, RunConfig(target="y", max_experiments=2, folds=3, holdout=0), FakePlanner(),
                  Path(tmp) / "off")
        assert "holdout" not in off and off["profile"]["n_rows"] == 400
        assert "--holdout 0" in Path(off["artifacts"]["report.md"]).read_text()


def patient_frame(patients=40, visits=10, seed=0):
    """Pure noise per patient: features fingerprint the patient, the outcome is a coin
    flip per patient. Any score above chance is the model recognising patients."""
    rng = np.random.default_rng(seed)
    pid = np.repeat(np.arange(patients), visits)
    fingerprint = rng.normal(size=(patients, 4))[pid] + rng.normal(scale=0.05, size=(len(pid), 4))
    df = pd.DataFrame(fingerprint, columns=["a", "b", "c", "d"])
    return df.assign(pid=pid, day=rng.permutation(len(pid)), y=rng.integers(0, 2, patients)[pid])


def test_group_col_exposes_a_per_patient_leak():
    df = patient_frame()
    cfg = dict(target="y", max_experiments=2, folds=3)
    with tempfile.TemporaryDirectory() as tmp:
        naive = run(df.drop(columns=["pid", "day"]), RunConfig(**cfg), FakePlanner(), Path(tmp) / "a")
        grouped = run(df.drop(columns=["day"]), RunConfig(**cfg, group_col="pid"), FakePlanner(),
                      Path(tmp) / "b")
        schema = json.loads(Path(grouped["artifacts"]["schema.json"]).read_text())

    assert naive["winner"]["score"] > 0.9, "random folds should be fooled by the planted leak"
    assert grouped["winner"]["score"] < 0.75 and grouped["holdout"]["score"] < 0.75
    assert grouped["validation_protocol"]["cv"] == "StratifiedGroupKFold by pid"
    assert "pid" not in grouped["profile"]["columns"], "the group column is never a feature"
    assert tools.validate_X(df.drop(columns=["y", "day"]).head(5), schema) == []

    dev, hold = tools.split_holdout(df, "y", 0.2, group_col="pid")
    assert not set(dev["pid"]) & set(hold["pid"]), "no patient on both sides of the holdout"

    with pytest.raises(ValueError, match="need at least 3"):
        run(df[df["pid"] < 3], RunConfig(**cfg, group_col="pid"), FakePlanner(), Path(tmp) / "c")


def test_time_col_validates_forward_in_time():
    df = patient_frame().drop(columns=["pid"])
    dev, hold = tools.split_holdout(df, "y", 0.2, time_col="day")
    assert dev["day"].max() < hold["day"].min(), "the holdout is the most recent rows"
    assert dev["day"].is_monotonic_increasing

    for train, test in tools._cv("classification", 3, 0, dev["y"], ordered=True):
        assert train.max() < test.min(), "never train on the future"

    with tempfile.TemporaryDirectory() as tmp:
        record = run(df, RunConfig(target="y", max_experiments=2, folds=3, time_col="day"),
                     FakePlanner(), Path(tmp) / "t")
    assert record["validation_protocol"]["cv"] == "TimeSeriesSplit on day"
    assert "day" not in record["profile"]["columns"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# --------------------------------------------------------------- llm planner (offline)


class StubResponses:
    """Stands in for client.responses. Returns canned parses, records the requests."""

    def __init__(self, proposals):
        self._proposals = list(proposals)
        self.requests = []

    def parse(self, **kwargs):
        self.requests.append(kwargs)
        item = self._proposals.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            status="completed",
            output_parsed=item,
            usage=SimpleNamespace(
                input_tokens=900, output_tokens=100, total_tokens=1000,
                output_tokens_details=SimpleNamespace(reasoning_tokens=60),
            ),
        )


def stub_client(*proposals):
    return SimpleNamespace(responses=StubResponses(proposals))


def proposal(**overrides):
    base = dict(stop=False, rationale="because", model="rf", hyperparams=[],
                impute_numeric="median", encode_categorical="onehot", encode_text="words",
                scale="none", drop_columns=[], new_features=[])
    return PlanProposal(**{**base, **overrides})


def test_wire_proposal_becomes_a_typed_plan():
    p = proposal(model="hist_gbdt",
                 hyperparams=[Hyperparam(name="learning_rate", value=0.05),
                              Hyperparam(name="max_iter", value=300)],
                 drop_columns=["row_id"]).to_plan({"columns": {}})
    # The name/value list exists only because strict mode forbids open-ended objects.
    assert p.hyperparams == {"learning_rate": 0.05, "max_iter": 300.0}
    assert p.model == "hist_gbdt" and p.drop_columns == ["row_id"]
    assert p.label() == "hist_gbdt(learning_rate=0.05,max_iter=300)"


def test_llm_planner_sends_only_schema_and_results():
    df = leaky_frame()
    prof = tools.profile(df, "y")
    prof["metric"] = "roc_auc"
    client = stub_client(proposal())

    planner = LLMPlanner(model="gpt-5.6-luna", effort="medium", client=client)
    plan = planner.propose(prof, [])

    assert plan is not None and plan.model == "rf"
    assert planner.tokens == 1000 and planner.calls[0]["reasoning_tokens"] == 60

    request = client.responses.requests[0]
    assert request["model"] == "gpt-5.6-luna"
    assert request["reasoning"] == {"effort": "medium"}
    assert request["text_format"] is PlanProposal

    # No cell values may reach the model: schema, stats and prior scores only.
    sent = request["input"]
    assert '"outcome_note"' in sent, "column names are expected in the payload"
    for value in ("confirmed", "ruled out", "r0", "r1"):
        assert value not in sent, f"data value {value!r} leaked into the planner prompt"
    context = json.loads(sent)
    assert set(context["must_drop"]) == {"outcome_note", "row_id"}
    assert context["metric"] == "roc_auc"


def test_llm_planner_sees_why_a_plan_was_rejected():
    prof = tools.profile(leaky_frame(), "y")
    client = stub_client(proposal())
    planner = LLMPlanner(client=client)

    history = [{
        "id": 1, "status": "rejected", "plan": ExperimentPlan(model="rf").model_dump(),
        "rejection_reasons": ["leakage candidates kept as features: ['outcome_note']"],
    }]
    planner.propose(prof, history)

    context = json.loads(client.responses.requests[0]["input"])
    assert context["rejected_proposals"][0]["reasons"] == history[0]["rejection_reasons"]


def test_llm_planner_stop_and_failure_paths():
    prof = tools.profile(leaky_frame(), "y")

    # stop=true ends the loop cleanly.
    assert LLMPlanner(client=stub_client(proposal(stop=True))).propose(prof, []) is None

    # An unparsable response is an error, not a silent no-op.
    planner = LLMPlanner(client=stub_client(RuntimeError("503 upstream")))
    with pytest.raises(RuntimeError, match="503 upstream"):
        planner.propose(prof, [])


def test_planner_outage_still_packages_a_predictor():
    """A dead planner must not cost the run: the baseline is already valid evidence."""
    df = leaky_frame()
    client = stub_client(RuntimeError("connection reset"))

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run"
        record = run(df, RunConfig(target="y", folds=3), LLMPlanner(client=client), out)

        assert record["stop_reason"].startswith("planner_error: RuntimeError")
        assert record["winner"]["stage"] == "baseline"
        assert (out / "predictor.joblib").exists()


def test_token_budget_stops_the_loop():
    df = leaky_frame()
    clean = ["outcome_note", "row_id"]          # gate-clean, so tokens are what runs out
    client = stub_client(*[proposal(model="rf", drop_columns=clean) for _ in range(10)])

    with tempfile.TemporaryDirectory() as tmp:
        record = run(df, RunConfig(target="y", max_tokens=2500, max_experiments=99,
                                   patience=99, folds=3),
                     LLMPlanner(client=client), Path(tmp) / "run")

    assert record["stop_reason"] == "token_budget"
    assert record["planner_tokens"] >= 2500
    assert len(client.responses.requests) == 3, "one call past the cap is how the cap is noticed"


def test_wire_schema_is_valid_for_strict_structured_outputs():
    """Strict mode forbids open-ended objects and optional fields. This is why
    hyperparams is a list rather than a dict; the check keeps it that way."""
    from openai.lib._pydantic import to_strict_json_schema

    schema = to_strict_json_schema(PlanProposal)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"]), "strict mode requires every field"
    for name, definition in schema.get("$defs", {}).items():
        assert definition["additionalProperties"] is False, name
        assert set(definition["required"]) == set(definition["properties"]), name


def test_codex_planner_injects_instructions_and_parses_the_plan(monkeypatch):
    prof = tools.profile(leaky_frame(), "y")
    prof["metric"] = "roc_auc"
    seen = {}

    def fake_run(command, **kwargs):
        seen.update(command=command, **kwargs)
        schema_path = Path(command[command.index("--output-schema") + 1])
        assert json.loads(schema_path.read_text())["additionalProperties"] is False
        output_path = Path(command[command.index("-o") + 1])
        output_path.write_text(proposal(model="rf", drop_columns=prof["excluded"]).model_dump_json())
        event = {
            "type": "turn.completed",
            "usage": {"input_tokens": 90, "output_tokens": 10, "reasoning_output_tokens": 4},
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(event), stderr="")

    monkeypatch.setattr("mlagent.planner.subprocess.run", fake_run)
    planner = CodexPlanner(model="gpt-test", effort="low")
    plan = planner.propose(prof, [])

    assert plan is not None and plan.model == "rf"
    assert set(plan.drop_columns) == {"outcome_note", "row_id"}
    assert planner.tokens == 100 and planner.calls[0]["reasoning_tokens"] == 4
    assert seen["shell"] is False
    assert json.loads(seen["input"])["metric"] == "roc_auc"
    assert any(arg.startswith("developer_instructions=") for arg in seen["command"])


def test_opencode_planner_denies_tools_and_parses_the_plan(monkeypatch):
    prof = tools.profile(leaky_frame(), "y")
    prof["metric"] = "roc_auc"
    seen = {}

    def fake_run(command, **kwargs):
        seen.update(command=command, **kwargs)
        plan = proposal(model="rf", drop_columns=prof["excluded"]).model_dump_json()
        events = [
            {"type": "text", "part": {"text": f"Here it is:\n```json\n{plan}\n```"}},
            {"type": "step_finish", "part": {"cost": 0.01, "tokens": {"input": 90, "output": 10, "reasoning": 4}}},
        ]
        return SimpleNamespace(returncode=0, stdout="\n".join(map(json.dumps, events)), stderr="")

    monkeypatch.setattr("mlagent.planner.subprocess.run", fake_run)
    planner = OpenCodePlanner(model="prov/m", effort="high")
    plan = planner.propose(prof, [])

    assert plan is not None and plan.model == "rf"
    assert planner.tokens == 100 and planner.calls[0]["reasoning_tokens"] == 4
    assert seen["shell"] is False and "prov/m#high" in seen["command"]
    assert json.loads(seen["env"]["OPENCODE_CONFIG_CONTENT"]) == {"permission": {"*": "deny"}}
    assert '"metric": "roc_auc"' in seen["input"]


def test_opencode_planner_reports_errors(monkeypatch):
    event = {"type": "error", "error": {"message": "Free usage limit reached."}}
    monkeypatch.setattr("mlagent.planner.subprocess.run",
                        lambda *a, **k: SimpleNamespace(returncode=0, stdout=json.dumps(event), stderr=""))
    with pytest.raises(RuntimeError, match="Free usage limit"):
        OpenCodePlanner().propose({**tools.profile(leaky_frame(), "y"), "metric": "roc_auc"}, [])


def test_claude_planner_injects_instructions_and_parses_the_plan(monkeypatch):
    prof = tools.profile(leaky_frame(), "y")
    prof["metric"] = "roc_auc"
    seen = {}

    def fake_run(command, **kwargs):
        seen.update(command=command, **kwargs)
        envelope = {
            "structured_output": proposal(
                model="rf", drop_columns=prof["excluded"],
            ).model_dump(),
            "usage": {
                "input_tokens": 10, "cache_creation_input_tokens": 20,
                "cache_read_input_tokens": 60, "output_tokens": 10,
            },
            "total_cost_usd": 0.01,
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(envelope), stderr="")

    monkeypatch.setattr("mlagent.planner.subprocess.run", fake_run)
    planner = ClaudePlanner(model="sonnet", effort="low")
    plan = planner.propose(prof, [])

    assert plan is not None and plan.model == "rf"
    assert planner.tokens == 100 and planner.calls[0]["cost_usd"] == 0.01
    assert seen["shell"] is False and seen["cwd"] != str(Path.cwd())
    assert json.loads(seen["input"])["metric"] == "roc_auc"
    assert "--system-prompt" in seen["command"] and "--json-schema" in seen["command"]
    assert "--bare" not in seen["command"], "--bare never reads a subscription login"


def test_duplicate_pipeline_is_rejected_not_re_run():
    """Explicit defaults must not buy a second identical experiment."""
    df = leaky_frame()
    clean = ["outcome_note", "row_id"]
    client = stub_client(
        proposal(model="logreg", hyperparams=[Hyperparam(name="C", value=1.0)],
                 scale="standard", drop_columns=clean),
        proposal(model="logreg", hyperparams=[], scale="standard", drop_columns=clean),
        proposal(stop=True),
    )
    with tempfile.TemporaryDirectory() as tmp:
        record = run(df, RunConfig(target="y", max_experiments=9, patience=99, folds=3),
                     LLMPlanner(client=client), Path(tmp) / "run")

    duplicate = [e for e in record["experiments"] if e["status"] == "rejected"]
    assert len(duplicate) == 1, "the second logreg is the same fitted model as the first"
    assert "identical pipeline to experiment" in duplicate[0]["rejection_reasons"][0]
    assert len([e for e in record["experiments"] if e["status"] == "ok"]) == 2


def test_score_note_distinguishes_one_candidate_from_close_scores():
    from mlagent.controller import _noise_note

    winner = {"score": 0.91, "score_std": 0.03, "model": "first"}
    assert "Only one" in _noise_note([winner])
    note = _noise_note([winner, {"score": 0.90, "model": "second"}])
    assert "second" in note and "tie-breakers" not in note
