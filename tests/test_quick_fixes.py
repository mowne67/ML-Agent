"""Excel input, metrics on text labels, probabilities from the command line and cut-offs."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from mlagent import RunConfig, cli, policy, run, tools
from mlagent.evaluation import cutoffs
from mlagent.planner import ExperimentPlan, FakePlanner, _sequence


def churn(n=240):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    return pd.DataFrame({"x": x.round(3), "city": rng.choice(["Oslo", "Bergen"], n),
                         "since": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 90, n), unit="D"),
                         "churn": np.where(x + rng.normal(size=n) > .4, "yes", "no")})


@pytest.mark.parametrize("metric", ["average_precision", "neg_log_loss"])
def test_excel_run_scored_by_metric_that_needs_probabilities(tmp_path, metric, capsys):
    data = tmp_path / "churn.xlsx"
    churn().to_excel(data, index=False)
    out = tmp_path / "run"
    record = run(tools.load_data(data), RunConfig(data=str(data), target="churn", metric=metric, folds=3,
                                                  max_experiments=5, budget_s=60), FakePlanner(), out)
    scored = [e for e in record["experiments"] if e["status"] == "ok"]
    assert len(scored) == len(record["experiments"]) and np.isfinite([e["score"] for e in scored]).all()
    assert record["holdout"]["interval"]

    capsys.readouterr()
    assert cli.main(["predict", str(out), str(data), "--proba", "--out", str(tmp_path / "p.csv")]) == 0
    p = pd.read_csv(tmp_path / "p.csv")
    assert list(p) == ["churn", "P(no)", "P(yes)"]
    np.testing.assert_allclose(p["P(no)"] + p["P(yes)"], 1)
    assert ((p["P(yes)"] > .5) == (p.churn == "yes")).all()


def test_log_loss_never_plans_a_model_without_probabilities():
    prof = {"task": "classification", "metric": "neg_log_loss", "excluded": [], "columns": {"x": {"dtype": "numeric"}},
            "target": "y", "leakage_candidates": {}, "identifiers": []}
    assert not {p.model for p in _sequence(prof)} & set(policy.NO_PROBABILITIES)
    assert "log loss needs" in policy.check(ExperimentPlan(model="linear_svc"), prof)[0]
    assert not policy.check(ExperimentPlan(model="linear_svc"), {**prof, "metric": "roc_auc"})


def test_cutoffs_count_rows_the_way_the_threshold_does():
    rng = np.random.default_rng(1)
    p, yes = rng.random(500).round(2), rng.random(500) > .7
    table = cutoffs(yes, p)
    assert len(table) == 101 and table[7][0] == .07
    for t, tp, fp, fn, tn in table:
        chosen = p >= t
        assert [tp, fp, fn, tn] == [(chosen & yes).sum(), (chosen & ~yes).sum(), (~chosen & yes).sum(), (~chosen & ~yes).sum()]


def test_onnx_runtime_reports_nothing_to_microsoft(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"} | {"HOME": str(tmp_path), "XDG_CACHE_HOME": str(tmp_path)}
    subprocess.run([sys.executable, "-c", "import mlagent, onnxruntime"], env=env, check=True)
    assert not list(tmp_path.rglob("deviceid"))
