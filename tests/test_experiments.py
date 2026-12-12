import io
import json
import sys

import pytest

from mlagent import cli
from mlagent.controller import RunConfig, run, _leaderboard
from mlagent.experiments import ManualPlanner


def queue(workers=1):
    return ManualPlanner(workers=workers, candidates=[
        {"plan": {"model": "logreg", "scale": "standard"}, "tags": "reference", "source": "original #2"},
        {"plan": {"model": "ridge"}, "notes": "linear comparison"},
        {"plan": {"model": "ridge", "hyperparams": {"alpha": 1}}},
        {"plan": {"model": "rf", "hyperparams": {"n_estimators": 1}}},
        {"plan": {"model": "ridge", "hyperparams": {"alpha": 5}}},
    ])


def test_parallel_queue_pause_resume(tmp_path):
    df = cli.load_frame("demo:wine")
    cfg = RunConfig(target="target", folds=3, patience=1, data="demo:wine")
    def pause(event):
        if event["event"] == "experiment" and event["record"]["id"] == 1:
            (tmp_path / ".pause").touch()
    paused = run(df, cfg, queue(2), tmp_path, on_event=pause)
    assert paused["paused"] and len(paused["experiments"]) == 2
    assert "holdout" not in paused and not (tmp_path / "predictor.joblib").exists()
    assert cli.main(["resume", str(tmp_path)]) == 0
    result = json.loads((tmp_path / "run.json").read_text())
    assert result["stop_reason"] == "queue_complete"
    assert [e["status"] for e in result["experiments"]] == ["ok","ok","rejected","rejected","ok"]
    assert result["experiments"][0]["tags"] == "reference"
    assert result["experiments"][1]["notes"] == "linear comparison"
    assert result["experiments"][:2] == paused["experiments"]
    assert result["winner"]["fold_bytes"] > 0
    assert result["holdout"] and (tmp_path / "oof-5.parquet").is_file()


def test_cli_manual_branch_checks_data_and_replays(tmp_path, monkeypatch):
    parent, branch = tmp_path / "parent", tmp_path / "branch"
    assert cli.main(["run","demo:wine","--planner=fake","--target=target","--folds=3",
                     "--max-experiments=1","--out",str(parent)]) == 0
    path = parent / "recipe.json"
    options = queue().model_dump()
    options.update(candidates=options["candidates"][:2], size_mb=.000001)
    args = ["run", "--recipe", str(path), "--parent-run=parent", "--manual-stdin",
            "--planner=manual", "--out", str(branch)]
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(options)))
    assert cli.main(args) == 0
    record = json.loads((branch / "run.json").read_text())
    assert record["config"]["folds"] == 3 and record["config"]["parent_run"] == "parent"
    assert record["selection"].startswith("No candidate")
    assert record["queue"] == options
    assert cli.main(["run", "--recipe", str(branch / "recipe.json"), "--out", str(tmp_path / "copy")]) == 0
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(options)))
    with pytest.raises(ValueError, match="dataset changed"):
        cli.main([*args, "demo:diabetes"])


def test_goal_ranking_preserves_scorer_direction():
    planner = queue()
    planner.latency_ms = 5
    planner.size_mb = 2
    rows = []
    for i, (score, latency, size) in enumerate([(-1,7,1),(-2,4,3),(-3,4,1),(-4,3,1)]):
        row = dict(id=i, status="ok", score=score, predict_ms_per_1k_rows=latency, fold_bytes=size*10**6,
                   score_std=0, label="model", stage="manual", fit_time_s=1, n_features_out=2, plan_hash=str(i))
        row["meets_goals"] = planner.meets(row)
        rows.append(row)
    board = _leaderboard(rows, "neg_mean_absolute_error")
    assert [r["score"] for r in board] == [3,4,1,2]


def test_stop_packages_completed_batch(tmp_path):
    def stop(event):
        if event["event"] == "experiment":
            (tmp_path / ".stop").touch()
    record = run(cli.load_frame("demo:wine"), RunConfig(target="target", folds=2),
                 queue(), tmp_path, on_event=stop)
    assert record["stop_reason"] == "stopped_by_user"
    assert len(record["experiments"]) == 1
    assert record["package_bytes"] == (tmp_path / "predictor.joblib").stat().st_size
    assert not (tmp_path / ".stop").exists()
