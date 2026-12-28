"""The assistant's tool server: one project, read-only apart from what it leaves for review."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from mlagent.controller import RunConfig, run
from mlagent.planner import FakePlanner


def test_tools_stay_inside_the_project_and_only_leave_work_for_review(tmp_path):
    runs = tmp_path / "runs"
    rng = np.random.default_rng(3)
    x = rng.normal(size=200)
    frame = pd.DataFrame(dict(x=x, z=rng.normal(size=200), target=np.where(x + rng.normal(size=200) > 0, "yes", "no")))
    path = tmp_path / "train.parquet"
    frame.to_parquet(path)
    for name in ("mine", "theirs"):
        run(frame, RunConfig(target="target", data=str(path), folds=3, max_experiments=1), FakePlanner(), runs / name)
    (runs / ".workspace").mkdir()
    (runs / ".workspace/projects.json").write_text(json.dumps({"assignments": {"mine": "p1", "theirs": "p2"}}))
    server = subprocess.Popen([sys.executable, "-m", "mlagent.mcp", "--runs", runs, "--project", "p1", "--thread", "main"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(method, **params):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
        server.stdin.flush()
        return json.loads(server.stdout.readline())

    def call(name, **arguments):
        result = ask("tools/call", name=name, arguments=arguments)["result"]
        text = result["content"][0]["text"]
        return text if result.get("isError") else json.loads(text)

    try:
        assert ask("initialize", protocolVersion="2025-06-18")["result"]["capabilities"] == {"tools": {}}
        listed = ask("tools/list")["result"]["tools"]
        assert [t["name"] for t in listed if not t["annotations"]["readOnlyHint"]] == ["propose_experiments", "propose_run"]
        assert ask("resources/list")["error"]["code"] == -32601
        assert [r["run"] for r in call("list_runs")] == ["mine"]
        assert "this project" in call("worst_slices", run="theirs")
        assert "Missing run" in call("worst_slices")
        assert call("worst_slices", run="mine")["metric"] == "Error rate"
        assert call("inspect_validation", run="mine", group="x")["groups"]
        assert call("check_run", run="mine")["checks"] == []
        plan = json.loads((runs / "mine/run.json").read_text())["experiments"][0]["plan"]
        new = {**plan, "model": "logreg", "scale": "standard", "rationale": "A linear baseline.", "component": {"source": "x"}}
        done = call("propose_experiments", run="mine", objective="Try a linear model", plans=[plan, new])
        assert done["accepted"] == ["logreg"] and len(done["skipped"]) == 1
        [saved] = (runs / ".workspace/p1.proposals").glob("*.json")
        proposal = json.loads(saved.read_text())
        assert proposal["thread"] == "main" and proposal["dir"] == "mine" and "component" not in proposal["plans"][0]
        assert "already has a proposal" in call("propose_experiments", run="mine", objective="Again", plans=[new])
        # A run plan names a table and a column that exist, and is only left for the person to open.
        table = dict(file=str(path), reason="x separates the classes.")
        assert "No column named churn" in call("propose_run", **table, target="churn")
        assert "exactly one" in call("propose_run", **table, sample="wine", target="target")
        assert "full path" in call("propose_run", file="train.parquet", target="target", reason="A relative path.")
        assert "not the target" in call("propose_run", **table, target="target", split="groups", split_column="target")
        assert "needs predict_as" in call("propose_run", **table, target="target", metric="r2")
        assert "between 5 and 50" in call("propose_run", **table, target="target", holdout=80)
        assert "Nothing has been trained" in call("propose_run", **table, target="target", predict_as="classification",
                                                  metric="f1_macro", positive="yes", split="groups", split_column="z", holdout=25)["status"]
        [left] = (runs / ".workspace/p1.runplans").glob("*.json")
        made = json.loads(left.read_text())
        assert {k: made[k] for k in ("thread", "data", "target", "task", "positive", "metric", "use", "column", "holdout")} == dict(
            thread="main", data=str(path), target="target", task="classification", positive="yes", metric="f1_macro",
            use="groups", column="z", holdout=25)
        assert sorted(p.name for p in runs.iterdir()) == [".workspace", "mine", "theirs"]
    finally:
        server.stdin.close()
        server.wait(timeout=20)
