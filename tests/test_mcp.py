"""The assistant's tool server: one project, read-only apart from what it leaves for review."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from mlagent.controller import RunConfig, run
from mlagent.mcp import Desk, answer
from mlagent.planner import FakePlanner
from mlagent.studio import Studio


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

    def call(tool, /, **arguments):
        result = ask("tools/call", name=tool, arguments=arguments)["result"]
        text = result["content"][0]["text"]
        return text if result.get("isError") else json.loads(text)

    try:
        assert ask("initialize", protocolVersion="2025-06-18")["result"]["capabilities"] == {"tools": {}}
        listed = ask("tools/list")["result"]["tools"]
        assert [t["name"] for t in listed if not t["annotations"]["readOnlyHint"]] == [
            "propose_experiments", "propose_run", "propose_more_models", "propose_query", "propose_registration"]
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
        assert "Nothing has been done" in call("propose_run", **table, target="target", predict_as="classification",
                                                  metric="f1_macro", positive="yes", split="groups", split_column="z", holdout=25)["status"]
        inbox = runs / ".workspace/p1.cards"

        def left():
            [file] = inbox.glob("*.json")
            card = json.loads(file.read_text())
            file.unlink()
            return card

        made = left()
        assert {k: made[k] for k in ("thread", "data", "target", "task", "positive", "metric", "use", "column", "holdout")} == dict(
            thread="main", data=str(path), target="target", task="classification", positive="yes", metric="f1_macro",
            use="groups", column="z", holdout=25)
        # The other cards name a finished run or a dataset version of this project.
        assert "this project" in call("propose_more_models", run="theirs", reason="More.")
        assert "1 to 200" in call("propose_more_models", run="mine", experiments=0, reason="More.")
        assert "Try more models" in call("propose_more_models", run="mine", experiments=5, reason="Still climbing.")["status"]
        made = left()
        assert (made["kind"], made["run"], made["experiments"], made["budget"]) == ("extend", "mine", 5, 300)   # the run's own time limit
        assert "80 characters" in call("propose_registration", run="mine", name="x" * 81, reason="Ready.")
        call("propose_registration", run="mine", name="churn", note="First version.", reason="Ready.")
        made = left()
        assert (made["kind"], made["run"], made["name"], made["note"]) == ("register", "mine", "churn", "First version.")
        version = Studio(runs / ".workspace/datasets/p1").request(dict(action="import", source=str(path)))["meta"]["id"]
        assert "list_datasets" in call("propose_query", dataset="f" * 32, sql="SELECT * FROM data", reason="Clean.")
        assert "read-only SELECT" in call("propose_query", dataset=version, sql="DROP TABLE data", reason="Clean.")
        assert "no rows" in call("propose_query", dataset=version, sql="SELECT * FROM data WHERE x > 99", reason="Clean.")
        done = call("propose_query", dataset=version, sql="SELECT x, target FROM data WHERE x > 0", reason="Clean.")
        assert done["columns"] == ["x", "target"] and 0 < done["rows"] < 200
        made = left()
        assert (made["kind"], made["dataset"], made["other"], made["reason"]) == ("query", version, "", "Clean.")
        # When the person lets the assistant train, the training tools say that the app starts it. The others still wait.
        desk = Desk(runs, "p1", "main", trains=True)
        told = {t["name"]: "without asking" in t["description"] for t in answer(desk, {"method": "tools/list"})["tools"]}
        assert [name for name in told if told[name]] == ["propose_experiments", "propose_run", "propose_more_models"]
        assert not any("without asking" in t["description"] for t in listed)
        assert "handed to the app" in desk.propose_more_models(dict(run="mine", reason="Still climbing."))["status"]
        left()
        assert "Nothing has been done" in desk.propose_registration(dict(run="mine", reason="Ready."))["status"]
        assert sorted(p.name for p in runs.iterdir()) == [".workspace", "mine", "theirs"]
    finally:
        server.stdin.close()
        server.wait(timeout=20)
