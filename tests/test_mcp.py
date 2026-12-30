"""The assistant's tool server: one project, read-only apart from what it leaves for review."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from mlagent.controller import RunConfig, run
from mlagent.mcp import Desk, answer
from mlagent.planner import FakePlanner
from mlagent.production import Registry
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
            "save_dataset", "propose_experiments", "propose_run", "propose_more_models", "propose_query", "propose_registration",
            "register_model", "propose_live", "propose_project"]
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
        assert "between 0 and 1" in call("propose_registration", run="mine", threshold=3, reason="Ready.")
        call("propose_registration", run="mine", threshold=.3, reason="Catches more.")
        assert left()["decision"] == {"threshold": .3, "calibrate": False}

        # Going live is one card, and a registered version can be tried without the server or its token.
        assert "either a run or" in call("propose_live", reason="Ready.")
        assert "presses it" in call("propose_live", run="mine", name="churn", threshold=.3, reason="Ready.")["status"]
        made = left()
        assert (made["kind"], made["run"], made["name"], made["decision"]["threshold"]) == ("live", "mine", "churn", .3)
        registry = Registry(runs / ".workspace/production/p1")
        key = registry.register(runs / "mine", "churn", "", dict(threshold=.3))
        [listed_model] = call("list_models")
        assert (listed_model["version"], listed_model["stage"], listed_model["serving"]) == (key, "candidate", None)
        assert listed_model["cutoff"]["threshold"] == .3
        sample = call("score_model", version=key)["rows"]
        scored = call("score_model", version=key, rows=sample)
        assert scored["outcome"] == "yes" and 0 <= scored["results"][0]["probability"] <= 1 and scored["serving"] is False
        assert "missing z" in call("score_model", version=key, rows=[{"x": 1}])
        assert "keeps its cut-off" in call("propose_live", version=key, threshold=.4, reason="Ready.")
        try:
            registry.request(dict(action="golive", id=key))
            assert call("list_models")[0]["serving"] == registry.live["url"] and call("score_model", version=key, rows=sample)["serving"]
            assert registry.live["token"] not in json.dumps(call("list_models")) + (registry.root / "live.json").read_text()
        finally:
            registry.stop()
        assert call("list_models")[0]["serving"] is None
        call("propose_live", version=key, reason="Ready.")
        assert left()["version"] == key
        assert "one button" in call("propose_project", name="Churn", goal="Keep customers", reason="Another question.")["status"]
        assert (made := left())["kind"] == "project" and made["name"] == "Churn"
        version = Studio(runs / ".workspace/datasets/p1").request(dict(action="import", source=str(path)))["meta"]["id"]
        assert "list_datasets" in call("propose_query", dataset="f" * 32, sql="SELECT * FROM data", reason="Clean.")
        assert "read-only SELECT" in call("propose_query", dataset=version, sql="DROP TABLE data", reason="Clean.")
        assert "no rows" in call("propose_query", dataset=version, sql="SELECT * FROM data WHERE x > 99", reason="Clean.")
        done = call("propose_query", dataset=version, sql="SELECT x, target FROM data WHERE x > 0", reason="Clean.")
        assert done["columns"] == ["x", "target"] and 0 < done["rows"] < 200
        made = left()
        assert (made["kind"], made["dataset"], made["other"], made["reason"]) == ("query", version, "", "Clean.")
        # What was asked for outright is done at once: the next version of a table, and a registered candidate.
        saved = call("save_dataset", dataset=version, sql="SELECT x, target FROM data WHERE x > 0")
        assert (saved["version"], saved["rows"], saved["columns"]) == (2, done["rows"], ["x", "target"])
        assert len(call("list_datasets")) == 2 and "read-only SELECT" in call("save_dataset", dataset=version, sql="DROP TABLE data")
        made = call("register_model", run="mine", name="churn", threshold=.6)
        assert (made["number"], made["stage"], call("list_models")[0]["cutoff"]["threshold"]) == (2, "candidate", .6)
        assert "opens it" in call("show", page="data", dataset=version, section="SQL")["status"]
        assert "this project" in call("show", page="run", run="theirs") and "Sections of data" in call("show", page="data", section="results")
        assert "Pages:" in call("show", page="settings") and "own folder" in call("show", page="code", file="../secret.py")
        # What the person changes meanwhile follows the next answer, the last word on each thing, once.
        with (runs / ".workspace/p1.changes.jsonl").open("a") as log:
            for key, text in (("setup", "Chose wine"), ("setup", "Chose churn"), ("r", "Deleted run r")):
                log.write(json.dumps(dict(at=1, key=key, text=text)) + "\n")
            log.write('{"at": 1, "key": "half\n')
        parts = [c["text"] for c in ask("tools/call", name="list_runs", arguments={})["result"]["content"]]
        assert len(parts) == 2 and parts[1].endswith(":\n- Chose churn\n- Deleted run r")
        assert len(ask("tools/call", name="list_runs", arguments={})["result"]["content"]) == 1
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
