"""The app's own tools for a chat assistant, as a Model Context Protocol server on stdio.

Every tool reads one project. The only one that writes leaves a proposal for the
person to review in Experiments. Nothing here trains, registers or promotes a model.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from uuid import uuid4

from . import tools
from .features import OPS
from .persistence import write_json

RUN = {"type": "string", "description": "A run folder name from list_runs."}
CANDIDATE = {"type": "integer", "description": "Experiment id inside the run. Defaults to the winner."}
DATASET = {"type": "string", "description": "A dataset version id from list_datasets."}
PLAN = {"type": "object", "description": "One pipeline: model, hyperparams, impute_numeric, encode_categorical, scale, "
        "balance, drop_columns and a one-sentence rationale. Copy the shape of a plan in a run.json and keep its drop_columns. "
        "Optional features: up to eight new inputs, each {name, op, column, other?, value?}, computed inside every fold. "
        f"Ops: {', '.join(sorted(OPS))}. product, ratio, difference and sum take other; bins, lag, rolling and formula take value."}
TOOLS = {
    "list_runs": ("Finished and paused runs of this project, newest first, with their winning model and scores.", {}, []),
    "list_datasets": ("Saved dataset versions of this project in Data Studio.", {}, []),
    "profile_data": ("Column types, missing values, ranges and duplicates of one dataset version.",
                     {"dataset": DATASET}, ["dataset"]),
    "query_data": ("Run one read-only SELECT over a dataset version, which the query calls `data`. Returns up to 50 rows.",
                   {"dataset": DATASET, "sql": {"type": "string"}}, ["dataset", "sql"]),
    "diff_datasets": ("Columns added, removed or retyped and the largest distribution shifts from one dataset version to another.",
                      {"dataset": DATASET, "other": {"type": "string", "description": "The earlier version id."}},
                      ["dataset", "other"]),
    "inspect_validation": ("Out-of-fold metrics, confusion matrix and an optional breakdown by one column for a candidate. "
                           "A threshold or isotonic calibration can be tried on two-class models.",
                           {"run": RUN, "candidate": CANDIDATE, "group": {"type": "string", "description": "Column to break down by."},
                            "threshold": {"type": "number"}, "calibrate": {"type": "boolean"}}, ["run"]),
    "worst_slices": ("Groups of validation rows, by one or two inputs, where a candidate's error is clearly above its average.",
                     {"run": RUN, "candidate": CANDIDATE}, ["run"]),
    "explain_row": ("How much each input moved the packaged model's output for one row of the training table.",
                    {"run": RUN, "row": {"type": "integer", "description": "Row number, starting at 1."}}, ["run", "row"]),
    "learning_curve": ("Refit a candidate on growing shares of its training folds to see whether more rows would help. "
                       "Slow: fifteen fits.", {"run": RUN, "candidate": CANDIDATE}, ["run"]),
    "check_run": ("Judge a completed run against this project's promotion checks.",
                  {"run": RUN, "model_name": {"type": "string", "description": "Registered model to compare with."}}, ["run"]),
    "propose_experiments": ("Leave up to five candidate pipelines for the person to review in Experiments. They branch from a "
                            "completed run and train only after the person approves them. One open proposal per conversation.",
                            {"run": RUN, "objective": {"type": "string"}, "plans": {"type": "array", "items": PLAN},
                             "budget_s": {"type": "integer", "description": "Training budget in seconds. Default 600."}},
                            ["run", "objective", "plans"]),
}


class Desk:
    def __init__(self, runs, project, thread):
        self.runs, self.project, self.thread = Path(runs), project, thread
        self.space = self.runs / ".workspace"
        self.opened = {}

    def owned(self):
        index = self.space / "projects.json"
        assigned = json.loads(index.read_text())["assignments"] if index.exists() else {}
        return sorted((name for name, owner in assigned.items() if owner == self.project
                       and Path(name).name == name and not name.startswith(".")
                       and (self.runs / name / "run.json").is_file()), reverse=True)

    def folder(self, name):
        if name not in self.owned():
            raise ValueError("Choose a run of this project from list_runs.")
        return self.runs / name

    def record(self, name):
        return json.loads((self.folder(name) / "run.json").read_text())

    def evaluation(self, name):
        from .evaluation import Evaluation
        if name not in self.opened:
            self.opened = {name: Evaluation(self.folder(name))}   # one source table in memory at a time
        return self.opened[name]

    def studio(self):
        from .studio import Studio
        return Studio(self.space / "datasets" / self.project)

    def candidate(self, a):
        return a.get("candidate") or self.record(a["run"])["winner"]["id"]

    def list_runs(self, a):
        rows = []
        for name in self.owned()[:50]:
            r = json.loads((self.runs / name / "run.json").read_text())
            cfg, winner = r.get("config", {}), r.get("winner") or {}
            rows.append(dict(run=name, status=r.get("status"), data=Path(cfg.get("data") or "").name, target=cfg.get("target"),
                             metric=cfg.get("metric"), model=winner.get("model"), cv=winner.get("score"),
                             cv_interval=[winner.get("ci_low"), winner.get("ci_high")], holdout=r.get("holdout"),
                             parent=cfg.get("parent_run"), experiments=len(r.get("experiments", []))))
        return rows

    def list_datasets(self, a):
        return [dict(id=m["id"], name=m["name"], version=m["version"], rows=m["rows"], columns=m["columns"][:80],
                     created=m["created"], recipe=m["recipe"].get("op")) for m in self.studio().library()]

    def profile_data(self, a):
        stats = self.studio().load(a["dataset"])[2]
        keep = ("name", "dtype", "missing", "unique", "outliers", "min", "max", "mean", "median")
        return dict(rows=stats["rows"], duplicates=stats["duplicates"],
                    columns=[{k: c[k] for k in keep if k in c} for c in stats["columns"]])

    def query_data(self, a):
        from .studio import cell, select
        result = select(self.studio().load(a["dataset"])[1], a["sql"])
        return dict(rows=len(result), columns=list(result),
                    first=[[cell(v) for v in row] for row in result.head(50).itertuples(index=False, name=None)])

    def diff_datasets(self, a):
        change = self.studio().request(dict(action="diff", id=a["dataset"], other=a["other"]))
        return {**change, "changes": change["changes"][:15]}

    def inspect_validation(self, a):
        opts = dict(id=self.candidate(a), threshold=a.get("threshold"), calibrate=a.get("calibrate"),
                    group=":" + a["group"] if a.get("group") else None)
        result = self.evaluation(a["run"]).inspect(opts)
        return {k: result[k] for k in ("count", "labels", "metrics", "auc", "groups", "matrix") if k in result
                and (k != "matrix" or len(result["labels"]) <= 10)}

    def worst_slices(self, a):
        return self.evaluation(a["run"]).slices(dict(id=self.candidate(a)))

    def explain_row(self, a):
        return self.evaluation(a["run"]).explain(dict(row=a["row"]))

    def learning_curve(self, a):
        return self.evaluation(a["run"]).learning(dict(id=self.candidate(a)))

    def check_run(self, a):
        from .production import Registry
        registry = Registry(self.space / "production" / self.project)
        results = registry.assess(self.folder(a["run"]), a.get("model_name"))
        return dict(checks=results, note="" if results else "This project has no promotion checks yet.")

    def propose_experiments(self, a):
        from .agent import compatible, propose
        from .planner import ExperimentPlan

        folder, parent = self.folder(a["run"]), self.record(a["run"])
        if (parent.get("status") != "completed" or not parent.get("winner") or not parent["config"].get("data")
                or not (folder / "recipe.json").is_file()):
            raise ValueError("Choose a completed run with a saved recipe as the reference.")
        objective = str(a.get("objective") or "").strip()
        plans = a.get("plans")
        if not objective or len(objective) > 1000 or not isinstance(plans, list) or not 1 <= len(plans) <= 5:
            raise ValueError("Give an objective of up to 1,000 characters and one to five plans.")
        inbox = self.space / (self.project + ".proposals")
        saved = self.space / (self.project + ".agent.json")
        waiting = json.loads(saved.read_text()).get("pending") if saved.exists() else None
        if (isinstance(waiting, dict) and (waiting.get(self.thread) or (self.thread == "main" and waiting.get("id")))
                or any(json.loads(f.read_text()).get("thread") == self.thread for f in inbox.glob("*.json"))):
            raise ValueError("This conversation already has a proposal waiting for review in Experiments.")
        # Only closed, validated plans. A proposal can never carry code.
        given = iter([ExperimentPlan.model_validate(p) for p in plans])
        planner = type("Given", (), {"propose": lambda self, profile, history: next(given, None)})()
        records = [parent]
        for name in self.owned()[:30]:
            other = json.loads((self.runs / name / "run.json").read_text())
            if name != a["run"] and compatible(parent, other):
                records.append(other)
        spec = dict(objective=objective, focus="explore", limit=len(plans), score_target=None,
                    memory={}, decisions=[], declined=[])
        result = propose(records, spec, planner)
        key = uuid4().hex
        inbox.mkdir(parents=True, exist_ok=True)
        write_json(inbox / (key + ".json"), {
            **result, "objective": objective, "focus": "explore", "provider": "assistant", "limit": len(plans),
            "score_target": None, "budget": min(max(int(a.get("budget_s") or 600), 10), 86400),
            "id": key, "dir": a["run"], "created": int(time.time() * 1000), "thread": self.thread})
        return dict(status="Waiting for the person's review in Experiments. Nothing has been trained.",
                    accepted=[p["model"] for p in result["plans"]], skipped=result["skipped"])


def answer(desk, message):
    method, params = message.get("method"), message.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", "2024-11-05"), "capabilities": {"tools": {}},
                "serverInfo": {"name": "mlagent", "version": "1"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [{"name": name, "description": text,
                           "inputSchema": {"type": "object", "properties": fields, "required": required},
                           "annotations": {"readOnlyHint": name != "propose_experiments"}}
                          for name, (text, fields, required) in TOOLS.items()]}
    if method == "tools/call":
        name, given = params.get("name"), params.get("arguments") or {}
        try:
            if name not in TOOLS:
                raise ValueError("Unknown tool.")
            missing = [k for k in TOOLS[name][2] if given.get(k) in (None, "")]
            if missing:
                raise ValueError("Missing " + ", ".join(missing) + ".")
            text = json.dumps(getattr(desk, name)(given), default=tools._jsonable, allow_nan=False)
            return {"content": [{"type": "text", "text": text[:60_000]}]}
        except (Exception, SystemExit) as exc:
            return {"content": [{"type": "text", "text": str(exc)[:1500] or "The tool failed."}], "isError": True}
    raise LookupError(method)


def main():
    parser = argparse.ArgumentParser(prog="mlagent.mcp")
    parser.add_argument("--runs", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--thread", default="main")
    args = parser.parse_args()
    desk = Desk(args.runs, args.project, args.thread)
    # Libraries print progress. Keep stdout for the protocol alone.
    reply, sys.stdout = sys.stdout, sys.stderr
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if "id" not in message:
            continue   # a notification
        try:
            body = {"result": answer(desk, message)}
        except LookupError:
            body = {"error": {"code": -32601, "message": "Method not found."}}
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"], **body}), file=reply, flush=True)


if __name__ == "__main__":
    main()
