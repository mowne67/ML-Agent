"""The app's own tools for a chat assistant, as a Model Context Protocol server on stdio.

Every tool reads one project. The propose_ tools leave something for the person to
review: candidates in Experiments, or a card that opens a page of the app filled in.
Nothing here trains, saves data, registers or promotes a model. When the person lets the
assistant train, the app starts what the training tools propose, and the replies here say so.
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
PLAN = {"type": "object", "description": "One pipeline: model, hyperparams, impute_numeric, encode_categorical, encode_text, scale, "
        "balance, drop_columns and a one-sentence rationale. Copy the shape of a plan in a run.json and keep its drop_columns. "
        "Optional features: up to eight new inputs, each {name, op, column, other?, value?}, computed inside every fold. "
        f"Ops: {', '.join(sorted(OPS))}. product, ratio, difference, sum and similarity take other; bins, lag, rolling and formula take value. "
        "encode_text says how free text columns are read: words, characters, embeddings, or category on a table without any."}
SAMPLES = ("breast_cancer", "wine", "diabetes")
TABLES = (".csv", ".tsv", ".parquet", ".pq", ".xlsx")
# ponytail: only the metrics that fit every target of their kind. New run's own default covers the rest,
# such as ROC AUC for two classes. Check the target's classes here when a plan needs to name those.
RUN_METRICS = {"classification": ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "neg_log_loss"),
               "regression": ("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2")}
# What becomes of a training proposal: a click by default, or the app starts it when the person allows that.
TRAINING = ("propose_experiments", "propose_run", "propose_more_models")
WAITS = " Nothing trains until the person starts it."
STARTS = (" The person lets the app start it without asking, within their own time and experiment limits. One run trains at "
          "a time, so it may wait for another. It shows in list_runs once it has begun.")
REASON = {"type": "string", "description": "One or two sentences for the person: why this is worth doing now."}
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
    "propose_experiments": ("Leave up to five candidate pipelines for the person to review in Experiments. They join a "
                            "completed run. One open proposal per conversation.",
                            {"run": RUN, "objective": {"type": "string"}, "plans": {"type": "array", "items": PLAN},
                             "budget_s": {"type": "integer", "description": "Training budget in seconds. Default 600."}},
                            ["run", "objective", "plans"]),
    "propose_run": ("Leave a plan for a new run as a card in the conversation, which opens New run filled in. "
                    "Give exactly one of dataset, file or sample.",
                    {"dataset": DATASET,
                     "file": {"type": "string", "description": "Full path of a CSV, Parquet or Excel table the person "
                              "attached to this conversation."},
                     "sample": {"type": "string", "enum": list(SAMPLES)},
                     "target": {"type": "string", "description": "The column to predict."},
                     "predict_as": {"type": "string", "enum": list(RUN_METRICS),
                                    "description": "Leave out to let the column's values decide."},
                     "positive": {"type": "string", "description": "With two classes, the outcome to catch."},
                     "metric": {"type": "string", "description": "Needs predict_as. " + "; ".join(
                         f"{task}: {', '.join(names)}" for task, names in RUN_METRICS.items()) + ". Leave out for the default."},
                     "split": {"type": "string", "enum": ["rows", "groups", "time"],
                               "description": "Where the model will be used: on new rows like these, on new groups "
                               "(all rows of one customer stay together) or on future data."},
                     "split_column": {"type": "string", "description": "The group or time column, for groups and time."},
                     "holdout": {"type": "number", "description": "Percent of rows kept for the final check, 5 to 50. Default 20."},
                     "reason": {"type": "string", "description": "One or two sentences for the person: why this target, "
                                "split and metric."}},
                    ["target", "reason"]),
    "propose_more_models": ("Suggest that a finished run keeps searching. Leaves a card that opens the run's Try more models "
                            "form filled in. The new experiments join the run on the same rows and folds.",
                            {"run": RUN, "experiments": {"type": "integer", "description": "How many more, 1 to 200. Default 10."},
                             "budget_s": {"type": "integer", "description": "Time limit in seconds. Leave out for the run's own."},
                             "reason": REASON}, ["run", "reason"]),
    "propose_query": ("Leave one read-only SELECT over a dataset version, which it calls `data`, as a card that opens it in "
                      "Data. The person previews the result there and can save it as a new version. Use it to clean, filter, "
                      "join or reshape a table. Never compute a feature from the whole table that a model should learn "
                      "inside its folds, such as a mean per category.",
                      {"dataset": DATASET, "sql": {"type": "string"},
                       "other": {"type": "string", "description": "A second version id, which the query calls `other`."},
                       "reason": REASON}, ["dataset", "sql", "reason"]),
    "propose_registration": ("Suggest a completed run's winner for the model registry. Leaves a card that opens the "
                             "registration form in Models filled in.",
                             {"run": RUN, "name": {"type": "string", "description": "Model name, up to 80 characters. Reuse a "
                                                   "registered name to add a version. Leave out for the target's name."},
                              "note": {"type": "string", "description": "What changed in this version, up to 500 characters."},
                              "reason": REASON}, ["run", "reason"]),
}


class Desk:
    def __init__(self, runs, project, thread, trains=False):
        self.runs, self.project, self.thread, self.trains = Path(runs), project, thread, trains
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
        return dict(status="Handed to the app to train." + STARTS if self.trains
                    else "Waiting for the person's review in Experiments. Nothing has been trained.",
                    accepted=[p["model"] for p in result["plans"]], skipped=result["skipped"])

    def leave(self, kind, a, where, **card):
        """One card for the app to pick up, check again and show in this conversation."""
        reason = str(a["reason"]).strip()
        if not reason or len(reason) > 600:
            raise ValueError("Give a reason of up to 600 characters.")
        key = uuid4().hex
        inbox = self.space / (self.project + ".cards")
        inbox.mkdir(parents=True, exist_ok=True)
        write_json(inbox / (key + ".json"), dict(
            id=key, kind=kind, thread=self.thread, created=int(time.time() * 1000), reason=reason, **card))
        if self.trains and kind in ("run", "extend"):
            return dict(status="Left as a card and handed to the app to train." + STARTS)
        return dict(status=f"Left as a card for the person to open in {where}. Nothing has been done yet.")

    def finished(self, name):
        folder, run = self.folder(name), self.record(name)
        if run.get("status") != "completed" or not run.get("winner") or run.get("replay") or not (folder / "recipe.json").is_file():
            raise ValueError("Choose a completed run with a winner and a saved recipe.")
        return run

    def propose_more_models(self, a):
        run = self.finished(a["run"])
        count = a.get("experiments", 10)
        budget = a.get("budget_s", max(10, round(run["config"].get("budget_s") or 600)))
        if type(count) is not int or not 1 <= count <= 200 or type(budget) is not int or not 10 <= budget <= 86400:
            raise ValueError("Give 1 to 200 experiments and a time limit of 10 to 86,400 seconds.")
        return self.leave("extend", a, "Try more models", run=a["run"], experiments=count, budget=budget)

    def propose_query(self, a):
        from .studio import select
        studio, known = self.studio(), {m["id"] for m in self.studio().library()}
        other = a.get("other") or ""
        if a["dataset"] not in known or (other and other not in known):
            raise ValueError("Choose dataset versions from list_datasets.")
        result = select(studio.load(a["dataset"])[1], a["sql"], studio.load(other)[1] if other else None)
        if not len(result):
            raise ValueError("The query returns no rows.")
        left = self.leave("query", a, "Data", dataset=a["dataset"], other=other, sql=a["sql"])
        return {**left, "rows": len(result), "columns": list(result)[:80]}

    def propose_registration(self, a):
        self.finished(a["run"])
        name, note = str(a.get("name") or "").strip(), str(a.get("note") or "").strip()
        if len(name) > 80 or len(note) > 500:
            raise ValueError("Use up to 80 characters for the name and 500 for the note.")
        return self.leave("register", a, "Models", run=a["run"], name=name, note=note)

    def propose_run(self, a):
        if sum(bool(a.get(k)) for k in ("dataset", "file", "sample")) != 1:
            raise ValueError("Give exactly one of dataset, file or sample.")
        if a.get("dataset"):
            meta = next((m for m in self.studio().library() if m["id"] == a["dataset"]), None)
            if not meta:
                raise ValueError("Choose a dataset version from list_datasets.")
            data, columns = meta["path"], meta["columns"]
        else:
            from .cli import load_frame
            file = Path(str(a.get("file") or ""))
            if a.get("sample") in SAMPLES:
                data = "demo:" + a["sample"]
            elif a.get("file") and file.is_absolute() and file.is_file() and file.suffix.lower() in TABLES:
                data = str(file)
            else:
                raise ValueError("Give one of the samples " + ", ".join(SAMPLES)
                                 + ", or the full path of a CSV, Parquet or Excel table the person attached.")
            columns = [str(c) for c in load_frame(data).columns]
        target, split, column = str(a["target"]), a.get("split") or "rows", str(a.get("split_column") or "")
        task, metric, holdout = a.get("predict_as") or "", a.get("metric") or "", a.get("holdout", 20)
        if target not in columns:
            raise ValueError(f"No column named {target}. Columns: {', '.join(columns[:60])}")
        if split not in ("rows", "groups", "time") or (split != "rows" and (column not in columns or column == target)):
            raise ValueError("For groups or time, give a split_column of the table that is not the target.")
        if task not in ("", *RUN_METRICS) or (metric and metric not in RUN_METRICS.get(task, ())):
            raise ValueError("A metric needs predict_as. " + "; ".join(f"{k}: {', '.join(v)}" for k, v in RUN_METRICS.items()))
        if isinstance(holdout, bool) or not isinstance(holdout, (int, float)) or not 5 <= holdout <= 50:
            raise ValueError("Hold out between 5 and 50 percent of the rows.")
        return self.leave("run", a, "New run", data=data, target=target, task=task, positive=str(a.get("positive") or ""),
                          metric=metric, use=split, column=column if split != "rows" else "", holdout=holdout)


def answer(desk, message):
    method, params = message.get("method"), message.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", "2024-11-05"), "capabilities": {"tools": {}},
                "serverInfo": {"name": "mlagent", "version": "1"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [{"name": name, "description": text + ((STARTS if desk.trains else WAITS) if name in TRAINING else ""),
                           "inputSchema": {"type": "object", "properties": fields, "required": required},
                           "annotations": {"readOnlyHint": not name.startswith("propose_")}}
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
    parser.add_argument("--trains", action="store_true", help="the app starts what the training tools propose")
    args = parser.parse_args()
    desk = Desk(args.runs, args.project, args.thread, args.trains)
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
