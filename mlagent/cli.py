"""Command line entry point.

    mlagent run data.csv --target y
    mlagent run demo:breast_cancer --target target
    mlagent run kaggle:owner/dataset/file.csv --target y
    mlagent kaggle search "heart disease"   (JSON; `kaggle tables owner/dataset` lists its files)
    mlagent extend runs/2026-01-01T00-00-00   (try more models in a finished run)
    mlagent predict runs/2026-01-01T00-00-00 new_rows.csv
    mlagent profile data.csv --target y     (JSON, for the GUI's review step)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import kaggle_data, tools
from .experiments import ManualPlanner
from .planner import HYPERPARAM_BOUNDS
from .controller import ROUND, RunConfig, extend, prepare, run
from .planner import (
    ClaudePlanner, CodexPlanner, DEFAULT_EFFORT, DEFAULT_MODEL, FakePlanner, LLMPlanner, OpenCodePlanner,
)


def load_env(path: str | Path = ".env") -> None:
    """Read KEY=VALUE lines into the environment. Real env vars win.

    ponytail: six lines of stdlib instead of a dependency. Add python-dotenv if
    you ever need interpolation or multiline values.
    """
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def load_frame(source: str, trained: str | None = None, **how) -> pd.DataFrame:
    """A path, `kaggle:owner/dataset[/file]`, or `demo:<sklearn dataset>` so the loop runs with no data.
    `trained` is the fingerprint an earlier run saved. One from before blank cells counted as missing
    knows its file only as it was read then."""
    if not source.startswith("demo:"):
        read = kaggle_data.load if source.startswith("kaggle:") else tools.load_data
        frame = read(source, **how)
        if trained and frame.attrs.get("blanks"):
            from .persistence import dataset_id
            if dataset_id(frame) != trained and dataset_id(raw := read(source, numbers=lambda name: False)) == trained:
                return raw
        return frame
    import sklearn.datasets as skd

    name = source.split(":", 1)[1]
    loader = getattr(skd, f"load_{name}", None)
    if loader is None:
        raise SystemExit(f"no sklearn dataset named load_{name}")
    return loader(as_frame=True).frame


PLANNERS = ("llm", "codex", "claude", "opencode", "fake", "optuna")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
TASKS = ("auto", "classification", "regression")
TASK_HELP = "predict the target as categories or as a number (default: decide from its values)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mlagent", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    analysis = sub.add_parser("analyze", help="forecast, cluster or read the texts of a dataset")
    analysis.add_argument("task", choices=["forecast", "cluster", "text"])
    analysis.add_argument("data")
    analysis.add_argument("--options", type=json.loads, required=True)
    analysis.add_argument("--out", required=True)
    sub.add_parser("embeddings", help="download the model behind text embeddings, about 90 MB")
    sub.add_parser("experiment-options", help="describe available hyperparameters")
    r = sub.add_parser("run", help="profile, search and package a predictor")
    r.add_argument("data", nargs="?", help="path to CSV, Parquet or XLSX, kaggle:owner/dataset[/file], or demo:<sklearn dataset>")
    r.add_argument("--target")
    r.add_argument("--recipe", help="saved recipe.json whose settings this run inherits")
    r.add_argument("--parent-run", help="run directory this experiment branches from")
    r.add_argument("--features", type=json.loads, help="feature set as JSON")
    r.add_argument("--task", choices=TASKS, default="auto", help=TASK_HELP)
    r.add_argument("--positive", default=None,
                   help="of two classes, the one to catch: average precision, f1, precision and recall score it, "
                        "and the cut-off and Try it follow it (default: the second in sort order)")
    r.add_argument("--metric", default=None, help="sklearn scorer name; defaults from the task")
    r.add_argument("--budget", type=float, default=300.0, help="wall-clock seconds")
    r.add_argument("--max-experiments", type=int, default=14)
    r.add_argument("--patience", type=int, default=3,
                   help="experiments in a row without improvement before an LLM planner stops")
    r.add_argument("--folds", type=int, default=5)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--holdout", type=float, default=0.2,
                   help="fraction of rows the search never sees, scored once at the end (0 disables)")
    r.add_argument("--ensemble", action=argparse.BooleanOptionalAction, default=True,
                   help="average the leaders when weights learned on the other folds beat the best single model")
    r.add_argument("--screen-rows", type=int, default=10_000,
                   help="on tables five times this size, try each candidate on a sample first (0 disables)")
    r.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True,
                   help="start from the best plans of earlier runs on the same table")
    r.add_argument("--manual-stdin", action="store_true", help="read an experiment queue as JSON from stdin")
    r.add_argument("--planner", choices=("manual", *PLANNERS), default="llm",
                   help="use the OpenAI API, a logged-in agent CLI, or the offline sequence")
    r.add_argument("--model", default=None,
                   help=f"planner model id (API default {DEFAULT_MODEL}; codex uses its CLI default; "
                        "opencode takes provider/model)")
    r.add_argument("--reasoning", default=None,
                   choices=EFFORTS,
                   help=f"planner reasoning effort (default {DEFAULT_EFFORT})")
    r.add_argument("--max-tokens", type=int, default=200_000, help="planner token budget")
    r.add_argument("--group-col", default=None,
                   help="rows sharing this value (e.g. a patient id) never split across train and test")
    r.add_argument("--time-col", default=None,
                   help="validate forward in time on this column; the holdout is the most recent rows")
    r.add_argument("--allow", nargs="*", default=[],
                   help="columns to keep despite the policy gate flagging them")
    r.add_argument("--out", default=None, help="run directory (default runs/<timestamp>)")
    r.add_argument("--events", action="store_true",
                   help="stream progress to stdout as JSON lines instead of the summary")

    replay = sub.add_parser("reproduce", help="check a completed run or replay archive and rebuild the winner offline")
    replay.add_argument("source", help="completed run directory or exported replay ZIP")
    replay.add_argument("--expect", help="require this previously checked recipe fingerprint")
    replay.add_argument("--data", help="original table if the recorded data is unavailable")
    destination = replay.add_mutually_exclusive_group()
    destination.add_argument("--out", help="rebuild into a new run directory")
    destination.add_argument("--export", help="save a portable replay ZIP")
    replay.add_argument("--include-data", action="store_true", help="include the training rows and labels in the ZIP")

    e = sub.add_parser("extend", help="try more models in a finished run and pick its winner again")
    e.add_argument("run_dir")
    e.add_argument("--max-experiments", type=int, default=14, help="how many more experiments")
    e.add_argument("--budget", type=float, default=300.0, help="how many more seconds")
    e.add_argument("--manual-stdin", action="store_true", help="read an experiment queue as JSON from stdin")
    e.add_argument("--planner", choices=PLANNERS, default=None, help="default: the one the run started with")
    e.add_argument("--model", default=None, help="planner model id")
    e.add_argument("--reasoning", default=None, choices=EFFORTS, help="planner reasoning effort")
    e.add_argument("--events", action="store_true")
    sub.add_parser("environment", help="print the library versions that scores depend on as JSON")

    resume = sub.add_parser("resume", help="continue an interrupted run using its saved recipe")
    resume.add_argument("run_dir")
    resume.add_argument("--events", action="store_true")

    pr = sub.add_parser("profile", help="print what a run would see as JSON; lists columns without --target")
    pr.add_argument("data")
    pr.add_argument("--features", type=json.loads)
    pr.add_argument("--allowed", type=json.loads, default=[])
    pr.add_argument("--target", default=None)
    pr.add_argument("--task", choices=TASKS, default="auto", help=TASK_HELP)
    pr.add_argument("--holdout", type=float, default=0.2)
    pr.add_argument("--group-col", default=None)
    pr.add_argument("--time-col", default=None)
    pr.add_argument("--folds", type=int, default=5)
    pr.add_argument("--seed", type=int, default=0)

    k = sub.add_parser("kaggle", help="search Kaggle datasets, or list one dataset's tables (JSON)")
    k.add_argument("action", choices=("search", "tables"))
    k.add_argument("query", help="search words, or owner/dataset for tables")

    scheduler = sub.add_parser("schedule", help="manage persistent background reruns, batch scoring and drift checks")
    scheduler.add_argument("action", choices=("list", "set", "score", "cancel", "worker"))
    scheduler.add_argument("--registry", help="score: the project's production folder")
    scheduler.add_argument("--model", help="score: registered model name; its production version is used")
    scheduler.add_argument("--data", help="score: table to read each time")
    scheduler.add_argument("--output", help="score: CSV to replace each time")
    scheduler.add_argument("--root", default="runs")
    scheduler.add_argument("--run-dir")
    scheduler.add_argument("--keys", nargs="+", default=[], help="cancel: keys of the schedules to remove, from list")
    scheduler.add_argument("--every", choices=("daily", "weekly", "off"), default="daily")

    page = sub.add_parser("report", help="write report.html for a completed run")
    page.add_argument("run_dir")

    p = sub.add_parser("predict", help="score rows against a packaged run")
    p.add_argument("run_dir")
    p.add_argument("data")
    p.add_argument("--out", default=None, help="write predictions here instead of stdout")
    p.add_argument("--proba", action="store_true", help="add one probability column per class")
    p.add_argument("--range", action="store_true", help="add the low and high end that hold 90%% of validation rows")

    args = parser.parse_args(argv)
    if args.command == "analyze":
        from .analysis import analyze
        result = analyze(load_frame(args.data), args.data, args.task, args.options, args.out)
        print(json.dumps(result, default=tools._jsonable, allow_nan=False))
        return 0
    if args.command == "reproduce":
        from .reproduce import reproduce
        if args.include_data and not args.export:
            parser.error("--include-data requires --export")
        import signal

        def stop(signum, frame):
            raise SystemExit(128 + signum)

        previous = signal.signal(signal.SIGTERM, stop)
        try:
            result = reproduce(args.source, data=args.data, out=args.out, export=args.export,
                               include_data=args.include_data, expect=args.expect)
        finally:
            signal.signal(signal.SIGTERM, previous)
        print(json.dumps(result, allow_nan=False))
        return 0
    if args.command == "report":
        from .report import write
        print(write(args.run_dir))
        return 0
    if args.command == "environment":
        from .persistence import environment, libraries
        print(json.dumps(libraries(environment())))
        return 0
    if args.command == "embeddings":
        from .engines import ENCODER, fetch_encoder
        fetch_encoder()
        print(ENCODER)
        return 0
    if args.command == "experiment-options":
        print(json.dumps(HYPERPARAM_BOUNDS))
        return 0
    if args.command == "run":
        if args.recipe:
            recipe = json.loads(Path(args.recipe).read_text())
            if recipe.get("version") != 1:
                parser.error("unsupported recipe version")
            defaults = dict(recipe["config"])
            defaults["budget"] = defaults.pop("budget_s")
            settings = recipe["planner"]
            defaults.update(queue=settings.get("queue"), planner="llm" if settings["kind"] == "openai" else settings["kind"],
                            model=settings["model"], reasoning=settings["reasoning"])
            passed = sys.argv[1:] if argv is None else argv
            provider = "llm" if settings["kind"] == "openai" else settings["kind"]
            explicit_planner = any(a == "--planner" or a.startswith("--planner=") for a in passed)
            if explicit_planner and args.planner != provider:
                defaults.update(model=None, reasoning=None)
            defaults.pop("parent_run", None)
            defaults.pop("earlier", None)
            r.set_defaults(**defaults)
            args = parser.parse_args(argv)
        if args.manual_stdin:
            if not args.recipe or args.planner != "manual":
                parser.error("manual input requires a parent recipe and manual planner")
            args.queue = json.load(sys.stdin)
            args.expected_dataset = recipe["dataset_id"]
        if not args.data or not args.target:
            parser.error("run requires a data source and --target, or --recipe")
    load_env()
    return {"run": _run, "predict": _predict, "profile": _profile, "kaggle": _kaggle, "resume": _resume, "extend": _extend, "schedule": _schedule}[args.command](args)


def _task(args) -> str | None:
    return None if args.task == "auto" else args.task


def _kaggle(args) -> int:
    found = (kaggle_data.search if args.action == "search" else kaggle_data.tables)(args.query)
    print(json.dumps(found))
    return 0


def make_planner(args):
    if args.planner == "manual":
        return ManualPlanner.model_validate(getattr(args, "queue", None))
    if args.planner == "optuna":
        from .search import OptunaPlanner
        return OptunaPlanner()
    if args.planner == "fake":
        return FakePlanner()
    if args.planner == "codex":
        if not shutil.which("codex"):
            raise SystemExit("codex CLI is not installed")
        return CodexPlanner(model=args.model, effort=args.reasoning)
    if args.planner == "claude":
        if not shutil.which("claude"):
            raise SystemExit("Claude Code CLI is not installed")
        return ClaudePlanner(model=args.model, effort=args.reasoning)
    if args.planner == "opencode":
        if not shutil.which("opencode"):
            raise SystemExit("OpenCode CLI is not installed")
        return OpenCodePlanner(model=args.model, effort=args.reasoning)
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set. Put it in .env, export it, "
            "or run with --planner fake for the offline sequence."
        )
    return LLMPlanner(model=args.model, effort=args.reasoning)


def _schedule(args):
    from . import scheduler

    root = Path(args.root).resolve()
    if args.action == "worker":
        scheduler.serve(root)
    elif args.action == "list":
        print(json.dumps(scheduler.entries(root)))
    elif args.action == "cancel":
        scheduler.cancel(root, args.keys)
    elif args.action == "score":
        if not (args.registry and args.model and args.data and (args.output or args.every == "off")):
            raise ValueError("--registry, --model, --data and --output are required")
        source, output = Path(args.data).resolve(), args.output and Path(args.output).resolve()
        if output and (output == source or output.suffix.lower() != ".csv"):
            raise ValueError("Choose a separate CSV output.")
        print(json.dumps(scheduler.update_scoring(root, Path(args.registry).resolve(), args.model, str(source),
                                                  str(output or ""), args.every)))
    else:
        if not args.run_dir:
            raise ValueError("--run-dir is required")
        print(json.dumps(scheduler.update(root, Path(args.run_dir).resolve(), args.every)))
    return 0


def _saved_planner(settings, **changes):
    return make_planner(argparse.Namespace(**{
        "planner": "llm" if settings["kind"] == "openai" else settings["kind"], "model": settings["model"],
        "reasoning": settings["reasoning"], "queue": settings.get("queue"), **changes}))


def _extend(args) -> int:
    out_dir = Path(args.run_dir)
    recipe = json.loads((out_dir / "recipe.json").read_text())
    if args.manual_stdin:
        planner = ManualPlanner.model_validate(json.load(sys.stdin))
    else:
        settings = recipe["planner"]
        if args.planner is None and settings["kind"] == "manual":
            raise SystemExit("This run trained a queue. Choose --planner for more models.")
        same = args.planner in (None, "llm" if settings["kind"] == "openai" else settings["kind"])
        changes = {} if same else {"planner": args.planner, "model": None, "reasoning": None}
        changes |= {k: getattr(args, k) for k in ("model", "reasoning") if getattr(args, k)}
        planner = _saved_planner(settings, **changes)
    if not recipe["config"].get("data"):
        raise ValueError("this run did not record a data source")
    df = load_frame(recipe["config"]["data"], recipe.get("dataset_id"))
    return _report(args.events, out_dir, recipe["config"]["target"], lambda emit: extend(
        df, planner, out_dir, emit, max_experiments=args.max_experiments, budget_s=args.budget))


def _resume(args) -> int:
    out_dir = Path(args.run_dir)
    waiting = out_dir / ROUND
    recipe = json.loads(waiting.read_text())["recipe"] if waiting.exists() else json.loads((out_dir / "recipe.json").read_text())
    if recipe.get("version") != 1:
        raise ValueError("unsupported recipe version")
    cfg = RunConfig(**recipe["config"])
    cfg.allow = tuple(cfg.allow)
    if not cfg.data:
        raise ValueError("this run did not record a data source")
    planner = _saved_planner(recipe["planner"])
    return _execute(load_frame(cfg.data, recipe.get("dataset_id")), cfg, planner, out_dir, args.events, resume=True)


def _run(args) -> int:
    if not args.data.startswith(("demo:", "kaggle:")):
        args.data = str(Path(args.data).resolve())
    df = load_frame(args.data, getattr(args, "expected_dataset", None))
    if getattr(args, "expected_dataset", None):
        from .persistence import dataset_id
        if dataset_id(df) != args.expected_dataset:
            raise ValueError("The dataset changed. Restore the parent data before branching.")
    if args.planner == "manual":
        args.max_experiments = len(ManualPlanner.model_validate(args.queue).candidates)
    out_dir = Path(args.out or Path("runs") / datetime.now().strftime("%Y%m%dT%H%M%S"))
    cfg = RunConfig(
        target=args.target, parent_run=args.parent_run, metric=args.metric, task=_task(args),
        positive=args.positive or None, budget_s=args.budget,   # an empty value drops a choice the recipe made
        max_experiments=args.max_experiments, patience=args.patience,
        folds=args.folds, seed=args.seed, holdout=args.holdout,
        group_col=args.group_col or None, time_col=args.time_col or None, allow=tuple(args.allow),
        max_tokens=args.max_tokens, data=args.data, features=args.features, ensemble=args.ensemble,
        screen_rows=args.screen_rows, reuse=args.reuse,
    )
    if cfg.reuse and args.planner != "manual" and cfg.target in df:
        from .persistence import dataset_id, earlier_runs
        y = tools.labeled(df, cfg.target)[cfg.target]
        metric = cfg.metric or tools.default_metric(tools.resolve_task(y, cfg.task), y)
        cfg.earlier = earlier_runs(out_dir.resolve().parent, cfg, metric, dataset_id(df))
    planner = make_planner(args)
    return _execute(df, cfg, planner, out_dir, args.events)


def _execute(df, cfg, planner, out_dir, events, *, resume=False):
    return _report(events, out_dir, cfg.target, lambda emit: run(df, cfg, planner, out_dir, on_event=emit, resume=resume))


def _report(events, out_dir, target, train) -> int:
    if events:
        emit = lambda event: print(json.dumps(event, default=tools._jsonable), flush=True)
        train(emit)
        emit({"event": "done", "out_dir": str(out_dir)})
        return 0
    record = train(None)

    if record.get("paused"):
        print("Queue paused. Resume with mlagent resume", out_dir)
        return 0
    winner = record["winner"]
    print(f"\ntask={record['profile']['task']} metric={winner['metric']} "
          f"planner={record['planner']}")
    print(f"stopped={record['stop_reason']} in {record['elapsed_s']}s"
          + (f", {record['planner_tokens']} planner tokens" if record["planner_tokens"] else ""))
    if record["profile"].get("earlier"):
        print("started from: " + ", ".join(sorted({p["run"] for p in record["profile"]["earlier"]["plans"]})))
    if record["profile"].get("positive"):
        print(f"outcome to catch: {target} = {record['profile']['positive']}")
    if record["profile"].get("blank_targets"):
        print(f"left out: {record['profile']['blank_targets']:,} rows without a {target!r} value")
    if record["profile"]["excluded"]:
        print(f"excluded before training: {', '.join(record['profile']['excluded'])}")
    print(f"\nwinner: {winner['model']}  cv={winner['score']:.6g} (±{winner['score_std']:.4g})"
          + (f"  holdout={record['holdout']['score']:.6g}" if "holdout" in record else ""))
    for row in record["experiments"]:
        if row["status"] == "rejected":
            print(f"rejected {row['label']}: {row['rejection_reasons'][0]}")
        elif row["status"] in ("error", "pruned"):
            print(f"{'failed ' if row['status'] == 'error' else 'stopped'} {row['label']}: {row['error']}")
    print(f"\nartifacts in {out_dir}/")
    return 0


def _profile(args) -> int:
    df = load_frame(args.data)
    if args.target is None:
        out = {"columns": [str(c) for c in df.columns], "n_rows": len(df),
               "text": [str(c) for c in df.columns if df[c].dtype.kind not in "biufc" and tools._kind(df[c]) == "text"]}
    else:
        cfg = RunConfig(target=args.target, task=_task(args), holdout=args.holdout, folds=args.folds, seed=args.seed,
                        group_col=args.group_col or None, time_col=args.time_col or None,
                        features=args.features, allow=tuple(args.allowed))
        dev, hold, _, prof, groups, ordered, _ = prepare(df, cfg)
        out = {"profile": prof, "dev_rows": len(dev), "holdout_rows": 0 if hold is None else len(hold),
               "outcomes": tools.outcomes(prof)}   # the second is the one to catch unless a run names the first
        if cfg.features:
            from .features import Engineer
            steps = cfg.features["steps"]
            tr, val = tools._cv(prof["task"], cfg.folds, cfg.seed, dev[cfg.target], groups, ordered)[0]
            X = dev.drop(columns=[cfg.target])
            sample = X.iloc[val[:10]]
            frame = Engineer(steps, prof.get("clock")).fit(X.iloc[tr]).transform(sample)
            names = [s["name"] for s in steps]
            out["preview"] = dict(columns=names, rows=json.loads(frame[names].to_json(orient="values")),
                                  train=len(tr), validation=len(val))
    print(json.dumps(out, default=tools._jsonable))
    return 0


def _predict(args) -> int:
    run_dir = Path(args.run_dir)
    schema = json.loads((run_dir / "schema.json").read_text())
    df = load_frame(args.data, numbers=tools.reads_numbers(schema)).drop(
        columns=[schema["target"], *schema.get("split_columns", [])], errors="ignore")

    for warning in tools.validate_X(df, schema):
        print(f"warning: {warning}", file=sys.stderr)

    predictor = tools.load_predictor(run_dir)
    out = pd.DataFrame({schema["target"]: predictor.predict(df)})
    if args.proba:
        if not hasattr(predictor, "predict_proba"):
            raise SystemExit("This model returns no class probabilities. Run without --proba.")
        for label, p in zip(predictor.classes_, predictor.predict_proba(df).T):
            out[f"P({label})"] = p
    if args.range:
        spread = tools.run_range(run_dir, json.loads((run_dir / "run.json").read_text()), schema)
        if not spread:
            raise SystemExit("Ranges need a regression run with saved validation predictions. Run without --range.")
        from .serving import with_range
        out["low"], out["high"] = with_range(out[schema["target"]], spread)
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"wrote {len(out)} predictions to {args.out}")
    else:
        out.to_csv(sys.stdout, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
