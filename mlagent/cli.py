"""Command line entry point.

    mlagent run data.csv --target y
    mlagent run demo:breast_cancer --target target
    mlagent predict runs/2026-01-01T00-00-00 new_rows.csv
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

from . import tools
from .controller import RunConfig, run
from .planner import ClaudePlanner, CodexPlanner, DEFAULT_EFFORT, DEFAULT_MODEL, FakePlanner, LLMPlanner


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


def load_frame(source: str) -> pd.DataFrame:
    """A path, or `demo:<sklearn dataset>` so the loop is runnable with no data."""
    if not source.startswith("demo:"):
        return tools.load_data(source)
    import sklearn.datasets as skd

    name = source.split(":", 1)[1]
    loader = getattr(skd, f"load_{name}", None)
    if loader is None:
        raise SystemExit(f"no sklearn dataset named load_{name}")
    return loader(as_frame=True).frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mlagent", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="profile, search and package a predictor")
    r.add_argument("data", help="path to CSV/Parquet, or demo:<sklearn dataset>")
    r.add_argument("--target", required=True)
    r.add_argument("--metric", default=None, help="sklearn scorer name; defaults from the task")
    r.add_argument("--budget", type=float, default=300.0, help="wall-clock seconds")
    r.add_argument("--max-experiments", type=int, default=8)
    r.add_argument("--patience", type=int, default=3)
    r.add_argument("--folds", type=int, default=5)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--holdout", type=float, default=0.2,
                   help="fraction of rows the search never sees, scored once at the end (0 disables)")
    r.add_argument("--planner", choices=("llm", "codex", "claude", "fake"), default="llm",
                   help="use the OpenAI API, a logged-in agent CLI, or the offline sequence")
    r.add_argument("--model", default=None,
                   help=f"planner model id (API default {DEFAULT_MODEL}; codex uses its CLI default)")
    r.add_argument("--reasoning", default=None,
                   choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
                   help=f"planner reasoning effort (default {DEFAULT_EFFORT})")
    r.add_argument("--max-tokens", type=int, default=200_000, help="planner token budget")
    r.add_argument("--allow", nargs="*", default=[],
                   help="columns to keep despite the policy gate flagging them")
    r.add_argument("--out", default=None, help="run directory (default runs/<timestamp>)")

    p = sub.add_parser("predict", help="score rows against a packaged run")
    p.add_argument("run_dir")
    p.add_argument("data")
    p.add_argument("--out", default=None, help="write predictions here instead of stdout")

    args = parser.parse_args(argv)
    load_env()
    return _run(args) if args.command == "run" else _predict(args)


def make_planner(args):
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
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set. Put it in .env, export it, "
            "or run with --planner fake for the offline sequence."
        )
    return LLMPlanner(model=args.model, effort=args.reasoning)


def _run(args) -> int:
    df = load_frame(args.data)
    out_dir = Path(args.out or Path("runs") / datetime.now().strftime("%Y%m%dT%H%M%S"))
    cfg = RunConfig(
        target=args.target, metric=args.metric, budget_s=args.budget,
        max_experiments=args.max_experiments, patience=args.patience,
        folds=args.folds, seed=args.seed, holdout=args.holdout, allow=tuple(args.allow),
        max_tokens=args.max_tokens,
    )
    planner = make_planner(args)
    record = run(df, cfg, planner, out_dir)

    winner = record["winner"]
    print(f"\ntask={record['profile']['task']} metric={winner['metric']} "
          f"planner={record['planner']}")
    print(f"stopped={record['stop_reason']} in {record['elapsed_s']}s"
          + (f", {record['planner_tokens']} planner tokens" if record["planner_tokens"] else ""))
    if record["profile"]["excluded"]:
        print(f"excluded before training: {', '.join(record['profile']['excluded'])}")
    print(f"\nwinner: {winner['model']}  cv={winner['score']:.6g} (±{winner['score_std']:.4g})"
          + (f"  holdout={record['holdout']['score']:.6g}" if "holdout" in record else ""))
    for row in record["experiments"]:
        if row["status"] == "rejected":
            print(f"rejected {row['label']}: {row['rejection_reasons'][0]}")
        elif row["status"] == "error":
            print(f"failed  {row['label']}: {row['error']}")
    print(f"\nartifacts in {out_dir}/")
    return 0


def _predict(args) -> int:
    run_dir = Path(args.run_dir)
    schema = json.loads((run_dir / "schema.json").read_text())
    df = load_frame(args.data).drop(columns=[schema["target"]], errors="ignore")

    for warning in tools.validate_X(df, schema):
        print(f"warning: {warning}", file=sys.stderr)

    predictor = tools.load_predictor(run_dir)
    out = pd.DataFrame({schema["target"]: predictor.predict(df)})
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"wrote {len(out)} predictions to {args.out}")
    else:
        out.to_csv(sys.stdout, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
