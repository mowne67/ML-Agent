"""The run loop. Owns stage, budget, stop conditions and — critically — the winner.

The planner proposes. This module measures and decides. There is no channel by
which a proposal can mark itself valid or declare itself the winner.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import ensemble, policy, tools, report, reproduce, features
from .engines import INSTALLED
from .persistence import dataset_id, environment, libraries, run_lease, write_json
from .experiments import Component, ManualPlanner
from .search import OptunaPlanner, Pruned
from .planner import ExperimentPlan, baseline_plan, text_inputs

MAX_CONSECUTIVE_REJECTIONS = 3
ROUND = "round.json"    # a finished run that is trying more models; run.json keeps the finished result until they are done
SCREEN_FROM = 5    # screening starts once the development rows are this many times the sample


@dataclass
class RunConfig:
    target: str
    metric: str | None = None          # None resolves from the task at profile time
    task: str | None = None            # classification or regression; None decides from the target's values
    positive: str | None = None        # of two classes, the one to catch; None counts the second
    budget_s: float = 300.0
    max_experiments: int = 14          # the baseline and the whole offline sequence
    max_tokens: int = 200_000    # planner token cap; only the LLM planner spends these
    patience: int = 3                  # consecutive non-improvements before an LLM planner stops
    folds: int = 5
    seed: int = 0
    holdout: float = 0.2               # fraction set aside before profiling; 0 disables
    group_col: str | None = None       # rows sharing a value never straddle a split; not a feature
    time_col: str | None = None        # splits go forward in time; not a feature
    allow: tuple[str, ...] = ()        # columns the user explicitly permits despite the gate
    data: str | None = None            # where the rows came from; recorded, never read
    parent_run: str | None = None
    features: dict | None = None
    ensemble: bool = True              # average the leaders when cross-fitted weights beat the best one
    screen_rows: int = 10_000          # on big tables, drop clearly weaker candidates on this many rows; 0 disables
    reuse: bool = True                 # start from what earlier runs on this table found
    earlier: dict | None = None        # what they found, looked up once when the run starts


@dataclass
class Budget:
    """Time, experiment and planner-token caps."""
    budget_s: float
    max_experiments: int
    max_tokens: int = 0          # 0 means no token cap (the offline planner spends none)
    started: float = field(default_factory=time.perf_counter)
    experiments: int = 0
    tokens: int = 0

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def exhausted(self) -> str | None:
        if self.experiments >= self.max_experiments:
            return "max_experiments"
        if self.elapsed >= self.budget_s:
            return "budget"
        if self.max_tokens and self.tokens >= self.max_tokens:
            return "token_budget"
        return None


def prepare(df: pd.DataFrame, cfg: RunConfig):
    """Steps 0 and 1. Shared with `mlagent profile`, so a review before the run sees
    exactly the rows and the flags the run will."""
    # 0. Set the holdout aside before anything looks at the data
    # Split columns decide where rows go, then leave: as features they would leak
    # (a patient id) or be useless on new data (a timestamp the model never saw).
    split_cols = [c for c in (cfg.group_col, cfg.time_col) if c]
    blanks = {c: n for c, n in df.attrs.get("blanks", {}).items() if c in df and c != cfg.target}
    total = len(df)
    df = tools.labeled(df, cfg.target)
    blank = total - len(df)
    df, hold = tools.split_holdout(df, cfg.target, cfg.holdout, seed=cfg.seed,
                                   group_col=cfg.group_col, time_col=cfg.time_col, task=cfg.task)
    groups = df[cfg.group_col].to_numpy() if cfg.group_col else None
    ordered = cfg.time_col is not None
    if groups is not None and df[cfg.group_col].nunique() < cfg.folds:
        raise ValueError(f"group column {cfg.group_col!r} has {df[cfg.group_col].nunique()} groups "
                         f"outside the holdout; need at least {cfg.folds} for {cfg.folds}-fold CV")
    raw_dev, raw_hold = df, hold
    full = pd.concat([df, hold]).drop(columns=split_cols) if hold is not None else df.drop(columns=split_cols)
    df = df.drop(columns=split_cols)
    hold = None if hold is None else hold.drop(columns=split_cols)

    # 1. Understand
    prof = tools.profile(df, cfg.target, seed=cfg.seed, groups=groups, ordered=ordered, task=cfg.task)
    if blank:
        prof["blank_targets"] = blank
    if blanks:
        prof["blanks"] = blanks
    if cfg.positive is not None:
        names = tools.outcomes(prof)
        if not names:
            raise ValueError(f"An outcome to catch needs a target with two classes, and {cfg.target!r} "
                             + ("is a number." if prof["task"] == "regression" else f"has {len(prof['classes'])}."))
        if str(cfg.positive) not in names:
            raise ValueError(f"{cfg.positive!r} is not a value of {cfg.target!r}. Choose {names[0]} or {names[1]}.")
        prof["positive"] = str(cfg.positive)
    # the planner is told what it is being judged on
    prof["structured_split"] = bool(split_cols)
    prof["metric"] = cfg.metric or tools.default_metric(prof["task"], df[cfg.target])
    # A flagged column the user has looked at and allowed is a feature from here on.
    # The baseline, the offline planner and the LLM's must_drop list all read `excluded`.
    prof["allowed"] = sorted(set(cfg.allow) & set(prof["excluded"]))
    prof["excluded"] = [c for c in prof["excluded"] if c not in prof["allowed"]]
    if cfg.earlier:
        prof["earlier"] = cfg.earlier
    if cfg.features:
        features.release(cfg.features, prof)
        features.validate(cfg.features, prof, cfg.time_col)
        prof["features"] = cfg.features
        # A history clock is passed to the transformer, never to the estimator.
        if any(s["op"] in features.HISTORY for s in cfg.features["steps"]):
            prof["clock"] = cfg.time_col
            df, hold = raw_dev, raw_hold
            full = pd.concat([df, hold]) if hold is not None else df
            split_cols = []
    return df, hold, full, prof, groups, ordered, split_cols


def run(df: pd.DataFrame, cfg: RunConfig, planner, out_dir: Path, on_event=None,
        *, resume: bool = False, replay: reproduce.Replay | None = None) -> dict:
    out_dir = Path(out_dir)
    with run_lease(out_dir):
        return _run(df, cfg, planner, out_dir, on_event, resume=resume, replay=replay)


def extend(df: pd.DataFrame, planner, out_dir: Path, on_event=None, *, max_experiments: int = 14,
           budget_s: float = 300.0) -> dict:
    """Try more models in a finished run. They join its leaderboard, on the same rows and folds, and
    its winner is picked again. Until that is done `run.json` and the predictor stay as they were."""
    out_dir = Path(out_dir)
    if not (out_dir / "run.json").is_file() or not (out_dir / "recipe.json").is_file():
        raise ValueError("Choose a finished run with a saved recipe.")
    with run_lease(out_dir):
        done = json.loads((out_dir / "run.json").read_text())
        recipe = json.loads((out_dir / "recipe.json").read_text())
        if done.get("status") != "completed" or not done.get("winner"):
            raise ValueError("Finish this run before adding models to it.")
        if done.get("replay"):
            raise ValueError("A replay repeats one model. Add models to the run it came from.")
        if not done.get("partitions"):
            raise ValueError("This run did not record its validation rows, so new scores could not be compared with it. Start a new run.")
        if dataset_id(df) != done["dataset_id"]:
            raise ValueError("The data changed since this run, so new scores could not be compared with it. Start a new run.")
        then, now = libraries(recipe["environment"]), libraries(environment())
        for name, current in INSTALLED.items():   # only counts for a run that trained with it; without it, other models can still join
            if here := current():
                now[name] = here
                then |= next(({name: e["engine"][name]} for e in done["experiments"] if e.get("engine", {}).get(name, here) != here), {})
        moved = [f"{name} {then[name]} is now {now[name]}" for name in then if then[name] != now[name]]
        if moved:
            raise ValueError(f"New scores could not be compared with this run: {', '.join(moved)}. Start a new run.")

        # Models from a round that was interrupted were measured on the same folds, so they count.
        state = json.loads((out_dir / ROUND).read_text()) if (out_dir / ROUND).exists() else done
        experiments = state["experiments"]
        manual = isinstance(planner, ManualPlanner)
        if manual:
            if any(c.component for c in planner.candidates):
                raise ValueError("Package local Python as a run of its own.")
            known = {e["plan_hash"] for e in experiments if e["status"] != "rejected"}
            planner.candidates = [c for c in planner.candidates if c.plan.hash() not in known]
            if not planner.candidates:
                raise ValueError("Every candidate in the queue is already in this run. Change one first.")
            max_experiments = len(planner.candidates)
        cfg = RunConfig(**recipe["config"])
        cfg.allow = tuple(cfg.allow)
        spent = _spent(experiments)
        goals = {k: getattr(planner, k) for k in ("latency_ms", "size_mb")} if manual else done.get("goals")
        rounds = state.get("rounds") or [_outcome(done, {"planner": done["planner"], "from": 0})]
        record = {
            **{k: state[k] for k in ("started_utc", "experiments", "elapsed_s", "planner_tokens", "planner_calls") if k in state},
            **({"queue": done["queue"]} if "queue" in done else {}), **({"goals": goals} if goals else {}),
            "status": "searching", "recipe": _recipe(df, cfg, planner), "partitions": done["partitions"],
            "planner": done["planner"],
            "rounds": [*rounds, {"planner": planner.name, "from": len(experiments)}],
            "limits": {"budget_s": state["elapsed_s"] + budget_s, "max_experiments": spent + max_experiments,
                       "max_tokens": state.get("planner_tokens", 0) + cfg.max_tokens},
            "previous": {"experiments": len(done["experiments"]), "environment": recipe["environment"],
                         **{k: done[k] for k in ("winner", "holdout", "ensemble") if k in done}},
        }
        write_json(out_dir / ROUND, record)
        return _run(df, cfg, planner, out_dir, on_event, resume=True, replay=None)


def _spent(experiments: list[dict]) -> int:
    return sum(e["status"] != "rejected" and e["stage"] != "ensemble" for e in experiments)


def _outcome(record: dict, entry: dict) -> dict:
    """One round of a run, with the winner it ended on."""
    return {**entry, "stop_reason": record.get("stop_reason"), "finished_utc": record.get("finished_utc"),
            **{k: record["winner"][k] for k in ("id", "model", "score")}}


def _recipe(df, cfg, planner) -> dict:
    recipe = {"version": 1, "config": {**cfg.__dict__, "allow": list(cfg.allow)}, "dataset_id": dataset_id(df),
              "environment": environment(),
              "planner": {"kind": getattr(planner, "name", type(planner).__name__).split(":")[0],
                          "model": getattr(planner, "model", None),
                          "reasoning": getattr(planner, "effort", None)}}
    if isinstance(planner, ManualPlanner):
        recipe["planner"]["queue"] = planner.model_dump()
    return recipe


def _run(df, cfg, planner, out_dir, on_event, *, resume, replay):
    """`on_event` receives plain dicts as the run progresses (the GUI streams them)."""
    out_dir = Path(out_dir)
    recipe = _recipe(df, cfg, planner)
    config = recipe["config"]
    manual = isinstance(planner, ManualPlanner)
    more = resume and (out_dir / ROUND).exists()   # a finished run trying more models
    state = out_dir / (ROUND if more else "run.json")
    saved = {}
    if resume:
        saved = json.loads(state.read_text()) if state.exists() else {}
        if (saved["recipe"] if more else json.loads((out_dir / "recipe.json").read_text())) != recipe:
            raise ValueError("dataset, settings, planner or library versions changed since this run started")
        if saved.get("status", "searching") not in {"searching", "finalizing"}:
            raise ValueError("this run has already finished")
    elif (out_dir / "run.json").exists() or (out_dir / "recipe.json").exists():
        raise ValueError("run directory already contains a run; choose a new directory or resume it")
    else:
        write_json(out_dir / "recipe.json", recipe)
    started_utc = saved.get("started_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    emit = on_event or (lambda event: None)

    df, hold, full, prof, groups, ordered, split_cols = prepare(df.reset_index(drop=True), cfg)
    y = df[cfg.target]
    X = df.drop(columns=[cfg.target])
    metric = prof["metric"]
    # The metric as this run counts it: average precision and a few others score one class of two.
    scoring = tools.scorer(metric, tools.caught(prof))
    balance = prof.get("class_balance", {})
    if len(balance) == 2:
        rare = min(balance, key=balance.get)
        if balance[rare] == 1:   # some fold would train on a single class
            raise ValueError(f"Only one row to learn from has {cfg.target} = {rare}. Add more examples of it.")
        if metric == "roc_auc" and balance[rare] < cfg.folds:
            raise ValueError(f"Only {balance[rare]} rows to learn from have {cfg.target} = {rare}. ROC AUC needs one in each "
                             f"of the {cfg.folds} folds. Add more examples of it or choose another metric.")
    folds = tools._cv(prof["task"], cfg.folds, cfg.seed, y, groups, ordered)
    partitions = reproduce.partition_ids(df, hold, folds)
    expected = saved["partitions"] if more else replay.partitions if replay else None
    if expected and expected != partitions:
        raise ValueError("Validation or holdout rows changed. Restore the original training environment.")
    # What belongs to a round and not to the run: where its models start, and the result it began from.
    first = saved["rounds"][-1]["from"] if more else 0
    previous = saved.get("previous", {})
    extra = {k: saved[k] for k in ("recipe", "partitions", "rounds", "limits", "previous", "goals", "queue") if k in saved} if more else {}

    uses_tokens = hasattr(planner, "tokens")
    limits = saved.get("limits") or config
    budget = Budget(limits["budget_s"], limits["max_experiments"], limits["max_tokens"] if uses_tokens else 0)
    budget.started -= saved.get("elapsed_s", 0)
    budget.experiments = _spent(saved.get("experiments", []))
    budget.tokens = saved.get("planner_tokens", 0)
    if uses_tokens:
        planner.tokens = budget.tokens
        planner.calls = saved.get("planner_calls", [])
    experiments: list[dict] = saved.get("experiments", [])
    sweep = isinstance(planner, OptunaPlanner)
    if sweep:
        # Its sampler learns only from trials it asked for itself.
        # ponytail: other planners' scores are left out. Add them with study.add_trial if sweeps after another planner start too cold.
        spans = zip(extra["rounds"], [*(r["from"] for r in extra["rounds"][1:]), None]) if more else [({"planner": "optuna", "from": 0}, None)]
        planner.start(cfg.seed, prof, [e for r, end in spans if r["planner"] == "optuna" for e in experiments[r["from"]:end]])
    elif more and hasattr(planner, "continue_from"):
        planner.continue_from(prof, experiments[:first])
    goals = (planner if manual else ManualPlanner.model_construct(
        **{k: (extra.get("goals") or extra["queue"]).get(k) for k in ("latency_ms", "size_mb")})
        if extra.get("goals") or extra.get("queue") else None)
    if more and goals:   # the limits of today's queue judge every model in the run
        for e in experiments:
            if e["status"] == "ok":
                e["meets_goals"] = goals.meets(e)
    best = float("-inf")
    since_improvement = 0
    rejections_in_a_row = 0
    stop_reason = "max_experiments"

    checkpoint = saved.get("checkpoint", {})
    best = checkpoint.get("best", best)
    since_improvement = checkpoint.get("since_improvement", 0)
    rejections_in_a_row = checkpoint.get("rejections_in_a_row", 0)
    fingerprints: dict[str, int] = checkpoint.get("fingerprints", {})
    combined = saved.get("ensemble")   # what the ensemble step found, once it has run
    if hasattr(planner, "_i"):
        planner._i = sum(e["stage"] == "iterate" for e in experiments[first:])

    def progress(status="searching"):
        board = _leaderboard(experiments, metric)
        record = {
            "started_utc": started_utc, "status": status, "config": {**config, "metric": metric},
            "dataset_id": recipe["dataset_id"], "planner": getattr(planner, "name", type(planner).__name__),
            "profile": prof, "experiments": experiments, "winner": board[0] if board else None,
            "validation_protocol": {"cv": _cv_name(cfg, prof["task"]), "folds": cfg.folds,
                "shuffle": not ordered, "seed": cfg.seed, "metric": metric,
                "higher_is_better": True, "holdout_rows": 0 if hold is None else len(hold)},
            "elapsed_s": round(budget.elapsed, 2), "planner_tokens": budget.tokens,
            "planner_calls": getattr(planner, "calls", saved.get("planner_calls", [])),
            "checkpoint": {"best": best if best != float("-inf") else None,
                "since_improvement": since_improvement, "rejections_in_a_row": rejections_in_a_row,
                "fingerprints": fingerprints},
        }
        if combined:
            record["ensemble"] = combined
        if manual and not more:
            record["queue"] = recipe["planner"]["queue"]
        if goals:
            record["selection"] = goals.summary([e for e in experiments if e["status"] == "ok"]) if board else ""
        if more:
            record |= extra | {"planner": extra["rounds"][0]["planner"]}
        if status == "finalizing":
            record["stop_reason"] = saved.get("stop_reason", stop_reason)
            if saved.get("holdout"):
                record["holdout"] = saved["holdout"]
        write_json(state, record)
        return record

    def upcoming():
        """Labels of the plans still to come, when the planner works from a fixed list."""
        return planner.upcoming(prof) if hasattr(planner, "upcoming") else None

    if best is None:
        best = float("-inf")
    if not saved:
        progress()
    emit({
        "event": "start", "experiments": experiments, "budget": {"elapsed_s": round(budget.elapsed, 2), "experiments": budget.experiments, "tokens": budget.tokens}, "data": cfg.data, "profile": prof, "metric": metric,
        "planner": getattr(planner, "name", type(planner).__name__), "next": upcoming(),
        "validation": {"cv": _cv_name(cfg, prof["task"]), "folds": cfg.folds,
                       "holdout_rows": 0 if hold is None else len(hold)},
        "limits": {"budget_s": budget.budget_s, "max_experiments": budget.max_experiments,
                   "max_tokens": budget.max_tokens},
        **({"round": {"from": first, **({"queue": recipe["planner"]["queue"]} if manual else {})}} if more else {}),
    })

    def record_and_emit(record: dict) -> None:
        experiments.append(record)
        progress()
        emit({"event": "experiment", "record": record, "next": upcoming(),
              "budget": {"elapsed_s": round(budget.elapsed, 2), "experiments": budget.experiments,
                         "tokens": budget.tokens}})

    def construct(plan: ExperimentPlan, component=None):
        """The pipeline a plan describes, with the user's own component swapped in."""
        pipe = tools.build(plan, prof, seed=cfg.seed)
        if component is None:
            return pipe, None
        if plan.members:
            raise ValueError("A component builds on one pipeline, not an ensemble.")
        from .developer import attach, load_component
        module, version = load_component(component.name, component.source)
        if not attach(pipe, module):
            raise ValueError("Define estimator or transformer in the component.")
        return pipe, {"name": component.name, "version": version}

    def attempt(plan: ExperimentPlan, stage: str, *, index=None, pool=None):
        record = {
            "id": (len(experiments) if index is None else index) + 1,
            "stage": stage,
            "model": plan.model,
            "label": plan.label(),
            "plan_hash": plan.hash(),
            "plan": plan.model_dump(),
        }
        component = None
        if manual:
            item = planner.candidates[index - first]
            component = item.component
            record.update(item.model_dump(exclude={"plan", "component"}))
        reasons = policy.check(plan, prof, cfg.allow)
        if reasons:
            record |= {"status": "rejected", "rejection_reasons": reasons}
            return record
        try:
            pipe, custom = construct(plan, component)
            if custom:
                # The plan only names the preprocessing a component builds on.
                record |= {"component": custom, "stage": "custom", "label": "custom · " + custom["name"],
                           "plan_hash": custom["version"][:12]}
        except Exception as exc:
            return record | {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

        # Two plans that differ only in whether a default was written out produce the
        # same fitted model. Re-running it costs budget and tells the leaderboard nothing,
        # so let scikit-learn resolve the defaults and compare what actually gets fitted.
        fingerprint = str(pipe.get_params(deep=True))
        if fingerprint in fingerprints:
            return record | {
                "status": "rejected",
                "rejection_reasons": [
                    f"identical pipeline to experiment {fingerprints[fingerprint]} once "
                    f"scikit-learn defaults are resolved; change something that matters"
                ],
            }
        fingerprints[fingerprint] = record["id"]

        emit({"event": "status", "text": f"Cross-validating {record['label']}"})
        if pool is not None:
            if plan.model == "rf" and plan.balance == "none":
                pipe.set_params(model__n_jobs=1)
            return pool.submit(measure, pipe, record)
        return measure(pipe, record)

    # On a big table a weak model costs as much as a strong one. A fixed sample is enough
    # to see that it is far behind. Rows keep their order, so forward splits stay forward.
    sample = None
    if (cfg.screen_rows and not manual and not sweep and "clock" not in prof
            and len(X) >= SCREEN_FROM * cfg.screen_rows):
        sample = np.sort(np.random.default_rng(cfg.seed).choice(len(X), cfg.screen_rows, replace=False))

    def screen(pipe, record):
        """Score one candidate on the sample. Return why it is not worth the full table, if it is not."""
        try:
            quick = tools.evaluate(pipe, X.iloc[sample], y.iloc[sample], prof["task"], scoring, seed=cfg.seed,
                                   folds=3, groups=None if groups is None else groups[sample], ordered=ordered)
        except Exception:   # a class too rare for the sample says nothing about the model
            return None
        record["screen"] = quick["fold_scores"]
        peers = [e["screen"] for e in experiments if e["status"] == "ok" and e.get("screen")]
        if not peers:
            return None
        lead = np.array(max(peers, key=np.mean))
        gap = lead - quick["fold_scores"]
        # ponytail: a model that only pulls ahead with many rows can be lost here, so it has to
        # trail on every fold and by more than twice the fold spread.
        if gap.min() <= 0 or gap.mean() <= 2 * max(lead.std(), np.std(quick["fold_scores"])):
            return None
        return (f"Scored {_display(np.mean(quick['fold_scores']), metric):.4g} on a sample of {len(sample):,} rows, "
                f"clearly behind {_display(lead.mean(), metric):.4g}. Not trained on the full table")

    def measure(pipe, record):
        try:
            weak = screen(pipe, record) if sample is not None and record["stage"] != "ensemble" else None
            if weak:
                return record | {"status": "pruned", "error": weak}
            record |= tools.evaluate(pipe, X, y, prof["task"], scoring, seed=cfg.seed, folds=cfg.folds,
                                     groups=groups, ordered=ordered,
                                     prune=planner.check if sweep and record["stage"] == "iterate" else None,
                                     predictions=out_dir / f"oof-{record['id']}.parquet")
            if used := ExperimentPlan(**record["plan"]).engines():
                record["engine"] = {name: INSTALLED[name]() for name in used}
            if goals:
                record["meets_goals"] = goals.meets(record)
            record["status"] = "ok"
        except Pruned as exc:
            record.update(status="pruned", fold_scores=exc.scores, error=str(exc))
        except Exception as exc:  # a candidate that blows up is evidence, not a crash
            record |= {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        return record

    if more and "checkpoint" not in saved:   # a new round knows what the run has tried and how good it got
        best = max((e["score"] for e in experiments if e["status"] == "ok"), default=best)
        for e in experiments:
            if e["status"] != "rejected" and not e.get("component"):
                pipe, _ = construct(ExperimentPlan(**e["plan"]))
                fingerprints.setdefault(str(pipe.get_params(deep=True)), e["id"])

    try:
        if manual and saved.get("status") != "finalizing":
            # Stage in order for deterministic duplicate checks. Checkpoint whole
            # batches so an interrupted batch never leaves phantom fingerprints.
            with ThreadPoolExecutor(max_workers=planner.workers) as pool:
                while True:
                    if planner.score_target is not None:
                        threshold = -planner.score_target if metric.startswith("neg_") else planner.score_target
                        if any(e["status"] == "ok" and e["meets_goals"] and e["score"] >= threshold
                               for e in experiments):
                            stop_reason = "goal_reached"
                            break
                    if len(experiments) - first >= len(planner.candidates):
                        stop_reason = "queue_complete"
                        break
                    if experiments and (out_dir / ".stop").exists():
                        stop_reason = "stopped_by_user"
                        break
                    if (out_dir / ".pause").exists():
                        (out_dir / ".pause").unlink()
                        paused = progress()
                        paused["paused"] = True
                        write_json(state, paused)
                        return paused
                    if budget.exhausted():
                        stop_reason = budget.exhausted()
                        break
                    start = len(experiments)
                    batch = [attempt(item.plan, "baseline" if i == 0 else "manual", index=i, pool=pool)
                             for i, item in enumerate(planner.candidates[start-first:start-first+planner.workers], start)]
                    results = [job if isinstance(job, dict) else job.result() for job in batch]
                    experiments.extend(results)
                    budget.experiments += sum(r["status"] != "rejected" for r in results)
                    progress()
                    for record in results:
                        emit({"event": "experiment", "record": record, "budget": {
                            "elapsed_s": round(budget.elapsed, 2), "experiments": budget.experiments, "tokens": 0}})

        # 2. Baseline, before anything clever
        if not manual and not experiments and saved.get("status") != "finalizing":
            baseline = attempt(baseline_plan(prof), "baseline")
            budget.experiments += 1
            if baseline["status"] == "ok":
                best = baseline["score"]
            record_and_emit(baseline)

        # 3. Iterate
        while not manual and saved.get("status") != "finalizing":
            if rejections_in_a_row >= MAX_CONSECUTIVE_REJECTIONS:
                stop_reason = "consecutive_rejections"
                break
            reason = budget.exhausted()
            if reason:
                stop_reason = reason
                break
            if getattr(planner, "patient", True) and since_improvement >= cfg.patience:
                stop_reason = "no_improvement"
                break

            # The planner sees rejections and fit failures too, or it repeats them.
            emit({"event": "status", "text": "Waiting for the planner"})
            try:
                plan = planner.propose(prof, experiments)
            except Exception as exc:  # never lose a run to a planner outage
                stop_reason = f"planner_error: {type(exc).__name__}: {exc}"
                break
            finally:
                budget.tokens = getattr(planner, "tokens", budget.tokens)

            progress()
            if plan is None:
                stop_reason = "planner_exhausted"
                break

            record = attempt(plan, "iterate")
            if sweep:
                planner.finish(record)
            if record["status"] != "rejected":
                budget.experiments += 1
            if record["status"] == "rejected":
                rejections_in_a_row += 1
                record_and_emit(record)
                if rejections_in_a_row >= MAX_CONSECUTIVE_REJECTIONS:
                    stop_reason = "consecutive_rejections"
                    break
                continue

            rejections_in_a_row = 0
            if record["status"] == "ok" and record["score"] > best:
                best, since_improvement = record["score"], 0
            else:
                since_improvement += 1
            record_and_emit(record)
    except KeyboardInterrupt:
        # Ctrl-C, or Stop in the GUI. The experiment in flight is lost; the ones
        # already measured are packaged as usual.
        stop_reason = "stopped_by_user"

    if manual:
        (out_dir / ".stop").unlink(missing_ok=True)
        (out_dir / ".pause").unlink(missing_ok=True)

    if more and len(experiments) == first:   # nothing to add, so the finished run stands
        done = json.loads((out_dir / "run.json").read_text())
        if first == previous["experiments"]:
            (out_dir / ROUND).unlink()
        if stop_reason != "stopped_by_user":
            why = {"goal_reached": "a model in this run already meets the score target",
                   "planner_exhausted": "the planner had nothing new to try",
                   "consecutive_rejections": "the gate rejected three plans in a row"}.get(stop_reason, stop_reason)
            raise RuntimeError(f"No models were added: {why}.")
        return done

    # 3b. Average the leaders. The planner has no say here: saved validation
    # predictions decide whether an ensemble is worth measuring at all.
    if (cfg.ensemble and not manual and not combined and stop_reason != "stopped_by_user"
            and saved.get("status") != "finalizing"):
        try:
            emit({"event": "status", "text": "Checking whether an ensemble of the leaders scores better"})
            plan, combined = ensemble.propose(experiments, out_dir, metric, prof, cfg.seed)
            needed = plan and cfg.folds * sum(e["fit_time_s"] for e in experiments
                                              if e["id"] in {m["id"] for m in combined["members"]})
            if plan and needed > budget.budget_s - budget.elapsed:
                # ponytail: the members are refitted to measure it. Their saved predictions
                # could answer for free if this pass ever costs more than it is worth.
                combined |= {"status": "skipped", "reason": f"Measuring it needs about {needed:.0f} s "
                                                             "and the time limit leaves less than that."}
            elif plan:
                record = attempt(plan, "ensemble")
                record["members"] = combined["members"]
                if not more or record["status"] != "rejected":   # the run may hold this very mix already
                    record_and_emit(record)
        except KeyboardInterrupt:
            stop_reason = "stopped_by_user"
            combined = {"status": "skipped", "reason": "Stopped before an ensemble was measured."}

    # 4. Stop and package
    emit({"event": "status", "text": "Refitting the winner" if replay else "Refitting the winner and scoring the holdout"})
    leaderboard = _leaderboard(experiments, metric)
    # The note explains the winning mix, or why there is none. An earlier mix that still wins keeps its own.
    if previous.get("ensemble") and (not combined or leaderboard[0]["stage"] == "ensemble" and leaderboard[0]["id"] <= first):
        combined = previous["ensemble"]
    run_record = progress("finalizing")
    run_record["stop_reason"] = saved.get("stop_reason", stop_reason)
    if saved.get("holdout"):
        run_record["holdout"] = saved["holdout"]
    write_json(state, run_record)

    if not leaderboard:
        run_record["winner"] = None
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "run.json", run_record)
        raise RuntimeError(f"no candidate produced a valid score (stop reason: {stop_reason}); see {out_dir}/run.json")

    winner = leaderboard[0]
    winning = next(e for e in experiments if e["id"] == winner["id"])
    winning_plan = ExperimentPlan(**winning["plan"])
    custom = None
    if winning.get("component"):
        from .developer import component_source   # developer imports this module
        custom = Component(**component_source(run_record, winning["component"]["version"]))
    pipe, _ = construct(winning_plan, custom)

    run_record["winner"] = winner
    if winning.get("oof") and len(prof.get("classes") or []) == 2:
        # A good ranking can still miss most of the outcome at the usual cut-off, so the result says so.
        saved_rows = pd.read_parquet(out_dir / f"oof-{winner['id']}.parquet")
        k = tools.caught(prof)
        name = tools.outcomes(prof)[1 if k is None else k]
        meant = saved_rows.actual.astype(str) == name
        said = saved_rows.pred.astype(str) == name
        run_record["caught"] = {"outcome": name, "found": int((meant & said).sum()), "rows": int(meant.sum()),
                                "alarms": int((said & ~meant).sum())}
    # Columns the winner dropped were never seen by the model; reporting an importance
    # for them is noise that reads like a finding.
    used = [c for c in X.columns if c not in set(winning_plan.drop_columns)]
    run_record["importances"] = tools.explain(pipe, X, y, prof["task"], scoring, seed=cfg.seed,
                                              groups=groups, ordered=ordered)
    run_record["importances"] = [r for r in run_record["importances"] if r["column"] in used]

    if texts := text_inputs(prof, winning_plan):
        run_record["words"] = tools.telling_words(X, y, prof, texts)

    run_record["partitions"] = partitions
    if replay:
        run_record["replay"] = reproduce.compare(replay, run_record, recipe["environment"])
    spread = tools.run_range(out_dir, run_record, {"task": prof["task"]})
    if previous.get("holdout") and winner["id"] == previous["winner"]["id"]:
        run_record["holdout"] = previous["holdout"]   # the same model; its one score stands
    if not replay and hold is not None and "holdout" not in run_record:
        raw = tools.score_holdout(pipe, X, y, hold, cfg.target, scoring, cfg.seed, spread)
        run_record["holdout"] = {"rows": len(hold), "score": round(_display(raw["score"], metric), 6),
                                 "interval": _span(raw["interval"], metric),
                                 **({"covered": raw["covered"]} if "covered" in raw else {}),
                                 # Each further winner scored on these rows makes picking by that score less fair.
                                 **({"uses": previous["holdout"].get("uses", 1) + 1} if previous.get("holdout") else {})}
        write_json(state, run_record)

    # The holdout has done its one job; the packaged model learns from every row.
    fitted = tools.train(pipe, full.drop(columns=[cfg.target]), full[cfg.target])
    schema = tools.make_schema(full, prof, metric)
    schema["model"] = "custom" if custom else winning_plan.model
    if winning_plan.packages():
        schema["packages"] = winning_plan.packages()
    if spread:
        schema["range"] = run_record["range"] = spread
    # What the winner computes itself, whether the run or its own plan asked for it.
    added = [f.step() for p in (winning_plan, *(m.plan for m in winning_plan.members)) for f in p.features]
    if added:
        schema["features"] = {**(cfg.features or {"name": "Planner"}),
                              "steps": [*(cfg.features or {}).get("steps", []), *added]}
    if cfg.features:
        schema.setdefault("features", cfg.features)
        try:
            if not winning_plan.members:   # each model in an ensemble selects its own
                run_record["selected_features"] = list(map(str, fitted[:-1].get_feature_names_out()))
        except (AttributeError, ValueError):
            pass  # a component need not name its outputs
        if "clock" in prof:
            name = prof["clock"]
            s = full[name]
            clock = dict(name=name, used=True, nullable=False, dtype="categorical", categories=None)
            if pd.api.types.is_numeric_dtype(s):
                clock.update(dtype="numeric", min=float(s.min()), max=float(s.max()))
            else:
                clock["example"] = str(s.iloc[-1])
            schema["columns"].append(clock)
    schema["split_columns"] = split_cols      # accepted but ignored at predict time
    run_record["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if more:
        run_record["rounds"] = [*extra["rounds"][:-1], _outcome(run_record, extra["rounds"][-1])]
        for key in ("recipe", "previous"):
            run_record.pop(key)
    # A round packages to one side, so the finished model is whole until the new one is.
    staged = out_dir / ".next" if more else out_dir
    run_record["artifacts"] = tools.package(fitted, schema, run_record, leaderboard, staged, by_value=bool(custom))
    run_record["package_bytes"] = (staged / "predictor.joblib").stat().st_size
    (staged / "report.md").write_text(_report(run_record, leaderboard))
    (staged / "report.html").write_text(report.html(run_record, out_dir))
    run_record["artifacts"] = {name: str(out_dir / name) for name in (*run_record["artifacts"], "report.md", "report.html")}
    env = recipe["environment"]
    if more:
        # The recipe keeps the settings the run began with, and the versions that measured its winner.
        if winner["id"] <= previous["experiments"]:
            env = previous["environment"]
        write_json(staged / "recipe.json", {**json.loads((out_dir / "recipe.json").read_text()), "environment": env})
        (staged / "run.json").unlink()
        for file in staged.iterdir():
            os.replace(file, out_dir / file.name)
        staged.rmdir()
    run_record["out_dir"] = str(out_dir)
    run_record["status"] = "completed"
    run_record["evidence"] = reproduce.seal(out_dir, run_record, env)
    run_record.pop("checkpoint", None)
    write_json(out_dir / "run.json", run_record)
    if more:
        (out_dir / ROUND).unlink()
    return run_record


def _cv_name(cfg: RunConfig, task: str) -> str:
    strat = "Stratified" if task == "classification" else ""
    if cfg.time_col:
        return f"TimeSeriesSplit on {cfg.time_col}"
    if cfg.group_col:
        return f"{strat}GroupKFold by {cfg.group_col}"
    return f"{strat}KFold"


def _display(score: float, metric: str) -> float:
    """sklearn scorers are always higher-is-better, so error metrics arrive negated.
    Undo that for human-facing output only; ranking always uses the raw score."""
    return -score if metric.startswith("neg_") else score


def _span(interval, metric: str):
    """A raw bootstrap interval in display units, low end first."""
    return interval and sorted(round(_display(v, metric), 6) for v in interval)


def _leaderboard(experiments: list[dict], metric: str) -> list[dict]:
    scored = [e for e in experiments if e["status"] == "ok"]
    # Deterministic tie-breakers: better score, then faster, then simpler, then plan hash.
    scored.sort(key=lambda e: (not e.get("meets_goals", True), -e["score"], e["fit_time_s"], e["n_features_out"], e["plan_hash"]))
    return [
        {
            "rank": i + 1,
            "id": e["id"],
            "stage": e["stage"],
            "model": e["label"],
            "metric": metric.removeprefix("neg_"),
            "score": round(_display(e["score"], metric), 6),
            "score_std": round(e["score_std"], 6),
            # Two plain columns so the CSV stays flat.
            **dict(zip(("ci_low", "ci_high"), _span(e.get("interval"), metric) or (None, None))),
            "fit_time_s": e["fit_time_s"],
            "predict_ms_per_1k_rows": e["predict_ms_per_1k_rows"],
            "n_features_out": e["n_features_out"],
            "fold_bytes": e.get("fold_bytes"),
            "meets_goals": e.get("meets_goals", True),
            "plan_hash": e["plan_hash"],
        }
        for i, e in enumerate(scored)
    ]


def _noise_note(leaderboard: list[dict]) -> str:
    """Describe fold spread without implying a significance test or an exact tie."""
    if len(leaderboard) < 2:
        return "Only one candidate was scored."
    winner = leaderboard[0]
    # Display scores flip sign for error metrics, so the gap is measured without direction.
    tied = [r for r in leaderboard[1:] if abs(winner["score"] - r["score"]) <= winner["score_std"]]
    if not tied:
        return "The runner-up is more than one fold-standard-deviation behind."
    return (
        f"{len(tied)} other candidate(s) score within one fold-standard-deviation of this: "
        + ", ".join(f"`{r['model']}`" for r in tied)
        + ". Small differences may reflect variation between folds."
    )


def _between(interval) -> str:
    return f", 95% bootstrap interval {interval[0]:.4g} to {interval[1]:.4g}" if interval else ""


def _ensemble_note(run_record: dict) -> list[str]:
    """What the ensemble step found, whether or not it changed the winner."""
    note = run_record.get("ensemble")
    if not note:
        return []
    if note["status"] == "skipped":
        return [f"No ensemble of the leaders was measured. {note['reason']}", ""]
    mix = ", ".join(f"{m['weight']:.2g} × `{m['label']}`" for m in note["members"])
    scores = (f"Weights learned on the other folds scored {note['cross_fitted']:.4f} on the folds they never saw, "
              f"against {note['best_single']:.4f} for the best single model.")
    if run_record["winner"]["stage"] == "ensemble":
        return [f"The winner averages {len(note['members'])} measured candidates: {mix}. {scores}", ""]
    if note["status"] == "measured":
        return ["An ensemble of the leaders was measured and did not win.", ""]
    return [f"An ensemble of the leaders was checked and not measured. {scores}", ""]


def _holdout_note(run_record: dict) -> list[str]:
    h = run_record.get("holdout")
    if run_record.get("replay"):
        return [f"Offline replay — {run_record['replay']['status']}. No holdout score was computed.", ""]
    if not h:
        return []
    scored = "scored once" if h.get("uses", 1) == 1 else f"scored for {h['uses']} winners as models were added"
    return [f"Holdout ({h['rows']} rows, never seen by the search, {scored}): "
            f"**{h['score']:.6g}**{_between(h.get('interval'))}.", ""]


def _range_note(run_record: dict) -> list[str]:
    r = run_record.get("range")
    if not r:
        return []
    held = (run_record.get("holdout") or {}).get("covered")
    return [f"{r['level']:.0%} of validation rows landed between {r['low']:+.4g} and {r['high']:+.4g} of their prediction. "
            "Each prediction carries the range of rows predicted about the same."
            + (f" On the holdout it held {held:.0%} of the rows." if held is not None else ""), ""]


def _earlier_note(run_record: dict) -> list[str]:
    plans = (run_record["profile"].get("earlier") or {}).get("plans", [])
    if not plans:
        return []
    names = ", ".join(f"`{n}`" for n in dict.fromkeys(p["run"] for p in plans))
    return [f"- The search started from the best plans of {names}."
            + ("" if all(p["clean"] for p in plans) else
               " Those runs drew a different holdout, so some of today's holdout rows helped choose the "
               "starting plans. The holdout score leans slightly optimistic.")]


def _report(run_record: dict, leaderboard: list[dict]) -> str:
    prof = run_record["profile"]
    winner = run_record["winner"]
    rejected = [e for e in run_record["experiments"] if e["status"] == "rejected"]
    errored = [e for e in run_record["experiments"] if e["status"] == "error"]

    lines = [
        f"# MLAgent run report",
        "",
        f"- Target: `{prof['target']}` ({prof['task']})",
        f"- Data: {prof['n_rows']} rows x {prof['n_features']} features"
        + (f", after leaving out {prof['blank_targets']} without a target value" if prof.get("blank_targets") else ""),
        f"- Metric: `{run_record['config']['metric']}`",
        *([f"- Outcome to catch: `{prof['positive']}`"] if prof.get("positive") else []),
        f"- Validation: {run_record['validation_protocol']['folds']}-fold "
        f"{run_record['validation_protocol']['cv']}, seed {run_record['validation_protocol']['seed']}",
        f"- Planner: {run_record['planner']}"
        + (f" ({run_record['planner_tokens']} tokens over "
           f"{len(run_record['planner_calls'])} calls)" if run_record["planner_tokens"] else ""),
        f"- Stopped because: {run_record['stop_reason']} after {run_record['elapsed_s']}s",
        "",
        "## Winner",
        "",
        f"`{winner['model']}` scoring **{winner['score']:.6g}** (std {winner['score_std']:.4g}"
        f"{_between(winner['ci_low'] is not None and (winner['ci_low'], winner['ci_high']))}), "
        f"fit {winner['fit_time_s']}s, {winner['predict_ms_per_1k_rows']}ms per 1k rows.",
        "",
        run_record.get("selection") or _noise_note(leaderboard),
        f"Packaged predictor: {run_record['package_bytes']:,} bytes.",
        "",
        *_ensemble_note(run_record),
        *([f"CV target: {run_record['queue']['score_target']} (checked after each batch).", ""]
          if run_record.get("queue", {}).get("score_target") is not None else []),
        *_holdout_note(run_record),
        *_range_note(run_record),
        "## Leaderboard",
        "",
        "| rank | model | score | std | fit s | ms/1k | features |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines += [
        f"| {r['rank']} | {r['model']} | {r['score']:.6g} | {r['score_std']:.4g} | "
        f"{r['fit_time_s']} | {r['predict_ms_per_1k_rows']} | {r['n_features_out']} |"
        for r in leaderboard
    ]

    lines += ["", "## Columns excluded before training", ""]
    if prof["excluded"]:
        for c in prof["excluded"]:
            lines.append(f"- `{c}` — {tools.why_excluded(prof, c)}")
    else:
        lines.append("- none")
    if prof.get("allowed"):
        lines += ["", "## Flagged columns the user allowed", ""]
        lines += [f"- `{c}`" for c in prof["allowed"]]

    lines += ["", "## Top feature importances", ""]
    lines += [f"- `{r['column']}` — {r['importance']:.6g} (±{r['std']:.3g})"
              for r in run_record.get("importances", [])]
    for column, sides in run_record.get("words", {}).items():
        lines += ["", f"## Words in `{column}`", "",
                  "From a linear model of its own, so they describe the data rather than the winner.", ""]
        lines += [f"- {side}: {', '.join(words)}" for side, words in sides]

    lines += ["", "## Limitations", "",
              "- Leaderboard scores are cross-validated on the development rows. "
              + ("The holdout score above is the unbiased estimate; the winner's CV score is "
                 "optimistic because it was the best of several tries."
                 if "holdout" in run_record else "This replay only evaluates development folds."
                 if "replay" in run_record else "There is no untouched holdout set (--holdout 0)."),
              "- Bootstrap intervals resample rows of the validation predictions. They leave out the "
              "variation from refitting, and are too narrow for grouped or time-ordered rows.",
              *(["- The ensemble's weights were chosen on the validation rows that also score it, so its "
                 "leaderboard score leans optimistic. The cross-fitted score in the Winner section does not."]
                if winner["stage"] == "ensemble" else []),
              *_earlier_note(run_record),
              "- Feature importance is permutation-based on a single 25% split and is unstable for correlated columns.",
              "- Leakage detection is a single-column screen; it cannot see leaks that require two columns together.",
              f"- Only {len(leaderboard)} candidate(s) produced a valid score out of "
              f"{len(run_record['experiments'])} attempted.",
              ]
    pruned = [e for e in run_record["experiments"] if e["status"] == "pruned"]
    if pruned:
        lines.append(f"- {len(pruned)} candidate(s) were stopped early. Partial scores are excluded from ranking.")
    if rejected:
        lines.append(f"- {len(rejected)} plan(s) rejected by the policy gate: "
                     + "; ".join(r["rejection_reasons"][0] for r in rejected))
    if errored:
        lines.append(f"- {len(errored)} candidate(s) failed to fit: "
                     + "; ".join(e["error"] for e in errored))
    lines += ["", "Deployment is a human decision. Nothing here approves this model for production.", ""]
    return "\n".join(lines)
