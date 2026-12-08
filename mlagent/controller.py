"""The run loop. Owns stage, budget, stop conditions and — critically — the winner.

The planner proposes. This module measures and decides. There is no channel by
which a proposal can mark itself valid or declare itself the winner.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import policy, tools
from .planner import ExperimentPlan, baseline_plan

MAX_CONSECUTIVE_REJECTIONS = 3


@dataclass
class RunConfig:
    target: str
    metric: str | None = None          # None resolves from the task at profile time
    budget_s: float = 300.0
    max_experiments: int = 8
    max_tokens: int = 200_000    # planner token cap; only the LLM planner spends these
    patience: int = 3                  # consecutive non-improvements before stopping
    folds: int = 5
    seed: int = 0
    holdout: float = 0.2               # fraction set aside before profiling; 0 disables
    allow: tuple[str, ...] = ()        # columns the user explicitly permits despite the gate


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


def run(df: pd.DataFrame, cfg: RunConfig, planner, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # 0. Set the holdout aside before anything looks at the data
    full = df
    df, hold = tools.split_holdout(full, cfg.target, cfg.holdout, seed=cfg.seed)

    # 1. Understand
    prof = tools.profile(df, cfg.target, seed=cfg.seed)
    y = df[cfg.target]
    X = df.drop(columns=[cfg.target])
    metric = cfg.metric or tools.default_metric(prof["task"], y)
    prof["metric"] = metric      # the planner is told what it is being judged on

    uses_tokens = hasattr(planner, "tokens")
    budget = Budget(cfg.budget_s, cfg.max_experiments, cfg.max_tokens if uses_tokens else 0)
    experiments: list[dict] = []
    best = float("-inf")
    since_improvement = 0
    rejections_in_a_row = 0
    stop_reason = "max_experiments"

    fingerprints: dict[str, int] = {}

    def attempt(plan: ExperimentPlan, stage: str) -> dict:
        record = {
            "id": len(experiments) + 1,
            "stage": stage,
            "model": plan.model,
            "label": plan.label(),
            "plan_hash": plan.hash(),
            "plan": plan.model_dump(),
        }
        reasons = policy.check(plan, prof, cfg.allow)
        if reasons:
            record |= {"status": "rejected", "rejection_reasons": reasons}
            return record
        try:
            pipe = tools.build(plan, prof, seed=cfg.seed)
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

        try:
            record |= tools.evaluate(pipe, X, y, prof["task"], metric, seed=cfg.seed, folds=cfg.folds)
            record["status"] = "ok"
        except Exception as exc:  # a candidate that blows up is evidence, not a crash
            record |= {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        return record

    # 2. Baseline, before anything clever
    baseline = attempt(baseline_plan(prof), "baseline")
    experiments.append(baseline)
    budget.experiments += 1
    if baseline["status"] == "ok":
        best = baseline["score"]

    # 3. Iterate
    while True:
        reason = budget.exhausted()
        if reason:
            stop_reason = reason
            break
        if since_improvement >= cfg.patience:
            stop_reason = "no_improvement"
            break

        # The planner sees rejections and fit failures too, or it repeats them.
        try:
            plan = planner.propose(prof, experiments)
        except Exception as exc:  # never lose a run to a planner outage
            stop_reason = f"planner_error: {type(exc).__name__}: {exc}"
            break
        finally:
            budget.tokens = getattr(planner, "tokens", 0)

        if plan is None:
            stop_reason = "planner_exhausted"
            break

        record = attempt(plan, "iterate")
        experiments.append(record)

        if record["status"] == "rejected":
            rejections_in_a_row += 1
            if rejections_in_a_row >= MAX_CONSECUTIVE_REJECTIONS:
                stop_reason = "consecutive_rejections"
                break
            continue

        rejections_in_a_row = 0
        budget.experiments += 1
        if record["status"] == "ok" and record["score"] > best:
            best, since_improvement = record["score"], 0
        else:
            since_improvement += 1

    # 4. Stop and package
    leaderboard = _leaderboard(experiments, metric)
    run_record = {
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {**cfg.__dict__, "metric": metric, "allow": list(cfg.allow)},
        "planner": getattr(planner, "name", type(planner).__name__),
        "profile": prof,
        "validation_protocol": {
            "cv": f"{'Stratified' if prof['task'] == 'classification' else ''}KFold",
            "folds": cfg.folds,
            "shuffle": True,
            "seed": cfg.seed,
            "metric": metric,
            "higher_is_better": True,
            "holdout_rows": 0 if hold is None else len(hold),
        },
        "experiments": experiments,
        "stop_reason": stop_reason,
        "elapsed_s": round(budget.elapsed, 2),
        "planner_tokens": budget.tokens,
        "planner_calls": getattr(planner, "calls", []),
    }

    if not leaderboard:
        run_record["winner"] = None
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run.json").write_text(json.dumps(run_record, indent=2, default=tools._jsonable))
        raise RuntimeError(f"no candidate produced a valid score (stop reason: {stop_reason}); see {out_dir}/run.json")

    winner = leaderboard[0]
    winning_plan = ExperimentPlan(**next(e["plan"] for e in experiments if e["id"] == winner["id"]))
    pipe = tools.build(winning_plan, prof, seed=cfg.seed)

    run_record["winner"] = winner
    # Columns the winner dropped were never seen by the model; reporting an importance
    # for them is noise that reads like a finding.
    used = [c for c in X.columns if c not in set(winning_plan.drop_columns)]
    run_record["importances"] = tools.explain(pipe, X, y, prof["task"], metric, seed=cfg.seed)
    run_record["importances"] = [r for r in run_record["importances"] if r["column"] in used]

    if hold is not None:
        raw = tools.score_holdout(pipe, X, y, hold, cfg.target, metric)
        run_record["holdout"] = {"rows": len(hold), "score": round(_display(raw, metric), 6)}

    # The holdout has done its one job; the packaged model learns from every row.
    fitted = tools.train(pipe, full.drop(columns=[cfg.target]), full[cfg.target])
    schema = tools.make_schema(full, prof, metric)
    run_record["artifacts"] = tools.package(fitted, schema, run_record, leaderboard, out_dir)
    (out_dir / "report.md").write_text(_report(run_record, leaderboard))
    run_record["artifacts"]["report.md"] = str(out_dir / "report.md")
    run_record["out_dir"] = str(out_dir)
    return run_record


def _display(score: float, metric: str) -> float:
    """sklearn scorers are always higher-is-better, so error metrics arrive negated.
    Undo that for human-facing output only; ranking always uses the raw score."""
    return -score if metric.startswith("neg_") else score


def _leaderboard(experiments: list[dict], metric: str) -> list[dict]:
    scored = [e for e in experiments if e["status"] == "ok"]
    # Deterministic tie-breakers: better score, then faster, then simpler, then plan hash.
    scored.sort(key=lambda e: (-e["score"], e["fit_time_s"], e["n_features_out"], e["plan_hash"]))
    return [
        {
            "rank": i + 1,
            "id": e["id"],
            "stage": e["stage"],
            "model": e["label"],
            "metric": metric.removeprefix("neg_"),
            "score": round(_display(e["score"], metric), 6),
            "score_std": round(e["score_std"], 6),
            "fit_time_s": e["fit_time_s"],
            "predict_ms_per_1k_rows": e["predict_ms_per_1k_rows"],
            "n_features_out": e["n_features_out"],
            "plan_hash": e["plan_hash"],
        }
        for i, e in enumerate(scored)
    ]


def _noise_note(leaderboard: list[dict]) -> str:
    """Say plainly when the ranking is not evidence of anything.

    The tie-breakers always produce an order; they cannot make a gap larger than
    the fold-to-fold spread mean something.
    """
    winner = leaderboard[0]
    tied = [r for r in leaderboard[1:] if winner["score"] - r["score"] <= winner["score_std"]]
    if not tied:
        return "The runner-up is more than one fold-standard-deviation behind."
    return (
        f"{len(tied)} other candidate(s) score within one fold-standard-deviation of this: "
        + ", ".join(f"`{r['model']}`" for r in tied)
        + ". The ranking among them reflects the tie-breakers, not a measured difference."
    )


def _holdout_note(run_record: dict) -> list[str]:
    h = run_record.get("holdout")
    if not h:
        return []
    return [f"Holdout ({h['rows']} rows, never seen by the search, scored once): "
            f"**{h['score']:.6g}**.", ""]


def _report(run_record: dict, leaderboard: list[dict]) -> str:
    prof = run_record["profile"]
    winner = run_record["winner"]
    rejected = [e for e in run_record["experiments"] if e["status"] == "rejected"]
    errored = [e for e in run_record["experiments"] if e["status"] == "error"]

    lines = [
        f"# MLAgent run report",
        "",
        f"- Target: `{prof['target']}` ({prof['task']})",
        f"- Data: {prof['n_rows']} rows x {prof['n_features']} features",
        f"- Metric: `{run_record['config']['metric']}`",
        f"- Validation: {run_record['validation_protocol']['folds']}-fold "
        f"{run_record['validation_protocol']['cv']}, seed {run_record['validation_protocol']['seed']}",
        f"- Planner: {run_record['planner']}"
        + (f" ({run_record['planner_tokens']} tokens over "
           f"{len(run_record['planner_calls'])} calls)" if run_record["planner_tokens"] else ""),
        f"- Stopped because: {run_record['stop_reason']} after {run_record['elapsed_s']}s",
        "",
        "## Winner",
        "",
        f"`{winner['model']}` scoring **{winner['score']:.6g}** (std {winner['score_std']:.4g}), "
        f"fit {winner['fit_time_s']}s, {winner['predict_ms_per_1k_rows']}ms per 1k rows.",
        "",
        _noise_note(leaderboard),
        "",
        *_holdout_note(run_record),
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
            why = (
                f"leakage candidate, single-column score {prof['leakage_candidates'][c]}"
                if c in prof["leakage_candidates"]
                else "one distinct value per row" if c in prof["identifiers"]
                else "constant"
            )
            lines.append(f"- `{c}` — {why}")
    else:
        lines.append("- none")

    lines += ["", "## Top feature importances", ""]
    lines += [f"- `{r['column']}` — {r['importance']:.6g} (±{r['std']:.3g})"
              for r in run_record.get("importances", [])]

    lines += ["", "## Limitations", "",
              "- Leaderboard scores are cross-validated on the development rows. "
              + ("The holdout score above is the unbiased estimate; the winner's CV score is "
                 "optimistic because it was the best of several tries."
                 if "holdout" in run_record else "There is no untouched holdout set (--holdout 0)."),
              "- Feature importance is permutation-based on a single 25% split and is unstable for correlated columns.",
              "- Leakage detection is a single-column screen; it cannot see leaks that require two columns together.",
              f"- Only {len(leaderboard)} candidate(s) produced a valid score out of "
              f"{len(run_record['experiments'])} attempted.",
              ]
    if rejected:
        lines.append(f"- {len(rejected)} plan(s) rejected by the policy gate: "
                     + "; ".join(r["rejection_reasons"][0] for r in rejected))
    if errored:
        lines.append(f"- {len(errored)} candidate(s) failed to fit: "
                     + "; ".join(e["error"] for e in errored))
    lines += ["", "Deployment is a human decision. Nothing here approves this model for production.", ""]
    return "\n".join(lines)
