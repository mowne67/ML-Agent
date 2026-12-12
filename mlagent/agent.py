"""Plan against saved development evidence. No fitting or source-data access here."""
import argparse
import json
from pathlib import Path
import sys

from . import policy, tools
from .cli import load_env, make_planner
from .planner import ExperimentPlan, _sequence


def compatible(parent, record):
    keys = ("target", "metric", "seed", "folds", "group_col", "time_col", "holdout")
    return (record.get("status") == "completed" and parent["dataset_id"] == record.get("dataset_id")
            and parent["config"].get("features") == record["config"].get("features")
            and (not parent.get("partitions") or not record.get("partitions")
                 or parent["partitions"]["validation"] == record["partitions"]["validation"])
            and all(parent["config"].get(k) == record["config"].get(k) for k in keys))


def offline(profile, winner, focus):
    """Try the untested families first, then variations around the incumbent."""
    drop = sorted(profile["excluded"])
    alternatives = _sequence(profile)
    alternatives.extend([
        ExperimentPlan(model="hist_gbdt", hyperparams={"max_depth": 3, "max_iter": 80},
                       drop_columns=drop, rationale="Test a small tree ensemble to reduce inference work."),
        ExperimentPlan(model="rf", hyperparams={"n_estimators": 80, "min_samples_leaf": 4},
                       drop_columns=drop, rationale="Limit small leaves to reduce sensitivity to noise."),
        ExperimentPlan(model="ridge", hyperparams={"alpha": 10}, scale="standard", drop_columns=drop,
                       rationale="Test stronger regularization on standardized features."),
    ])
    if focus == "speed":
        alternatives.sort(key=lambda p: p.model not in ("ridge", "logreg", "linear_svc"))
    elif focus == "refine":
        for name, values in {"hist_gbdt": [3, 6, 9], "rf": [5, 10, 15],
                             "xgboost": [3, 6, 9], "catboost": [3, 6, 9], "lightgbm": [3, 6, 9], "ridge": [.1, 5, 20],
                             "logreg": [.1, .5, 2], "linear_svc": [.1, 1, 2]}.items():
            if winner.model == name:
                key = "max_depth" if name in ("hist_gbdt", "rf", "xgboost", "lightgbm", "catboost") else "alpha" if name == "ridge" else "C"
                variants = [winner.model_copy(update={
                    "hyperparams": {**winner.hyperparams, key: value},
                    "rationale": f"Isolate the effect of {key}={value} on the current winner."
                }) for value in values]
                alternatives = variants + alternatives
    return iter(alternatives)


def propose(records, spec, planner=None):
    parent = records[0]
    profile = parent["profile"]
    cfg = parent["config"]
    history = [e for r in records if compatible(parent, r) for e in r["experiments"]]
    winning = next(e for e in parent["experiments"] if e["id"] == parent["winner"]["id"])
    baseline = ExperimentPlan.model_validate(winning["plan"])
    def fingerprint(plan):
        return str(tools.build(plan, profile, seed=cfg["seed"]).get_params(deep=True))
    seen = set()
    for entry in history:
        if entry["status"] == "ok":
            seen.add(fingerprint(ExperimentPlan.model_validate(entry["plan"])))
    declined = {fingerprint(ExperimentPlan.model_validate(p))
                for p in spec.get("declined", [])}
    local = offline(profile, baseline, spec["focus"])
    plans, skipped = [], []
    brief = {k: spec[k] for k in ("objective", "memory", "focus", "score_target", "decisions")}
    brief["reference"] = {"plan": baseline.model_dump(), "display_score": parent["winner"]["score"]}
    brief["score_target_units"] = "positive error, lower is better" if cfg["metric"].startswith("neg_") else "higher is better"
    # Keep the parent visible when several earlier runs are available.
    recent = [*history[len(parent["experiments"]):][:50], *parent["experiments"][-50:]]
    for _ in range(spec["limit"] if planner else 30):
        if len(plans) >= spec["limit"]:
            break
        brief["pending_plans"] = list(plans)
        plan = planner.propose({**profile, "agent_brief": brief}, recent) if planner else next(local, None)
        if plan is None:
            break
        reasons = policy.check(plan, profile, tuple(cfg.get("allow", [])))
        if not reasons and not set(profile["excluded"]).issubset(plan.drop_columns):
            reasons.append("Parent exclusions must be retained.")
        if not reasons:
            key = fingerprint(plan)
            if key in declined:
                reasons.append("Previously declined for this reference run.")
            elif key in seen:
                reasons.append("Already measured or proposed on this split.")
        if reasons:
            skipped.append(f"{plan.label()} · {reasons[0]}")
            recent.append(dict(status="rejected", plan=plan.model_dump(), rejection_reasons=reasons))
            continue
        seen.add(key)
        plans.append(plan.model_dump())
    if not plans:
        raise ValueError("No new valid candidates. Try a different strategy or planner. " + " ".join(skipped[:2]))
    return dict(plans=plans, skipped=skipped, baseline=baseline.model_dump(), baseline_id=winning["id"],
                metric=cfg["metric"], target=cfg["target"], cv=parent["winner"]["score"],
                folds=cfg["folds"], excluded=profile["excluded"], dataset_id=parent["dataset_id"],
                measured=sum(e["status"] == "ok" for e in history),
                failed=sum(e["status"] != "ok" for e in history))


def main():
    data = json.load(sys.stdin)
    spec = data["spec"]
    records = [json.loads(Path(data["files"][0]).read_text())]
    for path in data["files"][1:]:
        try:
            history = json.loads(Path(path).read_text())
            if compatible(records[0], history):
                records.append(history)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # Older or unavailable sibling runs cannot supply evidence.
    planner = None
    if spec["provider"] != "offline":
        load_env()
        planner = make_planner(argparse.Namespace(planner=spec["provider"], model=None, reasoning=None))
    print(json.dumps(propose(records, spec, planner), allow_nan=False))


if __name__ == "__main__":
    main()
