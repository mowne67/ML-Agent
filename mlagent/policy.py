"""The gate. Deterministic rejection of plans that would produce invalid evidence.

This is the safety boundary, so it is the one place in the codebase that does not
get to be lazy. A plan that fails any rule here never reaches the worker.
"""

from __future__ import annotations

from .planner import HYPERPARAM_BOUNDS, ExperimentPlan

# One-hot on a very high cardinality column is an out-of-memory bug, not a modelling
# choice. Ordinal encoding or dropping the column are both fine.
MAX_ONEHOT_CARDINALITY = 1000


def check(plan: ExperimentPlan, prof: dict, allow: tuple[str, ...] = ()) -> list[str]:
    """Return a list of rejection reasons. Empty list means the plan may run."""
    reasons: list[str] = []
    cols: dict[str, dict] = prof["columns"]
    dropped = set(plan.drop_columns)
    allowed = set(allow)

    unknown = sorted(dropped - set(cols))
    if unknown:
        reasons.append(f"drop_columns names columns not in the profiled schema: {unknown}")

    if prof["target"] in cols:
        reasons.append(f"target column {prof['target']!r} must not appear as a feature")

    kept_leaks = sorted(set(prof["leakage_candidates"]) - dropped - allowed)
    if kept_leaks:
        reasons.append(
            f"leakage candidates kept as features: {kept_leaks} "
            f"(they predict the target almost perfectly on their own; pass --allow to override)"
        )

    kept_ids = sorted(set(prof["identifiers"]) - dropped - allowed)
    if kept_ids:
        reasons.append(f"identifier-like columns kept as features (one value per row): {kept_ids}")

    if not set(cols) - dropped:
        reasons.append("plan drops every feature column")

    if plan.model == "logreg" and prof["task"] != "classification":
        reasons.append("logreg requires a classification task")

    reasons += _check_hyperparams(plan)

    if plan.encode_categorical == "onehot":
        wide = sorted(
            c for c, info in cols.items()
            if info["dtype"] == "categorical"
            and c not in dropped
            and info["n_unique"] > MAX_ONEHOT_CARDINALITY
        )
        if wide:
            reasons.append(
                f"onehot encoding of columns above {MAX_ONEHOT_CARDINALITY} categories: {wide} "
                f"(use ordinal, or drop them)"
            )

    return reasons


def _check_hyperparams(plan: ExperimentPlan) -> list[str]:
    reasons = []
    bounds = HYPERPARAM_BOUNDS[plan.model]
    for key, value in plan.hyperparams.items():
        if key not in bounds:
            reasons.append(f"unknown hyperparameter {key!r} for {plan.model} (allowed: {sorted(bounds)})")
            continue
        low, high, is_int = bounds[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            reasons.append(f"hyperparameter {key!r} must be a number, got {value!r}")
        elif not low <= value <= high:
            reasons.append(f"hyperparameter {key!r}={value} outside allowed range [{low}, {high}]")
        elif is_int and float(value) != int(value):
            reasons.append(f"hyperparameter {key!r} must be a whole number, got {value}")
    return reasons
