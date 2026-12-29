"""The gate. Deterministic rejection of plans that would produce invalid evidence.

This is the safety boundary, so it is the one place in the codebase that does not
get to be lazy. A plan that fails any rule here never reaches the worker.
"""

from __future__ import annotations

from .engines import encoder_version, text_version, torch_version
from .planner import HYPERPARAM_BOUNDS, MAX_ONEHOT_CARDINALITY, ExperimentPlan, text_inputs

# Classifiers that only return a label. `ridge` is RidgeClassifier on a classification task.
NO_PROBABILITIES = ("linear_svc", "ridge")
SKLEARN_ACTIVATIONS = ("relu", "tanh", "logistic")


def check(plan: ExperimentPlan, prof: dict, allow: tuple[str, ...] = ()) -> list[str]:
    """Return a list of rejection reasons. Empty list means the plan may run."""
    if plan.model == "ensemble":
        return _check_ensemble(plan, prof, allow)
    reasons: list[str] = []
    if plan.members:
        reasons.append("only an ensemble has members")
    cols: dict[str, dict] = prof["columns"]
    dropped = set(plan.drop_columns)
    allowed = set(allow)

    from .features import derived_only, sources, validate
    steps = (prof.get("features") or {}).get("steps", [])
    if plan.features:
        proposed = [f.step() for f in plan.features]
        try:
            validate({"name": "proposed", "steps": proposed}, prof, None)
        except ValueError as exc:
            reasons.append(f"new features: {exc}")
        repeated = sorted({f.name for f in plan.features} & {s["name"] for s in steps})
        if repeated:
            reasons.append(f"new features: {repeated} already exist in this run's feature set")
        steps = steps + proposed
    for step in steps:
        if dropped.intersection(sources(step)):
            reasons.append(f"Keep the source columns for {step['name']}.")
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

    texts = text_inputs(prof, plan)
    if plan.model == "transformer":
        if not texts:
            reasons.append("a transformer reads text, and this plan keeps no text column")
        if not text_version():
            reasons.append("Text models are not installed. Add them in Settings, under Engines.")
    elif plan.encode_text == "category":
        # A text that hardly repeats is no category. Runs from before text could be read allowed some by name.
        raw = sorted(c for c in texts if c not in allowed and (
            cols[c]["n_unique"] * 2 >= prof["n_rows"] or cols[c]["n_unique"] > MAX_ONEHOT_CARDINALITY))
        if raw:
            reasons.append(f"free text kept as categories: {raw} (set encode_text to words, characters or embeddings, or drop them)")
    elif plan.encode_text == "embeddings" and texts and not encoder_version():
        reasons.append("Text embeddings are not installed. Add them in Settings, under Engines.")

    if not set(cols) - dropped:
        reasons.append("plan drops every feature column")

    if plan.model == "logreg" and prof["task"] != "classification":
        reasons.append("logreg requires a classification task")

    if (prof.get("metric") == "neg_log_loss" and prof["task"] == "classification"
            and plan.model in NO_PROBABILITIES):
        reasons.append(f"{plan.model} has no class probabilities, which log loss needs")

    if plan.balance != "none":
        if prof["task"] != "classification":
            reasons.append("Class balancing requires classification.")
        if plan.model in ("stacking", "blending") or (plan.model == "knn" and plan.balance == "weighted"):
            reasons.append("This estimator does not support the selected class balancing method.")
    if plan.model in ("stacking", "blending") and prof.get("structured_split"):
        reasons.append("Stacking and blending require random row splits for their inner validation.")
    if (plan.model == "mlp") != bool(plan.network):
        reasons.append("a neural network needs its layers, and no other model takes them")
    if plan.network and plan.network.engine == "pytorch":
        if not torch_version():
            reasons.append("PyTorch is not installed. Add it in Settings, under Engines.")
    elif plan.network and (plan.network.activation not in SKLEARN_ACTIVATIONS
                           or any(layer.activation or layer.dropout or layer.batch_norm for layer in plan.network.layers)):
        reasons.append("Dropout, batch normalization, these activations and settings per layer need the PyTorch engine.")
    if plan.network and plan.network.early_stopping and prof.get("structured_split"):
        reasons.append("Early stopping sets aside random rows, which a time or group split does not allow.")
    reasons += _check_hyperparams(plan)

    if plan.encode_categorical == "onehot" and plan.model != "transformer":
        hidden = derived_only(steps)
        wide = sorted(
            c for c, info in cols.items()
            if info["dtype"] == "categorical"
            and c not in dropped and c not in hidden and (plan.encode_text == "category" or c not in texts)
            and info["n_unique"] > MAX_ONEHOT_CARDINALITY
        )
        if wide:
            reasons.append(
                f"onehot encoding of columns above {MAX_ONEHOT_CARDINALITY} categories: {wide} "
                f"(use ordinal, or drop them)"
            )

    return reasons


def _check_ensemble(plan: ExperimentPlan, prof: dict, allow: tuple[str, ...]) -> list[str]:
    """An ensemble is only as valid as its members, so each one passes the gate itself."""
    reasons = []
    if len(plan.members) < 2:
        reasons.append("an ensemble needs at least two members")
    if abs(sum(m.weight for m in plan.members) - 1) > 1e-6:
        reasons.append("ensemble weights must sum to 1")
    if plan.hyperparams or plan.features or plan.network or plan.balance != "none" or plan.encode_text != "category":
        reasons.append("an ensemble takes its settings from its members")
    for i, member in enumerate(plan.members, 1):
        if member.plan.model == "ensemble":
            reasons.append(f"member {i} is itself an ensemble")
            continue
        if prof["task"] == "classification" and member.plan.model in NO_PROBABILITIES:
            reasons.append(f"member {i} ({member.plan.model}) has no class probabilities to average")
        reasons += [f"member {i}: {reason}" for reason in check(member.plan, prof, allow)]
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
