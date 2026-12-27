"""Average the leaders. Weights are chosen from the out-of-fold predictions every
candidate already saved, so deciding whether an ensemble is worth measuring costs
no training. The controller then cross-validates the plan like any other."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import tools
from .planner import ExperimentPlan, Member
from .policy import NO_PROBABILITIES
from .tools import _SavedClassifier, _SavedRegressor

POOL = 8            # best candidates considered
STEPS = 10          # picks made, so weights are at their finest tenths
MAX_ROWS = 20_000
# These already average other models. On six OpenML tables a mix without them scored
# the same on the holdout with fewer and far lighter members.
COMBINED = ("voting", "stacking", "blending")


def _score(scorer, y, values, classes) -> float:
    saved = (_SavedRegressor(values) if classes is None
             else _SavedClassifier(classes[values.argmax(1)], values, classes))
    return float(scorer(saved, np.arange(len(y)), y))


def _mean(scorer, y, values, classes, folds) -> float:
    """The leaderboard's own number: the mean of the fold scores."""
    return float(np.mean([_score(scorer, y[rows], values[rows], classes) for rows in folds]))


def _weights(preds, y, folds, scorer, classes) -> np.ndarray:
    """Greedy selection with replacement (Caruana et al., 2004): start from the best
    candidate, keep adding whichever one raises the score most, and return the
    best mix seen. A tie keeps the smaller mix."""
    total, counts = 0, np.zeros(len(preds), int)
    best, chosen = -np.inf, counts
    for step in range(1, STEPS + 1):
        scores = [_mean(scorer, y, (total + p) / step, classes, folds) for p in preds]
        pick = int(np.argmax(scores))
        total = total + preds[pick]
        counts[pick] += 1
        if scores[pick] > best:
            best, chosen = scores[pick], counts.copy()
    return chosen / chosen.sum()


def _mix(weights, preds):
    return sum(w * p for w, p in zip(weights, preds))


def propose(experiments: list[dict], out_dir: Path, metric: str, prof: dict, seed: int = 0):
    """Return (plan or None, note). A plan comes back only when weights learned on the
    other folds beat the best single candidate on the folds they never saw, because
    weights fitted and scored on the same rows would nearly always look better.

    ponytail: the weights for a fold of a time-ordered run also see later folds. They
    only decide whether to measure the ensemble; switch to forward-only weights if
    that gate starts letting weak ensembles through. Rows are capped at MAX_ROWS.
    """
    classify = prof["task"] == "classification"
    scored = sorted((e for e in experiments if e["status"] == "ok"), key=lambda e: -e["score"])
    pool = [e for e in scored if e.get("oof") and not e.get("component")
            and e["plan"]["model"] not in ("ensemble", *COMBINED)
            and not (classify and e["plan"]["model"] in NO_PROBABILITIES)][:POOL]
    if len(pool) < 2:
        return None, {"status": "skipped", "reason": "Fewer than two candidates can be averaged."}

    tables = [pd.read_parquet(Path(out_dir) / f"oof-{e['id']}.parquet") for e in pool]
    if len(tables[0]) > MAX_ROWS:
        keep = np.sort(np.random.default_rng(seed).choice(len(tables[0]), MAX_ROWS, replace=False))
        tables = [t.iloc[keep] for t in tables]
    y, fold = tables[0]["actual"].to_numpy(), tables[0]["fold"].to_numpy()
    folds = [np.flatnonzero(fold == k) for k in np.unique(fold)]
    classes = np.asarray(pool[0]["oof"]["labels"]) if classify else None
    columns = [f"p{i}" for i in range(len(classes))] if classify else "pred"
    scorer = tools.scorer(metric, tools.caught(prof))
    try:
        preds = [t[columns].to_numpy(float) for t in tables]
        single = {e["id"]: _mean(scorer, y, p, classes, folds) for e, p in zip(pool, preds)}
        best_single = max(single.get(e["id"], e["score"]) for e in scored)
        # Each fold is scored with weights that never saw it.
        cross = float(np.mean([
            _score(scorer, y[rows], _mix(_weights(preds, y, [f for f in folds if f is not rows], scorer, classes),
                                         preds)[rows], classes)
            for rows in folds]))
        weights = _weights(preds, y, folds, scorer, classes)
    except Exception as exc:  # a metric that saved predictions cannot answer
        return None, {"status": "skipped", "reason": f"{type(exc).__name__}: {exc}"}

    sign = -1 if metric.startswith("neg_") else 1
    # Heaviest first; the sort is stable, so equal weights keep leaderboard order.
    mix = sorted(((e, float(w)) for e, w in zip(pool, weights) if w > 0), key=lambda pair: -pair[1])
    note = {"cross_fitted": round(sign * cross, 6), "best_single": round(sign * best_single, 6),
            "members": [{"id": e["id"], "label": e["label"], "weight": round(w, 4)} for e, w in mix]}
    if len(mix) < 2 or cross <= best_single:
        return None, {"status": "no_gain", **note}
    members = [Member(plan=ExperimentPlan(**{**e["plan"], "rationale": ""}), weight=w) for e, w in mix]
    plan = ExperimentPlan(
        model="ensemble", members=members,
        drop_columns=sorted(set.intersection(*(set(m.plan.drop_columns) for m in members))),
        rationale=("Weighted average of experiments " + ", ".join(str(m["id"]) for m in note["members"])
                   + f". Weights learned on the other folds scored {note['cross_fitted']:.4f} on the folds they "
                   f"never saw, against {note['best_single']:.4f} for the best single model."))
    return plan, {"status": "measured", **note}
