"""Per-project rules a model must pass before it is promoted."""
import math

KINDS = ("cv", "slice", "regression", "latency", "size", "schema")
# Smaller groups say too little to fail a model on.
LEAST = 20


def validate(rules):
    """Rules arrive from the interface or an assistant. Keep only known shapes."""
    if not isinstance(rules, list) or len(rules) > 30:
        raise ValueError("Keep up to 30 checks.")
    out = []
    for rule in rules:
        kind = rule.get("kind") if isinstance(rule, dict) else None
        if kind not in KINDS:
            raise ValueError("Unknown check.")
        item = {"kind": kind}
        if kind != "schema":
            limit = float(rule.get("limit") or 0)
            if not math.isfinite(limit) or (kind != "cv" and limit < 0):
                raise ValueError("Enter a valid limit.")
            item["limit"] = limit
        if kind == "slice":
            item["column"] = str(rule.get("column") or "")[:200]
            if not item["column"]:
                raise ValueError("Name the column to group by.")
        out.append(item)
    return out


def run(rules, facts, production=None, groups=None):
    """One result per rule: pass, fail, or skip when it cannot be judged.

    `facts` describes the model under review and `production` the version it
    would replace. `groups(column)` returns [label, rows, score] per group."""
    error = facts["metric"].startswith("neg_")
    name = facts["metric"].removeprefix("neg_")
    results = []
    for rule in rules:
        kind, limit = rule["kind"], rule.get("limit")
        ok = None
        if kind == "cv":
            shown = -facts["score"] if error else facts["score"]
            label = f"Validation {name} at {'most' if error else 'least'} {limit:g}"
            ok, detail = (shown <= limit if error else shown >= limit), f"{shown:.4g}"
        elif kind == "latency":
            label = f"Prediction time at most {limit:g} ms per 1,000 rows"
            ok, detail = facts["latency"] <= limit, f"{facts['latency']:.4g} ms"
        elif kind == "size":
            label = f"Model file at most {limit:g} MB"
            ok, detail = facts["size"] <= limit * 1e6, f"{facts['size'] / 1e6:.3g} MB"
        elif kind == "slice":
            regress = facts["task"] == "regression"
            label = (f"Every group of {rule['column']}: "
                     f"{'mean absolute error at most' if regress else 'accuracy at least'} {limit:g}")
            try:
                found = [g for g in groups(rule["column"]) if g[1] >= LEAST]
            except KeyError:
                detail = "Column not found in the training table."
            except OSError:
                detail = "The run folder or its data is no longer available."
            except ValueError as exc:
                detail = str(exc)[:200]
            else:
                if found:
                    worst = (max if regress else min)(found, key=lambda g: g[2])
                    failing = sum(g[2] > limit if regress else g[2] < limit for g in found)
                    ok = not failing
                    detail = (f"worst group {worst[0]}: {worst[2]:.4g} over {worst[1]} rows"
                              + (f", {failing} of {len(found)} groups fail" if failing else ""))
                else:
                    detail = f"No group has {LEAST} validation rows."
        elif kind == "regression":
            label = "No drop against production on the same folds" + (f" beyond {limit:g}" if limit else "")
            if not production:
                detail = "No other production version to compare with."
            elif (production["metric"] != facts["metric"] or not facts["partitions"]
                  or production["partitions"] != facts["partitions"]):
                detail = "Production was validated on different rows or another metric."
            else:
                # Fold scores keep the scorer's sign, so a positive gap is always better.
                gaps = [a - b for a, b in zip(facts["folds"], production["folds"], strict=True)]
                mean = sum(gaps) / len(gaps)
                ok = mean >= -limit
                detail = (f"{'better' if mean >= 0 else 'worse'} by {abs(mean):.4g} {name} on average over "
                          f"{len(gaps)} paired folds, {sum(g < 0 for g in gaps)} worse")
        else:
            label = "No new or retyped input columns against production"
            if not production:
                detail = "No other production version to compare with."
            else:
                new, old = facts["columns"], production["columns"]
                added = sorted(set(new) - set(old))
                retyped = sorted(k for k in new.keys() & old.keys() if new[k] != old[k])
                ok = not added and not retyped
                detail = "; ".join(f"{word}: {', '.join(names[:5])}" for word, names in
                                   (("new", added), ("retyped", retyped)) if names) or "unchanged contract"
        results.append({"rule": label, "status": "skip" if ok is None else "pass" if ok else "fail", "detail": detail})
    return results
