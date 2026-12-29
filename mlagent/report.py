"""One self-contained HTML page about a finished run, for people without the app.

Everything on it comes from run.json and the winner's saved validation predictions,
as totals. No rows, no file paths beyond the table's name, no scripts, no network.
"""
from __future__ import annotations

import json
from html import escape
from math import ceil, floor, log10
from pathlib import Path

import numpy as np
import pandas as pd

from .planner import network_label

METRICS = {"roc_auc": "ROC AUC", "root_mean_squared_error": "RMSE", "mean_absolute_error": "MAE", "r2": "R²", "f1": "F1"}
SHOWN = 12
# The words the app uses for each family.
MODELS = {"ensemble": "Ensemble", "xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost",
          "extra_trees": "Extra trees", "knn": "Nearest neighbors", "mlp": "Neural network", "transformer": "Fine-tuned text model", "voting": "Voting", "stacking": "Stacking",
          "blending": "Blending", "hist_gbdt": "Gradient boosting", "rf": "Random forest",
          "logreg": "Logistic regression", "ridge": "Ridge", "linear_svc": "Linear SVM"}

STYLE = """
:root{--paper:#fff;--fg:#192038;--dim:#606981;--rule:#dfe2ed;--mark:#5948d6;--soft:#5948d613;--base:#8795b0;color-scheme:light dark}
@media(prefers-color-scheme:dark){:root{--paper:#171923;--fg:#edf0f6;--dim:#a2abba;--rule:#343b48;--mark:#8f82f5;--soft:#b3adff16;--base:#7a89a6}}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--fg);font:15px/1.6 "Instrument Sans","Avenir Next",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:820px;margin:0 auto;padding:56px 24px 80px}
h1{font-size:32px;line-height:1.2;letter-spacing:-.03em;margin:0 0 8px;overflow-wrap:anywhere}
h2{font-size:18px;letter-spacing:-.015em;margin:48px 0 4px}
p{margin:0 0 12px;max-width:68ch}.dim,figcaption,th{color:var(--dim)}
dl{display:flex;flex-wrap:wrap;gap:20px 44px;margin:32px 0 0}dt{color:var(--dim);font-size:13px}
dd{margin:2px 0 0;font-size:17px;font-weight:600}dl.lead dd:first-of-type{font-size:17px}
.score{font-size:52px;font-weight:650;letter-spacing:-.04em;line-height:1.1;margin:28px 0 4px}
figure{margin:20px 0 0}figcaption{font-size:13px}
svg{width:100%;height:auto;display:block;font-size:12px}
svg text{fill:var(--dim)}svg .name{fill:var(--fg)}
.grid{stroke:var(--rule)}.span{stroke:var(--mark);stroke-width:2;opacity:.45}.dot{fill:var(--mark);stroke:var(--paper);stroke-width:2}
.dot.base{fill:var(--base)}.bar{fill:var(--mark)}
.scroll{overflow-x:auto}table{border-collapse:collapse;margin:16px 0 0;font-size:14px;width:100%}
th,td{text-align:left;padding:7px 18px 7px 0;border-bottom:1px solid var(--rule);vertical-align:top}th{font-weight:500}
td.n,th.n{text-align:right}.matrix td{text-align:right}.matrix .hit{background:var(--soft);font-weight:600}
li{margin-bottom:6px;max-width:68ch}ul{padding-left:20px}
@media print{main{padding:0}h2{break-after:avoid}figure,tr{break-inside:avoid}}
"""


def _name(metric: str) -> str:
    metric = metric.removeprefix("neg_")
    return METRICS.get(metric, metric.replace("_", " "))


def _title(experiment: dict) -> str:
    """A model in words, with the settings that tell it apart from its siblings."""
    plan = experiment["plan"]
    if experiment.get("component"):
        return experiment["label"]
    if plan.get("members"):
        return "Ensemble of " + ", ".join(MODELS[m["plan"]["model"]] for m in plan["members"])
    net = plan.get("network")
    details = [network_label(net)] if net else []
    if plan.get("encode_text") and plan["model"] != "transformer":
        details.append(f"text as {plan['encode_text']}")
    details += [f"{k.replace('_', ' ')} {v:g}" for k, v in sorted(plan["hyperparams"].items())]
    details += [f["name"] for f in plan.get("features", [])]
    return MODELS.get(plan["model"], plan["model"]) + (f" ({', '.join(details)})" if details else "")


def _num(v, err=None) -> str:
    """Only the digits an error of this size supports."""
    if v is None:
        return "—"
    if err:
        return f"{v:,.{min(10, max(0, ceil(-log10(err))))}f}"
    return f"{v:,.4g}" if abs(v) < 1e6 else f"{v:,.0f}"


def _ticks(lo, hi):
    raw = (hi - lo) / 4 or 1
    size = 10 ** floor(log10(raw))
    step = next(m * size for m in (1, 2, 2.5, 5, 10) if m * size >= raw)
    return [v for v in np.arange(ceil(lo / step), floor(hi / step) + 1) * step]


def _table_name(data) -> str:
    if not data:
        return "an unrecorded table"
    return data[5:].replace("_", " ") + " sample" if data.startswith("demo:") else data.replace("\\", "/").rsplit("/", 1)[-1]


def _ranking(board, titles, baseline) -> str:
    """Score and interval of each candidate. A dot, not a bar: the axis need not start at zero."""
    rows = board[:SHOWN]
    ends = [v for r in rows for v in (r["score"], r["ci_low"], r["ci_high"]) if v is not None]
    lo, hi = min(ends), max(ends)
    pad = (hi - lo) * .06 or abs(hi) * .05 or 1
    lo, hi = lo - pad, hi + pad
    x = lambda v: 300 + (v - lo) / (hi - lo) * 420
    height = len(rows) * 30 + 34
    parts = [f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="0" y2="{height - 26}"/>'
             f'<text x="{x(t):.1f}" y="{height - 8}" text-anchor="middle">{_num(t)}</text>' for t in _ticks(lo, hi)]
    for i, r in enumerate(rows):
        y = i * 30 + 16
        title = titles[r["id"]]
        label = title if len(title) < 42 else title[:40] + "…"
        between = f", 95% interval {_num(r['ci_low'])} to {_num(r['ci_high'])}" if r["ci_low"] is not None else ""
        parts.append(f'<g><title>{escape(title)}: {_num(r["score"])}{between}</title>'
                     f'<rect x="0" y="{y - 15}" width="760" height="30" fill="transparent"/>'
                     f'<text class="name" x="0" y="{y + 4}">{escape(label)}</text>')
        if r["ci_low"] is not None:
            parts.append(f'<line class="span" x1="{x(r["ci_low"]):.1f}" x2="{x(r["ci_high"]):.1f}" y1="{y}" y2="{y}"/>')
        parts.append(f'<circle class="dot{" base" if r["id"] == baseline else ""}" cx="{x(r["score"]):.1f}" cy="{y}" r="6"/></g>')
    return f'<svg viewBox="0 0 760 {height}" role="img" aria-label="Validation score of each model">{"".join(parts)}</svg>'


def _bars(rows, unit="") -> str:
    top = max(v for _, v in rows) or 1
    height = len(rows) * 28
    return (f'<svg viewBox="0 0 760 {height}" role="img" aria-label="Bar chart">' + "".join(
        f'<g><title>{escape(str(name))}: {_num(v)}{unit}</title><text class="name" x="0" y="{i * 28 + 18}">{escape(str(name)[:40])}</text>'
        f'<rect class="bar" x="300" y="{i * 28 + 7}" width="{max(1, v / top * 390):.1f}" height="14" rx="4"/>'
        f'<text x="{306 + max(1, v / top * 390):.1f}" y="{i * 28 + 18}">{_num(v)}{unit}</text></g>'
        for i, (name, v) in enumerate(rows)) + "</svg>")


def _histogram(errors, spread) -> str:
    # The outer 1% would squash everything else into two bars.
    lo, hi = np.quantile(errors, [.005, .995])
    counts, edges = np.histogram(np.clip(errors, lo, hi), bins=31)
    x = lambda v: 20 + (v - lo) / ((hi - lo) or 1) * 720
    top = counts.max()
    bars = "".join(f'<g><title>{_num(a)} to {_num(b)}: {n:,} rows</title><rect class="bar" x="{x(a) + 1:.1f}" '
                   f'y="{150 - n / top * 140:.1f}" width="{max(1, x(b) - x(a) - 2):.1f}" height="{n / top * 140:.1f}" rx="2"/></g>'
                   for a, b, n in zip(edges, edges[1:], counts))
    band = (f'<rect x="{x(max(lo, spread["low"])):.1f}" width="{x(min(hi, spread["high"])) - x(max(lo, spread["low"])):.1f}" '
            f'y="0" height="150" fill="var(--soft)"/>') if spread else ""
    axis = "".join(f'<text x="{x(t):.1f}" y="170" text-anchor="middle">{_num(t)}</text>' for t in _ticks(lo, hi))
    return (f'<svg viewBox="0 0 760 178" role="img" aria-label="Actual minus predicted">{band}{bars}'
            f'<line class="grid" x1="20" x2="740" y1="150" y2="150"/>{axis}</svg>')


def _mistakes(record, folder) -> str:
    """How the winner is wrong, on validation rows each fold never trained on."""
    file = Path(folder) / f"oof-{record['winner']['id']}.parquet"
    if not file.is_file():
        return ""
    saved = pd.read_parquet(file, columns=["actual", "pred"])
    head = "<h2>Where it goes wrong</h2>"
    if record["profile"]["task"] == "regression":
        spread, error = record.get("range"), (saved.actual.astype(float) - saved.pred.astype(float)).to_numpy()
        note = (f"{spread['level']:.0%} of validation rows, the shaded part, landed between {_num(spread['low'])} and "
                f"{_num(spread['high'])} of their prediction. Each prediction carries the range of rows predicted about the same." if spread else
                f"Half of the validation rows were within {_num(np.median(np.abs(error)))} of the prediction.")
        return (f"{head}<p>{note}</p><figure>{_histogram(error, spread)}"
                "<figcaption>Actual minus predicted. Bars right of zero are rows the model guessed too low.</figcaption></figure>")
    labels = sorted(saved.actual.unique())
    right = saved.actual == saved.pred
    note = f"<p>It got {right.mean():.1%} of the {len(saved):,} validation rows right.</p>"
    if len(labels) > 8:
        worst = saved.assign(wrong=~right).groupby("actual").wrong.agg(["mean", "size"]).nlargest(8, "mean")
        return head + note + "<figure>" + _bars([(k, r["mean"] * 100) for k, r in worst.iterrows()], "%") + \
            "<figcaption>Share of each class predicted wrongly, worst first.</figcaption></figure>"
    counts = pd.crosstab(saved.actual, saved.pred).reindex(index=labels, columns=labels, fill_value=0)
    body = "".join(f'<tr><th scope="row">Really {escape(str(a))}</th>' + "".join(
        f'<td class="{"hit" if a == b else ""}">{counts.loc[a, b]:,}</td>' for b in labels) + "</tr>" for a in labels)
    return (f'{head}{note}<div class="scroll"><table class="matrix"><tr><td></td>'
            + "".join(f'<th scope="col" class="n">Predicted {escape(str(b))}</th>' for b in labels) + f"</tr>{body}</table></div>")


def html(record: dict, folder) -> str:
    from .controller import _leaderboard
    from .tools import why_excluded

    prof, winner, cfg, hold = record["profile"], record["winner"], record["config"], record.get("holdout")
    metric, board = _name(cfg["metric"]), _leaderboard(record["experiments"], cfg["metric"])
    baseline = next((e["id"] for e in record["experiments"] if e["stage"] == "baseline"), None)
    first = next((r for r in board if r["id"] == baseline), None)
    span = (hold or {}).get("interval")
    err = ((span[1] - span[0]) / 2 or 3 / hold["rows"]) if span else winner["score_std"]
    score = hold["score"] if hold else winner["score"]
    lower = cfg["metric"].startswith("neg_")
    plan = next(e["plan"] for e in record["experiments"] if e["id"] == winner["id"])
    titles = {e["id"]: _title(e) for e in record["experiments"]}
    facts = [("Validation score", f"{_num(winner['score'], winner['score_std'])} ± {winner['score_std']:.2g}")]
    if first and first["id"] != winner["id"]:
        facts.append(("Simple baseline", _num(first["score"], first["score_std"])))
    if prof.get("positive"):
        facts.append(("Outcome to catch", escape(prof["positive"])))
    facts += [("Rows", f"{prof['n_rows'] + (hold['rows'] if hold else 0):,}"), ("Models tried", str(len(record["experiments"]))),
              ("Finished", str(record.get("finished_utc") or record["started_utc"])[:10])]
    uses = (hold or {}).get("uses", 1)
    source = (f"Measured {'once' if uses == 1 else f'for each of {uses} winners'} on {hold['rows']:,} rows kept aside from the start."
              + (f" 95% interval {_num(span[0])} to {_num(span[1])}." if span else "")
              if hold else "Cross-validated. No rows were kept aside for a final check.")
    out = [f'<h1>Predicting {escape(prof["target"])}</h1><p class="dim">From {escape(_table_name(cfg.get("data")))}</p>',
           f'<div class="score">{_num(score, err)}</div>',
           f'<p>{escape(metric[0].upper() + metric[1:])}, {"lower" if lower else "higher"} is better. {source}</p>',
           "<dl>" + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in facts) + "</dl>",
           "<h2>Models compared</h2>",
           f"<p>Each was scored on the same {cfg['folds']} folds. Lines are 95% intervals. Overlapping lines mean the "
           "difference may be luck." + (" The grey dot is the simple baseline." if first else "") + "</p>",
           f"<figure>{_ranking(board, titles, baseline)}"
           + (f"<figcaption>Best {SHOWN} of {len(board)}.</figcaption>" if len(board) > SHOWN else "") + "</figure>"]
    out.append(f"<p>The winner is <strong>{escape(titles[winner['id']])}</strong>.</p>")

    important = [(r["column"], r["importance"]) for r in record.get("importances", []) if r["importance"] > 0][:10]
    if important:
        out.append("<h2>What it relies on</h2><p>How much the score drops when one input is shuffled. "
                   "Related inputs share the credit.</p><figure>" + _bars(important) + "</figure>")
    for column, sides in record.get("words", {}).items():
        out.append(f"<h2>Words in {escape(column)}</h2><p>The words that lean most towards each answer. They come from a simple "
                   "model of their own, so they describe the texts rather than the winner.</p><ul>" + "".join(
                       f"<li><strong>{escape(side)}</strong>: {escape(', '.join(words))}</li>" for side, words in sides) + "</ul>")
    out.append(_mistakes(record, folder))
    steps = [*((cfg.get("features") or {}).get("steps", [])), *plan.get("features", [])]
    if steps:
        out.append("<h2>Inputs it computes</h2><ul>" + "".join(
            f"<li>{escape(s['name'])}: {escape(s['op'])} of {escape(' and '.join(c for c in (s['column'], s.get('other')) if c))}</li>"
            for s in steps) + "</ul>")
    if prof["excluded"]:
        out.append("<h2>Columns left out</h2><ul>" + "".join(
            f"<li>{escape(c)}: {escape(why_excluded(prof, c))}</li>" for c in prof["excluded"]) + "</ul>")
    protocol = record["validation_protocol"]
    limits = [f"Scores come from {protocol['folds']}-fold {protocol['cv']} with seed {protocol['seed']}.",
              "The best of several tries looks a little better than it is. Trust the kept-aside score over the validation score."
              if hold else "The best of several tries looks a little better than it is, and no rows were kept aside to check it.",
              "The score holds for rows like these. It says nothing about data that has changed since.",
              *([f"{prof['blank_targets']:,} rows had no value to predict and were left out."] if prof.get("blank_targets") else []),
              *(["Columns flagged as possible leaks were kept on request: " + escape(", ".join(prof["allowed"])) + "."]
                if prof.get("allowed") else [])]
    out.append("<h2>How far to trust it</h2><ul>" + "".join(f"<li>{t}</li>" for t in limits) + "</ul>")
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>Predicting {escape(prof["target"])}</title><style>{STYLE}</style></head><body><main>'
            + "".join(out) + "</main></body></html>\n")


def write(folder) -> Path:
    """The page for a finished run, made on demand for runs older than it."""
    folder = Path(folder)
    record = json.loads((folder / "run.json").read_text())
    if record.get("status") != "completed" or not record.get("winner"):
        raise ValueError("Choose a completed run.")
    path = folder / "report.html"
    path.write_text(html(record, folder))
    return path
