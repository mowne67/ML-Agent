// Renderer. Plain DOM, no framework: one state object, render functions that return
// HTML strings, and delegated event handlers. Every value that came from data or a
// model goes through esc() before it reaches innerHTML.
const api = window.mlagent;
const main = document.getElementById('main');
const runList = document.getElementById('runs');

const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const basename = (p) => (p ? (p.startsWith('demo:') ? `${p.slice(5)} sample` : p.split(/[\\/]/).pop()) : 'an unrecorded file');
const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? '' : 's'}`;
// Runs from before the data file was recorded are named by the table's size.
const tableName = (r) => (r.data ? basename(r.data) : r.rows ? `a table of ${plural(r.rows, 'row')}` : 'an unrecorded file');
const size = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`);
const kaggleRef = (data) => data.slice(7).split('/').slice(0, 2).join('/');   // kaggle:owner/dataset/file -> owner/dataset

const SAMPLES = { breast_cancer: 'Breast cancer (classification)', wine: 'Wine (3 classes)', diabetes: 'Diabetes (regression)' };
const PLANNERS = { fake: 'Offline sequence, no account needed', claude: 'Claude Code', codex: 'Codex', llm: 'OpenAI API' };
const STOPS = {
  max_experiments: 'Used every experiment in the budget.',
  budget: 'Ran out of time.',
  token_budget: 'Ran out of planner tokens.',
  no_improvement: 'Stopped after several experiments in a row without improvement.',
  planner_exhausted: 'The planner had nothing left worth trying.',
  consecutive_rejections: 'Stopped after the gate rejected three plans in a row.',
  stopped_by_user: 'You stopped this run. Everything measured before the stop was kept.',
};

const state = {
  view: 'new',             // 'new' | 'run'
  form: {
    data: null, columns: [], nRows: 0, target: '', use: 'rows', groupCol: '', timeCol: '',
    holdout: 20, planner: 'fake', budget: 300, maxExperiments: 8,
    review: null, allow: new Set(), busy: false, error: null,
    kaggle: { query: '', results: null, ref: null, tables: null },   // ref: the dataset being opened
  },
  run: null,               // view model of the run on screen, live or finished
  live: null,              // view model of the run in progress, if any
  expanded: new Set(),     // experiment ids opened for comparison
  runs: [],
};

// ------------------------------------------------------------------ helpers

function metricName(m) {
  const names = { roc_auc: 'ROC AUC', accuracy: 'accuracy', neg_root_mean_squared_error: 'RMSE', neg_mean_absolute_error: 'MAE', r2: 'R²', f1: 'F1' };
  return names[m] ?? m.replace(/^neg_/, '').replace(/_/g, ' ');
}
const lowerIsBetter = (m) => m.startsWith('neg_');
const show = (raw, m) => (lowerIsBetter(m) ? -raw : raw);   // sklearn negates error metrics
const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 10 ? v.toFixed(2) : v.toFixed(4));

function plannerName(p) {
  const [kind, model] = String(p || '').split(':');
  if (kind === 'fake') return 'the offline sequence';
  if (kind === 'claude') return model && model !== 'default' ? `Claude Code (${model})` : 'Claude Code';
  if (kind === 'codex') return model && model !== 'default' ? `Codex (${model})` : 'Codex';
  if (kind === 'openai') return `OpenAI ${model}`;
  return p || 'an unknown planner';
}

function stopSentence(reason) {
  if (!reason) return '';
  if (reason.startsWith('planner_error')) return `The planner failed, so the run stopped with what it had. ${reason.replace(/^planner_error:\s*/, '')}`;
  return STOPS[reason] ?? reason;
}

function flagReason(prof, c) {
  if (c in (prof.leakage_candidates || {})) {
    return {
      why: `Predicts the target almost perfectly on its own (score ${Number(prof.leakage_candidates[c]).toFixed(4)}).`,
      ask: 'Would you know this value at the moment you make a prediction? If it is recorded after the outcome, it is a leak.',
      allow: 'Yes, it is known in advance. Use it.',
    };
  }
  if ((prof.identifiers || []).includes(c)) {
    return { why: 'Has a different value on every row, like an ID.', ask: 'IDs rarely carry signal and often leak row order.', allow: 'Use it anyway.' };
  }
  return { why: 'Has the same value on every row, so it cannot help.', ask: '', allow: null };
}

function taskSentence(prof) {
  if (prof.task === 'classification') {
    const k = (prof.classes || []).length;
    const skew = prof.imbalance_ratio > 3 ? ` The largest class has ${prof.imbalance_ratio} times as many rows as the smallest.` : '';
    return `Classification into ${k} classes.${skew}`;
  }
  const s = prof.target_stats || {};
  return `Regression. The target ranges from ${fmt(s.min)} to ${fmt(s.max)}.`;
}

function niceTicks(lo, hi) {
  const raw = (hi - lo) / 4;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const decimals = Math.max(0, -Math.floor(Math.log10(step)) + (step / mag === 2.5 ? 1 : 0));
  const values = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) values.push(v);
  return { values, decimals };
}

// What the leader would have to change to become this plan.
function planDiff(lead, plan) {
  const out = [];
  if (lead.model !== plan.model) {
    out.push(`Uses ${plan.model} where the leader uses ${lead.model}`);
  } else {
    const keys = new Set([...Object.keys(lead.hyperparams), ...Object.keys(plan.hyperparams)]);
    for (const k of [...keys].sort()) {
      const a = lead.hyperparams[k];
      const b = plan.hyperparams[k];
      if (a !== b) out.push(`${k} ${b ?? 'default'}, leader has ${a ?? 'default'}`);
    }
  }
  const words = {
    scale: { standard: 'scales numeric features', none: 'leaves numeric features unscaled' },
    encode_categorical: { onehot: 'one-hot encodes categories', ordinal: 'encodes categories as integers' },
    impute_numeric: { median: 'fills missing numbers with the median', mean: 'fills missing numbers with the mean' },
  };
  for (const [f, w] of Object.entries(words)) {
    if (lead[f] !== plan[f]) out.push(`This ${w[plan[f]]}; the leader ${w[lead[f]]}`);
  }
  const ld = new Set(lead.drop_columns);
  const pd = new Set(plan.drop_columns);
  const more = [...pd].filter((c) => !ld.has(c));
  const fewer = [...ld].filter((c) => !pd.has(c));
  if (more.length) out.push(`Also drops ${more.join(', ')}`);
  if (fewer.length) out.push(`Keeps ${fewer.join(', ')}, which the leader drops`);
  return out.length ? out : ['Same plan as the leader'];
}

// ------------------------------------------------------------------ view models

function fromRecord(r, dir) {
  const v = r.validation_protocol || {};
  return {
    dir, running: false, data: r.config?.data, target: r.profile.target, profile: r.profile,
    metric: r.config.metric, planner: r.planner,
    validation: { cv: v.cv, folds: v.folds, holdout_rows: v.holdout_rows ?? 0 },
    limits: { budget_s: r.config.budget_s, max_experiments: r.config.max_experiments, max_tokens: r.planner_tokens ? r.config.max_tokens : 0 },
    budget: { elapsed_s: r.elapsed_s, experiments: r.experiments.filter((e) => e.status !== 'rejected').length, tokens: r.planner_tokens || 0 },
    experiments: r.experiments, winnerId: r.winner?.id ?? null, stopReason: r.stop_reason,
    holdout: r.holdout ?? null, importances: r.importances || [], status: null, error: null,
    split: r.split, rows: r.rows, features: r.features,
  };
}

function leaderOf(run) {
  const ok = run.experiments.filter((e) => e.status === 'ok');
  if (run.winnerId != null) return ok.find((e) => e.id === run.winnerId) ?? null;
  return ok.reduce((best, e) => (!best || e.score > best.score ? e : best), null);
}

// ------------------------------------------------------------------ new run

function renderKaggle(f) {
  const k = f.kaggle;
  const off = f.busy ? 'disabled' : '';
  let html = `<form id="kaggle-form" class="kaggle" role="search">
      <input type="search" name="q" value="${esc(k.query)}" placeholder="Search Kaggle datasets" aria-label="Search Kaggle datasets">
      <button class="btn ${f.busy === 'kaggle' && !k.ref ? 'busy' : ''}" type="submit" ${off}>Search Kaggle</button>
    </form>`;
  if (f.busy === 'kaggle' && k.ref) html += `<p class="note busy">Looking for tables in ${esc(k.ref)}</p>`;
  if (k.tables) {
    html += `<p class="note">${esc(k.ref)} has ${k.tables.length} tables. Choose one.</p>
      <ul class="picks">${k.tables.map((t) => `<li><button data-action="kaggle-table" data-name="${esc(t.name)}" ${off}>
        <span class="t"><code>${esc(t.name)}</code></span><span class="m">${size(t.size)}</span></button></li>`).join('')}</ul>`;
  } else if (k.results) {
    html += k.results.length ? `<ul class="picks">${k.results.map((d) => `<li><button data-action="kaggle-pick" data-ref="${esc(d.ref)}" ${off}>
        <span class="t">${esc(d.title)}</span>${d.subtitle ? `<span class="s">${esc(d.subtitle)}</span>` : ''}
        <span class="m">${esc(d.ref)} · ${size(d.size)} · ${esc(d.license || 'no licence given')}${d.updated ? ` · updated ${esc(new Date(d.updated).toLocaleDateString(undefined, { month: 'short', year: 'numeric' }))}` : ''}</span>
      </button></li>`).join('')}</ul>` : '<p class="note">No datasets with CSV files matched.</p>';
  }
  return html;
}

function useKaggle(ref, name) {
  state.form.kaggle = { ...state.form.kaggle, results: null, tables: null, ref: null };
  setData(`kaggle:${ref}/${name}`);
}

function renderNew() {
  const f = state.form;
  const cols = f.columns;
  const opts = (sel, skip = []) => cols.filter((c) => !skip.includes(c))
    .map((c) => `<option value="${esc(c)}" ${c === sel ? 'selected' : ''}>${esc(c)}</option>`).join('');
  const others = cols.filter((c) => c !== f.target);

  let html = `<div class="page">
    <header class="head"><div>
      <h1>New run</h1>
      <p class="dim">Pick a table and the column to predict. MLAgent checks the data before any model is trained, and asks you about anything it is unsure of.</p>
    </div></header>

    <section class="step">
      <h2>Data</h2>
      <div class="inline">
        <button class="btn" data-action="pick">Choose a CSV or Parquet file</button>
        <select data-field="sample" aria-label="Sample datasets">
          <option value="">Or use a sample dataset</option>
          ${Object.entries(SAMPLES).map(([k, label]) => `<option value="${k}" ${f.data === `demo:${k}` ? 'selected' : ''}>${esc(label)}</option>`).join('')}
        </select>
      </div>
      ${renderKaggle(f)}
      ${f.busy === 'columns' ? `<p class="note busy">${f.data.startsWith('kaggle:') ? `Downloading from Kaggle ${esc(kaggleRef(f.data))}` : 'Reading the table'}</p>`
        : f.data && cols.length ? `<p class="file"><code>${esc(basename(f.data))}</code> <span class="dim">${f.data.startsWith('kaggle:') ? `from Kaggle ${esc(kaggleRef(f.data))}, ` : ''}${plural(f.nRows, 'row')}, ${plural(cols.length, 'column')}</span></p>` : ''}
    </section>`;

  if (cols.length) {
    html += `<section class="step">
      <h2>What to predict</h2>
      <label class="field"><span>Column to predict</span><select data-field="target">${opts(f.target)}</select></label>
      <fieldset>
        <legend>Where will this model make predictions?</legend>
        <label class="choice"><input type="radio" name="use" value="rows" ${f.use === 'rows' ? 'checked' : ''}>
          <span>On new rows like these</span>
          <span class="hint">Rows are shuffled into folds at random.</span></label>
        <label class="choice"><input type="radio" name="use" value="groups" ${f.use === 'groups' ? 'checked' : ''}>
          <span>On people or things it has never seen, grouped by
            <select data-field="groupCol" aria-label="Group column">${opts(f.groupCol, [f.target])}</select></span>
          <span class="hint">All rows that share a value stay on one side of every split, so the model cannot learn a customer in training and then be scored on the same customer.</span></label>
        <label class="choice"><input type="radio" name="use" value="time" ${f.use === 'time' ? 'checked' : ''}>
          <span>On future data, ordered by
            <select data-field="timeCol" aria-label="Time column">${opts(f.timeCol, [f.target])}</select></span>
          <span class="hint">Validation always predicts forward in time, and the rows set aside are the most recent ones.</span></label>
      </fieldset>
      <label class="field"><span>Rows set aside for a final check</span>
        <input type="number" data-field="holdout" min="0" max="50" step="5" value="${esc(f.holdout)}"> %</label>
      <button class="btn primary ${f.busy === 'review' ? 'busy' : ''}" data-action="review" ${f.busy ? 'disabled' : ''}>${f.busy === 'review' ? 'Checking the data' : 'Check the data'}</button>
      ${others.length ? '' : '<p class="error">The table needs at least one column besides the target.</p>'}
    </section>`;
  }

  if (f.error) html += `<p class="error" role="alert">${esc(f.error)}</p>`;

  if (f.review) {
    const { profile: p, dev_rows: dev, holdout_rows: hold } = f.review;
    const flagged = p.excluded;
    html += `<section class="step">
      <h2>Before training</h2>
      <div class="facts">
        <p>The search will see ${plural(dev, 'row')}. ${hold ? `${plural(hold, 'row')} are set aside and scored once, after the search is over.` : 'No rows are set aside, so the only scores will be from cross-validation.'}</p>
        <p>${esc(taskSentence(p))} Candidates are scored by ${esc(metricName(p.metric))}${lowerIsBetter(p.metric) ? ', where lower is better' : ''}.</p>
      </div>
      ${flagged.length ? `<h3>${flagged.length === 1 ? 'One column' : `${flagged.length} columns`} will be kept out of training</h3>
        <ul class="flags">${flagged.map((c) => {
          const r = flagReason(p, c);
          return `<li><code>${esc(c)}</code><span class="dim">${esc(r.why)}</span>
            ${r.ask ? `<span class="q">${esc(r.ask)}</span>` : ''}
            ${r.allow ? `<label><input type="checkbox" data-allow="${esc(c)}" ${f.allow.has(c) ? 'checked' : ''}> ${esc(r.allow)}</label>` : ''}</li>`;
        }).join('')}</ul>`
        : '<p class="note">No columns were flagged as leaks, IDs or constants.</p>'}

      <h3>Search</h3>
      <label class="field"><span>Planner</span><select data-field="planner">
        ${Object.entries(PLANNERS).map(([k, label]) => `<option value="${k}" ${k === f.planner ? 'selected' : ''}>${esc(label)}</option>`).join('')}
      </select></label>
      <label class="field"><span>Time limit</span><input type="number" data-field="budget" min="10" step="30" value="${esc(f.budget)}"> seconds</label>
      <label class="field"><span>Experiment limit</span><input type="number" data-field="maxExperiments" min="1" max="200" value="${esc(f.maxExperiments)}"></label>
      <button class="btn primary" data-action="start" ${state.live?.running ? 'disabled' : ''}>Start run</button>
      ${state.live?.running ? '<p class="note">Another run is in progress. Wait for it to finish or stop it first.</p>' : ''}
    </section>`;
  }
  return `${html}</div>`;
}

// ------------------------------------------------------------------ run

function renderRun(run) {
  const prof = run.profile;
  const head = `<header class="head">
    <div>
      <h1>Predicting <code>${esc(run.target)}</code> from ${esc(tableName(run))}</h1>
      ${prof ? `<p class="dim">${plural(prof.n_rows, 'row')} in the search, ${run.validation.holdout_rows.toLocaleString()} held out.
        ${esc(run.validation.cv)}, ${run.validation.folds} folds, scored by ${esc(metricName(run.metric))}. Planned by ${esc(plannerName(run.planner))}.</p>` : ''}
    </div>
    <div class="actions">${run.running
      ? `<button class="btn" data-action="stop" ${run.stopping ? 'disabled' : ''}>${run.stopping ? 'Stopping' : 'Stop and keep best'}</button>`
      : run.dir && run.winnerId != null ? '<button class="btn" data-action="report">Open report</button><button class="btn" data-action="reveal">Show files</button>' : ''}
    </div>
  </header>`;

  if (!prof) {
    return `<div class="page">${head}<p class="status busy">${esc(run.status)}</p>${run.error ? `<p class="error" role="alert">${esc(run.error)}</p>` : ''}</div>`;
  }

  const L = run.limits;
  const B = run.budget;
  const meter = (label, val, max, text, key) => `<div class="meter"><span>${label} <b ${key ? `data-meter="${key}"` : ''}>${text}</b></span>
      <i><b style="width:${Math.min(100, (100 * val) / max).toFixed(1)}%"></b></i></div>`;
  const meters = `<div class="meters">
    ${meter('Time', B.elapsed_s, L.budget_s, `${Math.round(B.elapsed_s)} of ${L.budget_s} s`, 'time')}
    ${meter('Experiments', B.experiments, L.max_experiments, `${B.experiments} of ${L.max_experiments}`)}
    ${L.max_tokens ? meter('Planner tokens', B.tokens, L.max_tokens, `${B.tokens.toLocaleString()} of ${L.max_tokens.toLocaleString()}`) : ''}
  </div>`;
  const status = run.running
    ? `<p class="status busy">${esc(run.status || 'Working')}</p>`
    : `<p class="status">${esc(stopSentence(run.stopReason))}</p>`;

  return `<div class="page">${head}${meters}${status}
    ${run.error ? `<p class="error" role="alert">${esc(run.error)}</p>` : ''}
    ${renderLedger(run)}
    ${!run.running && run.winnerId != null ? renderVerdict(run) : ''}
    <div class="lower">${renderKeptOut(prof)}${run.running ? '' : renderImportances(run)}</div>
    <p class="foot">Deployment is a human decision. Nothing here approves this model for production.</p>
  </div>`;
}

function renderLedger(run) {
  const ok = run.experiments.filter((e) => e.status === 'ok');
  const lead = leaderOf(run);
  const m = run.metric;
  let x = null;
  let ticks = { values: [], decimals: 2 };
  if (ok.length) {
    let lo = Math.min(...ok.map((e) => e.score - e.score_std));
    let hi = Math.max(...ok.map((e) => e.score + e.score_std));
    if (hi - lo < 1e-9) { lo -= 0.01; hi += 0.01; }
    const pad = (hi - lo) * 0.08;
    lo -= pad; hi += pad;
    x = (v) => ((v - lo) / (hi - lo)) * 100;
    ticks = niceTicks(lo, hi);
  }
  const grid = x ? ticks.values.map((v) => `<span class="grid" style="left:${x(v).toFixed(2)}%"></span>`).join('') : '';
  const band = x && lead ? `<span class="band" style="left:${x(lead.score - lead.score_std).toFixed(2)}%;width:${(x(lead.score + lead.score_std) - x(lead.score - lead.score_std)).toFixed(2)}%"></span>` : '';

  const rows = run.experiments.map((e) => {
    const isLead = lead && e.id === lead.id;
    const tag = e.stage === 'baseline' ? '<span class="tag">baseline</span>' : '';
    let what;
    let track = `<div class="track">${grid}${band}</div>`;
    let score;
    if (e.status === 'ok') {
      what = `<code>${esc(e.label)}</code>${tag}${isLead ? `<span class="tag win">${run.running ? 'leading' : 'winner'}</span>` : ''}
        <p>${esc(e.plan.rationale)}</p>`;
      const l = x(e.score - e.score_std);
      const r = x(e.score + e.score_std);
      track = `<div class="track">${grid}${band}<i class="w" style="left:${l.toFixed(2)}%;width:${(r - l).toFixed(2)}%;--c:50%"></i></div>`;
      score = `<div class="score">${fmt(show(e.score, m))}<small>±${fmt(e.score_std)}</small></div>`;
    } else if (e.status === 'rejected') {
      what = `<code>${esc(e.label)}</code><span class="tag gate">rejected by the gate</span>
        <p class="why">${esc(e.rejection_reasons[0])}</p>`;
      score = '<div class="score dim">not run</div>';
    } else {
      what = `<code>${esc(e.label)}</code><span class="tag err">failed to fit</span><p class="why">${esc(e.error)}</p>`;
      score = '<div class="score dim">failed</div>';
    }
    const inner = `<span class="n">${e.id}</span><div class="what">${what}</div>${track}${score}`;
    const canOpen = e.status === 'ok' && lead && !isLead;
    const open = canOpen && state.expanded.has(e.id);
    return `<li class="${isLead ? 'lead' : ''}">
      ${canOpen ? `<button class="row" data-action="toggle" data-id="${e.id}" aria-expanded="${open}">${inner}</button>` : `<div class="row">${inner}</div>`}
      ${open ? renderCompare(e, lead, m) : ''}</li>`;
  }).join('');

  const tickLabels = x ? ticks.values.map((v) => `<span style="left:${x(v).toFixed(2)}%">${show(v, m).toFixed(ticks.decimals)}</span>`).join('') : '';
  return `<div class="ledger-head"><h2>Experiments</h2><div class="ticks" aria-hidden="true">${tickLabels}</div><div></div></div>
    <ol class="ledger">${rows || '<li class="note">The baseline is being measured.</li>'}</ol>
    ${ok.length ? `<div class="key"><i></i>Within one fold deviation of the ${run.running ? 'leader' : 'winner'}. Better scores are to the right. Select a row to compare it fold by fold.</div>` : ''}`;
}

function renderCompare(e, lead, m) {
  const deltas = e.fold_scores.map((s, i) => s - lead.fold_scores[i]);   // raw: positive means better
  const max = Math.max(...deltas.map(Math.abs), 1e-12);
  const better = deltas.filter((d) => d > 0).length;
  const mean = deltas.reduce((a, b) => a + b, 0) / deltas.length;
  const folds = deltas.map((d, i) => `<span class="dim">Fold ${i + 1}</span>
    <span class="fold-bar"><i class="${d >= 0 ? 'up' : 'down'}" style="width:${((50 * Math.abs(d)) / max).toFixed(1)}%"></i></span>
    <span>${d === 0 ? 'same' : `${fmt(Math.abs(d))} ${d > 0 ? 'better' : 'worse'}`}</span>`).join('');
  return `<div class="detail">
    <h4>Compared with #${lead.id} <code>${esc(lead.label)}</code> on the same folds</h4>
    <ul>${planDiff(lead.plan, e.plan).map((d) => `<li>${esc(d)}</li>`).join('')}</ul>
    <div class="folds">${folds}</div>
    <p class="note">Better on ${better} of ${deltas.length} folds. On average ${fmt(Math.abs(mean))} ${mean >= 0 ? 'better' : 'worse'} in ${esc(metricName(m))}.</p>
  </div>`;
}

function renderVerdict(run) {
  const ok = run.experiments.filter((e) => e.status === 'ok');
  const w = ok.find((e) => e.id === run.winnerId);
  const m = run.metric;
  const tied = ok.filter((e) => e.id !== w.id && w.score - e.score <= w.score_std);
  const tie = tied.length
    ? `${tied.length === 1 ? 'One other candidate is' : `${tied.length} other candidates are`} within one fold deviation of it, so their order comes from tie-breakers, not a measured difference.`
    : 'The runner-up is more than one fold deviation behind.';
  const quote = run.holdout
    ? `<div class="quote"><span class="big">${fmt(run.holdout.score)}</span>
        <span>${esc(metricName(m))} on the ${plural(run.holdout.rows, 'row')} the search never saw. Quote this one: the cross-validated score is the best of several tries.</span></div>`
    : `<div class="quote"><span class="big">${fmt(show(w.score, m))}</span>
        <span>Cross-validated ${esc(metricName(m))}. No rows were held out, so this run has no unbiased score.</span></div>`;
  const reuse = run.holdout ? state.runs.filter((r) => r.holdout && r.split === run.split && projectKey(r) === projectKey(run)).length : 0;
  return `<section class="verdict">${quote}
    <p><code>${esc(w.label)}</code> won with a cross-validated ${esc(metricName(m))} of <b>${fmt(show(w.score, m))}</b>.</p>
    <p class="note">${tie}</p>
    ${reuse > 1 ? `<p class="note">${reuse} runs of this data held out these same rows. Choosing the run with the best holdout score makes that score optimistic, so decide which run to trust on other grounds.</p>` : ''}</section>`;
}

function renderKeptOut(prof) {
  const items = prof.excluded.map((c) => `<li><code>${esc(c)}</code><small>${esc(flagReason(prof, c).why)}</small></li>`);
  const allowed = (prof.allowed || []).map((c) => `<li><code>${esc(c)}</code><small>Flagged, but you allowed it. ${esc(flagReason(prof, c).why)}</small></li>`);
  return `<section class="out"><h2>Kept out of training</h2>
    <ul>${items.join('') || '<li class="dim">Nothing. No column was flagged.</li>'}</ul>
    ${allowed.length ? `<h3>Allowed by you</h3><ul>${allowed.join('')}</ul>` : ''}</section>`;
}

function renderImportances(run) {
  const imp = run.importances.slice(0, 8);
  if (!imp.length) return '<section class="imp"><h2>What the winner relies on</h2><p class="dim">No importances were recorded.</p></section>';
  const max = Math.max(...imp.map((r) => r.importance), 1e-12);
  return `<section class="imp"><h2>What the winner relies on</h2><ul>
    ${imp.map((r) => `<li><code title="${esc(r.column)}">${esc(r.column)}</code><i style="width:${Math.max(0, (100 * r.importance) / max).toFixed(1)}%"></i><span>${r.importance.toFixed(3)}</span></li>`).join('')}
    </ul><p class="note">Permutation importance on one 25% split. Unstable when columns are correlated.</p></section>`;
}

// ------------------------------------------------------------------ sidebar

// A project is one prediction problem: a data file and the column to predict. Nothing stores it;
// runs that share both are listed together, newest project first.
// ponytail: the key is the path as recorded, so one file reached by two spellings makes two projects.
// Runs from before the data file was recorded are told apart by the table's size instead.
const projectKey = (r) => `${r.data ?? `${r.rows}x${r.features}`}\n${r.target ?? ''}`;
const PLANNER_SHORT = { fake: 'Offline', claude: 'Claude Code', codex: 'Codex', openai: 'OpenAI' };
const MODEL_NAMES = { hist_gbdt: 'Gradient boosting', rf: 'Random forest', logreg: 'Logistic regression', ridge: 'Ridge regression', linear_svc: 'Linear SVM' };
// A run is titled by what it found: the winning model, in words. 'rf(n_estimators=200)' -> 'Random forest'.
const modelName = (label) => MODEL_NAMES[String(label).split('(')[0]] ?? label;
const when = (ms) => new Date(ms).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
// Short enough for the sidebar: the time for a run from today, the date for an older one.
const whenShort = (ms) => (new Date(ms).toDateString() === new Date().toDateString()
  ? new Date(ms).toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })
  : new Date(ms).toLocaleDateString(undefined, { month: 'short', day: 'numeric' }));

function renderRuns() {
  const rows = state.runs.filter((r) => r.dir !== state.live?.dir);
  if (state.live) rows.unshift(state.live);
  const projects = new Map();
  for (const r of rows) projects.set(projectKey(r), [...(projects.get(projectKey(r)) ?? []), r]);
  const onScreen = state.view === 'run' ? state.run : null;

  runList.innerHTML = [...projects.values()].map((runs) => {
    const items = runs.map((r) => {
      const planner = PLANNER_SHORT[String(r.planner ?? '').split(':')[0]] ?? '';
      if (r === state.live) {
        return `<li class="live"><button data-action="open-live" ${onScreen === r ? 'aria-current="true"' : ''}>
          <span class="t">${r.running ? 'Searching' : r.error ? 'Failed' : 'Finishing'}</span>
          <span class="s">${esc(['Now', planner].filter(Boolean).join(' · '))}</span>
          <span class="v">${r.running ? `${r.experiments.length} tried` : ''}</span></button></li>`;
      }
      const score = r.winner ? `${fmt(r.holdout ? r.holdout.score : r.winner.score)}` : 'no model';
      const current = onScreen?.dir === r.dir && onScreen !== state.live;
      return `<li><button data-action="open-run" data-dir="${esc(r.dir)}" ${current ? 'aria-current="true"' : ''}
        title="${esc(`${when(r.mtime)}. ${r.winner ? `${r.winner.model}, ${r.holdout ? 'holdout' : 'cross-validated'} score` : 'No candidate produced a score'}`)}">
        <span class="t">${esc(r.winner ? modelName(r.winner.model) : 'No model')}</span>
        <span class="s">${esc([whenShort(r.mtime), planner].filter(Boolean).join(' · '))}</span>
        <span class="v">${esc(r.winner ? score : '')}</span></button></li>`;
    });
    const p = runs[0];
    return `<li><h3 class="project" title="${esc(p.data ?? 'These runs did not record their data file')}"><code>${esc(p.target ?? '?')}</code> from ${esc(tableName(p))}</h3>
      <ul class="runs">${items.join('')}</ul></li>`;
  }).join('') || '<li class="runs-empty">Finished runs appear here.</li>';
}

// ------------------------------------------------------------------ render + events

function render() {
  main.innerHTML = state.view === 'run' && state.run ? renderRun(state.run) : renderNew();
  renderRuns();
  syncChat();
}

async function refreshRuns() {
  state.runs = await api.listRuns();
  renderRuns();
}

const errText = (err) => String(err?.message || err).replace(/^Error invoking remote method '[^']+': (Error: )?/, '');

function fail(err) {
  state.form.busy = false;
  state.form.error = errText(err);
  render();
}

async function setData(data) {
  const f = state.form;
  Object.assign(f, { data, columns: [], review: null, error: null, busy: 'columns', allow: new Set() });
  render();
  try {
    const res = await api.columns(data);
    Object.assign(f, { columns: res.columns, nRows: res.n_rows, busy: false });
    f.target = res.columns.includes('target') ? 'target' : res.columns[res.columns.length - 1];
    f.groupCol = f.timeCol = res.columns.find((c) => c !== f.target) ?? '';
    render();
  } catch (err) { fail(err); }
}

function runOptions() {
  const f = state.form;
  return {
    data: f.data, target: f.target, holdout: Number(f.holdout) / 100,
    groupCol: f.use === 'groups' ? f.groupCol : '', timeCol: f.use === 'time' ? f.timeCol : '',
  };
}

const actions = {
  new() { state.view = 'new'; render(); main.focus(); },
  async pick() { const p = await api.pickData(); if (p) setData(p); },
  async 'kaggle-pick'(el) {
    const f = state.form;
    const ref = el.dataset.ref;
    Object.assign(f, { busy: 'kaggle', error: null });
    f.kaggle.ref = ref;
    render();
    try {
      const tables = await api.kaggleTables(ref);
      f.busy = false;
      if (!tables.length) throw new Error(`${ref} has no CSV or Parquet files.`);
      if (tables.length === 1) { useKaggle(ref, tables[0].name); return; }
      f.kaggle.tables = tables;
      render();
    } catch (err) { f.kaggle.ref = null; fail(err); }
  },
  'kaggle-table'(el) { useKaggle(state.form.kaggle.ref, el.dataset.name); },
  async review() {
    const f = state.form;
    Object.assign(f, { busy: 'review', error: null, review: null, allow: new Set() });
    render();
    try {
      f.review = await api.review(runOptions());
      f.busy = false;
      render();
    } catch (err) { fail(err); }
  },
  async start() {
    const f = state.form;
    try {
      const { dir } = await api.startRun({
        ...runOptions(), planner: f.planner, budget: f.budget, maxExperiments: f.maxExperiments, allow: [...f.allow],
      });
      state.live = { dir, running: true, target: f.target, data: f.data, profile: null, status: 'Setting rows aside and profiling the data', experiments: [] };
      if (chat.working === '') chat.working = dir;   // the set-up conversation is now this run's
      state.run = state.live;
      state.view = 'run';
      state.expanded.clear();
      render();
    } catch (err) { fail(err); }
  },
  async stop() { state.live.stopping = true; state.live.status = 'Stopping after the current step, then packaging the best so far'; render(); await api.stopRun(); },
  report() { api.openReport(state.run.dir); },
  reveal() { api.reveal(state.run.dir); },
  toggle(el) {
    const id = Number(el.dataset.id);
    if (!state.expanded.delete(id)) state.expanded.add(id);
    render();
  },
  'open-live'() { state.run = state.live; state.view = 'run'; render(); },
  async 'open-run'(el) {
    try {
      state.run = fromRecord(await api.readRun(el.dataset.dir), el.dataset.dir);
      state.view = 'run';
      state.expanded.clear();
      render();
      main.scrollTop = 0;
    } catch (err) { state.view = 'new'; fail(err); }
  },
};

document.addEventListener('click', (e) => {
  const el = e.target.closest('[data-action]');
  if (el && !el.disabled) actions[el.dataset.action]?.(el);
});

// Kept in state as it is typed, so a re-render from a live run does not wipe it.
main.addEventListener('input', (e) => { if (e.target.name === 'q') state.form.kaggle.query = e.target.value; });

main.addEventListener('submit', async (e) => {
  if (e.target.id !== 'kaggle-form') return;
  e.preventDefault();
  const f = state.form;
  const query = String(new FormData(e.target).get('q') || '').trim();
  if (!query || f.busy) return;
  f.kaggle = { query, results: null, ref: null, tables: null };
  Object.assign(f, { busy: 'kaggle', error: null });
  render();
  try {
    f.kaggle.results = await api.kaggleSearch(query);
    f.busy = false;
    render();
  } catch (err) { fail(err); }
});

main.addEventListener('change', (e) => {
  const f = state.form;
  const el = e.target;
  if (el.dataset.allow) {
    if (el.checked) f.allow.add(el.dataset.allow); else f.allow.delete(el.dataset.allow);
    return;
  }
  if (el.name === 'use') { f.use = el.value; f.review = null; render(); return; }
  const field = el.dataset.field;
  if (!field) return;
  if (field === 'sample') { if (el.value) setData(`demo:${el.value}`); return; }
  f[field] = el.value;
  // Anything that changes which rows or columns the run sees makes the review stale.
  if (['target', 'groupCol', 'timeCol', 'holdout'].includes(field)) { f.review = null; render(); }
});

api.onRunEvent(async (ev) => {
  const live = state.live;
  if (!live) return;
  if (ev.event === 'start') {
    Object.assign(live, {
      profile: ev.profile, metric: ev.metric, planner: ev.planner, validation: ev.validation, limits: ev.limits,
      budget: { elapsed_s: 0, experiments: 0, tokens: 0 }, startedAt: Date.now(), winnerId: null,
    });
  } else if (ev.event === 'experiment') {
    live.experiments.push(ev.record);
    live.budget = ev.budget;
    live.startedAt = Date.now() - ev.budget.elapsed_s * 1000;
  } else if (ev.event === 'status') {
    if (!live.stopping) live.status = ev.text;
  } else if (ev.event === 'exit') {
    live.running = false;
    if (ev.code === 0) {
      const finished = fromRecord(await api.readRun(ev.dir), ev.dir);
      const showing = state.run === live;
      state.live = null;
      if (showing) state.run = finished;
      await refreshRuns();
    } else {
      live.error = `The run stopped with an error: ${ev.message}`;
      live.status = 'Failed';
    }
  }
  if (state.run === live || ev.event === 'exit') render(); else renderRuns();
});

// Between events, keep the clock moving without re-rendering the page.
setInterval(() => {
  const live = state.live;
  if (!live?.running || !live.startedAt || state.run !== live) return;
  const el = main.querySelector('[data-meter="time"]');
  if (el) el.textContent = `${Math.round((Date.now() - live.startedAt) / 1000)} of ${live.limits.budget_s} s`;
}, 1000);

// ------------------------------------------------------------------ chat
// Every chat belongs to a thread. A run has its own conversation, and the panel shows the one for
// the run on screen. On the New run screen it is the conversation about the run being set up,
// which moves into the run when it starts. The main process holds every transcript; this is a view of one.
// The panel's markup lives in index.html, so a half-typed message survives every re-render.

const AGENT_NAMES = { claude: 'Claude Code', codex: 'Codex' };
const AGENT_NOTES = {
  claude: 'Claude Code runs in auto mode: it edits files and runs the commands it judges safe.',
  codex: 'Codex runs sandboxed: it edits files and runs commands inside the MLAgent folder, without network access.',
};
// thread: the run folder whose conversation is shown, '' for the run being set up.
// working: the thread the agent is busy in, null while it is idle.
const chat = { thread: null, agent: 'claude', items: [], working: null, stopping: false };
const chatLog = document.getElementById('chat-log');
const chatInput = document.getElementById('chat-input');
const chatSend = document.getElementById('chat-send');
const chatAgent = document.getElementById('chat-agent');

// Just enough Markdown for agent replies: fenced code, inline code, bold, paragraphs. Escaped first.
function md(text) {
  return String(text).split(/```[^\n]*\n?([\s\S]*?)```/g).map((part, i) => (i % 2
    ? `<pre><code>${esc(part.replace(/\n$/, ''))}</code></pre>`
    : esc(part).replace(/`([^`\n]+)`/g, '<code>$1</code>').replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>')
      .split(/\n{2,}/).filter((p) => p.trim()).map((p) => `<p>${p.trim().replace(/\n/g, '<br>')}</p>`).join(''))).join('');
}

function renderChat() {
  const here = chat.working === chat.thread;
  const elsewhere = chat.working !== null && !here;
  const items = chat.items.map((m) => {
    if (m.kind === 'user') return `<li class="msg user">${esc(m.text)}</li>`;
    if (m.kind === 'tool') return `<li class="msg tool" title="${esc(m.text)}">${esc(m.text)}</li>`;
    if (m.kind === 'error') return `<li class="msg error" role="alert">${esc(m.text)}</li>`;
    if (m.kind === 'note') return `<li class="msg note">${esc(m.text)}</li>`;
    return `<li class="msg agent">${md(m.text)}</li>`;
  });
  if (here) items.push(`<li class="msg note busy">${chat.stopping ? 'Stopping' : `${AGENT_NAMES[chat.agent]} is working`}</li>`);
  if (elsewhere) items.push('<li class="msg note">The agent is working in another conversation. It takes one message at a time.</li>');
  chatLog.innerHTML = items.join('') || (chat.thread
    ? `<li class="chat-empty"><p>Ask ${AGENT_NAMES[chat.agent]} about this run. “Why did this model win?” works.</p>
        <p>This conversation is saved with the run. Asking for something different starts a new run beside it.</p></li>`
    : `<li class="chat-empty"><p>Ask ${AGENT_NAMES[chat.agent]} about the run you are setting up: which column to predict, or how to split the rows.</p>
        <p>This conversation moves into the run when you start it.</p></li>`);
  chatLog.scrollTop = chatLog.scrollHeight;
  chatSend.textContent = here ? 'Stop' : 'Send';
  chatSend.classList.toggle('primary', !here);
  chatSend.disabled = chat.stopping || elsewhere;
  document.getElementById('chat-note').textContent = AGENT_NOTES[chat.agent];
  document.getElementById('chat-scope').textContent = chat.thread ? 'About this run' : 'About the run you are setting up';
}

// What the agent is told about the thread with every message: the setup, and the results so far.
function threadContext() {
  const r = state.view === 'run' ? state.run : null;
  if (!r) {
    const f = state.form;
    if (!f.data) return 'No table has been chosen yet.';
    return [`Table: ${f.data} (${plural(f.nRows, 'row')}; columns: ${f.columns.join(', ')}).`,
      `Column to predict: ${f.target || 'not chosen'}. Holdout: ${f.holdout}% of rows.`,
      f.use === 'groups' ? `Rows are grouped by ${f.groupCol}; the model must work on unseen groups.` : '',
      f.use === 'time' ? `Rows are ordered by ${f.timeCol}; the model must predict the future.` : '',
      f.review ? `The gate will keep these columns out of training: ${f.review.profile.excluded.join(', ') || 'none'}.` : '',
    ].filter(Boolean).join('\n');
  }
  const lines = [`Predicting ${r.target} from ${r.data ?? tableName(r)}.`];
  if (!r.profile) return [...lines, `The run has just started: ${r.status}.`].join('\n');
  const m = r.metric;
  lines.push(`${r.profile.task}; ${plural(r.profile.n_rows, 'row')} in the search, ${r.validation.holdout_rows} held out. ${r.validation.cv}, ${r.validation.folds} folds, scored by ${metricName(m)}. Planned by ${plannerName(r.planner)}.`,
    `Kept out of training: ${r.profile.excluded.join(', ') || 'no columns'}.`,
    r.running ? `The run is still in progress: ${r.status || 'working'}.` : r.error ? r.error : stopSentence(r.stopReason),
    'Experiments so far:');
  // ponytail: the first 60 experiments; run.json has the rest once the run finishes.
  for (const e of r.experiments.slice(0, 60)) {
    const result = e.status === 'ok' ? `${fmt(show(e.score, m))} ±${fmt(e.score_std)}`
      : e.status === 'rejected' ? `rejected by the gate: ${e.rejection_reasons[0]}` : `failed to fit: ${e.error}`;
    lines.push(`${e.id}. ${e.label}${e.stage === 'baseline' ? ' (baseline)' : ''}: ${result}${e.id === r.winnerId ? ' (winner)' : ''}`);
  }
  if (r.holdout) lines.push(`The winner scored ${fmt(r.holdout.score)} on the ${plural(r.holdout.rows, 'row')} held out. That is the score to quote.`);
  else if (!r.running && r.winnerId != null) lines.push('No rows were held out, so there is no unbiased score.');
  return lines.join('\n');
}

// Show the conversation that belongs to what is on screen. Called on every render.
async function syncChat() {
  const thread = (state.view === 'run' && state.run?.dir) || '';
  if (thread === chat.thread) return;
  chat.thread = thread;
  chat.items = [];
  const saved = await api.chatLoad(thread);
  if (thread !== chat.thread) return;   // the user moved on while this loaded
  chat.items = saved.items;
  if (saved.agent) chatAgent.value = chat.agent = saved.agent;
  renderChat();
}

async function sendChat() {
  const text = chatInput.value.trim();
  if (!text || chat.working !== null) return;
  chat.working = chat.thread;
  chatInput.value = '';
  renderChat();
  try {
    await api.chatSend({ agent: chat.agent, text, thread: chat.thread, about: threadContext() });
  } catch (err) {
    chat.working = null;
    chatInput.value = text;
    chat.items.push({ kind: 'error', text: errText(err) });
    renderChat();
  }
}

Object.assign(actions, {
  'chat-new'() {
    if (chat.working !== null || !chat.items.length) return;
    if (chat.thread && !confirm('Clear the conversation saved with this run?')) return;
    api.chatNew(chat.thread);
    chat.items = [];
    renderChat();
    chatInput.focus();
  },
  'chat-toggle'() {
    document.body.classList.toggle('chat-hidden');
    if (!document.body.classList.contains('chat-hidden')) chatInput.focus();
  },
});

document.getElementById('chat-form').addEventListener('submit', (e) => {
  e.preventDefault();
  if (chat.working !== chat.thread) { sendChat(); return; }
  chat.stopping = true;
  renderChat();
  api.chatStop();
});

chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); sendChat(); }
});

// Switching agents keeps the transcript; the main process notes the switch on the next message.
chatAgent.addEventListener('change', () => { chat.agent = chatAgent.value; renderChat(); });

api.onChatEvent((ev) => {
  if (ev.kind === 'done') {
    chat.working = null;
    chat.stopping = false;
    refreshRuns();   // the agent may have started a run
  } else if (ev.thread === chat.thread) {
    chat.items.push({ kind: ev.kind, text: ev.text });
  }
  renderChat();
});

render();
refreshRuns();
