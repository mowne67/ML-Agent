// Renderer. Plain DOM, no framework: one state object, render functions that return
// HTML strings, and delegated event handlers. Every value that came from data or a
// model goes through esc() before it reaches innerHTML.
const api = window.mlagent;
const main = document.getElementById('main');

// The longer story behind a line on the page. index.html holds the one popover that shows it.
const hint = (text) => `<button type="button" class="why" popovertarget="hint" data-hint="${esc(text)}" aria-label="Explain">?</button>`;
document.addEventListener('click', (e) => { const b = e.target.closest?.('[data-hint]'); if (b) $('hint').textContent = b.dataset.hint; }, true);
const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const basename = (p) => (p ? (p.startsWith('demo:') ? `${p.slice(5).replace(/_/g, ' ')} sample` : p.split(/[\\/]/).pop()) : 'an unrecorded file');
const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? '' : 's'}`;
// Runs from before the data file was recorded are named by the table's size.
const tableName = (r) => (r.data ? basename(r.data) : r.rows ? `a table of ${plural(r.rows, 'row')}` : 'an unrecorded file');
const size = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`);
const kaggleRef = (data) => data.slice(7).split('/').slice(0, 2).join('/');   // kaggle:owner/dataset/file -> owner/dataset
const ICONS = {
  overview: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  features: '<path d="M3 6h9m5 0h4M3 12h3m5 0h10M3 18h11m5 0h2"/><circle cx="14.5" cy="6" r="2.5"/><circle cx="8.5" cy="12" r="2.5"/><circle cx="16.5" cy="18" r="2.5"/>',
  code: '<path d="m7 6-5 6 5 6m10-12 5 6-5 6M14 3l-4 18"/>',
  replay: '<path d="M3 5v5h5M3 10a9 9 0 1 1 2 8M12 7v5l3 2"/>',
  production: '<path d="m3 11 9-8 9 8M6 9v12h12V9m-9 5h6m-6 3h6"/>',
  cube: '<path d="m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5"/>',
  edit: '<path d="M16 4l4 4M4 20l4-1L21 6a2.8 2.8 0 0 0-4-4L4 15z"/>',
  lab: '<path d="M8 3h8M10 3v6L3.8 18.5A1.6 1.6 0 0 0 5.2 21h13.6a1.6 1.6 0 0 0 1.4-2.5L14 9V3M7.5 13h9"/>',
  run: '<circle cx="12" cy="12" r="9"/><path d="m10 8 6 4-6 4z"/>',
  branch: '<circle cx="6" cy="5" r="2.5"/><circle cx="6" cy="19" r="2.5"/><circle cx="18" cy="5" r="2.5"/><path d="M6 8v8m12-8c0 7-12 1-12 8"/>',
  chat: '<path d="M20 14a4 4 0 0 1-4 4H9l-5 3V7a4 4 0 0 1 4-4h8a4 4 0 0 1 4 4Z"/>',
  trash: '<path d="M4 7h16M10 11v6m4-6v6M6 7l1 14h10l1-14M9 7V3h6v4"/>',
  file: '<path d="M6 3h8l5 5v13H5V3zM14 3v6h5M9 13h6m-6 4h4"/>',
  next: '<path d="m9 6 6 6-6 6"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  table: '<rect x="4" y="3" width="16" height="18" rx="3"/><path d="M4 9h16M4 15h16M10 9v12"/>',
  upload: '<path d="M12 16V4m-4 4 4-4 4 4M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  clusters: '<circle cx="7" cy="7" r="2"/><circle cx="6" cy="16" r="2"/><circle cx="15" cy="9" r="2"/><circle cx="17" cy="17" r="2"/><path d="m9 7 4 2M8 16l7 1"/>',
  bars: '<path d="M5 20V10m7 10V4m7 16V8"/>',
  trend: '<path d="M3 18 8 12l5 3 8-11M3 21h18"/>',
  spark: '<path d="m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5Z"/>',
  search: '<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>',
  archive: '<path d="M3 4h18v5H3zM5 9v11h14V9M10 13h4"/>',
};
const icon = (name) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ICONS.table}</svg>`;

const PLANNERS = { optuna:'Optuna · Bayesian sweep with fold pruning', fake: 'Offline sequence, no account needed', claude: 'Claude Code', codex: 'Codex', opencode: 'OpenCode', llm: 'OpenAI API' };
const STOPS = {
  goal_reached: 'The validation score reached the approved target.',
  queue_complete: 'All queued experiments have been processed.',
  max_experiments: 'Used every experiment in the budget.',
  budget: 'Ran out of time.',
  token_budget: 'Ran out of planner tokens.',
  no_improvement: 'Stopped after several experiments in a row without improvement.',
  planner_exhausted: 'The planner had nothing left worth trying.',
  consecutive_rejections: 'Stopped after the gate rejected three plans in a row.',
  stopped_by_user: 'You stopped this run. Everything measured before the stop was kept.',
};
// Ordinary endings. Any other reason is worth reading before the score is trusted.
const ROUTINE_STOPS = new Set([undefined, null, 'goal_reached', 'queue_complete', 'max_experiments', 'budget', 'token_budget', 'no_improvement', 'planner_exhausted']);

const remembered = (key, fallback) => { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } };
const remember = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* a convenience only */ } };

// A refusal or a failure is said in the window and stays until it is dismissed. The system's own box stopped the whole app.
function notice(text) {
  const box = document.getElementById('toasts') || Object.assign(document.createElement('div'), { id: 'toasts', role: 'alert' });
  // An open dialog makes the rest of the window inert, so the notice goes inside it.
  (document.querySelector('dialog:modal') || document.body).append(box);
  // The same notice is not stacked, and three are the most kept.
  [...box.children].forEach((p, i, all) => { if (p.firstChild.data === String(text) || i < all.length - 2) p.remove(); });
  const p = document.createElement('p'), close = Object.assign(document.createElement('button'), { className: 'btn quiet icon', textContent: '×', ariaLabel: 'Dismiss', title: 'Dismiss' });
  close.onclick = () => p.remove();
  p.append(String(text), close);
  box.append(p);
}
window.alert = notice;
// A notice outlives the dialog it was shown in.
document.addEventListener('close', () => { const box = document.getElementById('toasts'); if (box?.childElementCount) document.body.append(box); }, true);

// What a new setup starts with. Settings changes these; a setup in progress keeps its own.
const RUN_DEFAULTS = { planner: 'fake', holdout: 20, budget: 300, maxExperiments: 14, ensemble: true, reuse: true };
const runDefaults = () => ({ ...RUN_DEFAULTS, ...remembered('mlagent.runs', {}) });

function newForm() {
  return {
    step: 0, task: 'supervised', data: null, columns: [], nRows: 0, target: '', targetTask: '', positive: '', use: 'rows', groupCol: '', timeCol: '',
    model: '', ...runDefaults(),
    review: null, allow: new Set(), busy: false, error: null,
    kaggle: { query: '', results: null, ref: null, tables: null },   // ref: the dataset being opened
  };
}

const state = {
  view: 'new',
  form: newForm(),
  run: null,               // view model of the run on screen, live or finished
  live: null,              // view model of the run in progress, if any
  queued: [],              // view models of the runs waiting for it, next one first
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
// A 95% bootstrap interval over validation rows, in the scorer's own sign.
const span = (pair, m) => (pair ? pair.map((v) => show(v, m)).sort((a, b) => a - b).map(fmt).join(' – ') : '');
const capital = (s) => s[0].toUpperCase() + s.slice(1);
// Only the digits an error of this size supports: 0.7695 give or take 0.05 reads 0.77.
const rounded = (v, err, extra = 0) => (err > 0 ? v.toFixed(Math.min(10, Math.max(0, Math.ceil(-Math.log10(err))) + extra)) : fmt(v));
// One number stands for a run everywhere: the held-out score when there is one, otherwise cross-validation.
function headline({ holdout: h, winner }) {
  const score = h ? h.score : winner.score;
  // A perfect holdout has no spread to measure. By the rule of three it is still only sure to about 3 in its rows.
  const err = h?.interval ? (h.interval[1] - h.interval[0]) / 2 || 3 / h.rows : winner.score_std;
  return { score, err, text: rounded(score, err), kind: h ? 'Holdout' : 'CV' };
}
const brief = (v) => (+v.toPrecision(3)).toLocaleString();
const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 10 ? v.toFixed(2) : v.toFixed(4));

// 'kind:model:effort'. OpenCode model ids can hold colons themselves (ollama/qwen3:27b).
function plannerParts(p) {
  const parts = String(p || '').split(':');
  const model = parts.slice(1, -1).join(':') || parts[1];
  return { kind: parts[0], model: model && model !== 'default' ? model : '' };
}

function plannerName(p) {
  const { kind, model } = plannerParts(p);
  if (kind === 'manual') return 'an experiment queue';
  if (kind === 'optuna') return 'Optuna TPE';
  if (kind === 'fake') return 'the offline sequence';
  if (kind === 'claude') return model ? `Claude Code (${model})` : 'Claude Code';
  if (kind === 'codex') return model ? `Codex (${model})` : 'Codex';
  if (kind === 'opencode') return model ? `OpenCode (${model})` : 'OpenCode';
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
      ask: 'Would you know this value when you predict? If not, it is a leak.',
      allow: 'Yes, it is known in advance. Use it.',
    };
  }
  const kind = prof.columns?.[c]?.kind;
  if (kind && (prof.identifiers || []).includes(c)) {
    return { why: `${kind === 'date' ? 'Dates' : 'Free text'} that hardly repeat, so they say nothing about new rows as they stand.`, ask: '', allow: null };
  }
  if ((prof.identifiers || []).includes(c)) {
    return { why: 'Different on every row, like an ID.', ask: '', allow: 'Use it anyway.' };
  }
  return { why: 'The same on every row, so it cannot help.', ask: '', allow: null };
}

const TARGET_TASKS = [['', 'Whatever its values suggest'], ['classification', 'Categories'], ['regression', 'A number']];

// What the check left out or guessed about the target, for the person to confirm.
function targetNotes(prof, f) {
  const once = Object.entries(prof.class_balance || {}).filter(([, rows]) => rows === 1).map(([name]) => `“${name}”`);
  return [
    prof.blank_targets ? `${plural(prof.blank_targets, 'row')} ${prof.blank_targets === 1 ? 'has' : 'have'} no ${prof.target} and ${prof.blank_targets === 1 ? 'is' : 'are'} left out.` : '',
    ...Object.entries(prof.blanks || {}).map(([c, n]) => `${c}: ${plural(n, 'blank cell')} ${n === 1 ? 'counts' : 'count'} as missing.`),
    ...Object.entries(prof.columns).filter(([, v]) => v.numbers_as_text).map(([c]) => `${c} is mostly numbers kept as text. Convert it in Data, under Quality.`),
    once.length ? `${once.slice(0, 3).join(', ')}${once.length > 3 ? ` and ${once.length - 3} more` : ''} ${once.length === 1 ? 'appears' : 'appear'} in one row only, too few to learn.` : '',
    !f.targetTask && prof.classes?.length > 4 && prof.classes.every((c) => typeof c === 'number')
      ? 'Every value is its own category. For amounts or ratings, choose “A number” under Edit target.' : '',
  ].filter(Boolean);
}

// Of two classes, the one the run is asked to catch. The second counts unless the first is chosen,
// and a choice the checked table no longer holds is dropped.
function caughtOutcome(f) {
  const names = f.review?.outcomes || [];
  return names.includes(f.positive) ? f.positive : names[1] ?? '';
}

function outcomeField(f) {
  const names = f.review.outcomes || [];
  if (names.length !== 2) return '';
  return `<label class="field"><span>Outcome to catch</span><span class="with-why"><select data-field="positive" aria-label="Outcome to catch">${studioOptions(names.map((n) => [n, n]), caughtOutcome(f))}</select>${hint('Average precision, the cut-off in Diagnose and the chance in Try it are about this outcome. The other scores treat both alike.')}</span></label>`;
}

function taskSentence(prof) {
  if (prof.task === 'classification') {
    const k = (prof.classes || []).length;
    const skew = prof.imbalance_ratio > 3 ? ` The largest is ${prof.imbalance_ratio} times the smallest.` : '';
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
    out.push(`Uses ${modelName(plan.model)} where the leader uses ${modelName(lead.model)}`);
  } else {
    const keys = new Set([...Object.keys(lead.hyperparams), ...Object.keys(plan.hyperparams)]);
    for (const k of [...keys].sort()) {
      const a = lead.hyperparams[k];
      const b = plan.hyperparams[k];
      if (a !== b) out.push(`${k} ${b ?? 'default'}, leader has ${a ?? 'default'}`);
    }
  }
  if (plan.network && lead.network && networkText(plan.network) !== networkText(lead.network)) {
    out.push(`Layers ${networkText(plan.network)}, leader has ${networkText(lead.network)}`);
  }
  if (plan.network && lead.network && plan.network.early_stopping !== lead.network.early_stopping) {
    out.push(plan.network.early_stopping ? 'Stops early; the leader trains to the end' : 'Trains to the end; the leader stops early');
  }
  const words = {
    scale: { standard: 'scales numeric features', none: 'leaves numeric features unscaled' },
    encode_categorical: { onehot: 'one-hot encodes categories', ordinal: 'encodes categories as integers' },
    impute_numeric: { median: 'fills missing numbers with the median', mean: 'fills missing numbers with the mean' },
    encode_text: { words: 'reads text as words', characters: 'reads text as pieces of words', embeddings: 'reads text by meaning', undefined: 'reads text its own way' },
  };
  for (const [f, w] of Object.entries(words)) {
    if (lead[f] !== plan[f]) out.push(`This ${w[plan[f]]}; the leader ${w[lead[f]]}`);
  }
  if ((plan.balance||'none') !== (lead.balance||'none')) out.push(`Class balance ${plan.balance||'none'} vs ${lead.balance||'none'}`);
  const own = (plan) => (plan.features || []).map((f) => f.name);
  const added = own(plan).filter((n) => !own(lead).includes(n)), gone = own(lead).filter((n) => !own(plan).includes(n));
  if (added.length) out.push(`Also computes ${added.join(', ')}`);
  if (gone.length) out.push(`Does without ${gone.join(', ')}, which the leader computes`);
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
    partitions:r.partitions, replay:r.replay, packageBytes:r.package_bytes, queue: r.queue, goals: r.goals || r.queue, rounds: r.rounds, round: r.round, paused: r.paused, selection: r.selection, parent: r.parent, datasetId: r.dataset_id, hasRecipe: r.hasRecipe, dir, running: false, savedStatus: r.status, data: r.config?.data, target: r.profile.target, profile: r.profile,
    metric: r.config.metric, planner: r.planner,
    validation: { cv: v.cv, folds: v.folds, holdout_rows: v.holdout_rows ?? 0 },
    limits: { ...(r.limits || { budget_s: r.config.budget_s, max_experiments: r.config.max_experiments }), max_tokens: r.planner_tokens ? (r.limits || r.config).max_tokens : 0 },
    budget: { elapsed_s: r.elapsed_s, experiments: r.experiments.filter((e) => e.status !== 'rejected' && e.stage !== 'ensemble').length, tokens: r.planner_tokens || 0 },
    experiments: r.experiments, winnerId: ['searching','finalizing'].includes(r.status) ? null : r.winner?.id ?? null, stopReason: r.stop_reason,
    selectedFeatures:r.selected_features, ensemble: r.ensemble, holdout: r.holdout ?? null, importances: r.importances || [], words: r.words, status: null, error: null,
    caught: r.caught, split: r.split, rows: r.rows, features: r.features, config: r.config, range: r.range,
  };
}

// A new run trains now, or waits in the queue while another one does.
function launched({ queued, separate, ...info }) {
  if (separate) info.status = `Training as a new run, because ${separate}`;
  const run = { profile: null, experiments: [], threadOwner: threadOwner(info.project), ...info, running: !queued, waiting: !!queued };
  if (queued) {
    state.queued.push(run);
    const { target, data, status, planner, metric, queue } = run;
    if (!run.held) api.describeQueued(run.dir, { target, data, status, planner, metric, queue, thread: run.threadOwner.id }).catch(console.error);
  } else state.live = run;
  renderRuns();
  return run;
}
const queuedRun = (dir) => state.queued.find((r) => r.dir === dir);
// Runs kept from before a restart wait for the person. The others start by themselves, in order.
const heldRuns = (id = project.id) => state.queued.filter((r) => r.held && r.project === id);
function releaseQueue(id) {   // of one project, or of all of them
  for (const r of state.queued) if (!id || r.project === id) r.held = false;
  return api.startQueue(id);
}
const startsAt = (run) => state.queued.filter((r) => !r.held).indexOf(run);

function leaderOf(run) {
  const ok = run.experiments.filter((e) => e.status === 'ok');
  if (run.winnerId != null) return ok.find((e) => e.id === run.winnerId) ?? null;
  const eligible = ok.filter(e=>e.meets_goals !== false);
  return (eligible.length ? eligible : ok).reduce((best, e) => (!best || e.score > best.score ? e : best), null);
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
  setData(`kaggle:${ref}/${name}`);
}

function sampleChoices(busy) {
  const off = busy ? 'disabled' : '';
  const samples = [
    ['breast_cancer', 'Breast cancer', 'Binary classification', 'clusters', 569, 30],
    ['wine', 'Wine', 'Multiclass classification', 'bars', 178, 13],
    ['diabetes', 'Diabetes', 'Regression', 'trend', 442, 10],
  ];
  return `<div class="sample-grid">${samples.map(([key, name, detail, glyph, rows, features]) => `
    <button class="sample" data-action="sample" data-sample="${key}" ${off}>
      <span class="sample-symbol ${key}">${icon(glyph)}</span>
      <strong>${name}</strong><span>${detail}</span>
      <span>${rows} rows · ${features} features</span>
    </button>`).join('')}</div>`;
}

function datasetSummary(f) {
  const version = studioState().library.find(m => m.path === f.data);
  const name = version ? studioName(version) : basename(f.data);
  return `<div class="dataset-selected" data-drop><span class="file-symbol">${icon('table')}</span>
    <div><strong title="${esc(f.data)}">${esc(name)}</strong>
    <p class="dim">${plural(f.nRows, 'row')} · ${plural(f.columns.length, 'column')}${f.data.startsWith('kaggle:') ? ` · ${esc(kaggleRef(f.data))}` : ''}</p></div>
    ${f.step === 0 ? '<button class="btn primary" data-action="setup-step" data-step="1">Keep this dataset</button>' :
      `<button class="btn" data-action="studio-source">Explore in Studio</button>
      <button class="btn" data-action="setup-step" data-step="0">Change dataset</button>`}
  </div>`;
}

function renderData(f) {
  const versions = studioState().library;
  return `<section class="data-section" aria-label="Choose a dataset">
    ${f.data ? datasetSummary(f) : ''}
    ${versions.length ? `<form id="saved-dataset"><label>Project dataset
      <select name="version">${studioVersions(studioState(), versions.find(m => m.path === f.data)?.id)}</select></label>
      <button class="btn">Use dataset</button></form>` : ''}
    <div class="data-intake" data-drop>
      <canvas aria-hidden="true"></canvas>
      <span class="upload-symbol">${icon('upload')}</span>
      <h3>Drop your dataset here</h3><p>CSV, Parquet or Excel (.xlsx)</p>
      <button class="btn primary" data-action="pick">Browse files</button>
    </div>
    <details class="dataset-search" ${f.kaggle.query || f.kaggle.results || f.kaggle.tables || f.busy === 'kaggle' ? 'open' : ''}><summary><b aria-hidden="true">k</b> Search Kaggle datasets</summary>${renderKaggle(f)}</details>
    ${['forecast','text'].includes(f.task) ? '' : `<div class="section-heading samples-heading"><h3>Sample datasets</h3></div>${sampleChoices(f.busy)}`}
  </section>`;
}

const setupTitle = (f) => f.sourceRun ? 'Fork this experiment' : {supervised:'New run', forecast:'New forecast', cluster:'New clustering', text:'New text analysis'}[f.task];
const setupLabels = (f) => f.task === 'supervised' ? ['Data', 'Target', 'Start'] : ['Data', 'Settings', 'Results'];

function setupProgress(f) {
  const predict = f.task === 'supervised';
  const labels = setupLabels(f);
  const available = (predict ? f.review : f.result) ? 2 : f.data ? 1 : 0;
  const at = state.view === 'features' ? 'features' : f.step;
  const steps = labels.map((label, step) => ({ step, label, done: step < available, open: step <= available }));
  // Building features is optional, on a page of its own, so it takes no number.
  if (predict) steps.splice(2, 0, { step: 'features', label: 'Features <small>optional</small>', mark: '+', done: !!f.features, open: !!f.review });
  return `<ol class="setup-progress" aria-label="Run setup">${steps.map(({ step, label, mark = step + 1, done, open, here = step === at }) =>
    `<li class="${here ? 'current' : done ? 'done' : ''}">
      <button data-action="${step === 'features' ? step : 'setup-step'}" data-step="${step}" ${here ? 'aria-current="step" disabled' : open ? '' : 'disabled'}>
      <span>${done && !here ? icon('check') : mark}</span><b>${label}</b></button>
    </li>`).join('')}</ol>`;
}

function setupHeader(f) {
  // The title names the setup and the steps below it say where you are. Focus moves to the title, so it carries the step.
  return `<header class="head"><div>
    <h1 tabindex="-1" aria-description="Step: ${setupLabels(f)[f.step]}">${setupTitle(f)}</h1>
    ${f.sourceRun ? `<p class="dim">Based on ${esc(f.sourceRun)}</p>` : ''}
    ${!f.step && !f.sourceRun ? `<p class="dim">${runTasks[f.task].hint || 'Choose a dataset to train and compare models.'}</p>` : ''}
  </div>
  <div class="actions">
    ${f.step && !f.sourceRun ? `<select aria-label="Task" data-field="task">${studioOptions(Object.entries(runTasks).map(([key, task]) => [key, task.title]), f.task)}</select>` : ''}
    ${f.data ? '<button class="btn" data-action="reset-setup">Reset setup</button>' : ''}
  </div></header>
  ${setupProgress(f)}
  ${!f.step && !f.sourceRun ? taskChoices(f.task) : ''}
  ${f.busy === 'columns' ? `<p role="status" class="busy setup-notice">${f.loading.startsWith('kaggle:') ? 'Downloading ' + esc(kaggleRef(f.loading)) : 'Reading ' + esc(basename(f.loading))}…</p>` : ''}
  ${f.error ? `<p class="error" role="alert">${esc(f.error)}</p>` : ''}
  ${desk().previousSetup && !f.busy && !(f.step >= 2) ? `<div class="setup-notice"><span>Previous setup · ${esc(basename(desk().previousSetup.data))}</span>
    <button class="link" data-action="restore-setup">Restore setup</button><button class="btn quiet" aria-label="Dismiss previous setup" data-action="dismiss-setup">×</button></div>` : ''}`;
}

function renderNew() {
  const f = state.form;
  const cols = f.columns;
  const opts = (sel, skip = []) => cols.filter((c) => !skip.includes(c))
    .map((c) => `<option value="${esc(c)}" ${c === sel ? 'selected' : ''}>${esc(c)}</option>`).join('');
  const others = cols.filter((c) => c !== f.target);

  let html = `<div class="page setup-page">${setupHeader(f)}`;
  if (!f.step) return html + renderData(f) + '</div>';
  html += datasetSummary(f);
  if (f.task !== 'supervised') return html + analysisSetup(f) + '</div>';
  if (f.step === 1) {
    html += `<section class="step">
      <label class="field"><span>Column to predict</span><select data-field="target">${opts(f.target)}</select></label>
      <label class="field"><span>Predict it as</span><select data-field="targetTask">${studioOptions(TARGET_TASKS, f.targetTask)}</select></label>
      <fieldset>
        <legend>Where will this model make predictions?</legend>
        <label class="choice"><input type="radio" name="use" value="rows" ${f.use === 'rows' ? 'checked' : ''}>
          <span>On new rows like these</span>
          <span class="hint">Rows are shuffled.</span></label>
        <label class="choice"><input type="radio" name="use" value="groups" ${f.use === 'groups' ? 'checked' : ''}>
          <span>On new groups, identified by
            ${f.use === 'groups' ? `<select data-field="groupCol" aria-label="Group column">${opts(f.groupCol, [f.target])}</select>` : 'a shared column'}</span>
          <span class="hint">Keeps all rows of one customer together, for example.</span></label>
        <label class="choice"><input type="radio" name="use" value="time" ${f.use === 'time' ? 'checked' : ''}>
          <span>On future data, ordered by
            ${f.use === 'time' ? `<select data-field="timeCol" aria-label="Time column">${opts(f.timeCol, [f.target])}</select>` : 'a time column'}</span>
          <span class="hint">Trains on earlier rows and tests on the latest.</span></label>
      </fieldset>
      <div class="holdout-settings"><label class="field"><span>Rows for final check</span>
        <input type="number" data-field="holdout" min="0" max="50" step="any" required value="${esc(f.holdout)}"> %</label>
      <div class="split-preview">
        <div><span>Model search</span><span>Final check</span></div>
        <div class="split-track"><i></i></div>
        <output aria-live="polite"></output>
      </div></div>
      <div class="setup-actions"><button class="btn" data-action="setup-step" data-step="0">Back</button>
      <button class="btn primary ${f.busy === 'review' ? 'busy' : ''}" data-action="review" ${f.busy || !others.length ? 'disabled' : ''}>${f.busy === 'review' ? 'Checking the data' : f.review ? 'Continue to review' : 'Check the data'}</button></div>
      ${others.length ? '' : '<p class="error">The table needs at least one column besides the target.</p>'}
    </section>`;
  }

  if (f.step === 2) {
    const { profile: p, dev_rows: dev, holdout_rows: hold } = f.review;
    const leaks = Object.keys(p.leakage_candidates || {});
    const kinds = Object.keys(p.columns).filter((c) => p.columns[c].kind && !leaks.includes(c));
    const flagged = p.excluded.filter((c) => !leaks.includes(c) && !kinds.includes(c));
    const before = earlierRuns(f).length;
    const metrics = [...new Set([p.metric, f.metric, ...(p.task==='classification'?
      [...(p.classes?.length===2?['average_precision']:[]),'neg_log_loss','accuracy','balanced_accuracy','f1_macro','f1_weighted']:['neg_root_mean_squared_error','neg_mean_absolute_error','r2'])].filter(Boolean))];
    html += `<section class="step">
      <div class="section-heading"><h2>Predict ${esc(f.target)}</h2>
        <button class="link" data-action="setup-step" data-step="1">Edit target</button></div>
      <div class="facts">
        <p>${esc(taskSentence(p))} ${f.use === 'groups' ? 'Grouped by ' + esc(f.groupCol) : f.use === 'time' ? 'Ordered by ' + esc(f.timeCol) : 'Shuffled rows'} · ${plural(dev, 'row')} for search · ${hold ? hold.toLocaleString() + ' held out' : 'Cross-validation only'}</p>
        ${targetNotes(p, f).map((note) => `<p>${esc(note)}</p>`).join('')}
      </div>
      ${outcomeField(f)}
      ${leaks.map((c) => leakCard(p, c, f)).join('')}
      ${kinds.length ? `<h3>Dates and text</h3><ul class="flags">${kinds.map((c) => partsOffer(p, c, f)).join('')}</ul>` : ''}
      ${p.text?.length && !engines.embeddings.version ? '<p class="note"><button type="button" class="link" data-action="settings" data-section="engines">Install Text embeddings</button> to compare texts by meaning.</p>' : ''}
      ${flagged.length ? `<h3>${flagged.length === 1 ? 'One column' : `${flagged.length} columns`} will be kept out of training</h3>
        <ul class="flags">${flagged.map((c) => {
          const r = flagReason(p, c);
          return `<li><code>${esc(c)}</code><span class="dim">${esc(r.why)}</span>
            ${r.ask ? `<span class="q">${esc(r.ask)}</span>` : ''}
            ${r.allow ? `<label><input type="checkbox" data-allow="${esc(c)}" ${f.allow.has(c) ? 'checked' : ''}> ${esc(r.allow)}</label>` : ''}</li>`;
        }).join('')}</ul>`
        : leaks.length || kinds.length ? '' : '<p class="note">No leaks, IDs or constants found.</p>'}

      <h3>Feature engineering</h3>
      <div class="actions"><button class="btn" data-action="features">Feature Engineering Studio</button>
      ${f.features ? `<span>${esc(f.features.name)} · ${f.features.steps.length} derived</span><button class="link" data-action="fe-clear">Remove</button>` : '<span class="dim">Optional</span>'}</div>
      <h3>Search settings</h3>
      <div class="search-settings">
      <label class="field"><span>Selection metric · ${lowerIsBetter(f.metric||p.metric) ? 'lower' : 'higher'} is better</span><select data-field="metric">${studioOptions(metrics.map(m=>[m,metricName(m)]),f.metric||p.metric)}</select></label>
      <label class="field"><span>Planner</span><select data-field="planner">
        ${Object.entries(PLANNERS).map(([k, label]) => `<option value="${k}" ${k === f.planner ? 'selected' : ''}>${esc(label)}</option>`).join('')}
      </select></label>
      ${plannerModelField(f)}
      ${f.planner==='optuna'?`<p class="note">Allow at least five experiments. ${hint('The baseline counts toward the limit. After three completed trials, Optuna can stop weak ones between folds.')}</p>`:''}
      </div>
      <div class="search-settings">
      <label class="field"><span>Time limit in seconds</span><input type="number" data-field="budget" min="10" max="86400" step="any" required value="${esc(f.budget)}"></label>
      <label class="field"><span>Experiment limit</span><input type="number" data-field="maxExperiments" min="1" max="200" required value="${esc(f.maxExperiments)}"></label>
      </div>
      <label class="check"><input type="checkbox" data-field="ensemble" ${f.ensemble === false ? '' : 'checked'}>
        <span>Try an ensemble of the leaders<small>Used only if it beats the best single model.</small></span></label>
      ${before ? `<label class="check"><input type="checkbox" data-field="reuse" ${f.reuse === false ? '' : 'checked'}>
        <span>Start from ${before === 1 ? 'the earlier run' : `${before} earlier runs`} on this table<small>Tries the best earlier settings first.</small></span></label>` : ''}
      <p id="setup-limits" class="error" aria-live="polite"></p>
      <div class="setup-actions"><button class="btn" data-action="setup-step" data-step="1">Back</button>
        <button class="btn primary" data-action="start">Start run</button></div>
      <p id="setup-wait" class="note" hidden>Another run is training. This one waits its turn.</p>
    </section>`;
  }
  return `${html}</div>`;
}

const earlierRuns = (f) => state.runs.filter((r) => r.data === f.data && r.target === f.target && r.winner && r.status === 'completed');

// What a flagged column does to the target. Seeing it settles the question faster than a score.
function leakCard(prof, c, f) {
  const { kind, rows } = prof.evidence[c];
  const top = Math.max(...rows.map((r) => Math.abs(r[1])), 1e-12);   // means only
  const heading = { share: `Share that is ${rows[0][1]}`, common: 'Most common answer', mean: `Average ${prof.target}` }[kind];
  const cell = ([, answer, share]) => (kind === 'mean' ? [Math.abs(answer) / top, fmt(answer)]
    : [share, `${kind === 'common' ? `${answer}, ` : ''}${+(100 * share).toFixed(1)}%`]);
  const pick = (value, label, on) => `<label class="btn"><input type="radio" name="leak ${esc(c)}" data-allow="${esc(c)}" value="${value}" ${on ? 'checked' : ''}>${label}</label>`;
  return `<fieldset class="leak"><legend>Is <code>${esc(c)}</code> known before you predict ${esc(prof.target)}?</legend>
    <p class="dim">It gives the answer away almost perfectly.</p>
    <table><thead><tr><th>${esc(c)}</th><th>${esc(heading)}</th><th>Rows</th></tr></thead><tbody>${rows.map((r) => {
      const [width, text] = cell(r);
      return `<tr><th>${esc(r[0])}</th><td><span><i style="width:${(100 * width).toFixed(1)}%"></i></span>${esc(text)}</td><td>${r[3].toLocaleString()}</td></tr>`;
    }).join('')}</tbody></table>
    <div class="actions">${pick('no', 'No, leave it out', !f.allow.has(c))}${pick('yes', 'Yes, it is known in advance', f.allow.has(c))}</div></fieldset>`;
}

const PART_NAMES = { month: 'month', dayofweek: 'weekday', hour: 'hour', length: 'length', words: 'word count' };
const usesParts = (f, c) => !!f.features?.steps.some((s) => s.column === c && s.derived_only);

function partsOffer(prof, c, f) {
  const { kind, offer = [] } = prof.columns[c];
  const names = offer.map((op) => PART_NAMES[op]);
  const parts = names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names.at(-1)}` : names[0];
  const note = kind === 'text' ? '. Models learn from its words.' : prof.excluded.includes(c) ? ' that hardly repeat. Left out as they stand.' : '. Used as categories as they stand.';
  return `<li><code>${esc(c)}</code><span class="dim">${kind === 'date' ? 'Dates' : 'Free text'}${note}</span>
    ${parts ? `<label><input type="checkbox" data-parts="${esc(c)}" ${usesParts(f, c) ? 'checked' : ''}> Use the ${parts} instead</label>` : ''}</li>`;
}

// Turning the offer on writes ordinary feature steps, so the Features tab can edit them later.
function setParts(f, c, on) {
  const steps = f.review.profile.columns[c].offer.map((op) => ({ op, column: c, name: `${c} ${PART_NAMES[op]}`, derived_only: true }));
  const names = new Set(steps.map((s) => s.name));
  f.features ??= { name: 'Dates and text', steps: [], keep: 0 };
  for (const recipe of [f.features, f.featureDraft?.recipe]) {
    if (recipe) recipe.steps = [...recipe.steps.filter((s) => !names.has(s.name)), ...on ? steps : []];
  }
  if (f.featureDraft) f.featureDraft.preview = null;
  if (!f.features.steps.length && !f.features.keep) f.features = null;
}

// ------------------------------------------------------------------ run

const rowOf = (run) => state.runs.find((r) => r.dir === run.dir);
const editable = (run) => run.hasRecipe && run.config?.data;

function runActions(run, interrupted, scheduledActive) {
  if (run.waiting) return `<div class="actions">${run.held ? '<button class="btn primary" data-action="start-queue">Start the queue</button>' : ''}
    <button class="btn" data-action="cancel-queued">Remove from queue</button></div>`;
  if (run.running) {
    const canPause = run.planner === 'manual' && run.profile && !run.finalizing &&
      run.experiments.length - (run.from || 0) + run.queue.workers < run.queue.candidates.length;
    return `<div class="actions">
      ${canPause ? `<button class="btn" data-action="xp-pause" ${run.pausing || run.stopping ? 'disabled' : ''}>${run.pausing ? 'Pausing…' : 'Pause queue'}</button>` : ''}
      <button class="btn" data-action="stop" ${run.stopping || (run.planner === 'manual' && run.finalizing) ? 'disabled' : ''}>${run.stopping ? 'Stopping' : 'Stop and keep best'}</button>
    </div>`;
  }
  const row = rowOf(run);
  if (!row) return '';
  const idle = run !== state.live;   // a run that just failed is still held as the live one
  const won = run.winnerId != null;
  const item = (action, label) => `<button class="btn" data-action="${action}">${label}</button>`;
  return `<div class="actions run-tools">
    ${won ? '<button class="btn primary" data-action="prod-run">Register model</button>'
      : interrupted && !scheduledActive ? '<button class="btn primary" data-action="resume">Resume run</button>' : ''}
    ${won && editable(run) && !run.replay ? '<button class="btn" data-action="more-models">Try more models</button>' : ''}
    <button class="btn" popovertarget="run-menu">More actions ${icon('down')}</button>
    <div id="run-menu" popover>
      ${item('rename-run', 'Rename')}
      ${item('star-run', row.star ? 'Remove star' : 'Star')}
      ${run.hasRecipe && run.planner !== 'manual' ? item('fork', 'Fork run') : ''}
      ${won ? `${item('second-opinion', `Ask ${chat.agent === 'claude' ? 'Codex' : 'Claude Code'} to check it`)}
        ${item('report', 'Open report')}` : ''}
      ${item('reveal', 'Show files')}
      ${idle && openProjects().length > 1 ? item('move-run', 'Move run') : ''}
      ${idle ? item('trash-run', 'Move to Trash') : ''}
      ${won && run.config?.data ? `<label>Schedule<select id="schedule" aria-label="Re-run on a schedule">
        ${studioOptions([['', 'Do not re-run'], ['daily', 'Re-run daily'], ['weekly', 'Re-run weekly']], schedules[projectKey(run)]?.every ?? '')}
      </select></label>` : ''}
    </div>
  </div>`;
}

// A finished run is one page with tabs. `run.page` names the open one; each tab keeps its own state.
function runTabs(run, page) {
  const d = page === 'evaluation' ? run.evaluation : null;
  const tab = (action, label, open) => `<button data-action="${action}" aria-pressed="${!!open}">${label}</button>`;
  return `<nav class="studio-sections" aria-label="Run">
    ${tab('run-results', 'Results', !page)}
    ${tab('evaluation', 'Diagnose', d && !d.play)}
    ${tab('ev-play', 'Try it', d?.play)}
    ${run.hasRecipe ? tab('reproduce', 'Reproduce', page === 'replay') : ''}
    ${labParents().some(r => r.dir === run.dir) ? '<button data-action="experiments" title="Branch from this run with your own or suggested candidates">Experiments ↗</button>' : ''}
    ${editable(run) ? '<button data-action="code-run" title="Open this pipeline as Python">Code ↗</button>' : ''}
    ${d?.busy === true ? '<span class="busy" role="status">Working…</span>' : ''}</nav>`;
}

function renderRun(run) {
  const prof = run.profile;
  const won = !run.running && !!run.dir && run.winnerId != null;
  const page = won ? run.page || '' : '';
  const row = rowOf(run);
  const schedule = schedules[projectKey(run)];
  const scheduledActive = schedule?.last?.running && schedule.last.dir === run.dir;
  const interrupted = ['searching', 'finalizing'].includes(run.savedStatus);
  const condition = run.running ? 'Running' : run.waiting ? 'Waiting' : run.paused ? 'Paused' : interrupted ? 'Interrupted' : won ? '' : 'Stopped';
  const target = `Predicting <code>${esc(run.target)}</code>`;
  const name = row?.name || won && row && runName(row);   // as the runs list and the open tab call it
  const facts = [name ? target : '', esc(tableName(run)), prof ? `${plural(prof.n_rows, 'row')} searched` : '',
    run.validation?.holdout_rows ? `${run.validation.holdout_rows.toLocaleString()} held out` : '',
    run.running && prof ? `planned by ${esc(plannerName(run.planner))}` : ''].filter(Boolean).join(' · ');
  const head = `<header class="head">
    <div><h1>${row?.star ? STAR : ''}${name ? esc(name) : target}</h1></div>
    ${runActions(run, interrupted, scheduledActive)}
    <div class="run-about">
      <p class="run-dataset">${icon('table')}<span>${facts}</span>${condition ? `<span class="run-state ${run.running ? 'active' : ''}">${condition}</span>` : ''}</p>
      ${runThreads(run)}
    </div>
  </header>`;

  if (run.waiting) {
    const ahead = startsAt(run);
    return `<div class="page">${head}<p class="status">${run.held ? 'Waiting until you start the queue.'
      : `Starts when the current run${ahead ? ` and ${plural(ahead, 'waiting run')} before it finish` : ' finishes'}.`}</p></div>`;
  }
  if (!prof) {
    return `<div class="page">${head}<p class="status busy">${esc(run.status)}</p>${run.error ? `<p class="error" role="alert">${esc(run.error)}</p>` : ''}</div>`;
  }
  const error = run.error ? `<p class="error" role="alert">${esc(run.error)}</p>` : '';
  const open = page === 'evaluation' ? renderEvaluation(run)
    : page === 'replay' ? `<div class="replay">${replayPanel()}</div>` : '';
  if (open) return `<div class="page">${head}${runTabs(run, page)}${error}${open}</div>`;

  return `<div class="page">${head}${won ? runTabs(run, page) : run.running ? renderLive(run) : renderProgress(run)}${error}
    ${schedule ? `<p class="note">Next scheduled run ${esc(when(schedule.next))}.
      ${esc(schedule.last?.text || '')}
      ${schedule.last?.dir ? `<button class="btn" data-action="open-run" data-dir="${esc(schedule.last.dir)}">Open latest scheduled run</button>` : ''}</p>${pastOutcomes(schedule)}` : ''}
    ${won ? renderVerdict(run) : ''}
    ${run.round ? `<p class="note">${run.round.paused ? 'Paused' : 'Interrupted'} while trying more models. ${run.round.added ? plural(run.round.added, 'new model') + ' saved. ' : ''}The result below is unchanged.
      <button class="btn" data-action="resume">Resume</button></p>` : ''}
    ${run.paused ? '<p class="note">Paused. Resume to continue the queue.</p>' : ''}
    ${run.queue ? experimentProgress(run) : ''}
    ${renderLedger(run)}
    ${won ? renderMix(run) : ''}
    ${featureSummary(run)}
    ${renderParent(run)}
    <div class="lower">${renderKeptOut(prof)}${run.running ? '' : renderImportances(run)}${renderWords(run)}</div>
  </div>`;
}

const duration = (s) => (s < 90 ? `${Math.max(1, Math.round(s))} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);

// How many experiments are still to come and how long they should take, from the ones so far.
function outlook(run) {
  const { experiments: done, elapsed_s: spent } = run.budget;
  const each = spent / Math.max(done, 1);
  const elapsed = run.startedAt ? (Date.now() - run.startedAt) / 1000 : spent;
  const count = Math.min(run.limits.max_experiments - done, run.next?.length ?? Infinity);
  const left = Math.max(0, Math.min(count, done ? Math.floor((run.limits.budget_s - spent) / each) : count));
  return { done, left, elapsed, seconds: Math.max(0, Math.min(left * each - (elapsed - spent), run.limits.budget_s - elapsed)) };
}

function liveLine(run) {
  const { done, left, elapsed, seconds } = outlook(run);
  const rest = run.finalizing || !left ? 'finishing up' : done < 2 ? `up to ${duration(run.limits.budget_s - elapsed)} left` : `about ${duration(seconds)} left`;
  return `${done} of ${done + left} experiments done · ${duration(elapsed)} so far · ${rest}`;
}

// Is it still worth waiting? The leader, the trend, what is next, and a way out once the search goes flat.
function renderLive(run) {
  const m = run.metric, all = run.experiments, lead = leaderOf(run);
  const { left, seconds } = outlook(run);
  const line = `<p class="dim" data-meter="time" title="Limits: ${run.limits.max_experiments} experiments and ${duration(run.limits.budget_s)}">${liveLine(run)}</p>
    ${run.limits.max_tokens ? `<p class="dim">${run.budget.tokens.toLocaleString()} of ${run.limits.max_tokens.toLocaleString()} planner tokens</p>` : ''}
    <p class="status busy">${esc(run.status || 'Working')}</p>`;
  const next = !run.next ? '<p class="dim">The planner decides after each result.</p>'
    : run.next.length ? `<ol>${run.next.slice(0, 3).map((label) => `<li>${esc(modelName(label))}</li>`).join('')}</ol>${run.next.length > 3 ? `<p class="dim">and ${run.next.length - 3} more</p>` : ''}`
      : '<p class="dim">Nothing. The search is complete.</p>';
  if (!lead) return `<section class="live-run"><h2>Measuring the baseline</h2>${line}</section>`;
  const at = all.indexOf(lead), flat = all.length - Math.max(at + 1, run.from || 0);   // added models start a fresh count
  const waste = flat >= 4 && left && !run.stopping && !run.finalizing;
  return `<section class="live-run"><h2>${esc(candidateName(lead))} leads at ${rounded(show(lead.score, m), lead.score_std, 1)} <small>${esc(metricName(m))}</small></h2>
    ${line}${scoreTrail(run, lead, Math.max(all.length + left, 2))}
    <p class="live-note ${waste ? 'flat' : ''}">${waste
      ? `<span>Nothing has beaten it in ${flat} experiments.</span><button class="btn" data-action="stop">Finish now, save about ${duration(seconds)}</button>`
      : all.length < 2 || all.length === run.from ? '' : flat ? `Last improvement ${plural(flat, 'experiment')} ago.` : 'The last experiment took the lead.'}</p>
    <div class="live-next"><h3>Next up</h3>${next}</div></section>`;
}

// One poor model would squeeze all the others together, so the scale stops where scores fall far behind the middle
// of the field. What lies beyond is drawn at the edge and said in words.
function scaleFloor(ok) {
  const s = ok.map((e) => e.score).sort((a, b) => b - a), mid = s[Math.floor(s.length / 2)];
  const floor = s[0] - 4 * Math.max(s[0] - mid, ok.find((e) => e.score === s[0]).score_std || 0);
  return s.length > 3 ? floor : -Infinity;
}

// Every score in run order, with the best so far as a line. Positions are percentages, so it needs no resize handler.
function scoreTrail(run, lead, slots) {
  const m = run.metric, ok = run.experiments.map((e, i) => [e, i]).filter(([e]) => e.status === 'ok');
  const floor = scaleFloor(ok.map(([e]) => e));
  let lo = Math.min(...ok.map(([e]) => e.score).filter((v) => v >= floor)), hi = Math.max(...ok.map(([e]) => e.score));
  const pad = (hi - lo) * .12 || Math.abs(hi) * .02 || .01;
  lo -= pad; hi += pad;
  const x = (i) => `${(1.5 + (97 * i) / (slots - 1)).toFixed(2)}%`, y = (v) => `${Math.min(100, 100 - (100 * (v - lo)) / (hi - lo)).toFixed(2)}%`;
  const ticks = niceTicks(lo, hi);
  const line = (a, b, c, d, cls) => `<line class="${cls}" x1="${a}" y1="${b}" x2="${c}" y2="${d}"/>`;
  let best = null, trail = '';
  for (const [e, i] of ok) {
    if (best && e.score <= best.score) continue;
    if (best) trail += line(x(best.i), y(best.score), x(i), y(best.score), 'best') + line(x(i), y(best.score), x(i), y(e.score), 'best');
    best = { score: e.score, i };
  }
  trail += line(x(best.i), y(best.score), x(run.experiments.length - 1), y(best.score), 'best');
  return `<svg class="trail" role="img" aria-label="${esc(`${capital(metricName(m))} of each experiment so far. Best ${fmt(show(lead.score, m))}. The list below has every score.`)}">
    ${ticks.values.map((v) => `${line('0%', y(v), '100%', y(v), 'grid')}<text x="-8" y="${y(v)}" dy="4" text-anchor="end">${show(v, m).toFixed(ticks.decimals)}</text>`).join('')}
    <text x="${x(0)}" y="100%" dy="18" text-anchor="middle">1</text><text x="${x(slots - 1)}" y="100%" dy="18" text-anchor="middle">${slots}</text>
    ${trail}${ok.map(([e, i]) => `<circle class="${e === lead ? 'lead' : ''}" cx="${x(i)}" cy="${y(e.score)}" r="${e === lead ? 6 : 4.5}"><title>#${e.id} ${esc(candidateText(e))}: ${fmt(show(e.score, m))}</title></circle>`).join('')}</svg>`;
}

// The budget matters when a run ended without a model.
function renderProgress(run) {
  const L = run.limits;
  const B = run.budget;
  const meter = (label, val, max, text, key) => `<div class="meter"><span>${label} <b ${key ? `data-meter="${key}"` : ''}>${text}</b></span>
      <i><b style="width:${Math.min(100, (100 * val) / max).toFixed(1)}%"></b></i></div>`;
  return `<div class="meters">
    ${meter('Time', B.elapsed_s, L.budget_s, `${Math.round(B.elapsed_s)} of ${L.budget_s} s`, 'time')}
    ${meter('Experiments', B.experiments, L.max_experiments, `${B.experiments} of ${L.max_experiments}`)}
    ${L.max_tokens ? meter('Planner tokens', B.tokens, L.max_tokens, `${B.tokens.toLocaleString()} of ${L.max_tokens.toLocaleString()}`) : ''}
  </div>
  <p class="status">${esc(stopSentence(run.stopReason))}</p>`;
}

const SORTS = {
  score: ['Score', (e) => -e.score], speed: ['Speed', (e) => e.predict_ms_per_1k_rows ?? Infinity],
  size: ['Size', (e) => e.fold_bytes ?? Infinity], id: ['Run order', (e) => e.id],
};

function renderLedger(run) {
  const ok = run.experiments.filter((e) => e.status === 'ok');
  const lead = leaderOf(run);
  const m = run.metric;
  let x = null;
  let ticks = { values: [], decimals: 2 };
  const floor = ok.length ? scaleFloor(ok) : 0;
  if (ok.length) {
    let lo = Math.min(...ok.filter((e) => e.score >= floor).map((e) => e.score - e.score_std));
    let hi = Math.max(...ok.map((e) => e.score + e.score_std));
    if (hi - lo < 1e-9) { lo -= 0.01; hi += 0.01; }
    const pad = (hi - lo) * 0.08;
    lo -= pad; hi += pad;
    x = (v) => ((v - lo) / (hi - lo)) * 100;
    ticks = niceTicks(lo, hi);
  }
  const grid = x ? ticks.values.map((v) => `<span class="grid" style="left:${x(v).toFixed(2)}%"></span>`).join('') : '';
  const band = x && lead ? `<span class="band" style="left:${x(lead.score - lead.score_std).toFixed(2)}%;width:${(x(lead.score + lead.score_std) - x(lead.score - lead.score_std)).toFixed(2)}%"></span>` : '';

  const sort = run.sort ?? (run.running ? 'id' : 'score');
  const by = SORTS[sort][1];
  const ranked = [...ok].sort((a, b) => (by(a) < by(b) ? -1 : by(a) > by(b) ? 1 : (b === lead) - (a === lead)));
  const list = sort === 'id' ? run.experiments : [...ranked, ...run.experiments.filter((e) => e.status !== 'ok')];
  const near = (e) => lead.score - e.score <= lead.score_std;
  const ties = ok.filter(near).length > 1;
  const long = !run.running && list.length > 10;
  const shown = long && !run.all ? list.slice(0, 8) : list;
  const hidden = list.slice(8);
  const skipped = hidden.filter((e) => e.status !== 'ok').length;

  let group = '';
  const rows = shown.map((e, i) => {
    const isLead = lead && e.id === lead.id;
    const name = candidateName(e);
    const settings = e.component ? '' : xpSettings(e.plan);
    const n = sort === 'id' ? e.id : i + 1;
    const next = sort === 'id' ? '' : e.status !== 'ok' ? 'Not scored'
      : sort !== 'score' ? '' : near(e) ? (ties ? 'Too close to call' : '') : 'Further behind';
    const cut = next && next !== group ? `<li class="cut">${next}</li>` : '';
    group = next;
    const baseline = e.stage === 'baseline' ? '<span class="tag">baseline</span>' : '';
    if (e.status !== 'ok') {
      const [tag, why] = e.status === 'pruned' ? ['<span class="tag gate">pruned</span>', e.error]
        : e.status === 'rejected' ? ['<span class="tag gate">rejected by the gate</span>', e.rejection_reasons[0]]
          : ['<span class="tag err">failed to fit</span>', e.error];
      return `${cut}<li><div class="row off"><span class="n">${sort === 'id' ? n : '–'}</span>
        <span class="what"><b>${esc(name)}</b>${baseline}${tag}<small>${esc(settings)}</small><span class="why">${esc(why)}</span></span></div></li>`;
    }
    const l = x(e.score - e.score_std);
    const r = x(e.score + e.score_std);
    const score = rounded(show(e.score, m), lead.score_std, 1);   // one precision for the whole column
    const ms = e.predict_ms_per_1k_rows == null ? '—' : e.predict_ms_per_1k_rows < 10 ? e.predict_ms_per_1k_rows.toFixed(1) : Math.round(e.predict_ms_per_1k_rows).toLocaleString();
    const bytes = e.fold_bytes ? size(e.fold_bytes) : '—';
    const open = state.expanded.has(e.id);
    const word = isLead ? (run.winnerId == null ? 'leading' : 'winner') : '';
    const intro = `<p>${esc(e.plan.rationale)}</p>
      <p class="dim">#${e.id} · ${fmt(show(e.score, m))} ±${fmt(e.score_std)} across ${run.validation.folds} folds${e.interval ? ` · 95% interval over validation rows ${span(e.interval, m)}` : ''}</p>`;
    return `${cut}<li class="${isLead ? 'lead' : ''}">
      <button class="row" data-action="toggle" data-id="${e.id}" aria-expanded="${open}"
        aria-label="${esc([name, settings, word, `${metricName(m)} ${score}`, `${ms} ms per 1,000 rows`, bytes].filter(Boolean).join(', '))}">
        <span class="n">${n}</span>
        <span class="what"><b>${esc(name)}</b>${baseline}${word ? `<span class="tag win">${word}</span>` : ''}<small>${esc(settings)}</small></span>
        <span class="track">${grid}${band}${e.score < floor ? '<small class="beyond">◂ off the scale</small>' : `<i class="w" style="left:${l.toFixed(2)}%;width:${(r - l).toFixed(2)}%;--c:50%"></i>`}</span>
        <span class="score" title="${fmt(show(e.score, m))} ±${fmt(e.score_std)}">${score}</span>
        <span class="cost">${ms}</span><span class="cost">${bytes}</span></button>
      ${open ? isLead ? `<div class="detail">${intro}</div>` : renderCompare(e, lead, m, intro) : ''}</li>`;
  }).join('');

  const tickLabels = x ? ticks.values.map((v) => `<span style="left:${x(v).toFixed(2)}%">${show(v, m).toFixed(ticks.decimals)}</span>`).join('') : '';
  return `<div class="ledger-title"><h2>${plural(run.experiments.length, 'experiment')}</h2>
      ${ok.length > 1 ? `<div class="sort" role="group" aria-label="Sort experiments">${Object.entries(SORTS).map(([k, [label]]) =>
        `<button data-action="sort-ledger" data-key="${k}" aria-pressed="${k === sort}">${label}</button>`).join('')}</div>` : ''}</div>
    <div class="ledger-head"><span>Model</span><span class="ticks" aria-hidden="true">${tickLabels}</span><span>Score</span><span title="Milliseconds to predict 1,000 rows">ms / 1k</span><span title="One saved fold model">Size</span></div>
    <ol class="ledger">${rows || '<li class="note">The baseline is being measured.</li>'}</ol>
    ${long ? `<button class="btn" data-action="show-all">${run.all ? 'Show fewer' : `Show ${hidden.length} more${skipped ? ` (${skipped} not scored)` : ''}`}</button>` : ''}
    ${ok.length ? `<div class="key"><i></i>${esc(capital(metricName(m)))}, cross-validated. Better is to the right. ${hint(`Each bar spans one deviation either side of the mean across folds. The shaded area is the ${run.running ? 'leader' : 'winner'}’s. Select a row for its reasoning and a fold-by-fold comparison.`)}</div>` : ''}`;
}

function renderParent(run) {
  const parent = run.parent;
  if (!parent) return '';
  const current = leaderOf(run);
  const previous = parent.experiments.find((e) => e.id === parent.winner?.id);
  const sameSplit = ['seed', 'folds', 'holdout', 'group_col', 'time_col', 'metric']
    .every((k) => run.config[k] === parent.config[k]);
  const comparable = run.datasetId && run.datasetId === parent.dataset_id && sameSplit &&
    (!run.partitions || !parent.partitions || run.partitions.validation===parent.partitions.validation);
  return `<section><h2>Compared with parent run ${esc(run.config.parent_run)}</h2>
    ${comparable && current && previous ? renderCompare(current, previous, run.metric)
      : '<p class="note">Not comparable: the data, metric or split differs, or a winner is missing.</p>'}
    ${comparable && run.holdout && parent.holdout ? '<p class="note">Both used the same held-out rows, so choose by validation score.</p>' : ''}</section>`;
}

function renderCompare(e, lead, m, intro = '') {
  const deltas = e.fold_scores.map((s, i) => s - lead.fold_scores[i]);   // raw: positive means better
  const max = Math.max(...deltas.map(Math.abs), 1e-12);
  const better = deltas.filter((d) => d > 0).length;
  const mean = deltas.reduce((a, b) => a + b, 0) / deltas.length;
  const folds = deltas.map((d, i) => `<span class="dim">Fold ${i + 1}</span>
    <span class="fold-bar"><i class="${d >= 0 ? 'up' : 'down'}" style="width:${((50 * Math.abs(d)) / max).toFixed(1)}%"></i></span>
    <span>${d === 0 ? 'same' : `${fmt(Math.abs(d))} ${d > 0 ? 'better' : 'worse'}`}</span>`).join('');
  return `<div class="detail">${intro}
    <h4>Compared with #${lead.id} ${esc(candidateText(lead))} on the same folds</h4>
    <ul>${planDiff(lead.plan, e.plan).map((d) => `<li>${esc(d)}</li>`).join('')}</ul>
    <div class="folds">${folds}</div>
    <p class="note">Better on ${better} of ${deltas.length} folds. On average ${fmt(Math.abs(mean))} ${mean >= 0 ? 'better' : 'worse'} in ${esc(metricName(m))}.</p>
  </div>`;
}

// How many winners were scored on this run's held-out rows, here and in runs that drew the same ones.
function holdoutUses(run) {
  const uses = (r) => r.holdout.uses || 1;
  return state.runs.filter(r=>{
    if(!r.holdout || r.target!==run.target) return false;
    if(r.datasetId && run.datasetId && r.datasetId!==run.datasetId) return false;
    if(r.partitions?.holdout && run.partitions?.holdout) return r.partitions.holdout===run.partitions.holdout;
    return r.split===run.split && (r.datasetId && run.datasetId || projectKey(r)===projectKey(run));
  }).reduce((sum, r) => sum + uses(r), 0);
}

const COUNTS = ['No', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine'];

// The answer first, in words. Everything it rests on is one click away.
function renderVerdict(run) {
  const ok = run.experiments.filter((e) => e.status === 'ok');
  const w = ok.find((e) => e.id === run.winnerId);
  const m = run.metric;
  const name = esc(capital(metricName(m)));
  const h = run.holdout;
  const answer = headline({ holdout: h, winner: { score: show(w.score, m), score_std: w.score_std } });
  const ties = ok.filter((e) => e.id !== w.id && w.score - e.score <= w.score_std).length;
  const tie = ok.length < 2 ? 'Only one candidate was scored.' : ties === 1 ? 'One other is too close to call.'
    : ties ? `${COUNTS[ties] ?? ties} others are too close to call.` : 'No other came close.';
  const reuse = h ? holdoutUses(run) : 0;
  const scope = h ? `${name} on held-out rows${!h.interval ? '' : h.interval[0] === h.interval[1] ? ', too few to give a range' : `, likely ${h.interval.map((v) => rounded(v, answer.err)).join(' to ')}`}.`
    : `Cross-validated ${esc(metricName(m))}. ${run.replay ? `Offline replay · ${esc(run.replay.status)}. The holdout was not scored.` : 'No rows were held out, so it may be optimistic.'}`;
  const proof = [
    h && ['Held-out score', `${fmt(h.score)} on the ${plural(h.rows, 'row')} the search never saw.${h.interval ? ` 95% bootstrap interval ${h.interval.map(fmt).join(' – ')}.` : ''}`],
    ['Cross-validation', `${fmt(show(w.score, m))} ±${fmt(w.score_std)} over ${run.validation.folds} folds (${esc(run.validation.cv)}).${w.interval ? ` 95% interval ${span(w.interval, m)}.` : ''}`],
    ['Search', `${plural(run.budget.experiments, 'experiment')} in ${Math.round(run.budget.elapsed_s)} of ${run.limits.budget_s} s, planned by ${esc([...new Set((run.rounds || [run]).map((r) => plannerName(r.planner)))].join(', then '))}. ${esc(stopSentence(run.stopReason))}`],
    run.range && ['Prediction range', `${Math.round(100 * run.range.level)}% of the ${plural(run.range.rows, 'validation row')} landed between ${brief(-run.range.low)} below and ${brief(run.range.high)} above their prediction, and each prediction carries the range of rows predicted about the same.${h?.covered != null ? ` On the held-out rows it covered ${Math.round(100 * h.covered)}%.` : ''}`],
    run.profile.positive && ['Outcome to catch', `“${esc(run.profile.positive)}”. Average precision, the cut-off in Diagnose and the chance in Try it are about it.`],
    run.profile.earlier?.plans?.length && ['Started from', earlierNote(run)],
    ensembleNote(run, w) && ['Ensemble', ensembleNote(run, w)],
    run.packageBytes && ['Packaged model', `${size(run.packageBytes)}${run.goals?.size_mb && run.packageBytes > run.goals.size_mb * 1e6 ? ', which exceeds the size goal after refitting' : ''}.`],
  ].filter(Boolean);
  return `<section class="verdict" aria-label="Winning model"><span class="big" title="${fmt(answer.score)}">${answer.text}</span>
    <div><p><b>${w.stage === 'ensemble' && w.members ? `An ensemble of ${w.members.length} models` : esc(candidateName(w))} won.</b> ${esc(run.selection || tie)}</p>
    <p class="dim">${scope}</p>
    ${caughtNote(run)}
    ${reuse > 1 ? `<p class="note">${reuse} winners share these held-out rows. Compare them by validation score. ${hint('Picking the best of several scores on the same held-out rows makes that score look better than it is.')}</p>` : ''}
    ${ROUTINE_STOPS.has(run.stopReason) ? '' : `<p class="note">${esc(stopSentence(run.stopReason))}</p>`}
    <details ${run.how ? 'open' : ''}><summary data-action="how">How this was measured</summary>
      <dl>${proof.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl></details></div>
    ${labParents().some(r => r.dir === run.dir) ? '<div class="actions"><button class="btn" data-action="design-network">Design a neural network</button></div>' : ''}</section>`;
}

// A ranking score says nothing about how many of the outcome are caught, which is what most people read into it.
function caughtNote(run) {
  const c = run.caught, cut = savedCutoff(run);
  if (!c?.rows) return '';
  return `<p class="${2 * c.found < c.rows ? 'note' : 'dim'}">Catches ${c.found.toLocaleString()} of ${c.rows.toLocaleString()} “${esc(c.outcome)}” rows at a 0.50 cut-off, with ${plural(c.alarms, 'false alarm')}.
    ${cut ? `You chose ${+Number(cut.threshold).toFixed(4)}.` : ''} <button class="link" data-action="evaluation">${cut ? 'Change' : 'Choose'} the cut-off</button></p>`;
}

function earlierNote(run) {
  const { plans } = run.profile.earlier;
  const names = [...new Set(plans.map((p) => p.run))].map((dir) => {
    const row = state.runs.find((r) => r.dir === dir);
    return row ? `${runName(row)}, ${whenShort(row.mtime)}` : dir;
  });
  return `The best settings of ${names.length === 1 ? 'an earlier run' : `${names.length} earlier runs`}: ${esc(names.join('; '))}.${plans.every((p) => p.clean) ? '' : ' They drew a different holdout, so some of today’s held-out rows helped choose those settings and the held-out score leans slightly optimistic.'}`;
}

// What the ensemble step found, whether or not it changed the winner.
function ensembleNote(run, w) {
  const n = run.ensemble;
  if (!n || w.stage === 'ensemble') return '';
  if (n.status === 'skipped') return `No ensemble of the leaders was measured. ${esc(n.reason)}`;
  if (n.status === 'measured') return 'An ensemble of the leaders was measured and did not win.';
  return `An ensemble of the leaders was checked and not measured. Weights learned on the other folds scored ${fmt(n.cross_fitted)}, against ${fmt(n.best_single)} for the best single model.`;
}

function renderMix(run) {
  const w = run.experiments.find((e) => e.id === run.winnerId);
  if (w?.stage !== 'ensemble' || !w.members) return '';
  const n = run.ensemble;
  return `<section class="imp mix"><h2>What the winner averages ${hint(`${run.profile.task === 'classification' ? 'Class probabilities' : 'Predictions'} are averaged with these weights. ${n?.cross_fitted != null ? `Weights learned on the other folds scored ${fmt(n.cross_fitted)} on the folds they never saw, against ${fmt(n.best_single)} for the best single model. ` : ''}The weights were chosen on the validation rows that also score the ensemble, so its cross-validated score leans optimistic. The holdout score does not.`)}</h2><ul>
    ${w.members.map((m) => `<li><code title="${esc(m.label)}">#${m.id} ${esc(candidateText(run.experiments.find((e) => e.id === m.id) ?? { component: true, label: m.label }))}</code><i style="width:${(100 * m.weight).toFixed(1)}%"></i><span>${+(100 * m.weight).toFixed(1)}%</span></li>`).join('')}
    </ul></section>`;
}

function renderKeptOut(prof) {
  const items = prof.excluded.map((c) => `<li><code>${esc(c)}</code><small>${esc(flagReason(prof, c).why)}</small></li>`);
  const allowed = (prof.allowed || []).map((c) => `<li><code>${esc(c)}</code><small>Flagged, but you allowed it. ${esc(flagReason(prof, c).why)}</small></li>`);
  return `<section class="out"><h2>Kept out of training</h2>
    <ul>${items.join('') || '<li class="dim">Nothing</li>'}</ul>
    ${allowed.length ? `<h3>Allowed by you</h3><ul>${allowed.join('')}</ul>` : ''}</section>`;
}

function renderImportances(run) {
  const imp = (run.importances || []).slice(0, 8);
  if (!imp.length) return '<section class="imp"><h2>What the winner relies on</h2><p class="dim">No importances were recorded.</p></section>';
  const max = Math.max(...imp.map((r) => r.importance), 1e-12);
  return `<section class="imp"><h2>What the winner relies on ${hint('Permutation importance on one 25% split: how much the score drops when a column is shuffled. Unstable when columns are correlated.')}</h2><ul>
    ${imp.map((r) => `<li><code title="${esc(r.column)}">${esc(r.column)}</code><i style="width:${Math.max(0, (100 * r.importance) / max).toFixed(1)}%"></i><span>${r.importance.toFixed(3)}</span></li>`).join('')}
    </ul></section>`;
}

function renderWords(run) {
  return Object.entries(run.words || {}).map(([column, sides]) => `<section class="out"><h2>Words in ${esc(column)} ${hint('The words that lean most towards each answer, from a simple model of their own. They describe the texts, not the winner.')}</h2>
    <ul>${sides.map(([side, words]) => `<li><b>${esc(side)}</b><small>${esc(words.join(', ') || 'No word leans this way')}</small></li>`).join('')}</ul></section>`).join('');
}

// ------------------------------------------------------------------ sidebar

// A project is one prediction problem: a data file and the column to predict. Nothing stores it;
// runs that share both are listed together, newest project first.
// ponytail: the key is the path as recorded, so one file reached by two spellings makes two projects.
// Runs from before the data file was recorded are told apart by the table's size instead.
const projectKey = (r) => `${r.data ?? `${r.rows}x${r.features}`}\n${r.target ?? ''}`;
const PLANNER_SHORT = { optuna:'Optuna', manual: 'Manual', fake: 'Offline', claude: 'Claude Code', codex: 'Codex', opencode: 'OpenCode', openai: 'OpenAI' };
const MODEL_NAMES = { ensemble:'Ensemble', xgboost:'XGBoost', lightgbm:'LightGBM', catboost:'CatBoost', extra_trees:'Extra trees', knn:'Nearest neighbors', mlp:'Neural network', transformer:'Fine-tuned text model', voting:'Voting', stacking:'Stacking', blending:'Blending', hist_gbdt: 'Gradient boosting', rf: 'Random forest', logreg: 'Logistic regression', ridge: 'Ridge', linear_svc: 'Linear SVM' };
// A run is titled by what it found: the winning model, in words. 'rf(n_estimators=200)' -> 'Random forest'.
const modelName = (label) => MODEL_NAMES[String(label).split('(')[0].split(' · ')[0].split(' + ')[0]] ?? label;
const candidateName = (e) => (e.component ? e.label : modelName(e.plan.model));
const candidateText = (e) => candidateName(e) + (e.component ? '' : ` · ${xpSettings(e.plan)}`);
// The name you gave a run, or else what it found. A run is a contest, so its name says how many models it tried.
const contest = (r) => (r.winner && r.tried > 1 ? `best of ${r.tried}` : '');
const runName = (r) => r.name || (r.winner ? [modelName(r.winner.model), contest(r)].filter(Boolean).join(', ')
  : state.live?.running && state.live.dir === r.dir ? 'Training' : queuedRun(r.dir) ? 'Waiting' : 'No model');
const STAR = '<span class="star" role="img" aria-label="Starred">★</span> ';
const when = (ms) => new Date(ms).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
// Short enough for the sidebar: the time for a run from today, the date for an older one.
const whenShort = (ms) => (new Date(ms).toDateString() === new Date().toDateString()
  ? new Date(ms).toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })
  : new Date(ms).toLocaleDateString(undefined, { month: 'short', day: 'numeric' }));

function renderRunNotice() {
  const notice = $('run-notice');
  const done = state.lastRun;
  if (done && state.run?.dir === done.dir) state.lastRun = null;
  if (!state.lastRun) {
    if (notice.childElementCount) notice.replaceChildren();
    return;
  }
  const owner = projects.find(p => p.id === done.project);
  const label = (owner === project ? '' : owner.name + ' · ') + done.name;
  const html = `<button data-action="view-outcome"><strong>${esc(done.status)}</strong>
    <span title="${esc(label)}">${esc(label)}</span>${done.failed ? 'View error' : 'View results'} →</button>
    <button data-action="dismiss-outcome" aria-label="Dismiss run notification">×</button>`;
  if (notice.innerHTML !== html) notice.innerHTML = html;
}

function renderUpdate(update) {
  if (!update) return;
  $('update-notice').innerHTML = `<button data-action="update"><strong>MLAgent ${esc(update.version)}</strong>
    <span>${update.ready ? 'Installs when you quit' : 'A new version is out'}</span>${update.ready ? 'Restart now' : 'Download'} →</button>`;
}

// What a search for a run looks through.
const runText = (r) => [r.name, tableName(r), r.target, r.planner, PLANNER_SHORT[String(r.planner).split(':')[0]], modelName(r.winner?.model), r.status]
  .join(' ').toLowerCase();

// The Runs page lists them. The notice in the sidebar and the thread rows follow the same runs.
function renderRuns() {
  renderRunNotice();
  renderThreads();
  if (state.view === 'projects') paintProjects();   // it lists the same runs, for every project
  const list = $('runs');
  if (!list) return;
  const rows = projectRuns().filter((r) => r.dir !== state.live?.dir && !queuedRun(r.dir));
  const waits = state.queued.filter((r) => r.project === project.id);
  rows.unshift(...waits);
  if (projectLive()) rows.unshift(state.live);
  const query = (state.runQuery || '').trim().toLowerCase();
  const matches = rows.filter(r => runText(r).includes(query));
  const groups = new Map();
  for (const r of matches) groups.set(projectKey(r), [...(groups.get(projectKey(r)) ?? []), r]);
  const linked = (dir) => threadList().filter((t) => desk().links?.[t.id]?.includes(dir)).map((t) => t.name).join(', ');
  $('run-count').textContent = plural(matches.length, 'run');

  const held = heldRuns().length;
  list.innerHTML = (held ? `<li class="held">${plural(held, 'run')} ${held === 1 ? 'was' : 'were'} waiting when MLAgent closed. <button class="btn" data-action="start-queue">Start the queue</button></li>` : '') + ([...groups.values()].map((runs) => {
    const items = [...runs].sort((a, b) => (b === state.live) - (a === state.live) || !!b.waiting - !!a.waiting || !!b.star - !!a.star).map((r) => {
      const planner = PLANNER_SHORT[String(r.planner ?? '').split(':')[0]] ?? '';
      if (r === state.live) {
        return `<li class="live"><button data-action="open-live">
          <span class="t">${r.running ? 'Searching' : r.error ? 'Failed' : 'Finishing'}</span>
          <span class="s">Now</span><span class="k">${esc(linked(r.dir))}</span>
          <span class="v">${r.running ? r.limits ? `${r.budget.experiments} / ${r.limits.max_experiments}` : 'Starting…' : ''}</span></button></li>`;
      }
      if (r.waiting) {
        return `<li class="waiting"><button data-action="open-run" data-dir="${esc(r.dir)}">
          <span class="t">Waiting</span><span class="s">${r.held ? 'Not started yet' : startsAt(r) ? `Number ${startsAt(r) + 1} in the queue` : 'Starts next'}</span><span class="k">${esc(linked(r.dir))}</span></button>
          <button data-action="cancel-queued" data-dir="${esc(r.dir)}" aria-label="Remove from queue" title="Remove from queue">×</button></li>`;
      }
      const score = r.winner ? headline(r) : null;
      const scheduled = schedules[projectKey(r)]?.last;
      const unfinished = scheduled?.running && scheduled.dir === r.dir ? 'Scheduled run working'
        : ['searching', 'finalizing'].includes(r.status) ? r.paused ? 'Paused queue' : 'Interrupted run' : '';
      const versions = currentVersions(r), stage = versions.some((v) => v.stage === 'production') ? 'In production' : versions.length ? 'Registered' : '';
      return `<li><button data-action="open-run" data-dir="${esc(r.dir)}"
        title="${esc(`${when(r.mtime)}${planner && ', ' + planner}. ${r.winner ? `${r.winner.model}, ${r.holdout ? 'holdout' : 'cross-validated'} score ${fmt(score.score)}` : 'No candidate produced a score'}`)}">
        <span class="t">${r.star ? STAR : ''}${esc(r.name || unfinished || (r.winner ? modelName(r.winner.model) : 'No model'))}${stage ? `<i class="tag">${stage}</i>` : ''}</span>
        <span class="s">${esc(r.name && unfinished || [contest(r), whenShort(r.mtime)].filter(Boolean).join(' · '))}</span>
        <span class="k">${esc(linked(r.dir))}</span>
        <span class="v">${score ? `${score.text}<small>${esc(metricName(r.metric))}${r.holdout ? '' : ' · CV'}</small>` : ''}</span></button></li>`;
    });
    const p = runs[0];
    const s = schedules[projectKey(p)];
    const tags = s ? `<span class="sched${s.last?.moved ? ' moved' : ''}" title="${esc(s.last?.text ?? `Re-runs ${s.every}; next ${when(s.next)}`)}">${s.last?.moved ? 'score moved' : s.every}</span>` : '';
    return `<li><h3 class="project" title="${esc(`${p.data ?? 'These runs did not record their data file'}. Predicting ${p.target ?? '?'}`)}">${icon('table')}<span>${esc(tableName(p))}</span><i>${esc(p.target ?? '?')}</i>${tags}</h3>
      <ul class="runs">${items.join('')}</ul></li>`;
  }).join('') || `<li class="runs-empty">${query ? 'No matching runs. Try a table, target or model.' : 'Finished runs appear here.'}</li>`);
}

// ------------------------------------------------------------------ render + events

// A fixed grid keeps the point field stable across resizes and theme changes.
function drawField(canvas) {
  const ctx = canvas.getContext('2d');
  canvas.width = 1800;
  canvas.height = 520;
  // A VS Code theme brings its own colour, set on the root; the app's palette keeps the blue to violet sweep.
  const themed = document.documentElement.style.getPropertyValue('--signal');
  for (let row = 0; row < 44; row++) {
    const t = row / 43;
    for (let x = 0; x <= 1800; x += 12) {
      const edge = Math.abs(x / 900 - 1);
      if (edge < .22) continue;
      const y = 365 + 210*t - 174*edge + 116*Math.sin(x/173 + t*3.8)
        + 58*Math.sin(x/104 - t*2.6);
      ctx.globalAlpha = Math.min(1, (edge-.22)*(.38+t*.65));
      ctx.fillStyle = themed || `hsl(${216 + 44*t}, 85%, 64%)`;
      ctx.beginPath();
      ctx.arc(x, y, 1.6 + 1.65*t, 0, 2*Math.PI);
      ctx.fill();
    }
  }
}

document.addEventListener('themechange', () => {
  const canvas = main.querySelector('.data-intake canvas');
  if (canvas) drawField(canvas);
});

function updateSplit() {
  const input = main.querySelector('[data-field="holdout"]');
  if (!input) return;
  const pct = input.valueAsNumber;
  const valid = pct >= 0 && pct <= 50;
  input.setAttribute('aria-invalid', String(!valid));
  const preview = main.querySelector('.split-preview');
  preview.querySelector('i').style.width = valid ? `${100-pct}%` : '0';
  const review = state.form.review;
  preview.querySelector('output').textContent = !valid ? 'Enter a percentage from 0 to 50.'
    : review ? `${plural(review.dev_rows, 'row')} for search · ${plural(review.holdout_rows, 'row')} held out`
    : `${100-pct}% for search · ${pct}% held out (planned)`;
  main.querySelector('[data-action="review"]').disabled = !valid || !!state.form.busy || state.form.columns.length < 2;
}

function updateLimits() {
  const message = $('setup-limits');
  if (!message) return;
  const errors = [];
  for (const input of main.querySelectorAll('.setup-page input[type=number]')) {
    input.setAttribute('aria-invalid', String(!input.validity.valid));
    if (!input.validity.valid) errors.push(input.dataset.field === 'budget'
      ? 'Use a time limit of 10 to 86,400 seconds.' : 'Choose 1 to 200 whole experiments.');
  }
  message.textContent = errors.join(' ');
  const start = main.querySelector('[data-action=start]');
  start.disabled = !!(errors.length || state.form.busy);
  start.textContent = state.form.busy === 'start' ? 'Starting…' : state.live?.running ? 'Add to queue' : 'Start run';
  $('setup-wait').hidden = !state.live?.running;
}

function render() {
  document.body.classList.remove('navigation-open');
  document.querySelector('.navigation-toggle').setAttribute('aria-expanded', 'false');
  document.body.dataset.layout = layoutOf(state.view);
  // Home borrows the composer. Everywhere else it ends the thread.
  if (state.view !== 'project' && $('chat-form').parentElement !== $('assistant-panel')) $('assistant-panel').append($('chat-form'));
  renderResearch();
  main.classList.toggle('code-main',state.view==='code');
  main.classList.toggle('studio-main', state.view === 'studio');
  $('lab-badge').textContent = labPending() ? 'New' : labState().busy ? '…' : '';
  prodBadge();
  const settings = state.view === 'settings';
  document.body.classList.toggle('in-settings', settings);
  main.hidden = settings;
  $('settings').hidden = !settings;
  if (settings) { main.replaceChildren(); renderSettings(); }
  else if (state.view === 'features') main.innerHTML=renderFeatures();
  else if (state.view === 'replay') main.innerHTML=renderReplay();
  else if (state.view === 'production') mountProduction();
  else if (state.view === 'code') codeTools.mount();
  else if (state.view === 'projects') paintProjects();
  else if (state.view === 'project') paintHome();
  else if (state.view === 'thread') main.replaceChildren();   // the thread has the centre to itself
  else if (state.view === 'runs') { if (!main.querySelector('.runs-page')) main.innerHTML = runsPage(); }
  else main.innerHTML = state.view === 'lab' ? renderLab() : state.view === 'studio' ? renderStudio() : state.view === 'run' && state.run ? renderRun(state.run) : renderNew();
  $('project-picker').disabled = !!state.form.busy;
  document.querySelector('[data-action="create-project"]').disabled = !!state.form.busy;
  if (state.form.busy) {
    main.querySelectorAll('.setup-page input, .setup-page select, .setup-page button:not([data-action="analysis-cancel"])').forEach(el => { el.disabled = true; });
  }
  const canvas = main.querySelector('.data-intake canvas');
  if (canvas) drawField(canvas);
  updateSplit();
  updateLimits();
  if ($('analysis-form')) validateAnalysis($('analysis-form'));
  renderRuns();
  syncChat();
}

async function refreshRuns() {
  const rows = await api.listRuns();
  // Leave open analysis details and keyboard focus alone on unchanged polls.
  if (JSON.stringify(rows) === JSON.stringify(state.runs)) return;
  state.runs = rows;
  renderRuns();
  renderTabs();
  if (chat.items.some((i) => i.kind === 'artifact' && i.type === 'run')) renderChat();   // its run cards say how each run stands
  if (state.view === 'project') paintHome();
}

const errText = (err) => String(err?.message || err).replace(/^Error invoking remote method '[^']+': (Error: )?/, '');

function fail(err) {
  state.form.busy = false;
  state.form.error = errText(err);
  if (state.view === 'run' && state.run) state.run.error = errText(err);
  render();
  main.querySelector('[role="alert"]')?.scrollIntoView({ block: 'nearest' });
}

function showSetupStep(step) {
  Object.assign(state.form, { step, error: null });
  desk().views.delete('new');
  render();
  if (state.view !== 'new') return;
  main.scrollTop = 0;
  main.querySelector('.setup-page h1').focus({ preventScroll: true });
}

// Keep one recoverable draft in this project for the lifetime of the session.
function replaceSetup(next) {
  if (state.form.data) {
    const f = state.form;
    const complete = f.task === 'supervised' ? f.review : f.result;
    desk().previousSetup = { ...f, step: complete ? 2 : 1 };
  }
  state.form = desk().form = next;
  showSetupStep(next.step);
}

async function setData(data, { fresh = false } = {}) {
  const f = state.form;
  if (f.busy) return false;
  if (!fresh && f.data === data && studioState().library.some(m => m.path === data)) {
    showSetupStep(1);
    return true;
  }
  Object.assign(f, { loading: data, busy: 'columns', error: null });
  render();
  let profile;
  try {
    profile = await api.columns(data);
    if (!profile.columns.length) throw new Error('Choose a table with at least one column.');
  } catch (err) {
    const reason = errText(err);
    const guidance = reason.includes('FileNotFoundError') ? 'The file could not be found. Choose it again from its current location.' : reason;
    f.error = `Could not open ${basename(data)}. ${guidance}${f.data ? ' Your setup is unchanged.' : ''}`;
  } finally {
    delete f.loading;
    f.busy = false;
  }
  if (f.error) {
    render();
    main.querySelector('.setup-page [role=alert]')?.scrollIntoView({block:'nearest'});
    return false;
  }
  const { columns, n_rows, text } = profile;
  const target = columns.includes('target') ? 'target' : columns.at(-1);
  const other = columns.find(c => c !== target) ?? '';
  const next = { ...newForm(), data, columns, text, nRows: n_rows, target, groupCol: other, timeCol: other, step: 1 };
  if (!fresh) {
    for (const field of ['task','pendingSet','planner','model','budget','maxExperiments','ensemble','reuse','sourceRun','seed','folds']) {
      next[field] = f[field];
    }
  }
  replaceSetup(next);
  const version = studioState().library.find(m => m.path === data);
  updateFocus({data:version?.id, target});
  return true;
}

function runOptions() {
  const f = state.form;
  return {
    sourceRun: f.sourceRun, seed: f.seed, folds: f.folds, data: f.data, target: f.target, targetTask: f.targetTask, holdout: Number(f.holdout) / 100,
    groupCol: f.use === 'groups' ? f.groupCol : '', timeCol: f.use === 'time' ? f.timeCol : '',
  };
}

function chooseTask(task) {
  if (state.form.busy) return;
  if (state.form.sourceRun && task !== 'supervised') {
    if (!confirm('Replace the current fork with a new setup?')) return;
    replaceSetup(newForm());
  }
  const f = state.form;
  if (task !== f.task) {
    Object.assign(f, { task, result: null, error: null });
    if (f.step) f.step = task === 'supervised' && f.review ? 2 : 1;
    desk().views.delete('new');
  }
  if (state.view === 'features' && f.review) f.step = 2;
  if (state.view !== 'new') {
    openTab('new');
    main.scrollTop = 0;
  } else {
    const selected = document.activeElement;
    render();
    if (selected?.dataset.task) main.querySelector('[aria-pressed=true][data-task]')?.focus({preventScroll:true});
    if (selected?.dataset.field === 'task') main.querySelector('[data-field=task]')?.focus({preventScroll:true});
  }
}

// A render replaces the page, so keyboard users need their place back.
const refocus = (selector) => main.querySelector(selector)?.focus({ preventScroll: true });

const actions = {
  'navigation-toggle'() {
    const open = document.body.classList.toggle('navigation-open');
    document.querySelector('.navigation-toggle').setAttribute('aria-expanded', String(open));
  },
  'side-toggle'() {
    if (matchMedia('(max-width: 700px)').matches) return actions['navigation-toggle']();
    const folded = !document.body.classList.contains('side-folded');
    foldSide(folded);
    remember('mlagent.sideFolded', folded);
    document.querySelector(folded ? '#side-unfold' : '.side [data-action=side-toggle]').focus();
  },
  'choose-task': el => chooseTask(el.dataset.task),
  sample(el) {
    const fromHome = state.view === 'project';
    if (fromHome) openTab('new');
    return setData(`demo:${el.dataset.sample}`, { fresh: fromHome });
  },
  new() { return openTab('new'); },
  async 'setup-step'(el) {
    if (state.view === 'features') await openTab('new');
    showSetupStep(Number(el.dataset.step));
  },
  'reset-setup'() { replaceSetup(newForm()); },
  'restore-setup'() {
    const previous = desk().previousSetup;
    delete desk().previousSetup;
    replaceSetup(previous);
  },
  'dismiss-setup'() { delete desk().previousSetup; render(); },
  async pick() { try { const p = await api.pickData(); if (p) setData(p); } catch (err) { fail(err); } },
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
    if (f.review) return showSetupStep(2);
    Object.assign(f, { busy: 'review', error: null, review: null, allow: new Set() });
    render();
    try {
      f.review = await api.review(runOptions());
      if (f.pendingSet) {
        f.featureDraft = newFeatureDraft(f.pendingSet.recipe, f.pendingSet.id);
        f.pendingSet = null;
        if (state.form === f && state.view === 'new') await openTab('features');
      }
      f.allow = new Set((f.forkAllowed || []).filter(c => f.review.profile.excluded.includes(c)));
      f.forkAllowed = null;
      f.busy = false;
      showSetupStep(2);
    } catch (err) { fail(err); }
  },
  async start() {
    const f = state.form;
    try {
      if (f.busy || !f.review || $('setup-limits')?.textContent) return;
      f.busy = 'start';
      render();
      const { dir, queued } = await api.startRun({
        project: project.id, ...runOptions(), positive: f.review.outcomes?.includes(f.positive) ? f.positive : '', metric:f.metric||f.review.profile.metric, features:f.features || null, planner: f.planner, model: f.model, budget: f.budget, maxExperiments: f.maxExperiments, ensemble: f.ensemble !== false, reuse: f.reuse !== false, allow: [...f.allow],
      });
      launched({ dir, queued, project: project.id, target: f.target, data: f.data, status: 'Setting rows aside and profiling the data' });
      recordWork('run',dir,'Training · '+basename(f.data)+' → '+f.target);
      const d = desk();
      delete d.previousSetup;
      d.form = state.form = newForm();
      d.tabs = d.tabs.filter(k => k !== 'new');
      d.views.delete('new');
      await openTab(runKey(dir), false);
    } catch (err) { fail(err); }
  },
  async 'card-start'(el) {
    el.disabled = true;
    try { await api.startCard(chat.thread, el.dataset.id, runDefaults()); } catch (err) { alert(errText(err)); renderChat(); }
  },
  'card-always'() {
    const box = document.querySelector('[data-remember="mlagent.assistantTrains"]');
    box.checked = true;
    box.dispatchEvent(new Event('change'));   // Settings saves it and redraws the chat
  },
  // A card from the assistant fills in the page where that step is taken. Start, Save and Register stay with the person.
  async 'card-open'(el) {
    const c = chat.items.find((i) => i.kind === 'card' && i.id === el.dataset.id)?.card;
    if (!c) return;
    if (c.kind === 'extend') {
      await openTab(runKey(c.run));
      if (state.run?.dir === c.run) await tryMore({ maxExperiments: c.experiments, budget: c.budget });
      return;
    }
    if (c.kind === 'query') {
      await openStudioVersion(c.dataset);
      const d = studioState();
      if (d.meta?.id !== c.dataset) return;
      Object.assign(d, { section: 'SQL', sql: c.sql, other: c.other, preview: null });
      return render();
    }
    if (c.kind === 'register') {
      Object.assign(prodState(), { add: true, dir: c.run, name: c.name, note: c.note, error: '', notice: '', decision: c.decision ? { dir: c.run, ...c.decision } : null });
      return openTab('production');
    }
    if (c.kind === 'live') {
      const row = projectRuns().find((r) => r.dir === c.run), cut = c.decision ?? savedCutoff(row);
      const work = putLive(c.version ? { id: c.version } : { dir: c.run, name: c.name || row.target, note: c.note,
        decision: cut ? { threshold: cut.threshold, calibrate: cut.calibrate } : undefined });
      await openTab('production');
      return work;
    }
    if (c.kind === 'project') {
      const known = projects.find((p) => p.name.toLowerCase() === c.name.trim().toLowerCase());
      if (known) return switchProject(known);
      try { return await openNewProject(await api.saveProject({ name: c.name, goal: c.goal, notes: '' })); }
      catch (err) { return alert(errText(err)); }
    }
    if (state.form.busy) return;
    if (state.form.data && !confirm('Replace the current setup with this plan?')) return;
    await openTab('new');
    if (!await setData(c.data, { fresh: true })) return;
    const f = state.form, has = (name) => f.columns.includes(name);
    if (!has(c.target) || (c.column && !has(c.column))) f.error = `This table has no column named ${has(c.target) ? c.column : c.target}. Choose the settings yourself.`;
    else {
      const other = f.columns.find((name) => name !== c.target) ?? '';
      Object.assign(f, { target: c.target, targetTask: c.task, positive: c.positive, holdout: c.holdout, use: c.use, metric: c.metric || null,
        groupCol: c.use === 'groups' ? c.column : other, timeCol: c.use === 'time' ? c.column : other });
    }
    render();
  },
  async fork() {
    const run = state.run;
    const c = run.config;
    if (run.planner === 'manual') return actions.experiments();
    if (state.form.busy) return;
    if (state.form.data && !confirm('Replace the current setup with this fork?')) return;
    openTab('new');
    if (!await setData(c.data, { fresh: true })) return;
    Object.assign(state.form, { sourceRun: run.dir, metric:c.metric, forkAllowed:c.allow, features:c.features || null, target: c.target, targetTask: c.task || '', positive: c.positive || '', holdout: c.holdout * 100,
      use: c.group_col ? 'groups' : c.time_col ? 'time' : 'rows', groupCol: c.group_col || state.form.columns.find(col => col !== c.target),
      timeCol: c.time_col || state.form.columns.find(col => col !== c.target), seed: c.seed, folds: c.folds,
      planner: plannerParts(run.planner).kind === 'openai' ? 'llm' : plannerParts(run.planner).kind,
      model: plannerParts(run.planner).model,
      budget: c.budget_s, maxExperiments: c.max_experiments, ensemble: c.ensemble !== false });
    render();
  },
  async resume() {
    try {
      const run = state.run, owner = project.id;
      const { dir, queued } = await api.resumeRun(run.dir);
      const next = launched({ ...run, queued, project: owner, dir, round: null, winnerId: null, error: null, paused:false, pausing:false, stopping: false, status: 'Resuming saved experiments' });
      if (state.run === run) state.run = next;
      render();
    } catch (err) { fail(err); }
  },
  async 'start-queue'() {
    await releaseQueue(project.id);
    render();
    renderRuns();
    updateLimits();
  },
  async 'cancel-queued'(el) {
    const dir = el.dataset.dir || state.run.dir;
    if (!await api.cancelQueued(dir)) return;   // its turn came first
    state.queued = state.queued.filter((r) => r.dir !== dir);
    const d = desk();
    if (!projectRuns().some((r) => r.dir === dir) && d.tabs.includes(runKey(dir))) closeTab(runKey(dir));
    else if (state.run?.dir === dir) await openTab(runKey(dir), false);
    renderRuns();
  },
  async stop() { state.live.stopping = true; state.live.status = 'Stopping after the current step, then packaging the best so far'; render(); await api.stopRun(); },
  report() { return api.openReport(state.run.dir).catch(fail); },
  reveal() { api.reveal(state.run.dir); },
  toggle(el) {
    const id = Number(el.dataset.id);
    if (!state.expanded.delete(id)) state.expanded.add(id);
    render();
    refocus(`[data-action=toggle][data-id="${id}"]`);
  },
  'run-results'() { state.run.page = ''; render(); main.scrollTop = 0; },
  'sort-ledger'(el) {
    const { key } = el.dataset;
    state.run.sort = key;
    render();
    refocus(`[data-action=sort-ledger][data-key=${key}]`);
  },
  'show-all'() { state.run.all = !state.run.all; render(); refocus('[data-action=show-all]'); },
  how() { state.run.how = !state.run.how; },   // the browser opens it; this keeps it open through a render
  async 'view-outcome'() {
    const {project: id, dir, error} = state.lastRun;
    await switchProject(projects.find(p => p.id === id), runKey(dir));
    if (error && state.run?.dir === dir && !state.run.running) { state.run.error = error; render(); }
  },
  'dismiss-outcome'() { state.lastRun = null; renderRunNotice(); },
  update() { return api.update(); },
  'open-live'() { return openTab(runKey(state.live.dir)); },
  'open-run'(el) {
    const dir = el.dataset.dir;
    const row = state.runs.find(r => r.dir === dir);
    if (row && row.project !== project.id) return switchProject(projects.find(p => p.id === row.project), runKey(dir));
    return openTab(runKey(dir));
  },
};

document.addEventListener('click', (e) => {
  const el = e.target.closest('[data-action]');
  el?.closest('#run-menu, #agent-options, #tab-menu')?.hidePopover();
  if (el && !el.disabled) actions[el.dataset.action]?.(el);
});

// Kept in state as it is typed, so a re-render from a live run does not wipe it.
main.addEventListener('input', (e) => {
  if (e.target.name === 'q') state.form.kaggle.query = e.target.value;
  if (['budget', 'maxExperiments'].includes(e.target.dataset.field)) {
    state.form[e.target.dataset.field] = e.target.value;
    updateLimits();
  }
  if (e.target.dataset.field === 'holdout') {
    state.form.holdout = e.target.value;
    state.form.review = null;
    if (state.form.featureDraft) state.form.featureDraft.preview = null;
    state.form.features = null;
    main.querySelector('[data-action=review]').textContent = 'Check the data';
    main.querySelector('.setup-progress').outerHTML = setupProgress(state.form);
    updateSplit();
  }
});

main.addEventListener('submit', async (e) => {
  if (e.target.id === 'saved-dataset') {
    e.preventDefault();
    const version = studioState().library.find(m => m.id === e.target.elements.version.value);
    if (version) await setData(version.path);
    return;
  }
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
  if (el.dataset.parts) {
    setParts(f, el.dataset.parts, el.checked);
    render();
    main.querySelector(`[data-parts="${CSS.escape(el.dataset.parts)}"]`).focus({ preventScroll: true });
    return;
  }
  if (el.dataset.allow) {
    const allowed = el.type === 'radio' ? el.value === 'yes' : el.checked;
    if (allowed) f.allow.add(el.dataset.allow); else f.allow.delete(el.dataset.allow);
    if (f.featureDraft) f.featureDraft.preview = null;
    if (!allowed && f.features?.steps.some(s => [s.column,s.other].includes(el.dataset.allow))) {
      f.features = null;
      f.error = 'Feature set removed because an input was excluded. Edit the set in Features to use it again.';
      render();
    }
    return;
  }
  if (el.id === 'schedule') { setSchedule(el.value); return; }
  if (el.name === 'use') {
    f.features = f.featureDraft = f.review = f.error = null;
    f.use = el.value;
    render();
    main.querySelector('[name=use]:checked').focus({ preventScroll: true });
    return;
  }
  const field = el.dataset.field;
  if (!field) return;
  if (field === 'task') return chooseTask(el.value);
  if (field === 'ensemble' || field === 'reuse') { f[field] = el.checked; return; }
  f[field] = el.value;
  if (field === 'positive') {
    if (el.value === f.review.outcomes[1]) f.positive = '';   // the second counts without being asked for
    return;
  }
  if (field === 'metric' || field === 'planner') {
    if (field === 'planner') f.model = '';
    render();
    main.querySelector(`[data-field="${field}"]`).focus({ preventScroll: true });
    return;
  }
  if (field === 'target' || field === 'targetTask') f.metric = null;   // the other task has other metrics
  if (field === 'target') {
    f.targetTask = f.positive = '';
    for (const key of ['groupCol','timeCol']) {
      if (f[key] === f.target) f[key] = f.columns.find(c => c !== f.target) ?? '';
    }
  }
  // Anything that changes which rows or columns the run sees makes the review stale.
  if (['target', 'targetTask', 'groupCol', 'timeCol'].includes(field)) {
    f.features = f.featureDraft = f.review = f.error = null;
    render();
    main.querySelector(`[data-field="${field}"]`).focus({ preventScroll: true });
  }
});

// One at a time: the end of a run reads files, and the next run's first events must wait for that.
let handled = Promise.resolve();
api.onUpdate(renderUpdate);
api.updateState().then(renderUpdate);
api.onRunEvent((ev) => { handled = handled.then(() => onRunEvent(ev)).catch(console.error); });

async function onRunEvent(ev) {
  if (ev.event === 'launch') {
    const next = queuedRun(ev.dir);
    if (!next) return;
    state.queued = state.queued.filter((r) => r !== next);
    state.live = Object.assign(next, { waiting: false, running: true });
    if (state.run === next) render();
    else { renderRuns(); renderTabs(); updateLimits(); }
    return;
  }
  const live = state.live;
  if (!live) return;
  if (ev.event === 'start') {
    Object.assign(live, {
      profile: ev.profile, metric: ev.metric, planner: ev.planner, validation: ev.validation, limits: ev.limits,
      from: ev.round?.from || 0, queue: ev.round ? ev.round.queue : live.queue,
      next: ev.next, experiments: ev.experiments || [], budget: ev.budget || { elapsed_s: 0, experiments: 0, tokens: 0 }, startedAt: Date.now() - (ev.budget?.elapsed_s || 0) * 1000, winnerId: null,
    });
  } else if (ev.event === 'experiment') {
    live.experiments.push(ev.record);
    live.budget = ev.budget;
    live.next = ev.next;
    live.startedAt = Date.now() - ev.budget.elapsed_s * 1000;
  } else if (ev.event === 'status') {
    if (ev.text.startsWith('Refitting')) live.finalizing = true;
    if (!live.stopping) live.status = ev.text.replace(/^(Cross-validating )(\w+)(?:\(.*)?$/, (_, verb, key) => verb + modelName(key));
  } else if (ev.event === 'exit') {
    let finished;
    const failure = ev.code !== 0 ? (ev.message || 'Training failed.').replace(/^\w+Error: /, '') : '';
    try {
      const record = await api.readRun(ev.dir).catch((err) => { throw failure ? new Error(failure) : err; });
      if (failure && record.status !== 'completed') throw new Error(failure);
      finished = Object.assign(fromRecord(record, ev.dir), { error: failure || null });   // failing to add models leaves the run as it was
    } catch (err) {
      live.error = 'The run stopped with an error. ' + errText(err);
      live.status = 'Failed';
    }
    live.running = false;
    if (finished) {
      if (state.live === live) state.live = null;   // a new run may have started while this one was read
      if (state.run === live) state.run = finished;
    }
    const outcome = !finished ? 'Run failed' : failure ? 'No models added' : finished.paused || finished.round?.paused ? 'Run paused' : finished.stopReason === 'stopped_by_user' ? 'Run stopped' : 'Run finished';
    if (state.run?.dir !== live.dir) {
      state.lastRun = { dir: live.dir, project: live.project, name: tableName(live), failed: !finished || !!failure, error: failure, status: outcome };
    }
    await refreshRuns();
    const owner = live.threadOwner || threadOwner(live.project);
    const row = state.runs.find(r => r.dir === live.dir);
    if (finished && row) {
      const score = row.winner ? ' · '+headline(row).text+' '+metricName(row.metric) : '';
      recordWork('run',live.dir,(outcome==='Run paused'?'Paused':failure?outcome:row.winner?modelName(row.winner.model):'Run finished')+score,owner);
      if (!finished.paused && row.winner) {
        updateFocus({run:live.dir},owner);
        const d = desks.get(owner.owner);
        // The next experiments branch from it, unless the queue of another run is open.
        if (researchId(d) === owner.id && d.lab && !$('xp-form')) d.lab.draft.dir = live.dir;
      }
    }
    if (!document.hasFocus()) {
      const note = new Notification(`${outcome} · ${tableName(live)}`, { body: failure || finished
        ? failure || row?.winner ? `${runName(row)} · ${headline(row).text} ${metricName(row.metric)}` : `Predicting ${live.target}` : live.error });
      note.onclick = () => {
        window.focus();
        switchProject(projects.find(p => p.id === live.project), runKey(live.dir));
      };
    }
    // Leave unrelated editors and keyboard focus intact when a background run ends.
    if (state.run?.dir === live.dir || state.view === 'project' || $('xp-form')) return render();
    updateLimits();
  }
  if (state.run === live) render();
  else { renderRuns(); renderTabs(); }
}

// Between events, keep the clock moving without re-rendering the page.
setInterval(() => {
  const live = state.live;
  if (!live?.running || !live.startedAt || state.run !== live) return;
  const el = main.querySelector('[data-meter="time"]');
  if (el) el.textContent = liveLine(live);
}, 1000);

// ------------------------------------------------------------------ chat
// A conversation belongs to a thread of the project, never to a run. What is on screen only adds context.

const AGENT_NAMES = { claude: 'Claude Code', codex: 'Codex', opencode: 'OpenCode' };
const AGENT_NOTES = {
  'claude auto': 'Auto: Claude Code edits files and runs the commands it judges safe, and asks you about anything riskier.',
  'claude ask': 'Ask first: Claude Code asks you before it edits a file or runs a command.',
  'codex auto': 'Auto: Codex edits files and runs commands inside the project’s code folder, and asks you before it reaches outside it or the network.',
  'codex ask': 'Ask first: Codex asks you before it edits a file or runs anything that is not a plain read.',
  'opencode auto': 'Auto: OpenCode follows your own OpenCode permission settings. By default it edits files and runs commands without asking; anything set to ask comes here.',
  'opencode ask': 'Ask first: OpenCode uses its Plan agent, which cannot edit files. It can still run the commands your OpenCode settings allow.',
};
// Under the message box there is room for the gist. The whole of it is in Settings and in the tooltip.
const AGENT_GIST = {
  'claude auto': 'Asks before anything risky.', 'claude ask': 'Asks before every edit and command.',
  'codex auto': 'Asks before it leaves the project’s folder.', 'codex ask': 'Asks before edits and most commands.',
  'opencode auto': 'Follows your OpenCode permissions.', 'opencode ask': 'Cannot edit files, but may run commands.',
};
// The assistant trains only when Settings allows it, and never where it asks first.
const mayTrain = () => remembered('mlagent.assistantTrains', false) && prefs.access !== 'ask';
const agentNote = (notes = AGENT_GIST) => notes[`${chat.agent} ${prefs.access}`] + (mayTrain() ? ' It can start training.' : '');
// Claude Code takes aliases for its latest models; Codex and OpenCode list their own (see loadModels).
const CLAUDE_MODELS = [{ id: 'fable', name: 'Fable' }, { id: 'opus', name: 'Opus' }, { id: 'sonnet', name: 'Sonnet' }, { id: 'haiku', name: 'Haiku' }];
const CLAUDE_EFFORTS = ['low', 'medium', 'high', 'xhigh', 'max'];
const OPENCODE_EFFORTS = ['low', 'medium', 'high'];   // a model without one keeps its default
const SECOND_OPINION = 'Give this run a second opinion. Check it for target leakage, a validation split that does not match how the model will be used, holdout rows reused across runs, and anything else that makes the winning score untrustworthy. Read run.json and report.md in the run\'s folder, and the data if you need to. Do not change any files. List what you find, most serious first, and say plainly if you find nothing wrong.';
// Categorical series colours, checked for colour-blind separation and contrast against --surface.
const SERIES = ['#5975db', '#d76a32', '#149b80', '#b58a28', '#d35b91', '#549a37'];

// thread: project:<id> for Main, research:<id>:<thread> for the others.
// working: thread -> its agent at work { agent, draft, stopping }. Threads work side by side, with one agent each.
// asking: the threads where an agent waits for an answer. queue: messages for a busy thread, oldest first, each with its thread and settings.
const chat = { thread: null, agent: 'claude', items: [], working: new Map(), asking: new Set(), queue: [], files: [], models: { claude: CLAUDE_MODELS, codex: null, opencode: null } };
const prefs = remembered('mlagent.chat', { access: 'auto', claude: { model: '', effort: '' }, codex: { model: '', effort: '' } });
prefs.opencode ??= { model: '', effort: '' };   // saved before OpenCode joined
prefs.connections ??= { custom: [] };   // outside MCP servers, all off at first; connections.cjs checks them
const diffs = new Map();   // "base head path" -> { open, html }, so a re-render keeps an opened diff open
const $ = (id) => document.getElementById(id);
const chatLog = $('chat-log');
const chatInput = $('chat-input');
const chatAgent = $('chat-agent');

// Markdown for agent replies, escaped first so nothing the agent writes arrives as HTML. md() takes out fenced code and
// charts. The rest is headings, lists, tables, quotes, rules, links, inline code, bold and italics.
// Column names are full of underscores, so only asterisks mark emphasis.
// Code is set aside first, because bold text and links can hold some and its own asterisks mean nothing.
function inline(s) {
  const code = [];
  return s.replace(/\0/g, '').replace(/`([^`\n]+)`/g, (_, c) => `\0${code.push(c) - 1}\0`)
    .replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>').replace(/(^|[\s(])\*([^*\s][^*\n]*)\*(?![\w*])/g, '$1<i>$2</i>')
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" title="$2">$1</a>')
    .replace(/\0(\d+)\0/g, (_, i) => `<code>${code[i]}</code>`);
}
// Items as [indent, marker, text]. One indented further than the item above opens a list inside it,
// and a change between bullets and numbers starts another list.
function listHtml(items) {
  const lists = [];
  for (const item of items) {
    const at = lists.at(-1), number = parseInt(item[1]), numbered = !Number.isNaN(number);
    if (at && item[0] > at.indent + 1) at.rows.at(-1).inside.push(item);
    else if (at && at.numbered === numbered) at.rows.push({ text: item[2], inside: [] });
    else lists.push({ indent: item[0], numbered, number, rows: [{ text: item[2], inside: [] }] });
  }
  return lists.map((l) => {
    const rows = l.rows.map((r) => `<li>${inline(r.text)}${r.inside.length ? listHtml(r.inside) : ''}</li>`).join('');
    return l.numbered ? `<ol start="${l.number}">${rows}</ol>` : `<ul>${rows}</ul>`;
  }).join('');
}
const MD = { head: /^(#{1,4})\s+(.*)/, rule: /^\s*([-*_])(\s*\1){2,}\s*$/, row: /^\s*\|.*\|\s*$/, item: /^(\s*)([-*+]|\d+[.)])\s+(.*)/, quote: /^\s*&gt;\s?(.*)/ };
function prose(text) {
  const lines = esc(text).split('\n'), out = [];
  const row = (l, tag) => `<tr>${l.trim().replace(/^\||\|$/g, '').split('|').map((c) => `<${tag}>${inline(c.trim())}</${tag}>`).join('')}</tr>`;
  for (let i = 0; i < lines.length;) {
    const l = lines[i];
    let m;
    if (!l.trim()) i++;
    else if ((m = MD.head.exec(l))) { out.push(`<h4>${inline(m[2])}</h4>`); i++; }
    else if (MD.rule.test(l)) { out.push('<hr>'); i++; }
    else if (MD.row.test(l) && /^[\s|:-]*-[\s|:-]*$/.test(lines[i + 1] ?? '')) {   // a header row over a row of dashes
      let body = '';
      for (i += 2; i < lines.length && MD.row.test(lines[i]); i++) body += row(lines[i], 'td');
      out.push(`<div class="md-table"><table><thead>${row(l, 'th')}</thead><tbody>${body}</tbody></table></div>`);
    } else if ((m = MD.item.exec(l))) {
      const items = [];
      for (; i < lines.length; i++) {
        if ((m = MD.item.exec(lines[i]))) items.push([m[1].length, m[2], m[3]]);
        else if (/^\s+\S/.test(lines[i])) items.at(-1)[2] += ' ' + lines[i].trim();   // a wrapped line carries on its item
        else if (lines[i].trim() || !MD.item.test(lines[i + 1] ?? '')) break;   // one blank line between items keeps the list
      }
      out.push(listHtml(items));
    } else if (MD.quote.test(l)) {
      const quoted = [];
      for (; i < lines.length && (m = MD.quote.exec(lines[i])); i++) quoted.push(inline(m[1]));
      out.push(`<blockquote>${quoted.join('<br>')}</blockquote>`);
    } else {
      const para = [];   // up to a blank line or the start of another kind of block
      for (; i < lines.length && lines[i].trim() && !(para.length && Object.values(MD).some((re) => re.test(lines[i]))); i++) para.push(inline(lines[i].trim()));
      out.push(`<p>${para.join('<br>')}</p>`);
    }
  }
  return out.join('');
}
function md(text) {
  const parts = String(text).split(/```([^\n`]*)\n?([\s\S]*?)```/g);   // text, lang, code, text, lang, code, ...
  let html = '';
  for (let i = 0; i < parts.length; i += 3) {
    html += prose(parts[i]);
    if (i + 2 < parts.length) html += parts[i + 1].trim() === 'chart' ? chartHtml(parts[i + 2]) : `<pre><code>${esc(parts[i + 2].replace(/\n$/, ''))}</code></pre>`;
  }
  return html;
}

// ```chart blocks: {"type": "bar"|"line", "title", "x": [labels], "series": [{"name", "values": [numbers]}]}.
function chartHtml(json) {
  let c;
  try {
    c = JSON.parse(json);
    const ok = ['bar', 'line'].includes(c.type) && Array.isArray(c.x) && c.x.length && c.x.length <= 60
      && Array.isArray(c.series) && c.series.length && c.series.length <= SERIES.length
      && c.series.every((s) => Array.isArray(s.values) && s.values.length === c.x.length && s.values.every(Number.isFinite));
    if (!ok) throw new Error();
  } catch {
    return `<pre><code>${esc(json)}</code></pre><p class="dim">The agent sent a chart the app cannot draw.</p>`;
  }
  const all = c.series.flatMap((s) => s.values);
  const legend = c.series.length > 1 ? `<p class="legend">${c.series.map((s, k) => `<span><i style="background:${SERIES[k]}"></i>${esc(s.name)}</span>`).join('')}</p>` : '';
  const table = `<details class="chart-table"><summary>Table</summary><table><tr><th></th>${c.series.map((s) => `<th>${esc(s.name)}</th>`).join('')}</tr>
    ${c.x.map((x, j) => `<tr><th>${esc(x)}</th>${c.series.map((s) => `<td>${fmt(s.values[j])}</td>`).join('')}</tr>`).join('')}</table></details>`;
  const head = `${c.title ? `<p class="chart-title">${esc(c.title)}</p>` : ''}${legend}`;
  if (c.type === 'bar') {
    // Bars start at zero; with negative values the zero line moves right.
    const lo = Math.min(0, ...all);
    const span = Math.max(0, ...all) - lo || 1;
    const rows = c.x.map((x, j) => `<span class="bl" title="${esc(x)}">${esc(x)}</span><span class="bt">${c.series.map((s, k) => {
      const v = s.values[j];
      return `<i title="${esc(`${s.name}: ${fmt(v)}`)}" style="left:${((100 * (Math.min(v, 0) - lo)) / span).toFixed(1)}%;width:${Math.max(0.5, (100 * Math.abs(v)) / span).toFixed(1)}%;background:${SERIES[k]}"></i>`;
    }).join('')}</span><span class="bv">${c.series.length === 1 ? fmt(c.series[0].values[j]) : ''}</span>`).join('');
    return `<figure class="chart">${head}<div class="bars" style="--n:${c.series.length}">${rows}</div>${table}</figure>`;
  }
  const W = 360; const H = 180; const L = 44; const R = 10; const T = 8; const B = 24;
  let lo = Math.min(...all); let hi = Math.max(...all);
  if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
  const ticks = niceTicks(lo, hi);
  lo = Math.min(lo, ticks.values[0]); hi = Math.max(hi, ticks.values[ticks.values.length - 1]);
  const X = (j) => L + (c.x.length === 1 ? (W - L - R) / 2 : (j * (W - L - R)) / (c.x.length - 1));
  const Y = (v) => T + ((hi - v) * (H - T - B)) / (hi - lo);
  const every = Math.ceil(c.x.length / 6);   // at most six x labels
  const svg = `<svg class="${c.x.length > 24 ? 'dense' : ''}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(c.title || 'Line chart')}">
    ${ticks.values.map((v) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}"/><text class="ax" x="${L - 6}" y="${(Y(v) + 3.5).toFixed(1)}" text-anchor="end">${v.toFixed(ticks.decimals)}</text>`).join('')}
    ${c.x.map((x, j) => ((j % every === 0 && c.x.length - 1 - j >= every) || j === c.x.length - 1 ? `<text class="ax" x="${X(j).toFixed(1)}" y="${H - 6}" text-anchor="middle">${esc(String(x).slice(0, 12))}</text>` : '')).join('')}
    ${c.series.map((s, k) => `<polyline fill="none" stroke="${SERIES[k]}" stroke-width="2" stroke-linejoin="round" points="${s.values.map((v, j) => `${X(j).toFixed(1)},${Y(v).toFixed(1)}`).join(' ')}"/>
      ${s.values.map((v, j) => `<circle cx="${X(j).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="4" fill="${SERIES[k]}"><title>${esc(`${c.x[j]}, ${s.name}: ${fmt(v)}`)}</title></circle>`).join('')}`).join('')}
  </svg>`;
  return `<figure class="chart">${head}${svg}${table}</figure>`;
}

function diffHtml(text) {
  const lines = text.split('\n');
  const start = lines.findIndex((l) => l.startsWith('@@'));
  if (start < 0) return `<span class="dim">${text.includes('Binary files') ? 'A binary file changed.' : 'No line changes.'}</span>`;
  return diffLines(lines.slice(start));
}
function diffLines(lines) {
  return lines.map((l) => {
    const cls = l.startsWith('@@') ? 'hunk' : l.startsWith('+') ? 'add' : l.startsWith('-') ? 'del' : '';
    return `<span class="${cls}">${esc(l) || ' '}</span>`;
  }).join('');
}

const STATUS = { A: 'added', M: 'changed', D: 'deleted', T: 'changed' };
// A step the assistant proposes. Its button opens the page filled in, and the person decides there.
function proposalCard(m) {
  const c = m.card, table = (id) => studioState().library.find((v) => v.id === id), row = c.run && projectRuns().find((r) => r.dir === c.run);
  const runLine = () => `<dt>Run</dt><dd>${row ? esc(`${runName(row)} on ${tableName(row)}`) : 'No longer in this project'}</dd>`;
  const used = { rows: 'New rows like these', groups: 'New groups of ' + c.column, time: 'Future data, by ' + c.column }[c.use];
  const cut = c.decision ?? (c.run && savedCutoff(row));
  const cutLine = cut ? `<dt>Cut-off</dt><dd>${+Number(cut.threshold).toFixed(4)}${cut.calibrate ? ' on calibrated probabilities' : ''}</dd>` : '';
  const same = c.kind === 'project' && projects.find((p) => p.name.toLowerCase() === c.name.trim().toLowerCase());
  const [title, glyph, facts, label, then, ready] = {
    run: () => {
      const version = studioState().library.find((v) => v.path === c.data);
      return ['Run plan', 'run', `<dt>Table</dt><dd>${esc(version ? studioName(version) : basename(c.data))}</dd>
        <dt>Predict</dt><dd><code>${esc(c.target)}</code>${c.task ? ` as ${c.task === 'regression' ? 'a number' : 'categories'}` : ''}${c.positive ? `, to catch “${esc(c.positive)}”` : ''}</dd>
        <dt>Used on</dt><dd>${esc(used)} · ${Number(c.holdout)}% held out for the final check</dd>
        ${c.metric ? `<dt>Metric</dt><dd>${esc(metricName(c.metric))}</dd>` : ''}`, 'Review and start', 'Nothing trains until you start it.', true];
    },
    extend: () => ['Try more models', 'run', `${runLine()}<dt>Add</dt><dd>${plural(c.experiments, 'experiment')} · up to ${duration(c.budget)}</dd>`,
      'Review and start', 'Nothing trains until you start it.', !!row],
    query: () => ['Query', 'table', `<dt>Table</dt><dd>${esc(table(c.dataset) ? studioName(table(c.dataset)) : 'No longer in this project')}</dd>
        ${c.other ? `<dt>Joined with</dt><dd>${esc(table(c.other) ? studioName(table(c.other)) : 'a deleted version')}</dd>` : ''}`,
      'Open in Data', 'Nothing is saved until you save a version.', !!table(c.dataset) && (!c.other || !!table(c.other))],
    register: () => ['Register a model', 'cube', `${runLine()}${c.name ? `<dt>Name</dt><dd>${esc(c.name)}</dd>` : ''}${cutLine}${c.note ? `<dt>Notes</dt><dd>${esc(c.note)}</dd>` : ''}`,
      'Review and register', 'Nothing is registered until you confirm.', !!row],
    live: () => {
      const r = row || projectRuns().find((x) => x.versions?.some((v) => v.id === c.version)), v = r?.versions?.find((x) => x.id === c.version);
      return ['Put a model live', 'cube', `${c.version ? `<dt>Model</dt><dd>${v ? esc(`${v.name} · v${v.version}`) : 'A registered version'}</dd>`
        : `${runLine()}<dt>Name</dt><dd>${esc(c.name || row?.target || '')}</dd>${cutLine}`}`,
      'Put live', 'Starts its server on this computer, if your checks pass.', !!row || !!c.version];
    },
    project: () => ['New project', 'overview', `<dt>Name</dt><dd>${esc(c.name)}</dd>${c.goal ? `<dt>Goal</dt><dd>${esc(c.goal)}</dd>` : ''}`,
      same ? 'Open project' : 'Create project', same ? '' : 'This conversation stays here.', !same?.archived],
  }[c.kind]();
  return `<li class="msg plan"><h3>${icon(glyph)}${title}<small>${esc(when(m.at))}</small></h3>
    <dl>${facts}</dl>${c.sql ? `<pre><code>${esc(c.sql)}</code></pre>` : ''}
    <p>${esc(c.reason)}</p>
    <p class="plan-row">${m.started ? `<button class="btn" data-action="open-run" data-dir="${esc(m.started)}">Open run</button>
      <span class="dim">Training started from this plan.</span>` : `<button class="btn primary" data-action="card-open" data-id="${esc(m.id)}" ${ready ? '' : 'disabled'}>${label}</button>
      ${['run', 'extend'].includes(c.kind) ? `<button class="btn" data-action="card-start" data-id="${esc(m.id)}" ${ready ? '' : 'disabled'}>Start now</button>` : ''}
      <span class="dim">${then}</span>`}</p>
    ${!m.started && ['run', 'extend'].includes(c.kind) ? `<p class="dim">Start now: up to ${plural(runDefaults().maxExperiments, 'experiment')} in ${duration(runDefaults().budget)}, without columns that may leak the answer.
      ${mayTrain() || prefs.access === 'ask' ? '' : '<button class="link" data-action="card-always">Let the assistant start runs itself</button>'}</p>` : ''}</li>`;
}

// A script the agent ran is many lines. Its first says enough, and the whole of it is in the tooltip.
function stepLine(text) {
  const [first, ...rest] = text.trim().split('\n');
  return rest.length ? `${first} …${/ \((failed|exit \d+)\)$/.exec(text)?.[0] ?? ''}` : text;
}

function renderItem(m) {
  if (m.kind === 'artifact') return artifactCard(m);
  if (m.kind === 'user') {
    const files = (m.files || []).map((f) => `<span class="chip" title="${esc(f)}">${esc(basename(f))}</span>`).join('');
    return `<li class="msg user">${esc(m.text)}${files ? `<span class="chips">${files}</span>` : ''}</li>`;
  }
  if (m.kind === 'tool') return `<li class="msg tool" title="${esc(m.detail || m.text)}">${esc(stepLine(m.text))}</li>`;
  if (m.kind === 'card') return proposalCard(m);
  if (m.kind === 'error') return `<li class="msg error" role="alert">${esc(m.text)}</li>`;
  if (m.kind === 'note') return `<li class="msg note">${esc(m.text)}</li>`;
  if (m.kind === 'ask') {
    const live = !m.answer && chat.working.has(chat.thread);
    const state = { allowed: 'Allowed', declined: 'Declined' }[m.answer] ?? (live ? '' : 'Not answered before the agent stopped');
    return `<li class="msg ask${live ? ' live' : ''}"><p><b>${esc(m.title)}?</b></p>
      ${m.reason ? `<p class="dim">${esc(m.reason)}</p>` : ''}
      ${m.detail ? `<pre><code>${esc(m.detail)}</code></pre>` : ''}
      ${live ? `<p class="ask-row"><button class="btn primary" data-action="chat-answer" data-id="${esc(m.id)}" data-allow="1">Allow</button>
        <button class="btn" data-action="chat-answer" data-id="${esc(m.id)}">Deny</button></p>` : `<p class="dim">${state}</p>`}</li>`;
  }
  if (m.kind === 'changes') {
    return `<li class="msg changes"><p>${m.files.length === 1 ? 'Changed 1 file' : `Changed ${m.files.length} files`}${m.shared ? '<small>Another thread worked in this folder at the same time, so some of this may be its work.</small>' : ''}</p><ul>${m.files.map((f) => {
      const d = diffs.get(`${m.base} ${m.head} ${f.path}`);
      return `<li><details data-base="${esc(m.base)}" data-head="${esc(m.head)}" data-path="${esc(f.path)}" data-repo="${esc(m.repo ?? '')}" ${d?.open ? 'open' : ''}>
        <summary><span class="st">${STATUS[f.status[0]] ?? esc(f.status)}</span><code>${esc(f.path)}</code></summary>
        <pre class="diff">${d?.html ?? '<span class="dim">Loading</span>'}</pre></details></li>`;
    }).join('')}</ul></li>`;
  }
  return `<li class="msg agent${m.kind === 'draft' ? ' draft' : ''}">${md(m.text)}</li>`;
}

function chatScope() {
  const scope = ['project', 'thread', 'runs', 'projects', 'settings'].includes(state.view) ? 'Project brief and recent runs'
    : state.view === 'run' ? 'Viewing a run on ' + tableName(state.run)
    : { new: runTasks[state.form.task].title, features: 'Features', replay: 'Replay ZIP' }[state.view] ?? projectTools[state.view].name;
  return scope;
}

// What the agent did between two messages folds into one row. An opened row stays open while the log is redrawn.
const openSteps = new Set();
function renderItems(list) {
  const out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i].kind !== 'tool' || list[i + 1]?.kind !== 'tool') { out.push(renderItem(list[i])); continue; }
    const start = i;
    while (list[i + 1]?.kind === 'tool') i++;
    const steps = list.slice(start, i + 1), last = stepLine(steps.at(-1).text), key = `${chat.thread} ${start}`;
    const failed = steps.filter((s) => /\((failed|exit \d+)\)$/.test(s.text)).length;   // as main.js ends a step that went wrong
    out.push(`<li class="msg steps"><details data-steps="${esc(key)}" ${openSteps.has(key) ? 'open' : ''}>
      <summary><b>${steps.length} steps${failed ? `, ${failed} failed` : ''}</b><span title="${esc(last)}">${esc(last)}</span></summary>
      <ul>${steps.map(renderItem).join('')}</ul></details></li>`);
  }
  return out;
}

// Questions to start from, for the page that is open.
function starterPrompts() {
  return {
    studio: ['Review data quality', 'Suggest a DuckDB query', 'Which columns need attention?'],
    features: ['Review my feature set', 'Which features could leak the target?', 'Explain fold-local fitting'],
    lab: ['Refine the experiment goal', 'Review the proposed changes', 'What should I test next?'],
    production: ['Review this model version', 'How should I check for drift?', 'Plan a rollout'],
    replay: ['Explain the replay checks', 'What can change a fold score?', 'Review the environment differences'],
    code: ['Help me edit a pipeline', 'How can I compare custom models?', 'Explain the project environment'],
    run: ['Why did this model win?', 'Compare the fold scores', 'Check for data leakage'],
    new: {
      supervised: ['Help me choose a target', 'How should I split my data?', 'Explain how a run works'],
      forecast: ['Choose a forecast horizon', 'Explain expanding backtests', 'How do I check seasonality?'],
      cluster: ['Which inputs should I use?', 'Compare clustering algorithms', 'Explain silhouette scores'],
      text: ['What can I find in my texts?', 'Which job answers my question?', 'Which models does this use?'],
    }[state.form.task],
  }[state.run?.page === 'replay' ? 'replay' : state.view] || (projectRuns().length ? ['Summarize recent experiments', 'Plan the next experiment', 'Review the project goal'] : ['What can MLAgent do?', 'How do I start my first run?', 'Which planner should I use?']);
}

// The log follows the conversation, through new messages and changes of its size, until someone scrolls up in it.
let following = true;
const atEnd = () => chatLog.scrollHeight - chatLog.scrollTop - chatLog.clientHeight < 60;
const follow = () => { if (following) chatLog.scrollTop = chatLog.scrollHeight; };
chatLog.addEventListener('scroll', () => { if (chatLog.clientHeight) following = atEnd(); });
new ResizeObserver(follow).observe(chatLog);

function renderChat() {
  const here = chat.working.get(chat.thread);
  const items = renderItems(readingOrder(here?.draft ? [...chat.items, { kind: 'draft', text: here.draft }] : chat.items));
  if (here) items.push(`<li class="msg note busy">${here.stopping ? 'Stopping' : here.step ? `<span id="step-now">${esc(stepNow(here.step))}</span>` : `${AGENT_NAMES[here.agent]} is working`}</li>`);
  chat.queue.forEach((q, i) => {
    if (q.thread === chat.thread) {
      items.push(`<li class="msg user queued"><span class="q">Queued for ${AGENT_NAMES[q.agent]}</span>${esc(q.text)}
        <button class="link" data-action="chat-unqueue" data-i="${i}">Remove</button></li>`);
    }
  });
  const inProject = ['project', 'thread', 'runs', 'projects', 'settings', 'features', 'studio', 'lab', 'code', 'production', 'replay'].includes(state.view), inRun = state.view === 'run';
  const home = state.view === 'project';   // its composer starts a thread, and the one behind it is out of sight
  chat.shown = state.view;
  renderThreads();
  const prompts = starterPrompts();
  chatLog.innerHTML = items.join('') || `<li class="chat-empty"><span class="empty-assistant-symbol">${icon('spark')}</span><h3>${inProject ? 'Explore your project' : inRun ? 'Make sense of your results' : 'Set up your run'}</h3><div class="chat-prompts">${prompts.map((prompt) => `<button class="prompt" data-action="chat-prompt" data-prompt="${esc(prompt)}">${esc(prompt)}<span aria-hidden="true">↗</span></button>`).join('')}</div></li>`;
  follow();
  updateGoalButton();
  $('chat-stop').hidden = !here || home;
  $('chat-stop').disabled = !!here?.stopping;
  $('chat-send').textContent = home ? 'Start thread' : here ? 'Queue' : 'Send';
  $('chat-note').textContent = agentNote();
  $('chat-note').title = agentNote(AGENT_NOTES);
  $('chat-scope').textContent = chatScope();
  chatInput.placeholder = home ? 'Ask a question, or drop a table here' : 'Ask, @ to name a run, / for commands';
  chatInput.title = '@ names a run or dataset, / lists commands';
  $('chat-files').innerHTML = chat.files.map((f, i) => `<li class="chip" title="${esc(f)}">${esc(basename(f))}
    <button class="link" data-action="chat-unattach" data-i="${i}" aria-label="Remove ${esc(basename(f))}">&#x2715;</button></li>`).join('');
}

// While a reply streams, only its own element changes.
function renderDraft() {
  const el = chatLog.querySelector('.draft');
  if (!el) { renderChat(); return; }
  el.innerHTML = md(chat.working.get(chat.thread).draft);
  follow();
}

// The model and effort pickers follow the agent; each agent remembers its own choice.
function renderPickers() {
  const p = prefs[chat.agent];
  const models = chat.models[chat.agent] ?? [];
  const model = models.find((m) => m.id === p.model) ?? models.find((m) => m.isDefault);
  const efforts = { claude: CLAUDE_EFFORTS, opencode: OPENCODE_EFFORTS }[chat.agent] ?? model?.efforts ?? [];
  const opt = (v, label, sel) => `<option value="${esc(v)}" ${v === sel ? 'selected' : ''}>${esc(label)}</option>`;
  $('chat-model').innerHTML = opt('', chat.models[chat.agent] ? 'Default model' : 'Loading models', p.model)
    + models.map((m) => opt(m.id, m.name, p.model)).join('');
  $('chat-effort').innerHTML = opt('', 'Default effort', p.effort) + efforts.map((e) => opt(e, `${e[0].toUpperCase()}${e.slice(1)} effort`, p.effort)).join('');
  $('chat-access').value = prefs.access;
  syncPickers();
}

// Settings shows the panel's own pickers a second time. A choice in either place goes through the panel's.
function syncPickers() {
  for (const copy of $('settings').querySelectorAll('[data-for]')) {
    const own = $(copy.dataset.for);
    copy.innerHTML = own.innerHTML;
    copy.value = own.value;
  }
  $('access-note').textContent = AGENT_NOTES[`${chat.agent} ${prefs.access}`];
}
document.addEventListener('change', (e) => {
  const own = $(e.target.dataset.for);
  if (own) {
    own.value = e.target.value;
    own.dispatchEvent(new Event('change', { bubbles: true }));
  } else if (e.target.closest('.chat, #chat-form')) syncPickers();
});

function renderConnections() {
  for (const box of $('chat-links').querySelectorAll('[type=checkbox]')) box.checked = !!prefs.connections[box.name];
  $('chat-custom').innerHTML = prefs.connections.custom.map((c) => `<li class="setting"><span>${esc(c.name)}<small>${esc(c.url)}</small></span>
    <button class="link" type="button" data-remove="${esc(c.name)}" aria-label="Remove ${esc(c.name)}">Remove</button></li>`).join('');
}
// A queued message keeps the connections it was sent with, so the choice is replaced, never changed in place.
function connect(change) {
  prefs.connections = { ...prefs.connections, ...change };
  remember('mlagent.chat', prefs);
  renderConnections();
}

// The chat and the planner picker share one list per agent.
async function loadModels(agent = chat.agent) {
  if (!Object.hasOwn(chat.models, agent) || chat.models[agent]) return;
  try { chat.models[agent] = await api.chatModels(agent); } catch { chat.models[agent] = []; }
  renderPickers();
  if (state.view === 'new' && state.form.planner === agent) {
    const model = main.querySelector('[data-field=model]');
    if (model && !state.form.busy) model.closest('label').outerHTML = plannerModelField(state.form);
  }
}

// The agent CLIs list their models; the offline sequence has none, and the OpenAI API takes MLAGENT_MODEL.
function plannerModelField(f) {
  if (!Object.hasOwn(chat.models, f.planner)) return '';
  const models = chat.models[f.planner];
  if (!models) loadModels(f.planner);
  // A forked run may name a model the list no longer has; keep it selectable.
  const list = f.model && !models?.some((m) => m.id === f.model) ? [{ id: f.model, name: f.model }, ...(models ?? [])] : models ?? [];
  return `<label class="field"><span>Model</span><select data-field="model">
    <option value="">${models ? 'Default model' : 'Loading models'}</option>
    ${list.map((m) => `<option value="${esc(m.id)}" ${m.id === f.model ? 'selected' : ''}>${esc(m.name)}</option>`).join('')}
  </select></label>`;
}

// What the agent is told about the thread with every message: the setup, and the results so far.
function threadContext() {
  if (state.view === 'features') return projectBrief() + '\nFeature draft ' + JSON.stringify(state.form.featureDraft?.recipe || null);
  if (state.view === 'replay') return projectBrief() + '\n' + replayContext();
  if (state.view === 'production') return projectBrief() + '\nProduction workspace. ' + productionContext();
  if (state.view === 'code') return projectBrief() + '\nThe Code page is open beside the thread.';
  if (state.view === 'lab') return projectBrief() + '\n' + labContext();
  if (state.view === 'studio') return projectBrief() + '\n' + studioContext();
  return projectBrief() + '\n\n' + (['project', 'thread', 'runs', 'projects', 'settings'].includes(state.view) ? 'No page is open beside the thread.' : runContext())
    + (state.run?.page === 'replay' ? '\n' + replayContext() : '');
}

function runContext() {
  const r = state.view === 'run' ? state.run : null;
  if (!r) {
    const f = state.form;
    if (!f.data) return runTasks[f.task].detail + '. No table has been chosen yet.';
    if (f.task !== 'supervised') return JSON.stringify({
      task: f.task, table: f.data, rows: f.nRows, columns: f.columns, settings: f.analysis,
      winner: f.result?.winner, metric: f.result?.metric,
    });
    return [`Table: ${f.data} (${plural(f.nRows, 'row')}; columns: ${f.columns.join(', ')}).`,
      `Column to predict: ${f.target || 'not chosen'}${f.targetTask ? `, as ${f.targetTask}` : ''}${f.positive ? `, to catch ${f.positive}` : ''}. Holdout: ${f.holdout}% of rows.`,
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
    r.running ? `The run is still in progress: ${r.status || 'working'}.` : r.error ? r.error : stopSentence(r.stopReason));
  if (r.holdout) {
    lines.push(`The winner scored ${fmt(r.holdout.score)} on the ${plural(r.holdout.rows, 'row')} held out.`);
    if (holdoutUses(r) > 1) lines.push('Other runs use the same split settings. Selecting by repeated holdout results can bias this score.');
  } else if (!r.running && r.winnerId != null) lines.push('No rows were held out, so there is no unbiased score.');
  lines.push('Experiments so far:');
  // ponytail: the first 60 experiments; run.json has the rest once the run finishes.
  for (const e of r.experiments.slice(0, 60)) {
    const result = e.status === 'ok' ? `${fmt(show(e.score, m))} ±${fmt(e.score_std)}`
      : e.status === 'pruned' ? e.error : e.status === 'rejected' ? `rejected by the gate: ${e.rejection_reasons[0]}` : `failed to fit: ${e.error}`;
    lines.push(`${e.id}. ${e.label}${e.stage === 'baseline' ? ' (baseline)' : ''}: ${result}${e.id === r.winnerId ? ' (winner)' : ''}`);
  }
  return lines.join('\n');
}

// Show the conversation that belongs to what is on screen. Called on every render.
const composers = new Map();
let loadingChat = 0;
async function syncChat() {
  const thread = researchKey();
  if (thread === chat.thread) {
    if (chat.shown !== state.view || $('chat-scope').textContent !== chatScope()) renderChat();
    return;
  }
  const request = ++loadingChat;
  if (chat.thread !== null) composers.set(chat.thread, { text: chatInput.value, files: chat.files });
  chatInput.value = composers.get(thread)?.text || '';
  chat.files = composers.get(thread)?.files || [];
  chat.thread = thread;
  chat.items = [];
  following = true;
  renderChat();
  let saved;
  try { saved = await api.chatLoad(thread); }
  catch (err) {
    if (request === loadingChat) {
      chat.items = [{ kind: 'error', text: errText(err) }];
      renderChat();
    }
    return;
  }
  if (request !== loadingChat || thread !== chat.thread) return;   // the user moved on while this loaded
  chat.items = saved.items;
  if (saved.agent && saved.agent !== chat.agent) { chatAgent.value = chat.agent = saved.agent; renderPickers(); loadModels(); }
  renderChat();
}

// A message for a busy thread waits in the queue; the settings are the ones in force when each was written.
function enqueue(text, agent = chat.agent) {
  noteHands();
  chat.queue.push({ thread: chat.thread, text, agent, files: chat.files, about: assistantInstruction() + mentions(text) + researchContext() + '\n' + threadContext(), access: prefs.access, trains: mayTrain() ? runDefaults() : null, connections: prefs.connections, ...prefs[agent] });
  chat.files = [];
  following = true;   // whoever sends a message wants to see it and its answer
  if (chat.thread === researchKey()) (desk().last ??= {})[researchId()] = Date.now();   // the sidebar puts it first
  pump();
  renderChat();
}

// Sends the first message of every thread that is free.
function pump() {
  const next = chat.queue.find((q) => !chat.working.has(q.thread));
  if (!next) return;
  chat.queue.splice(chat.queue.indexOf(next), 1);
  const { thread, ...msg } = next;
  chat.working.set(thread, { agent: msg.agent, draft: '', stopping: false });
  if (thread === chat.thread) hands = false;   // whoever asks wants to see the answer
  api.chatSend(next).catch((err) => {
    chat.working.delete(thread);
    if (thread === chat.thread) chat.items.push({ kind: 'error', text: errText(err) });
    renderChat();
    pump();
  });
  pump();
}

function submitChat() {
  if (state.view === 'project') return startThread();
  const text = chatInput.value.trim();
  if (!text) return;
  chatInput.value = '';
  enqueue(text);
}

function attach(paths) {
  chat.files.push(...paths.filter((p) => p && !chat.files.includes(p)));
  showChat(true);
  renderChat();
  chatInput.focus();
}

Object.assign(actions, {
  'chat-prompt'(el) { chatInput.value = el.dataset.prompt; updateGoalButton(); chatInput.focus(); },
  'chat-new'() {
    if (chat.working.has(chat.thread) || !chat.items.length) return;
    if (chat.thread && !confirm('Clear messages and activity links in this thread? Saved resources will remain in the project.')) return;
    api.chatNew(chat.thread).then(() => loadLinks());
    chat.items = [];
    renderChat();
    chatInput.focus();
  },
  'chat-toggle'() {
    showChat(document.body.classList.contains('chat-hidden'));
    if (!narrowWindow.matches) remember('mlagent.assistantOpen', !document.body.classList.contains('chat-hidden'));
    if (!document.body.classList.contains('chat-hidden')) chatInput.focus();
    else document.querySelector('.assistant-toggle').focus();
  },
  'chat-stop'() { chat.working.get(chat.thread).stopping = true; renderChat(); api.chatStop(chat.thread); },
  async 'chat-answer'(el) {
    const m = chat.items.find((i) => i.id === el.dataset.id);
    const allow = !!el.dataset.allow;
    if (await api.chatAnswer(el.dataset.id, allow) && m) m.answer = allow ? 'allowed' : 'declined';
    else if (m) m.answer = 'expired';
    if (!chat.items.some((i) => i.kind === 'ask' && !i.answer)) chat.asking.delete(chat.thread);
    renderChat();
  },
  'chat-unqueue'(el) { chat.queue.splice(Number(el.dataset.i), 1); renderChat(); },
  'chat-unattach'(el) { chat.files.splice(Number(el.dataset.i), 1); renderChat(); },
  async 'chat-attach'() { attach(await api.chatPickFiles()); },
  'second-opinion'() {
    showChat(true);
    enqueue(SECOND_OPINION, chat.agent === 'claude' ? 'codex' : 'claude');
  },
});

$('chat-form').addEventListener('submit', (e) => { e.preventDefault(); submitChat(); });
chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); submitChat(); }
});

// Switching agents keeps the transcript; the main process notes the switch on the next message.
chatAgent.addEventListener('change', () => { chat.agent = chatAgent.value; renderPickers(); loadModels(); render(); renderChat(); });
$('chat-model').addEventListener('change', (e) => {
  prefs[chat.agent].model = e.target.value;
  prefs[chat.agent].effort = '';   // efforts differ between models
  remember('mlagent.chat', prefs);
  renderPickers();
});
$('chat-effort').addEventListener('change', (e) => { prefs[chat.agent].effort = e.target.value; remember('mlagent.chat', prefs); });
$('chat-links').addEventListener('change', (e) => { if (e.target.type === 'checkbox') connect({ [e.target.name]: e.target.checked }); });
$('chat-custom').addEventListener('click', (e) => {
  const { remove } = e.target.dataset;
  if (remove) connect({ custom: prefs.connections.custom.filter((c) => c.name !== remove) });
});
$('link-form').addEventListener('input', () => $('link-form').elements.name.setCustomValidity(''));
$('link-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const { name, url } = Object.fromEntries(new FormData(e.target));
  if (['mlagent', 'kaggle', 'huggingface', ...prefs.connections.custom.map((c) => c.name)].includes(name)) {
    e.target.elements.name.setCustomValidity('This name is taken.');
    return e.target.reportValidity();
  }
  connect({ custom: [...prefs.connections.custom, { name, url }] });
  e.target.reset();
});
renderConnections();
$('chat-access').addEventListener('change', (e) => { prefs.access = e.target.value; remember('mlagent.chat', prefs); renderChat(); });

// The window never navigates, so a link in a reply or a notebook goes to the browser.
document.addEventListener('click', (e) => {
  const link = e.target.closest?.('a[href]');
  if (!link) return;
  e.preventDefault();
  api.openLink(link.href).catch((err) => alert(errText(err)));
});

// Diffs load when first opened. 'toggle' does not bubble, so it is caught on the way down.
chatLog.addEventListener('toggle', async (e) => {
  const d = e.target;
  following = atEnd();   // opened rows push the end away, and the reader stays with them
  if (d.dataset.steps) return void openSteps[d.open ? 'add' : 'delete'](d.dataset.steps);
  if (d.tagName !== 'DETAILS' || !d.dataset.base) return;
  const key = `${d.dataset.base} ${d.dataset.head} ${d.dataset.path}`;
  const entry = diffs.get(key) ?? {};
  entry.open = d.open;
  diffs.set(key, entry);
  if (!d.open || entry.html) return;
  try {
    entry.html = diffHtml(await api.chatDiff(d.dataset.base, d.dataset.head, d.dataset.path, d.dataset.repo));
  } catch (err) {
    entry.html = `<span class="dim">${esc(errText(err))}</span>`;
  }
  d.querySelector('.diff').innerHTML = entry.html;
}, true);

// Dataset drops must never become assistant attachments.
main.addEventListener('dragover', e => {
  e.target.closest('[data-drop]')?.classList.add('dragging');
});
main.addEventListener('dragleave', e => {
  const zone = e.target.closest('[data-drop]');
  if (zone && !zone.contains(e.relatedTarget)) zone.classList.remove('dragging');
});
// Electron would otherwise open a dropped file in the window.
document.addEventListener('dragover', (e) => e.preventDefault());
document.addEventListener('drop', (e) => {
  e.preventDefault();
  const zone = e.target.closest('[data-drop]');
  const paths = [...e.dataTransfer.files].map(api.pathOf);
  if (!zone) return attach(paths);
  zone.classList.remove('dragging');
  if (zone.dataset.drop === 'studio') {
    if (paths.length === 1 && paths[0]) importStudio(paths[0]);
    else { studioState().error = 'Drop one local table at a time.'; render(); }
    return;
  }
  if (state.form.busy) return;
  if (paths.length !== 1 || !/\.(csv|parquet|pq|xlsx)$/i.test(paths[0])) {
    return fail('Drop one CSV, Parquet or Excel (.xlsx) file at a time.');
  }
  setData(paths[0]);
});
chatInput.addEventListener('paste', async (e) => {
  const files = [...e.clipboardData.files];
  if (!files.length) return;
  e.preventDefault();
  // A copied file has a path; a screenshot exists only in the clipboard, so it is saved first.
  attach(await Promise.all(files.map(async (f) => api.pathOf(f) || api.chatPaste(f.name || 'pasted.png', new Uint8Array(await f.arrayBuffer())))));
});

api.onChatEvent((ev) => {
  const { thread, ...item } = ev;
  if (item.kind === 'lab') {
    // The assistant left a proposal for review.
    const d = desks.get(item.project);
    if (d?.lab) d.lab.saved = item.state;
    if (project.id === item.project) { renderResearch(); render(); }
    return;
  }
  if (item.kind === 'launched') {
    // The assistant started a run, or put it in the queue.
    const { dir } = launched({ status: 'Loading the data', ...item.run });
    renderTabs();
    updateLimits();
    if (state.run?.dir === dir) openTab(runKey(dir), false);   // models it adds to the run on screen
    else followTo(thread, item.run.project, () => openTab(runKey(dir)));
    return;
  }
  const live = chat.working.get(thread);
  if (item.kind === 'step') {
    if (live) live.step = item.text;
    if (thread === chat.thread) renderChat();
    return;
  }
  if (item.kind === 'show') {
    if (live && beside[item.tool]) live.showed = true;
    return shown(thread, item).catch(console.error);
  }
  if (item.kind === 'artifact' && item.type === 'run') loadLinks();
  if (item.kind === 'changes' && item.repo && !live?.showed) {
    const file = item.files.find((f) => /\.(py|ipynb)$/.test(f.path));
    if (file) followTo(thread, item.repo, () => showCode(file.path));
  }
  if (item.kind === 'changes' && item.repo) desks.get(item.repo)?.code?.wrote(item.files.map((f) => f.path));
  if (item.kind === 'ask') { chat.asking.add(thread); renderThreads(); }   // the sidebar says so, whichever thread is open
  if (item.kind === 'done') {
    chat.working.delete(thread);
    chat.asking.delete(thread);
    const [, owner, id = 'main'] = thread.split(':');
    if (desks.has(owner)) (desks.get(owner).last ??= {})[id] = Date.now();   // the reply is its latest message
    if (thread === chat.thread) for (const m of chat.items) if (m.kind === 'ask' && !m.answer) m.answer = 'expired';
    refreshRuns();   // the agent may have started a run
    pump();
  } else if (item.kind === 'delta') {
    if (live) live.draft += item.text;   // kept while another thread is open
    if (live && thread === chat.thread) renderDraft();
    return;
  } else {
    if (live && item.kind === 'text') live.draft = '';
    if (thread !== chat.thread) return;
    if (item.kind !== 'started') chat.items.push(item);
    else for (const i of chat.items) if (i.kind === 'card' && i.id === item.id) i.started = item.dir;
  }
  renderChat();
});

// ------------------------------------------------------------------ scheduled re-runs
// A separate worker owns schedules. The window refreshes status and reports completed jobs.
const schedules = {};
let scoring = [];   // the entries that score a table with a production model
let schedulesLoaded = false;

// Everything a schedule has done, newest first.
function pastOutcomes(s) {
  const past = [...(s.history || [])].reverse();
  return past.length < 2 ? '' : `<details><summary>Past outcomes · ${past.length}</summary>${past.map((h) => `<div class="prod-event"><time>${esc(when(h.at))}</time>${esc(h.text)}
    ${s.kind !== 'score' && state.runs.some((r) => r.dir === h.dir) ? `<button class="link" data-action="open-run" data-dir="${esc(h.dir)}">Open run</button>` : ''}</div>`).join('')}</details>`;
}

async function setSchedule(every) {
  try {
    await api.setSchedule(state.run.dir, every || 'off');
    await refreshSchedules();
    render();
  } catch (error) { fail(error); }
}

const notify = (title, body) => { if (remembered('mlagent.notify', true)) new Notification(title, { body }); };

async function refreshSchedules() {
  try {
    const saved = await api.schedules();
    const previous = { ...schedules };
    for (const key of Object.keys(schedules)) delete schedules[key];
    const before = new Map(scoring.map((s) => [s.key, s.last?.at])), drawn = JSON.stringify(scoring);
    let checked = false;
    scoring = saved.filter((s) => s.kind === 'score');
    for (const s of scoring) {
      // A daily success is not news. A shift in the data or a failure is.
      if (schedulesLoaded && (s.last?.alert || s.last?.failed) && !s.last.running && s.last.at !== before.get(s.key)) {
        notify(`MLAgent · ${s.model}`, s.last.text);
      }
      if (schedulesLoaded && s.project === project.id && s.last && !s.last.running && s.last.at !== before.get(s.key)) checked = true;
    }
    for (const s of saved.filter((s) => s.kind !== 'score')) {
      const key = projectKey(s);
      schedules[key] = { ...s, next: s.next * 1000 };
      if (schedulesLoaded && s.last && !s.last.running && s.last.at !== previous[key]?.last?.at) {
        notify('MLAgent scheduled run', s.last.text);
      }
    }
    if (!schedulesLoaded) {
      // Transfer schedules saved by older desktop versions into the persistent worker.
      const legacy = remembered('mlagent.schedules', {});
      for (const [key, s] of Object.entries(legacy)) {
        const run = state.runs.find((r) => projectKey(r) === key);
        if (run && !schedules[key]) await api.setSchedule(run.dir, s.every);
      }
      remember('mlagent.schedules', {});
    }
    schedulesLoaded = true;
    const shown = main.querySelector('.scoring'), prod = prodState();
    if (checked && prod.data) prodRequest('list');   // the check history has a new point
    else if (shown && !prod.busy && JSON.stringify(scoring) !== drawn) shown.outerHTML = prodSchedules(prodSelected(prod.data), prod.data.versions);
    renderRuns();
    refreshNeeds();
  } catch (error) { console.error(error); }
}

async function refreshWorkspace() {
  try { await refreshRuns(); await refreshSchedules(); }
  catch (err) { console.error(err); }
}

function showChat(visible) {
  document.body.classList.toggle('chat-hidden', !visible);
  document.querySelector('.assistant-toggle').setAttribute('aria-expanded', String(visible));
}
const foldSide = (folded) => document.body.classList.toggle('side-folded', folded);
foldSide(remembered('mlagent.sideFolded', false));
const narrowWindow = matchMedia('(max-width: 1100px)');
showChat(!narrowWindow.matches && remembered('mlagent.assistantOpen', true));

// The thread takes the wider half, or the width it was last dragged to. The page beside it always keeps room for a table.
const chatEdge = document.getElementById('chat-resize');
function chatWidth(width, keep = true) {
  const most = innerWidth - document.querySelector('.side').offsetWidth - 420;
  const w = Math.round(Math.max(300, Math.min(width, most)));
  document.documentElement.style.setProperty('--chat-width', w + 'px');
  chatEdge.setAttribute('aria-valuemax', most);
  chatEdge.setAttribute('aria-valuenow', w);
  if (keep) remember('mlagent.threadWidth', w);
}
if (remembered('mlagent.threadWidth', 0)) chatWidth(remembered('mlagent.threadWidth', 0), false);
chatEdge.addEventListener('pointerdown', (event) => {
  event.preventDefault();   // no text is selected on the way
  chatEdge.setPointerCapture(event.pointerId);
  const drag = (e) => chatWidth(e.clientX - document.querySelector('.side').offsetWidth);
  chatEdge.addEventListener('pointermove', drag);
  chatEdge.addEventListener('pointerup', () => chatEdge.removeEventListener('pointermove', drag), { once: true });
});
chatEdge.addEventListener('keydown', (event) => {
  const step = { ArrowLeft: -24, ArrowRight: 24 }[event.key];
  if (step) chatWidth(document.getElementById('assistant-panel').offsetWidth + step);
});
// Twice on the edge puts the width back to the window's own.
chatEdge.addEventListener('dblclick', () => {
  document.documentElement.style.removeProperty('--chat-width');
  chatEdge.removeAttribute('aria-valuenow');
  remember('mlagent.threadWidth', 0);
});
narrowWindow.addEventListener('change', (event) => { if (event.matches) showChat(false); });
document.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape' || document.querySelector('dialog[open], :popover-open')) return;
  if (document.body.classList.contains('navigation-open')) {
    document.body.classList.remove('navigation-open');
    const toggle = document.querySelector('.navigation-toggle');
    toggle.setAttribute('aria-expanded', 'false');
    toggle.focus();
  } else if (narrowWindow.matches && !document.body.classList.contains('chat-hidden')) {
    showChat(false);
    document.querySelector('.assistant-toggle').focus();
  }
});

renderPickers();
initWorkspace().then(() => {
  codeTools.bind();
  bindProduction();
  bindReplay();
  bindLab();
  bindExperiments();
  bindEvaluation();
  bindWorkspace();
  setInterval(refreshWorkspace, 30000);
}).catch(err => {
  main.innerHTML = `<p class="error" role="alert">Could not load workspace. ${esc(errText(err))}</p>`;
});
