// Diagnostics use validation predictions. Interactive scoring always uses the packaged winner.
const evaluationCandidates = run => run.experiments.filter(e => e.status === 'ok' && e.oof);
const percentage = n => n == null ? '—' : (n * 100).toFixed(1) + '%';
const evNumber = v => typeof v === 'number' ? studioNum(v) : esc(v);
// Tiles summarise a sample, so three digits are plenty. The full value stays in the tooltip.
const evTile = v => typeof v !== 'number' ? esc(v) : Number.isInteger(v) ? v.toLocaleString() : Math.abs(v) >= 100 ? Math.round(v).toLocaleString() : String(+v.toPrecision(3));
const evSelect = (label, key, choices, value) => `<label>${esc(label)}<select data-eval="${key}">${studioOptions(choices.map(([k,v]) => [String(k),v]), String(value ?? ''))}</select></label>`;
const evTable = (labels, rows) => `<div class="ev-scroll"><table><thead><tr>${labels.map(l => `<th>${esc(l)}</th>`).join('')}</tr></thead><tbody>${rows.map(row => `<tr>${row.map(v => `<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;

function evaluationPlot(title, pairs, axes, scatter = false) {
  const values = pairs.flat();
  const lo = scatter ? Math.min(...values) : 0, hi = scatter ? Math.max(...values) : 1;
  const pos = v => 8 + 184 * (v - lo) / (hi - lo || 1);
  const coords = pairs.map(([x,y]) => [pos(x), 200 - pos(y)]);
  return `<figure><strong>${title}</strong><svg viewBox="0 0 200 200" role="img" aria-label="${title}">
    <path d="M8 8 V192 H192 M8 100 H192 M100 8 V192" stroke="var(--rule)" fill="none"/>
    ${title === 'Precision–recall' ? '' : '<path d="M8 192 L192 8" stroke="var(--slate)" stroke-dasharray="4 4"/>'}
    ${scatter ? coords.map(([x,y]) => `<circle cx="${x}" cy="${y}" r="2" fill="var(--signal)" opacity=".55"/>`).join('')
      : `<polyline points="${coords.join(' ')}" fill="none" stroke="var(--signal)" stroke-width="2.5"/>${coords.length === 1 ? `<circle cx="${coords[0][0]}" cy="${coords[0][1]}" r="3" fill="var(--signal)"/>` : ''}`}
    </svg><figcaption>${axes} · ${studioNum(lo)}–${studioNum(hi)}</figcaption></figure>`;
}

function evaluationCharts(r) {
  if (r.hist) {
    const [edges, counts] = r.hist;
    return `<div class="ev-plots">${evaluationPlot('Actual vs predicted', r.scatter, 'Actual → · Predicted ↑', true)}
      <figure><strong>Residuals</strong><div class="ev-hist">${counts.map((n,i) =>
        `<i title="${studioNum(edges[i])} to ${studioNum(edges[i+1])} · ${n} rows" style="height:${100*n/Math.max(...counts)}%"></i>`).join('')}</div>
        <figcaption>Actual − predicted · ${studioNum(edges[0])} to ${studioNum(edges.at(-1))}</figcaption></figure></div>`;
  }
  const axes = ['False positive → · True positive ↑','Recall → · Precision ↑','Predicted → · Observed ↑'];
  const curves = r.curves ? `<div class="ev-plots">${Object.entries(r.curves).map(([k,v],i) => evaluationPlot(k,v,axes[i])).join('')}</div>` : '';
  if (!r.matrix) return '<p class="dim">The matrix supports up to 60 classes.</p>';
  const max = Math.max(...r.matrix.flat());
  const rows = r.matrix.map((row,i) => {
    const actual = row.reduce((a,b) => a+b,0), predicted = r.matrix.reduce((a,b) => a+b[i],0);
    return [esc(r.labels[i]), ...row.map((n,j) => `<button data-action="ev-cell" data-i="${i}" data-j="${j}" ${n ? '' : 'disabled'}
      title="Actual ${esc(r.labels[i])}, predicted ${esc(r.labels[j])}" style="background:color-mix(in srgb,var(--${i===j?'signal':'danger'}) ${n ? 10+35*n/max : 0}%,transparent)">${n}</button>`),
      predicted ? percentage(row[i]/predicted) : '—', actual ? percentage(row[i]/actual) : '—'];
  });
  return `<h2>Confusion matrix</h2><p class="dim">Select a count to see its rows.</p>
    <div class="ev-matrix">${evTable(['Actual ↓ / Predicted →', ...r.labels,'Precision','Recall'],rows)}</div>${curves}`;
}

const evWhere = where => where.map(([c,v]) => c+' = '+v).join(' and ');

function evaluationSlices(s, classes) {
  const shown = v => classes ? percentage(v) : evTile(v);
  if (!s.slices.length) return `<p class="dim">No group of ${s.least} or more rows does clearly worse than the overall ${esc(s.metric.toLowerCase())} of ${shown(s.overall)}.</p>`;
  return `<h2>Weak groups</h2><p class="dim">${esc(s.metric)} is ${shown(s.overall)} overall. Confirm a group on new rows before acting on it.</p>
    ${evTable(['Group','Rows',s.metric,'Against overall',''],s.slices.map((g,i) => [esc(evWhere(g.where)),g.rows,shown(g.error),g.lift.toFixed(2)+'×',
      `<button class="link" data-action="ev-slice" data-i="${i}">Show rows</button>`]))}`;
}

function evaluationLearning(c) {
  const all = [...c.train,...c.validation], lo = Math.min(...all), hi = Math.max(...all), top = Math.max(...c.sizes);
  const line = (ys,color) => `<polyline points="${ys.map((y,i) => [8+184*c.sizes[i]/top, 192-184*(y-lo)/(hi-lo||1)]).join(' ')}" fill="none" stroke="var(--${color})" stroke-width="2.5"/>`;
  return `<h2>Learning curve</h2><p>${esc(c.verdict)}</p><div class="ev-plots"><figure><svg viewBox="0 0 200 200" role="img" aria-label="Learning curve">
    <path d="M8 8 V192 H192" stroke="var(--rule)" fill="none"/>${line(c.train,'slate')}${line(c.validation,'signal')}</svg>
    <figcaption>Training rows → · ${esc(metricName(c.metric))} ${studioNum(lo)}–${studioNum(hi)} ↑ · grey training, colour validation</figcaption></figure>
    ${evTable(['Rows','Training','Validation','Fold spread'],c.sizes.map((n,i) => [n.toLocaleString(),evTile(c.train[i]),evTile(c.validation[i]),'±'+evTile(c.spread[i])]))}</div>
    <p class="dim">Refitted on the first ${c.folds} folds at each size.</p>`;
}

// Of two classes, the one the cut-off and its costs are about: the second, unless the run chose the first.
const evCaught = r => r.labels[r.caught ?? 1];

// ---- what-if: the packaged winner scores one row while its inputs are being changed
const chance = v => (v > .01 && v < .99 ? Math.round(100*v) : +(100*v).toFixed(1))+'%';

// The answer and its explanation are separate, so a screen reader hears only the answer as it changes.
function whatIf(run,d) {
  const w = d.what;
  if (d.error) return [`<p class="error" role="alert">${esc(d.error)}</p>`,''];
  if (!w) return ['<p class="busy">Scoring the row…</p>',''];
  const likely = w.of.startsWith('P('), regression = w.of === 'prediction';
  const label = regression ? 'Predicted '+run.target : likely ? 'Chance of '+w.of.slice(2,-1) : 'Predicted '+run.target;
  // A cut-off on calibrated probabilities says nothing about the raw chance shown here.
  const cut = likely && run.profile.classes?.length === 2 ? savedCutoff(run) : null, outcome = w.of.slice(2,-1);
  const verdict = cut && !cut.calibrate ? {is:w.output >= cut.threshold ? outcome : run.profile.classes.map(String).find(c => c !== outcome), at:`your ${+Number(cut.threshold).toFixed(4)} cut-off`}
    : {is:w.prediction, at:'the usual 0.50 cut-off'};
  const others = regression ? evTile(w.typical) : chance(w.typical);
  const lines = [regression && w.low != null && `About 90% of the time the true value is between <b>${evTile(w.low)}</b> and <b>${evTile(w.high)}</b>.`,
    likely && run.profile.classes?.length === 2 && `Predicts “${esc(verdict.is)}” at ${verdict.at}.`,
    !regression && !likely ? 'This model gives no probabilities.' : `Other rows average ${others}.`].filter(Boolean);
  const max = Math.max(...w.effects.map(e => Math.abs(e.effect)),1e-12);
  const moved = v => regression ? evTile(v) : (+(100*v).toPrecision(2))+' pt';
  return [`<p class="dim">${esc(label)}</p><p class="what-big">${regression ? evTile(w.output) : likely ? chance(w.output) : esc(w.prediction)}</p>
    ${lines.map(l => `<p class="dim">${l}</p>`).join('')}
    ${w.warnings.map(t => `<p class="note">${esc(t)}</p>`).join('')}`,
    `<h3>Compared with other rows ${hint('What each input adds or removes on its own, against the values of 100 other rows. Inputs change one at a time, so the bars do not add up to the prediction.'+(w.skipped ? ' '+w.skipped+' inputs past the first 60 were not tested.' : ''))}</h3>
    <ul class="ev-why">${w.effects.map(({name,value,effect}) => `<li><span title="${esc(name)} = ${value == null ? 'missing' : esc(value)}">${esc(name)}</span>
      <i class="${effect < 0 ? 'down' : ''}" style="--w:${(50*Math.abs(effect)/max).toFixed(1)}%"></i><b>${effect > 0 ? '+' : ''}${moved(effect)}</b></li>`).join('') || '<li>No single input moves this prediction.</li>'}</ul>
    ${w.words?.length ? `<h3>Words that move it</h3><ul class="ev-why">${(most => w.words.map(({name,word,effect}) => `<li><span title="${esc(word)} in ${esc(name)}">${esc(word)}</span>
      <i class="${effect < 0 ? 'down' : ''}" style="--w:${(50*Math.abs(effect)/most).toFixed(1)}%"></i><b>${effect > 0 ? '+' : ''}${moved(effect)}</b></li>`).join(''))(Math.max(...w.words.map(e => Math.abs(e.effect))))}</ul>
    <p class="dim">What the prediction loses without the word.</p>` : ''}`];
}

function whatInput(c,i,value) {
  const id = `data-feature="${i}"`, v = value ?? '';
  if (c.dtype === 'numeric') {
    const span = c.max - c.min, step = c.whole ? 1 : 10**Math.floor(Math.log10(span/100 || 1));
    return `<label>${esc(c.name)}<input type="number" step="any" ${id} value="${esc(v)}" placeholder="Missing"></label>
      ${span > 0 ? `<input type="range" min="${c.min}" max="${c.max}" step="${step}" data-slide="${i}" value="${v === '' ? (c.min+c.max)/2 : esc(v)}" aria-label="${esc(c.name)}">` : ''}`;
  }
  if (c.kind === 'text') return `<label class="wide">${esc(c.name)}<textarea rows="3" ${id} placeholder="Missing">${esc(v)}</textarea></label>`;
  if (!c.categories) return `<label class="wide">${esc(c.name)}<input type="text" ${id} value="${esc(v)}" placeholder="Missing"></label>`;
  const options = c.categories.map(String);
  if (v !== '' && !options.includes(String(v))) options.unshift(String(v));
  return `<label>${esc(c.name)}<select ${id}>${studioOptions([...options.map(o => [o,o]),['','Missing']],String(v))}</select></label>`;
}

function evaluationRows(d) {
  const r = d.result, q = d.query;
  const names = {row:'Source row',fold:'Fold',actual:'Actual',pred:'Prediction',other:'Comparison',confidence:'Confidence',positive:'P('+evCaught(r)+')',residual:'Residual'};
  const filters = [['','All rows'], ...(r.labels.length ? [['errors','Misclassified']] : [['over','Overpredicted'],['under','Underpredicted']]),
    ...(q.compare ? [['different','Disagreements']] : []), ...(q.filter === 'cell' ? [['cell',r.labels[q.actual]+' → '+r.labels[q.pred]]] : [])];
  return `<section id="ev-rows"><h2>Row inspector</h2><form class="ev-controls" id="ev-search">
    ${evSelect('Show','filter',filters,q.filter)}<label>Source row<input type="number" name="row" min="1" value="${esc(q.row)}" placeholder="All"></label>
    <button class="btn">Find</button><span class="dim">${r.matched.toLocaleString() + (r.matched === 1 ? ' match' : ' matches')} · largest errors first</span></form>
    ${evTable(r.columns.map(c => names[c]),r.rows.map(row => r.columns.map(k => k === 'row' ?
      `<button class="link" data-action="ev-row" data-row="${row.row}">#${row.row} ↗</button>` :
      ['positive','confidence'].includes(k) ? percentage(row[k]) : evNumber(row[k]))))}
    <div class="ev-controls"><button class="btn" data-action="ev-prev" ${q.offset ? '' : 'disabled'}>Previous</button>
    <span>${r.matched ? q.offset+1 : 0}–${q.offset+r.rows.length} of ${r.matched}</span>
    <button class="btn" data-action="ev-next" ${q.offset+30 < r.matched ? '' : 'disabled'}>Next</button></div></section>`;
}

// ---- cut-off: two costs decide where a two-class model draws the line
const cutCost = ([,,alarms,missed], c) => missed * c.miss + alarms * c.alarm;
// The cheapest cut-off. Equal costs go to the one nearest the usual 0.50.
const cheapest = (cutoffs, c) => cutoffs.reduce((a,b) => {
  const gap = cutCost(b,c) - cutCost(a,c);
  return gap < 0 || (!gap && Math.abs(b[0]-.5) < Math.abs(a[0]-.5)) ? b : a;
});
const evCosts = d => d.costs?.miss > 0 && d.costs?.alarm > 0 ? d.costs : null;
// The cut-off chosen for a run's winner outlives the page, so registering the model later takes it along.
const cutoffKey = dir => sessionKey + '.cutoff.' + dir;
function savedCutoff(row) {
  const cut = row && remembered(cutoffKey(row.dir), null);
  return cut && cut.id === (row.winner?.id ?? row.winnerId) ? cut : null;
}
function keepCutoff(run, {id,threshold,calibrate}) {
  if (id == run.winnerId) remember(cutoffKey(run.dir), threshold != null || calibrate ? {id:run.winnerId, threshold:Number(threshold ?? .5), calibrate:!!calibrate} : null);
}
const startCutoff = (run, id) => {
  const cut = id == run.winnerId && savedCutoff(run);
  return cut ? {threshold:cut.threshold, calibrate:cut.calibrate} : {threshold:null, calibrate:false};
};
const costKey = run => sessionKey + '.costs.' + project.id + '.' + projectKey(run);

// Redrawn on its own while the slider moves, so the slider itself is never replaced mid-drag.
function cutoffView(d, at) {
  const r = d.result, c = evCosts(d), yes = '“'+esc(evCaught(r))+'”';
  const [t,caught,alarms,missed,quiet] = r.cutoffs[Math.round(at*100)], rows = caught+alarms+missed+quiet;
  const money = v => v.toLocaleString(undefined,{maximumFractionDigits:v < 100 ? 2 : 0});
  let words = `Catches ${caught.toLocaleString()} of ${(caught+missed).toLocaleString()} ${yes} rows, with ${plural(alarms,'false alarm')}.`, chart = '';
  if (c) {
    const cost = cutCost(r.cutoffs[Math.round(at*100)],c), usual = cutCost(r.cutoffs[50],c);
    const saved = usual ? Math.round(100*(1-cost/usual)) : 0;
    words += ` Costs ${money(cost)} here, ${saved > 0 ? saved+'% less than' : saved < 0 ? -saved+'% more than' : 'the same as'} the usual 0.50 cut-off.`;
    const per = r.cutoffs.map(row => [row[0],1000*cutCost(row,c)/rows]), top = Math.max(...per.map(p => p[1]));
    const ticks = niceTicks(0,top), hi = Math.max(top,ticks.values.at(-1)), y = v => 100-100*v/hi, now = per[Math.round(at*100)][1];
    chart = `<p class="dim">Cost per 1,000 rows at each cut-off</p><div class="cut-chart" role="img" aria-label="Cost per 1,000 rows at each cut-off. ${money(now)} at ${t.toFixed(2)}, ${money(per[50][1])} at 0.50.">
      ${ticks.values.map(v => `<span class="cut-y" style="top:${y(v).toFixed(1)}%">${v.toLocaleString(undefined,{maximumFractionDigits:ticks.decimals})}</span>`).join('')}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="usual" d="M50 0V100"/><path d="M${per.map(([x,v]) => (100*x)+' '+y(v).toFixed(2)).join('L')}"/></svg>
      <i style="left:${100*t}%;top:${y(now).toFixed(1)}%"></i><span class="cut-usual">0.50</span></div>`;
  }
  return `<p class="cut-now"><strong>Predict ${yes} at ${t.toFixed(2)} or higher</strong><span>${words}</span></p>${chart}`;
}

function evaluationCutoff(run,d) {
  const r = d.result, q = d.query, at = q.threshold ?? .5, c = evCosts(d);
  const cost = (key,label) => `<label>${label}<input type="number" min="0" step="any" inputmode="decimal" data-cost="${key}" value="${esc(d.costs?.[key] || '')}" placeholder="Optional"></label>`;
  return `<section class="cutoff" aria-label="Cut-off"><div class="ev-controls">
      ${cost('miss',`Missing a “${esc(evCaught(r))}” costs`)}${cost('alarm',`A false “${esc(evCaught(r))}” costs`)}
      <label class="ev-check"><input type="checkbox" data-eval="calibrate" ${q.calibrate ? 'checked' : ''}> Calibrate probabilities</label></div>
    <div id="cut-view">${cutoffView(d,at)}</div>
    <input type="range" min="0" max="1" step=".01" data-eval="threshold" value="${at}" aria-label="Cut-off">
    <div class="cut-x" aria-hidden="true"><span>0</span><span>0.25</span><span>0.50</span><span>0.75</span><span>1</span></div>
    <div class="ev-controls"><button class="btn" data-action="ev-cheapest" ${c && cheapest(r.cutoffs,c)[0] !== Number(at) ? '' : 'hidden'}>Use cheapest</button>
      <button class="btn" data-action="ev-reset">Reset</button>
      ${q.id == run.winnerId && (q.threshold != null || q.calibrate) ? `<button class="btn primary" data-action="ev-register">Register with this cut-off</button>` : ''}</div>
    <p class="dim">Expect a little less in practice. ${hint('The cut-off was chosen on validation rows.'+(q.calibrate ? ' Each fold is calibrated by an isotonic curve fitted on the others.' : '')+' Your choice is remembered for this run and goes along when you register it. The run’s own model stays unchanged.')}</p></section>`;
}

function evaluationDebugger(run,d) {
  const r = d.result, q = d.query;
  const candidates = evaluationCandidates(run).sort((a,b) => (b.id === run.winnerId) - (a.id === run.winnerId) || b.score - a.score).map(e => [e.id, '#'+e.id+' · '+candidateText(e)]);
  if (!candidates.length) return '<p>This run kept no validation predictions. Fork it to get them. Try it still works.</p>';
  const controls = `<div class="ev-controls">${evSelect('Candidate','id',candidates,q.id)}
    ${evSelect('Compare against','compare',[['','No comparison'],...candidates.filter(([id]) => id != q.id)],q.compare)}
    ${evSelect('Validation fold','fold',[['','All folds'],...Array.from({length:run.validation.folds},(_,i)=>[i+1,'Fold '+(i+1)])],q.fold)}
    ${evSelect('Break down by','group',[['','No grouping'],['@target','Actual target'], ...Object.keys(run.profile.columns).map(c=>[':'+c,c])],q.group)}</div>`;
  if (!r) return controls;
  const score = (k,v) => k === 'Accuracy' ? percentage(v) : evTile(v);
  const metrics = {...r.metrics,...r.auc};
  return `${controls}<p class="dim">${r.count === r.total ? '' : r.count.toLocaleString()+' of '}${plural(r.total,'validation row')} ${hint(`Each row is predicted by a model that did not train on it. The ${run.validation.holdout_rows.toLocaleString()} held-out rows are left out. The scores below pool all folds, so they can differ from the leaderboard’s average.`)}</p>
    ${r.cutoffs ? evaluationCutoff(run,d) : ''}
    <div class="ev-metrics">${Object.entries(metrics).map(([k,v])=>`<div><span>${k}</span><strong title="${evNumber(v)}">${score(k,v)}</strong>
      ${r.alternative?.[k] != null ? `<small>vs #${q.compare} · ${score(k,r.alternative[k])}</small>` : ''}</div>`).join('')}
      ${r.alternative ? `<div><span>${r.labels.length ? 'Disagreement' : 'Mean absolute gap'}</span><strong>${r.labels.length ? percentage(r.difference) : evTile(r.difference)}</strong></div>` : ''}</div>
    ${r.groups ? '<h2>Largest groups</h2>'+evTable(['Group','Rows',r.labels.length ? 'Accuracy':'MAE'],r.groups.map(([k,n,v])=>[esc(k),n,r.labels.length ? percentage(v):evTile(v)])) : ''}
    <div class="ev-controls"><button class="btn" data-action="ev-slices">Find weak groups</button>
      <button class="btn" data-action="ev-learning" title="Refits this candidate fifteen times">Learning curve</button>
      ${q.where ? `<button class="btn" data-action="ev-unslice">Only ${esc(evWhere(q.where))} · Show all rows</button>` : ''}</div>
    ${d.slices ? evaluationSlices(d.slices,r.labels.length) : ''}${d.learning ? evaluationLearning(d.learning) : ''}
    ${evaluationCharts(r)}${evaluationRows(d)}`;
}

function evaluationPlayground(run,d) {
  const head = `<div class="ev-controls"><button class="btn" data-action="ev-batch">Predict file and export…</button>
    ${d.inputs ? '<button class="btn" data-action="ev-typical">Reset to a typical row</button>' : ''}</div>
    ${d.saved ? `<div class="ev-output"><strong>${plural(d.saved.rows,'prediction')} saved to ${esc(d.saved.output)}</strong>${d.saved.warnings.map(w => `<p>${esc(w)}</p>`).join('')}</div>` : ''}`;
  if (!d.inputs) return head+(d.error ? '' : '<p class="busy">Loading the packaged model…</p>');
  const all = d.inputs.inputs.map((c,i) => [c,i]), used = all.filter(([c]) => !c.ignored), ignored = all.filter(([c]) => c.ignored);
  const fields = list => list.map(([c,i]) => `<div class="what-input">${whatInput(c,i,d.values[c.name])}</div>`).join('');
  return `${head}
    ${d.original ? `<div class="ev-metrics"><div><span>Source row</span><strong>#${d.row}</strong></div>
      <div><span>Actual</span><strong>${evNumber(d.original.actual)}</strong></div>
      <div><span>Validation · #${d.original.query.id}${d.original.query.threshold != null ? ' at '+esc(d.original.query.threshold) : ''}</span><strong>${evNumber(d.original.pred)}</strong></div>
      ${d.original.query.compare ? `<div><span>Validation · #${d.original.query.compare}</span><strong>${evNumber(d.original.other)}</strong></div>` : ''}</div>` : ''}
    <div class="whatif"><form id="ev-predict"><h2>${d.row ? 'Source row #'+d.row : 'A typical row'} ${hint('Change anything and the prediction follows. The model was refitted on all rows, so predictions here can differ from the validation results.')}</h2>
      ${fields(used.slice(0,10))}
      ${used.length > 10 ? `<details ${d.more ? 'open' : ''}><summary data-action="ev-more">${plural(used.length-10,'more input')}, less important</summary>${fields(used.slice(10))}</details>` : ''}
      ${ignored.length ? `<p class="dim">The winner does not use ${ignored.map(([c]) => esc(c.name)).join(', ')}.</p>` : ''}
      <button hidden></button></form>
    <section id="what-now" aria-label="Prediction"><div aria-live="polite">${whatIf(run,d)[0]}</div><div>${whatIf(run,d)[1]}</div></section></div>
    `;
}

function renderEvaluation(run) {
  const d = run.evaluation;
  return `<div class="evaluation">
    ${d.error && !(d.play && d.inputs) ? `<p class="error" role="alert">${esc(d.error)}</p>` : ''}
    <div ${d.busy === true ? 'inert' : ''}>${d.play ? evaluationPlayground(run,d) : evaluationDebugger(run,d)}</div></div>`;
}

function bindEvaluation() {
  const current = () => state.run?.evaluation;
  // `quiet` leaves the page alone until the answer arrives, for controls still being moved.
  async function request(action, extra = {}, {scroll = false, quiet = false} = {}) {
    const run = state.run, d = current();
    if (d.busy) { d.next = [action,extra,{scroll,quiet}]; return; }   // the latest request wins
    d.busy = quiet ? 'quietly' : true;
    d.error = '';
    let q = {...d.query, offset:0, ...extra};
    const from = document.activeElement?.dataset, asked = d.query.threshold;
    let moved = false;   // the slider went on while this was in flight
    if (!quiet) render();
    try {
      const ask = options => api.evaluate(run.dir, options);
      if (action === 'inspect') {
        d.result = await ask({...q,action});
        // Another candidate or calibration moves the cheapest cut-off. Rows shown never do.
        const best = d.auto && evCosts(d) && d.result.cutoffs ? cheapest(d.result.cutoffs,d.costs)[0] : null;
        if (best != null && best !== Number(q.threshold)) d.result = await ask({...(q = {...q,threshold:best}),action});
        moved = d.query.threshold !== asked;
        d.query = moved ? {...q,threshold:d.query.threshold} : q;
        if (!driving) keepCutoff(run,d.query);   // a cut-off the assistant tried is not the person's choice
      } else if (action === 'row' || action === 'typical') {
        d.inputs ??= await ask({action:'typical'});
        if (action === 'row') {
          d.values = await ask({action,id:q.id,row:q.row});
          d.original = {...d.result.rows.find(r => r.row === Number(q.row)), query:d.query};
          d.row = q.row;
          d.play = true;
        } else {
          d.values = {...d.inputs.row};
          d.row = d.original = null;
        }
        d.saved = d.what = null;
        d.what = await ask({action:'whatif', values:d.values});
      } else if (action === 'slices' || action === 'learning') {
        d[action] = await ask({action,id:q.id});
      } else if (action === 'whatif') {
        d.what = await ask({action, values:d.values});
      } else {
        d.saved = await ask({action}) || d.saved;
      }
    } catch (err) { d.error = errText(err); }
    finally {
      d.busy = false;
      const next = d.next || (d.play && !d.inputs && !d.error && ['typical']);
      d.next = null;
      if (state.run === run && run.page === 'evaluation') {
        if (next) return request(...next);
        if (quiet && moved) return;   // mid-drag: letting go asks again
        if (action === 'whatif' && $('what-now')) {
          whatIf(run,d).forEach((html,i) => { $('what-now').children[i].innerHTML = html; });
          return;
        }   // the inputs stay as they are
        const held = quiet ? document.activeElement?.dataset : from;
        render();
        if (held?.cost) refocus(`[data-cost=${held.cost}]`);
        else if (held?.eval) refocus(`[data-eval=${held.eval}]`);
        if (scroll && !d.error) $('ev-rows')?.scrollIntoView();
        else if (action === 'row') main.scrollTop = 0;
      } else if (moved) d.query = q;   // left before it settled: keep the cut-off the numbers belong to
    }
  }
  function open(play) {
    const run = state.run, entries = evaluationCandidates(run);
    run.page = 'evaluation';
    const first = entries.find(e=>e.id === run.winnerId)?.id ?? entries[0]?.id;
    run.evaluation ??= {query:{id:first,offset:0,...startCutoff(run,first)}, costs:remembered(costKey(run),null)};
    const d = run.evaluation;
    d.play = play;
    main.scrollTop = 0;
    const work = (play ? !d.inputs : entries.length && !d.result) && request(play ? 'typical' : 'inspect');
    render();
    return work;
  }
  // The query takes the new cut-off at once, so a register click never sends an older one.
  function setCutoff(t) {
    const d = current();
    if (t != null) keepCutoff(state.run,d.query = {...d.query,threshold:t});
    const at = d.query.threshold ?? .5;
    $('cut-view').innerHTML = cutoffView(d,at);
    main.querySelector('[data-eval=threshold]').value = at;
  }
  let settling;
  const rescore = () => { if (current()?.play) request('whatif',{},{quiet:true}); };
  const settle = () => request('inspect',{filter:'',row:''},{quiet:true});
  Object.assign(actions, {
    evaluation: () => open(false),
    'ev-play': () => open(true),
    // What the assistant asked about the model, asked again here so its answer is on the page.
    async 'ev-show'(change, also, given) {
      await open(false);
      if (change) await request('inspect',{filter:'',row:'',...change});
      if (also) await request(also,given);
    },
    'ev-reset'() { current().auto = false; return request('inspect',{threshold:null,calibrate:false}); },
    'ev-cheapest'() {
      const d = current();
      d.auto = true;
      setCutoff(cheapest(d.result.cutoffs,d.costs)[0]);
      return settle();
    },
    'ev-cell': el => request('inspect',{filter:'cell',actual:el.dataset.i,pred:el.dataset.j,row:''},{scroll:true}),
    'ev-prev': () => request('inspect',{offset:current().query.offset-30},{scroll:true}),
    'ev-next': () => request('inspect',{offset:current().query.offset+30},{scroll:true}),
    'ev-row': el => request('row',{row:el.dataset.row}),
    'ev-typical': () => request('typical'),
    'ev-more'() { current().more = !current().more; },   // the browser opens it; this keeps it open through a render
    'ev-slices': () => request('slices'),
    'ev-learning': () => request('learning'),
    'ev-slice': el => request('inspect',{where:current().slices.slices[el.dataset.i].where,filter:'',row:''},{scroll:true}),
    'ev-unslice': () => request('inspect',{where:null}),
    'ev-register'() {
      const run = state.run, q = current().query;
      Object.assign(prodState(),{add:true,dir:run.dir,note:'',name:'',error:'',notice:'',
        decision:{dir:run.dir,threshold:Number(q.threshold ?? .5),calibrate:!!q.calibrate}});
      return openTab('production');
    },
    'ev-batch': () => request('batch'),
  });
  main.addEventListener('change', e => {
    const key = e.target.dataset.eval;
    if (e.target.dataset.cost) {
      remember(costKey(state.run),current().costs);
      return settle();
    }
    if (key === 'threshold') return settle();
    if (!key) return;
    const change = {[key]:e.target.type === 'checkbox' ? e.target.checked : e.target.value};
    if (key === 'id') { Object.assign(change,{compare:'',...startCutoff(state.run,change.id),where:null}); current().slices = current().learning = null; }
    if (key !== 'filter') Object.assign(change,{filter:'',row:''});
    request('inspect',change,{scroll:key === 'filter'});
  });
  main.addEventListener('input', e => {
    const d = state.run?.evaluation;
    if (e.target.dataset.eval === 'threshold') {
      d.auto = false;
      return setCutoff(Number(e.target.value));
    }
    if (e.target.dataset.cost) {
      d.costs = {...d.costs,[e.target.dataset.cost]:e.target.valueAsNumber || 0};
      d.auto = !!evCosts(d);
      return setCutoff(d.auto ? cheapest(d.result.cutoffs,d.costs)[0] : null);
    }
    const {feature = e.target.dataset.slide, slide} = e.target.dataset;
    if (feature == null) return;
    d.values[d.inputs.inputs[feature].name] = e.target.value;
    const twin = main.querySelector(slide == null ? `[data-slide="${feature}"]` : `[data-feature="${feature}"]`);
    if (twin && e.target.value !== '') twin.value = e.target.value;
    clearTimeout(settling);
    settling = setTimeout(rescore,80);
  });
  main.addEventListener('submit', e => {
    if (!['ev-predict','ev-search'].includes(e.target.id)) return;
    e.preventDefault();
    if (e.target.id === 'ev-search') request('inspect',{row:e.target.elements.row.value},{scroll:true});
    else rescore();
  });
}
