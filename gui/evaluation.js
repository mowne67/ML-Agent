// Diagnostics use validation predictions. Interactive scoring always uses the packaged winner.
const evaluationCandidates = run => run.experiments.filter(e => e.status === 'ok' && e.oof);
const percentage = n => n == null ? '—' : (n * 100).toFixed(1) + '%';
const evNumber = v => typeof v === 'number' ? studioNum(v) : esc(v);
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
  return `<h2>Confusion matrix</h2><p class="dim">Select a count to inspect those rows.</p>
    <div class="ev-matrix">${evTable(['Actual ↓ / Predicted →', ...r.labels,'Precision','Recall'],rows)}</div>${curves}`;
}

const evWhere = where => where.map(([c,v]) => c+' = '+v).join(' and ');

function evaluationSlices(s, classes) {
  const shown = v => classes ? percentage(v) : evNumber(v);
  if (!s.slices.length) return `<p class="dim">No group of ${s.least} or more rows stands clearly above the overall ${esc(s.metric.toLowerCase())} of ${shown(s.overall)}.</p>`;
  return `<h2>Weak groups</h2><p class="dim">${esc(s.metric)} is ${shown(s.overall)} across ${s.rows} validation rows. These groups were found by looking at the errors, so confirm one on new rows before acting on it.</p>
    ${evTable(['Group','Rows',s.metric,'Against overall',''],s.slices.map((g,i) => [esc(evWhere(g.where)),g.rows,shown(g.error),g.lift.toFixed(2)+'×',
      `<button class="link" data-action="ev-slice" data-i="${i}">Show rows</button>`]))}`;
}

function evaluationLearning(c) {
  const all = [...c.train,...c.validation], lo = Math.min(...all), hi = Math.max(...all), top = Math.max(...c.sizes);
  const line = (ys,color) => `<polyline points="${ys.map((y,i) => [8+184*c.sizes[i]/top, 192-184*(y-lo)/(hi-lo||1)]).join(' ')}" fill="none" stroke="var(--${color})" stroke-width="2.5"/>`;
  return `<h2>Learning curve</h2><p>${esc(c.verdict)}</p><div class="ev-plots"><figure><svg viewBox="0 0 200 200" role="img" aria-label="Learning curve">
    <path d="M8 8 V192 H192" stroke="var(--rule)" fill="none"/>${line(c.train,'slate')}${line(c.validation,'signal')}</svg>
    <figcaption>Training rows → · ${esc(metricName(c.metric))} ${studioNum(lo)}–${studioNum(hi)} ↑ · grey training, colour validation</figcaption></figure>
    ${evTable(['Rows','Training','Validation','Fold spread'],c.sizes.map((n,i) => [n,evNumber(c.train[i]),evNumber(c.validation[i]),'±'+studioNum(c.spread[i])]))}</div>
    <p class="dim">Refitted on the first ${c.folds} folds at each size.</p>`;
}

function evaluationWhy(w) {
  const max = Math.max(...w.effects.map(e => Math.abs(e.effect)),1e-12);
  return `<div class="ev-output"><strong>Why ${esc(w.of)} is ${evNumber(w.output)}</strong><p>The same model scores ${evNumber(w.typical)} on average over 100 other rows.</p>
    <ul class="ev-why">${w.effects.map(e => `<li><span>${esc(e.name)} = ${e.value == null ? 'missing' : evNumber(e.value)}</span>
      <i class="${e.effect < 0 ? 'down' : ''}" style="width:${(100*Math.abs(e.effect)/max).toFixed(1)}%"></i><b>${e.effect > 0 ? '+' : ''}${studioNum(e.effect)}</b></li>`).join('') || '<li>No single input moves this prediction.</li>'}</ul>
    <p class="dim">Each bar is how far the output moves when that input alone takes the values of the other rows. Inputs are varied one at a time, so bars do not add up to the output and interactions are missed. The packaged model was fitted on every training row.${w.skipped ? ' '+w.skipped+' inputs past the first 60 were not tested.' : ''}</p></div>`;
}

function evaluationRows(d) {
  const r = d.result, q = d.query;
  const names = {row:'Source row',fold:'Fold',actual:'Actual',pred:'Prediction',other:'Comparison',confidence:'Confidence',positive:'P('+r.labels[1]+')',residual:'Residual'};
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
    <button class="btn" data-action="ev-next" ${q.offset+30 < r.matched ? 'disabled' : ''}>Next</button></div></section>`;
}

function evaluationDebugger(run,d) {
  const r = d.result, q = d.query;
  const candidates = evaluationCandidates(run).map(e => [e.id, '#'+e.id+' · '+e.label]);
  if (!candidates.length) return '<p>This run predates validation logging. Fork the run to capture predictions. You can still use the packaged winner in Playground.</p>';
  const controls = `<div class="ev-controls">${evSelect('Candidate','id',candidates,q.id)}
    ${evSelect('Compare against','compare',[['','No comparison'],...candidates.filter(([id]) => id != q.id)],q.compare)}
    ${evSelect('Validation fold','fold',[['','All folds'],...Array.from({length:run.validation.folds},(_,i)=>[i+1,'Fold '+(i+1)])],q.fold)}
    ${evSelect('Break down by','group',[['','No grouping'],['@target','Actual target'], ...Object.keys(run.profile.columns).map(c=>[':'+c,c])],q.group)}</div>`;
  if (!r) return controls;
  const score = (k,v) => k === 'Accuracy' ? percentage(v) : evNumber(v);
  const metrics = {...r.metrics,...r.auc};
  return `${controls}<p class="dim">${r.count} of ${r.total} out-of-fold predictions · ${run.validation.holdout_rows} holdout rows excluded · pooled metrics</p>
    ${r.binary ? `<div class="ev-controls"><label>Positive class ${esc(r.labels[1])} · threshold ${q.threshold ?? (q.calibrate ? 0.5 : '(model default)')}
      <input type="range" min="0" max="1" step=".01" data-eval="threshold" value="${q.threshold ?? 0.5}"></label>
      <label class="ev-check"><input type="checkbox" data-eval="calibrate" ${q.calibrate ? 'checked' : ''}> Calibrate probabilities</label>
      <button class="btn" data-action="ev-reset">Reset</button>
      ${q.id == run.winnerId && (q.threshold != null || q.calibrate) ? '<button class="btn" data-action="ev-register">Register with this operating point</button>' : ''}
      <span class="dim">A preview on validation rows${q.calibrate ? ', each fold calibrated by an isotonic curve fitted on the others' : ''}. The run’s packaged model stays unchanged. Registering the winner keeps the choice in that model version.</span></div>` : ''}
    <div class="ev-metrics">${Object.entries(metrics).map(([k,v])=>`<div><span>${k}</span><strong>${score(k,v)}</strong>
      ${r.alternative?.[k] != null ? `<small>vs #${q.compare} · ${score(k,r.alternative[k])}</small>` : ''}</div>`).join('')}
      ${r.alternative ? `<div><span>${r.labels.length ? 'Disagreement' : 'Mean absolute gap'}</span><strong>${r.labels.length ? percentage(r.difference) : evNumber(r.difference)}</strong></div>` : ''}</div>
    ${r.groups ? '<h2>Largest groups</h2>'+evTable(['Group','Rows',r.labels.length ? 'Accuracy':'MAE'],r.groups.map(([k,n,v])=>[esc(k),n,r.labels.length ? percentage(v):evNumber(v)])) : ''}
    <div class="ev-controls"><button class="btn" data-action="ev-slices">Find weak groups</button>
      <button class="btn" data-action="ev-learning" title="Refits this candidate fifteen times">Learning curve</button>
      ${q.where ? `<button class="btn" data-action="ev-unslice">Only ${esc(evWhere(q.where))} · Show all rows</button>` : ''}</div>
    ${d.slices ? evaluationSlices(d.slices,r.labels.length) : ''}${d.learning ? evaluationLearning(d.learning) : ''}
    ${evaluationCharts(r)}${evaluationRows(d)}`;
}

function evaluationPlayground(run,d) {
  const result = d.prediction;
  return `<h2>Predict ${esc(run.target)} with winner #${run.winnerId}</h2>
    <p class="dim">The packaged model was refitted on all rows. Predictions here are for exploration and can differ from validation results.</p>
    <div class="ev-controls"><button class="btn" data-action="ev-batch">Predict file and export…</button>
    <button class="btn" data-action="ev-clear">Clear inputs</button></div>
    ${d.original ? `<div class="ev-metrics"><div><span>Source row</span><strong>#${d.row}</strong></div>
      <div><span>Actual</span><strong>${evNumber(d.original.actual)}</strong></div>
      <div><span>Validation · #${d.original.query.id}${d.original.query.threshold != null ? ' at '+esc(d.original.query.threshold) : ''}</span><strong>${evNumber(d.original.pred)}</strong></div>
      ${d.original.query.compare ? `<div><span>Validation · #${d.original.query.compare}</span><strong>${evNumber(d.original.other)}</strong></div>` : ''}</div>` : ''}
    ${result ? `<div class="ev-output"><strong>${result.output ? plural(result.rows,'prediction')+' saved to '+esc(result.output) : 'Prediction · '+evNumber(result.preview[0].prediction)}</strong>
      ${result.warnings.map(w=>`<p>${esc(w)}</p>`).join('')}${result.preview.length ? evTable(Object.keys(result.preview[0]),result.preview.map(row=>Object.values(row).map(evNumber))) : ''}</div>` : ''}
    ${d.why ? evaluationWhy(d.why) : ''}
    ${d.schema ? `<form id="ev-predict"><div class="ev-controls"><button class="btn primary">Predict row</button>
      <button class="btn" type="button" data-action="ev-explain">Explain prediction</button>
      <span class="dim">${d.row ? 'Based on source row #'+d.row : 'Blank fields are treated as missing'}</span></div>
      <div class="ev-fields">${d.schema.columns.map((c,i) => {
        const v = Object.hasOwn(d.values,c.name) ? d.values[c.name] ?? '' : '';
        return `<label>${esc(c.name)} ${c.used ? '' : '· excluded'}<input type="${c.dtype === 'numeric' ? 'number' : 'text'}" step="any" data-feature="${i}" value="${esc(v)}" ${c.categories ? 'list="ev-cat-'+i+'"' : ''}
          placeholder="${c.dtype === 'numeric' ? esc(c.min)+' – '+esc(c.max) : 'Category'}">
          ${c.categories ? `<datalist id="ev-cat-${i}">${c.categories.map(v=>`<option value="${esc(v)}"></option>`).join('')}</datalist>` : ''}</label>`;
      }).join('')}</div></form>` : ''}`;
}

function renderEvaluation(run) {
  const d = run.evaluation;
  return `<div class="page evaluation"><header class="head"><div><h1>Evaluation Studio</h1><p class="dim">${esc(tableName(run))} · ${esc(run.target)}</p></div>
    <button class="btn" data-action="ev-close">Back to run</button></header>
    <nav class="studio-sections" aria-label="Evaluation tools"><button aria-pressed="${!d.play}" data-action="ev-debug">ML debugger</button>
    <button aria-pressed="${!!d.play}" data-action="ev-play">Playground</button>
    ${d.busy ? '<span class="busy" role="status">Working…</span>' : ''}</nav>
    ${d.error ? `<p class="error" role="alert">${esc(d.error)}</p>` : ''}
    <div ${d.busy ? 'inert' : ''}>${d.play ? evaluationPlayground(run,d) : evaluationDebugger(run,d)}</div></div>`;
}

function bindEvaluation() {
  const current = () => state.run.evaluation;
  async function request(action, extra = {}, scroll = false) {
    const run = state.run, d = current();
    if (d.busy) return;
    d.busy = true;
    d.error = '';
    const q = {...d.query, offset:0, ...extra};
    render();
    try {
      const ask = options => api.evaluate(run.dir, options);
      if (action === 'inspect') {
        d.result = await ask({...q,action});
        d.query = q;
      } else if (action === 'row' || action === 'schema') {
        d.schema ??= await ask({action:'schema'});
        if (action === 'row') {
          d.values = await ask({action,id:q.id,row:q.row});
          d.original = {...d.result.rows.find(r => r.row === Number(q.row)), query:d.query};
          d.row = q.row;
          d.prediction = d.why = null;
        }
        d.play = true;
      } else if (action === 'slices' || action === 'learning') {
        d[action] = await ask({action,id:q.id});
      } else if (action === 'explain') {
        d.why = await ask({action, values:d.values});
      } else {
        d.prediction = await ask({action, values:d.values});
      }
    } catch (err) { d.error = errText(err); }
    finally {
      d.busy = false;
      if (state.run === run && run.evaluation === d) {
        render();
        if (scroll && !d.error) $('ev-rows')?.scrollIntoView();
        else if (!['slices','learning'].includes(action)) main.scrollTop = 0;
      }
    }
  }
  Object.assign(actions, {
    evaluation() {
      const run = state.run, entries = evaluationCandidates(run);
      run.evaluation = {query:{id:entries.find(e=>e.id === run.winnerId)?.id ?? entries[0]?.id,offset:0}, values:Object.create(null)};
      main.scrollTop = 0;
      if (entries.length) request('inspect');
      else render();
    },
    'ev-close'() { delete state.run.evaluation; render(); main.scrollTop=0; },
    'ev-play': () => request('schema'),
    'ev-debug'() { if (!current().busy) { current().play = false; render(); } },
    'ev-reset': () => request('inspect',{threshold:null,calibrate:false}),
    'ev-cell': el => request('inspect',{filter:'cell',actual:el.dataset.i,pred:el.dataset.j,row:''},true),
    'ev-prev': () => request('inspect',{offset:current().query.offset-30},true),
    'ev-next': () => request('inspect',{offset:current().query.offset+30},true),
    'ev-row': el => request('row',{row:el.dataset.row}),
    'ev-clear'() { Object.assign(current(),{values:Object.create(null),row:null,original:null,prediction:null,why:null,error:''}); render(); },
    'ev-slices': () => request('slices'),
    'ev-learning': () => request('learning'),
    'ev-slice': el => request('inspect',{where:current().slices.slices[el.dataset.i].where,filter:'',row:''},true),
    'ev-unslice': () => request('inspect',{where:null}),
    'ev-explain'() { fillValues(); request('explain'); },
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
    if (!key) return;
    const change = {[key]:e.target.type === 'checkbox' ? e.target.checked : e.target.value};
    if (key === 'id') { Object.assign(change,{compare:'',threshold:null,calibrate:false,where:null}); current().slices = current().learning = null; }
    if (key !== 'filter') Object.assign(change,{filter:'',row:''});
    request('inspect',change,key === 'filter');
  });
  main.addEventListener('input', e => {
    if (e.target.dataset.feature == null) return;
    const d = current();
    d.values[d.schema.columns[e.target.dataset.feature].name] = e.target.value;
    d.prediction = d.why = null;
    for (const shown of main.querySelectorAll('.ev-output')) shown.remove();
  });
  // Every schema column is sent, blank when untouched.
  const fillValues = () => {
    const d = current();
    d.values = Object.fromEntries(d.schema.columns.map(c => [c.name,Object.hasOwn(d.values,c.name) ? d.values[c.name] : '']));
  };
  main.addEventListener('submit', e => {
    if (!['ev-predict','ev-search'].includes(e.target.id)) return;
    e.preventDefault();
    if (e.target.id === 'ev-search') request('inspect',{row:e.target.elements.row.value},true);
    else {
      fillValues();
      request('predict');
    }
  });
}
