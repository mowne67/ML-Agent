// Forecasting and unsupervised analyses have their own metrics and output files.
function analysisSetup(f) {
  const forecast = f.task === 'forecast';
  if (f.step === 2) return `${analysisResult(f.result)}
    <div class="setup-actions"><button class="btn" data-action="setup-step" data-step="1">Edit settings</button>
      <button class="btn primary" data-action="overview">Project overview</button></div>`;
  const a = f.analysis ??= { time:f.timeCol || f.target, target:f.target, series:'', inputs:[], horizon:5, period:0, folds:3, gaps:'repeat',
    algorithm:'kmeans', k:0, columns:f.columns.filter(c => !/^(id|target|label|index)$/i.test(c)) };
  const number = (key,label,min,max) => `<label>${label}<input type="number" name="${key}" min="${min}" max="${max}" value="${esc(a[key])}" required></label>`;
  const select = (key,label,options) => `<label>${label}<select name="${key}">${studioOptions(options,a[key])}</select></label>`;
  const columns = f.columns.map(c=>[c,c]);
  return `<section class="step xp analysis"><h2>${forecast?'Forecast a time series':'Find groups of similar rows'}</h2>
    <form id="analysis-form"><fieldset ${f.busy?'disabled':''}>
    ${forecast ? `<p class="dim">Each backtest predicts the next horizon using only earlier values. Times must be evenly spaced within a series, but up to a quarter of the periods may be missing. Choose zero if no row means that nothing happened, such as a closed day.</p>
      <div class="xp-fields">${select('time','Time',columns)}${select('target','Value',columns)}${select('series','One series for each',[['','The whole table'],...columns])}
      ${number('horizon','Steps ahead',1,1000)}${number('folds','Backtests',2,10)}${number('period','Season length · 0 for none',0,1000)}${select('gaps','Missing periods',[['repeat','Repeat an earlier value'],['zero','Count as zero']])}</div>
      <p class="dim">Compare last value and damped trend. A season length of 2 or more adds seasonal naive and Holt-Winters.</p>
      <h3>Outside inputs</h3><p class="dim">Columns you know ahead of time, such as a planned price or a holiday. They add a model that follows them, and it wins only if it beats the others.
        Add the coming periods to the table with these filled in and the value left blank.</p>
      <div class="xp-columns">${f.columns.map(c=>`<label><input type="checkbox" name="inputs" value="${esc(c)}" ${a.inputs.includes(c)?'checked':''}>${esc(c)}</label>`).join('')}</div>` :
    `<div class="xp-fields">${select('algorithm','Algorithm',[['kmeans','K-means'],['mixture','Gaussian mixture']])}
      ${number('k','Clusters · 0 for auto',0,30)}</div>
      <p class="dim">Auto compares 2–8 groups by silhouette. Numeric inputs are standardized and categories are one-hot encoded. Leave out identifiers and known labels.</p>
      <h3>Inputs</h3><div class="xp-columns">${f.columns.map(c=>`<label><input type="checkbox" name="columns" value="${esc(c)}" ${a.columns.includes(c)?'checked':''}>${esc(c)}</label>`).join('')}</div>`}
    <p class="analysis-feedback" role="status"></p>
    <div class="setup-actions"><button class="btn" type="button" data-action="setup-step" data-step="0">Back</button>
      <button class="btn primary" type="submit">${f.busy?'Computing…':f.result?'View results':forecast?'Backtest and forecast':'Fit clusters'}</button></div>
    </fieldset></form></section>`;
}

function validateAnalysis(form) {
  const f = state.form;
  const { time, target, series, inputs, horizon, folds, period, columns, k } = f.analysis;
  const forecast = f.task === 'forecast';
  const needed = Math.max(6, 2 * period) + horizon * folds;
  // Rows for the coming periods carry inputs, not values.
  const training = f.nRows - horizon * folds - (inputs?.length ? horizon : 0);
  const minTraining = Math.max(6, 2 * period);
  let error = '';
  if (forecast) {
    if (time === target) error = 'Choose different columns for time and value.';
    else if (period === 1) error = 'Use 0 for no seasonality or a season length of at least 2.';
    else if ([time,target].includes(series)) error = 'Choose a series column that is not the time or the value.';
    else if ([time,target,series].some(c=>inputs.includes(c))) error = 'Outside inputs cannot include the time, value or series column.';
    else if (!series && training < minTraining) error = `These settings need ${plural(minTraining + horizon * folds,'row')}. You have ${f.nRows}. Reduce the horizon, backtests or season length.`;
  } else if (!columns.length) error = 'Select at least one input to fit clusters.';
  else if (k === 1) error = 'Use 0 for automatic selection or choose 2 to 30 clusters.';
  else if (f.nRows < Math.max(4, k + 1)) error = 'Use at least four rows and fewer clusters than rows.';
  const feedback = form.querySelector('.analysis-feedback');
  const invalid = form.querySelector('input:invalid');
  feedback.classList.toggle('error', !!(error || invalid));
  feedback.textContent = invalid ? invalid.validationMessage : error || (forecast && series ? `Each series needs at least ${plural(needed,'known value')}. Shorter ones are skipped and listed.` : forecast
    ? `${plural(training, 'row')} for initial training · ${plural(horizon * folds, 'row')} for backtesting`
    : `${columns.length} of ${f.columns.length} inputs selected`);
  const submit = form.querySelector('[type=submit]');
  submit.disabled = !!(invalid || error || f.busy);
  return !submit.disabled;
}

function trendChart(r) {
  const future = r.preview.map(row=>row[1]), values = [...r.recent,...future];
  const lo=Math.min(...values), hi=Math.max(...values);
  const points=values.map((v,i)=>[12+576*i/(values.length-1),112-100*(v-lo)/(hi-lo||1)].join(','));
  const split=r.recent.length-1;
  return `<figure><svg viewBox="0 0 600 126" role="img" aria-label="Recent values and forecast" width="100%" fill="none" stroke-width="2">
    <polyline stroke="currentColor" points="${points.slice(0,split+1).join(' ')}"/>
    <polyline stroke="var(--signal)" stroke-dasharray="5 3" points="${points.slice(split).join(' ')}"/></svg>
    <figcaption>Last ${r.recent.length} observations · Dashed forecast for ${future.length} steps · Range ${studioNum(lo)} to ${studioNum(hi)}</figcaption></figure>`;
}

function clusterSizes(r) {
  const max=Math.max(...r.preview.map(row=>row[1]));
  return `<h3>Group sizes</h3><div class="cluster-sizes">${r.preview.map(([id,count])=>
    `<div><span>Cluster ${esc(id)}</span><div><i style="width:${100*count/max}%"></i></div>
      <span>${studioNum(count)} · ${(100*count/r.rows).toFixed(1)}%</span></div>`).join('')}</div>`;
}

// One of many series: its own winner, chart and future values.
function seriesView(r,i) {
  const g=r.groups[i];
  return `<p><b>${esc(g.winner)}</b> did best here, with a mean absolute error of ${studioNum(g.scores[0].score)}.</p>${trendChart(g)}
    ${evTable(['Time','Forecast'],g.preview.map(row=>row.map(v=>esc(typeof v==='number'?studioNum(v):v))))}`;
}

const filledNote = (r) => (!r.filled ? '' : `<p class="note">${plural(r.filled,'missing period')} ${r.options.gaps==='zero' ? 'counted as zero.' :
  `filled with the ${r.options.period ? 'value one season earlier' : 'last known value'}. The backtests do not score ${r.filled===1 ? 'it' : 'them'}.`}</p>`);

function manySeries(r) {
  return `<div class="analysis-result xp"><div class="actions"><h3>${r.groups.length.toLocaleString()} series forecast</h3>
    <button class="btn" data-action="analysis-files" data-id="${esc(r.id)}">Show files</button></div>
    <p class="dim">Forecasting ${esc(r.options.target)} by ${esc(r.options.time)}, for each ${esc(r.options.series)} · Lower is better. The error is the sum of all misses as a share of the actual total.</p>${filledNote(r)}
    ${evTable(['Model','Error % of total'],r.scores.map(s=>[esc(s.model),studioNum(s.score)]))}
    <p class="dim">“${esc(r.winner)}” picks each winner on these same backtests, so expect a little worse in practice.</p>
    ${r.skipped.length?`<details><summary>${r.skipped.length.toLocaleString()} series skipped</summary>${evTable(['Series','Reason'],r.skipped.map(row=>row.map(esc)))}</details>`:''}
    <label class="field"><span>Show</span><select data-series="${esc(r.id)}">${studioOptions(r.groups.map((g,i)=>[String(i),g.name]),'0')}</select></label>
    <div class="series-view">${seriesView(r,0)}</div>
    <p class="dim">Every forecast and backtest row is saved in the project.</p></div>`;
}

function analysisResult(r) {
  if (r.groups) return manySeries(r);
  const forecast=r.task==='forecast';
  const scores=r.scores.map(s=>[esc(s.model),studioNum(s.score),...(s.folds?[s.folds.map(studioNum).join(' · ')]:[])]);
  const headers=forecast?['Time','Forecast']:['Cluster','Rows',...r.columns];
  return `<div class="analysis-result xp"><div class="actions"><h3>${forecast?esc(r.winner):esc(r.winner)+' clusters'}</h3>
    <button class="btn" data-action="analysis-files" data-id="${esc(r.id)}">Show files</button></div>
    <p class="dim">${forecast?`Forecasting ${esc(r.options.target)} by ${esc(r.options.time)} · Lower mean absolute error is better.`:
      `${r.options.algorithm==='kmeans'?'K-means':'Gaussian mixture'} · Higher silhouette is better. Scored on up to 3,000 training rows.`}</p>${filledNote(r)}
    ${evTable(forecast?['Model','MAE','Backtest errors']:['Clusters','Silhouette'],scores)}
    ${forecast?trendChart(r):clusterSizes(r)}
    <h3>${forecast?'Future values · first 100 at most':'Cluster profiles · means and most frequent categories'}</h3>
    ${evTable(headers,r.preview.map(row=>row.map(v=>esc(typeof v==='number'?studioNum(v):v??'—'))))}
    ${r.season?.length?`<details><summary>Seasonal means · initial training window</summary>${evTable(['Phase','Mean'],r.season.map((v,i)=>[i+1,studioNum(v)]))}</details>`:''}
    <p class="dim">${forecast?'Full forecast and backtest rows':'Full profiles, row assignments and fitted predictor'} saved in the project.</p></div>`;
}

function analysisHistory() {
  if (!project.analyses?.length) return '';
  return `<section class="xp"><h2>Forecasts and clusters</h2>${project.analyses.map(r=>
    `<details id="analysis-${esc(r.id)}"><summary>${r.task==='forecast'?'Forecast':'Clusters'} · ${esc(basename(r.data))} · ${esc(when(r.created))}</summary>${analysisResult(r)}</details>`).join('')}</section>`;
}

function bindAnalysis() {
  actions['analysis-files']=el=>api.analysisFiles(project.id,el.dataset.id);
  main.addEventListener('input', e=>{
    if (e.target.form?.id!=='analysis-form') return;
    const el=e.target, a=state.form.analysis;
    if (el.name==='columns' || el.name==='inputs') a[el.name]=new FormData(el.form).getAll(el.name);
    else a[el.name]=el.value;
    if (el.type === 'number' && el.value !== '') a[el.name] = el.valueAsNumber;
    const f = state.form;
    if (f.result) {
      f.result = null;
      main.querySelector('.setup-progress').outerHTML = setupProgress(f);
      el.form.querySelector('[type=submit]').textContent = f.task === 'forecast' ? 'Backtest and forecast' : 'Fit clusters';
    }
    if (f.error) {
      f.error = null;
      main.querySelector('.setup-page [role=alert]')?.remove();
    }
    validateAnalysis(el.form);
  });
  main.addEventListener('change', e=>{
    const id=e.target.dataset.series;
    if (!id) return;
    const result=project.analyses.find(r=>r.id===id);
    e.target.closest('.analysis-result').querySelector('.series-view').innerHTML=seriesView(result,Number(e.target.value));
  });
  main.addEventListener('submit',async e=>{
    if(e.target.id!=='analysis-form') return;
    e.preventDefault();
    const f=state.form, p=project;
    if (!validateAnalysis(e.target)) return;
    if (f.result) return showSetupStep(2);
    const {time,target,series,inputs,horizon,folds,period,gaps,k,columns,algorithm}=f.analysis;
    const options=f.task==='forecast'?{time,target,horizon,folds,period,gaps,inputs,...(series?{series}:{})}:{k,columns,algorithm};
    f.busy='analysis'; f.error=null; f.result=null; render();
    try {
      const result=await api.analyze(p.id,f.data,f.task,options);
      (p.analyses??=[]).unshift(result);
      f.result=result;
      recordWork('analysis',result.id,runTasks[f.task].title+' · '+basename(f.data),threadOwner(p.id));
    } catch(err) { f.error=errText(err); }
    finally { f.busy=false; }
    if (state.form!==f) return;
    if (f.result) showSetupStep(2);
    else {
      render();
      main.querySelector('.setup-page [role=alert]')?.scrollIntoView({block:'nearest'});
    }
  });
}
