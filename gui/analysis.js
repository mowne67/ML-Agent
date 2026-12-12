// Forecasting and unsupervised analyses have their own metrics and output files.
function analysisSetup(f) {
  const forecast = f.task === 'forecast';
  const a = f.analysis ??= { time:f.timeCol, target:f.target, horizon:5, period:0, folds:3,
    algorithm:'kmeans', k:0, columns:f.columns.filter(c => !/^(id|target|label|index)$/i.test(c)) };
  const number = (key,label,min,max) => `<label>${label}<input type="number" name="${key}" min="${min}" max="${max}" value="${esc(a[key])}" required></label>`;
  const select = (key,label,options) => `<label>${label}<select name="${key}">${studioOptions(options,a[key])}</select></label>`;
  const columns = f.columns.map(c=>[c,c]);
  return `<section class="step xp analysis"><h2>${forecast?'Forecast a time series':'Find groups of similar rows'}</h2>
    <form id="analysis-form"><fieldset ${f.busy?'disabled':''}>
    ${forecast ? `<p class="dim">Use one evenly spaced series. Each backtest predicts the next horizon using only earlier values.</p>
      <div class="xp-fields">${select('time','Time',columns)}${select('target','Value',columns)}
      ${number('horizon','Steps ahead',1,1000)}${number('folds','Backtests',2,10)}${number('period','Season length · 0 for none',0,1000)}</div>
      <p class="dim">Compare last value and damped trend. A season length of 2 or more adds seasonal naive and Holt-Winters.</p>` :
    `<div class="xp-fields">${select('algorithm','Algorithm',[['kmeans','K-means'],['mixture','Gaussian mixture']])}
      ${number('k','Clusters · 0 for auto',0,30)}</div>
      <p class="dim">Auto compares 2–8 groups by silhouette. Numeric inputs are standardized and categories are one-hot encoded. Leave out identifiers and known labels.</p>
      <h3>Inputs</h3><div class="xp-columns">${f.columns.map(c=>`<label><input type="checkbox" name="columns" value="${esc(c)}" ${a.columns.includes(c)?'checked':''}>${esc(c)}</label>`).join('')}</div>`}
    <button class="btn primary">${f.busy?'Computing…':forecast?'Backtest and forecast':'Fit clusters'}</button></fieldset></form>
    ${f.error?`<p class="error" role="alert">${esc(f.error)}</p>`:''}
    ${f.result?analysisResult(f.result):''}</section>`;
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

function analysisResult(r) {
  const forecast=r.task==='forecast';
  const scores=r.scores.map(s=>[esc(s.model),studioNum(s.score),...(s.folds?[s.folds.map(studioNum).join(' · ')]:[])]);
  const headers=forecast?['Time','Forecast']:['Cluster','Rows',...r.columns];
  return `<div class="analysis-result xp"><div class="actions"><h3>${forecast?esc(r.winner):esc(r.winner)+' clusters'}</h3>
    <button class="btn" data-action="analysis-files" data-id="${esc(r.id)}">Show files in Finder</button></div>
    <p class="dim">${forecast?`Forecasting ${esc(r.options.target)} by ${esc(r.options.time)} · Lower mean absolute error is better.`:
      `${r.options.algorithm==='kmeans'?'K-means':'Gaussian mixture'} · Higher silhouette is better. Scored on up to 3,000 training rows.`}</p>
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
    `<details><summary>${r.task==='forecast'?'Forecast':'Clusters'} · ${esc(basename(r.data))} · ${esc(when(r.created))}</summary>${analysisResult(r)}</details>`).join('')}</section>`;
}

function bindAnalysis() {
  actions['analysis-files']=el=>api.analysisFiles(project.id,el.dataset.id);
  main.addEventListener('input', e=>{
    if (e.target.form?.id!=='analysis-form') return;
    const el=e.target, a=state.form.analysis;
    if (el.name==='columns') a.columns=new FormData(el.form).getAll('columns');
    else a[el.name]=el.type==='number'?Number(el.value):el.value;
  });
  main.addEventListener('submit',async e=>{
    if(e.target.id!=='analysis-form') return;
    e.preventDefault();
    const f=state.form, p=project;
    if(f.busy) return;
    const {time,target,horizon,folds,period,k,columns,algorithm}=f.analysis;
    const options=f.task==='forecast'?{time,target,horizon,folds,period}:{k,columns,algorithm};
    f.busy='analysis'; f.error=null; f.result=null; render();
    try {
      const result=await api.analyze(p.id,f.data,f.task,options);
      (p.analyses??=[]).unshift(result);
      f.result=result;
    } catch(err) { f.error=errText(err); }
    finally { f.busy=false; }
    if (state.form!==f) return;
    render();
    main.querySelector('.analysis-result,.analysis .error')?.scrollIntoView({block:'start'});
  });
}
