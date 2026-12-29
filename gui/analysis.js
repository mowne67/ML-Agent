// Forecasting and unsupervised analyses have their own metrics and output files.
// What a column of texts can be asked: a name, what it adds, the engine it needs and the model that engine downloads first.
const TEXT_JOBS = {
  topics: ['Find topics', 'Sorts the texts into topics and names each by its words.'],
  keywords: ['Pick out keywords', 'Lists the five words that say most about each text.'],
  similar: ['Find near copies', 'Finds the closest other row for each text, and how close it is.'],
  search: ['Search', 'Scores every text against what you are looking for.'],
  sentiment: ['Sentiment', 'From very negative to very positive, in English and 20 or so other languages.', 'text', '520 MB'],
  entities: ['Names', 'Lists the people, organizations and places each English text mentions.', 'text', '250 MB'],
  labels: ['Sort into labels', 'Picks the best of your own labels for each English text, without any examples.', 'text', '150 MB'],
  summary: ['Summarize', 'Writes one or two sentences for each text.', 'text', '1.6 GB'],
  translation: ['Translate', 'Translates each text into the language you name.', 'text', '1.6 GB'],
  answer: ['Ask a question', 'Answers one question about each text.', 'text', '1.6 GB'],
};
const writes = job => ['summary','translation','answer'].includes(job);
const labelList = a => [...new Set(a.labels.split(/[,\n]/).map(v=>v.trim()).filter(Boolean))];
const analysisVerb = f => f.task==='forecast' ? 'Backtest and forecast' : f.task==='cluster' ? 'Fit clusters' : 'Read the texts';

function analysisSetup(f) {
  const forecast = f.task === 'forecast';
  if (f.step === 2) return `${analysisResult(f.result)}
    <div class="setup-actions"><button class="btn" data-action="setup-step" data-step="1">Edit settings</button>
      <button class="btn primary" data-action="overview">Home</button></div>`;
  const a = f.analysis ??= { time:f.timeCol || f.target, target:f.target, series:'', inputs:[], horizon:5, period:0, folds:3, gaps:'repeat',
    column:f.text?.[0] || f.columns[0], job:'topics', topics:0, labels:'', language:'English', question:'', query:'',
    algorithm:'kmeans', k:0, columns:f.columns.filter(c => !/^(id|target|label|index)$/i.test(c)) };
  const number = (key,label,min,max) => `<label>${label}<input type="number" name="${key}" min="${min}" max="${max}" value="${esc(a[key])}" required></label>`;
  const select = (key,label,options) => `<label>${label}<select name="${key}">${studioOptions(options,a[key])}</select></label>`;
  const columns = f.columns.map(c=>[c,c]);
  const [, about, engine, download] = TEXT_JOBS[a.job];
  const wide = (key,label,placeholder) => `<label class="analysis-wide">${label}<input name="${key}" maxlength="500" value="${esc(a[key])}" placeholder="${placeholder}"></label>`;
  return `<section class="step xp analysis"><h2>${forecast?'Forecast a time series':f.task==='text'?'Read a column of texts':'Find groups of similar rows'}</h2>
    <form id="analysis-form"><fieldset ${f.busy?'disabled':''}>
    ${forecast ? `<p class="dim">Each backtest predicts the next horizon using only earlier values. Times must be evenly spaced within a series, but up to a quarter of the periods may be missing. Choose zero if no row means that nothing happened, such as a closed day.</p>
      <div class="xp-fields">${select('time','Time',columns)}${select('target','Value',columns)}${select('series','One series for each',[['','The whole table'],...columns])}
      ${number('horizon','Steps ahead',1,1000)}${number('folds','Backtests',2,10)}${number('period','Season length · 0 for none',0,1000)}${select('gaps','Missing periods',[['repeat','Repeat an earlier value'],['zero','Count as zero']])}</div>
      <p class="dim">Compare last value and damped trend. A season length of 2 or more adds seasonal naive and Holt-Winters.</p>
      <h3>Outside inputs</h3><p class="dim">Columns you know ahead of time, such as a planned price or a holiday. They add a model that follows them, and it wins only if it beats the others.
        Add the coming periods to the table with these filled in and the value left blank.</p>
      <div class="xp-columns">${f.columns.map(c=>`<label><input type="checkbox" name="inputs" value="${esc(c)}" ${a.inputs.includes(c)?'checked':''}>${esc(c)}</label>`).join('')}</div>` : f.task==='text' ?
    `<div class="xp-fields">${select('column','Texts',columns)}${select('job','What to do',Object.entries(TEXT_JOBS).map(([key,[label]])=>[key,label]))}
      ${a.job==='topics' ? number('topics','Topics · 0 for auto',0,50) : ''}</div>
      ${{labels:wide('labels','Labels, separated by commas','delivery, billing, praise'), translation:wide('language','Language','French'),
        answer:wide('question','Question','Which product is this about?'), search:wide('query','Look for','late delivery')}[a.job] || ''}
      <p class="dim">${about} The answers become new columns beside your table.${engine ? ` It runs on this computer. The first use downloads ${download} from Hugging Face.` : ''}
        ${writes(a.job) ? 'A small language model writes these, so check what matters. It takes up to 2,000 different texts, at a few each second.' : ''}</p>
      ${engine ? engineNote(engine) : a.job==='keywords' || engines.embeddings.version ? '' : '<p class="note">These compare the words texts share. With Text embeddings they compare meaning. <button type="button" class="link" data-action="settings" data-section="engines">Open Settings</button></p>'}` :
    `<div class="xp-fields">${select('algorithm','Algorithm',[['kmeans','K-means'],['mixture','Gaussian mixture']])}
      ${number('k','Clusters · 0 for auto',0,30)}</div>
      <p class="dim">Auto compares 2–8 groups by silhouette. Numeric inputs are standardized, categories are one-hot encoded and free text is read by its words or, with Text embeddings, its meaning. Leave out identifiers and known labels.</p>
      <h3>Inputs</h3><div class="xp-columns">${f.columns.map(c=>`<label><input type="checkbox" name="columns" value="${esc(c)}" ${a.columns.includes(c)?'checked':''}>${esc(c)}</label>`).join('')}</div>`}
    <p class="analysis-feedback" role="status"></p>
    <div class="setup-actions"><button class="btn" type="button" data-action="setup-step" data-step="0">Back</button>
      <button class="btn primary" type="submit">${f.busy?'Computing…':f.result?'View results':analysisVerb(f)}</button></div>
    </fieldset></form>${f.busy==='analysis' && f.task==='text' ? '<button class="btn" data-action="analysis-cancel">Stop</button>' : ''}</section>`;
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
  } else if (f.task === 'text') {
    const a = f.analysis, engine = TEXT_JOBS[a.job][2], ask = { labels:labelList(a).length < 2 && 'Give at least two labels.', translation:!a.language.trim() && 'Name the language to translate into.',
      answer:!a.question.trim() && 'Ask a question about each text.', search:!a.query.trim() && 'Say what to look for.' }[a.job];
    if (engine && !engines[engine].version) error = `${ENGINES[engine].name} are needed for this.`;
    else if (a.topics === 1) error = 'Use 0 for automatic selection or choose 2 to 50 topics.';
    else if (ask) error = ask;
  } else if (!columns.length) error = 'Select at least one input to fit clusters.';
  else if (k === 1) error = 'Use 0 for automatic selection or choose 2 to 30 clusters.';
  else if (f.nRows < Math.max(4, k + 1)) error = 'Use at least four rows and fewer clusters than rows.';
  const feedback = form.querySelector('.analysis-feedback');
  const invalid = form.querySelector('input:invalid');
  feedback.classList.toggle('error', !!(error || invalid));
  feedback.textContent = invalid ? invalid.validationMessage : error || (forecast && series ? `Each series needs at least ${plural(needed,'known value')}. Shorter ones are skipped and listed.` : forecast
    ? `${plural(training, 'row')} for initial training · ${plural(horizon * folds, 'row')} for backtesting`
    : f.task === 'text' ? plural(f.nRows, 'row') : `${columns.length} of ${f.columns.length} inputs selected`);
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

function textResult(r) {
  const [name] = TEXT_JOBS[r.job], cell = v => esc(typeof v==='number' ? studioNum(v) : v ?? '—');
  const heads = {topics:['Topic','Texts','Typical text'],keywords:['Word','Texts'],similar:['Closest other text','Texts'],sentiment:['Sentiment','Texts'],labels:['Label','Texts'],entities:['Name','Texts']}[r.job];
  const asked = {labels:r.options.labels?.join(', '),translation:r.options.language,answer:r.options.question,search:r.options.query}[r.job];
  return `<div class="analysis-result text-result xp"><div class="actions"><h3>${name}${asked ? ' · '+esc(asked) : ''}</h3>
    <div class="actions"><button class="btn" data-action="analysis-open" data-id="${esc(r.id)}">Open in Data</button>
    <button class="btn" data-action="analysis-files" data-id="${esc(r.id)}">Show files</button></div></div>
    <p class="dim">Read ${esc(r.column)} in ${plural(r.rows,'row')}${r.empty ? `, ${r.empty.toLocaleString()} of them empty` : ''}. ${r.model==='meaning' ? 'Compared by meaning.' : r.model==='shared words' ? 'Compared by the words they share.' : r.model ? 'Model: '+esc(r.model.split('@')[0])+'.' : ''}</p>
    ${heads && r.groups.length ? evTable(heads,r.groups.map(g=>g.slice(0,heads.length).map(cell))) : ''}
    <h3>${['search','similar'].includes(r.job) ? 'Closest first' : 'Row by row'} · first 100 at most</h3>
    ${evTable(['Row',r.column,...r.columns],r.preview.map(row=>row.map(cell)))}
    <p class="dim">The whole table with ${r.columns.map(c=>'“'+esc(c)+'”').join(', ')} added is saved in the project.${writes(r.job) ? ' A small language model wrote these, and it can be wrong.' : ''}</p></div>`;
}

function analysisResult(r) {
  if (r.task==='text') return textResult(r);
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
  return `<section class="xp"><h2>Forecasts, clusters and texts</h2>${project.analyses.map(r=>
    `<details id="analysis-${esc(r.id)}"><summary>${r.task==='text'?esc(TEXT_JOBS[r.job][0]):r.task==='forecast'?'Forecast':'Clusters'} · ${esc(basename(r.data))} · ${esc(when(r.created))}</summary>${analysisResult(r)}</details>`).join('')}</section>`;
}

function bindAnalysis() {
  actions['analysis-files']=el=>api.analysisFiles(project.id,el.dataset.id);
  actions['analysis-cancel']=()=>{ state.form.stopped=true; return api.analysisCancel(state.form.data); };
  actions['analysis-open']=async el=>{
    const r=project.analyses.find(r=>r.id===el.dataset.id);
    await openTab('studio');
    return importStudio(r.folder+'/'+r.file);
  };
  api.onAnalysisProgress((data,at)=>{
    const f=state.form, el=main.querySelector('#analysis-form .analysis-feedback');
    if (el && f.busy==='analysis' && f.data===data) el.textContent=at.replace(/^0 of .*/,'Loading the model…').replace(/^(\d+) of (\d+)$/,'$1 of $2 different texts done');
  });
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
      el.form.querySelector('[type=submit]').textContent = analysisVerb(f);
    }
    if (f.error) {
      f.error = null;
      main.querySelector('.setup-page [role=alert]')?.remove();
    }
    if (el.name==='job') { render(); main.querySelector('#analysis-form [name=job]').focus(); }
    validateAnalysis($('analysis-form'));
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
    const {time,target,series,inputs,horizon,folds,period,gaps,k,columns,algorithm,column,job,topics,language,question,query}=f.analysis;
    const options=f.task==='forecast'?{time,target,horizon,folds,period,gaps,inputs,...(series?{series}:{})}:f.task==='cluster'?{k,columns,algorithm}:
      {column,job,...{topics:{topics},labels:{labels:labelList(f.analysis)},translation:{language},answer:{question},search:{query}}[job]};
    f.stopped=false; f.busy='analysis'; f.error=null; f.result=null; render();
    try {
      const result=await api.analyze(p.id,f.data,f.task,options);
      (p.analyses??=[]).unshift(result);
      f.result=result;
      recordWork('analysis',result.id,runTasks[f.task].title+' · '+basename(f.data),threadOwner(p.id));
    } catch(err) { f.error=f.stopped?'':errText(err); }
    finally { f.busy=false; }
    if (state.form!==f) return;
    if (f.result) showSetupStep(2);
    else {
      render();
      main.querySelector('.setup-page [role=alert]')?.scrollIntoView({block:'nearest'});
    }
  });
}
