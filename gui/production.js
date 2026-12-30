// Only the selected model's non-sensitive summary goes to the project assistant.
const prodState = () => desk().production ??= {tab:'registry',note:'',name:'',body:'',dir:'',challenger:''};
const prodSelected = data => data?.versions.find(v=>v.id===data.id);
const prodLabel = v => v.name+' · v'+v.version;
const prodButton = (key,label,primary=false) =>
  `<button type="button" data-prod="${key}" class="btn${primary?' primary':''}">${esc(label)}</button>`;
// The cut-off a registration takes along: the one a card or Diagnose handed over, or else the one last chosen in Diagnose.
const prodCutoff = dir => {
  const given=prodState().decision;
  return given?.dir===dir ? given.own ? null : given : savedCutoff(projectRuns().find(r=>r.dir===dir));
};
const prodPct = number => (100*number).toFixed(1)+'%';

function productionContext() {
  const data=prodState().data, v=prodSelected(data);
  return v ? JSON.stringify({model:prodLabel(v),stage:v.stage,metric:v.winner.metric,cv:v.winner.score,
    traffic:data.traffic.rows,monitoring:data.traffic.advice,
    checks:data.history.slice(-10).map(h=>({at:h.at,version:h.version,rows:h.rows,score:h.score,shift:h.shift}))}) : 'No version selected.';
}

const prodKinds={cv:'Validation score limit',slice:'Score in every group of a column',regression:'No drop against production',
  latency:'Prediction time, ms per 1,000 rows',size:'Model file size, MB',schema:'No new input columns against production'};
const prodLimits={cv:'At least, or at most for errors',slice:'Accuracy at least, or MAE at most',regression:'Allowed drop, default 0',latency:'At most',size:'At most'};
const prodResults=list=>`<ul class="prod-checks">${list.map(c=>`<li class="${esc(c.status)}"><b>${esc(c.status)}</b>${esc(c.rule)}<small>${esc(c.detail)}</small></li>`).join('')}</ul>`;

function prodRules(d) {
  return `<h2>Promotion checks</h2>
    <p class="dim">A model must pass these before promotion. ${hint('A check that cannot be judged is skipped and never blocks.')}</p>
    ${d.rules.map((r,i)=>`<div class="prod-rule" data-i="${i}"><select name="rule-kind" aria-label="Check">${studioOptions(Object.entries(prodKinds),r.kind)}</select>
      ${r.kind==='slice'?`<input name="rule-column" aria-label="Column" placeholder="Column" value="${esc(r.column??'')}">`:''}
      ${r.kind==='schema'?'':`<input name="rule-limit" type="number" step="any" aria-label="Limit" placeholder="${prodLimits[r.kind]}" value="${esc(r.limit??'')}">`}
      ${prodButton('rule-drop','Remove')}</div>`).join('')}
    <div class="prod-line">${prodButton('rule-add','Add check')}${prodButton('rules-save','Save checks',true)}${prodButton('rules-cancel','Cancel')}</div>`;
}

function prodSetup(d) {
  const runs=projectRuns().filter(r=>r.status==='completed' && r.winner);
  if(!runs.length) return `<h2>Train your first model</h2><p>Register its winner to deploy and monitor it.</p>
    <button class="btn primary" data-action="choose-task" data-task="supervised">New run</button>${d.data.id?prodButton('cancel','Cancel'):''}`;
  const r=runs.find(item=>item.dir===d.dir) || runs[0];
  d.dir=r.dir;
  const cut=prodCutoff(d.dir);
  const names=[...new Set(d.data.versions.map(v=>v.name))];
  return `<form id="prod-form">
    <h2>Register a winner</h2>
    <p class="dim">Reuse a name to add a version.</p>
    <label>Completed run<select name="dir">${studioOptions(runs.map(row=>[row.dir,tableName(row)+' · '+row.target+' · '+runName(row)+' · '+when(row.mtime)]),d.dir)}</select></label>
    <label>Model name<input name="name" required maxlength="80" value="${esc(d.name || r.target)}" list="prod-names"></label>
    <datalist id="prod-names">${names.map(n=>`<option value="${esc(n)}">`).join('')}</datalist>
    <label>Version notes<input name="note" maxlength="500" value="${esc(d.note)}" placeholder="What changed in this run?"></label>
    ${cut?`<p>Registers with the cut-off <b>${+Number(cut.threshold).toFixed(4)}</b>${cut.calibrate?' on calibrated probabilities':''}. ${prodButton('decision-drop','Use the model’s own')}</p>`:''}
    ${d.assessed?.dir===d.dir?prodResults(d.assessed.list):''}
    <div class="prod-line"><button class="btn primary">Register candidate</button><button class="btn" name="live" value="1">Register and put live</button>${d.data.rules.length?prodButton('assess','Preview checks'):''}${d.data.id?prodButton('cancel','Cancel'):''}</div>
    <p class="dim">Putting it live starts its server on this computer, if your checks pass.</p></form>`;
}

function prodCard(d,v) {
  const current=d.data.versions.find(row=>row.name===v.name && row.stage==='production');
  const prev=d.data.versions.find(row=>row.id===v.previous);
  const info=[['Cross-validation',fmt(v.winner.score)],['Metric',metricName(v.winner.metric)],['Target',v.target],['Package',size(v.size)]];
  const failing=v.checks?.some(c=>c.status==='fail');
  const actions={
    candidate:prodButton('approve','Approve version',true)+prodButton('golive','Put live')+prodButton('archive','Archive'),
    approved:(failing?'<button type="button" class="btn primary" disabled title="A promotion check fails">Promote to production</button>'
      :prodButton('promote','Promote to production',true)+prodButton('golive','Put live'))+prodButton('archive','Archive'),
    production:prodButton('deploy','Deployment settings',true)+(prev?.stage==='approved'?prodButton('rollback','Roll back to v'+prev.version):'')+prodButton('retire','Retire'),
    archived:prodButton('restore','Restore as candidate',true)
  };
  const run=projectRuns().find(row=>row.dir===v.run);
  return `<div class="prod-line"><h2>${esc(modelName(v.winner.model))}</h2><span class="prod-stage ${v.stage}">${esc(v.stage)}</span><span class="dim">${esc(v.task)}</span></div>
    <div class="prod-metrics">${info.map(([k,n])=>`<div>${k}<strong>${esc(n)}</strong></div>`).join('')}</div>
    <p>From ${esc(basename(v.source))} · ${esc(when(v.created))} ${run?`<button class="link" data-action="open-run" data-dir="${esc(v.run)}">Inspect run ↗</button>`:''}</p>
    ${v.decision?`<p>Cut-off <b>${+Number(v.decision.threshold).toFixed(4)}</b>${v.decision.outcome?` for “${esc(v.decision.outcome)}”`:''}${v.decision.calibrate?' on calibrated probabilities':''} ${hint('The validation scores describe the model before this choice.')}</p>`:''}
    <h2>Promotion checks</h2>
    ${!d.data.rules.length?'<p class="dim">No checks yet.</p>'
      :v.checks?prodResults(v.checks):'<p class="dim">Not checked since something changed.</p>'}
    <div class="prod-line">${d.data.rules.length?prodButton('check','Run checks'):''}${prodButton('rules','Edit checks')}</div>
    <details><summary>Model card and lineage</summary>
      <p>${d.data.schema.columns.filter(c=>c.used).length} input features · ${esc(v.task)} · ${esc(v.target)}</p>
      ${v.holdout?`<p>Holdout ${fmt(v.holdout.score)} · ${v.holdout.rows} rows</p>`:''}
      <p>${v.fingerprint?'Run files verified at registration':'Legacy run · no file checksums'}${v.replay?' · Replay '+esc(v.replay.status):''}</p>
      <pre>${esc(JSON.stringify({run:v.run,parent:v.parent,fingerprint:v.fingerprint,replay:v.replay,dataset:v.dataset,plan:v.plan,environment:v.environment,sha256:v.hashes['predictor.joblib']},null,2))}</pre>
    </details>
    <details><summary>Input schema · ${d.data.schema.columns.length} fields</summary><p>Fields marked used are required.</p><pre>${esc(JSON.stringify(d.data.schema.columns,null,2))}</pre></details>
    ${v.stage==='approved' && current?`<p>Promoting it replaces v${current.version} and stops its server.</p>`:''}
    ${v.stage==='production'?'<p class="dim">Replacing this version stops its server.</p>':''}
    <label>Decision note<input name="note" maxlength="500" placeholder="Optional review notes" value="${esc(d.note)}"></label>
    <div class="prod-line">${actions[v.stage]}</div>
    <h2>Version history</h2>
    ${[...v.history].reverse().map(h=>`<div class="prod-event"><time>${esc(when(h.at))}</time><b>${esc(h.action)}</b> ${esc(h.note)}</div>`).join('')}`;
}

function prodDeploy(d,v) {
  const {live,versions,schema}=d.data, running=live?.id===v.id;
  const current=versions.find(row=>row.id===live?.id);
  return `<h2>Local inference</h2>
    <p class="dim">Answers programs on this computer only, while MLAgent is open. ${hint('To serve anyone else, export the deployment files below and run them on a server of yours.')}</p>
    ${running?`<div class="prod-line"><code>POST ${esc(live.url)}/predict</code>${prodButton('copy','Copy URL')}${prodButton('token','Copy token')}${prodButton('stop','Stop server')}</div>
    <p class="dim">Requests need the Bearer token. ${hint('/schema and /predict need it, and it expires when the server stops. Send up to 1,000 records per request.')}</p>
    <label>Test request · JSON<textarea rows="10" name="body" spellcheck="false">${esc(d.body)}</textarea></label>
    <div class="prod-line">${prodButton('test','Send request',true)}${prodButton('sample','Reset example')}${prodButton('monitor','View traffic')}</div>
    ${d.reply?`${prodSaid(d.reply)}<pre>${esc(JSON.stringify(d.reply,null,2))}</pre>`:''}`:
    current?`<p>${esc(prodLabel(current))} is running in this project.</p>${prodButton('stop','Stop server')}`:
    v.stage==='production'?`<p>Start a token-protected FastAPI server.</p>${prodButton('start','Start server',true)}`:
    v.stage==='archived'?`<p>This version is archived.</p>${prodButton('restore','Restore as candidate')}`:
    `<p>${v.stage==='candidate'?'Approves and promotes':'Promotes'} this version, if the project’s checks pass, and starts its server.</p>${prodButton('golive','Put live',true)}`}
    <h2>Deployment files</h2>
    ${['production','approved'].includes(v.stage)?`
    <p>A FastAPI service with a Dockerfile and the model. Treat the files as sensitive.</p>
    <div class="prod-line">${prodButton('export','Export FastAPI ZIP')}${!v.decision && schema.model!=='custom' && schema.columns.every(c=>!c.used || c.dtype==='numeric')?prodButton('onnx','Export ONNX'):''}</div>
    <p class="dim">ONNX needs numeric inputs only. ${hint('Send a float32 matrix in the order recorded in the feature_names metadata.')}</p>`:
    '<p>Approve the version to export its deployment files.</p>'}
    <h2>Batch inference</h2><p>Include the target to measure the score.</p>
    ${prodButton('predict','Score and export CSV')}`;
}

// The reply in words. In a table of names and numbers, "Yes" beside 0.37 reads like a mistake.
function prodSaid({results,outcome}) {
  const [r]=results;
  if(!r) return '';
  return `<p>Predicts <b>${esc(r.prediction)}</b>.${outcome!=null && r.probability!=null?` Chance of “${esc(outcome)}”: <b>${prodPct(r.probability)}</b>.`:''}${results.length>1?` The first of ${results.length} rows.`:''}</p>`;
}

function prodChanges(report) {
  if(!report?.rows) return '<p class="dim">No predictions recorded for this version.</p>';
  return `<p class="${report.alert?'prod-warning':'dim'}">${esc(report.advice)}</p>
    ${report.changes.length?`<div class="prod-drift"><div><b>Signal</b><b>Shift</b><b>Missing · train → now</b></div>
      ${report.changes.map(c=>`<div><span>${esc(c.name??'Predictions')}</span><span><meter min="0" max="1" high="0.2" low="0.2" optimum="0" value="${c.shift}"></meter> ${prodPct(c.shift)}</span>
        <span>${prodPct(c.prior)} → ${prodPct(c.missing)}</span></div>`).join('')}</div>
      <p class="dim">Review shifts of 20% or more. ${hint('Shift is total variation across the training bins, missing values included. Also review a rise in missing values of 10 percentage points or more.')}</p>`:''}`;
}

// Is it getting worse? Every batch check and scheduled scoring of this model name, across its versions.
function prodHistory(d) {
  const all=d.data.history, files=[...new Set(all.map(h=>h.file))], file=files.includes(d.file)?d.file:'';
  const list=file?all.filter(h=>h.file===file):all, scored=list.filter(h=>h.score), shifted=list.filter(h=>h.shift!=null);
  const chart=(title,name,points,value)=>points.length<2?'':chartHtml(JSON.stringify({type:'line',title,
    x:points.slice(-60).map(h=>new Date(h.at).toLocaleDateString(undefined,{month:'short',day:'numeric'})),
    series:[{name,values:points.slice(-60).map(value)}]}));
  let words='';
  const last=scored.at(-1), before=scored.slice(0,-1).filter(h=>h.version===last.version);
  if(before.length) {
    const {metric,value}=last.score;
    const usual=before.reduce((sum,h)=>sum+h.score.value,0)/before.length, worse=metric==='MAE'?value>usual:value<usual;
    words=`<p>${esc(metric)} of v${last.version} in its latest check: <b>${fmt(value)}</b>, ${fmt(value)===fmt(usual)?'the same as':worse?'worse than':'better than'} the ${fmt(usual)} average of its ${plural(before.length,'earlier check')}.</p>`;
  }
  return `<h2>Checks over time</h2>
    ${all.length<2?'<p class="dim">Each batch check and each scheduled scoring is kept. Trends appear from the second one.</p>':''}
    ${files.length>1?`<label>Table<select name="file">${studioOptions([['','All tables'],...files.map(f=>[f,f])],file)}</select></label>`:''}
    ${words}<div class="prod-trends">${chart(scored[0]?.score.metric,scored[0]?.score.metric,scored,h=>h.score.value)}${chart('Largest shift from training, %','Shift',shifted,h=>100*h.shift)}</div>
    ${list.length?`<details><summary>All checks · ${list.length}</summary><div class="prod-history"><table>
      <tr><th>When</th><th>Table</th><th>Version</th><th>Rows</th><th>Score</th><th>Largest shift</th><th>Shifted columns</th></tr>
      ${[...list].reverse().map(h=>`<tr><td>${esc(when(h.at))}</td><td>${esc(h.file)}${h.scheduled?' · scheduled':''}</td><td>v${h.version}</td><td>${h.rows.toLocaleString()}</td>
        <td>${h.score?esc(h.score.metric)+' '+fmt(h.score.value):'No labels'}</td><td>${h.shift==null?'—':prodPct(h.shift)}</td>
        <td class="${h.moved.length?'prod-warning':''}">${esc(h.moved.slice(0,3).join(', '))}${h.moved.length>3?` and ${h.moved.length-3} more`:''}</td></tr>`).join('')}</table></div></details>`:''}`;
}

// Entries of the scheduler that score a table, as opposed to re-running a search.
function prodSchedules(v,versions) {
  const mine=scoring.filter(s=>s.project===project.id && s.model===v.name), live=versions.some(r=>r.name===v.name && r.stage==='production');
  return `<section class="scoring"><h2>Scheduled scoring</h2>
    <p>Scores a table on a schedule and tells you when the data has shifted. ${hint(`Each time it replaces one CSV with fresh predictions, from whichever version of ${v.name} is in production.`)}</p>
    ${mine.map(s=>`<article class="${s.last?.alert || s.last?.failed?'prod-warning':''}"><b>${esc(basename(s.data))} → ${esc(basename(s.output))}</b> · ${esc(s.every)} · next ${esc(when(s.next*1000))}
      <p>${esc(s.last?.text || 'Starts within a minute.')}</p>${pastOutcomes(s)}${prodButton('unschedule','Stop').replace('<button','<button data-key="'+esc(s.key)+'"')}</article>`).join('')}
    ${live?`<div class="prod-line">${prodButton('schedule-daily','Score a table daily…')}${prodButton('schedule-weekly','Score a table weekly…')}</div>
      <p class="dim">Keeps running after you quit MLAgent.</p>`
      :`<p class="dim">Promote a version of ${esc(v.name)} to production first.</p>`}</section>`;
}

function prodMonitor(d,v) {
  const {traffic:t,batch:b,versions}=d.data;
  const others=versions.filter(row=>row.name===v.name && row.id!==v.id && row.stage!=='archived');
  const score=s=>s?`${esc(s.metric)} ${fmt(s.value)} on ${s.rows} labeled rows`:'No labels';
  return `${v.baselineNote?`<p class="prod-warning">${esc(v.baselineNote)}</p>`:''}
    <h2>Batch checks</h2><p>Compares a new table with the training data. Include <b>${esc(v.target)}</b> to check the score.</p>
    ${others.length?`<label>Challenger<select name="challenger">${studioOptions([['','No comparison'],...others.map(r=>[r.id,prodLabel(r)+' · '+r.stage])],d.challenger)}</select></label>`:''}
    <div class="prod-line">${prodButton('batch','Check CSV or Parquet',true)}${prodButton('predict','Score and export CSV')}</div>
    ${b.rows?`<article><b>${esc(b.file)} · ${plural(b.rows,'row')}</b> · ${esc(when(b.at))}<p>v${v.version} · ${score(b.score)}</p>
    ${b.challenger?`<p>v${b.challenger.version} · ${score(b.challenger.score)} · ${v.task==='classification'?prodPct(b.challenger.disagreement)+' disagreement':fmt(b.challenger.disagreement)+' mean absolute difference'}</p>`:''}
    ${b.warnings.length?`<p class="prod-warning">${esc(b.warnings.join(' · '))}</p>`:''}${prodChanges(b)}</article>`:''}
    ${prodHistory(d)}
    ${prodSchedules(v,versions)}
    <h2>Local traffic</h2><p class="dim">Every request so far, tests included. Rows are never logged.</p>
    <div class="prod-metrics"><div>Requests<strong>${t.requests||0}</strong></div><div>Rows<strong>${t.rows}</strong></div><div>Rejected<strong>${t.errors||0}</strong></div><div>Mean latency<strong>${t.requests>t.errors?Math.round(t.elapsed/(t.requests-t.errors))+' ms':'—'}</strong></div></div>
    ${t.last?`<p>Last request ${esc(when(t.last))} · ${plural(t.warnings,'warning')}</p>`:''}${prodChanges(t)}`;
}

function mountProduction() {
  const d=prodState(), data=d.data, v=prodSelected(data);
  if(!data && !d.busy && !d.error) {prodRequest('list');return;}
  const header=`<header class="head"><div><h1>Models</h1><p class="dim">${esc(project.name)}</p></div>
    <div class="prod-line">${prodButton('list','Refresh')}${v?prodButton('new','Register model',true):''}</div></header>`;
  const nav=v && !d.add?`<label>Model version<select name="version">${studioOptions(data.versions.map(row=>[row.id,prodLabel(row)+' · '+row.stage+(data.live?.id===row.id?' · Live on this computer':'')]),data.id)}</select></label>
    <nav class="studio-sections" aria-label="Production tools">${[['registry','Registry'],['deploy','Deploy'],['monitor','Monitor']].map(([key,label])=>
      `<button type="button" data-prod="${key}" aria-pressed="${d.tab===key}">${label}</button>`).join('')}</nav>`:'';
  main.innerHTML=`<div class="page lab production"><fieldset ${d.busy?'disabled':''}>${header}${nav}
    ${d.error?`<p class="error" role="alert">${esc(d.error)}</p>`:''}${d.notice?`<p role="status">${esc(d.notice)}</p>`:''}
    ${d.busy?'<p class="busy">Working…</p>':!data?'':d.rules?prodRules(d):!v || d.add?prodSetup(d):d.tab==='deploy'?prodDeploy(d,v):d.tab==='monitor'?prodMonitor(d,v):prodCard(d,v)}
    </fieldset></div>`;
}

function prodBadge() {
  const live=desk().production?.data?.live;
  $('prod-badge').textContent=live?'Live':'';
  $('prod-badge').title=live?'Answering programs on this computer only':'';
}

// Registers a run's winner when there is no version yet, then approves, promotes and serves it. The person pressed one button for all of it.
async function putLive({id,dir,name,note,decision}) {
  const d=prodState();
  if(d.busy) return;
  Object.assign(d,{add:false,notice:'',error:'',rules:null});
  // Registered already, under this name and with this cut-off: that version is the one to put live.
  const cut=c=>c?c.threshold+' '+!!c.calibrate:'';
  id??=currentVersions(projectRuns().find(r=>r.dir===dir) || {}).find(v=>v.stage!=='archived' && v.name.toLowerCase()===name.toLowerCase() && cut(v.decision)===cut(decision))?.id;
  if(!id) await prodRequest('register',{dir,name,note,decision});
  else d.note=note||d.note;
  if(d.error) {d.add=!id;return;}
  await prodRequest('golive',{id:id||d.data.id,note});
  if(d.error) return;
  Object.assign(d,{tab:'deploy',notice:prodLabel(prodSelected(d.data))+' is live on this computer.'});
  if(state.view==='production' && prodState()===d) mountProduction();
}

async function prodRequest(action, options={}) {
  const d=prodState(), owner=project.id;
  if(d.busy) return;
  d.busy=true;
  d.error=d.notice='';
  if(['test','start','stop'].includes(action)) d.reply=null;
  if(state.view==='production') mountProduction();
  try {
    const data=await api.production(owner,{action,id:d.data?.id,note:d.note,...options});
    if(!data) return;
    if(action==='schedule') {
      d.notice=options.every==='off'?'Schedule removed. The last predictions file stays where it is.':'Scheduled. The first scoring starts within a minute.';
      return await refreshSchedules();
    }
    if(data.id!==d.data?.id) {
      d.body=JSON.stringify(data.sample,null,2);
      d.reply=null; d.challenger=d.note='';
    }
    d.data=data;
    if(action==='register') {d.add=false;d.tab='registry';d.name='';d.decision=d.assessed=null;}
    if(action==='golive') d.tab='deploy';
    if(action==='rules') d.rules=null;
    if(action==='assess') {d.assessed={dir:options.dir,list:data.result};return;}
    if(action==='batch') d.tab='monitor';
    if(['register','promote','approve','retire','archive','restore','rollback','batch','test','golive'].includes(action)) await refreshRuns();
    if(data.saved) d.notice='Saved '+data.saved;
    if(data.result) d.reply=data.result;
    if(['approve','archive','retire','restore','promote','rollback','golive'].includes(action)) d.note='';
  } catch(err) {
    d.error=errText(err);
    // Some of its steps may have been taken, so the page shows where the version stands now.
    if(action==='golive') d.data=await api.production(owner,{action:'list',id:options.id||d.data?.id}).catch(()=>d.data);
  }
  finally {
    d.busy=false;
    if(project.id===owner) {
      prodBadge();
      if(state.view==='production') mountProduction();
    }
  }
}

function bindProduction() {
  actions.production=()=>openTab('production');
  actions['prod-run']=()=>{
    Object.assign(prodState(),{add:true,dir:state.run.dir,note:'',name:'',error:'',notice:'',decision:null});
    return openTab('production');
  };
  main.addEventListener('input',e=>{
    if(!e.target.closest('.production')) return;
    if(['note','name','body','dir','challenger','file'].includes(e.target.name)) prodState()[e.target.name]=e.target.value;
    const row=e.target.closest('.prod-rule');
    if(row) prodState().rules[row.dataset.i][e.target.name.slice(5)]=e.target.value;
  });
  main.addEventListener('change',e=>{
    if(!e.target.closest('.production')) return;
    if(e.target.name==='version') prodRequest('list',{id:e.target.value});
    if(['rule-kind','file'].includes(e.target.name)) mountProduction();
    if(e.target.name==='dir') mountProduction();   // each run has a target and a cut-off of its own
  });
  main.addEventListener('submit',e=>{
    if(e.target.id!=='prod-form') return;
    e.preventDefault();
    const d=prodState(), form=Object.fromEntries(new FormData(e.target));
    const cut=prodCutoff(form.dir), chosen={dir:form.dir,name:form.name,note:form.note,decision:cut?{threshold:cut.threshold,calibrate:cut.calibrate}:undefined};
    return e.submitter?.name==='live'?putLive(chosen):prodRequest('register',chosen);
  });
  main.addEventListener('click',async e=>{
    const key=e.target.closest('[data-prod]')?.dataset.prod;
    if(!key) return;
    const d=prodState();
    if(d.busy) return;
    d.error=d.notice='';
    if(key==='monitor') {d.tab=key;return prodRequest('list');}   // the counts move while the page is elsewhere
    if(['registry','deploy'].includes(key)) d.tab=key;
    else if(key==='new' || key==='cancel') {d.add=key==='new';d.name=d.note=d.dir='';}
    else if(key.startsWith('schedule-')) return prodRequest('schedule',{every:key.slice(9),name:prodSelected(d.data).name});
    else if(key==='unschedule') {
      const s=scoring.find(row=>row.key===e.target.closest('[data-key]').dataset.key);
      return prodRequest('schedule',{every:'off',name:s.model,input:s.data,output:s.output});
    }
    else if(key==='sample') {d.body=JSON.stringify(d.data.sample,null,2);d.reply=null;}
    else if(key==='rules') d.rules=structuredClone(d.data.rules);
    else if(key==='rules-cancel') d.rules=null;
    else if(key==='rule-add') d.rules.push({kind:'cv',limit:''});
    else if(key==='rule-drop') d.rules.splice(e.target.closest('.prod-rule').dataset.i,1);
    else if(key==='rules-save') return prodRequest('rules',{rules:d.rules});
    else if(key==='decision-drop') d.decision={dir:d.dir,own:true};
    else if(key==='golive') return putLive({id:d.data.id,note:d.note});
    else if(key==='assess') return prodRequest('assess',{dir:d.dir,name:$('prod-form').elements.name.value});
    else if(key==='copy' || key==='token') {
      try {
        await navigator.clipboard.writeText(key==='token'?d.data.live.token:d.data.live.url+'/predict');
        d.notice=key==='token'?'Token copied. Keep it private.':'Prediction URL copied.';
      } catch { d.error='Could not access the clipboard.'; }
    }
    else if(key==='batch' || key==='predict') return prodRequest('batch',{save:key==='predict',challenger:d.tab==='monitor'?d.challenger:''});
    else return prodRequest(key,key==='test'?{body:d.body}:{});
    if(state.view==='production' && prodState()===d) mountProduction();
  });
}
