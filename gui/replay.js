const workflowRuns = () => projectRuns().filter(r=>r.status==='completed' && r.winner);
// The run the project is about: the one opened or picked last, so it stays put while new experiments finish.
// Overview and everything that starts from it ask here, so they cannot mean different runs.
const workflowRun = () => workflowRuns().find(r=>r.dir===researchFocus().run) || workflowRuns()[0];
const workflowLabel = r => [tableName(r),r.target,runName(r),when(r.mtime),r.replay?'Replay':''].filter(Boolean).join(' · ');
// A run that tried more models can have another winner than the one registered from it.
const currentVersions = row => (row.versions || []).filter(v => v.winner === row.winner?.id);
const workflowLink = (action,dir,title) =>
  `<button class="link" data-action="workflow" data-step="${action}" data-dir="${esc(dir)}">${esc(title)} ↗</button>`;

function workflowPanel() {
  const rows = workflowRuns(), row = workflowRun();
  const open = `<button class="btn" data-action="replay-import">${icon('upload')} Open replay ZIP</button>`;
  if (!row) return `<section class="workflow wf-empty">
    <div><h2>Explore your data</h2>
      <p>Profile columns, check data quality and prepare a dataset for training.</p>
      <div class="actions"><button class="btn primary" data-action="studio">${icon('table')} Open Data Studio</button>${open}</div>
    </div>
    <svg aria-hidden="true" viewBox="0 0 520 180" preserveAspectRatio="none">
      ${Array.from({length: 35}, (_, i) => `<path stroke="hsl(${258 - i * 1.7} 80% 62%)"
        d="M-10 ${160-i} C140 ${180-i*1.2} 176 ${-80+6*i} 290 ${70+i*2} S445 ${195-6*i} 550 ${99-3*i}"/>`).join('')}
    </svg>
  </section>`;
  const dataset = studioState().library.find(m => m.path === row.data);
  const versions = currentVersions(row), version = versions.find(v => v.stage === 'production') || versions[0];
  const verification = row.replay ? row : rows.find(r => r.replay && r.replay.origin === row.fingerprint);
  const stages = [
    ['table', 'Data', dataset ? studioName(dataset) : tableName(row), plural(row.rows, 'row'), dataset ? 'dataset' : 'run'],
    ['cube', 'Winner', modelName(row.winner.model), row.target, 'run'],
    ['bars', 'Score', headline(row).text + ' ' + metricName(row.metric), row.holdout ? 'On held-out rows' : row.folds ? row.folds + ' folds' : 'Cross-validation', 'evaluation'],
    ['replay', 'Reproduce', verification?.replay.status || (row.hasRecipe ? 'Check run' : 'No recipe'), verification ? 'View comparison' : row.hasRecipe ? 'Offline rebuild' : 'Open original run', row.hasRecipe ? 'reproduce' : 'run'],
    ['production', 'Production', version ? prodLabel(version) : 'Register model', version ? version.stage + (version.checked ? ' · monitored' : '') : 'Review required', version ? 'version' : 'register'],
  ];
  return `<section class="workflow">
    <div class="wf-bar"><h2>Model workflow</h2>
      <select aria-label="Workflow run" id="wf-run">${studioOptions([['','Latest completed run'], ...rows.map(r => [r.dir, workflowLabel(r)])], row.dir === researchFocus().run ? row.dir : '')}</select>
      ${open}
    </div>
    <div class="wf-track">
      <div class="wf-path">${stages.map(([glyph, name, value, detail, step]) =>
        `<button data-action="workflow" data-dir="${esc(row.dir)}" data-step="${step}" data-version="${esc(version?.id)}" data-dataset="${esc(dataset?.id)}">
          <small>${icon(glyph)}${name}</small><strong>${esc(value)}</strong><span>${esc(detail)}</span>
        </button>`).join('')}</div>
      <div class="wf-links"><time>${esc(when(row.mtime))}</time>
        ${(row.hasRecipe && row.data ? [
          ['experiments','lab','Experiments'], ['code-run','code','Open in Python'],
        ] : []).concat(version ? [['monitor','trend','Monitor']] : []).map(([step,glyph,label]) =>
          `<button data-action="workflow" data-step="${step}" data-dir="${esc(row.dir)}">${icon(glyph)}${label}</button>`).join('')}
      </div>
    </div>
    ${row.holdout && holdoutUses(row) > 1 ? '<p class="note">This holdout was scored more than once. Compare candidates on validation folds.</p>' : ''}
  </section>`;
}

// A run keeps its own checks. A replay ZIP has no run yet, so the project holds it.
const replayState = ()=>(state.run || desk()).reproduce ??= {busy:'',error:'',info:null};
const replayBtn = (op,label,primary=false)=>`<button type="button" class="btn${primary?' primary':''}" data-action="replay-op" data-op="${op}">${label}</button>`;
function replayContext() {
  const info=replayState().info;
  if(!info) return 'Reproduce a completed model without rescoring holdout rows.';
  return JSON.stringify({workflow:'Offline replay',target:info.spec.target,metric:info.spec.metric,
    data:info.data,artifacts:info.files,environmentChanges:Object.keys(info.differences),comparison:info.comparison?.status});
}

function replayComparison(result,dir) {
  if(!result) return '';
  const labels={matched:'Validation reproduced',different:'Validation differs','scores only':'Fold scores matched'};
  return `<section class="replay-diff">
    <div class="wf-bar"><h2>${labels[result.status]}</h2>${dir===state.run?.dir?'':workflowLink('run',dir,'Open rebuilt run')}</div>
    <p>Row partitions · ${result.partitions?'matched':'unverified'} &nbsp; Predictions · ${result.predictions==null?'unverified':result.predictions?'matched':'different'} &nbsp; Environment · ${result.environment?'matched':'changed'}</p>
    <table><thead><tr><th>Fold</th><th>Original</th><th>Rebuilt</th><th>Change</th></tr></thead>
      <tbody>${result.scores.map((pair,i)=>`<tr><td>${i+1}</td><td>${pair.expected.toFixed(6)}</td><td>${pair.actual.toFixed(6)}</td><td>${(pair.actual-pair.expected).toFixed(6)}</td></tr>`).join('')}</tbody></table>
    <div class="wf-links">${workflowLink('evaluation',dir,'Inspect predictions')}${workflowLink('register',dir,'Register rebuilt model')}</div>
  </section>`;
}

function replayDetail(d) {
  const i=d.info, spec=i.spec;
  const rows=workflowRuns();
  const original=rows.find(r=>r.dir===i.dir);
  const rebuilt=rows.find(r=>r.dir===i.created) || (original?.replay?original:rows.find(r=>r.replay && r.replay.origin===i.fingerprint));
  const comparison=i.comparison || rebuilt?.replay || original?.replay;
  const versions=Object.entries(i.differences);
  const bad=Object.values(i.files).filter(v=>v==='missing'||v==='changed');
  const legacy=!spec.predictions || !spec.partitions;
  const col=spec.group_col?'Grouped by '+spec.group_col:spec.time_col?'Ordered by '+spec.time_col:'Shuffled';
  const feature=(label,value,detail)=>`<div class="proof-row"><strong>${esc(label)}</strong><span>${esc(value)}</span><small>${esc(detail)}</small></div>`;
  return `${state.run?'':`<h2>${esc(modelName(spec.plan.model))} · ${esc(spec.target)}</h2>`}
    <p class="dim">${spec.folds} folds · ${esc(metricName(spec.metric))} · ${esc(col)} · Seed ${spec.seed}</p>
    <div class="proofs">
      ${feature('Input table',i.data,i.table || (i.embedded?'Bundled Parquet':original?tableName(original):'Choose the original CSV or Parquet'))}
      ${feature('Training files',i.archive?'Recipe only':bad.length?bad.length+' failed':Object.values(i.files).includes('unverified')?'Unverified':'Checksums matched',i.archive?'The model will be trained locally':'Predictor, schema, recipe, dependencies and predictions')}
      ${feature('Environment',versions.length?versions.length+' changed':'Matched','Python '+spec.environment.python+' · MLAgent '+spec.environment.mlagent)}
    </div>
    ${i.data!=='matched'?'<p class="error">The original data is missing or has changed. Choose the exact training table, including labels and original row order.</p>':''}
    ${bad.length?'<p class="error">Restore the missing or modified files before continuing.</p>':''}
    ${legacy?'<p class="note">This run predates full fingerprinting. Only the recorded checks can be compared.</p>':''}
    ${versions.length?`<div class="note">The current environment differs. Replay will use the installed versions.
      ${versions.map(([key,[then,now]])=>`<div>${esc(key)} · ${esc(then?.slice(0,18) || 'unrecorded')} → ${esc(now?.slice(0,18) || 'unavailable')}</div>`).join('')}</div>`:''}
    <details ${bad.length?'open':''}><summary>Inspect checks and winning plan</summary><pre>${esc(JSON.stringify({files:i.files,...spec},null,2))}</pre></details>
    <div class="actions">${replayBtn('check','Check again')}${replayBtn('table','Choose original table')}${i.ready?replayBtn('rebuild','Rebuild winner',true):''}</div>
    <p class="dim">A rebuild creates a separate run in this project. It fits the saved plan on the development folds, then refits on all rows. No agent calls or holdout scoring.</p>
    ${i.ready && i.dir?`<div class="replay-export"><div><h2>Portable replay</h2><p class="dim">Save the plan, fingerprints, fold scores and dependency versions.</p>
      <label><input id="replay-rows" type="checkbox"> Include all rows and labels, including the holdout, in this ZIP</label></div>${replayBtn('export','Export ZIP')}</div>`:''}
    ${i.filename?`<p role="status">Saved ${esc(i.filename)}</p>`:''}
    ${replayComparison(comparison,i.created || rebuilt?.dir || i.dir)}`;
}

// The Reproduce tab of a run, and the whole of an opened ZIP.
function replayPanel() {
  const d=replayState();
  return `${d.error?`<p class="error" role="alert">${esc(d.error)}</p>`:''}
    ${d.busy?`<div class="wf-bar"><p class="busy">${d.busy==='rebuild'?'Training and comparing the winner…':d.busy==='export'?'Preparing archive…':'Checking inputs and artifacts…'}</p>${replayBtn('cancel','Cancel')}</div>`
      :d.info?replayDetail(d):state.run?`<div class="actions">${replayBtn('check','Check again')}</div>`
      :'<p class="dim">Open a ZIP exported from another project. You can supply the original dataset separately.</p>'}`;
}

function renderReplay() {
  const d=replayState();
  return `<div class="page replay"><header class="head"><div><h1>${esc(d.info?.archive || 'Replay ZIP')}</h1>
    <p class="dim">Check a model from another project and rebuild it offline.</p></div>
    ${d.busy?'':replayBtn('archive','Open replay ZIP')}</header>${replayPanel()}</div>`;
}

async function requestReplay(action,includeData=false) {
  const run=state.run, d=replayState(), owner=project.id;
  if(action==='cancel') return api.reproduce(owner,{action});
  if(d.busy) return;
  const shown=()=>run?state.run===run && run.page==='replay':project.id===owner && state.view==='replay';
  d.error='';
  d.busy=action;
  if(shown()) render();
  try {
    const info=await api.reproduce(owner,{action,dir:run?.dir,key:d.info?.key,reset:!d.info,includeData});
    if(!info) return;
    d.info=info;
    if(info.created) await refreshRuns();
  } catch(err) {
    d.error=errText(err);
    if(action==='archive') d.info=null;
  } finally {
    d.busy='';
    if(shown()) {
      render();
      if(d.info?.created) main.querySelector('.replay-diff')?.scrollIntoView({block:'nearest'});
    }
  }
}

function bindReplay() {
  Object.assign(actions,{
    reproduce:()=>{
      const d=replayState();
      state.run.page='replay';
      main.scrollTop=0;
      return d.info || d.busy?render():requestReplay('check');
    },
    async 'replay-import'() {await openTab('replay');return requestReplay('archive');},
    'replay-op':el=>requestReplay(el.dataset.op,!!$('replay-rows')?.checked),
    async workflow(el) {
      const {step,dir,version,dataset}=el.dataset;
      if(step==='dataset') return openStudioVersion(dataset);
      if(step==='version' || step==='monitor') {
        const id=version || projectRuns().find(r=>r.dir===dir)?.versions?.find(v=>v.stage==='production')?.id
          || projectRuns().find(r=>r.dir===dir)?.versions?.[0]?.id;
        Object.assign(prodState(),{tab:step==='monitor'?'monitor':'registry',add:false});
        prodRequest('list',{id});
        return openTab('production');
      }
      if(['experiments','design-network'].includes(step)) return actions[step](el);
      if(state.run?.dir!==dir) await openTab(runKey(dir));
      if(state.run?.dir!==dir || step==='run') return;
      if(['register','code-run','evaluation','reproduce'].includes(step)) return actions[step==='register'?'prod-run':step]?.();
    }
  });
  main.addEventListener('change',e=>{
    if(e.target.id==='wf-run') {if(e.target.value) selectReference(projectRuns().find(r=>r.dir===e.target.value)); else updateFocus({run:null}); main.innerHTML=overview();}
  });
}
