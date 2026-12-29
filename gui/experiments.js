// The first slot is the reference pipeline. New models join the run they start from; the ones it has are skipped.
let experimentBounds;
const xpRun = () => labState().run;
const xpKey = run => sessionKey + '.experiments.' + project.id + '.' + run.dir + (researchId()==='main'?'':'.'+researchId());
const xpItem = (dir, e) => ({ plan: structuredClone(e.plan), source: dir + ' #' + e.id, tags:e.tags || '', notes:e.notes || '' });
const xpModel = key => modelName(key);
const xpSelect = (label, key, value, options) => `<label>${label}<select data-xp="${key}">${studioOptions(options, String(value))}</select></label>`;
const xpButton = (action, text, disabled=false, i='') => `<button type="button" class="btn" data-action="xp-${action}" data-index="${i}" ${disabled?'disabled':''}>${text}</button>`;
const xpNumber = (label, key, value, min, max, step, placeholder='Optional') => `<label>${esc(label)}<input type="number" data-xp="${key}" min="${min}" max="${max}" step="${step}" value="${esc(value)}" placeholder="${placeholder}" ${key === 'budget' ? 'required':''}></label>`;

const xpSave = ({studio:{queue,index,budget,proposal,tried},...run}) => remember(xpKey(run), {queue,index,budget,proposal,tried});
// Two plans that train the same model, whatever their hypothesis or the order of their settings.
const xpPlanKey = ({rationale,balance,...p}) => JSON.stringify(Object.entries({...p, balance:balance||'none',
  hyperparams:Object.entries(p.hyperparams).sort(), drop_columns:[...p.drop_columns].sort()}).sort());
// The run gained models since this queue was saved. It starts from the winner again, and keeps what did not train.
function xpAdvance(run) {
  const s = run.studio, tried = run.experiments.length;
  if ((s.tried ??= tried)===tried) return;
  const has = new Set(run.experiments.filter(e=>e.status!=='rejected').map(e=>xpPlanKey(e.plan)));
  s.queue.candidates = [xpItem(run.dir,leaderOf(run)),...s.queue.candidates.filter(c=>!has.has(xpPlanKey(c.plan)))];
  Object.assign(s,{index:0,tried});
  xpSave(run);
}
const xpOrigin = source => { const [, by] = source.match(/^(\w+) proposal /) || []; return by ? 'Suggested by '+esc(labProvider(by)) : 'Branched from '+esc(source); };

// Read the reference run, and the compatible candidates of its siblings. The page calls this on every render;
// it works only when the run changed, a run finished, or the page was opened again.
function loadExperiments(row) {
  const d = labState(), id = project.id, key = row && xpKey(row);
  const stamp = row && [row.dir,row.mtime,...projectRuns().filter(r=>r.status==='completed').map(r=>r.dir)].join(' ');
  if (!row || d.stamp===stamp) return;
  const fresh = d.run?.dir!==row.dir, grown = !fresh && d.run.mtime!==row.mtime;
  if (!fresh && (d.run.studio.busy || d.run.studio.testing)) return;
  d.stamp = stamp;
  d.loadError = '';
  if (fresh) d.run = null;
  d.loading = (async () => {
    try {
      const run = fresh || grown ? {...fromRecord(await api.readRun(row.dir),row.dir),mtime:row.mtime} : d.run;
      if (grown) run.studio = d.run.studio;
      const siblings = state.runs.filter(r=>r.project===id && r.dir!==run.dir && r.status==='completed' && r.datasetId===run.datasetId && r.target===run.target && r.metric===run.metric && r.split===run.split && r.folds===run.config.folds &&
        (!r.partitions || !run.partitions || r.partitions.validation===run.partitions.validation));
      const components = await api.developer(id,{action:'components',dir:run.dir});
      experimentBounds ??= await api.experimentOptions();
      const history = [];
      for (const r of [run,...siblings]) {
        let record;
        try { record = r===run ? run : fromRecord(await api.readRun(r.dir),r.dir); } catch { continue; }
        if (record.validation.folds !== run.validation.folds || record.validation.cv !== run.validation.cv) continue;
        for (const e of record.experiments) if (e.status === 'ok') history.push({...e,dir:r.dir});
      }
      if (d.stamp!==stamp) return;   // another run was chosen meanwhile
      // A queue starts from the winner. Earlier candidates are one press away in Candidate history.
      const s = run.studio ??= {queue:{workers:1,...structuredClone(run.queue),candidates:[xpItem(run.dir,leaderOf(run))]}, index:0,
        budget:Math.max(10,Math.ceil(run.config.budget_s)), ...remembered(key,{}), search:''};
      xpAdvance(run);
      const same = e => e && history.find(h=>h.dir===e.dir && h.id===e.id);
      Object.assign(s,{components,history,compare:same(s.compare),ref:same(s.ref) || same({dir:run.dir,id:run.winnerId})});
      d.run = run;
    } catch (err) { if (d.stamp===stamp) d.loadError = errText(err); }
    if (project.id!==id || labState()!==d || state.view!=='lab' || d.tab!=='plan' || d.stamp!==stamp) return;
    if (fresh || grown || d.loadError || !$('xp-form')) return render();
    // The queue may be in use, so a refresh repaints only what it read.
    $('xp-history').innerHTML = xpHistory(d.run,d.run.studio);
    main.querySelector('.xp-local').outerHTML = pythonExperiments(d.run.studio);
  })();
}

function experimentProgress(run) {
  const queue = run.queue.candidates, from = run.from || 0;   // models the run had before this queue
  return `<details class="xp-progress" ${run.running || run.paused ? 'open' : ''}><summary>Experiment queue · ${Math.min(run.experiments.length - from, queue.length)} of ${queue.length} processed</summary>
    ${queue.map(({plan,source,tags,notes},i) => {
      const e = run.experiments[from+i];
      return `<div><b>#${from+i+1} · ${esc(xpModel(plan.model))}</b> · ${e ? esc(e.status) : run.running || run.paused ? 'pending' : 'not run'}
        ${e?.status === 'ok' ? ` · ${e.predict_ms_per_1k_rows} ms/1k · ${size(e.fold_bytes)} on first fold${e.meets_goals === false?' · outside goals':''}` : ''}
        <small>${esc([source,tags,notes].filter(Boolean).join(' · '))}</small></div>`;
    }).join('')}</details>`;
}

const textRead = {words:'Words',characters:'Pieces of words',embeddings:'Meaning'};
// Free text a plan can read, which older runs left out altogether.
const textInputs = profile => profile.text || [];

const xpSettings = plan => plan.members ? plan.members.map(m=>Math.round(100*m.weight)+'% '+xpModel(m.plan.model)).join(' + ')
  : ([...(plan.network ? [networkText(plan.network)] : []), ...Object.entries(plan.hyperparams).map(([k,v])=>k+'='+(Number.isInteger(v) ? v : +Number(v).toPrecision(3)))].join(', ') || 'Defaults')
    + (plan.encode_text && plan.model!=='transformer' ? ' · text as '+textRead[plan.encode_text].toLowerCase() : '')
    + (plan.features?.length ? ' · with '+plan.features.map(f=>f.name).join(', ') : '');

const xpBlank = (profile, plan) => ({source:'',notes:'',tags:'',plan:{hyperparams:{},scale:'none',encode_categorical:'onehot',
  impute_numeric:'median',rationale:'',drop_columns:[...profile.excluded],...(textInputs(profile).length?{encode_text:'words'}:{}),...plan}});

const xpEngine = plan => plan.model==='transformer' ? engineNote('text') : plan.encode_text==='embeddings' ? engineNote('embeddings') : '';
function xpEditor(run,d) {
  const item = d.queue.candidates[d.index], p = item.plan;
  if (p.members) return `<section class="xp-editor">
    <header><h2>${d.index ? 'Candidate #'+(d.index+1) : 'Baseline'} </h2>
    <div class="actions">${xpButton('python','Edit in Python')}${xpButton('pin','Pin as baseline',!d.index)}${xpButton('remove','Remove',d.queue.candidates.length===1)}</div></header>
    <p class="dim">${item.source ? xpOrigin(item.source) : 'Manual configuration'}</p>
    <p>An ensemble runs as it was measured: ${esc(xpSettings(p))}. To change one of its models, queue that model from Candidate history and edit it there.</p></section>`;
  const models = Object.keys(experimentBounds).filter(k=> (k !== 'logreg' || run.profile.task === 'classification') &&
    (k !== 'transformer' || textInputs(run.profile).length) && (!run.profile.structured_split || !['stacking','blending'].includes(k)));
  const balancing = ['stacking','blending'].includes(p.model)?['none']:p.model==='knn'?
    ['none','oversample','undersample']:['none','weighted','oversample','undersample'];
  const opts = list => list.map(v=>[v,v]);
  return `<section class="xp-editor">
    <header><h2>${d.index ? 'Candidate #'+(d.index+1) : 'Baseline'} </h2>
    <div class="actions">${xpButton('python','Edit in Python')}${xpButton('duplicate','Duplicate')}${xpButton('pin','Pin as baseline',!d.index)}${xpButton('remove','Remove',d.queue.candidates.length===1)}</div></header>
    <p class="dim">${item.source ? xpOrigin(item.source) : 'Manual configuration'}</p>
    <div class="xp-fields">${xpSelect('Model','model',p.model,models.map(k=>[k,xpModel(k)]))}
      ${run.profile.task==='classification'? xpSelect('Class balance','balance',p.balance||'none',opts(balancing)):''}
      ${p.network ? '' : xpSelect('Scale','scale',p.scale,opts(['none','standard']))}
      ${xpSelect('Numeric imputation','impute_numeric',p.impute_numeric,opts(['median','mean']))}
      ${xpSelect('Categorical encoding','encode_categorical',p.encode_categorical,opts(['onehot','ordinal']))}
      ${p.encode_text && p.model!=='transformer' ? xpSelect('Read text as','encode_text',p.encode_text,Object.entries(textRead)):''}</div>
    ${p.model==='transformer' ? `<p class="dim">Trains a small English language model further on ${esc(textInputs(run.profile).filter(c=>!p.drop_columns.includes(c)).join(', '))}. Other inputs are written out beside the text. Expect about 25 seconds for each 1,000 short texts, times the epochs in max_iter, times the folds.</p>` : ''}
    <div id="xp-engine">${xpEngine(p)}</div>
    ${p.network ? `<h3>Network</h3>${networkEditor(p,run.profile)}<p class="dim">The network scales its own inputs${run.profile.task==='regression'?' and target':''}.</p>` : ''}
    <h3>Hyperparameters</h3><div class="xp-fields">${Object.entries(experimentBounds[p.model]).map(([key,[lo,hi,integer]])=>
      xpNumber(key,'hp.'+key,p.hyperparams[key],lo,hi,integer ? 1:'any', 'Default · '+lo+'–'+hi)).join('')}</div>
    <details><summary>Excluded features · <span id="xp-count">${p.drop_columns.length}</span></summary>
      <p class="dim">Checked columns are dropped. Required exclusions come from the parent’s data review.</p>
      <div class="xp-columns">${Object.keys(run.profile.columns).map(c=>`<label><input type="checkbox" data-drop-col="${esc(c)}" ${p.drop_columns.includes(c)?'checked':''} ${run.profile.excluded.includes(c)?'disabled':''}>${esc(c)}</label>`).join('')}</div></details>
    ${p.features?.length ? `<p class="dim">Also computes ${p.features.map(f=>esc(f.name+' ('+featureLabel(f)+')')).join(', ')}.</p>` : ''}
    <label>Hypothesis<textarea data-xp="rationale" rows="2">${esc(p.rationale)}</textarea></label>
    <div class="xp-fields"><label>Tags<input data-xp="tags" maxlength="500" value="${esc(item.tags)}" placeholder="e.g. fast, linear"></label>
    <label>Notes<input data-xp="notes" maxlength="4000" value="${esc(item.notes)}"></label></div></section>`;
}

function xpHistory(run,d) {
  const matches = d.history.filter(e => [e.label,candidateName(e),e.tags,e.notes,e.plan.rationale,e.dir].join(' ').toLowerCase().includes(d.search.toLowerCase()));
  const row = (e,i) => `<tr><td><b>${esc(candidateText(e))}</b><small>${esc(e.dir)} #${e.id}${e.tags ? ' · '+esc(e.tags) : ''}</small></td>
    <td title="${fmt(show(e.score,run.metric))}">${rounded(show(e.score,run.metric),leaderOf(run).score_std,1)}</td><td>${e.predict_ms_per_1k_rows}</td><td>${e.fold_bytes ? size(e.fold_bytes):'—'}</td>
    <td>${xpButton('copy','Queue',false,i)} ${xpButton('reference',e===d.ref?'Reference':'Pin',e===d.ref,i)} ${xpButton('compare','Compare',e===d.ref,i)}</td></tr>`;
  return `<p class="dim">Same project, dataset, target, metric and validation split. Pin a reference to compare paired folds.</p>
    <div class="ev-scroll"><table><thead><tr><th>Candidate</th><th>${esc(metricName(run.metric))}</th><th>ms/1k</th><th>Fold size</th><th>Actions</th></tr></thead>
    <tbody>${matches.map(e=>row(e,d.history.indexOf(e))).join('')}</tbody></table>
    ${matches.length?'':'<p>No matching candidates.</p>'}</div>
    ${d.compare ? `<h3>${esc(d.compare.dir)} #${d.compare.id} vs ${esc(d.ref.dir)} #${d.ref.id}</h3>${renderCompare(d.compare,d.ref,run.metric)}` : ''}`;
}

function experimentAncestry(run) {
  const byDir = new Map(projectRuns().map(r=>[r.dir,r]));
  const chain = [], seen = new Set();
  for (let dir=run.dir; dir && byDir.has(dir) && !seen.has(dir); dir=byDir.get(dir).parent) {
    seen.add(dir);
    chain.unshift(dir===run.dir ? 'Reference run' :
      `<button type="button" class="link" data-action="open-run" data-dir="${esc(dir)}">${esc(dir)}</button>`);
  }
  return chain.join(' → ');
}

function pythonExperiments(d) {
  const {files=[],results=[]}=d.components||{};
  const table=results.map(r=>{
    const signed=v=>fmt(r.reference==null?v:show(v,r.metric));
    return [esc(r.module)+'<small>'+esc(r.version.slice(0,10))+'</small>',esc(r.components.join(', ')),
      esc(r.metric),signed(r.score),r.reference==null?'—':signed(r.reference),r.fold_scores.map(signed).join(' · '),
      xpButton('component-files','Files',false,r.key)+xpButton('component-package','Package as run',!r.components.some(k=>k!=='scorer'),r.key)];
  });
  return `<section class="xp-local"><header><h2>Local Python experiments</h2>
    ${xpButton('template','New component in Code',d.testing)}</header>
    <p class="dim">Choose a saved .py file defining an estimator, transformer or sklearn scorer. The experiment uses the original development folds. Custom scores stay separate from the managed leaderboard.
    Package as run trains the saved file as a branch of this run, scored on the run’s own metric, so it can be compared, reproduced, registered and served. It runs that one file in MLAgent’s environment.</p>
    <div class="actions"><select id="xp-module" aria-label="Python component">${studioOptions(files.map(f=>[f.name,f.name]),d.module)}</select>
    ${xpButton('test-module',d.testing?'Evaluating…':'Evaluate Python',!files.length||d.testing)}
    ${d.testing?xpButton('stop-module','Stop'):''}</div>
    ${d.localError?`<p class="error" role="alert">${esc(d.localError)}</p>`:''}
    ${table.length?evTable(['Source','Components','Metric','CV','Reference','Folds','Evidence'],table):''}</section>`;
}

function renderExperiments(run) {
  const d = run.studio, q = d.queue, starting = d.busy || labState().busy==='approve';
  const best = show(leaderOf(run).score,run.metric);
  const met = q.score_target!=null && (lowerIsBetter(run.metric) ? best<=q.score_target : best>=q.score_target);
  return `<div class="evaluation xp">
    <p class="dim xp-intro">${run.validation.folds} folds · Branch path · ${experimentAncestry(run)}</p>
    ${d.error ? `<p class="error" role="alert">${esc(d.error)}</p>` : ''}
    <form id="xp-form" ${starting ? 'inert':''}>
      <div class="xp-layout"><section class="xp-list"><header><h2>Queue · ${q.candidates.length}</h2>${xpButton('add','+ New')}</header>
        ${q.candidates.map(({plan,tags,source},i)=>`<button type="button" class="xp-entry" data-action="xp-edit" data-index="${i}" aria-pressed="${i===d.index}">
          <small>${i ? (/ proposal /.test(source) ? 'Suggested' : 'Candidate')+' #'+(i+1) : 'Pinned baseline'}</small><b>${esc(xpModel(plan.model))}</b>
          <small>${esc(xpSettings(plan))}${tags ? ' · '+esc(tags):''}</small></button>`).join('')}
        <div class="actions">${xpButton('up','Move up',d.index<2)}${xpButton('down','Move down',!d.index || d.index===q.candidates.length-1)}</div>
      </section>${xpEditor(run,d)}</div>
      <h2>Run settings</h2><div class="xp-fields">
        ${xpSelect('Parallel candidates','workers',q.workers,[['1','One at a time'],['2','Two at a time']])}
        ${xpNumber('Budget in seconds','budget',d.budget,10,86400,1)}
        ${xpNumber('Stop at CV '+metricName(run.metric)+(lowerIsBetter(run.metric)?' ≤':' ≥'),'score_target',q.score_target,-1e100,1e100,'any')}
        ${xpNumber('Max ms per 1,000 rows','latency_ms',q.latency_ms,0.000001,1000000,'any')}
        ${xpNumber('Max model size in MB','size_mb',q.size_mb,0.000001,1000000,'any')}</div>
      <p class="dim">The best score within size and speed limits wins. The CV target stops the queue after a qualifying batch. Estimates use the first fold and can vary with parallelism. If none qualify, the best score wins. New models join this run and its winner is picked again. Models it already has are skipped.</p>
      ${met ? '<p class="note">The reference already meets this target, so no other candidate trains.</p>' : ''}
      <div class="ev-controls"><button class="btn primary" ${starting ? 'disabled':''}>Run queue</button>
      <span class="dim">${state.live?.running ? 'Starts when the current run finishes' : 'The current winner stays in use until it finishes'}</span></div>
    </form>
    ${pythonExperiments(d)}
    <header><h2>Candidate history</h2><input type="search" id="xp-search" placeholder="Search models, tags or notes" value="${esc(d.search)}"></header>
    <section id="xp-history">${xpHistory(run,d)}</section></div>`;
}

function bindExperiments() {
  const current = () => xpRun().studio;
  const persist = () => xpSave(xpRun());
  const shown = run => state.view==='lab' && xpRun()===run;
  function label(item) {
    main.querySelector('.xp-entry[aria-pressed=true] small:last-child').textContent = xpSettings(item.plan) + (item.tags?' · '+item.tags:'');
  }
  function update(index) {
    const d = current();
    d.index = index;
    d.error = '';
    persist();
    render();
  }
  const showQueue = () => main.querySelector('.xp-layout').scrollIntoView({block:'start',behavior:'instant'});
  function append(item) {
    const d = current();
    if (d.queue.candidates.length>=200) return alert('A queue supports up to 200 candidates.');
    d.queue.candidates.push(item);
    update(d.queue.candidates.length-1);
    showQueue();
  }
  function move(to) {
    const d = current(), items = d.queue.candidates;
    items.splice(to,0,...items.splice(d.index,1));
    update(to);
  }
  Object.assign(actions, {
    // From a run, its tab or the workflow on Home. The page then adds to that run.
    async experiments(el) {
      const d = labState(), dir = el?.dataset?.dir || state.run?.dir;
      selectReference(labParents().find(r=>r.dir===dir));
      d.draft.dir = dir;
      d.tab = 'plan';
      await openTab('lab');
      await d.loading;
      return xpRun()?.dir===dir && state.view==='lab' ? xpRun() : null;
    },
    // The way in from a run's results. A network already in the queue is reopened, so pressing it twice adds one.
    async 'design-network'(el) {
      const run = await actions.experiments(el);
      if (!run || run.studio.busy) return;
      const d = run.studio, p = run.profile;
      const at = d.queue.candidates.findIndex(c=>c.plan.network);
      if (at<0) append(xpBlank(p,{model:'mlp',network:newNetwork(p.n_rows,p.structured_split)}));
      else { update(at); showQueue(); }
    },
    async 'xp-python'() {
      const d=current(), owner=desk(), dir=xpRun().dir;
      const plan=structuredClone(d.queue.candidates[d.index].plan);
      await openTab('code');
      await owner.code.ready;
      await owner.code.dispatch('pipeline',{dir,plan});
    },
    async 'xp-from-code'(dir,plan,name) {
      const row=projectRuns().find(r=>r.dir===dir && r.winner && r.status==='completed');
      if (!row) throw Error('The pipeline reference is unavailable in this project.');
      experimentBounds ??= await api.experimentOptions();
      if (typeof plan.model!=='string' || !(Object.hasOwn(experimentBounds,plan.model) || Array.isArray(plan.members)) ||
          !plan.hyperparams || typeof plan.hyperparams!=='object' || Array.isArray(plan.hyperparams) ||
          !Object.values(plan.hyperparams).every(Number.isFinite) || (plan.model==='mlp' ? !validNetwork(plan.network) : plan.network) ||
          !Array.isArray(plan.drop_columns) || !plan.drop_columns.every(c=>typeof c==='string')) throw Error('Check the JSON model, network, hyperparameters and exclusions.');
      if (await actions.experiments({dataset:{dir}})) {
        append({plan,source:name,tags:'Python plan',notes:'Copied JSON settings only. Python overrides stay in the script.'});
      }
    },
    async 'xp-template'() {
      const owner=desk(), task=xpRun().profile.task;
      await openTab('code');
      await owner.code.ready;
      await owner.code.dispatch('template',task);
    },
    'xp-component-files':el=>api.developer(project.id,{action:'component-folder',dir:xpRun().dir,key:el.dataset.index}),
    'xp-stop-module':()=>api.developer(project.id,{action:'stop-component'}),
    async 'xp-component-package'(el) {
      const run=xpRun(), d=current(), owner=project.id;
      if(!confirm('Train this saved Python file as a new run with your local permissions? Only package code you trust.')) return;
      d.localError='';
      try {
        const {dir,queue,queued}=await api.experimentPackage(owner,run.dir,el.dataset.index);
        recordWork('run',dir,'Packaged local Python · '+queue.candidates[0].source,threadOwner(owner));
        launched({dir,queued,project:owner,planner:'manual',queue,target:run.target,data:run.data,status:'Checking the parent dataset'});
        if(shown(run)) await openTab(runKey(dir));
        else renderRuns();
      } catch(err) { d.localError=errText(err); if(shown(run)) render(); }
    },
    async 'xp-test-module'() {
      const run=xpRun(),d=current(),id=project.id;
      const file=d.components.files.find(f=>f.name===$('xp-module').value);
      if(!file||d.testing||!confirm('Run '+file.name+' with your local permissions? Only run code you trust.')) return;
      d.testing=true;d.localError='';d.module=file.name;
      const updateLocal=()=>{
        const section=shown(run)&&main.querySelector('.xp-local');
        if(section) section.outerHTML=pythonExperiments(d);
      };
      updateLocal();
      try { d.components=await api.developer(id,{action:'evaluate-component',dir:run.dir,...file}); }
      catch(err) { d.localError=errText(err); }
      finally {d.testing=false;updateLocal();}
    },
    'xp-edit': el => update(Number(el.dataset.index)),
    'xp-pin': () => move(0),
    'xp-up': () => move(current().index-1),
    'xp-down': () => move(current().index+1),
    'xp-add': () => append(xpBlank(xpRun().profile,{model:'hist_gbdt'})),
    'xp-duplicate': () => append(structuredClone(current().queue.candidates[current().index])),
    'xp-copy'(el) {
      const e = current().history[el.dataset.index], item = xpItem(e.dir,e);
      item.plan.drop_columns = [...new Set([...item.plan.drop_columns,...xpRun().profile.excluded])];
      append(item);
    },
    'xp-reference'(el) {
      const d = current();
      d.ref = d.history[el.dataset.index];
      d.compare = null;
      $('xp-history').innerHTML = xpHistory(xpRun(),d);
    },
    'xp-compare'(el) {
      const d = current();
      d.compare = d.history[el.dataset.index];
      $('xp-history').innerHTML = xpHistory(xpRun(),d);
      $('xp-history').querySelector('.detail').scrollIntoView({block:'nearest'});
    },
    'xp-remove'() {
      const d = current();
      d.queue.candidates.splice(d.index,1);
      update(Math.min(d.index,d.queue.candidates.length-1));
    },
    async 'xp-pause'() {
      const live = state.live;
      live.pausing = true;
      render();
      try { await api.experimentPause(live.dir); }
      catch (err) { live.pausing=false; live.error=errText(err); render(); }
    },
  });
  main.addEventListener('input', e => {
    const el = e.target, key = el.dataset.xp;
    if (el.id==='xp-search') {
      const d = current();
      d.search = el.value;
      $('xp-history').innerHTML = xpHistory(xpRun(),d);
      return;
    }
    if (!key && el.dataset.dropCol == null) return;
    const d = current(), item = d.queue.candidates[d.index], p = item.plan;
    const v = el.value;
    if (!key) {
      const c = el.dataset.dropCol;
      p.drop_columns = el.checked ? [...p.drop_columns,c] : p.drop_columns.filter(k=>k!==c);
      $('xp-count').textContent = p.drop_columns.length;
    } else if (key.startsWith('hp.')) {
      if (v==='') delete p.hyperparams[key.slice(3)];
      else p.hyperparams[key.slice(3)] = Number(v);
    } else if (key==='budget') d.budget = Number(v);
    else if (['workers','latency_ms','size_mb','score_target'].includes(key)) d.queue[key] = v ? Number(v) : null;
    else if (['notes','tags'].includes(key)) item[key]=v;
    else p[key]=v;
    if (key==='model') {
      p.hyperparams={};
      delete p.network;
      delete p.encode_text;
      if (v!=='transformer' && textInputs(xpRun().profile).length) p.encode_text='words';
      if (v==='mlp') Object.assign(p,{network:newNetwork(xpRun().profile.n_rows,xpRun().profile.structured_split),scale:'none'});
      if (['stacking','blending'].includes(v) || (v==='knn' && p.balance==='weighted')) p.balance='none';
      const original = d.history.find(h=>h.dir+' #'+h.id===item.source);
      if (original && original.plan.rationale===p.rationale) p.rationale='';
      update(d.index);
      return;
    }
    persist();
    label(item);
    if (key==='encode_text') $('xp-engine').innerHTML = xpEngine(p);
    const net = p.network && main.querySelector('network-editor');
    if (net) { net.setAttribute('inputs', networkInputs(xpRun().profile,p)); net.draw(); }
  });
  main.addEventListener('network', e => {
    if (!e.target.closest('#xp-form')) return;
    const d = current(), item = d.queue.candidates[d.index];
    item.plan.network = e.detail;
    persist();
    label(item);
  });
  main.addEventListener('submit', async e => {
    if (e.target.id!=='xp-form') return;
    e.preventDefault();
    const run = xpRun(), d = current(), owner = project.id, p = labPending();
    if (d.busy || labState().busy) return;
    for (const [i,{plan}] of d.queue.candidates.entries()) {
      const bad = Object.entries(plan.hyperparams).find(([key,v])=>{
        const [lo,hi,int] = experimentBounds[plan.model][key];
        return v<lo || v>hi || (int && !Number.isInteger(v));
      });
      if (bad || plan.drop_columns.length >= Object.keys(run.profile.columns).length) {
        update(i);
        d.error = bad ? 'Check '+bad[0]+' on candidate #'+(i+1) : 'Keep at least one input feature.';
        render(); main.scrollTop=0; return;
      }
    }
    const waits = d.queue.candidates.findIndex(c=>missingEngine(c.plan));
    if (waits>=0) {
      update(waits);
      d.error='Candidate #'+(waits+1)+' needs '+ENGINES[missingEngine(d.queue.candidates[waits].plan)].name+'. Install it in Settings, under Engines, or change the candidate.';
      render(); main.scrollTop=0; return;
    }
    d.error='';
    // A queue that holds suggestions is their approval, so the decision is saved with the run.
    if (p?.dir===run.dir && suggestionsLeft(p,run)) return sendLab('approve',{id:p.id,reason:labState().reason,queue:d.queue,budget:d.budget});
    d.busy=true;
    render();
    try {
      const {dir,queued,separate} = await api.experimentStart(owner,run.dir,d.queue,d.budget);
      recordWork('run',dir,'Experiments · '+plural(d.queue.candidates.length,'candidate'),threadOwner(owner));
      launched({dir,queued,separate,project:owner,planner:'manual',queue:d.queue,target:run.target,data:run.data,status:'Checking the parent dataset'});
      if (shown(run)) await openTab(runKey(dir));
      else renderRuns();
    } catch (err) { d.error=errText(err); }
    finally { d.busy=false; if (shown(run)) { render(); main.scrollTop=0; } }
  });
}
