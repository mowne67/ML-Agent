// Drafts stay with the run setup. Applying takes a copy, so later edits never change training silently.
const featureOps = {
  product:'Multiply', ratio:'Divide', sum:'Add', difference:'Subtract', log:'Log (1 + x)',
  bins:'Quantile bins', formula:'Python expression', missing:'Missing indicator', frequency:'Value frequency',
  length:'Text length', words:'Word count', similarity:'Text similarity', year:'Year', month:'Month', day:'Day of month',
  dayofweek:'Weekday (Monday = 0)', hour:'Hour', lag:'Lag', rolling:'Rolling mean',
};
const arithmetic = ['product','ratio','sum','difference'];
const pairedOps = [...arithmetic,'similarity'];
const numericOps = [...arithmetic,'log','bins','formula','lag','rolling'];
const featureSets = () => project.featureSets || [];
const newFeatureDraft = (recipe, parent = null) => ({
  recipe: structuredClone(recipe || { name:'My features', steps:[], keep:0 }),
  parent, op:'product', input:{}, error:'', preview:null, busy:false,
});
const featureDraft = () => state.form.featureDraft ??= newFeatureDraft(state.form.features);
const featureLabel = s => [featureOps[s.op], s.column, s.other, s.value, s.derived_only ? 'Raw '+s.column+' omitted' : null].filter(x=>x!=null).join(' · ');

function featureSummary(run) {
  const recipe = run.profile?.features;
  const others = projectRuns().filter(r => r.dir !== run.dir && r.winner && r.datasetId && r.datasetId === run.datasetId &&
    r.target === run.target && r.metric === run.metric && r.partitions?.validation && r.partitions.validation === run.partitions?.validation);
  const compare = run.importances?.length && others.length ? `<label>Compare input importance
    <select id="fe-compare"><option value="">Select a matching run…</option>${studioOptions(others.map(r=>[r.dir, when(r.mtime)+' · '+runName(r)]),'')}</select></label>
    <div id="fe-comparison"></div>` : '';
  if (!recipe && !compare) return '';
  return `<details class="xp-progress"><summary>${recipe ? esc(recipe.name)+' · '+plural(recipe.steps.length,'derived feature') : 'Compare input importance'}</summary>
    ${recipe ? recipe.steps.map(s=>`<div><b>${esc(s.name)}</b> · ${esc(featureLabel(s))}</div>`).join('') : ''}
    ${recipe?.keep ? `<p>Selected after encoding · ${esc(run.selectedFeatures?.join(', ') || (run.ensemble?.status === 'measured' && !run.running ? 'Each model in the ensemble selected its own' : 'Pending fit'))}</p>`:''}
    ${compare}</details>`;
}

function renderFeatures() {
  const f=state.form, d=featureDraft(), recipe=d.recipe, preview=d.preview;
  const library=featureSets().slice().reverse().map(s=>{
    const from=s.parent && featureSets().find(p=>p.id===s.parent);
    return `<div class="fe-saved"><button class="xp-entry" data-action="fe-load" data-id="${esc(s.id)}" aria-pressed="${s.id===d.parent}">
    <small>v${s.version} ${from ? '· from v'+from.version : ''}</small>
    <b>${esc(s.recipe.name)}</b><small>${plural(s.recipe.steps.length,'derived feature')}${s.recipe.keep ? ' · top '+s.recipe.keep : ''}</small></button>
    <button class="btn quiet icon" data-action="fe-delete" data-id="${esc(s.id)}" aria-label="Delete ${esc(s.recipe.name)} v${s.version}" title="Delete">×</button></div>`;
  }).join('');
  const head=`<header class="head"><div><h1>${f.review ? setupTitle(f) : 'Feature Engineering Studio'}</h1><p class="dim">${f.review ?
    esc(basename(f.data))+' · Predicting '+esc(f.target)+' · '+plural(f.review.dev_rows,'development row') :
    'Choose a target and check the data to see eligible inputs.'}</p></div>
    <button class="btn" data-action="choose-task" data-task="supervised">${f.review ? 'Back to setup' : 'Set up a run'}</button></header>
    ${f.review && f.task === 'supervised' ? setupProgress(f) : ''}`;
  if (!f.review) return `<div class="page xp">${head}<h2>Saved feature sets</h2>${library || '<p class="dim">Save a set to reuse it with another run in this project.</p>'}</div>`;
  const p=f.review.profile, op=d.op, input=d.input;
  // A date or text column that hardly repeats is left out, but its parts can be used.
  const partsOnly=c=>p.identifiers.includes(c)&&p.columns[c].kind&&!f.allow.has(c);
  const choices=Object.entries(p.columns).filter(([c,v])=>(!p.excluded.includes(c)||f.allow.has(c)||partsOnly(c)) &&
    (!numericOps.includes(op)||v.dtype==='numeric') && (op!=='similarity'||v.dtype!=='numeric')).map(([c])=>[c,c]);
  const pair=pairedOps.includes(op), history=['lag','rolling'].includes(op);
  const fields = `<label>Operation<select name="op">${studioOptions(Object.entries(featureOps),op)}</select></label>
    <label>Input<select name="column" required>${studioOptions(choices,input.column)}</select></label>
    ${pair?`<label>Second input<select name="other" required>${studioOptions(choices,input.other ?? choices[1]?.[0])}</select></label>`:''}
    ${history||op==='bins'?`<label>${op==='bins'?'Bins':'Observations'}<input type="number" required min="${history?1:2}" max="1000" name="value" value="${esc(input.value ?? (history?1:5))}"></label>`:''}
    ${op==='formula'?`<label>Expression<input name="value" required maxlength="180" placeholder="sqrt(x * x + 1)" value="${esc(input.value)}"></label>`:''}
    <label>Output name<input name="name" required maxlength="80" placeholder="New column" value="${esc(input.name)}"></label>`;
  return `<div class="page xp fe">${head}<div class="xp-layout" ${d.busy?'inert':''}>
    <aside class="xp-list"><h2>Saved sets</h2><button class="btn" data-action="fe-new">+ Blank set</button>
      ${library || '<p class="dim">Saved versions appear here. Edit any version to branch from it.</p>'}</aside>
    <section><h2>Feature set</h2><div class="xp-fields"><label>Name<input id="fe-name" maxlength="80" value="${esc(recipe.name)}"></label>
      <label>Keep top encoded features<input id="fe-keep" type="number" min="1" max="100000" placeholder="All" value="${recipe.keep||''}"></label></div>
      <p class="dim">Selection uses the training portion of each fold. Raw inputs are included by default.</p>
      ${recipe.steps.map((s,i)=>`<div class="fe-step"><span><b>${esc(s.name)}</b><small>${esc(featureLabel(s))}</small></span>
      <button class="link" data-action="fe-edit" data-index="${i}">Edit</button><button class="link" data-action="fe-remove" data-index="${i}">Remove</button></div>`).join('')}
      <form id="fe-step"><h3>${d.edit==null?'Add a transformation':'Edit transformation'}</h3><div class="xp-fields">${fields}</div>
      <label><input type="checkbox" name="derived_only" ${input.derived_only?'checked':''}> Use the first input only to compute features. Omit its raw values from the model.</label>
      ${choices.some(([c])=>partsOnly(c))?'<p class="note">Dates and text that hardly repeat are always used this way.</p>':''}
      ${history?`<p class="note">${f.use==='time'?'Use observations strictly before the input timestamp from the fitted training history. The clock must be supplied at prediction time.':'Choose future data and a time column in run setup first.'}</p>`:''}
      ${op==='formula'?'<p class="note">Use x, numbers, +, −, *, /, sqrt, abs and log1p. Invalid numeric results become missing.</p>':''}
      ${!choices.length?'<p class="note">No eligible inputs for this operation.</p>':''}
      <button class="btn" ${!choices.length||history&&f.use!=='time'?'disabled':''}>${d.edit==null?'Add feature':'Update feature'}</button>
      ${d.edit!=null?'<button class="btn quiet" type="button" data-action="fe-cancel">Cancel edit</button>':''}</form>
      <div class="actions"><button class="btn" data-action="fe-preview">Preview fold 1</button>
      <button class="btn primary" data-action="fe-apply">Save and use in run</button></div>
    </section></div>
    ${d.busy?'<p class="busy">Checking the first validation fold…</p>':''}
    ${d.error?`<p class="error" role="alert">${esc(d.error)}</p>`:''}
    ${preview?`<section id="fe-preview"><h2>Fold 1 · Before selection</h2><p class="dim">Fitted on ${preview.train} rows · Showing up to 10 of ${preview.validation} validation rows · Holdout excluded</p>
      ${preview.columns.length?evTable(preview.columns,preview.rows.map(row=>row.map(v=>v==null?'Missing':studioNum(v)))):''}</section>`:''}</div>`;
}

function bindFeatures() {
  function changeDraft(d) {
    d.error=''; d.preview=null; d.edit=null; d.input={}; render();
  }
  async function check(apply) {
    const f=state.form, d=featureDraft(), owner=project;
    if (d.busy) return;
    if (d.edit!=null || d.input.name?.trim()) { d.error='Add or update your feature first.'; render(); return; }
    if (!d.recipe.steps.length && !d.recipe.keep) { d.error='Add a feature or choose a selection count.'; render(); return; }
    d.busy=true; d.error=''; f.busy='features';
    const options={...runOptions(), features:d.recipe, allowed:[...f.allow]};
    render();
    try {
      const result=await api.review(options);
      d.preview=result.preview;
      if (apply) {
        const parent=owner.featureSets?.some(s=>s.id===d.parent) ? d.parent : null;   // it may have been deleted since
        const set=await api.saveFeatures(owner.id,d.recipe,parent);
        (owner.featureSets ??= []).push(set);
        f.features=structuredClone(set.recipe);
        recordWork('features',set.id,set.recipe.name+' · v'+set.version,threadOwner(owner.id));
        d.parent=set.id;
      }
    } catch(err) { d.error=errText(err); }
    finally { d.busy=false; f.busy=false; }
    if (f!==state.form) return;
    if (apply && !d.error && state.view==='features') chooseTask('supervised');
    else render();
    main.querySelector('#fe-preview, .fe .error, .setup-page [data-action=features]')?.scrollIntoView({block:'nearest'});
  }
  Object.assign(actions,{
    features:()=>openTab('features'),
    'fe-load':el=>{
      const set=featureSets().find(s=>s.id===el.dataset.id);
      state.form.featureDraft=newFeatureDraft(set.recipe,set.id);
      if (!state.form.review) { state.form.pendingSet=set; chooseTask('supervised'); } else render();
    },
    async 'fe-delete'(el) {
      const owner=project, set=featureSets().find(s=>s.id===el.dataset.id);
      if (!confirm(`Delete “${set.recipe.name} · v${set.version}”? Runs and setups that use it keep their own copy. This cannot be undone.`)) return;
      try { owner.featureSets=await api.deleteFeatures(owner.id,set.id); }
      catch(err) { return alert(errText(err)); }
      if (project===owner && state.view==='features') render();
    },
    'fe-new':()=>{state.form.featureDraft=newFeatureDraft(); render();},
    'fe-clear':()=>{state.form.features=null; state.form.featureDraft=null; render();},
    'fe-edit':el=>{
      const d=featureDraft(), edit=Number(el.dataset.index), step=d.recipe.steps[edit];
      Object.assign(d,{edit,op:step.op,input:{...step}}); render();
    },
    'fe-remove':el=>{const d=featureDraft(); d.recipe.steps.splice(Number(el.dataset.index),1); changeDraft(d);},
    'fe-cancel':()=>changeDraft(featureDraft()),
    'fe-preview':()=>check(false), 'fe-apply':()=>check(true),
  });
  main.addEventListener('input',e=>{
    if (state.view!=='features') return;
    const el=e.target, d=featureDraft();
    if (el.id==='fe-name') d.recipe.name=el.value;
    if (el.id==='fe-keep') { d.recipe.keep=Number(el.value); d.preview=null; }
    if (el.form?.id==='fe-step') d.input[el.name]=el.type==='checkbox'?el.checked:el.value;
  });
  main.addEventListener('change',async e=>{
    const el=e.target;
    if (el.id==='fe-compare') {
      const run=state.run, output=$('fe-comparison'), dir=el.value;
      output.textContent='';
      if (!dir) return;
      try {
        const other=await api.readRun(dir);
        if (el.value!==dir) return;
        const byColumn=list=>new Map((list||[]).map(r=>[r.column,r.importance]));
        const a=byColumn(run.importances), b=byColumn(other.importances);
        output.innerHTML=evTable(['Raw input','This winner','Other winner'],[...new Set([...a.keys(),...b.keys()])].map(c=>[esc(c),studioNum(a.get(c)),studioNum(b.get(c))]))+
          '<small>Permutation importance on raw inputs. A dash means the run did not report that input.</small>';
      } catch(err) { output.textContent=errText(err); }
    }
    if (el.form?.id==='fe-step' && el.name==='op') {
      const d=featureDraft(); d.op=el.value; delete d.input.value; render();
    }
  });
  main.addEventListener('submit',e=>{
    if (e.target.id!=='fe-step') return;
    e.preventDefault();
    const step=Object.fromEntries(new FormData(e.target)), d=featureDraft();
    const p=state.form.review.profile;
    if (step.derived_only || p.identifiers.includes(step.column)&&p.columns[step.column].kind&&!state.form.allow.has(step.column)) step.derived_only=true;
    step.name=step.name.trim();
    if (step.value && step.op!=='formula') step.value=Number(step.value);
    if (!step.name || state.form.columns.includes(step.name) || d.recipe.steps.some((s,i)=>i!==d.edit && s.name===step.name)) {
      d.error='Choose a unique output name.'; render(); return;
    }
    if (d.edit==null && d.recipe.steps.length>=32) {d.error='A set supports 32 derived features.'; render(); return;}
    d.recipe.steps[d.edit ?? d.recipe.steps.length]=step;
    changeDraft(d);
  });
}
