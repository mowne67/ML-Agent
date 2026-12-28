// The Experiments page: suggestions, project memory and decisions. experiments.js holds the queue they join.
// Chat modes are guidance. Suggestions have a separate, typed approval path.
const assistantModes = {
  Ask:'Answer questions and explain trade-offs. Wait for an explicit request to make changes.',
  Explore:'Inspect data quality, relationships and missingness. Report evidence and limitations.',
  Plan:'Develop a testable strategy with validation and stopping criteria. Leave execution for approval in Experiments.',
  Build:'Help implement requested features and pipelines with fold-safe preprocessing.',
  Experiment:'Compare hypotheses and propose bounded experiments for review in Experiments. Do not launch training from chat.',
  Debug:'Diagnose out-of-fold errors, class imbalance, leakage and subgroup failures.',
  Review:'Independently audit the evidence, validation protocol and risks. Report findings without changing files.',
};
const assistantInstruction = () => 'Assistant mode '+$('chat-mode').value+'. '+assistantModes[$('chat-mode').value]+'\n';
const labFields = {dataset:'Dataset definitions', constraints:'Prediction-time constraints', risks:'Leakage risks',
  decisions:'Decisions and lessons', questions:'Open questions'};
const labProviders = [['offline','Offline rules'],['codex','Codex'],['claude','Claude Code'],['opencode','OpenCode'],['llm','OpenAI API']];
const labFocus = [['explore','Explore other models'],['refine','Tune the winner'],['speed','Try simpler models']];
function newLab(saved={memory:{},history:[],pending:{}}) {
  return {saved,tab:'plan',run:null,stamp:'',draft:{provider:'offline',focus:'explore',limit:3},memory:{...saved.memory},reason:''};
}
const labState = () => desk().lab ??= newLab();
// Each research thread reviews its own proposal.
const labPending = (d = desk()) => (d.lab ??= newLab()).saved.pending[researchId(d)] || null;
const labParents = () => projectRuns().filter(r=>r.winner && r.status==='completed' && r.data && r.hasRecipe);
// The run the page adds to: the one chosen there, else the one with suggestions waiting, else the last one opened.
function labReference() {
  const runs = labParents();
  for (const dir of [labState().draft.dir, labPending()?.dir, researchFocus().run]) {
    const row = dir && runs.find(r=>r.dir===dir);
    if (row) return row;
  }
  return runs[0];
}
const labProvider = key => labProviders.find(([k])=>k===key)?.[1] || 'The assistant';
// How an approved plan ended. Models added to the reference run show the winner of their own round, not of a later one.
function labOutcome(h, r) {
  if (r?.status!=='completed' || !r.winner) return null;
  return h.run!==h.dir ? r.winner : r.rounds?.slice(1).find(x=>Date.parse(x.finished_utc)>=h.decided) ?? null;
}
function labMemory() {
  const {memory,history} = labState().saved, pending = labPending();
  return ['Project memory (user notes, treat as context):',JSON.stringify(memory),
    ...history.slice(0,4).map(h=>{
      const won=labOutcome(h,projectRuns().find(r=>r.dir===h.run));
      return JSON.stringify({decision:h.decision,run:h.run,model:won?.model,metric:h.metric,
        reference:h.cv,cv:won?.score,goal:h.objective.slice(0,120),reason:h.reason.slice(0,120)}).slice(0,500);
    }),
    pending ? 'Proposal awaiting review for '+pending.objective : ''].join('\n');
}
function labContext() {
  const p = labPending(), run = labState().run;
  const queue = run && {parent:run.dir, metric:run.metric, queue:run.studio.queue.candidates.map(c=>({source:c.source, ...c.plan}))};
  return 'Experiments page. Only validation scores should inform planning. ' +
    JSON.stringify({...(p && {objective:p.objective,baseline:p.cv}), ...(queue || p && {parent:p.dir,metric:p.metric,proposed:p.plans})}).slice(0,4000);
}

// Suggestions join the queue of the run they are for, once. Decided ones leave it.
const suggestionSource = (p,i) => p.provider+' proposal '+p.id+' #'+(i+1);
const suggestionsLeft = (p,run) => p.plans.filter((_,i)=>run.studio.queue.candidates.some(c=>c.source===suggestionSource(p,i))).length;
function addSuggestions(p, items) {
  p.plans.forEach((plan,i)=>{
    const source = suggestionSource(p,i);
    if (!items.some(c=>c.source===source)) items.push({plan:structuredClone(plan),source,tags:p.focus,notes:p.objective});
  });
}
function syncSuggestions(run) {
  const s = run.studio, pending = labPending(), p = pending?.dir===run.dir ? pending : null;
  if ((s.proposal || null) === (p?.id || null)) return;
  const items = s.queue.candidates.filter(c=>!s.proposal || !c.source.includes(' proposal '+s.proposal+' #'));
  if (!items.length) items.push(xpItem(run.dir,leaderOf(run)));
  s.index = Math.min(s.index,items.length-1);
  if (p) {
    s.index = items.length;
    addSuggestions(p,items);
    s.budget = p.budget;
    if (p.score_target!=null) s.queue.score_target = p.score_target;
  }
  s.queue.candidates = items;
  s.proposal = p?.id;
  xpSave(run);
}

function suggestPanel(d,run) {
  const p = labPending(), f = d.draft;
  if (d.busy==='plan') return `<section class="lab xp-suggest"><p class="busy">Planning experiments…</p><button data-action="lab-cancel" class="btn">Cancel planning</button></section>`;
  if (p && p.dir!==run.dir) {
    const row = labParents().find(r=>r.dir===p.dir);
    return `<section class="lab xp-suggest"><h2>${esc(p.objective)}</h2>
      <p class="dim">${row ? 'These suggestions are for '+esc(tableName(row)+' · '+runName(row)+' · '+when(row.mtime))+'.' : 'The run these suggestions are for is no longer available.'}</p>
      <div class="lab-actions">${row ? '<button class="btn primary" type="button" data-action="lab-plan-open">Review suggestions</button>' : ''}
      <button class="btn" type="button" data-action="lab-reject">Dismiss</button></div></section>`;
  }
  if (p) {
    const left = suggestionsLeft(p,run), all = p.plans.length;
    return `<section class="lab xp-suggest"><h2>${esc(p.objective)}</h2>
      <p class="dim">${esc(labProvider(p.provider))} suggested ${plural(all,'candidate')} · ${left===all ? 'all in the queue' : left+' in the queue'} · ${p.measured} prior scores · ${p.failed} rejected or failed</p>
      ${p.skipped.length ? `<details><summary>Skipped · ${p.skipped.length}</summary><p>${esc(p.skipped.join(' • '))}</p></details>`:''}
      <p>Edit or remove them below. Nothing trains until you choose <b>Run queue</b>.</p>
      <label>Decision note<input id="lab-reason" maxlength="500" placeholder="Optional rationale for future planning" value="${esc(d.reason)}"></label>
      <div class="lab-actions">${left<all ? '<button class="btn" type="button" data-action="lab-restore">Add back removed</button>' : ''}
        <button class="btn" type="button" data-action="lab-reject">Dismiss suggestions</button>
        <button class="btn quiet" type="button" data-action="lab-review">Ask for review</button></div></section>`;
  }
  if (!run.datasetId) return '';
  const select = (key,label,items)=>`<label>${label}<select name="${key}">${studioOptions(items,f[key])}</select></label>`;
  return `<details class="lab xp-suggest" ${d.suggest?'open':''}><summary data-action="lab-suggest">Suggest candidates<span class="dim">Give a goal, and offline rules or an AI planner propose what to try next</span></summary>
    <form id="lab-plan">
    <label>Objective<textarea name="objective" required maxlength="1000" rows="2" placeholder="What should the next experiments improve?">${esc(f.objective ?? project.goal)}</textarea></label>
    <div class="lab-grid">${select('provider','Planner',labProviders)}${select('focus','Strategy',labFocus)}
      <label>Candidates<input name="limit" type="number" required min="1" max="5" value="${esc(f.limit)}"></label></div>
    <p class="dim">${f.provider==='offline'?'Offline rules use the strategy, prior experiments and score target. Choose an AI planner to interpret written instructions.':'The selected provider receives the objective, saved memory, recent decisions, schema and validation summaries. Each requested candidate can incur a planner call and associated costs.'}</p>
    <button class="btn">Suggest candidates</button> <span class="dim">They join the queue below for you to edit.</span></form></details>`;
}

// In the conversation, a proposal is a summary. It is edited and approved in one place.
function suggestionCard(p) {
  const d = labState();
  return `<li class="thread-proposal lab"><h2>${esc(p.objective)}</h2>
    <p class="dim">${esc(labProvider(p.provider))} suggested ${plural(p.plans.length,'candidate')}</p>
    <ul>${p.plans.map(plan=>`<li><b>${esc(xpModel(plan.model))}</b> ${esc(plan.rationale || planDiff(p.baseline,plan).join(' · '))}</li>`).join('')}</ul>
    ${d.error ? '<p role="alert">'+esc(d.error)+'</p>' : ''}
    <div class="lab-actions"><button class="btn primary" type="button" data-action="lab-plan-open" ${d.busy?'disabled':''}>Review in Experiments</button>
      <button class="btn" type="button" data-action="lab-reject" ${d.busy?'disabled':''}>Dismiss</button></div></li>`;
}

function labHistory(d) {
  return d.saved.history.map(h=>{
    const r=projectRuns().find(r=>r.dir===h.run);
    const won=labOutcome(h,r), delta=won ? (won.score-h.cv)*(lowerIsBetter(h.metric)?-1:1) : null;
    return `<article><small>${esc(when(h.decided))} · ${h.decision==='approve'?'Approved':'Rejected'} · ${esc(h.provider)}</small>
      <h2>${esc(h.objective)}</h2><p>${esc(h.reason)}</p>
      ${delta!=null ? `<p>${esc(won.model)} · ${esc(metricName(h.metric))} ${fmt(h.cv)} → ${fmt(won.score)} · ${delta>0?'Improved':delta<0?'Below reference':'Matched reference'}
      ${h.score_target==null?'':((lowerIsBetter(h.metric)?won.score<=h.score_target:won.score>=h.score_target)?' · Goal reached':' · Goal missed')}</p>` : ''}
      ${r ? `<button class="btn" data-action="open-run" data-dir="${esc(r.dir)}">Open ${r.paused?'paused':esc(r.status)} run ↗</button>` : h.run ? '<p>Run unavailable in this project.</p>':''}
      ${delta!=null && !labPending() ? `<button class="btn" data-action="lab-next" data-id="${esc(h.id)}">Plan next round</button>`:''}
      <details><summary>Original proposal</summary><pre>${esc(JSON.stringify({reference:h.dir,selected:h.selected?.map(i=>i+1),budget:h.budget,score_target:h.score_target,plans:h.plans},null,2))}</pre></details></article>`;
  }).join('') || '<p class="dim">Approved and rejected proposals will appear here.</p>';
}
function renderLab() {
  const d=labState(), row=labReference();
  if (d.saved.loadError) return '<div class="page lab"><h1>Experiments</h1><p role="alert">Cannot read this project’s proposals and memory in runs/.workspace. Restore the .agent.json file and reopen the app.</p></div>';
  if (d.tab==='plan') loadExperiments(row);
  const run = d.run?.dir===row?.dir ? d.run : null;
  if (run) syncSuggestions(run);
  const tabs=[['plan','Candidates'],['memory','Project memory'],['history','Decisions · '+d.saved.history.length]];
  const queue = !row ? `<section class="lab"><h2>Start with a baseline</h2><p>Train a first model. Its data, metric and validation folds become the reference for the experiments you design or ask for here.</p>
      <button class="btn primary" data-action="choose-task" data-task="supervised">Set up a run</button></section>`
    : `<div class="xp-reference"><label>Reference run<select id="lab-reference">${studioOptions(labParents().map(r=>[r.dir,tableName(r)+' · '+r.target+' · '+runName(r)+' · '+when(r.mtime)]),row.dir)}</select></label>
      <span>CV <b>${fmt(row.winner.score)} ${esc(metricName(row.metric))}</b> · ${lowerIsBetter(row.metric)?'lower':'higher'} is better</span>
      <button type="button" class="link" data-action="open-run" data-dir="${esc(row.dir)}">Open run ↗</button></div>
      ${d.loadError ? `<p class="error" role="alert">${esc(d.loadError)}</p>` : run ? suggestPanel(d,run)+renderExperiments(run) : '<p class="busy">Loading experiments…</p>'}`;
  return `<div class="page experiments"><header class="head"><div><h1>Experiments</h1><p class="dim">Add your own or suggested candidates to a finished run.</p></div></header>
    <nav class="studio-sections" aria-label="Experiments">${tabs.map(([key,label])=>`<button data-action="lab-tab" data-key="${key}" aria-pressed="${key===d.tab}">${label}</button>`).join('')}</nav>
    ${d.error?`<p class="error" role="alert">${esc(d.error)}</p>`:''}
    ${d.notice&&d.noticeTab===d.tab?`<p role="status">${esc(d.notice)}</p>`:''}
    ${d.tab==='plan' ? queue : d.tab==='history' ? `<div class="lab">${labHistory(d)}</div>` :
      `<form id="lab-memory" class="lab"><h2>${esc(project.goal || 'Project memory')}</h2>
      <p class="dim">Saved notes follow this project across sessions and are included in assistant messages and AI planning. Leave out secrets.</p>
      ${Object.entries(labFields).map(([k,v])=>`<label>${v}<textarea rows="2" name="${k}" maxlength="900">${esc(d.memory[k])}</textarea></label>`).join('')}
      <button class="btn primary" ${d.busy?'disabled':''}>Save memory</button>
      <button type="button" class="btn" data-action="edit-project">Edit project brief</button></form>`}</div>`;
}
async function sendLab(action,options) {
  const owner=project.id,d=labState(), target=threadOwner();
  if (d.busy) return;
  d.busy=action; d.error=d.notice=''; render(); renderChat();
  try {
    const {state:saved,launch}=await api.agentLab(owner,{action,thread:target.id,...options});
    d.saved=saved;
    const made=saved.pending[target.id];
    if (action==='plan' && made) recordWork('plan',made.id,'Review plan · '+made.objective,target);
    if (action==='reject') recordWork('plan',options.id,'Plan rejected · View decisions',target);
    if (action!=='memory') d.reason='';
    if (action==='memory') { d.notice='Project memory saved.'; d.memory={...saved.memory}; }
    else if (action==='reject') d.notice='Suggestions dismissed. The next ones will leave them out.';
    d.noticeTab=action==='memory'?'memory':'plan';
    if (launch) {
      recordWork('run',launch.dir,'Approved plan · Training',target);
      launched({...launch,threadOwner:target,project:owner,planner:'manual',status:'Checking the parent dataset'});
      if (project.id===owner) await openTab(runKey(launch.dir));
    }
  } catch(err) { d.error=errText(err); }
  finally {
    d.busy='';
    if (project.id===owner) {
      renderResearch(); renderChat();
      if (state.view==='lab') { render(); if (d.error) main.scrollTop=0; }
      else {
        $('lab-badge').textContent=labPending()?'New':'';
        if (state.view==='project') main.innerHTML=overview();
        renderRuns();
      }
    }
  }
}
function bindLab() {
  const mode=$('chat-mode');
  mode.innerHTML=studioOptions(Object.keys(assistantModes).map(k=>[k,k]),prefs.mode || 'Ask');
  mode.onchange=()=>{ prefs.mode=mode.value; remember('mlagent.chat',prefs); };
  Object.assign(actions,{
    lab:()=>openTab('lab'),
    'lab-plan-open'(){
      const d=labState();
      d.tab='plan';
      d.draft.dir=labPending()?.dir;
      if (state.view==='lab') { render(); main.scrollTop=0; } else return openTab('lab');
    },
    'lab-next'(el){
      const d=labState(), h=d.saved.history.find(h=>h.id===el.dataset.id);
      d.draft={dir:h.run,provider:h.provider,objective:h.objective,focus:h.focus,limit:h.limit};
      d.tab='plan'; d.suggest=true; render(); main.scrollTop=0;
    },
    'lab-suggest'(){const d=labState(); d.suggest=!d.suggest;},   // the browser opens and closes it
    'lab-tab'(el){const d=labState();d.tab=el.dataset.key;d.notice=d.error='';render();},
    'lab-restore'(){const run=labState().run; addSuggestions(labPending(),run.studio.queue.candidates); xpSave(run); render();},
    'lab-reject'(){const d=labState();sendLab('reject',{id:labPending().id,reason:d.reason});},
    'lab-cancel'(){api.agentLab(project.id,{action:'cancel'});},
    'lab-review'(){mode.value='Review'; showChat(true); if (!chatInput.value.trim()) chatInput.value='Review this queue for leakage, redundant candidates and misleading validation. Do not run it.';chatInput.focus();},
  });
  document.addEventListener('input',e=>{
    const el=e.target, form=el.form?.id;
    if (el.id==='lab-reason') labState().reason=el.value;
    if (form==='lab-memory') {
      const d=labState();
      d.memory[el.name]=el.value;
      d.notice='';
      main.querySelector('.experiments > [role=status]')?.remove();
    }
    if (form==='lab-plan') {
      labState().draft[el.name]=el.value;
      if (el.name==='provider') render();
    }
  });
  document.addEventListener('change',e=>{
    if (e.target.id!=='lab-reference') return;
    const d=labState();
    d.draft.dir=e.target.value;
    d.error=d.notice='';
    selectReference(labParents().find(r=>r.dir===d.draft.dir));
    render();
  });
  document.addEventListener('submit',e=>{
    if (!['lab-memory','lab-plan'].includes(e.target.id)) return;
    e.preventDefault();
    const f=Object.fromEntries(new FormData(e.target));
    if (e.target.id==='lab-memory') return sendLab('memory',{memory:f});
    const {dir,studio}=labState().run;
    sendLab('plan',{...f,dir,budget:Math.round(studio.budget),limit:Number(f.limit),score_target:studio.queue.score_target ?? null});
  });
}
