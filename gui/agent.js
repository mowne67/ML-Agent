// Chat modes are guidance. Agent Lab proposals have a separate, typed approval path.
const assistantModes = {
  Ask:'Answer questions and explain trade-offs. Wait for an explicit request to make changes.',
  Explore:'Inspect data quality, relationships and missingness. Report evidence and limitations.',
  Plan:'Develop a testable strategy with validation and stopping criteria. Leave execution for approval in Agent Lab.',
  Build:'Help implement requested features and pipelines with fold-safe preprocessing.',
  Experiment:'Compare hypotheses and propose bounded experiments using Agent Lab. Do not launch training from chat.',
  Debug:'Diagnose out-of-fold errors, class imbalance, leakage and subgroup failures.',
  Review:'Independently audit the evidence, validation protocol and risks. Report findings without changing files.',
};
const assistantInstruction = () => 'Assistant mode '+$('chat-mode').value+'. '+assistantModes[$('chat-mode').value]+'\n';
const labFields = {dataset:'Dataset definitions', constraints:'Prediction-time constraints', risks:'Leakage risks',
  decisions:'Decisions and lessons', questions:'Open questions'};
const labProviders = [['offline','Offline rules'],['codex','Codex'],['claude','Claude Code'],['opencode','OpenCode'],['llm','OpenAI API']];
const labFocus = [['explore','Explore other models'],['refine','Tune the winner'],['speed','Try simpler models']];
function newLab(saved={memory:{},history:[],pending:{}}) {
  return {saved,tab:'plan',draft:{provider:'offline',focus:'explore',limit:3,budget:300},memory:{...saved.memory},reason:'',selected:null};
}
const labState = () => desk().lab ??= newLab();
// Each research thread reviews its own proposal.
const labPending = (d = desk()) => (d.lab ??= newLab()).saved.pending[researchId(d)] || null;
const labParents = () => projectRuns().filter(r=>r.winner && r.status==='completed' && r.data && r.datasetId);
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
  const p = labPending();
  return p ? JSON.stringify({objective:p.objective,parent:p.dir,metric:p.metric,baseline:p.cv,proposed:p.plans}).slice(0,4000) :
    'Agent Lab. Only validation scores should inform planning. Ask which goal to pursue if unclear.';
}
function labSetup(d) {
  const runs = labParents(), f = d.draft;
  if (!runs.length) return `<h2>Start with a baseline</h2><p>Train a first model to establish the dataset, metric and validation folds. Agent Lab will use this evidence to propose the next experiments.</p>
    <button class="btn primary" data-action="choose-task" data-task="supervised">Set up a run</button>`;
  const r = runs.find(r=>r.dir===f.dir) || runs.find(r=>r.dir===researchFocus().run) || runs[0];
  f.dir=r.dir;
  const select = (key,label,items)=>`<label>${label}<select name="${key}">${studioOptions(items,f[key])}</select></label>`;
  return `<form id="lab-plan"><label>Research objective<textarea name="objective" required maxlength="1000" rows="2" placeholder="What should the next experiments improve?">${esc(f.objective ?? project.goal)}</textarea></label>
    ${select('dir','Reference run',runs.map(r=>[r.dir,tableName(r)+' · '+r.target+' · '+runName(r)+' · '+when(r.mtime)]))}
    <div class="lab-reference"><span>Reference CV <b>${fmt(r.winner.score)} ${esc(metricName(r.metric))}</b></span>
    <span>${lowerIsBetter(r.metric)?'Lower':'Higher'} is better</span><button type="button" class="link" data-action="open-run" data-dir="${esc(r.dir)}">Inspect run ↗</button></div>
    <div class="lab-grid">${select('provider','Planner',labProviders)}${select('focus','Strategy',labFocus)}</div>
    <div class="lab-grid">
      <label>New candidates<input name="limit" type="number" required min="1" max="5" value="${esc(f.limit)}"></label>
      <label>Training budget (seconds)<input name="budget" type="number" required min="10" max="86400" value="${esc(f.budget)}"></label>
      <label>Stop at CV ${esc(metricName(r.metric))} ${lowerIsBetter(r.metric)?'≤':'≥'}<input type="number" step="any" name="score_target" value="${esc(f.score_target)}" placeholder="Optional"></label></div>
    <p class="dim">${f.provider==='offline'?'Offline rules use the strategy, prior experiments and score target. Choose an AI planner to interpret written instructions.':'The selected provider receives the objective, saved memory, recent decisions, schema and validation summaries. Each requested candidate can incur a planner call and associated costs.'}</p>
    <button class="btn primary">Generate proposal</button> <span class="dim">Review before training</span></form>`;
}
function labReview(d,p) {
  const label = plan=>[xpModel(plan.model),...Object.entries(plan.hyperparams).map(([k,v])=>k+'='+v)].join(' · ');
  const valid = labParents().some(r=>r.dir===p.dir);
  return `<form id="lab-decision"><h2>${esc(p.objective)}</h2>
    <p class="dim">${esc(labProviders.find(([k])=>k===p.provider)?.[1] || 'Proposed by the assistant')} · ${p.measured} prior scores · ${p.failed} rejected or failed · ${p.folds} folds</p>
    <div class="lab-reference"><b>Baseline · ${esc(label(p.baseline))}</b><span>${esc(metricName(p.metric))} ${fmt(p.cv)}</span>
      ${valid ? `<button type="button" class="link" data-action="open-run" data-dir="${esc(p.dir)}">Inspect run ↗</button>` : 'Reference unavailable'}</div>
    <p>Target column <b>${esc(p.target)}</b> · Required exclusions ${esc(p.excluded.join(', ') || 'none')}</p>
    ${p.plans.map((plan,i)=>`<article><label><input type="checkbox" name="include" value="${i}" ${!d.selected || d.selected.includes(i)?'checked':''}><strong>${esc(label(plan))}</strong></label>
      <p>${esc(plan.rationale || 'No hypothesis supplied.')}</p>
      <small>${esc(planDiff(p.baseline,plan).join(' · '))}</small>
      <details><summary>Pipeline settings</summary><pre>${esc(JSON.stringify(plan,null,2))}</pre></details></article>`).join('')}
    ${p.skipped.length ? `<details><summary>Skipped suggestions · ${p.skipped.length}</summary><p>${esc(p.skipped.join(' • '))}</p></details>`:''}
    ${p.score_target!=null && (lowerIsBetter(p.metric)?p.cv<=p.score_target:p.cv>=p.score_target) ? '<p class="note">The reference already meets your target. No new candidates will train.</p>':''}
    <p>Autopilot trains the selected candidates in the reference run, in order. It checks the ${p.budget} s budget between candidates${p.score_target==null?'':' and stops at CV '+(lowerIsBetter(p.metric)?'≤ ':'≥ ')+esc(p.score_target)}. The winner is picked again from all its models.</p>
    <label>Decision note<input name="reason" maxlength="500" placeholder="Optional rationale for future planning" value="${esc(d.reason)}"></label>
    <div class="lab-actions"><button class="btn primary" ${valid?'':'disabled'}>Approve and run</button>
      <button class="btn" type="button" data-action="lab-reject">Reject plan</button>
      <button class="btn quiet" type="button" data-action="lab-review">Ask for review</button></div></form>`;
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
  const d=labState(), p=labPending();
  if (d.saved.loadError) return '<div class="page lab"><h1>Agent Lab</h1><p role="alert">Cannot read this project’s Agent Lab file in runs/.workspace. Restore the file and reopen the app.</p></div>';
  const tabs=[['plan',p?'Review proposal':'New goal'],['memory','Project memory'],['history','Decisions · '+d.saved.history.length]];
  return `<div class="page lab"><header class="head"><div><h1>Agent Lab</h1><p class="dim">${esc(project.name)} · Plan and review experiments against a saved baseline.</p></div>
    <button class="btn" data-action="edit-project">Edit project brief</button></header>
    <nav class="studio-sections" aria-label="Agent Lab tools">${tabs.map(([key,label])=>`<button data-action="lab-tab" data-key="${key}" aria-pressed="${key===d.tab}">${label}</button>`).join('')}</nav>
    ${d.error?`<p class="error" role="alert">${esc(d.error)}</p>`:''}
    ${d.notice&&d.noticeTab===d.tab?`<p role="status">${esc(d.notice)}</p>`:''}
    ${d.busy ? `<p class="busy">Working…</p>${d.busy==='plan'?'<button data-action="lab-cancel" class="btn">Cancel planning</button>':''}` :
      d.tab==='plan' ? (p ? labReview(d,p) : labSetup(d)) : d.tab==='history' ? labHistory(d) :
      `<form id="lab-memory"><h2>${esc(project.goal || 'Project memory')}</h2>
      <p class="dim">Saved notes follow this project across sessions and are included in assistant messages and AI planning. Leave out secrets.</p>
      ${Object.entries(labFields).map(([k,v])=>`<label>${v}<textarea rows="2" name="${k}" maxlength="900">${esc(d.memory[k])}</textarea></label>`).join('')}
      <button class="btn primary">Save memory</button></form>`}</div>`;
}
function bindLab() {
  const mode=$('chat-mode');
  mode.innerHTML=studioOptions(Object.keys(assistantModes).map(k=>[k,k]),prefs.mode || 'Ask');
  mode.onchange=()=>{ prefs.mode=mode.value; remember('mlagent.chat',prefs); };
  async function send(action,options) {
    const owner=project.id,d=labState(), target=threadOwner();
    if (d.busy) return;
    d.busy=action; d.error=d.notice=''; render(); renderChat();
    try {
      const {state:saved,launch}=await api.agentLab(owner,{action,thread:target.id,...options});
      d.saved=saved;
      const made=saved.pending[target.id];
      if (action==='plan' && made) recordWork('plan',made.id,'Review plan · '+made.objective,target);
      if (action==='reject') recordWork('plan',options.id,'Plan rejected · View decisions',target);
      if (action!=='memory') { d.reason=''; d.selected=null; }
      if (action==='memory') { d.notice='Project memory saved.'; d.memory={...saved.memory}; }
      else if (action==='reject') d.notice='Decision saved. You can revise the goal and propose again.';
      else d.tab='plan';
      d.noticeTab=d.tab;
      if (launch) {
        d.tab='history';
        recordWork('run',launch.dir,'Approved plan · Training',target);
        launched({...launch,threadOwner:target,project:owner,planner:'manual',status:'Checking the parent dataset'});
        if (project.id===owner) await openTab(runKey(launch.dir));
      }
    } catch(err) { d.error=errText(err); }
    finally {
      d.busy='';
      if (project.id===owner) {
        renderResearch(); renderChat();
        if (state.view==='lab') { render(); main.scrollTop=0; }
        else {
          $('lab-badge').textContent=labPending()?'Review':'';
          if (state.view==='project') main.innerHTML=overview();
          renderRuns();
        }
      }
    }
  }
  Object.assign(actions,{
    lab:()=>openTab('lab'),
    'lab-run'(){const d=labState();d.tab='plan'; d.draft.dir=state.run.dir; d.draft.score_target=''; openTab('lab');},
    'lab-next'(el){
      const d=labState(), h=d.saved.history.find(h=>h.id===el.dataset.id);
      d.draft={dir:h.run,provider:h.provider,objective:h.objective,focus:h.focus,limit:h.limit,budget:h.budget,score_target:h.score_target};
      d.tab='plan'; render(); main.scrollTop=0;
    },
    'lab-tab'(el){const d=labState();d.tab=el.dataset.key;d.notice=d.error='';render();},
    'lab-reject'(){const d=labState();send('reject',{id:labPending().id,reason:d.reason});},
    'lab-cancel'(){api.agentLab(project.id,{action:'cancel'});},
    'lab-review'(){mode.value='Review'; showChat(true); if (!chatInput.value.trim()) chatInput.value='Review this pending plan for leakage, redundant candidates and misleading validation. Do not run it.';chatInput.focus();},
  });
  document.addEventListener('input',e=>{
    const el=e.target;
    if (!el.form || !el.form.id.startsWith('lab-')) return;
    const d=labState();
    if (el.form.id==='lab-memory') {
      d.memory[el.name]=el.value;
      d.notice='';
      main.querySelector('.lab [role=status]')?.remove();
    }
    if (el.form.id==='lab-plan') {
      d.draft[el.name]=el.value;
      if (el.name==='dir') { d.draft.score_target=''; selectReference(labParents().find(r=>r.dir===el.value)); }
      if (['provider','dir'].includes(el.name)) render();
    }
    if (el.form.id==='lab-decision') {
      d.reason=el.form.elements.reason.value;
      d.selected=new FormData(el.form).getAll('include').map(Number);
    }
  });
  document.addEventListener('submit',e=>{
    if (!e.target.id.startsWith('lab-')) return;
    e.preventDefault();
    const form=new FormData(e.target);
    if (e.target.id==='lab-memory') return send('memory',{memory:Object.fromEntries(form)});
    if (e.target.id==='lab-decision') return send('approve',{id:labPending().id,reason:form.get('reason'),selected:form.getAll('include').map(Number)});
    const f=Object.fromEntries(form);
    send('plan',{...f,budget:Number(f.budget),limit:Number(f.limit),score_target:f.score_target===''?null:Number(f.score_target)});
  });
}
