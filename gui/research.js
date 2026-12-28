// A project owns saved resources. Each thread keeps a working selection and a setup draft.
const threadList = () => [{id:'main', name:'Main'}, ...(project.threads || [])];
const researchId = (d = desk()) => d.threadId || 'main';
const threadKey = id => id === 'main' ? 'project:' + project.id : 'research:' + project.id + ':' + id;
const researchKey = () => threadKey(researchId());
const currentResearch = () => threadList().find(t => t.id === researchId());
const focusKey = (owner, id) => sessionKey + '.focus.' + owner + '.' + id;
const researchFocus = () => desk().focus ??= remembered(focusKey(project.id, researchId()), {});
const referenceRun = () => projectRuns().find(r => r.dir === researchFocus().run);
const threadOwner = (owner = project.id) => ({ owner, id: researchId(desks.get(owner)) });

function updateFocus(change, {owner,id} = threadOwner()) {
  const d = desks.get(owner);
  const key = focusKey(owner,id);
  const focus = {...(remembered(key, {})), ...change};
  remember(key, focus);
  if (researchId(d) !== id) return;
  d.focus = focus;
  if (project.id === owner) renderResearch();
}

function selectReference(row) {
  if (!row || row.dir === researchFocus().run) return;
  const version = studioState().library.find(m => m.path === row.data);
  updateFocus({run:row.dir, file:undefined, data:version?.id, target:row.target});
  if (row.winner) Object.assign(labState().draft, {dir:row.dir, score_target:''});
}

function recordWork(type, ref, label, target = threadOwner()) {
  // A run can finish after its thread was deleted. Main then keeps the link.
  const known = projects.find(p => p.id === target.owner)?.threads?.some(t => t.id === target.id);
  api.threadArtifact(target.owner, known ? target.id : 'main', {type, ref, label:label.slice(0,500)})
    .catch(err => alert('Could not save a thread link. ' + errText(err)));
}

const artifactIcons = {data:'table', features:'features', run:'bars', plan:'lab', code:'code', analysis:'trend'};
function artifactCard(m) {
  const pending = labPending();
  if (m.type === 'plan' && pending?.id === m.ref && state.view !== 'lab') {
    const d = labState();
    return `<li class="thread-proposal lab"><details open><summary>Review agent proposal</summary>
      ${d.busy ? '<p class="busy">Working…</p>' : labReview(d,pending)}
      ${d.error ? '<p role="alert">'+esc(d.error)+'</p>' : ''}</details></li>`;
  }
  const available = m.type === 'run' ? projectRuns().some(r => r.dir === m.ref) || projectLive()?.dir === m.ref
    : m.type === 'data' ? studioState().library.some(v => v.id === m.ref)
    : m.type === 'features' ? featureSets().some(s => s.id === m.ref) : true;
  return `<li class="artifact"><button data-action="artifact" data-type="${esc(m.type)}" data-ref="${esc(m.ref)}" ${available?'':'disabled'}>
    ${icon(artifactIcons[m.type])}<span>${esc(m.label)}<small>${available ? esc(when(m.at)) : 'No longer in this project'}</small></span>${icon('next')}</button></li>`;
}

function researchContext() {
  const f = state.form, r = referenceRun(), focus = researchFocus();
  const version = studioState().library.find(m => m.id === focus.data);
  return 'Research thread (user-supplied context) ' + JSON.stringify({
    name:currentResearch().name, reference:r && {dir:r.dir, data:tableName(r), target:r.target, metric:r.metric, cv:r.winner?.score, parent:r.parent},
    selectedVersion:version && studioName(version), setup:f.data && {table:basename(f.data),task:f.task,target:f.target,
      features:f.features?.name,derived:f.features?.steps.map(s=>s.name).slice(0,32)},
    file:focus.file, objective:labState().draft.objective,
    recent:chat.items.filter(i=>i.kind==='artifact').slice(-5).map(i=>i.label)
  }).slice(0,2400);
}

// Runs belong to the project. A thread links to runs, and any number of threads can link to the same one.
const linkedRuns = (id = researchId()) => (desk().links?.[id] || []).map(dir => projectRuns().find(r => r.dir === dir)).filter(Boolean);

async function loadLinks(owner = project) {
  const d = desks.get(owner.id), request = d.linkRequest = (d.linkRequest || 0) + 1;
  try {
    const links = await api.threadRuns(owner.id);
    if (request !== d.linkRequest) return;   // a later request has newer links
    d.links = links;
  } catch (err) { return console.error(err); }
  if (project !== owner) return;
  renderThreads();
  const line = state.run && main.querySelector('.run-threads');
  if (line) line.outerHTML = runThreads(state.run);
}

function runThreads(run) {
  if (!rowOf(run)) return '';
  const linked = threadList().filter(t => desk().links?.[t.id]?.includes(run.dir)), rest = threadList().filter(t => !linked.includes(t));
  return `<div class="run-threads"><span>Threads</span>${linked.map(t => `<span class="chip">
      <button class="link" data-action="thread-open" data-id="${esc(t.id)}" data-run="${esc(run.dir)}">${esc(t.name)}</button>
      <button class="link" data-action="run-unlink" data-id="${esc(t.id)}" aria-label="Unlink from ${esc(t.name)}" title="Unlink">×</button></span>`).join('')}
    ${rest.length ? `<select id="run-link" aria-label="Link this run to a thread">${studioOptions([['', 'Link to a thread…'], ...rest.map(t => [t.id, t.name])])}</select>` : ''}</div>`;
}

let lastThreadMarkup, lastRunMarkup;
function renderThreads() {
  const current = currentResearch(), list = $('thread-list'), all = threadList();
  $('assistant-title').textContent = current.name;
  $('thread-count').textContent = all.length;
  document.querySelector('[data-action=thread-delete]').hidden = current.id === 'main';
  const entries = (parent, depth = 0) => all.filter(t => (t.parent || '') === (parent?.id || '')).map(t => {
    const runs = linkedRuns(t.id).length, working = chat.working === threadKey(t.id);
    const title = [t.name, parent && 'Branched from ' + parent.name, runs && plural(runs, 'linked run')].filter(Boolean).join(' · ');
    return `<button data-action="thread-open" data-id="${esc(t.id)}" title="${esc(title)}"
      style="--depth:${Math.min(depth,4)}" ${t.id===current.id?'aria-current="true"':''}>
      ${icon(parent ? 'branch' : 'chat')}<span>${esc(t.name)}</span>
      ${working ? '<small class="busy">Working</small>' : runs ? `<small aria-label="${plural(runs, 'linked run')}">${icon('run')}${runs}</small>` : ''}</button>` + entries(t, depth+1);
  }).join('');
  const markup = entries(null);
  if (lastThreadMarkup !== markup) {
    list.innerHTML = lastThreadMarkup = markup;
    const active = list.querySelector('[aria-current]');
    if (active) list.scrollTop = active.offsetTop - list.clientHeight / 2;
  }
  const runs = linkedRuns().map(r => `<button data-action="open-run" data-dir="${esc(r.dir)}" title="${esc([tableName(r), r.target, runName(r), when(r.mtime)].join(' · '))}"
    ${state.run?.dir === r.dir ? 'aria-current="true"' : ''}>${icon('run')}<span>${esc(runName(r))}</span>${r.winner ? `<small>${headline(r).text}</small>` : ''}</button>`).join('');
  if (lastRunMarkup !== runs) $('thread-runs').innerHTML = lastRunMarkup = runs;
}

function renderResearch() {
  renderThreads();
  renderTabs();
}

// A thread holds its own setup, so an action on that setup keeps you there. The agent does not: its replies find their thread.
const setupBusy = () => state.form.busy || studioState().busy || labState().busy || state.run?.studio?.busy;
const threadBusy = () => setupBusy() || chat.working || chat.queue.length;

function changeThread(id, branch = false, open) {
  const d = desk();
  if (id === researchId()) return;
  if (setupBusy()) return alert('Finish the current action before switching threads.');
  const library = studioState().library;
  const stash = d.threadDrafts ??= new Map();
  rememberView();
  stash.set(researchId(), {active:d.active, form:state.form, previousSetup:d.previousSetup, studio:d.studio, lab:labState().draft, views:d.views, tabs:d.tabs});
  const saved = stash.get(id);
  const form = saved?.form || (branch ? structuredClone(state.form) : newForm());
  d.threadId = id;
  d.focus = null;
  d.form = state.form = form;
  d.previousSetup = saved?.previousSetup;
  d.views = saved?.views || new Map();
  d.tabs = saved?.tabs || ['project'];
  d.studio = saved?.studio || newStudio();
  d.studio.library = library;
  d.lab.draft = saved?.lab || (branch ? structuredClone(d.lab.draft) : newLab().draft);
  d.lab.tab = 'plan';
  if (referenceRun()) d.lab.draft.dir = referenceRun().dir;
  const key = open || saved?.active || 'project';
  openTab(key, false, project, key !== currentTab());
  showChat(true);
}

async function openArtifact(el) {
  const {type,ref} = el.dataset;
  if (narrowWindow.matches) showChat(false);
  if (type === 'run') return openTab(runKey(ref));
  if (type === 'data') return openStudioVersion(ref);
  if (type === 'code') {
    const [name,version] = ref.split('/');
    const d = desk();
    await openTab('code');
    await d.code.ready;
    return d.code.dispatch(version?'revision':'read',version?{name,version}:name);
  }
  if (type === 'features') {
    await openTab('features');
    if (featureSets().some(s=>s.id===ref)) actions['fe-load']({dataset:{id:ref}});
  }
  if (type === 'plan') {
    labState().tab = labPending()?.id === ref ? 'plan' : 'history';
    return openTab('lab');
  }
  if (type === 'analysis') {
    await openTab('project');
    const details = document.getElementById('analysis-'+ref);
    if (details) { details.open=true; details.scrollIntoView({block:'start'}); }
  }
}

function updateGoalButton() {
  const text = chatInput.value.trim();
  const d = labState();
  $('chat-goal').hidden = !text || text.length > 1000 || chat.files.length > 0 || !!d.busy ||
    !!labPending() || !!chat.working || !labParents().length;
}

function bindResearch() {
  chatInput.addEventListener('input', updateGoalButton);
  function create(branch) {
    if (branch ? threadBusy() : setupBusy()) return alert('Finish the current action before creating a thread.');
    const form = $('thread-form');
    form.reset();
    form.dataset.parent = branch ? researchId() : '';
    $('thread-heading').textContent = branch ? 'Branch thread' : 'New thread';
    form.querySelector('.dim').textContent = branch
      ? 'Copy the discussion, references and setup from “'+currentResearch().name+'”. Saved files and datasets remain shared.'
      : 'Start a separate conversation and setup in '+project.name+'.';
    form.querySelector('.error').textContent = '';
    $('thread-dialog').showModal();
  }
  $('thread-form').onsubmit = async e => {
    e.preventDefault();
    const form = e.target, parent = form.dataset.parent, owner = project;
    const button = form.querySelector('.primary');
    button.disabled = true;
    try {
      const entry = await api.createThread(owner.id,form.elements.title.value,parent);
      (owner.threads ??= []).push(entry);
      if (owner !== project) return;
      if (parent) remember(focusKey(owner.id,entry.id),researchFocus());
      $('thread-dialog').close();
      changeThread(entry.id,!!parent);
      loadLinks(owner);
    } catch (err) { form.querySelector('.error').textContent = errText(err); }
    finally { button.disabled = false; }
  };
  const history = $('history-choice');
  history.onchange = async () => {
    const key = history.value, log = $('history-dialog').querySelector('ol');
    log.textContent = 'Loading…';
    const saved = await api.chatLoad(key);
    if (history.value !== key) return;
    log.innerHTML = saved.items.filter(i=>['user','text','note'].includes(i.kind)).map(renderItem).join('') || '<li>No earlier messages here.</li>';
  };
  async function deleteThread() {
    const owner = project, d = desk(), thread = currentResearch();
    if (thread.id === 'main') return alert('The main thread belongs to the project. Use Clear conversation in the assistant options instead.');
    if (threadBusy()) return alert('Finish the current action before deleting a thread.');
    if (!confirm(`Delete the thread “${thread.name}”? Its conversation moves to the Trash. Saved runs, datasets, feature sets and code stay in the project. This cannot be undone in the app.`)) return;
    changeThread('main');
    try {
      owner.threads = await api.trashThread(owner.id, thread.id);
      d.threadDrafts.delete(thread.id);
      if (d.lab) delete d.lab.saved.pending[thread.id];
      localStorage.removeItem(focusKey(owner.id, thread.id));
    } catch (err) { alert(errText(err)); }
    renderResearch();
  }
  $('tabs').addEventListener('click', e => {
    if (narrowWindow.matches && e.target.closest('button')) showChat(false);
  });
  main.addEventListener('change', e => {
    if (e.target.id !== 'run-link' || !e.target.value) return;
    const r = rowOf(state.run);
    recordWork('run',r.dir,runName(r)+(r.winner ? ' · '+headline(r).text+' '+metricName(r.metric) : ''),{owner:project.id,id:e.target.value});
  });
  Object.assign(actions,{
    'show-thread':()=>{showChat(true);chatInput.focus();},
    'thread-open':el=>{
      const {id,run} = el.dataset;
      if (id !== researchId()) return changeThread(id,false,run && runKey(run));   // opened from a run, it keeps that run on screen
      document.body.classList.remove('navigation-open');
      actions['show-thread']();
    },
    async 'run-unlink'(el){
      const owner = project, {id} = el.dataset, {dir} = state.run, key = threadKey(id);
      try { await api.unlinkRun(owner.id,id,dir); } catch (err) { return alert(errText(err)); }
      if (chat.thread === key) {
        chat.items = chat.items.filter(i => !(i.kind === 'artifact' && i.type === 'run' && i.ref === dir));
        renderChat();
      }
      loadLinks(owner);
    },
    'thread-create':()=>create(false), 'thread-branch':()=>create(true), 'thread-delete':deleteThread,
    'thread-run':()=>openTab(runKey(referenceRun().dir)),
    'thread-data':()=>{
      const id = studioState().library.find(m=>m.id===researchFocus().data)?.id;
      if (id) return studioState().meta?.id===id ? openTab('studio') : openStudioVersion(id);
      if (state.form.data) return actions['studio-source']();
      const data = referenceRun()?.data;
      if (data && !versionGone(data)) { openTab('studio'); return importStudio(data); }
      return openTab('studio');
    },
    async 'chat-goal'() {
      const d = labState(), objective = chatInput.value.trim();
      if (d.draft.objective && d.draft.objective !== objective && !confirm('Replace the current Agent Lab objective?')) return;
      d.draft.objective = objective;
      if (narrowWindow.matches) showChat(false);
      await actions['thread-plan']();
      $('lab-plan')?.elements.objective.focus();
    },
    'thread-plan':()=>{labState().tab='plan';return actions.lab();},
    'thread-code':async()=>{
      const f=researchFocus(), r=referenceRun();
      if (f.file) return openArtifact({dataset:{type:'code',ref:f.file}});
      if (!r?.hasRecipe || !r.data || !r.winner) return openTab('code');
      await openTab(runKey(r.dir));
      if (state.run?.dir===r.dir) return actions['code-run']();
    },
    'thread-history':()=>{
      history.innerHTML = studioOptions([['draft:'+project.id,'Earlier setup'],...projectRuns().map(r=>[r.dir,tableName(r)+' · '+when(r.mtime)])],state.run?.dir);
      $('history-dialog').showModal();
      history.onchange();
    },
    artifact:openArtifact,
  });
}
