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
  if (row.winner) labState().draft.dir = row.dir;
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
  if (m.type === 'plan' && pending?.id === m.ref && state.view !== 'lab') return suggestionCard(pending);
  const isRun = m.type === 'run', live = isRun && projectLive()?.dir === m.ref && projectLive(), waits = isRun && queuedRun(m.ref);
  const run = isRun && projectRuns().find(r => r.dir === m.ref), version = m.type === 'data' && studioState().library.find(v => v.id === m.ref);
  const available = isRun ? !!(live || waits || run) : m.type === 'data' ? !!version : m.type === 'features' ? featureSets().some(s => s.id === m.ref) : true;
  // The label says what happened then. The rest names the run or table when the label does not, and says how a run stands now.
  const label = m.label.replace(' · ' + m.ref, '');
  const name = run && label !== m.label ? runName(run) : version && !m.label.includes(version.name) ? studioName(version) : '';
  const about = !available ? 'No longer in this project' : live ? 'Now · ' + liveNote(live) : waits ? 'In the queue' : [name, when(m.at)].filter(Boolean).join(' · ');
  const found = !live && !waits && run?.winner && headline(run).text;
  const score = found && !m.label.includes(found) ? `<b>${found}<small>${esc(metricName(run.metric))}${run.holdout ? '' : ' · CV'}</small></b>` : '';
  return `<li class="artifact"><button data-action="artifact" data-type="${esc(m.type)}" data-ref="${esc(m.ref)}" ${available?'':'disabled'}>
    ${live ? '<i class="dot working"></i>' : icon(artifactIcons[m.type])}<span>${esc(label)}<small>${esc(about)}</small></span>${score}${icon('next')}</button></li>`;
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
    const { links, last } = await api.threadRuns(owner.id);
    if (request !== d.linkRequest) return;   // a later request has newer links
    Object.assign(d, { links, last });
  } catch (err) { return console.error(err); }
  if (project !== owner) return;
  renderThreads();
  const line = state.run && main.querySelector('.run-threads');
  if (line) line.outerHTML = runThreads(state.run);
}

function runThreads(run) {
  if (!rowOf(run)) return '';
  const linked = threadList().filter(t => desk().links?.[t.id]?.includes(run.dir)), rest = threadList().filter(t => !linked.includes(t));
  return `<div class="run-threads">${linked.length ? '<span>Threads</span>' : ''}${linked.map(t => `<span class="chip">
      <button class="link" data-action="thread-open" data-id="${esc(t.id)}" data-run="${esc(run.dir)}">${esc(t.name)}</button>
      <button class="link" data-action="run-unlink" data-id="${esc(t.id)}" aria-label="Unlink from ${esc(t.name)}" title="Unlink">×</button></span>`).join('')}
    ${rest.length ? `<select id="run-link" aria-label="Link this run to a thread">${studioOptions([['', 'Link to a thread…'], ...rest.map(t => [t.id, t.name])])}</select>` : ''}</div>`;
}

// Where a thread stands, for its place in the sidebar: what blocks the agent, then what is running, then what waits for a decision.
const liveNote = live => live.error ? 'Run failed' : !live.running ? 'Finishing' : live.limits ? `${live.budget.experiments} of ${live.limits.max_experiments}` : 'Starting';
function threadState(t, waiting) {
  const key = threadKey(t.id), links = desk().links?.[t.id] || [], live = projectLive();
  if (chat.asking.has(key)) return ['needs', 'Asks to continue'];
  if (inChat(key)) return ['working', 'Working'];
  if (live && links.includes(live.dir)) {
    return [live.error ? 'needs' : 'working', liveNote(live)];
  }
  if (state.queued.some(r => r.project === project.id && links.includes(r.dir))) return ['working', 'Waiting'];
  if (desk().lab?.saved.pending[t.id]) return ['needs', 'Plan ready'];
  const need = waiting.find(n => links.includes(n.data.dir));
  if (need) return ['needs', need.note];
  const last = linkedRuns(t.id).at(-1);
  return ['idle', last?.winner ? headline(last).text : ''];
}

let lastThreadMarkup, lastRunMarkup;
// A conversation in the order it is read. What waits for a click ends its turn, so no reply pushes it out of sight,
// and a run or table the assistant came back to is linked once, where it was last looked at.
function readingOrder(items) {
  const out = [], waiting = [], last = new Map(items.map((m, i) => [m.type + ' ' + m.ref, i]));
  items.forEach((m, i) => {
    if (m.kind === 'user') out.push(...waiting.splice(0));
    if (m.kind === 'artifact' && last.get(m.type + ' ' + m.ref) !== i) return;
    (m.kind === 'card' || m.kind === 'artifact' && m.type === 'plan' ? waiting : out).push(m);
  });
  return [...out, ...waiting];
}

function renderThreads() {
  const current = currentResearch(), list = $('thread-list'), all = threadList();
  const shown = layoutOf(state.view) !== 'home', waiting = needs(), outside = waiting.filter(n => !needThreads(n).length).length;
  $('assistant-title').textContent = current.name;
  for (const action of ['thread-rename', 'thread-delete']) document.querySelector(`[data-action=${action}]`).hidden = current.id === 'main';
  const groups = { needs: [], working: [], idle: [] };
  // The thread that was active last comes first. One without a message yet keeps the order it was made in.
  const last = desk().last || {};
  for (const t of [...all.slice(1).reverse(), all[0]].sort((a, b) => (last[b.id] || 0) - (last[a.id] || 0))) {
    const [group, note] = threadState(t, waiting), parent = all.find(p => p.id === t.parent), runs = linkedRuns(t.id).length;
    const title = [t.name, parent && 'Branched from ' + parent.name, runs && plural(runs, 'linked run')].filter(Boolean).join(' · ');
    groups[group].push(`<button data-action="thread-open" data-id="${esc(t.id)}" title="${esc(title)}" ${shown && t.id === current.id ? 'aria-current="true"' : ''}>
      <i class="dot ${group}"></i><span>${esc(t.name)}</span>${note ? `<small>${esc(note)}</small>` : ''}
      ${parent ? `<em>${icon('branch')}${esc(parent.name)}</em>` : ''}</button>`);
  }
  // Reminders about no thread in particular wait on Home.
  const reminders = `<button data-action="overview" ${outside ? '' : 'hidden'}><i class="dot needs"></i><span>Project reminders</span><small id="needs-badge">${outside ? outside + ' to do' : ''}</small></button>`;
  const markup = [['needs', 'Needs you'], ['working', 'Working'], ['idle', 'Recent']].map(([key, name]) => {
    const rows = (key === 'needs' ? reminders : '') + groups[key].join('');
    return groups[key].length || key === 'needs' && outside ? `<h3>${name}</h3>${rows}` : rows;
  }).join('');
  if (lastThreadMarkup !== markup) {
    list.innerHTML = lastThreadMarkup = markup;
    const active = list.querySelector('[aria-current]');
    if (active) list.scrollTop = active.offsetTop - list.clientHeight / 2;
  }
  const runs = linkedRuns().map(r => `<button data-action="open-run" data-dir="${esc(r.dir)}" title="${esc([tableName(r), r.target, runName(r), when(r.mtime)].join(' · '))}"
    ${state.run?.dir === r.dir ? 'aria-current="true"' : ''}>${icon('run')}<span>${esc(runName(r))}</span>${r.winner ? `<small>${headline(r).text}</small>` : ''}</button>`).join('');
  if (lastRunMarkup !== runs) $('thread-runs').innerHTML = lastRunMarkup = runs;
  const strip = $('thread-needs'), mine = needsList(waiting.filter(n => needThreads(n).includes(current.id)));
  if (!strip.contains(document.activeElement) && strip.innerHTML !== mine) strip.innerHTML = mine;
}

function renderResearch() {
  renderThreads();
  renderTabs();
}

// A thread holds its own setup, so an action on that setup keeps you there. The agent does not: its replies find their thread.
const setupBusy = () => state.form.busy || studioState().busy || labState().busy || xpRun()?.studio.busy || xpRun()?.studio.testing;
const threadBusy = () => setupBusy() || inChat(chat.thread);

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
  Object.assign(d.lab,{tab:'plan',run:null,stamp:''});   // each thread keeps its own queue
  if (referenceRun()) d.lab.draft.dir = referenceRun().dir;
  const key = open || saved?.active || 'project';
  openTab(key, false, project, key !== currentTab());
  showChat(true);
}

// From the sidebar a thread opens in the centre. Opened again, it takes the cursor.
function openThread(id) {
  if (id !== researchId()) return changeThread(id, false, 'thread');
  return state.view === 'thread' ? chatInput.focus() : openTab('thread');
}

// A first message names its thread. ponytail: its first line, cut at a word. Thread options renames it.
function threadTitle(text, taken) {
  const line = (text.split('\n').find(l => l.trim()) || 'New thread').trim().replace(/\s+/g, ' ');
  const base = line.length > 48 ? line.slice(0, 48).replace(/\s+\S*$/, '') + '…' : line, used = new Set(taken.map(n => n.toLowerCase()));
  let name = base;
  for (let i = 2; used.has(name.toLowerCase()); i++) name = `${base} ${i}`;
  return name;
}

// Sent from Home, a message starts its own thread and opens it.
async function startThread() {
  const text = chatInput.value.trim(), files = chat.files, owner = project;
  if (!text) return;
  if (setupBusy()) return alert('Finish the current action before starting a thread.');
  chatInput.value = '';
  chat.files = [];
  try {
    const entry = await api.createThread(owner.id, threadTitle(text, threadList().map(t => t.name)), '');
    (owner.threads ??= []).push(entry);
    if (owner === project) changeThread(entry.id, false, 'thread');
    if (owner !== project || researchId() !== entry.id) throw Error('The thread was made, but could not be opened. Send the message again from it.');
    loadLinks(owner);
    chat.files = files;
    enqueue(text);
  } catch (err) {
    chatInput.value = text;
    chat.files = files;
    renderChat();
    alert(errText(err));
  }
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
    if (labPending()?.id === ref) return actions['lab-plan-open']();
    labState().tab = 'history';
    return state.view === 'lab' ? render() : openTab('lab');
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
  $('chat-goal').hidden = state.view === 'project' || !text || text[0] === '/' || text.length > 1000 || chat.files.length > 0 || !!d.busy ||
    !!labPending() || chat.working.has(chat.thread) || !labParents().length;
}

function bindResearch() {
  chatInput.addEventListener('input', updateGoalButton);
  function create(branch) {
    if (branch ? threadBusy() : setupBusy()) return alert('Finish the current action before creating a thread.');
    const form = $('thread-form');
    form.reset();
    form.dataset.parent = branch ? researchId() : '';
    delete form.dataset.rename;
    $('thread-save').textContent = 'Create thread';
    $('thread-heading').textContent = branch ? 'Branch thread' : 'New thread';
    form.querySelector('.dim').textContent = branch
      ? 'Copies the conversation and setup of “'+currentResearch().name+'”.'
      : '';
    form.querySelector('.error').textContent = '';
    $('thread-dialog').showModal();
  }
  function rename() {
    const form = $('thread-form'), thread = currentResearch();
    form.reset();
    form.dataset.rename = thread.id;
    $('thread-save').textContent = 'Save name';
    $('thread-heading').textContent = 'Rename thread';
    form.querySelector('.dim').textContent = '';
    form.querySelector('.error').textContent = '';
    form.elements.title.value = thread.name;
    $('thread-dialog').showModal();
  }
  $('thread-form').onsubmit = async e => {
    e.preventDefault();
    const form = e.target, parent = form.dataset.parent, owner = project, renamed = form.dataset.rename;
    const button = form.querySelector('.primary');
    button.disabled = true;
    try {
      if (renamed) {
        owner.threads = await api.renameThread(owner.id, renamed, form.elements.title.value);
        $('thread-dialog').close();
        return renderResearch();
      }
      const entry = await api.createThread(owner.id,form.elements.title.value,parent);
      (owner.threads ??= []).push(entry);
      (desks.get(owner.id).last ??= {})[entry.id] = Date.now();
      if (owner !== project) return;
      if (parent) remember(focusKey(owner.id,entry.id),researchFocus());
      $('thread-dialog').close();
      changeThread(entry.id, !!parent, 'thread');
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
    changeThread('main', false, 'project');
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
    'show-thread':async()=>{
      if (layoutOf(state.view) === 'home') await openTab('thread');
      showChat(true);
      chatInput.focus();
    },
    'thread-open':el=>{
      const {id,run} = el.dataset;
      document.body.classList.remove('navigation-open');
      if (!run) return openThread(id);
      return id === researchId() ? actions['show-thread']() : changeThread(id, false, runKey(run));   // opened from a run, it keeps that run on screen
    },
    'thread-new':async()=>{ await openTab('project'); chatInput.focus(); },
    'thread-centre':()=>openTab('thread'), 'thread-rename':rename,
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
      if (d.draft.objective && d.draft.objective !== objective && !confirm('Replace the current objective in Experiments?')) return;
      d.draft.objective = objective;
      d.suggest = true;
      if (narrowWindow.matches) showChat(false);
      if (state.view === 'lab') { d.tab = 'plan'; render(); } else await actions['thread-plan']();
      await d.loading;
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
