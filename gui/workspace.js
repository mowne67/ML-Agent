// Threads own their tab lists and setup drafts. A run can keep training off screen.
let projects = [], project, sessionKey, navigation = 0;
const desks = new Map();
const desk = () => desks.get(project.id);
const projectRuns = () => state.runs.filter(r => r.project === project.id);
const projectLive = () => state.live?.project === project.id ? state.live : null;
const runKey = dir => 'run:' + dir;
const currentTab = () => state.view === 'run' ? runKey(state.run.dir) : state.view;

function saveSession() {
  const sessions = {};
  for (const [id, d] of desks) sessions[id] = { tabs: d.tabs, active: d.active, thread:researchId(d) };
  remember(sessionKey, { project: project.id, sessions });
}

function projectOptions(list) {
  return list.map(p => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join('');
}

// The rail lists the tools in the order of the work. `opens` is what the first visit does:
// it follows the thread's focus.
const projectTools = {
  project: { name: 'Overview', glyph: 'overview', badge: 'needs-badge' },
  studio: { name: 'Data Studio', glyph: 'table', group: 'Data', opens: 'thread-data' },
  features: { name: 'Features', glyph: 'features', opens: 'thread-features' },
  new: { name: 'New run', glyph: 'run', group: 'Train' },
  lab: { name: 'Agent Lab', glyph: 'lab', badge: 'lab-badge', opens: 'thread-plan' },
  code: { name: 'Code', glyph: 'code', opens: 'thread-code' },
  replay: { name: 'Reproduce', glyph: 'replay', group: 'Ship', opens: 'reproduce' },
  production: { name: 'Production', glyph: 'production', badge: 'prod-badge' },
};

async function initWorkspace() {
  $('project-nav').innerHTML = Object.entries(projectTools).map(([view, tool]) =>
    `${tool.group ? `<h2>${tool.group}</h2>` : ''}<button data-action="tool" data-view="${view}">${icon(tool.glyph)}${tool.name}${tool.badge ? `<span id="${tool.badge}"></span>` : ''}</button>`
  ).join('');
  const [workspace, runs] = await Promise.all([api.workspace(), api.listRuns()]);
  state.runs = runs;
  projects = workspace.projects;
  sessionKey = 'mlagent.workspace.' + workspace.root;
  const saved = remembered(sessionKey, {});
  // Someone new gets the tour until they finish or skip it. Anyone with a saved session already knows the app.
  if (!saved.project && !remembered('mlagent.tour')) remember('mlagent.tour', 'due');
  for (const p of projects) {
    const s = saved.sessions?.[p.id];
    const valid = new Set(['new', 'features', 'studio', 'lab', 'code', 'production', 'replay', ...runs.filter(r => r.project === p.id).map(r => runKey(r.dir))]);
    const tabs = ['project', ...(s?.tabs || []).filter(k => valid.has(k))];
    desks.set(p.id, { threadId:p.threads?.some(t=>t.id===s?.thread) ? s.thread : 'main', tabs, active: tabs.includes(s?.active) ? s.active : 'project', form: newForm(), views: new Map(),
      lab: newLab(workspace.agents[p.id]), studio: newStudio(workspace.datasets?.[p.id] || []) });
  }
  await switchProject(projects.find(p => p.id === saved.project) || projects[0]);
  refreshSchedules();
}

function rememberView() {
  if (!project) return;
  const view = { scroll: main.scrollTop, expanded: state.expanded };
  const run = state.run;
  // Retain only open studio sessions. Their pending requests update the same object.
  if (run?.evaluation || run?.studio) {
    view.run = run;
    view.mtime = projectRuns().find(r => r.dir === run.dir)?.mtime;
  }
  desk().views.set(currentTab(), view);
}

async function switchProject(p, key) {
  if (project && state.form.busy && p !== project) {
    $('project-picker').value = project.id;
    return alert('Wait for the current setup step to finish.');
  }
  return openTab(key || desks.get(p.id).active, true, p, !key);
}

function resumeTab(key, capture = true) {
  return openTab(key, capture, project, true);
}

async function openTab(key, capture = true, target = project, resume = false) {
  const request = ++navigation;
  if (resume && target === project && key === currentTab()) return;
  const d = desks.get(target.id);
  let run = null;
  if (key.startsWith('run:')) {
    const dir = key.slice(4);
    if (dir === state.live?.dir && state.live.project === target.id) run = state.live;
    else if (queuedRun(dir)?.project === target.id) run = queuedRun(dir);
    else {
      try {
        const row = state.runs.find(r => r.dir === dir && r.project === target.id);
        if (!row) throw new Error('This run is no longer in the project.');
        const saved = d.views.get(key);
        run = resume && saved?.run && saved.mtime === row.mtime
          ? saved.run : fromRecord(await api.readRun(dir), dir);
      } catch (err) {
        if (request !== navigation) return;
        d.tabs = d.tabs.filter(k => k !== key);
        key = 'project';
        alert(errText(err));
      }
    }
  }
  if (request !== navigation) return;
  if (capture) rememberView();
  if (target !== project) {
    project = target;
    state.form = d.form;
    $('run-search').value = '';
    $('project-picker').innerHTML = projectOptions(projects);
    $('project-picker').value = project.id;
  }
  if (d.views.get(key)?.run && d.views.get(key).run !== run) d.views.delete(key);
  if (!d.tabs.includes(key)) d.tabs.push(key);
  d.active = key;
  state.run = run;
  if (run && !run.running && !run.waiting) selectReference(projectRuns().find(r=>r.dir===run.dir));
  state.view = run ? 'run' : key;
  state.expanded = d.views.get(key)?.expanded || new Set();
  saveSession();
  render();
  main.scrollTop = d.views.get(key)?.scroll || 0;
  if (capture && document.activeElement !== document.body) main.focus({ preventScroll: true });
  revealCurrentTab();
}

function closeTab(key) {
  const d = desk();
  const idx = d.tabs.indexOf(key);
  if (idx < 1) return;
  d.tabs.splice(idx, 1);
  if (d.active === key) resumeTab(d.tabs[Math.min(idx, d.tabs.length - 1)], false);
  else { saveSession(); renderTabs(); }
  d.views.delete(key);
}

function revealCurrentTab() {
  offerAllTabs();
  $('tabs').querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  const list = $('runs'), row = list.querySelector('[aria-current]'), group = row?.closest('#runs > li');
  if (!row) return;
  // Start at the top of the group, so its heading never hides newer runs. A group longer than the list keeps the row in view.
  const box = list.getBoundingClientRect(), at = group.getBoundingClientRect();
  if (at.height > box.height) row.scrollIntoView({ block: 'nearest' });
  else if (at.top < box.top || at.bottom > box.bottom) list.scrollTop += at.top - box.top;
}

// Tabs that do not fit stay in reach through a menu of all of them.
function offerAllTabs() {
  const bar = $('tabs'), button = $('all-tabs'), all = bar.children.length, at = bar.scrollLeft;
  button.hidden = true;   // the bar is measured at the width it has without the button
  button.hidden = bar.scrollWidth <= bar.clientWidth + 1;
  bar.scrollLeft = at;
  button.textContent = 'All ' + all;
  button.ariaLabel = `All ${all} open tabs`;
}

// Tabs hold open work: runs, and a setup that has data. Tools stay in the rail.
const openWork = () => desk().tabs.filter(k => k.startsWith('run:') || k === 'new' && state.form.data);

function openTool(k) {
  const { opens } = projectTools[k];
  if (k === currentTab()) return;
  // Reproduce follows the run on screen, even when another one was checked before.
  if (opens && (!desk().tabs.includes(k) || k === 'replay' && state.run?.hasRecipe)) return actions[opens]();
  return resumeTab(k);
}

function renderTabs() {
  const version = studioState().library.find(m => m.id === researchFocus().data);
  const source = version ? studioName(version) : state.form.data && basename(state.form.data);
  const about = { studio: source, features: state.form.features?.name, lab: labPending() && 'Review plan', code: researchFocus().file };
  for (const link of $('project-nav').querySelectorAll('button')) {
    const k = link.dataset.view;
    link.title = [projectTools[k].name, about[k]].filter(Boolean).join(' · ');
    if (k === currentTab()) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  needsBadge();
  $('tabs').innerHTML = openWork().map(k => {
    const r = k !== 'new' && (projectLive()?.dir === k.slice(4) ? state.live : queuedRun(k.slice(4)) || projectRuns().find(r => r.dir === k.slice(4)));
    // The data and target first, as in the runs list: runs of one table often share a winner.
    const [data, target, name, at = ''] = k === 'new' ? [basename(state.form.data), '', 'New run'] : !r ? ['', '', k.slice(4)]
      : [tableName(r), r.target, r.running ? 'Training' : r.waiting ? 'Waiting' : runName(r), r.mtime && whenShort(r.mtime)];
    const label = [data, target, name, at].filter(Boolean).join(' · ');
    return `<div class="tab" ${k === currentTab() ? 'aria-current="page"' : ''}>
      <button data-action="tab" data-key="${esc(k)}" title="${esc(label)}"><small><span>${esc(data)}</span>${target ? `<i>${esc(target)}</i>` : ''}</small><span>${esc(name)}</span><time>${esc(at)}</time></button>
      <button data-action="close-tab" data-key="${esc(k)}" aria-label="Close ${esc(label)}">×</button></div>`;
  }).join('');
  offerAllTabs();
}

// Task illustrations are schematic, never drawn from project results.
const runTasks = {
  supervised: {
    title: 'Predict', detail: 'Classification or regression',
    plot: '<path d="M6 56 106 8" stroke-width="2"/>' +
      [[10,44],[17,54],[21,36],[28,46],[35,51],[37,30],[45,38],[49,21],[54,32],[60,43],[66,20],[70,32],[75,9],[82,24],[89,15],[96,21],[101,6]]
        .map(([x,y]) => `<circle cx="${x}" cy="${y}" r="2.6"/>`).join(''),
  },
  forecast: {
    title: 'Forecast', detail: 'Time-series forecasting',
    hint: 'Choose a table with evenly spaced timestamps and one numeric series.',
    plot: '<path d="M62 28 75 12 86 15 105 1V27L86 37 75 25Z" fill="currentColor" opacity=".16" stroke="none"/>' +
      '<path d="M4 49 14 37 22 42 31 26 41 33 51 18 62 28" stroke-width="2.4"/>' +
      '<path d="M62 28 75 18 86 26 105 12" stroke-width="2.4" stroke-dasharray="4 5"/><circle cx="62" cy="28" r="3.5"/>',
  },
  cluster: {
    title: 'Cluster', detail: 'Group similar rows',
    hint: 'Choose a table, then select the inputs to group by. No target is required.',
    plot: [[24,38],[58,16],[84,45]].map(([x,y],i) =>
      `<g transform="translate(${x} ${y}) rotate(${i*40})" opacity="${[1,.75,.55][i]}">` +
      [[-15,3],[-11,-7],[-7,7],[-3,-3],[0,12],[4,4],[6,-10],[12,-3],[15,7]]
        .map(([cx,cy])=>`<circle cx="${cx}" cy="${cy}" r="3"/>`).join('') + '</g>').join(''),
  },
};

function taskChoices(selected) {
  return `<div class="task-choices" role="group" aria-label="Run task">${Object.entries(runTasks).map(([key, task]) =>
    `<button class="task-${key}" data-action="choose-task" data-task="${key}" ${state.form.busy ? 'disabled' : ''}
      ${selected ? `aria-pressed="${selected === key}"` : ''}>
      <span><strong>${task.title}</strong>${task.detail}</span>
      <svg viewBox="0 0 110 62" aria-hidden="true">${task.plot}</svg>
    </button>`).join('')}</div>`;
}

// What waits for a decision, most pressing first. A dismissed entry comes back only when it changes.
const dismissed = () => remembered(`${sessionKey}.dismissed.${project.id}`, []);

function needs() {
  const list = [], runs = projectRuns().filter(r => r.dir !== state.live?.dir && !queuedRun(r.dir)), groups = new Map();
  const add = (key, title, text, label, action, data = {}) => list.push({ key, title, text, label, action, data });
  for (const s of scoring) {
    if (s.project !== project.id || !(s.last?.alert || s.last?.failed)) continue;
    const version = runs.flatMap(r => r.versions || []).find(v => v.name === s.model && v.stage === 'production')?.id;
    add(`${s.key} ${s.last.at}`, s.last.failed ? `Scheduled scoring of ${s.model} failed` : `The data for ${s.model} has shifted`,
      s.last.text, 'Open monitor', 'workflow', { step: 'monitor', version });
  }
  const plan = labPending();
  if (plan) add('plan ' + plan.id, 'An experiment plan is waiting for you', plan.objective, 'Review plan', 'lab');
  for (const r of runs) groups.set(projectKey(r), [...(groups.get(projectKey(r)) || []), r]);
  // ponytail: the three newest data and target pairs, so an old workspace does not open on a wall of reminders.
  for (const [key, rows] of [...groups].slice(0, 3)) {
    const last = rows[0], done = rows.filter(r => r.status === 'completed' && r.winner && !r.replay);
    if (['searching', 'finalizing'].includes(last.status) && !schedules[key]?.last?.running) {
      add('stopped ' + last.dir, `${last.name || 'A run on ' + tableName(last)} ${last.paused ? 'is paused' : 'stopped before it finished'}`,
        'What it finished is saved. Resume it to carry on.', 'Open run', 'open-run', { dir: last.dir });
    }
    const r = done.find(x => x.star) || done[0], h = r?.holdout;
    if (!h || rows.some(x => x.versions?.length)) continue;
    const name = r.name || `${modelName(r.winner.model)} on ${tableName(r)}`, found = headline(r), metric = metricName(r.metric);
    const drop = (r.winner.score - h.score) * (lowerIsBetter(r.metric) ? -1 : 1);
    const outside = h.interval && (lowerIsBetter(r.metric) ? r.winner.score < h.interval[0] : r.winner.score > h.interval[1]);
    if (outside && drop > r.winner.score_std) add('slipped ' + r.dir, `${name} did worse on held-out rows`,
      `${capital(metric)} of ${found.text}, against ${rounded(r.winner.score, found.err)} during the search.`, 'Diagnose', 'workflow', { step: 'evaluation', dir: r.dir });
    else if (r.hasRecipe) add('ready ' + r.dir, `${name} is ready to register`,
      `${capital(metric)} of ${found.text} on ${plural(h.rows, 'held-out row')}.`, 'Review', 'workflow', { step: 'register', dir: r.dir });
  }
  if (runs.length && !project.goal) add('goal', 'This project has no goal', 'Agent Lab and the assistant plan better with one.', 'Add goal', 'edit-project');
  const hidden = new Set(dismissed());
  return list.filter(n => !hidden.has(n.key));
}

function needsList() {
  const list = needs();
  return !list.length ? '' : `<h2>${list.length === 1 ? '1 thing needs' : list.length + ' things need'} you</h2><ul>${list.map(n =>
    `<li><div><b>${esc(n.title)}</b><p>${esc(n.text)}</p></div>
      <button class="btn" data-action="${n.action}" ${Object.entries(n.data).map(([k, v]) => `data-${k}="${esc(v)}"`).join(' ')}>${n.label}</button>
      <button class="btn quiet icon" data-action="dismiss-need" data-key="${esc(n.key)}" aria-label="Dismiss: ${esc(n.title)}" title="Dismiss">×</button></li>`).join('')}</ul>`;
}

function needsBadge() {
  const count = needs().length;
  $('needs-badge').textContent = count ? count + ' to do' : '';
}

// New information arrives while Overview is open. A focused list is left alone.
function refreshNeeds() {
  const box = main.querySelector('.needs');
  needsBadge();
  if (box && !box.contains(document.activeElement)) box.innerHTML = needsList();
}

function overview() {
  const rows = projectRuns().filter(r => r.dir !== state.live?.dir);
  const live = projectLive();
  const library = studioState().library;
  const families = new Map(library.map(m => [m.path, m.family]));
  const datasets = new Set(families.values());
  for (const { data } of [...rows, ...(project.analyses || [])]) {
    if (data) datasets.add(families.get(data) || data);
  }
  const latest = latestVersions(library);
  const analyses = project.analyses?.length || 0;
  return `<div class="page overview">
    <header class="head"><div><h1>${esc(project.name)}</h1>
      <p class="project-stats"><span>${icon('table')}${plural(datasets.size, 'dataset')}</span>
        <span>${icon('run')}${plural(rows.length, 'saved run')}</span>
        ${analyses ? `<span>${icon('trend')}${analyses} ${analyses === 1 ? 'analysis' : 'analyses'}</span>` : ''}
        ${featureSets().length ? `<span>${icon('features')}${plural(featureSets().length,'feature set')}</span>` : ''}
      </p></div>
      <button class="btn" data-action="edit-project">${icon('edit')} Edit project</button>
    </header>
    ${live ? `<button class="project-alert" data-action="open-live">${icon('run')}${live.running ? 'Training' : 'Review run'} · ${esc(tableName(live))}${icon('next')}</button>` : ''}
    <section class="needs" aria-label="Needs you">${needsList()}</section>
    ${taskChoices()}
    ${workflowPanel()}
    <div class="project-content">
      <section class="history">
        ${rows.length ? `<h2>Recent runs</h2>
          <div class="history-head"><span>Dataset / target</span><span>Model</span><span>Score</span><span>Updated</span></div>
          ${rows.slice(0, 12).map(r => `<button class="recent" data-action="open-run" data-dir="${esc(r.dir)}">
            <span title="${esc(tableName(r))}">${esc(tableName(r))}<small>${esc(r.target)}</small></span>
            <span>${r.star ? STAR : ''}${esc(r.name || (r.winner ? modelName(r.winner.model) : r.status || 'No model'))}<small>${esc(r.name && r.winner ? modelName(r.winner.model) + ' · ' : '')}${esc(r.replay ? 'Replay' : PLANNER_SHORT[plannerParts(r.planner || '').kind] || r.planner)}</small></span>
            <span>${r.winner ? headline(r).text : '—'}<small>${r.metric ? esc(metricName(r.metric)) : ''}${r.winner ? ' · ' + headline(r).kind : ''}</small></span>
            <time title="${esc(when(r.mtime))}">${esc(whenShort(r.mtime))}</time>${icon('next')}</button>`).join('')}` : ''}
        ${!rows.length && !analyses ? `<h2>Sample datasets</h2>${sampleChoices(state.form.busy)}` : ''}
        ${analysisHistory()}
      </section>
      <aside class="project-info">
        <section class="brief"><h2>Project brief</h2>
          ${project.goal ? `<p>${esc(project.goal)}</p>` : '<button class="link" data-action="edit-project">Add a project goal</button>'}
          ${project.notes ? `<p class="dim">${esc(project.notes)}</p>` : ''}
          <button class="btn" data-action="ask-project">${icon('spark')} Ask about this project</button>
        </section>
        ${latest.length ? `<section class="overview-data"><h2>Saved datasets</h2>${latest.slice(0, 5).map(m =>
          `<button data-action="studio-version" data-id="${esc(m.id)}">${icon('table')}${esc(studioName(m))}</button>`).join('')}</section>` : ''}
      </aside>
    </div>
  </div>`;
}

function projectBrief() {
  const recent = projectRuns().slice(0, 8).map(r => JSON.stringify({
    run: r.dir, name: r.name || undefined, dataset: tableName(r), target: r.target, status: r.status,
    model: r.winner?.model, metric: r.metric, cv: r.winner?.score,
  }).slice(0, 350));
  return [`Project: ${project.name}`, `Goal: ${project.goal}`, `Notes: ${project.notes}`,
    labMemory(), 'Recent project runs (scores may use different data, metrics or splits):', ...recent].join('\n');
}

function editProject(create) {
  const form = $('project-form');
  form.dataset.id = create ? '' : project.id;
  $('editor-title').textContent = create ? 'New project' : 'Edit project';
  $('save-project').textContent = create ? 'Create project' : 'Save changes';
  for (const field of ['name', 'goal', 'notes']) form.elements[field].value = create ? '' : project[field];
  form.querySelector('.error').textContent = '';
  $('delete-project').hidden = create || project.id === 'local';
  $('editor').showModal();
}

async function deleteProject() {
  const p = project, home = projects.find(q => q.id === 'local'), error = $('project-form').querySelector('.error');
  if (threadBusy()) return alert('Finish the current action before deleting this project.');
  const paths = new Set(studioState().library.map(m => m.path)), outside = runsOn(paths).filter(r => r.project !== p.id).length;
  if (dataInUse(paths)) return alert('A run is using this project’s data or waiting for it. Stop it or take it out of the queue first.');
  if (!confirm(`Move “${p.name}” to the Trash?\n\nThis takes its ${plural(projectRuns().length, 'run')}, ${plural(studioState().library.length, 'dataset version')}, registered models, code, notes and conversations with it. Its schedules, Python sessions and model server stop.${outside ? ` ${plural(outside, 'run')} in other projects trained on its data. Scores and models stay, but looking up rows, forking and reproducing need it.` : ''}\n\nThe project cannot be put back as a whole. A run you put back from the Trash opens in ${home.name}.`)) return;
  $('delete-project').disabled = $('save-project').disabled = true;
  error.textContent = '';
  try {
    await api.trashProject(p.id);
    projects = projects.filter(q => q !== p);
    if (state.live?.project === p.id) state.live = null;   // a failed run is still held as the live one
    if (state.lastRun?.project === p.id) state.lastRun = null;
    $('editor').close();
    await switchProject(home);
    desks.delete(p.id);
    saveSession();
  } catch (err) { error.textContent = errText(err); }
  finally { $('delete-project').disabled = $('save-project').disabled = false; }
  await refreshWorkspace();
}

const runInChat = () => chat.working === state.run.dir || chat.queue.some(q => q.thread === state.run.dir);

function renameRun() {
  const { name, winner } = rowOf(state.run), form = $('rename-form');
  form.elements.name.value = name || '';
  form.elements.name.placeholder = runName({ winner });
  form.querySelector('.error').textContent = '';
  $('rename').showModal();
}

async function labelRun(change) {
  const { dir, name = '', star = false } = rowOf(state.run);
  await api.labelRun(dir, { name, star, ...change });
  await refreshRuns();
  render();
}

async function trashRun() {
  const { dir } = state.run;
  if (runInChat()) return alert('Finish or stop the agent conversation before deleting this run.');
  if (!confirm(`Move “${runName(rowOf(state.run))}” and its files to the Trash? Models you registered from it keep working. Put the folder back to undo this.`)) return;
  try {
    await api.trashRun(dir);
    if (state.lastRun?.dir === dir) state.lastRun = null;
    closeTab(runKey(dir));
    await refreshRuns();
  } catch (err) { alert(errText(err)); }
}

function moveRun() {
  if (state.form.busy) return alert('Wait for the current setup step to finish.');
  if (runInChat()) return alert('Finish or stop the agent conversation before moving this run.');
  const form = $('move-form');
  form.elements.destination.innerHTML = projectOptions(projects.filter(p => p !== project));
  form.querySelector('.error').textContent = '';
  $('move').showModal();
}

function bindWorkspace() {
  bindResearch();
  new ResizeObserver(revealCurrentTab).observe($('tabs').parentElement);
  // A copy made on opening, so a run that reports progress does not take the focus out of the menu.
  $('tab-menu').onbeforetoggle = e => { if (e.newState === 'open') $('tab-menu').innerHTML = $('tabs').innerHTML; };
  $('project-picker').onchange = e => switchProject(projects.find(p => p.id === e.target.value));
  $('project-form').onsubmit = async e => {
    e.preventDefault();
    const form = e.target;
    const id = form.dataset.id;
    $('save-project').disabled = true;
    try {
      const p = await api.saveProject({ id, ...Object.fromEntries(new FormData(form)) });
      $('editor').close();
      if (id) {
        Object.assign(project, p);
        $('project-picker').innerHTML = projectOptions(projects);
        $('project-picker').value = p.id;
        render();
        renderChat();
      } else {
        projects.push(p);
        desks.set(p.id, { tabs: ['project'], active: 'project', form: newForm(), views: new Map() });
        await switchProject(p);
      }
    } catch (err) { form.querySelector('.error').textContent = errText(err); }
    finally { $('save-project').disabled = false; }
  };
  $('rename-form').onsubmit = async e => {
    e.preventDefault();
    try {
      await labelRun({ name: e.target.elements.name.value });
      $('rename').close();
    } catch (err) { e.target.querySelector('.error').textContent = errText(err); }
  };
  $('move-form').onsubmit = async e => {
    e.preventDefault();
    const dir = state.run.dir;
    const dest = projects.find(p => p.id === e.target.elements.destination.value);
    try {
      await api.moveRun(dir, dest.id);
      $('move').close();
      desk().tabs = desk().tabs.filter(k => k !== runKey(dir));
      desk().views.delete(runKey(dir));
      desk().active = 'project';
      state.runs.find(r => r.dir === dir).project = dest.id;
      await openTab(runKey(dir), false, dest);
      renderChat();
    } catch (err) { e.target.querySelector('.error').textContent = errText(err); }
  };
  Object.assign(actions, {
    overview: () => openTab('project'), tool: el => openTool(el.dataset.view), tab: el => resumeTab(el.dataset.key),
    'close-tab': el => closeTab(el.dataset.key), 'move-run': moveRun, 'rename-run': renameRun, 'trash-run': trashRun,
    'star-run': () => labelRun({ star: !rowOf(state.run).star }).catch(err => alert(errText(err))),
    'create-project': () => editProject(true), 'edit-project': () => editProject(false),
    'delete-project': deleteProject,
    'ask-project': () => { showChat(true); chatInput.focus(); },
    'dismiss-need': el => {
      const all = [...dismissed(), el.dataset.key];
      remember(`${sessionKey}.dismissed.${project.id}`, all.slice(-200));
      main.focus({ preventScroll: true });
      refreshNeeds();
      main.querySelector('.needs button')?.focus();
    },
    cancel: el => el.closest('dialog').close(), palette: openPalette,
    'tour-back': () => showTourStep(tourStep - 1),
    'tour-next': () => tourStep < tourSteps.length - 1 ? showTourStep(tourStep + 1) : $('tour').close(),
  });
  bindPalette();
  bindStudio();
  bindAnalysis();
  bindFeatures();
  $('tour').onclose = () => {   // finished, skipped or Escape
    delete document.documentElement.dataset.tour;
    document.body.classList.remove('navigation-open');
    remember('mlagent.tour', 'done');
  };
  if (remembered('mlagent.tour') === 'due') startTour();
}

// The first-run tour. style.css ties each step to the part of the screen it is about, so a re-render cannot lose it.
const tourSteps = [
  ['welcome', 'Welcome to MLAgent', 'Bring a table. MLAgent trains and compares models on it, then helps you check and ship the best one. This tour shows where everything is. You can skip it and take it later from the command palette.'],
  ['projects', 'Projects', 'A project keeps its datasets, runs and notes together. Switch between projects here, or add one with +.'],
  ['data', 'Prepare your data', 'Data Studio opens a table so you can check, clean and query it. Features builds new inputs from its columns.'],
  ['train', 'Train models', 'New run takes you from a table to ranked models. Agent Lab plans the next experiments for you to approve. Code holds your scripts and notebooks.'],
  ['ship', 'Ship the winner', 'Reproduce rebuilds a winning model and checks that the scores match. Production registers, serves and monitors it.'],
  ['assistant', 'Ask the assistant', 'Ask about your data, your results or how the app works. It uses your own Claude Code, Codex or OpenCode login.'],
  ['palette', 'Find anything', 'The command palette searches every command, project and run. This tour is in there too.'],
  ['start', 'Start here', 'Choose what you want to do with your table. If you do not have one yet, New run has sample datasets that need no account.'],
];
let tourStep = 0;

function showTourStep(i) {
  const [key, title, text] = tourSteps[tourStep = i], last = i === tourSteps.length - 1;
  document.documentElement.dataset.tour = key;
  document.body.classList.toggle('navigation-open', !['welcome', 'assistant', 'start'].includes(key));   // a narrow window hides the rail
  $('tour-title').textContent = title;
  $('tour-text').textContent = text;
  $('tour-count').textContent = i ? `${i} of ${tourSteps.length - 1}` : '';
  $('tour-skip').hidden = last;
  $('tour-back').hidden = !i;
  $('tour-next').textContent = !i ? 'Start tour' : last ? 'Done' : 'Next';
  if (!i) $('tour-next').focus();   // Back has just gone
}

async function startTour() {
  await openTab('project');
  main.scrollTop = document.querySelector('.side').scrollTop = 0;
  showTourStep(0);
  $('tour').showModal();
}

let matches = [], selected = 0;
function openPalette() {
  $('command').value = '';
  $('palette').showModal();
  searchCommands();
}

function searchCommands() {
  const entries = [];
  const add = (label, action, detail = 'Command') => entries.push({ label, action, detail });
  add(state.form.data ? 'Resume setup · ' + basename(state.form.data) : 'New run', actions.new);
  if (state.form.data && !state.form.busy) add('New run · Reset setup', () => {
    openTab('new');
    actions['reset-setup']();
  });
  for (const [task, {title, detail}] of Object.entries(runTasks)) {
    add(title + ' · ' + detail, () => chooseTask(task));
  }
  add('New research thread',actions['thread-create']);
  add('Branch current thread',actions['thread-branch']);
  if (researchId() !== 'main') add('Delete current thread', deleteThread);
  for (const t of threadList()) add(t.name,()=>changeThread(t.id),'Thread');
  add('Feature Engineering Studio', actions.features);
  add('Data Studio · Explore datasets and SQL', actions.studio);
  add('Code · Python scripts, notebooks and terminal', actions.code);
  add('Reproduce · Verify or rebuild the winning model', () => actions.reproduce());
  add('Production · Registry, deployment and monitoring', actions.production);
  add('Agent Lab · Goals, memory and proposals', actions.lab);
  for (const m of studioState().library) add(studioName(m), () => openStudioVersion(m.id), 'Dataset · ' + when(m.created));
  if (!state.form.busy) add('New project', actions['create-project']);
  add('Edit project brief', actions['edit-project']);
  if (project.id !== 'local') add('Delete project', () => { editProject(false); deleteProject(); });
  add('Project overview', actions.overview);
  add('Toggle assistant', actions['chat-toggle']);
  add('Switch theme', () => $('theme-toggle').click());
  add('Take the tour', startTour, 'Help');
  if (openWork().includes(currentTab())) add('Close current tab', () => closeTab(currentTab()));
  if (state.live?.running) add('Go to active run', () => switchProject(projects.find(p => p.id === state.live.project), runKey(state.live.dir)));
  const r = state.run;
  if (r && !r.running && !r.waiting) {
    if (r.hasRecipe && r.config?.data && r.savedStatus === 'completed') add('Experiments · Branch and queue candidates', actions.experiments);
    if (r.hasRecipe && r.planner !== 'manual' && !state.form.busy) add('Fork run', actions.fork);
    if (r.winnerId != null) {
      add('Diagnose · Errors, weak groups and cut-off', actions.evaluation);
      add('Try it · Score your own inputs', actions['ev-play']);
      add('Open report', actions.report);
      add('Show files', actions.reveal);
    }
    if (r !== state.live && rowOf(r)) {
      add('Rename run', renameRun);
      add(rowOf(r).star ? 'Remove star from run' : 'Star run', actions['star-run']);
      if (projects.length > 1) add('Move run', moveRun);
      add('Move run to Trash', trashRun);
    }
  }
  for (const p of projects) add(p.name, () => switchProject(p), 'Project');
  for (const row of state.runs) {
    const p = projects.find(p => p.id === row.project);
    if (p) add(`${tableName(row)} · ${row.target} · ${row.name || (row.winner ? modelName(row.winner.model) : row.status || 'No model')}`,
      () => switchProject(p, runKey(row.dir)), `${p.name} · ${row.planner || ''} · ${row.dir}`);
  }
  const words = $('command').value.toLowerCase().trim().split(/\s+/);
  matches = entries.filter(x => words.every(w => (x.label + ' ' + x.detail).toLowerCase().includes(w)));
  $('results').innerHTML = matches.map((x, i) => `<button type="button" id="option-${i}" role="option" tabindex="-1" data-index="${i}"><span>${esc(x.label)}</span><small>${esc(x.detail)}</small></button>`).join('') || '<p class="dim">No matching commands, projects or runs.</p>';
  selectCommand(0);
}

function selectCommand(i) {
  $('results').querySelector('[aria-selected=true]')?.setAttribute('aria-selected', 'false');
  if (!matches.length) return $('command').removeAttribute('aria-activedescendant');
  selected = (i + matches.length) % matches.length;
  const item = $('option-' + selected);
  item.setAttribute('aria-selected', 'true');
  $('command').setAttribute('aria-activedescendant', item.id);
  item.scrollIntoView({ block: 'nearest' });
}

function bindPalette() {
  const run = i => {
    if (!matches[i]) return;
    $('palette').close();
    matches[i].action();
  };
  $('shortcut').textContent = navigator.platform.includes('Mac') ? '⌘ K' : 'Ctrl K';
  $('command').oninput = searchCommands;
  $('results').onclick = e => run(e.target.closest('[data-index]')?.dataset.index);
  $('palette').onkeydown = e => {
    if (e.isComposing) return;
    if (e.key === 'Enter') { e.preventDefault(); run(selected); }
    if (['ArrowDown', 'ArrowUp'].includes(e.key)) {
      e.preventDefault();
      selectCommand(selected + (e.key === 'ArrowDown' ? 1 : -1));
    }
  };
  document.addEventListener('keydown', e => {
    if (e.target.closest?.('.xterm') || document.querySelector('dialog[open]') || !(e.metaKey || e.ctrlKey)) return;
    if (e.key.toLowerCase() === 'k') { e.preventDefault(); openPalette(); }
    if (e.ctrlKey && e.key === 'Tab') {
      e.preventDefault();
      const tabs = ['project', ...openWork()];
      resumeTab(tabs[(tabs.indexOf(currentTab()) + (e.shiftKey ? -1 : 1) + tabs.length) % tabs.length]);
    }
  });
}
