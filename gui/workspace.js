// Threads own their tab lists and setup drafts. A run can keep training off screen.
let projects = [], project, sessionKey, navigation = 0;
const desks = new Map();
const desk = () => desks.get(project.id);
const openProjects = () => projects.filter(p => !p.archived);
const home = () => projects.find(p => p.id === 'local');
const projectRuns = (p = project) => state.runs.filter(r => r.project === p.id);
// Runs at rest, neither training nor waiting to resume.
const savedRuns = (p = project) => projectRuns(p).filter(r => r.dir !== state.live?.dir && !queuedRun(r.dir));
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

// The Library lists what the project keeps. A step of a setup stays in New run, and an action on
// one run stays on that run's page, so neither has to guess what it is about.
// `opens` is what the first visit does: it follows the thread's focus.
const projectTools = {
  studio: { name: 'Data', glyph: 'table', opens: 'thread-data' },
  runs: { name: 'Runs', glyph: 'run', badge: 'runs-badge' },
  lab: { name: 'Experiments', glyph: 'lab', badge: 'lab-badge', opens: 'thread-plan' },
  production: { name: 'Models', glyph: 'cube', badge: 'prod-badge' },
  code: { name: 'Code', glyph: 'code', opens: 'thread-code' },
};
// The centre holds Home, a thread, or a page with its thread beside it.
const layoutOf = view => ({ project: 'home', thread: 'thread' }[view] || 'page');

async function initWorkspace() {
  $('project-nav').innerHTML = Object.entries(projectTools).map(([view, tool]) =>
    `<button data-action="tool" data-view="${view}">${icon(tool.glyph)}${tool.name}${tool.badge ? `<span id="${tool.badge}"></span>` : ''}</button>`
  ).join('');
  const [workspace, runs, queued] = await Promise.all([api.workspace(), api.listRuns(), api.queued()]);
  state.runs = runs;
  state.queued = queued.map(({ thread, ...w }) => ({ profile: null, experiments: [], ...w,
    threadOwner: { owner: w.project, id: thread || 'main' }, running: false, waiting: true }));
  projects = workspace.projects;
  sessionKey = 'mlagent.workspace.' + workspace.root;
  const saved = remembered(sessionKey, {});
  // Someone new gets the tour until they finish or skip it. Anyone with a saved session already knows the app.
  if (!saved.project && !remembered('mlagent.tour')) remember('mlagent.tour', 'due');
  for (const p of projects) {
    const s = saved.sessions?.[p.id];
    const valid = new Set(['new', 'features', 'studio', 'lab', 'code', 'production', 'runs', 'thread', ...runs.filter(r => r.project === p.id).map(r => runKey(r.dir))]);
    const tabs = ['project', ...(s?.tabs || []).filter(k => valid.has(k))];
    desks.set(p.id, { threadId:p.threads?.some(t=>t.id===s?.thread) ? s.thread : 'main', tabs, active: tabs.includes(s?.active) ? s.active : 'project', form: newForm(), views: new Map(),
      lab: newLab(workspace.agents[p.id]), studio: newStudio(workspace.datasets?.[p.id] || []) });
  }
  await switchProject(openProjects().find(p => p.id === saved.project) || home());
  if (state.queued.length && remembered('mlagent.queueResumes', false)) releaseQueue().catch(console.error);
  refreshSchedules();
}

function rememberView() {
  if (!project) return;
  const view = { scroll: main.scrollTop, expanded: state.expanded };
  const run = state.run;
  // Retain only open sessions. Their pending requests update the same object.
  if (run?.evaluation || run?.reproduce) {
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
  const last = desks.get(p.id).active;   // the page of all projects belongs to none of them
  return openTab(key || (last === 'projects' ? 'project' : last), true, p, !key);
}

function resumeTab(key, capture = true) {
  return openTab(key, capture, project, true);
}

async function openTab(key, capture = true, target = project, resume = false) {
  const request = ++navigation;
  if (resume && target === project && key === currentTab()) return;
  const d = desks.get(target.id), moved = target !== project;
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
  if (moved) {
    project = target;
    state.form = d.form;
    state.runQuery = '';
    $('project-picker').innerHTML = projectOptions(openProjects());
    $('project-picker').value = project.id;
  }
  if (d.views.get(key)?.run && d.views.get(key).run !== run) d.views.delete(key);
  if (key !== 'settings') {   // Settings belongs to no project, and Back returns to what was active
    if (!d.tabs.includes(key)) d.tabs.push(key);
    d.active = key;
    if (key === 'lab' && d.lab) d.lab.stamp = '';   // read again what may have changed since
  }
  state.run = run;
  if (run && !run.running && !run.waiting) selectReference(projectRuns().find(r=>r.dir===run.dir));
  state.view = run ? 'run' : key;
  state.expanded = d.views.get(key)?.expanded || new Set();
  saveSession();
  render();
  if (moved) loadLinks();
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

// Tabs hold open work: runs, and a setup that has data. The Library stays in the sidebar.
const openWork = () => desk().tabs.filter(k => k.startsWith('run:') || k === 'new' && state.form.data);

function openTool(k) {
  const { opens } = projectTools[k];
  if (k === currentTab()) return;
  return opens && !desk().tabs.includes(k) ? actions[opens]() : resumeTab(k);
}

function renderTabs() {
  const version = studioState().library.find(m => m.id === researchFocus().data);
  const source = version ? studioName(version) : state.form.data && basename(state.form.data);
  const about = { studio: source, lab: labPending() && 'Review plan', code: researchFocus().file };
  const mark = (link, here) => here ? link.setAttribute('aria-current', 'page') : link.removeAttribute('aria-current');
  for (const link of $('project-nav').querySelectorAll('button')) {
    const k = link.dataset.view;
    link.title = [projectTools[k].name, about[k]].filter(Boolean).join(' · ');
    mark(link, k === currentTab());
  }
  mark($('all-projects'), state.view === 'projects');
  const open = state.view === 'features' ? 'new' : currentTab();   // Features is a step of the setup
  mark($('new-run'), open === 'new');
  mark($('new-thread'), state.view === 'project');
  $('project-count').textContent = openProjects().length;
  const waits = state.queued.filter(r => r.project === project.id).length;
  $('runs-badge').textContent = projectLive()?.running ? 'Training' : waits ? waits + ' waiting' : '';
  $('tabs').innerHTML = openWork().map(k => {
    const r = k !== 'new' && (projectLive()?.dir === k.slice(4) ? state.live : queuedRun(k.slice(4)) || projectRuns().find(r => r.dir === k.slice(4)));
    // The data and target first, as in the runs list: runs of one table often share a winner.
    const [data, target, name, at = ''] = k === 'new' ? [basename(state.form.data), '', 'New run'] : !r ? ['', '', k.slice(4)]
      : [tableName(r), r.target, r.running ? 'Training' : r.waiting ? 'Waiting' : runName(r), r.mtime && whenShort(r.mtime)];
    const label = [data, target, name, at].filter(Boolean).join(' · ');
    return `<div class="tab" ${k === open ? 'aria-current="page"' : ''}>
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
  text: {
    title: 'Text', detail: 'Topics, sentiment, labels and more',
    hint: 'Choose a table with a column of texts. No target is required. To predict something from texts, use Predict.',
    plot: '<path d="M8 12H62M8 24H98M8 36H46M66 36H102M8 48H80" stroke-width="3" opacity=".35"/>' +
      '<path d="M68 12H90M50 36H60" stroke-width="7" stroke-linecap="round"/><path d="M86 48H100" stroke-width="7" stroke-linecap="round" opacity=".6"/>',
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
const dismissed = (p = project) => remembered(`${sessionKey}.dismissed.${p.id}`, []);

function needs(p = project) {
  const list = [], runs = savedRuns(p), groups = new Map();
  const add = (key, note, title, text, label, action, data = {}) => list.push({ key, note, title, text, label, action, data });
  for (const s of scoring) {
    if (s.project !== p.id || !(s.last?.alert || s.last?.failed)) continue;
    const version = runs.flatMap(r => r.versions || []).find(v => v.name === s.model && v.stage === 'production')?.id;
    add(`${s.key} ${s.last.at}`, '', s.last.failed ? `Scheduled scoring of ${s.model} failed` : `The data for ${s.model} has shifted`,
      s.last.text, 'Open monitor', 'workflow', { step: 'monitor', version });
  }
  const held = heldRuns(p.id);
  if (held.length) add('queue ' + held.map(r => r.dir).join(' '), '', `${plural(held.length, 'run')} ${held.length === 1 ? 'was' : 'were'} waiting when MLAgent closed`,
    'Nothing trains until you start the queue.', 'Start the queue', 'start-queue');
  const plan = labPending(desks.get(p.id));
  if (plan) add('plan ' + plan.id, 'Plan ready', 'An experiment plan is waiting for you', plan.objective, 'Review plan', 'lab-plan-open');
  for (const r of runs) groups.set(projectKey(r), [...(groups.get(projectKey(r)) || []), r]);
  // ponytail: the three newest data and target pairs, so an old workspace does not open on a wall of reminders.
  for (const [key, rows] of [...groups].slice(0, 3)) {
    const last = rows[0], done = rows.filter(r => r.status === 'completed' && r.winner && !r.replay);
    if (last.round && last.dir !== state.live?.dir) {
      add('round ' + last.dir, 'Run stopped', `${last.name || 'A run on ' + tableName(last)} stopped while trying more models`,
        'Its winner is unchanged, and the models it finished are saved. Resume it to carry on.', 'Open run', 'open-run', { dir: last.dir });
    }
    if (['searching', 'finalizing'].includes(last.status) && !schedules[key]?.last?.running) {
      add('stopped ' + last.dir, last.paused ? 'Run paused' : 'Run stopped', `${last.name || 'A run on ' + tableName(last)} ${last.paused ? 'is paused' : 'stopped before it finished'}`,
        'What it finished is saved. Resume it to carry on.', 'Open run', 'open-run', { dir: last.dir });
    }
    const r = done.find(x => x.star) || done[0], h = r?.holdout;
    if (!h || rows.some(x => currentVersions(x).length)) continue;
    const name = r.name || `${modelName(r.winner.model)} on ${tableName(r)}`, found = headline(r), metric = metricName(r.metric);
    const drop = (r.winner.score - h.score) * (lowerIsBetter(r.metric) ? -1 : 1);
    const outside = h.interval && (lowerIsBetter(r.metric) ? r.winner.score < h.interval[0] : r.winner.score > h.interval[1]);
    if (outside && drop > r.winner.score_std) add('slipped ' + r.dir, 'Score dropped', `${name} did worse on held-out rows`,
      `${capital(metric)} of ${found.text}, against ${rounded(r.winner.score, found.err)} during the search.`, 'Diagnose', 'workflow', { step: 'evaluation', dir: r.dir });
    else if (r.hasRecipe) add('ready ' + r.dir, 'Register?', `${name} is ready to register`,
      `${capital(metric)} of ${found.text} on ${plural(h.rows, 'held-out row')}.`, 'Review', 'workflow', { step: 'register', dir: r.dir });
  }
  if (runs.length && !p.goal) add('goal', '', 'This project has no goal', 'Experiments and the assistant plan better with one.', 'Add goal', 'edit-project');
  const hidden = new Set(dismissed(p));
  return list.filter(n => !hidden.has(n.key));
}

// A reminder about a run belongs to the threads linked to that run, and a plan to the thread that asked for it.
// The rest belong to the project, and Home lists them.
function needThreads(n) {
  if (n.action === 'lab-plan-open') return [researchId()];
  return n.data.dir ? threadList().filter(t => desk().links?.[t.id]?.includes(n.data.dir)).map(t => t.id) : [];
}
const threadNeeds = (id = researchId()) => needs().filter(n => needThreads(n).includes(id));
const homeNeeds = () => needs().filter(n => !needThreads(n).length);

function needsList(list, heading) {
  return !list.length ? '' : `${heading ? `<h2>${list.length === 1 ? '1 thing needs' : list.length + ' things need'} you</h2>` : ''}<ul>${list.map(n =>
    `<li><div><b>${esc(n.title)}</b><p>${esc(n.text)}</p></div>
      <button class="btn" data-action="${n.action}" ${Object.entries(n.data).map(([k, v]) => `data-${k}="${esc(v)}"`).join(' ')}>${n.label}</button>
      <button class="btn quiet icon" data-action="dismiss-need" data-key="${esc(n.key)}" aria-label="Dismiss: ${esc(n.title)}" title="Dismiss">×</button></li>`).join('')}</ul>`;
}

// New information arrives while a list is open. A focused list is left alone.
function refreshNeeds() {
  const box = main.querySelector('.needs');
  if (box && !box.contains(document.activeElement)) box.innerHTML = needsList(homeNeeds(), true);
  renderThreads();
}

// Home asks one question and holds the composer every thread uses, so a first message is typed where the
// later ones are. Below it: a run set up by hand, and what waits for you outside any thread.
function overview() {
  return `<div class="page overview">
    <section class="home-start"><h1>What do you want to predict?</h1><div id="home-composer"></div></section>
    <div class="home-rest">${homeRest()}</div>
  </div>`;
}

function homeRest() {
  const fresh = !projectRuns().length && !project.analyses?.length;
  return `<h2 class="home-label">Start a run</h2>
    ${taskChoices()}
    <section class="needs" aria-label="Needs you">${needsList(homeNeeds(), true)}</section>
    ${fresh ? `<h2 class="home-label">Or try a sample</h2>${sampleChoices(state.form.busy)}` : workflowPanel()}
    ${analysisHistory()}
    ${fresh && !project.goal && !project.notes ? '' : `<section class="brief"><h2>Project brief</h2>
      ${project.goal ? `<p>${esc(project.goal)}</p>` : '<p class="dim">No goal yet. Experiments and the assistant plan better with one.</p>'}
      ${project.notes ? `<p class="dim">${esc(project.notes)}</p>` : ''}
      <button class="btn" data-action="edit-project">${icon('edit')} Edit project</button></section>`}`;
}

// Only what is below the composer is redrawn, so new results never interrupt typing.
function paintHome() {
  const rest = main.querySelector('.home-rest');
  if (rest) return void (rest.innerHTML = homeRest());
  main.innerHTML = overview();
  $('home-composer').append($('chat-form'));
}

// Every run of the project, one click below the Library. renderRuns fills the list.
function runsPage() {
  return `<div class="page runs-page">
    <header class="head"><div><h1>Runs</h1><p class="dim"><span id="run-count"></span>, grouped by table and target.</p></div>
      <div class="actions"><button class="btn" data-action="replay-import">${icon('upload')} Open replay ZIP</button>
        <button class="btn primary" data-action="new">New run</button></div></header>
    <label class="run-search">${icon('search')}<input id="run-search" type="search" placeholder="Search by table, target, model or planner" aria-label="Search runs" value="${esc(state.runQuery)}"></label>
    <ul id="runs" class="projects" aria-label="Runs, grouped by data and target"></ul>
  </div>`;
}

// ------------------------------------------------------------------ all projects

// Every project on one page, and its runs sorted between them. The markup follows the projects and runs
// alone, so it is replaced only when they change. syncSort puts back what was typed, ticked and folded.
const sorting = { tab: 'projects', query: '', picked: new Set(), shut: new Set(), to: null, note: '' };
let painted = '';
const projectOf = el => projects.find(p => p.id === el.dataset.id);

function datasetCount(p, rows) {
  const families = new Map((desks.get(p.id).studio?.library || []).map(m => [m.path, m.family]));
  const datasets = new Set(families.values());
  for (const { data } of [...rows, ...(p.analyses || [])]) {
    if (data && !versionGone(data)) datasets.add(families.get(data) || data);
  }
  return datasets.size;
}

function projectCard(p) {
  const rows = savedRuns(p), live = state.live?.project === p.id && state.live;
  const served = rows.flatMap(r => r.versions || []).filter(v => v.stage === 'production').length;
  const waits = state.queued.filter(r => r.project === p.id).length, todo = needs(p).length;
  const now = [live && (live.running ? 'Training' + (live.limits ? ` · ${live.budget.experiments} of ${live.limits.max_experiments}` : '') : live.error ? 'Run failed' : 'Finishing'),
    waits && `${waits} waiting`, todo && `${todo} to do`].filter(Boolean).join(' · ');
  const stat = (glyph, text) => `<span>${icon(glyph)}${text}</span>`;
  const tool = (action, glyph, label) => `<button class="btn quiet icon" data-action="${action}" data-id="${esc(p.id)}" title="${label}" aria-label="${label} ${esc(p.name)}">${icon(glyph)}</button>`;
  return `<article class="project-card${p === project ? ' current' : ''}">
    <h2><button data-action="open-project" data-id="${esc(p.id)}">${esc(p.name)}</button>${p === project ? '<span class="tag">Current</span>' : ''}</h2>
    <p class="dim">${esc(p.goal || (p.id === 'local' ? 'Runs from the terminal and runs without a project land here.' : 'No goal yet.'))}</p>
    <p class="project-stats">${stat('table', plural(datasetCount(p, rows), 'dataset'))}${stat('run', plural(rows.length, 'run'))}${served ? stat('production', served + ' in production') : ''}</p>
    <footer><b>${esc(now)}</b>${rows.length ? `<time title="Latest run, ${esc(when(rows[0].mtime))}">${esc(whenShort(rows[0].mtime))}</time>` : '<span>No runs yet</span>'}</footer>
    <div class="card-tools">${tool('edit-project', 'edit', 'Edit')}${p.id === 'local' ? '' : tool('archive-project', 'archive', 'Archive')}</div>
  </article>`;
}

function sortRuns(open) {
  return `<div class="sort-tools"><p class="dim" id="sort-note" role="status"></p>
      <label class="run-search">${icon('search')}<input id="sort-filter" type="search" placeholder="Filter runs" aria-label="Filter runs"></label></div>
    <div class="run-sorter">${open.map(p => {
      const groups = new Map();
      for (const r of savedRuns(p)) groups.set(projectKey(r), [...(groups.get(projectKey(r)) || []), r]);
      return `<details data-project="${esc(p.id)}"><summary><b>${esc(p.name)}</b><small>${plural(savedRuns(p).length, 'run')}</small></summary>
        ${[...groups.values()].map(rows => `<div class="sort-group">
          <label class="sort-head"><input type="checkbox" data-all>${icon('table')}<b>${esc(tableName(rows[0]))}</b><i>${esc(rows[0].target ?? '?')}</i><small>${plural(rows.length, 'run')}</small></label>
          ${rows.map(r => `<label class="sort-row"><input type="checkbox" name="run" value="${esc(r.dir)}" data-text="${esc(runText(r))}">
            <span>${r.star ? STAR : ''}${esc(runName(r))}</span>
            <span class="dim">${esc(r.replay ? 'Replay' : PLANNER_SHORT[String(r.planner ?? '').split(':')[0]] ?? '')}</span>
            <span>${r.winner ? `${headline(r).text} <small>${esc(metricName(r.metric))}</small>` : '—'}</span>
            <time title="${esc(when(r.mtime))}">${esc(whenShort(r.mtime))}</time></label>`).join('')}
        </div>`).join('')}
        <p class="dim none">${groups.size ? 'No run here matches the filter.' : 'No runs yet.'}</p>
      </details>`;
    }).join('')}</div>
    <footer class="sort-bar" hidden><b id="sort-count" aria-live="polite"></b>
      <label>Move to <select id="sort-to">${projectOptions(open)}</select></label>
      <button class="btn primary" data-action="sort-move"></button><button class="btn quiet" data-action="sort-clear">Clear</button></footer>`;
}

function projectsPage() {
  const open = openProjects(), archived = projects.filter(p => p.archived), latest = p => savedRuns(p)[0]?.mtime || 0;
  const sort = sorting.tab === 'runs' && open.length > 1;
  const tab = (key, label) => `<button data-action="projects-tab" data-tab="${key}" aria-pressed="${sort === (key === 'runs')}">${label}</button>`;
  return `<div class="page projects-page">
    <header class="head"><div><h1>Projects</h1>
      <p class="dim">${plural(open.length, 'project')} · ${plural(open.flatMap(p => savedRuns(p)).length, 'run')}${state.live?.running ? ' · 1 training now' : ''}</p></div>
      <button class="btn primary" data-action="create-project" ${state.form.busy ? 'disabled' : ''}>New project</button></header>
    ${open.length > 1 ? `<nav class="studio-sections" aria-label="Projects">${tab('projects', 'Projects')}${tab('runs', 'Sort runs')}</nav>` : ''}
    ${sort ? sortRuns(open) : `<div class="project-cards">${open.toSorted((a, b) => latest(b) - latest(a)).map(projectCard).join('')}</div>
      ${archived.length ? `<section class="archived-projects"><h2>Archived</h2>
        <p class="dim">Left out of the project picker and the command palette. Runs, datasets and models stay where they are.</p>
        <ul>${archived.map(p => `<li><b>${esc(p.name)}</b><span class="dim">${plural(projectRuns(p).length, 'run')}</span>
          <button class="btn" data-action="restore-project" data-id="${esc(p.id)}" aria-label="Restore ${esc(p.name)}">Restore</button></li>`).join('')}</ul></section>` : ''}`}
  </div>`;
}

function paintProjects() {
  const html = projectsPage();
  if (html === painted && main.firstElementChild?.matches('.projects-page')) return;
  main.innerHTML = painted = html;
  syncSort();
}

function syncSort() {
  const list = main.querySelector('.run-sorter');
  if (!list) return;
  const words = sorting.query.toLowerCase().split(/\s+/).filter(Boolean), boxes = [...list.querySelectorAll('[name=run]')];
  if ($('sort-filter').value !== sorting.query) $('sort-filter').value = sorting.query;
  sorting.picked = new Set(boxes.map(box => box.value).filter(dir => sorting.picked.has(dir)));   // a run that left the list is no longer picked
  for (const box of boxes) {
    box.checked = sorting.picked.has(box.value);
    box.parentElement.hidden = !words.every(w => box.dataset.text.includes(w));
  }
  for (const group of list.querySelectorAll('.sort-group')) {
    const shown = [...group.querySelectorAll('.sort-row:not([hidden]) input')], on = shown.filter(box => box.checked).length, all = group.querySelector('[data-all]');
    group.hidden = !shown.length;
    all.checked = on > 0 && on === shown.length;
    all.indeterminate = on > 0 && on < shown.length;
  }
  for (const part of list.children) {
    part.open = !sorting.shut.has(part.dataset.project);
    part.querySelector('.none').hidden = !!part.querySelector('.sort-group:not([hidden])');
  }
  const count = sorting.picked.size, unseen = boxes.filter(box => box.checked && box.parentElement.hidden).length;
  $('sort-to').value = openProjects().some(p => p.id === sorting.to) ? sorting.to : project.id;
  main.querySelector('.sort-bar').hidden = !count;
  $('sort-count').textContent = `${plural(count, 'run')} selected${unseen ? `, ${unseen} hidden by the filter` : ''}`;
  main.querySelector('[data-action=sort-move]').textContent = `Move ${plural(count, 'run')}`;
  $('sort-note').textContent = sorting.note || 'Tick runs, or a table to take all of its runs. Then choose where they go.';
}

async function moveSorted() {
  const to = projects.find(p => p.id === $('sort-to').value);
  const rows = state.runs.filter(r => sorting.picked.has(r.dir) && r.project !== to.id);
  if (rows.some(r => inChat(r.dir))) return alert('The assistant is working on one of these runs. Let it finish or stop it, then move them.');
  try {
    if (rows.length) await api.moveRun(rows.map(r => r.dir), to.id);
    for (const r of rows) {
      const d = desks.get(r.project), key = runKey(r.dir);
      d.tabs = d.tabs.filter(k => k !== key);
      d.views.delete(key);
      if (d.active === key) d.active = 'project';
    }
    if (rows.some(r => r.dir === state.lastRun?.dir)) state.lastRun.project = to.id;
    sorting.note = rows.length ? `Moved ${plural(rows.length, 'run')} to ${to.name}.` : `Those runs are already in ${to.name}.`;
    sorting.picked.clear();
    saveSession();
    await refreshRuns();
    syncSort();
    $('sort-filter').focus();
  } catch (err) { alert(errText(err)); }
}

async function archiveProject(p, archived) {
  try {
    if (archived && p === project && state.form.busy) throw new Error('Wait for the current setup step to finish.');
    await api.archiveProject(p.id, archived);
    p.archived = archived;
    if (p === project) await switchProject(home(), 'projects');
    $('project-picker').innerHTML = projectOptions(openProjects());
    $('project-picker').value = project.id;
    render();
    refocus(`[data-action=${archived ? 'restore' : 'open'}-project][data-id="${p.id}"]`);
  } catch (err) { alert(errText(err)); }
}

function projectBrief() {
  const recent = projectRuns().slice(0, 8).map(r => JSON.stringify({
    run: r.dir, name: r.name || undefined, dataset: tableName(r), target: r.target, status: r.status,
    model: r.winner?.model, metric: r.metric, cv: r.winner?.score,
  }).slice(0, 350));
  return [`Project: ${project.name}`, `Goal: ${project.goal}`, `Notes: ${project.notes}`,
    labMemory(), 'Recent project runs (scores may use different data, metrics or splits):', ...recent].join('\n');
}

// Without a project to edit, the form makes a new one.
function editProject(p) {
  const form = $('project-form');
  form.dataset.id = p?.id || '';
  $('editor-title').textContent = p ? 'Edit project' : 'New project';
  $('save-project').textContent = p ? 'Save changes' : 'Create project';
  for (const field of ['name', 'goal', 'notes']) form.elements[field].value = p?.[field] || '';
  form.querySelector('.error').textContent = '';
  $('delete-project').hidden = !p || p.id === 'local';
  $('editor').showModal();
}

async function deleteProject(p = project) {
  const runs = projectRuns(p), library = desks.get(p.id).studio?.library || [], form = $('project-form');
  if (setupBusy() || [...chat.working.keys(), ...chat.queue.map(q => q.thread)].some(key => key.split(':')[1] === p.id)) {
    return alert('Finish the current action before deleting this project.');
  }
  const paths = new Set(library.map(m => m.path));
  if (trainingOn(paths)) return alert('A run is training on this project’s data or waiting to. Stop it or remove it from the queue first.');
  const elsewhere = state.runs.filter(r => r.project !== p.id && paths.has(r.data)).length;
  if (!confirm([`Delete “${p.name}”?`,
    `Its ${plural(runs.length, 'run')}, ${plural(library.length, 'dataset version')}, registered models, analyses, code and conversations move to the Trash, and its schedules stop.`,
    elsewhere && `${plural(elsewhere, 'run')} in other projects trained on its data. Their models and scores stay, but they can no longer be resumed, forked or checked against its rows.`,
    'The project itself cannot be restored.'].filter(Boolean).join(' '))) return;
  form.inert = true;
  try {
    await api.trashProject(p.id);
    projects = projects.filter(x => x !== p);
    if (state.live?.project === p.id) state.live = null;   // a failed run is still held as the live one
    if (state.lastRun?.project === p.id) state.lastRun = null;
    $('editor').close();
    if (project === p) await switchProject(home(), state.view === 'projects' ? 'projects' : undefined);
    desks.delete(p.id);
    $('project-picker').innerHTML = projectOptions(openProjects());
    $('project-picker').value = project.id;
    saveSession();
    await refreshRuns();
    refreshSchedules();
  } catch (err) { alert(errText(err)); }
  finally { form.inert = false; }
}

const inChat = key => chat.working.has(key) || chat.queue.some(q => q.thread === key);
const runInChat = () => inChat(state.run.dir);

function renameRun() {
  const { name, winner, tried } = rowOf(state.run), form = $('rename-form');
  form.elements.name.value = name || '';
  form.elements.name.placeholder = runName({ winner, tried });
  form.querySelector('.error').textContent = '';
  $('rename').showModal();
}

// The same question, more tries. Another table, target, metric or split is another run.
async function tryMore({ maxExperiments = 10, budget } = {}) {
  const run = state.run, form = $('extend-form'), f = form.elements, { kind } = plannerParts(run.planner);
  const last = kind === 'openai' ? 'llm' : kind;
  f.planner.innerHTML = studioOptions(Object.entries(PLANNERS), Object.hasOwn(PLANNERS, last) ? last : 'fake');
  f.maxExperiments.value = maxExperiments;
  f.budget.value = budget ?? Math.max(10, Math.ceil(run.config.budget_s));
  form.querySelector('.error').textContent = '';
  form.querySelector('.btn.primary').disabled = true;
  $('extend').showModal();
  let why;
  try { why = await api.separate(run.dir); } catch (err) { why = errText(err); }
  form.querySelector('.error').textContent = why ? `This run cannot take more models: ${why}. Start a new run on its table instead.` : '';
  form.querySelector('.btn.primary').disabled = !!why;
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
  form.elements.destination.innerHTML = projectOptions(openProjects().filter(p => p !== project));
  form.querySelector('.error').textContent = '';
  $('move').showModal();
}

function bindWorkspace() {
  bindResearch();
  bindComposer();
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
        Object.assign(projects.find(q => q.id === id), p);
        $('project-picker').innerHTML = projectOptions(openProjects());
        $('project-picker').value = project.id;
        render();
        renderChat();
      } else {
        projects.push(p);
        desks.set(p.id, { tabs: ['project'], active: 'project', form: newForm(), views: new Map() });
        await switchProject(p, state.view === 'projects' ? 'projects' : undefined);   // made while sorting, it is where runs go next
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
  $('extend-form').onsubmit = async e => {
    e.preventDefault();
    const run = state.run, owner = project.id;
    try {
      const { dir, queued } = await api.extendRun(owner, run.dir, Object.fromEntries(new FormData(e.target)));
      $('extend').close();
      launched({ dir, queued, project: owner, target: run.target, data: run.data, status: 'Loading the data and the models so far' });
      recordWork('run', dir, 'Trying more models · ' + basename(run.data) + ' → ' + run.target, threadOwner(owner));
      if (state.run === run) await openTab(runKey(dir), false);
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
    'close-tab': el => closeTab(el.dataset.key), 'move-run': moveRun, 'rename-run': renameRun, 'more-models': tryMore, 'trash-run': trashRun,
    'star-run': () => labelRun({ star: !rowOf(state.run).star }).catch(err => alert(errText(err))),
    'create-project': () => editProject(), 'edit-project': el => editProject(el?.dataset.id ? projectOf(el) : project),
    'delete-project': () => deleteProject(projects.find(p => p.id === $('project-form').dataset.id)),
    projects: () => resumeTab('projects'), 'open-project': el => switchProject(projectOf(el)),
    'projects-tab': el => { sorting.tab = el.dataset.tab; render(); refocus(`[data-action=projects-tab][data-tab=${sorting.tab}]`); },
    'archive-project': el => archiveProject(projectOf(el), true), 'restore-project': el => archiveProject(projectOf(el), false),
    'sort-move': moveSorted, 'sort-clear': () => { sorting.picked.clear(); syncSort(); $('sort-filter').focus(); },
    'dismiss-need': el => {
      const all = [...dismissed(), el.dataset.key], box = el.closest('.needs');
      remember(`${sessionKey}.dismissed.${project.id}`, all.slice(-200));
      el.blur();   // a focused list is left alone
      refreshNeeds();
      (box.querySelector('button') || chatInput).focus();
    },
    cancel: el => el.closest('dialog').close(), palette: openPalette,
    'tour-back': () => showTourStep(tourStep - 1),
    'tour-next': () => tourStep < tourSteps.length - 1 ? showTourStep(tourStep + 1) : $('tour').close(),
  });
  main.addEventListener('change', e => {
    const el = e.target, group = el.closest('.sort-group');
    if (el.id === 'sort-to') sorting.to = el.value;
    if (!group) return;
    for (const box of el.name === 'run' ? [el] : group.querySelectorAll('.sort-row:not([hidden]) input')) {
      if (el.checked) sorting.picked.add(box.value);
      else sorting.picked.delete(box.value);
    }
    sorting.note = '';
    syncSort();
  });
  main.addEventListener('input', e => {
    if (e.target.id === 'run-search') { state.runQuery = e.target.value; renderRuns(); }
    if (e.target.id !== 'sort-filter') return;
    sorting.query = e.target.value;
    syncSort();
  });
  main.addEventListener('toggle', e => {   // it does not bubble
    const id = e.target.dataset?.project;
    if (!id) return;
    if (e.target.open) sorting.shut.delete(id);
    else sorting.shut.add(id);
  }, true);
  bindPalette();
  bindSettings();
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
  ['projects', 'Projects', 'A project keeps its datasets, runs and notes together. Switch between projects here, or add one with +. All projects shows every project and sorts runs between them.'],
  ['threads', 'Threads', 'A thread is one piece of work with the assistant, together with the runs and data it touched. The ones that wait for you come first, then the ones still working. New thread, above, starts another.'],
  ['train', 'Train models', 'New run takes you from a table to ranked models, and can build new features on the way.'],
  ['library', 'The Library', 'What the project keeps. Data opens a table to check, clean and query. Runs lists every run. Experiments designs the next candidates. Models registers a winner, serves it and monitors it. Code holds scripts and notebooks.'],
  ['palette', 'Find anything', 'Search finds every command, project and run. This tour is in there too.'],
  ['ask', 'Ask the assistant', 'Ask about your data, your results or how the app works. A message sent from here starts a new thread. The assistant uses your own Claude Code, Codex or OpenCode login.'],
  ['start', 'Start here', 'Choose what you want to do with your table. If you do not have one yet, New run has sample datasets that need no account.'],
];
let tourStep = 0;

function showTourStep(i) {
  const [key, title, text] = tourSteps[tourStep = i], last = i === tourSteps.length - 1;
  document.documentElement.dataset.tour = key;
  document.body.classList.toggle('navigation-open', !['welcome', 'ask', 'start'].includes(key));   // a narrow window hides the rail
  foldSide(false);   // so does folding it
  // In a short window, what this step points at can be below the fold.
  // The card is out of the page while it scrolls, or the browser can keep it where the unscrolled page had it.
  $('tour').style.display = 'none';
  [...document.querySelectorAll('.side *, #chat-input, .task-choices')].find(el => getComputedStyle(el).anchorName.includes('--tour-from'))?.scrollIntoView();
  $('tour').style.display = '';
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
  add('New thread · Ask from Home', actions['thread-new']);
  add('New thread · Name it first', actions['thread-create']);
  add('Branch current thread',actions['thread-branch']);
  if (researchId() !== 'main') {
    add('Rename current thread', actions['thread-rename']);
    add('Delete current thread',actions['thread-delete']);
  }
  for (const t of threadList()) add(t.name, () => openThread(t.id), 'Thread');
  add('Feature Engineering Studio', actions.features);
  add('Data · Explore datasets and SQL in Data Studio', actions.studio);
  add('Runs · Every run of this project', () => openTool('runs'));
  add('Code · Python scripts, notebooks and terminal', actions.code);
  const subject = state.run ? state.run.winnerId != null && rowOf(state.run) : workflowRun();
  if (subject?.hasRecipe) add('Reproduce · Verify or rebuild the winning model',
    () => actions.workflow({ dataset: { step: 'reproduce', dir: subject.dir } }), workflowLabel(subject));
  if (labParents().some(r => r.dir === subject?.dir)) add('Design a neural network · Try it against the winning model',
    () => actions.workflow({ dataset: { step: 'design-network', dir: subject.dir } }), workflowLabel(subject));
  add('Open replay ZIP', actions['replay-import']);
  add('Models · Registry, deployment and monitoring', actions.production);
  add('Experiments · Design candidates, agent suggestions and project memory', actions.lab);
  for (const m of studioState().library) add(studioName(m), () => openStudioVersion(m.id), 'Dataset · ' + when(m.created));
  if (!state.form.busy) add('New project', actions['create-project']);
  add('Edit project brief', actions['edit-project']);
  if (project.id !== 'local') add('Delete project', () => deleteProject());
  add('Home', actions.overview);
  add('All projects · Open, archive and sort runs', actions.projects);
  add('Show or hide the thread beside a page', actions['chat-toggle']);
  add('Show or hide the sidebar', actions['side-toggle']);
  add('Switch between dark and light', () => $('theme-toggle').click());
  for (const [section, about] of Object.entries(settingsSections)) add('Settings · ' + about, () => openSettings(section));
  add('Take the tour', startTour, 'Help');
  if (openWork().includes(currentTab())) add('Close current tab', () => closeTab(currentTab()));
  if (state.live?.running) add('Go to active run', () => switchProject(projects.find(p => p.id === state.live.project), runKey(state.live.dir)));
  const r = state.run;
  if (r && !r.running && !r.waiting) {
    if (labParents().some(x => x.dir === r.dir)) add('Experiments · Add candidates to this run', actions.experiments);
    if (r.hasRecipe && r.planner !== 'manual' && !state.form.busy) add('Fork run', actions.fork);
    if (r.winnerId != null) {
      add('Diagnose · Errors, weak groups and cut-off', actions.evaluation);
      add('Try it · Score your own inputs', actions['ev-play']);
      add('Open report', actions.report);
      add('Show files', actions.reveal);
    }
    if (r !== state.live && rowOf(r)) {
      add('Rename run', renameRun);
      if (state.run.winnerId != null && editable(state.run) && !state.run.replay) add('Try more models', tryMore);
      add(rowOf(r).star ? 'Remove star from run' : 'Star run', actions['star-run']);
      if (openProjects().length > 1) add('Move run', moveRun);
      add('Move run to Trash', trashRun);
    }
  }
  for (const p of openProjects()) add(p.name, () => switchProject(p), 'Project');
  for (const row of state.runs) {
    const p = openProjects().find(p => p.id === row.project);
    if (p) add(`${tableName(row)} · ${row.target} · ${row.winner ? runName(row) : row.name || row.status || 'No model'}`,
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
  for (const el of document.querySelectorAll('kbd[data-key]')) el.textContent = `${navigator.platform.includes('Mac') ? '⌘' : 'Ctrl'} ${el.dataset.key}`;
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
    if (e.key === ',') { e.preventDefault(); openSettings(); }
    // On a Mac, Control with these letters moves the cursor in a message, so only Command counts there.
    if (navigator.platform.includes('Mac') ? e.metaKey : e.ctrlKey) {
      if (e.key.toLowerCase() === 'n' && !e.shiftKey) { e.preventDefault(); actions['thread-new'](); }
      if (e.key.toLowerCase() === 'b' && state.view !== 'settings') { e.preventDefault(); actions['side-toggle'](); }
      if (e.key.toLowerCase() === 'j' && document.body.dataset.layout === 'page') { e.preventDefault(); actions['chat-toggle'](); }
    }
    if (e.ctrlKey && e.key === 'Tab') {
      e.preventDefault();
      const tabs = ['project', ...openWork()];
      resumeTab(tabs[(tabs.indexOf(currentTab()) + (e.shiftKey ? -1 : 1) + tabs.length) % tabs.length]);
    }
  });
}
