// Projects own their tab lists and one setup draft. A run can keep training off screen.
let projects = [], project, sessionKey, navigation = 0;
const desks = new Map();
const desk = () => desks.get(project.id);
const projectRuns = () => state.runs.filter(r => r.project === project.id);
const projectLive = () => state.live?.project === project.id ? state.live : null;
const runKey = dir => 'run:' + dir;
const currentTab = () => state.view === 'run' ? runKey(state.run.dir) : state.view;

function saveSession() {
  const sessions = {};
  for (const [id, d] of desks) sessions[id] = { tabs: d.tabs, active: d.active };
  remember(sessionKey, { project: project.id, sessions });
}

function projectOptions(list) {
  return list.map(p => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join('');
}

async function initWorkspace() {
  const [workspace, runs] = await Promise.all([api.workspace(), api.listRuns()]);
  state.runs = runs;
  projects = workspace.projects;
  sessionKey = 'mlagent.workspace.' + workspace.root;
  const saved = remembered(sessionKey, {});
  for (const p of projects) {
    const s = saved.sessions?.[p.id];
    const valid = new Set(['new', 'features', 'studio', 'lab', 'code', 'production', 'replay', ...runs.filter(r => r.project === p.id).map(r => runKey(r.dir))]);
    const tabs = ['project', ...(s?.tabs || []).filter(k => valid.has(k))];
    desks.set(p.id, { tabs, active: tabs.includes(s?.active) ? s.active : 'project', form: newForm(), views: new Map(),
      lab: newLab(workspace.agents[p.id]), studio: newStudio(workspace.datasets?.[p.id] || []) });
  }
  await switchProject(projects.find(p => p.id === saved.project) || projects[0]);
  refreshSchedules();
}

function rememberView() {
  if (project) desk().views.set(currentTab(), { scroll: main.scrollTop, expanded: state.expanded });
}

async function switchProject(p, key) {
  if (project && state.form.busy && p !== project) {
    $('project-picker').value = project.id;
    return alert('Wait for the current setup step to finish.');
  }
  return openTab(key || desks.get(p.id).active, true, p);
}

async function openTab(key, capture = true, target = project) {
  const request = ++navigation;
  const d = desks.get(target.id);
  let run = null;
  if (key.startsWith('run:')) {
    const dir = key.slice(4);
    if (dir === state.live?.dir && state.live.project === target.id) run = state.live;
    else {
      try {
        if (!state.runs.some(r => r.dir === dir && r.project === target.id)) throw new Error('This run is no longer in the project.');
        run = fromRecord(await api.readRun(dir), dir);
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
  if (!d.tabs.includes(key)) d.tabs.push(key);
  d.active = key;
  state.run = run;
  state.view = run ? 'run' : key;
  state.expanded = d.views.get(key)?.expanded || new Set();
  saveSession();
  render();
  main.scrollTop = d.views.get(key)?.scroll || 0;
  if (capture && document.activeElement !== document.body) main.focus({ preventScroll: true });
  $('tabs').querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}

function closeTab(key) {
  const d = desk();
  const idx = d.tabs.indexOf(key);
  if (idx < 1) return;
  d.tabs.splice(idx, 1);
  if (d.active === key) openTab(d.tabs[Math.min(idx, d.tabs.length - 1)], false);
  else { saveSession(); renderTabs(); }
  d.views.delete(key);
}

function renderTabs() {
  $('project-name').textContent = project.name;
  $('tabs').innerHTML = desk().tabs.map(k => {
    const r = k.startsWith('run:') && (projectLive()?.dir === k.slice(4) ? state.live : projectRuns().find(r => r.dir === k.slice(4)));
    const label = k === 'features' ? 'Features' : k === 'replay' ? 'Reproduce' : k === 'production' ? 'Production' : k === 'code' ? 'Code' : k === 'lab' ? 'Agent Lab' : k === 'studio' ? 'Data Studio' : k === 'project' ? 'Overview' : k === 'new' ? (state.form.sourceRun ? 'Fork run' : 'New run')
      : r ? `${r.running ? 'Training' : r.winner ? modelName(r.winner.model) : tableName(r)} · ${r.mtime ? whenShort(r.mtime) : r.target}` : k.slice(4);
    const title = r ? `${tableName(r)} · ${r.target} · ${r.dir}` : label;
    return `<div class="tab" ${k === currentTab() ? 'aria-current="page"' : ''}>
      <button data-action="tab" data-key="${esc(k)}" title="${esc(title)}">${icon(k === 'lab' ? 'spark' : k === 'project' ? 'clusters' : ['new', 'studio'].includes(k) ? 'table' : 'bars')}<span>${esc(label)}</span></button>
      ${k === 'project' ? '' : `<button data-action="close-tab" data-key="${esc(k)}" aria-label="Close ${esc(label)}">×</button>`}</div>`;
  }).join('');
}

function overview() {
  const rows = projectRuns().filter(r => r.dir !== state.live?.dir);
  const live = projectLive();
  const library = studioState().library;
  const families = new Map(library.map(m => [m.path, m.family]));
  const datasets = new Set([...families.values(), ...rows.map(r => r.data).filter(Boolean).map(p => families.get(p) || p)]);
  const latest = latestVersions(library);
  return `<div class="page overview">
    <header class="head"><div><h1>${esc(project.name)}</h1>
    <p class="dim">${plural(datasets.size, 'dataset')} · ${plural(rows.length, 'saved run')}</p></div>
    <div class="actions"><button class="btn" data-action="edit-project">Edit project</button>
    <button class="btn" data-action="studio">Data Studio</button>
    <button class="btn primary" data-action="new">+ New run</button></div></header>
    ${labState().saved.pending ? '<button class="btn" data-action="lab">Review pending experiment plan →</button>' : ''}
    ${workflowPanel()}
    <section class="brief"><h2>Project brief</h2>
    ${project.goal ? `<p>${esc(project.goal)}</p>` : '<button class="link" data-action="edit-project">Add a goal for the assistant</button>'}
    ${project.notes ? `<p class="dim">${esc(project.notes)}</p>` : ''}
    <button class="btn" data-action="ask-project">${icon('spark')} Ask about this project</button></section>
    ${live ? '<button class="btn" data-action="open-live">Open ' + (live.running ? 'running' : 'failed') + ' experiment</button>' : ''}
    ${latest.length ? `<h2>Saved datasets</h2><div class="overview-data">${latest.slice(0, 5).map(m =>
      `<button class="btn" data-action="studio-version" data-id="${esc(m.id)}">${icon('table')}${esc(studioName(m))}</button>`).join('')}</div>` : ''}
    ${analysisHistory()}
    <h2>Recent runs</h2>
    ${rows.slice(0, 12).map(r => `<button class="recent" data-action="open-run" data-dir="${esc(r.dir)}">
      <span>${esc(tableName(r))}<small>${esc(r.target)}</small></span>
      <span>${esc(r.winner ? modelName(r.winner.model) : r.status || 'No model')}<small>${esc(when(r.mtime))}</small></span>
      <span>${r.winner ? fmt(r.winner.score) : '—'}<small>${r.metric ? 'CV · ' + esc(metricName(r.metric)) : ''}</small></span></button>`).join('') ||
      '<p class="dim">Start a run here or open a run in another project and choose Move run.</p>'}
    </div>`;
}

function projectBrief() {
  const recent = projectRuns().slice(0, 8).map(r => JSON.stringify({
    run: r.dir, dataset: tableName(r), target: r.target, status: r.status,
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
  $('editor').showModal();
}

function moveRun() {
  if (state.form.busy) return alert('Wait for the current setup step to finish.');
  if (chat.working === state.run.dir || chat.queue.some(q => q.thread === state.run.dir)) {
    return alert('Finish or stop the agent conversation before moving this run.');
  }
  const form = $('move-form');
  form.elements.destination.innerHTML = projectOptions(projects.filter(p => p !== project));
  form.querySelector('.error').textContent = '';
  $('move').showModal();
}

function bindWorkspace() {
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
  $('move-form').onsubmit = async e => {
    e.preventDefault();
    const dir = state.run.dir;
    const dest = projects.find(p => p.id === e.target.elements.destination.value);
    try {
      await api.moveRun(dir, dest.id);
      $('move').close();
      desk().tabs = desk().tabs.filter(k => k !== runKey(dir));
      desk().active = 'project';
      state.runs.find(r => r.dir === dir).project = dest.id;
      await openTab(runKey(dir), false, dest);
      renderChat();
    } catch (err) { e.target.querySelector('.error').textContent = errText(err); }
  };
  Object.assign(actions, {
    overview: () => openTab('project'), tab: el => openTab(el.dataset.key),
    'close-tab': el => closeTab(el.dataset.key), 'move-run': moveRun,
    'create-project': () => editProject(true), 'edit-project': () => editProject(false),
    'ask-project': () => { showChat(true); chatInput.focus(); },
    cancel: el => el.closest('dialog').close(), palette: openPalette,
  });
  bindPalette();
  bindStudio();
  bindAnalysis();
  bindFeatures();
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
  add('New run', actions.new);
  add('Feature Engineering Studio', actions.features);
  add('Data Studio · Explore datasets and SQL', actions.studio);
  add('Code · Python scripts, notebooks and terminal', actions.code);
  add('Reproduce · Verify or rebuild the winning model', () => actions.reproduce());
  add('Production · Registry, deployment and monitoring', actions.production);
  add('Agent Lab · Goals, memory and proposals', actions.lab);
  for (const m of studioState().library) add(studioName(m), () => openStudioVersion(m.id), 'Dataset · ' + when(m.created));
  if (!state.form.busy) add('New project', actions['create-project']);
  add('Edit project brief', actions['edit-project']);
  add('Project overview', actions.overview);
  add('Toggle assistant', actions['chat-toggle']);
  add('Switch theme', () => $('theme-toggle').click());
  if (state.view !== 'project') add('Close current tab', () => closeTab(currentTab()));
  if (state.live?.running) add('Go to active run', () => switchProject(projects.find(p => p.id === state.live.project), runKey(state.live.dir)));
  const r = state.run;
  if (r && !r.running) {
    if (r.hasRecipe && r.config?.data && r.savedStatus === 'completed') add('Experiment Studio · Branch and queue candidates', actions.experiments);
    if (r.hasRecipe && r.planner !== 'manual' && !state.form.busy) add('Fork run', actions.fork);
    if (r.winnerId != null) {
      add('Open report', actions.report);
      add('Show files', actions.reveal);
    }
    if (projects.length > 1 && r !== state.live) add('Move run', moveRun);
  }
  for (const p of projects) add(p.name, () => switchProject(p), 'Project');
  for (const row of state.runs) {
    const p = projects.find(p => p.id === row.project);
    if (p) add(`${tableName(row)} · ${row.target} · ${row.winner ? modelName(row.winner.model) : row.status || 'No model'}`,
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
      const tabs = desk().tabs;
      openTab(tabs[(tabs.indexOf(currentTab()) + (e.shiftKey ? -1 : 1) + tabs.length) % tabs.length]);
    }
  });
}
