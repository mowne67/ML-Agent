// The pages beside a thread are worked by the assistant and by the person. What the assistant's tools look at or change opens here as it
// happens, unless the person has taken a page over since their last message. What the person changes that no request to the main
// process shows, such as a run being set up, is written down for the assistant (journal.cjs).
let hands = false;     // the person used a page since their last message in this window
let driving = false;   // a page is being opened for the assistant, so the cursor stays where it is
let upNext = null;

const mayFollow = (thread, owner) => thread === chat.thread && project.id === owner && !hands && !narrowWindow.matches
  && !['settings', 'projects', 'project'].includes(state.view) && !document.querySelector('dialog[open], :popover-open') && !setupBusy();

// The latest thing is what matters: a page that was overtaken while another opened is left out.
async function followTo(thread, owner, open) {
  if (!mayFollow(thread, owner)) return;
  upNext = open;
  if (driving) return;
  driving = true;
  try {
    while (upNext) {
      const next = upNext;
      upNext = null;
      if (mayFollow(thread, owner)) await next();
    }
  } catch (err) { console.error(err); }   // the thread still links to what it was
  finally { driving = false; upNext = known = null; }
}

async function showData(id, section, change = {}) {
  if (studioState().meta?.id === id) await openTab('studio');
  else await openStudioVersion(id);
  const d = studioState();
  if (d.meta?.id !== id) return false;
  Object.assign(d, { section, preview: null, error: '', ...change });
  render();
  return true;
}
async function showRun(dir, action, ...given) {
  if (state.view !== 'run' || state.run?.dir !== dir) await openTab(runKey(dir));
  if (state.run?.dir === dir && !state.run.running && action) await actions[action](...given);
}
async function showModels(id) {
  Object.assign(prodState(), { add: false, rules: null });
  await openTab('production');
  if (id) await prodRequest('list', { id });
}
async function showCode(file) {
  const d = desk();
  await openTab('code');
  await d.code.ready;
  if (file && !d.code.unsaved()) await d.code.dispatch('read', file);
}
// A card is opened filled in. What would start something, or replace a setup, waits for the person.
function showCard(kind) {
  const c = chat.items.findLast((i) => i.kind === 'card')?.card;
  if (c?.kind !== kind) return;
  if (kind === 'extend') return showRun(c.run, 'run-results');
  if (kind === 'run' && (mayTrain() || state.form.data)) return;
  return actions['card-open']({ dataset: { id: c.id } });
}

// The page that goes with each tool. Lists have none: they are how the assistant finds its way, not what it found.
const beside = {
  profile_data: (i) => showData(i.dataset, 'Columns'),
  query_data: async (i) => await showData(i.dataset, 'SQL', { sql: i.sql, other: '' }) && studioRequest({ action: 'preview', recipe: { op: 'sql', sql: i.sql, other: '' } }),
  save_dataset: (_i, o) => showData(o.id, 'Table'),
  diff_datasets: async (i) => await showData(i.dataset, 'Versions') && studioRequest({ action: 'diff', other: i.other }),
  inspect_validation: ({ run, candidate: id, threshold, calibrate, group }) => showRun(run, 'ev-show',
    { ...(id != null && { id }), ...(threshold != null && { threshold }), ...(calibrate != null && { calibrate }), ...(group && { group: ':' + group }) }),
  worst_slices: (i) => showRun(i.run, 'ev-show', i.candidate != null ? { id: i.candidate } : null, 'slices'),
  learning_curve: (i) => showRun(i.run, 'ev-show', i.candidate != null ? { id: i.candidate } : null),   // fifteen more fits only to draw it again
  explain_row: (i) => showRun(i.run, 'ev-show', null, 'row', { row: String(i.row) }),
  check_run: async (i) => { Object.assign(prodState(), { add: true, rules: null, dir: i.run, name: i.model_name || '', note: '', decision: null }); await openTab('production'); if (i.model_name) await prodRequest('assess', { dir: i.run, name: i.model_name }); },
  register_model: (_i, o) => showModels(o.version),
  score_model: (i) => showModels(i.version),
  propose_experiments: () => labPending() && actions['lab-plan-open'](),
  propose_run: () => showCard('run'),
  propose_more_models: () => showCard('extend'),
  propose_query: () => showCard('query'),
  propose_registration: () => showCard('register'),
  show: ({ page, dataset, run, file, section }) => ({
    data: () => dataset ? showData(dataset, section || 'Table') : openTab('studio'),
    run: () => showRun(run, { diagnose: 'evaluation', try: 'ev-play', reproduce: 'reproduce' }[section] || 'run-results'),
    runs: () => openTab('runs'),
    experiments: async () => { if (run) Object.assign(labState(), { tab: 'plan' }).draft.dir = run; await openTab('lab'); },
    models: () => showModels(),
    code: () => showCode(file),
    'new run': () => openTab('new'),
  })[page](),
};
async function shown(thread, { project: owner, tool, input, output }) {
  // What the assistant added has to be in the lists, whichever page is open.
  if (tool === 'save_dataset') {
    const { datasets } = await api.workspace();
    if (desks.has(owner)) desks.get(owner).studio.library = datasets[owner] || [];
    if (project.id === owner && ['project', 'studio'].includes(state.view)) render();
  }
  if (tool === 'register_model') await refreshRuns();
  if (beside[tool]) await followTo(thread, owner, () => beside[tool](input, output));
}

// What the person has set by hand and only this window knows.
function handState() {
  const f = state.form, run = state.view === 'run' && state.run, q = run?.evaluation?.query, lab = labState().run, queue = lab?.studio?.queue?.candidates;
  const out = { of: project.id + researchId(), setup: '' };
  if (f.data) out.setup = `Set up New run, not started: ${basename(f.data)}, ` + (f.task !== 'supervised' ? `${f.task} with ${JSON.stringify(f.analysis)}`
    : `predict ${f.target || '(not chosen)'}${f.targetTask ? ` as ${f.targetTask}` : ''}${f.positive ? `, to catch ${f.positive}` : ''}${f.metric ? `, scored by ${f.metric}` : ''}, `
      + `${f.holdout}% held out, split by ${f.use === 'groups' ? `groups of ${f.groupCol}` : f.use === 'time' ? `time in ${f.timeCol}` : 'rows'}, planner ${f.planner}, up to ${f.maxExperiments} experiments in ${f.budget} seconds`);
  if (q) out[`cutoff:${run.dir}`] = `Looks at experiment ${q.id} of run ${run.dir} in Diagnose, with the cut-off at ${q.threshold ?? 'its usual place'}${q.calibrate ? ' and calibrated probabilities' : ''}`;
  if (queue) out[`queue:${lab.dir}`] = `Edited the experiment queue for run ${lab.dir}, not started. It holds ${queue.length ? queue.map((c) => c.plan.model).join(', ') : 'nothing'}`;
  return out;
}
let known = null, settling;
function noteHands() {
  clearTimeout(settling);
  if (!known || driving) return;
  const was = known;
  known = handState();
  if (was.of !== known.of) return;   // another thread has a setup of its own
  for (const key of Object.keys(known)) if (key in was && known[key] && known[key] !== was[key]) api.noteChange(project.id, key, known[key]).catch(console.error);
}
for (const type of ['pointerdown', 'keydown']) {
  document.addEventListener(type, (e) => {
    if (!e.isTrusted || !e.target.closest?.('#main, .workspace-bar, #tab-menu, #project-nav')) return;
    hands = true;
    known = { ...handState(), ...known };   // how things stood before this
  }, true);
}
for (const type of ['input', 'change', 'click']) {
  document.addEventListener(type, () => { clearTimeout(settling); settling = setTimeout(noteHands, 700); });
}

// The last line of a thread names the step its agent is at. A step is named for when it is over, so its first word is turned.
const DOING = { Ran: 'Running', Edited: 'Editing', Read: 'Reading', Searched: 'Searching', Used: 'Using', Fetched: 'Fetching', Looked: 'Looking', Listed: 'Listing',
  Profiled: 'Profiling', Queried: 'Querying', Compared: 'Comparing', Inspected: 'Inspecting', Explained: 'Explaining', Fitted: 'Fitting', Proposed: 'Proposing',
  Planned: 'Planning', Wrote: 'Writing', Tried: 'Trying', Opened: 'Opening', Saved: 'Saving', Registered: 'Registering' };
const stepNow = (text) => stepLine(text).replace(/ · \d{8}T\w+/, '').replace(/^\w+/, (w) => DOING[w] ?? w);
