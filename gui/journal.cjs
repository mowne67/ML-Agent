// What changed in a project outside the assistant, one line each in <project>.changes.jsonl. A message to the assistant starts
// with what is new since the last one, and its tools (mlagent/mcp.py, Desk.news) pass on what changes while it works.
const fs = require('node:fs');
const path = require('node:path');

const KEPT = 15, DAY = 86400000;
const DONE = { approve: 'Approved', promote: 'Promoted to production:', archive: 'Archived', restore: 'Restored', retire: 'Took out of production:', rollback: 'Rolled production back to',
  golive: 'Put into use on this computer:', start: 'Started the prediction server of' };

function journal(runs, projects) {
  const file = (id) => path.join(runs, '.workspace', `${id}.changes.jsonl`);
  const json = (...parts) => { try { return JSON.parse(fs.readFileSync(path.join(runs, ...parts), 'utf8')); } catch { return null; } };
  const owner = (dir) => projects.read().assignments[dir] || 'local';
  const cut = (text, max) => { const line = String(text ?? '').replace(/\s+/g, ' ').trim(); return line.length > max ? `${line.slice(0, max - 1)}…` : line; };
  const run = (dir) => {
    const { data, target } = json(dir, 'run.json')?.config ?? json(dir, 'recipe.json')?.config ?? {}, name = projects.read().labels?.[dir]?.name;
    return `run ${dir}${name ? ` "${name}"` : ''}${target ? ` (${path.basename(String(data ?? ''))} → ${target})` : ''}`;
  };
  const dataset = (m) => `${m.name} v${m.version} (dataset ${m.id}, ${m.rows} rows, ${m.columns.length} columns)`;

  function note(project, key, text) {
    projects.project(project);
    fs.mkdirSync(path.dirname(file(project)), { recursive: true });
    fs.appendFileSync(file(project), JSON.stringify({ at: Date.now(), key, text: cut(text, 600) }) + '\n', { mode: 0o600 });
  }
  // The last word on each thing, oldest first. A conversation that never asked hears about the last day.
  function since(project, at = Date.now() - DAY) {
    if (!fs.existsSync(file(project))) return '';
    const last = new Map();
    for (const line of fs.readFileSync(file(project), 'utf8').split('\n')) {
      let c;
      try { c = JSON.parse(line); } catch { continue; }
      if (c.at <= at) continue;
      last.delete(c.key);
      last.set(c.key, c.text);
    }
    const all = [...last.values()], left = all.length - KEPT;
    return [...(left > 0 ? [`${left} earlier change${left > 1 ? 's' : ''}, not listed`] : []), ...all.slice(-KEPT)].map((text) => `- ${text}`).join('\n');
  }

  // What a request of the window changes, as [project, key, text] or nothing. Looked up before the request runs,
  // because a run that is gone has no name. A function gets the answer, for what is known only then.
  const told = {
    studio: (id, o) => ['import', 'connect', 'refresh', 'save'].includes(o.action) && ((r) => [id, r.meta.id,
      `${{ save: 'Transformed a table and saved', refresh: 'Read the file again and saved' }[o.action] ?? 'Added the table'} ${dataset(r.meta)}`
      + (o.action === 'save' ? `, made with ${cut(JSON.stringify(r.meta.recipe), 300)}` : '')]),
    'trash-datasets': (id, versions) => [id, versions.join(), `Deleted ${versions.map((v) => { const m = json('.workspace', 'datasets', id, v, 'version.json'); return m ? `${m.name} v${m.version}` : v; }).join(', ')} from Data`],
    'save-features': (id, recipe) => [id, `features:${recipe?.name}`, `Saved the feature set "${recipe?.name}"`],
    'delete-features': (id, set) => [id, `features:${set}`, `Deleted the feature set "${projects.project(id).featureSets.find((s) => s.id === set).recipe.name}"`],
    'save-project': (p) => p.id && [p.id, 'project', `Edited the project: it is called "${p.name}". Goal: ${cut(p.goal, 200) || 'none'}. Notes: ${cut(p.notes, 200) || 'none'}`],
    'move-run': (dirs, id) => [].concat(dirs).flatMap((dir) => owner(dir) === id ? [] : [[owner(dir), dir, `Moved ${run(dir)} to another project`], [id, dir, `Moved ${run(dir)} into this project`]]),
    'label-run': (dir, { name, star }) => [owner(dir), `label:${dir}`, `Named run ${dir} "${name}"${star ? ' and starred it' : ''}`],
    'trash-run': (dir) => [owner(dir), dir, `Deleted ${run(dir)}`],
    'start-run': (o) => (r) => [o.project || 'local', r.dir, `Started run ${r.dir} (${path.basename(o.data)} → ${o.target}), up to ${o.maxExperiments} experiments in ${o.budget} seconds${r.queued ? '. It waits in the queue' : ''}`],
    'extend-run': (id, dir, o) => [id, dir, `Started training up to ${o.maxExperiments} more models in ${run(dir)}`],
    'resume-run': (dir) => [owner(dir), dir, `Resumed ${run(dir)}`],
    'stop-run': (_none, dir) => dir && [owner(dir), dir, `Stopped ${run(dir)} early. It keeps the best model so far`],
    'cancel-queued': (dir) => [owner(dir), dir, `Removed the waiting run ${dir} from the queue`],
    'experiment-start': (id, dir, queue) => (r) => [id, r.dir, `Started ${queue.candidates.length} hand-picked experiments from ${run(dir)}${r.dir === dir ? '' : `, as run ${r.dir}`}: ${cut(queue.candidates.map((c) => c.plan.model).join(', '), 200)}`],
    'experiment-package': (id, dir) => (r) => [id, r.dir, `Started run ${r.dir}, which trains the project's own Python in place of a step of ${run(dir)}`],
    'experiment-pause': (dir) => [owner(dir), dir, `Paused the experiments of ${run(dir)}`],
    'set-schedule': (dir, every) => [owner(dir), `schedule:${dir}`, every === 'off' ? `Turned off the schedule of ${run(dir)}` : `Scheduled ${run(dir)} to train again ${every}`],
    'agent-lab': (id, o) => {
      const plan = ['approve', 'reject'].includes(o.action) && Object.values(json('.workspace', `${id}.agent.json`)?.pending ?? {}).find((p) => p.id === o.id);
      if (o.action === 'memory') return [id, 'memory', `Edited what the project should remember: ${cut(JSON.stringify(o.memory), 400)}`];
      if (!plan) return null;
      return o.action === 'reject' ? [id, plan.id, `Declined the proposal "${plan.objective}"${o.reason ? `, because: ${cut(o.reason, 200)}` : ''}`]
        : (r) => [id, plan.id, `Approved the proposal "${plan.objective}" with ${o.queue.candidates.length} candidates. It trains in run ${r.launch.dir}`];
    },
    analyze: (id, data, task) => (r) => [id, r.id, `Ran a ${{ forecast: 'forecast', cluster: 'clustering', text: 'topic search' }[task]} on ${path.basename(data)}`],
    developer: (id, o) => o.action === 'save' ? [id, `file:${o.name}`, `Edited ${o.name} on the Code page. Read it again before you use it`]
      : o.action === 'environment' && ['install', 'uninstall'].includes(o.op) && [id, `package:${o.spec}`, `${o.op === 'install' ? 'Installed' : 'Removed'} the Python package ${o.spec} in the project's environment`],
    production: (id, o) => (r) => {
      if (!r) return null;   // a file dialog closed without a choice
      if (o.action === 'schedule') return [id, `scoring:${o.name}`, o.every === 'off' ? `Turned off scheduled scoring with ${o.name}` : `Scheduled ${o.name} to score a table ${o.every}`];
      if (o.action === 'rules') return [id, 'rules', `Changed the project's promotion checks to ${cut(JSON.stringify(o.rules), 300)}`];
      if (o.action === 'stop') return [id, 'server', 'Stopped the prediction server'];
      const v = o.action === 'register' ? r.versions[0] : r.versions.find((x) => x.id === o.id);
      if (o.action === 'register') return [id, v.id, `Registered ${v.name} v${v.version} (version ${v.id}) from ${run(v.run)}. Cut-off: ${v.decision ? JSON.stringify(v.decision) : 'usual'}`];
      return v && DONE[o.action] && [id, ['golive', 'start'].includes(o.action) ? 'server' : v.id, `${DONE[o.action]} ${v.name} v${v.version} (version ${v.id}), now ${v.stage}`];
    },
  };
  // Runs a request and writes down what it changed. A note that fails must not fail the change itself.
  async function watch(channel, args, work) {
    const quietly = (fn) => { try { return fn(); } catch (e) { console.error(`journal ${channel}: ${e.message}`); return null; } };
    const found = quietly(() => told[channel](...args));
    const result = await work();
    quietly(() => {
      const change = typeof found === 'function' ? found(result) : found;
      if (change && change.length) for (const c of Array.isArray(change[0]) ? change : [change]) note(...c);
    });
    return result;
  }
  const finished = (dir, code) => {
    const r = json(dir, 'run.json'), best = r?.winner;
    note(owner(dir), dir, `The app says: ${run(dir)} ${code ? 'failed' : r?.status === 'completed' ? 'finished' : 'stopped before the end and can be resumed'}`
      + (!code && best ? `. Best: ${best.model}, ${best.metric} ${best.score}` : ''));
  };
  return { note, since, watch, finished };
}
module.exports = { journal };
