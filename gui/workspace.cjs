// The project index belongs to the checkout. Never edit a run to organize it.
const fs = require('node:fs');
const path = require('node:path');
const { randomUUID } = require('node:crypto');

function workspace(root) {
  const folder = path.join(root, '.workspace');
  const file = path.join(folder, 'projects.json');
  function read() {
    if (!fs.existsSync(file)) return {
      version: 1, projects: [{ id: 'local', name: 'Local workspace', goal: '', notes: '' }], assignments: {},
    };
    const data = JSON.parse(fs.readFileSync(file, 'utf8'));
    if (data.version !== 1 || !Array.isArray(data.projects) || !data.projects.some(p => p.id === 'local')
      || !data.assignments || typeof data.assignments !== 'object' || Array.isArray(data.assignments)
      || data.projects.some(p => !/^(local|[a-f0-9-]{36})$/.test(p.id)
        || [p.name, p.goal, p.notes].some(v => typeof v !== 'string'))) {
      throw new Error('Invalid workspace index. Check runs/.workspace/projects.json.');
    }
    return data;
  }
  function write(data) {
    fs.mkdirSync(folder, { recursive: true });
    const tmp = file + '.' + randomUUID();
    fs.writeFileSync(tmp, JSON.stringify(data, null, 2), { mode: 0o600 });
    fs.renameSync(tmp, file);
  }
  function project(id, data = read()) {
    const p = data.projects.find(p => id === p.id);
    if (!p) throw new Error('Unknown project');
    return p;
  }
  function save({ id, name, goal, notes }) {
    const data = read();
    if (typeof name !== 'string' || !name.trim() || name.length > 80
      || typeof goal !== 'string' || goal.length > 1000 || typeof notes !== 'string' || notes.length > 3000) {
      throw new Error('Check the project name, goal and notes.');
    }
    name = name.trim();
    const twin = data.projects.find(p => p.id !== id && p.name.toLowerCase() === name.toLowerCase());
    if (twin) throw new Error(twin.archived ? 'An archived project has that name. Restore it or choose another name.' : 'A project with that name already exists.');
    const p = id ? project(id, data) : { id: randomUUID() };
    if (!id) data.projects.push(p);
    Object.assign(p, { name, goal: goal.trim(), notes: notes.trim() });
    write(data);
    return p;
  }
  function saveFeatures(id, recipe, parent) {
    const data = read();
    const p = project(id, data);
    const sets = p.featureSets ??= [];
    if (!recipe || typeof recipe.name !== 'string' || !recipe.name.trim() || recipe.name.length > 80 ||
        !Array.isArray(recipe.steps) || recipe.steps.length > 32 || JSON.stringify(recipe).length > 24000)
      throw new Error('Invalid feature set');
    if (parent && !sets.some(s => s.id === parent)) throw new Error('Unknown parent set');
    const entry = { id: randomUUID(), recipe, parent, version: Math.max(0, ...sets.map(s => s.version)) + 1 };
    sets.push(entry);
    write(data);
    return entry;
  }
  // Runs copy the recipe they train with, so nothing else reads the entry.
  function removeFeatures(id, set) {
    const data = read();
    const p = project(id, data);
    const gone = p.featureSets?.find(s => s.id === set);
    if (!gone) throw Error('Unknown feature set.');
    p.featureSets = p.featureSets.filter(s => s !== gone);
    for (const s of p.featureSets) if (s.parent === set) s.parent = gone.parent;   // what branched from it keeps its history
    write(data);
    return p.featureSets;
  }
  // An archived project keeps everything it has. It is only left out of the lists you choose from.
  function archive(id, archived) {
    const data = read(), p = project(id, data);
    if (id === 'local') throw new Error('Local workspace cannot be archived. It holds the runs without a project.');
    if (archived) p.archived = true;
    else delete p.archived;
    write(data);
  }
  // One run or several. They move together or not at all.
  function assign(dirs, id) {
    const data = read();
    project(id, data);
    for (const dir of [].concat(dirs)) data.assignments[dir] = id;
    write(data);
  }
  // A run's own name and star live here, so its files stay exactly as they were recorded.
  function label(dir, { name, star }) {
    if (typeof name !== 'string' || name.length > 80 || typeof star !== 'boolean') throw new Error('Use a run name of up to 80 characters.');
    const data = read();
    data.labels = { ...data.labels, [dir]: { name: name.trim(), star } };
    write(data);
  }
  function group(rows) {
    const data = read();
    const ids = new Map(Object.entries(data.assignments));
    const byDir = new Map(rows.map(r => [r.dir, r]));
    // CLI forks inherit a known parent. Pin the result so a later move only affects one run.
    let changed = false;
    for (const row of rows) {
      let r = row;
      const seen = new Set();
      while (r && !ids.has(r.dir) && r.parent && !seen.has(r.dir)) {
        seen.add(r.dir);
        r = byDir.get(r.parent) ?? { dir: r.parent };   // a parent in the Trash still says whose run this is
      }
      row.project = ids.get(r?.dir) ?? 'local';
      Object.assign(row, data.labels?.[row.dir]);
      if (!ids.has(row.dir)) {
        ids.set(row.dir, row.project);
        changed = true;
      }
    }
    if (changed) write({ ...data, assignments: Object.fromEntries(ids) });
    return rows;
  }
  // A thread goes by its name in the sidebar, so no two in a project share one.
  function threadName(list, name, self) {
    if (typeof name !== 'string' || !name.trim() || name.length > 80) throw Error('Enter a thread name.');
    name = name.trim();
    if (['Main', ...list.filter(t => t !== self).map(t => t.name)].some(n => n.toLowerCase() === name.toLowerCase()))
      throw Error('Choose a different thread name.');
    return name;
  }
  function createThread(id, name, parent) {
    const data = read();
    const p = project(id, data);
    const list = p.threads ??= [];
    name = threadName(list, name);
    if (parent && parent !== 'main' && !list.some(t => t.id === parent)) throw Error('Unknown parent thread.');
    const item = { id: randomUUID(), name, parent: parent || null };
    list.push(item);
    write(data);
    return item;
  }
  function renameThread(id, thread, name) {
    const data = read();
    const p = project(id, data), item = p.threads?.find(t => t.id === thread);
    if (!item) throw Error('Unknown thread.');
    item.name = threadName(p.threads, name, item);
    write(data);
    return p.threads;
  }
  function removeThread(id, thread) {
    const data = read();
    const p = project(id, data);
    const gone = p.threads?.find(t => t.id === thread);
    if (!gone) throw Error('Unknown thread.');
    p.threads = p.threads.filter(t => t !== gone);
    for (const t of p.threads) if (t.parent === thread) t.parent = gone.parent;   // its branches stay in the list
    write(data);
    return p.threads;
  }
  // What a project keeps besides its runs: <store>/<id> folders and <id>.* files.
  function files(id) {
    project(id);
    return fs.readdirSync(folder)
      .map(name => name.startsWith(id + '.') ? path.join(folder, name) : path.join(folder, name, id))
      .filter(file => fs.existsSync(file));
  }
  function removeProject(id) {
    const data = read();
    project(id, data);
    if (id === 'local') throw Error('Local workspace cannot be deleted.');
    data.projects = data.projects.filter(p => p.id !== id);
    // A run put back from the Trash then opens in Local workspace, under its own name.
    data.assignments = Object.fromEntries(Object.entries(data.assignments).filter(([, owner]) => owner !== id));
    write(data);
  }
  function chatFile(key) {
    if (key.startsWith('research:')) {
      const [, owner, thread] = /^research:([^:]+):([a-f0-9-]{36})$/.exec(key) || [];
      if (!thread || !project(owner).threads?.some(t => t.id === thread)) throw Error('Unknown thread.');
      fs.mkdirSync(folder, { recursive: true });
      return path.join(folder, owner + '.' + thread + '.chat.json');
    }
    const id = key.slice(key.indexOf(':') + 1);
    project(id);
    fs.mkdirSync(folder, { recursive: true });
    return path.join(folder, id + (key.startsWith('draft:') ? '.draft.json' : '.chat.json'));
  }
  return { read, project, save, archive, saveFeatures, removeFeatures, assign, label, group, createThread, renameThread, removeThread, files, removeProject, chatFile };
}

module.exports = { workspace };
