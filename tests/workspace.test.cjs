const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { workspace } = require('../gui/workspace.cjs');

function fixture(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mlagent-projects-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  return root;
}

const brief = { name: 'Risk', goal: 'Predict a late delivery', notes: 'Group by vendor' };

test('legacy runs stay available and changing the project never modifies run files', t => {
  const root = fixture(t);
  const store = workspace(root);
  const run = path.join(root, 'old');
  fs.mkdirSync(run);
  fs.writeFileSync(path.join(run, 'run.json'), '{}');
  assert.equal(store.group([{ dir: 'old' }])[0].project, 'local');
  const p = store.save(brief);
  store.assign('old', p.id);
  const renamed = store.save({ ...p, name: 'Logistics' });
  const restored = workspace(root);
  assert.deepEqual(restored.project(p.id), renamed);
  assert.equal(restored.group([{ dir: 'old' }])[0].project, p.id);
  assert.equal(fs.readFileSync(path.join(run, 'run.json'), 'utf8'), '{}');
});

test('forks and scheduled runs inherit stable ownership even when listed before their parent', t => {
  const store = workspace(fixture(t));
  const p = store.save(brief);
  store.assign('base', p.id);
  const rows = [{ dir: 'next', parent: 'fork' }, { dir: 'fork', parent: 'base' }, { dir: 'base' }];
  assert.deepEqual(store.group(rows).map(r => r.project), [p.id, p.id, p.id]);
  store.assign('base', 'local');
  assert.deepEqual(store.group(rows).map(r => r.project), [p.id, p.id, 'local']);
  assert.equal(store.group([{ dir: 'cycle', parent: 'cycle' }])[0].project, 'local');
});

test('run names and stars persist outside the run and a trashed parent still decides the project', t => {
  const root = fixture(t);
  const store = workspace(root);
  const p = store.save(brief);
  store.assign('base', p.id);
  store.label('base', { name: '  Weekly  ', star: true });
  const [row, other] = workspace(root).group([{ dir: 'base' }, { dir: 'other' }]);
  assert.deepEqual([row.name, row.star, other.name], ['Weekly', true, undefined]);
  assert.throws(() => store.label('base', { name: 'a'.repeat(81), star: true }));
  assert.throws(() => store.label('base', { name: 'ok', star: 'yes' }));
  // The parent folder is in the Trash, so only its child is listed. Putting it back restores its name.
  assert.equal(store.group([{ dir: 'child', parent: 'base' }])[0].project, p.id);
  assert.equal(store.group([{ dir: 'base' }])[0].name, 'Weekly');
});

test('project names, IDs and chat paths are validated and isolated', t => {
  const store = workspace(fixture(t));
  const p = store.save(brief);
  assert.throws(() => store.save({ ...brief, name: ' RISK ' }));
  assert.throws(() => store.save({ ...brief, name: ' ' }));
  assert.throws(() => store.save({ ...brief, notes: 'a'.repeat(3001) }));
  assert.throws(() => store.assign('run', 'unknown'));
  assert.throws(() => store.chatFile('project:../../other'));
  assert.notEqual(store.chatFile('project:' + p.id), store.chatFile('draft:' + p.id));
  assert.notEqual(store.chatFile('project:' + p.id), store.chatFile('project:local'));
});

test('an unreadable index is never silently overwritten', t => {
  const root = fixture(t);
  const store = workspace(root);
  store.save(brief);
  const index = path.join(root, '.workspace', 'projects.json');
  fs.writeFileSync(index, '{"version":2}');
  assert.throws(() => store.group([{ dir: 'old' }]));
  assert.throws(() => store.save(brief));
  assert.equal(fs.readFileSync(index, 'utf8'), '{"version":2}');
});

test('feature versions branch without changing saved inputs or crossing projects', t => {
  const root = fixture(t);
  const store = workspace(root);
  const p = store.save(brief);
  const recipe = { name: 'Dates', steps: [{ name: 'year', op: 'year', column: 'date' }] };
  const first = store.saveFeatures(p.id, recipe, null);
  recipe.steps[0].op = 'month';
  store.saveFeatures(p.id, recipe, first.id);
  const sets = workspace(root).project(p.id).featureSets;
  assert.equal(sets[0].recipe.steps[0].op, 'year');
  assert.equal(sets[1].parent, first.id);
  assert.equal(sets[1].version, 2);
  assert.throws(() => store.saveFeatures('local', recipe, first.id), /Unknown parent/);
  // A new set never takes the number of one that is still there.
  assert.deepEqual(store.removeFeatures(p.id, first.id).map(s => s.version), [2]);
  assert.equal(store.saveFeatures(p.id, recipe, null).version, 3);
  // What branched from a deleted set moves up to its parent.
  const leaf = store.saveFeatures(p.id, recipe, sets[1].id);
  assert.equal(store.removeFeatures(p.id, sets[1].id).find(s => s.id === leaf.id).parent, null);
  assert.throws(() => store.removeFeatures(p.id, sets[1].id), /Unknown feature set/);
});

test('research threads have project-bound paths and validated branch parents', t => {
  const store = workspace(fixture(t));
  const p = store.save(brief);
  const first = store.createThread(p.id,'Trial','main');
  const branch = store.createThread(p.id,'Trial B',first.id);
  assert.equal(store.project(p.id).threads[1].parent,first.id);
  const key = 'research:'+p.id+':'+first.id;
  assert.notEqual(store.chatFile(key),store.chatFile('project:'+p.id));
  assert.throws(()=>store.createThread(p.id,' trial '));
  assert.throws(()=>store.createThread('local','Wrong project',branch.id));
  assert.throws(()=>store.chatFile('research:local:'+first.id));
  assert.throws(()=>store.chatFile(key+'/../file'));
  // A rename keeps the id, so the conversation stays with it. It may change case, but never take another thread's name.
  assert.deepEqual(store.renameThread(p.id,first.id,' TRIAL ').map(t=>[t.id,t.name]),[[first.id,'TRIAL'],[branch.id,'Trial B']]);
  assert.throws(()=>store.renameThread(p.id,first.id,'trial b'),/different/);
  assert.throws(()=>store.renameThread(p.id,first.id,'main'),/different/);
  assert.throws(()=>store.renameThread(p.id,'main','Other'),/Unknown thread/);
  // Branches of a deleted thread move up to its parent, or the list would lose them.
  const leaf = store.createThread(p.id,'Trial C',branch.id);
  assert.deepEqual(store.removeThread(p.id,branch.id).map(t=>[t.id,t.parent]),[[first.id,'main'],[leaf.id,first.id]]);
  assert.throws(()=>store.removeThread(p.id,branch.id),/Unknown thread/);
  assert.throws(()=>store.removeThread(p.id,'main'),/Unknown thread/);
});

test('deleting a project lists only its own files and frees its runs', t => {
  const root = fixture(t);
  const store = workspace(root);
  const p = store.save(brief), other = store.save({ ...brief, name: 'Other' });
  const thread = store.createThread(p.id, 'Trial');
  const space = path.join(root, '.workspace');
  for (const id of [p.id, other.id, 'local']) {
    for (const kind of ['datasets', 'code']) fs.mkdirSync(path.join(space, kind, id), { recursive: true });
    fs.writeFileSync(path.join(space, id + '.agent.json'), '{}');
  }
  fs.writeFileSync(store.chatFile(`research:${p.id}:${thread.id}`), '{}');
  assert.deepEqual(store.files(p.id).map(f => path.relative(space, f)).sort(),
    [`${p.id}.${thread.id}.chat.json`, `${p.id}.agent.json`, `code/${p.id}`, `datasets/${p.id}`].sort());
  store.assign('mine', p.id);
  store.label('mine', { name: 'Weekly', star: false });
  store.assign('theirs', other.id);
  assert.throws(() => store.removeProject('local'), /cannot be deleted/);
  store.removeProject(p.id);
  assert.throws(() => store.project(p.id), /Unknown project/);
  assert.throws(() => store.files(p.id), /Unknown project/);
  assert.deepEqual(store.group([{ dir: 'mine' }, { dir: 'theirs' }]).map(r => [r.project, r.name]),
    [['local', 'Weekly'], [other.id, undefined]]);
});

test('an archived project keeps what it holds, and runs move together or not at all', t => {
  const store = workspace(fixture(t));
  const p = store.save(brief), q = store.save({ ...brief, name: 'Churn' });
  store.createThread(q.id, 'Trial');
  store.assign(['a', 'b'], p.id);
  const owners = () => store.group([{ dir: 'a' }, { dir: 'b' }]).map(r => r.project);
  assert.deepEqual(owners(), [p.id, p.id]);
  store.archive(q.id, true);
  assert.equal(store.project(q.id).archived, true);
  assert.equal(store.project(q.id).threads.length, 1);
  assert.throws(() => store.assign(['a', 'b'], 'unknown'));
  assert.deepEqual(owners(), [p.id, p.id]);
  assert.throws(() => store.save({ ...brief, name: 'churn' }), /archived/);
  assert.throws(() => store.archive('local', true), /Local workspace/);
  store.archive(q.id, false);
  assert.equal('archived' in store.project(q.id), false);
  store.assign('a', q.id);
  assert.deepEqual(owners(), [q.id, p.id]);
});
