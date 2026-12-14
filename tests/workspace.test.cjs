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
});
