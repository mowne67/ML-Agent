const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { workspace } = require('../gui/workspace.cjs');
const { journal } = require('../gui/journal.cjs');

test('what the person changes is written down once, in their project, and only when it worked', async (t) => {
  const runs = fs.mkdtempSync(path.join(os.tmpdir(), 'journal-test-'));
  t.after(() => fs.rmSync(runs, { recursive: true, force: true }));
  const projects = workspace(runs), id = projects.save({ name: 'one', goal: '', notes: '' }).id, book = journal(runs, projects);
  fs.mkdirSync(path.join(runs, 'r1'));
  fs.writeFileSync(path.join(runs, 'r1', 'run.json'), JSON.stringify({ status: 'completed', config: { data: '/x/churn.csv', target: 'churn' }, winner: { model: 'rf', metric: 'roc_auc', score: 0.8 } }));
  projects.assign('r1', id);
  const start = Date.now() - 1;
  const meta = { id: 'v2', name: 'churn', version: 2, rows: 10, columns: ['a', 'b'], recipe: { op: 'sql' } };
  assert.deepEqual(await book.watch('studio', [id, { action: 'save' }], async () => ({ meta })), { meta });
  await book.watch('studio', [id, { action: 'page' }], async () => ({}));
  await assert.rejects(book.watch('trash-run', ['r1'], async () => { throw Error('busy'); }), /busy/);
  await book.watch('developer', [id, { action: 'save', name: 'a.py' }], async () => 'hash');
  await book.watch('developer', [id, { action: 'save', name: 'a.py' }], async () => 'hash');
  await book.watch('production', [id, { action: 'promote', id: 'm1' }], async () => ({ versions: [{ id: 'm1', name: 'churn', version: 1, stage: 'production' }] }));
  await book.watch('production', [id, { action: 'batch', id: 'm1' }], async () => null);
  book.finished('r1', 0);
  assert.equal(book.since(id, start), ['- Transformed a table and saved churn v2 (dataset v2, 10 rows, 2 columns), made with {"op":"sql"}',
    '- Edited a.py on the Code page. Read it again before you use it',
    '- Promoted to production: churn v1 (version m1), now production',
    '- The app says: run r1 (churn.csv → churn) finished. Best: rf, roc_auc 0.8'].join('\n'));
  // The name is read before the run goes, and the two projects each hear their side of a move.
  await book.watch('move-run', [['r1'], 'local'], async () => projects.assign('r1', 'local'));
  assert.match(book.since(id, start), /Moved run r1 .* to another project$/);
  assert.match(book.since('local', start), /^- Moved run r1 .* into this project$/);
  await book.watch('trash-run', ['r1'], async () => fs.rmSync(path.join(runs, 'r1'), { recursive: true }));
  assert.match(book.since('local', start), /^- Deleted run r1 \(churn.csv → churn\)$/);
  assert.equal(book.since(id, Date.now() + 1), '');
  for (let i = 0; i < 20; i++) book.note(id, `k${i}`, `change ${i}`);
  assert.match(book.since(id, start), /^- 9 earlier changes, not listed\n- change 5\n/);
  assert.ok(projects.files(id).includes(path.join(runs, '.workspace', `${id}.changes.jsonl`)));   // it leaves with its project
  assert.throws(() => book.note('../elsewhere', 'k', 'text'), /Unknown project/);
});
