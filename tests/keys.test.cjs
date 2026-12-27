const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { status, save } = require('../gui/keys.cjs');

test('a key is saved beside what .env already holds, replaced, and removed', (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mlagent-keys-')), env = path.join(root, '.env');
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  assert.deepEqual(status(root, {}), { KAGGLE_API_TOKEN: '', OPENAI_API_KEY: '' });
  fs.writeFileSync(env, '# mine\nAWS_REGION=eu\nOPENAI_API_KEY = old\nOPENAI_API_KEY=older', { mode: 0o644 });
  save(root, 'OPENAI_API_KEY', 'sk-new=');
  assert.equal(fs.readFileSync(env, 'utf8'), '# mine\nAWS_REGION=eu\nOPENAI_API_KEY=sk-new=\n');
  if (process.platform !== 'win32') assert.equal(fs.statSync(env).mode & 0o777, 0o600);
  assert.deepEqual(status(root, { KAGGLE_API_TOKEN: 'x' }), { KAGGLE_API_TOKEN: 'environment', OPENAI_API_KEY: 'saved' });
  save(root, 'OPENAI_API_KEY', '');
  assert.equal(fs.readFileSync(env, 'utf8'), '# mine\nAWS_REGION=eu\n');
  assert.throws(() => save(root, 'OPENAI_API_KEY', 'a\nPATH=/tmp'), /no spaces/);
  assert.throws(() => save(root, 'PATH', '/tmp'), /Unknown key/);
});
