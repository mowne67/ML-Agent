// First launch without a checkout, with a stand-in for uv.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const { install, ready } = require('../gui/setup.cjs');

test('sets the engine up, reports failures and leaves runs alone', { skip: process.platform === 'win32' }, async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mlagent-setup-'));
  const bundled = path.join(root, 'bundled'), home = path.join(root, 'home');
  const uv = (body) => fs.writeFileSync(path.join(bundled, 'uv'), `#!/bin/sh\n${body}\n`, { mode: 0o755 });
  try {
    for (const folder of ['mlagent', 'docs']) fs.mkdirSync(path.join(bundled, folder), { recursive: true });
    for (const file of ['mlagent/cli.py', 'docs/guide.md', 'pyproject.toml', 'uv.lock']) fs.writeFileSync(path.join(bundled, file), 'new');
    fs.mkdirSync(path.join(home, 'runs'), { recursive: true });
    fs.writeFileSync(path.join(home, 'runs', 'kept'), 'mine');
    fs.mkdirSync(path.join(home, 'mlagent'));
    fs.writeFileSync(path.join(home, 'mlagent', 'gone.py'), 'old');
    fs.writeFileSync(path.join(home, 'version.txt'), '1.0.0');
    assert.ok(ready(home, '1.0.0') && !ready(home, '1.1.0'));

    uv('echo "error: no connection" >&2; exit 2');
    await assert.rejects(install(bundled, home, '1.1.0', () => {}).done, /no connection/);
    assert.ok(!ready(home, '1.0.0') && !ready(home, '1.1.0'), 'a failed update is tried again');

    uv('case "$*" in *--offline) mkdir -p .venv/bin; printf "#!/bin/sh\\nexit 0\\n" > .venv/bin/python; chmod +x .venv/bin/python;; *) exit 2;; esac');
    await install(bundled, home, '1.1.0', () => {}).done;
    assert.ok(ready(home, '1.1.0'), 'no connection is needed when uv has everything');

    const lines = [];
    uv('echo "Downloading python" >&2; mkdir -p .venv/bin; printf "#!/bin/sh\\nexit 0\\n" > .venv/bin/python; chmod +x .venv/bin/python');
    assert.equal(await install(bundled, home, '1.1.0', (line) => lines.push(line)).done, home);
    assert.ok(ready(home, '1.1.0') && lines.includes('Downloading python'));
    assert.deepEqual(fs.readdirSync(path.join(home, 'mlagent')), ['cli.py'], 'files the new version dropped are gone');
    assert.equal(fs.readFileSync(path.join(home, 'docs', 'guide.md'), 'utf8'), 'new', 'the assistant can read the guide');
    assert.equal(fs.readFileSync(path.join(home, 'runs', 'kept'), 'utf8'), 'mine');

    uv('exec sleep 30');
    const job = install(bundled, home, '1.1.0', () => {});
    setTimeout(job.cancel, 100);
    await assert.rejects(job.done);
    assert.ok(!ready(home, '1.1.0'));
  } finally { fs.rmSync(root, { recursive: true, force: true }); }
});
