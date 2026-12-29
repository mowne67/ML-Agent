// Installing PyTorch and the other engines, each into its own folder, with stand-ins for uv and Python.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const { engines } = require('../gui/engines.cjs');

test('installs, reports failures, cancels and removes', { skip: process.platform === 'win32' }, async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mlagent-engines-'));
  const uv = path.join(root, 'uv'), folder = path.join(root, 'engines', 'pytorch'), log = path.join(root, 'log');
  const script = (body) => fs.writeFileSync(uv, `#!/bin/sh\necho "$*" >> "${log}"\n${body}\n`, { mode: 0o755 });
  const seen = [];
  let settle;
  const engine = engines({ root, python: '/base/python', uv, onChange: (s) => { seen.push(s); if (!s.busy) settle?.(s); } });
  const finished = () => new Promise((resolve) => { settle = resolve; });
  const installs = `case "$1" in venv) mkdir -p "$4/bin"; printf '#!/bin/sh\\nprintf 2.16.0' > "$4/bin/python"; chmod +x "$4/bin/python";; *) echo "Downloading torch" >&2;; esac`;
  try {
    script('mkdir -p "$4"; echo "error: no connection" >&2; exit 2');
    let done = finished();
    assert.ok(engine.install().busy);
    assert.match((await done).error, /no connection/);
    assert.ok(!fs.existsSync(folder), 'nothing is left of a failed install');

    script(installs);
    done = finished();
    engine.install();
    assert.throws(() => engine.remove(), /finish/);
    assert.deepEqual(await done, { version: '2.16.0', busy: false, line: '', error: '' });
    assert.ok(seen.some((s) => s.line === 'Downloading torch'));
    const pip = fs.readFileSync(log, 'utf8').trim().split('\n').at(-1);
    assert.match(pip, /torch==\S+ numpy$/);
    assert.equal(pip.includes('--torch-backend cpu'), process.platform === 'linux');
    assert.equal(engine.install().busy, false, 'an installed engine is left alone');
    assert.equal(engine.remove().version, '');
    assert.ok(!fs.existsSync(folder));

    script('mkdir -p "$4"; exec sleep 30');
    done = finished();
    engine.install();
    setTimeout(() => engine.cancel(), 100);
    assert.deepEqual(await done, { version: '', busy: false, line: '', error: '' }, 'stopping it yourself is no error');
    assert.ok(!fs.existsSync(folder));

    // Text embeddings are one file that the engine's own Python fetches, so uv has no part in it.
    script('exit 1');
    const python = path.join(root, 'python'), own = path.join(root, 'engines', 'embeddings');
    fs.writeFileSync(python, `#!/bin/sh\necho "$*" >> "${log}"; mkdir -p "${own}"; echo model > "${own}/model.onnx"; echo MiniLM\n`, { mode: 0o755 });
    let ready;
    const model = engines({ root, python, uv, kind: 'embeddings', onChange: (s) => { if (!s.busy) ready?.(s); } });
    const fetched = new Promise((resolve) => { ready = resolve; });
    model.install();
    assert.deepEqual(await fetched, { version: 'MiniLM', busy: false, line: '', error: '' });
    assert.match(fs.readFileSync(log, 'utf8'), /-m mlagent\.cli embeddings\n$/);
    assert.ok(fs.existsSync(path.join(own, 'model.onnx')) && engine.state().version === '');
  } finally { fs.rmSync(root, { recursive: true, force: true }); }
});
