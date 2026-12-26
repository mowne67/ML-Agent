// The updater against a small signed app and a stand-in for GitHub.
// Electron's fs reads an .asar file as a folder, and every app bundle holds one, so this also runs inside Electron.
const test = require('node:test');
const assert = require('node:assert/strict');
const { execFileSync, spawnSync } = require('node:child_process');
const { createHash } = require('node:crypto');
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const { latest, newer, updater } = require('../gui/update.cjs');

test('versions compare by number', () => {
  assert.ok(newer('0.10.0', '0.9.9') && newer('1.0.0', '0.99.0') && newer('0.23.1', '0.23.0'));
  assert.ok(!newer('0.23.0', '0.23.0') && !newer('0.9.0', '0.10.0'));
});

test('each system finds its own file in a release', async () => {
  const digest = `sha256:${'a'.repeat(64)}`, mine = process.platform === 'darwin' ? `macos-${process.arch}.zip` : `linux-${process.arch}.deb`;
  const names = ['macos-arm64.zip', 'macos-x64.zip', 'linux-arm64.deb', 'linux-x64.deb'];
  const github = (list) => async () => Response.json({ tag_name: 'v1.1.0',
    assets: list.map((name) => ({ name: `MLAgent-1.1.0-${name}`, state: 'uploaded', browser_download_url: name, digest })) });
  assert.equal((await latest(github(names), '1.0.0')).url, mine);
  assert.equal(await latest(github(names.filter((name) => name !== mine)), '1.0.0'), null, 'a release without one is not offered');
});

const electron = path.resolve(__dirname, '../gui/node_modules/electron/dist/Electron.app/Contents/MacOS/Electron');
test('works inside Electron', { skip: !!process.versions.electron || !fs.existsSync(electron) }, () => {
  const { NODE_TEST_CONTEXT, ...env } = process.env;
  const inside = spawnSync(electron, ['--test', __filename], { env: { ...env, ELECTRON_RUN_AS_NODE: '1' }, encoding: 'utf8' });
  assert.equal(inside.status, 0, inside.stdout + inside.stderr);
  assert.match(inside.stdout, /pass 3/);
});

test('fetches, checks and swaps in a release, or leaves the app alone', { skip: process.platform !== 'darwin' }, async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mlagent-update-'));
  const quiet = console.error, asar = path.join(root, 'plain');
  // An archive with one empty file in it, written by hand: sizes, then the header.
  const header = JSON.stringify({ files: { 'main.js': { size: 0, offset: '0' } } }), size = Math.ceil(header.length / 4) * 4;
  const sizes = Buffer.alloc(16);
  [4, size + 8, size + 4, header.length].forEach((n, i) => sizes.writeUInt32LE(n, i * 4));
  fs.writeFileSync(asar, Buffer.concat([sizes, Buffer.from(header.padEnd(size, '\0'))]));
  console.error = () => {};
  try {
    const build = (dir, version, uv = 'exit 0') => {
      const app = path.join(root, dir, 'MLAgent.app'), engine = path.join(app, 'Contents/Resources/engine');
      for (const folder of ['mlagent', 'docs']) fs.mkdirSync(path.join(engine, folder), { recursive: true });
      fs.mkdirSync(path.join(app, 'Contents/MacOS'));
      fs.copyFileSync(asar, path.join(app, 'Contents/Resources/default_app.asar'));
      fs.writeFileSync(path.join(app, 'Contents/MacOS/MLAgent'), '#!/bin/sh\n', { mode: 0o755 });
      fs.writeFileSync(path.join(app, 'Contents/Info.plist'), `<plist version="1.0"><dict><key>CFBundleExecutable</key><string>MLAgent</string><key>CFBundleIdentifier</key><string>test.mlagent</string><key>CFBundleShortVersionString</key><string>${version}</string></dict></plist>`);
      for (const file of ['mlagent/cli.py', 'docs/guide.md', 'pyproject.toml', 'uv.lock']) fs.writeFileSync(path.join(engine, file), version);
      fs.writeFileSync(path.join(engine, 'uv'), `#!/bin/sh\n${uv}\n`, { mode: 0o755 });
      execFileSync('codesign', ['--force', '--deep', '--sign', '-', app], { stdio: 'ignore' });
      return app;
    };
    const zipped = (app) => {
      const zip = `${path.dirname(app)}.zip`;
      execFileSync('ditto', ['-c', '-k', '--keepParent', app, zip]);
      return fs.readFileSync(zip);
    };
    const bundle = build('Applications', '1.0.0');
    const installed = () => fs.readFileSync(path.join(bundle, 'Contents/Resources/engine/uv.lock'), 'utf8');
    const folder = path.join(root, 'data', 'update');
    fs.mkdirSync(path.dirname(folder));
    const github = (version, bytes, asset = {}) => async (url) => (url.startsWith('https://api.github.com/')
      ? Response.json({ tag_name: `v${version}`, assets: [{ name: `MLAgent-${version}-macos-${process.arch}.zip`, state: 'uploaded',
        browser_download_url: 'https://github.com/zip', digest: `sha256:${createHash('sha256').update(bytes).digest('hex')}`, ...asset }] })
      : new Response(bytes));
    // One app session: look for a release, then quit.
    const session = async (fetch, over = {}) => {
      let told = null;
      const updates = updater({ bundle, folder, version: installed(), fetch, onChange: (state) => { told = state; }, ...over });
      await updates.check();
      over.beforeQuit?.();
      updates.install();
      return told;
    };
    const next = zipped(build('next', '1.1.0'));

    assert.equal(await session(async () => { throw new Error('offline'); }), null);
    assert.equal(await session(github('1.0.0', next)), null, 'already current');
    assert.equal(await session(github('0.9.0', next)), null, 'never goes back');
    assert.equal(await session(github('1.1.0', next, { state: 'starter' })), null, 'still uploading');
    assert.equal(await session(github('1.1.0', next, { digest: null })), null, 'nothing to check it against');
    const manual = { version: '1.1.0', ready: false };
    assert.deepEqual(await session(github('1.1.0', next), { bundle: null }), manual, 'a source checkout is only told');
    assert.deepEqual(await session(github('1.1.0', next, { digest: `sha256:${'0'.repeat(64)}` })), manual, 'wrong checksum');
    assert.deepEqual(await session(github('1.1.0', zipped(build('broken', '1.1.0', 'exit 1')))), manual, 'its libraries do not install');
    const tampered = build('tampered', '1.1.0');
    fs.appendFileSync(path.join(tampered, 'Contents/Resources/engine/uv.lock'), 'x');
    assert.deepEqual(await session(github('1.1.0', zipped(tampered))), manual, 'broken signature');
    fs.chmodSync(path.dirname(bundle), 0o555);
    assert.deepEqual(await session(github('1.1.0', next)), manual, 'a folder it cannot write to');
    fs.chmodSync(path.dirname(bundle), 0o755);
    assert.equal(installed(), '1.0.0', 'none of that touched the app');

    // macOS can refuse the swap itself. The app stays, and the next session offers the download.
    const refuse = { beforeQuit: () => fs.chmodSync(path.dirname(bundle), 0o555) };
    assert.deepEqual(await session(github('1.1.0', next), refuse), { version: '1.1.0', ready: true });
    fs.chmodSync(path.dirname(bundle), 0o755);
    assert.equal(installed(), '1.0.0');
    assert.deepEqual(await session(github('1.1.0', next)), manual);

    const later = zipped(build('later', '1.2.0'));
    assert.deepEqual(await session(github('1.2.0', later)), { version: '1.2.0', ready: true }, 'a later release gets its own try');
    assert.equal(installed(), '1.2.0');
    execFileSync('codesign', ['--verify', '--deep', '--strict', bundle]);
    assert.equal(await session(github('1.2.0', later)), null);
    assert.ok(!fs.existsSync(folder), 'the old version and the download are gone');
  } finally {
    console.error = quiet;
    fs.chmodSync(path.join(root, 'Applications'), 0o755);
    fs.rmSync(root, { recursive: true, force: true });
  }
});
