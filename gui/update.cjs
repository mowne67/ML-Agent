// Keeps the downloaded Mac app current with the project's GitHub releases. A new version is fetched in
// the background and put in place as the app quits. Electron's own updater only accepts apps signed
// with a paid Apple certificate, so this swaps the bundle itself. On Linux it only says that a version
// is out, because the package manager owns the installed files.
// ponytail: trusts whoever can publish a release, as the first download does. Sign the ZIPs with a key kept off GitHub if that stops being enough.
const { createHash } = require('node:crypto');
const { execFile } = require('node:child_process');
// Electron's fs reads the .asar file in an app bundle as a folder, and then cannot delete the bundle.
const fs = process.versions.electron ? require('original-fs') : require('node:fs');
const path = require('node:path');
const { Readable } = require('node:stream');
const { pipeline } = require('node:stream/promises');
const run = require('node:util').promisify(execFile);
const { install: setUp } = require('./setup.cjs');

const LATEST = 'https://api.github.com/repos/mowne67/ML-Agent/releases/latest';
const newer = (a, b) => a.localeCompare(b, 'en', { numeric: true }) > 0;

// The newest release this computer can use, or null. A release whose file is still uploading does not count yet.
async function latest(fetch, version) {
  const response = await fetch(LATEST);
  if (!response.ok) throw new Error(`GitHub answered ${response.status}.`);
  const release = await response.json();
  const next = /^v(\d+\.\d+\.\d+)$/.exec(release.tag_name)?.[1];
  const name = `MLAgent-${next}-${process.platform === 'darwin' ? `macos-${process.arch}.zip` : `linux-${process.arch}.deb`}`;
  const file = release.assets.find((a) => a.name === name && a.state === 'uploaded');
  const sha256 = /^sha256:([0-9a-f]{64})$/.exec(file?.digest)?.[1];
  return next && sha256 && newer(next, version) ? { version: next, url: file.browser_download_url, sha256 } : null;
}

// Downloads and checks a release. The folder named after the version appears only once everything has passed.
async function stage(fetch, release, folder) {
  const done = path.join(folder, release.version), partial = path.join(folder, 'partial');
  if (fs.existsSync(path.join(done, 'MLAgent.app'))) return path.join(done, 'MLAgent.app');
  await fs.promises.rm(folder, { recursive: true, force: true });
  fs.mkdirSync(partial, { recursive: true });
  const zip = path.join(partial, 'MLAgent.zip'), app = path.join(partial, 'MLAgent.app'), engine = path.join(partial, 'engine');
  const response = await fetch(release.url);
  if (!response.ok) throw new Error(`The download answered ${response.status}.`);
  const hash = createHash('sha256');
  await pipeline(Readable.fromWeb(response.body), async function* (chunks) {
    for await (const chunk of chunks) { hash.update(chunk); yield chunk; }
  }, fs.createWriteStream(zip));
  if (hash.digest('hex') !== release.sha256) throw new Error('The download does not match its published checksum.');
  await run('ditto', ['-x', '-k', zip, partial]);
  await run('codesign', ['--verify', '--deep', '--strict', app]);
  // Fetches the new libraries while there is a connection, and proves they install on this Mac.
  await setUp(path.join(app, 'Contents', 'Resources', 'engine'), engine, release.version, () => {}, true).done;
  for (const used of [zip, engine]) await fs.promises.rm(used, { recursive: true, force: true });
  fs.renameSync(partial, done);
  return path.join(done, 'MLAgent.app');
}

function swap(bundle, staged, folder) {
  const previous = path.join(folder, 'previous.app');
  fs.rmSync(previous, { recursive: true, force: true });
  fs.renameSync(bundle, previous);
  try { fs.renameSync(staged, bundle); } catch (error) { fs.renameSync(previous, bundle); throw error; }
}

// `bundle` is null for an app that runs from a source checkout: it only hears that a version is out.
function updater({ bundle, folder, version, fetch, onChange }) {
  let state = null, staged = null, busy = false;
  const refused = (next) => path.join(folder, `${next}.refused`);
  const installable = (next) => {
    try {
      // Not writable: another account installed it, or it was opened from the disk image.
      for (const dir of [bundle, path.dirname(bundle)]) fs.accessSync(dir, fs.constants.W_OK);
      return fs.statSync(bundle).dev === fs.statSync(path.dirname(folder)).dev && !fs.existsSync(refused(next));
    } catch { return false; }
  };
  return {
    state: () => state,
    // Resolves to what went wrong, if anything did.
    async check() {
      if (busy) return 'An update is being checked or downloaded already.';
      busy = true;
      try {
        const release = await latest(fetch, version);
        if (!release) { if (!staged) await fs.promises.rm(folder, { recursive: true, force: true }); return; }
        if (staged && state.version === release.version) return;
        staged = null;
        if (bundle && installable(release.version)) {
          staged = await stage(fetch, release, folder).catch((error) => { console.error('Update not ready:', error.message); return null; });
        }
        state = { version: release.version, ready: !!staged };
        onChange(state);
      } catch (error) { console.error('Update check:', error.message); return error.message; }   // offline, most often
      finally { busy = false; }
    },
    // Synchronous, because it runs as the app quits.
    install() {
      if (!staged) return;
      try { swap(bundle, staged, folder); } catch (error) {
        console.error('Update not installed:', error.message);
        fs.writeFileSync(refused(state.version), '');   // offer the download next time, not the same failure
      }
      staged = null;
    },
  };
}

module.exports = { latest, newer, stage, updater };
