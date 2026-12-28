// Run with env -u ELECTRON_RUN_AS_NODE gui/node_modules/.bin/electron tests/queue-electron.cjs from the repo root.
// Runs that were waiting when the app closed are back after a start, train only when told to, and survive the next quit.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { app, BrowserWindow, dialog } = require('electron');
process.on('uncaughtException', err => { console.error(err); app.exit(1); });   // or Electron shows a box and waits
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mlagent-queue-'));
app.setPath('userData', path.join(root, 'profile'));
for (const name of ['mlagent', '.venv']) fs.symlinkSync(path.resolve(name), path.join(root, name), 'dir');
fs.cpSync('gui', path.join(root, 'gui'), { recursive: true, filter: f => path.basename(f) !== 'node_modules' });
const runs = path.join(root, 'runs'), file = path.join(runs, '.workspace', 'queue.json');
const entry = (dir, change) => ({ dir, project: 'local', input: null, about: { target: 'target', data: 'demo:wine', thread: 'main' },
  args: ['run', '--events', `--out=${path.join(runs, dir)}`, '--target=target', '--planner=fake', '--folds=2', '--max-experiments=1', '--', 'demo:wine'], ...change });
fs.mkdirSync(path.dirname(file), { recursive: true });
fs.writeFileSync(file, JSON.stringify([entry('first'), entry('second'), entry('third', { args: entry('third').args.with(6, '--max-experiments=200') }), entry('fourth'),
  entry('gone', { project: 'f'.repeat(36) }), entry('../outside'), entry('odd', { args: ['schedule'] })]));
dialog.showMessageBoxSync = () => { throw Error('quitting must not ask: the queue is kept'); };
require(path.join(root, 'gui/main.js'));
setTimeout(() => { console.error('The saved queue test took too long.'); app.exit(1); }, 100000).unref();
const saved = () => JSON.parse(fs.readFileSync(file, 'utf8')).map(w => w.dir);
app.whenReady().then(async () => {
  const win = BrowserWindow.getAllWindows()[0], exec = code => win.webContents.executeJavaScript(code);
  const until = async code => {
    for (const start = Date.now(); !await exec('!!(' + code + ')');) {
      if (Date.now() - start > 40000) throw Error(code + ' failed. ' + await exec('document.body.innerText.slice(0,900)'));
      await new Promise(resolve => setTimeout(resolve, 80));
    }
  };
  if (win.webContents.isLoading()) await new Promise(resolve => win.webContents.once('did-finish-load', resolve));
  await until("document.querySelector('.overview')");
  await exec("$('tour').close()");
  assert.deepEqual(await exec('state.queued.map(r => [r.dir, r.held, r.waiting])'), ['first', 'second', 'third', 'fourth'].map(dir => [dir, true, true]));
  assert.match(await exec("main.querySelector('.needs').innerText"), /4 runs were waiting when MLAgent closed[\s\S]*Start the queue/);
  await exec("openTool('runs')");
  assert.match(await exec("$('runs').innerText"), /4 runs were waiting[\s\S]*Not started yet/);
  assert.deepEqual([fs.existsSync(path.join(runs, 'first')), await exec('!!state.live')], [false, false], 'nothing trains by itself');
  await exec("$('runs').querySelector('[data-action=cancel-queued][data-dir=second]').click()");
  await until("state.queued.length === 3");
  assert.deepEqual(saved(), ['first', 'third', 'fourth', 'gone', 'odd'].filter(dir => !['gone', 'odd'].includes(dir)));
  await exec("$('runs').querySelector('[data-action=start-queue]').click()");
  await until("state.live?.dir === 'first' && !$('runs').querySelector('.held')");
  assert.deepEqual(saved(), ['third', 'fourth']);
  await until("state.live?.dir === 'third' && state.live.experiments.length");   // the next one follows by itself
  assert.equal(JSON.parse(fs.readFileSync(path.join(runs, 'first', 'run.json'), 'utf8')).status, 'completed');
  assert.deepEqual(saved(), ['fourth']);
  app.once('will-quit', () => {
    try { assert.deepEqual(saved(), ['fourth']); console.log('Saved queue passed'); } catch (err) { console.error(err); process.exitCode = 1; app.exit(1); }
  });
  app.quit();
}).catch(err => { console.error(err); app.exit(1); });
app.on('quit', () => fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }));
