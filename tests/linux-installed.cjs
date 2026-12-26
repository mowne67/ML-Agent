// Uses the installed package the way a new user does: first launch, setup, then a training run.
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path');
const { spawn, execFileSync } = require('node:child_process');
const { setTimeout: delay } = require('node:timers/promises');

const home = path.join(process.env.HOME, '.config', 'MLAgent', 'engine');
const shot = (name) => { try { execFileSync('import', ['-window', 'root', `/out/${name}.png`]); } catch (error) { console.error(error.message); } };
const started = Date.now(), log = (text) => console.log(`${((Date.now() - started) / 1000).toFixed(0)}s ${text}`);
// An app menu starts it without TERM.
const { TERM, ...env } = process.env;
const app = spawn('/opt/MLAgent/mlagent', ['--remote-debugging-port=9333'], { env, stdio: 'inherit' });
const exited = new Promise((resolve) => app.once('exit', resolve));

async function until(what, check, seconds) {
  for (const end = Date.now() + seconds * 1000; Date.now() < end; await delay(500)) {
    const value = await Promise.resolve().then(check).catch(() => null);
    if (value) { log(what); return value; }
    assert.equal(app.exitCode ?? app.signalCode, null, `The app closed before: ${what}`);
  }
  throw new Error(`Timed out before: ${what}`);
}

(async () => {
  const dialog = await until('asks to set up', () => execFileSync('xdotool', ['search', '--onlyvisible', '--class', 'mlagent'], { encoding: 'utf8' }).trim().split('\n').pop(), 60);
  await delay(1000);
  shot('1-first-launch');
  execFileSync('xdotool', ['windowfocus', '--sync', dialog, 'key', 'Return']);
  await until('installs the engine', () => fs.existsSync(path.join(home, 'version.txt')), 1500);
  const page = await until('opens the app', async () => (await (await fetch('http://127.0.0.1:9333/json')).json()).find((t) => t.url.endsWith('/index.html')), 60);
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve) => socket.addEventListener('open', resolve));
  let id = 0;
  const evaluate = (expression) => new Promise((resolve, reject) => {
    const mine = ++id;
    const hear = ({ data }) => {
      const message = JSON.parse(data);
      if (message.id !== mine) return;
      socket.removeEventListener('message', hear);
      const { result, exceptionDetails } = message.result;
      if (exceptionDetails) reject(new Error(exceptionDetails.exception?.description)); else resolve(result.value);
    };
    socket.addEventListener('message', hear);
    socket.send(JSON.stringify({ id: mine, method: 'Runtime.evaluate', params: { expression, awaitPromise: true, returnByValue: true } }));
  });
  await until('shows the overview', () => evaluate("!!document.querySelector('.overview')"), 60);
  await until('offers the tour', () => evaluate("!!$('tour').open"), 30);
  await evaluate("$('tour-skip').click()");
  await evaluate("openTab('project').then(() => actions.sample({dataset:{sample:'wine'}}))");
  await until('reads a sample', () => evaluate("!!document.querySelector('[data-action=review]:enabled')"), 60);
  await evaluate("document.querySelector('[data-action=review]').click()");
  await until('checks the data', () => evaluate("!!document.querySelector('[data-action=start]:enabled')"), 60);
  await evaluate("state.form.maxExperiments = 3; document.querySelector('[data-action=start]').click()");
  await until('trains', () => evaluate('!!state.live?.experiments.length'), 120);
  await until('finds a winner', () => evaluate("!state.live && state.run?.savedStatus === 'completed'"), 300);
  await delay(1000);
  shot('2-finished-run');
  const run = await evaluate('state.run.dir');
  assert.ok(fs.existsSync(path.join(home, 'runs', run, 'predictor.joblib')));
  await evaluate(`api.trashRun(${JSON.stringify(run)})`);
  assert.ok(!fs.existsSync(path.join(home, 'runs', run)) && fs.existsSync(path.join(process.env.HOME, '.local/share/Trash/files', run)));
  log('moves the run to the Trash');
  evaluate('window.close()').catch(() => {});
  assert.equal(await Promise.race([exited, delay(15000, 'still open')]), 0);
  log('quits');
})().catch((error) => { console.error(error); shot('failure'); app.kill(); process.exitCode = 1; });
