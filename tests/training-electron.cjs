// Run with env -u ELECTRON_RUN_AS_NODE gui/node_modules/.bin/electron tests/training-electron.cjs from the repo root.
// The two settings that let training start without a click: a saved queue that carries on, and an assistant that may train.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const child = require('node:child_process');
const { app, BrowserWindow } = require('electron');
process.on('uncaughtException', err => { console.error(err); app.exit(1); });   // or Electron shows a box and waits
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mlagent-training-'));
app.setPath('userData', path.join(root, 'profile'));
for (const name of ['mlagent', '.venv']) fs.symlinkSync(path.resolve(name), path.join(root, name), 'dir');
fs.cpSync('gui', path.join(root, 'gui'), { recursive: true, filter: f => path.basename(f) !== 'node_modules' });
const runs = path.join(root, 'runs'), space = path.join(runs, '.workspace');
fs.mkdirSync(space, { recursive: true });
fs.writeFileSync(path.join(space, 'queue.json'), JSON.stringify([{ dir: 'first', project: 'local', input: null, about: { target: 'target', data: 'demo:wine', thread: 'main' },
  args: ['run', '--events', `--out=${path.join(runs, 'first')}`, '--target=target', '--planner=fake', '--folds=2', '--max-experiments=1', '--', 'demo:wine'] }]));
// The agent itself does nothing here. The test leaves the cards its tools would.
const spawn = child.spawn, launches = [];
child.spawn = (command, args, options) => {
  if (command !== 'claude') return spawn(command, args, options);
  launches.push(args.join(' '));
  return spawn('/bin/sh', ['-c', `read -r message; echo '{"type":"result"}'`], options);
};
require(path.join(root, 'gui/main.js'));
child.spawn = spawn;
setTimeout(() => { console.error('The training test took too long.'); app.exit(1); }, 170000).unref();
const record = dir => JSON.parse(fs.readFileSync(path.join(runs, dir, 'run.json'), 'utf8'));
let made = 0;
const leave = (folder, item) => {
  const id = (++made).toString(16).padStart(32, '0');
  fs.mkdirSync(path.join(space, 'local.' + folder), { recursive: true });
  fs.writeFileSync(path.join(space, 'local.' + folder, id + '.json'), JSON.stringify({ id, thread: 'main', created: made, reason: 'Worth a try.', ...item }));
  return id;
};
app.whenReady().then(async () => {
  const win = BrowserWindow.getAllWindows()[0], exec = code => win.webContents.executeJavaScript(code);
  const until = async code => {
    for (const start = Date.now(); !await exec('!!(' + code + ')');) {
      if (Date.now() - start > 60000) throw Error(code + ' failed. ' + await exec('document.body.innerText.slice(0,1500)'));
      await new Promise(resolve => setTimeout(resolve, 80));
    }
  };
  const loaded = () => new Promise(resolve => win.webContents.once('did-finish-load', resolve));
  if (win.webContents.isLoading()) await loaded();
  await until("document.querySelector('.overview')");
  await exec("$('tour').close()");
  assert.deepEqual(await exec("[state.queued[0].held, !!state.live, mayTrain()]"), [true, false, false], 'both settings start switched off');
  await exec("openSettings('runs')");
  await exec("(f => { f.elements.budget.value = 60; f.elements.maxExperiments.value = 2; f.elements.ensemble.checked = false; f.dispatchEvent(new Event('change')); })($('run-defaults'))");
  await exec("for (const key of ['mlagent.queueResumes', 'mlagent.assistantTrains']) $('settings').querySelector(`[data-remember=\"${key}\"]`).click()");
  assert.match(await exec("agentNote()"), /It can start training\.$/);
  // The window opens again, and the queue carries on by itself.
  win.webContents.reload();
  await loaded();
  await until("state.live?.dir === 'first' && !state.queued.length");
  await until("!state.live && state.runs.find(r => r.dir === 'first')?.winner");

  // A run plan starts with the person's own limits, and only what trains starts.
  const card = { kind: 'run', data: 'demo:wine', target: 'target', task: '', positive: '', metric: '', use: 'rows', column: '', holdout: 25 };
  await exec("openThread('main')");
  const plan = leave('cards', card), register = leave('cards', { kind: 'register', run: 'first', name: 'wine', note: '' });
  await exec("enqueue('What next?')");
  await until(`chat.items.find(i => i.id === '${plan}')?.started && state.live`);
  assert.match(launches.at(-1), /--trains/);
  assert.match(launches.at(-1), /starts by itself, up to 3 per message and within 60 seconds and 2 experiments each/);
  const dir = await exec(`chat.items.find(i => i.id === '${plan}').started`);
  assert.equal(await exec(`runName({ dir: '${dir}' })`), 'Training');
  assert.deepEqual(await exec(`[state.live.dir, state.live.threadOwner, chat.items.find(i => i.id === '${register}').started]`), [dir, { owner: 'local', id: 'main' }, undefined]);
  await until(`!state.live && state.runs.find(r => r.dir === '${dir}')?.winner`);
  const { config, experiments } = record(dir);
  assert.deepEqual([config.budget_s, config.max_experiments, config.holdout, config.ensemble, config.allow], [60, 2, .25, false, []]);
  assert.match(await exec(`chatLog.querySelector('[data-action=open-run][data-dir="${dir}"]').closest('.plan').innerText`), /Open run[\s\S]*Training started from this plan/);
  await until(`desk().links.main.includes('${dir}')`);

  // More models join the run that is on screen, within the same limits.
  await exec(`openTab(runKey('${dir}'))`);
  await until(`state.run?.dir === '${dir}'`);
  leave('cards', { kind: 'extend', run: dir, experiments: 150, budget: 80000 });
  await exec("enqueue('Go on')");
  await until("state.live && state.run === state.live");
  await until("!state.live && state.run.winnerId != null");
  const more = record(dir);
  assert.ok(more.experiments.length > experiments.length && more.experiments.length <= experiments.length + 2, `${more.experiments.length} models`);

  // So do the candidates it proposes for Experiments.
  const won = more.experiments.find(e => e.status === 'ok').plan;
  leave('proposals', { dir, dataset_id: more.dataset_id, plans: [{ ...won, model: 'logreg', hyperparams: { C: .37 }, scale: 'standard' }], skipped: [], baseline: won, baseline_id: 1,
    objective: 'Try a linear model', focus: 'explore', provider: 'assistant', limit: 1, score_target: null, budget: 9000 });
  await exec("enqueue('And a linear one')");
  await until("state.live && !labPending()");
  await until("!state.live && state.run.winnerId != null");
  assert.equal(record(dir).experiments.length, more.experiments.length + 1);
  assert.equal(JSON.parse(fs.readFileSync(path.join(space, 'local.agent.json'), 'utf8')).history[0].budget, 60);

  // One message starts three at most, each in a folder of its own. With Ask first nothing starts.
  const four = [1, 2, 3, 4].map(() => leave('cards', card));
  await exec("enqueue('Four more')");
  await until(`state.live && state.queued.length === 2 && !chat.working.size`);
  assert.equal(await exec('runName(state.queued[0])'), 'Waiting');
  const started = await exec(`${JSON.stringify(four)}.map(id => chat.items.find(i => i.id === id).started)`);
  assert.deepEqual([new Set(started.slice(0, 3)).size, started[3]], [3, undefined]);
  await exec("prefs.access = 'ask'; 0");
  const asked = leave('cards', card);
  await exec("enqueue('One more')");
  await until(`!chat.working.size && chat.items.some(i => i.id === '${asked}')`);
  assert.doesNotMatch(launches.at(-1), /--trains|The user lets you train/);
  assert.deepEqual(await exec(`[chat.items.find(i => i.id === '${asked}').started, state.queued.length, mayTrain()]`), [undefined, 2, false]);
  console.log('Training by itself passed');
  app.quit();
}).catch(err => { console.error(err); app.exit(1); });
app.on('quit', () => fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }));
