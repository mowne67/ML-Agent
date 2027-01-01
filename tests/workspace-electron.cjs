// Run with env -u ELECTRON_RUN_AS_NODE gui/node_modules/.bin/electron tests/workspace-electron.cjs from the repo root.
// Isolate both the Electron profile and the checkout's run history.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { app, BrowserWindow, dialog, shell } = require('electron');
process.on('uncaughtException', err => { console.error(err); app.exit(1); });   // or Electron shows a box and waits
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mlagent-workspace-'));
app.setPath('userData', path.join(root, 'profile'));
fs.symlinkSync(path.resolve('mlagent'), path.join(root, 'mlagent'), 'dir');
fs.symlinkSync(path.resolve('.venv'), path.join(root, '.venv'), 'dir');
if (fs.existsSync('engines')) fs.symlinkSync(path.resolve('engines'), path.join(root, 'engines'), 'dir');
fs.cpSync('gui', path.join(root, 'gui'), { recursive: true, filter: f => path.basename(f) !== 'node_modules' });
// Stub the provider boundary so this test never invokes a user's agent or login.
const child = require('node:child_process');
const spawn = child.spawn;
const contexts = [], launches = [], places = [];
// OpenCode's side of its protocol, as OpenCode 2.7 sends it: a thought, a command, and a reply.
const opencode = `require('node:readline').createInterface({ input: process.stdin }).on('line', line => {
  const { id, method } = JSON.parse(line), send = m => console.log(JSON.stringify({ jsonrpc: '2.0', ...m }));
  const update = u => send({ method: 'session/update', params: { update: u } }), command = { toolCallId: 'c', kind: 'execute', title: 'echo tick', rawInput: { command: 'echo tick' } };
  if (method === 'session/prompt') for (const u of [{ sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Run it' } }, { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: ' now.' } },
    { sessionUpdate: 'tool_call', ...command, status: 'pending' }, { sessionUpdate: 'tool_call_update', ...command, status: 'in_progress' },
    { sessionUpdate: 'tool_call_update', toolCallId: 'c', status: 'completed', content: [{ type: 'content', content: { type: 'text', text: 'tick' } }] },
    { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'done' } }]) update(u);
  send({ id, result: { sessionId: 's' } });
})`;
child.spawn = (command, args, options) => {
  if (command === 'opencode') return spawn('node', ['-e', opencode], options);
  if (command !== 'claude') return spawn(command, args, options);
  contexts.push(args[args.indexOf('--append-system-prompt') + 1]);
  launches.push(args);
  places.push(options.cwd);
  // Told to write, it leaves a file where it works. Told to wait, it starts a reply and works on until the test lets it go.
  const line = message => `printf '%s\\n' '${JSON.stringify(message)}'`;   // echo would undo the backslashes
  const say = event => line({ type: 'stream_event', event: { index: 0, ...event } });
  const tool = (id, name, input, output) => { const json = JSON.stringify(input), half = json.length - 8; return [
    say({ type: 'content_block_start', content_block: { type: 'tool_use', id, name } }),
    say({ type: 'content_block_delta', delta: { type: 'input_json_delta', partial_json: json.slice(0, half) } }), `while [ ! -f .${id}1 ]; do sleep 0.1; done`,
    say({ type: 'content_block_delta', delta: { type: 'input_json_delta', partial_json: json.slice(half) } }), say({ type: 'content_block_stop' }), `while [ ! -f .${id}2 ]; do sleep 0.1; done`,
    line({ type: 'user', message: { content: [{ type: 'tool_result', tool_use_id: id, content: [{ type: 'text', text: output }] }] } })].join('; '); };
  return spawn('/bin/sh', ['-c', `read -r message; printf '%s' "$message" > .message; case "$message" in *"write a script"*) echo 'print(1)' >> made.py;;
    *"show your work"*) ${tool('one', 'Bash', { command: 'ls data\nls runs' }, 'wine.csv')};
      ${tool('two', 'mcp__mlagent__query_data', { dataset: 'x', sql: 'select 1 from data' }, JSON.stringify({ rows: 1, columns: ['kind'], first: [['<b>red</b>']] }))};;
    *"work the pages"*) cat .stream;;
    *"wait here"*) ${say({ type: 'content_block_start', content_block: { type: 'text' } })}; ${say({ type: 'content_block_delta', delta: { type: 'text_delta', text: 'Looking' } })}
      while [ ! -f .go ]; do sleep 0.1; done;; esac; echo '{"type":"result"}'`], options);
};
// An Omarchy desktop that has not set a theme yet.
const desktop = path.join(root, 'home/.local/state/omarchy/current');
fs.mkdirSync(desktop, { recursive: true });
os.homedir = () => path.join(root, 'home');
require(path.join(root, 'gui/main.js'));
child.spawn = spawn;
// Never touch the real Trash.
const trash = path.join(root, 'trash');
shell.trashItem = async file => {
  fs.mkdirSync(trash, { recursive: true });
  const to = path.join(trash, path.basename(file));
  fs.renameSync(file, fs.existsSync(to) ? `${to} ${fs.readdirSync(trash).length}` : to);
};
// A two-class run for the cut-off checks trains beside the interface checks.
const binary = path.join(root, 'binary');
const training = new Promise((resolve, reject) => child.execFile('.venv/bin/python',
  ['-m','mlagent.cli','run','demo:breast_cancer','--target','target','--planner','fake','--max-experiments','2','--folds','3','--no-ensemble','--out',binary],
  error => error ? reject(error) : resolve()));
const errors = [];
app.on('web-contents-created', (_, wc) => wc.on('console-message', details => {
  if (details.level === 'error') errors.push(details.message);
}));
app.whenReady().then(async () => {
  const win = BrowserWindow.getAllWindows()[0];
  const exec = code => win.webContents.executeJavaScript(code);
  async function until(code) {
    const start = Date.now();
    while (!await exec('!!(' + code + ')')) {
      if (Date.now() - start > 45000 || errors.length) throw Error(code + ' failed. ' + errors.join('\n') + await exec("document.body.innerText.slice(0,900)"));
      await new Promise(resolve => setTimeout(resolve, 80));
    }
  }
  const loaded = () => new Promise(resolve => win.webContents.once('did-finish-load', resolve));
  if (win.webContents.isLoading()) await loaded();
  await until("document.querySelector('.overview')");
  // Someone new gets the tour. Every step frames something on screen and keeps its card beside it.
  await until("$('tour').open");
  for (const wanted of [[1440, 900], [699, 400], [480, 800], [1000, 560]]) {   // the middle two: tiled beside another window
    win.setSize(...wanted);
    const size = win.getContentSize();   // a small display gives less than it was asked for
    assert.ok(size[0] <= wanted[0], 'the window can be this narrow');
    await until(`innerWidth === ${size[0]} && innerHeight === ${size[1]}`);
    const steps = await exec('tourSteps.map((_, i) => i).slice(1)');
    for (const step of [...steps, ...steps.toReversed()]) {
      assert.ok(await exec("(s => s.scrollWidth <= s.clientWidth)(document.querySelector('.side'))"), 'the sidebar fits its width');
      await exec(`showTourStep(${step})`);
      const read = () => exec(`(() => {
        const card = $('tour').getBoundingClientRect(), back = getComputedStyle($('tour'), '::backdrop');
        const [top, right, bottom, left] = ['top', 'right', 'bottom', 'left'].map(side => parseFloat(back[side]));
        const frame = { top, left, right: innerWidth - right, bottom: innerHeight - bottom };
        return { key: tourSteps[${step}][0], card: card.toJSON(), frame,
          over: card.left < frame.right && card.right > frame.left && card.top < frame.bottom && card.bottom > frame.top };
      })()`);
      const fits = ({ card, frame, over }) => frame.right - frame.left > 40 && frame.bottom - frame.top > 25 && frame.top >= 0 && frame.bottom <= size[1]
        && !over && card.width > 330 && card.top >= 0 && card.left >= 0 && card.right <= size[0] && card.bottom <= size[1];
      let at = await read();   // the browser may place the card again on the next frame
      for (let i = 0; i < 20 && !fits(at); i++) { await new Promise(resolve => setTimeout(resolve, 50)); at = await read(); }
      assert.ok(fits(at), 'frames its part, with the card in view beside it: ' + JSON.stringify({ size, ...at }));
    }
  }
  await exec("showTourStep(1); $('tour-next').focus(); $('tour-next').click()");
  await new Promise(resolve => setTimeout(resolve, 100));
  assert.equal(await exec("document.activeElement.id"), 'tour-next', 'the keyboard stays on Next from step to step');
  await exec("showTourStep(tourSteps.length - 1); $('tour-next').click()");
  await until("!$('tour').open && remembered('mlagent.tour') === 'done' && !document.documentElement.dataset.tour");
  await exec("openPalette(); $('command').value = 'take the tour'; searchCommands(); $('results').querySelector('button').click()");
  await until("$('tour').open");
  // A refusal is said in the window: not twice, three at most, inside an open dialog and still there once it closes.
  assert.deepEqual(await exec("['Wait.', 'Wait.', 'One', 'Two', 'Three'].forEach(text => alert(text)); [$('toasts').parentElement.id, ...[...$('toasts').children].map(p => p.firstChild.data)]"),
    ['tour', 'One', 'Two', 'Three']);
  await exec("$('tour-skip').click()");
  await until("!$('tour').open && $('toasts').parentElement === document.body");
  assert.equal(await exec("$('toasts').querySelector('button').click(); $('toasts').textContent"), 'Two×Three×');
  await exec("$('toasts').replaceChildren()");
  assert.equal(await exec("$('tour').open"), false);
  // The app brings its own typefaces, so it looks the same on every computer.
  assert.deepEqual(await exec("document.fonts.load('13px \"Geist Mono\"').then(() => document.fonts.ready).then(() => [...document.fonts].map(f => f.status))"), ['loaded', 'loaded']);
  // A VS Code theme recolours the app, belongs to its own mode, survives a reload and can be removed.
  const themeFile = path.join(root, 'plum.json'), pickFile = dialog.showOpenDialog;
  fs.writeFileSync(themeFile, `{ // as VS Code writes them
    "name": "Plum", "type": "dark", "colors": { "editor.background": "#2b1030", "editor.foreground": "#f0e0f4", "button.background": "#e08a2e", }, }`);
  dialog.showOpenDialog = async () => ({ filePaths: [themeFile] });
  const look = () => exec("(s => [s.backgroundColor, document.documentElement.dataset.theme])(getComputedStyle(document.body))");
  // The macOS window buttons sit in the app's own bar: the rail runs up behind them, and the tab bar carries its colour on.
  win.webContents.setBackgroundThrottling(false);   // a covered window would hand back an old frame
  const bar = await exec("parseFloat(getComputedStyle(document.body, '::before').height)");
  assert.equal(bar, process.platform === 'darwin' ? await exec("document.querySelector('.workspace-bar').offsetHeight || 48") : 0);
  const pixel = async (x, y) => (await win.webContents.capturePage({ x, y, width: 1, height: 1 })).toBitmap().subarray(0, 4).toString('hex');
  const strips = new Set();
  const blends = async () => {
    await exec("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))");
    for (const x of [100, 600]) strips.add(await pixel(x, 2));
    assert.equal(await pixel(100, 2), await pixel(100, bar + 2));
  };
  // On Omarchy the app wears the desktop's theme and changes with it, until another is chosen.
  const wear = (type, paper) => {
    fs.rmSync(path.join(desktop, 'theme'), { recursive: true, force: true });
    fs.mkdirSync(path.join(desktop, 'next'));
    fs.writeFileSync(path.join(desktop, 'next/vscode-theme.json'), JSON.stringify({ type, colors: { 'editor.background': paper } }));
    fs.renameSync(path.join(desktop, 'next'), path.join(desktop, 'theme'));
  };
  const worn = (paper) => until(`document.documentElement.style.getPropertyValue('--paper') === '${paper}'`);
  wear('dark', '#010603'); await worn('#010603');
  wear('light', '#eff1f5'); await worn('#eff1f5');
  assert.deepEqual(await look(), ['rgb(239, 241, 245)', 'light']);
  const again = loaded();
  win.webContents.reload();
  await again;
  await until("document.querySelector('.overview')");
  assert.deepEqual(await look(), ['rgb(239, 241, 245)', 'light']);
  assert.equal(await exec("$('theme-list').querySelector(':checked').value"), 'omarchy');
  await exec("$('theme-toggle').click()");
  assert.deepEqual(await look(), ['rgb(23, 25, 35)', 'dark']);
  wear('light', '#faf4ed');
  await until("$('theme-list').querySelector('[value=omarchy]').closest('label').innerHTML.includes('#faf4ed')");
  const plain = await look();
  assert.deepEqual(plain, ['rgb(23, 25, 35)', 'dark'], 'a chosen theme stays when the desktop changes');
  // Home has no bar above it: its strip carries on the page, as the rail's carries on the rail.
  await exec("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))");
  for (const x of [100, 600]) assert.equal(await pixel(x, 2), await pixel(x, bar + 2));
  assert.notEqual(await pixel(100, 2), await pixel(600, 2));
  await exec("openTool('runs')");
  await blends();
  await exec("openPalette(); $('command').value = 'vs code themes'; searchCommands(); $('results').querySelector('button').click()");
  await until("state.view === 'settings' && !$('settings').hidden && $('theme-list').checkVisibility()");
  await exec("document.querySelector('[data-action=theme-file]').click()");
  await until("$('theme-status').textContent === 'Now using Plum.'");
  dialog.showOpenDialog = pickFile;
  assert.deepEqual(await look(), ['rgb(43, 16, 48)', 'dark']);
  assert.equal(await exec("$('theme-list').querySelector(':checked').value"), 'From a file/Plum');
  await blends();
  await exec("$('theme-toggle').click()");
  assert.equal(await exec("$('theme-list').querySelector(':checked').dataset.mode"), 'light');
  assert.deepEqual(await look(), ['rgb(255, 255, 255)', 'light']);
  await blends();
  assert.equal(strips.size, 3, 'the rail and the tab bar share one colour, a new one in each theme: ' + [...strips]);
  await exec("$('theme-toggle').click(); closeTab('runs'); actions.overview()");
  const reloaded = loaded();
  win.webContents.reload();
  await reloaded;
  await until("document.querySelector('.overview')");
  assert.deepEqual(await look(), ['rgb(43, 16, 48)', 'dark']);
  await exec("openSettings('appearance').then(() => { document.querySelector('[data-action=theme-remove]').click(); document.querySelector('[data-action=settings-back]').click(); })");
  assert.deepEqual(await look(), plain);
  await exec(`
    document.querySelector('[data-action=create-project]').click();
    $('project-form').elements.name.value = 'Wine study';
    $('project-form').elements.goal.value = 'Identify the cultivar';
    $('project-form').requestSubmit();
  `);
  await until("project?.name === 'Wine study'");
  assert.equal(await exec("$('needs-badge').textContent + main.querySelector('.needs').textContent"), '');
  await exec("document.querySelector('#project-nav [data-view=lab]').click()");
  await exec("document.querySelector('[data-action=lab-tab][data-key=memory]').click(); $('lab-memory').elements.constraints.value='Only pre-harvest signals'; $('lab-memory').requestSubmit()");
  await until("!labState().busy");
  assert.equal(await exec("labState().saved.memory.constraints"),'Only pre-harvest signals');
  await exec("actions.overview()");
  await exec("enqueue('Project question')");
  await until("!chat.working.size && chat.items.length");
  assert.match(contexts[0], /Only pre-harvest signals/);
  assert.match(contexts[0], /docs\/guide\.md is the complete guide/);
  // Connections are off until chosen; then Claude Code gets the servers and must ask before using them.
  assert.deepEqual(Object.keys(JSON.parse(launches[0][launches[0].indexOf('--settings') + 1]).permissions), ['allow']);
  assert.ok(!contexts[0].includes('outside services'));
  // Settings opens from the assistant, keeps the page behind it, and its pickers are the panel's own.
  await exec("document.querySelector('#project-nav [data-view=lab]').click()");
  await until("state.view === 'lab'");
  await exec("document.body.classList.contains('chat-hidden') && actions['chat-toggle'](); $('agent-options').showPopover(); $('agent-options').querySelector('[data-section=connections]').click()");
  await until("$('chat-links').checkVisibility() && !$('theme-list').checkVisibility() && !$('project-nav').checkVisibility()");
  const picked = (id, value) => exec(`(s => { s.value = '${value}'; s.dispatchEvent(new Event('change', { bubbles: true })); })(document.querySelector('${id}'))`);
  await picked('[data-for=chat-access]', 'ask');
  assert.equal(await exec("prefs.access + $('chat-access').value"), 'askask');
  await picked('#chat-access', 'auto');
  assert.equal(await exec("document.querySelector('[data-for=chat-access]').value + prefs.access"), 'autoauto');
  // Defaults reach a setup without a table; a value out of range is not kept. Keys go to .env and never come back.
  await exec("openSettings('runs')");
  await picked('#run-defaults [name=maxExperiments]', '9');
  await picked('#run-defaults [name=budget]', '5');
  assert.deepEqual(await exec("[state.form.maxExperiments, newForm().maxExperiments, newForm().budget]"), [9, 9, 300]);
  await exec("document.querySelector('[data-action=runs-reset]').click()");
  assert.deepEqual(await exec("[state.form.maxExperiments, $('run-defaults').elements.maxExperiments.value, $('run-defaults').elements.budget.value]"), [14, '14', '300']);
  await exec("openSettings('keys'); $('KAGGLE_API_TOKEN').value = 'test-token'; $('KAGGLE_API_TOKEN').form.requestSubmit()");
  await until("$('KAGGLE_API_TOKEN').value === '' && $('KAGGLE_API_TOKEN').form.querySelector('output').textContent !== 'Not set'");
  assert.equal(fs.readFileSync(path.join(root, '.env'), 'utf8'), 'KAGGLE_API_TOKEN=test-token\n');
  assert.ok(!(await exec("document.documentElement.outerHTML + JSON.stringify(localStorage)")).includes('test-token'));
  await exec("api.saveKey('KAGGLE_API_TOKEN', '').then(showKeys)");
  assert.equal(fs.readFileSync(path.join(root, '.env'), 'utf8'), '');
  await exec("document.dispatchEvent(new KeyboardEvent('keydown', { key: ',', ctrlKey: true, bubbles: true })); openSettings('connections')");
  await exec("$('chat-links').querySelector('[name=kaggle]').click(); $('link-form').elements.name.value='kaggle'; $('link-form').elements.url.value='https://example.com/mcp'; $('link-form').requestSubmit()");
  assert.deepEqual(await exec("prefs.connections"), { custom: [], kaggle: true });   // a taken name is refused
  await exec("$('link-form').elements.name.value='my-docs'; $('link-form').elements.name.dispatchEvent(new Event('input',{bubbles:true})); $('link-form').requestSubmit()");
  assert.match(await exec("$('chat-custom').textContent"), /my-docs/);
  await exec("enqueue('Find a dataset')");
  await until("!chat.working.size && chat.items.some(i => i.text === 'Find a dataset')");
  const given = flag => JSON.parse(launches.at(-1)[launches.at(-1).indexOf(flag) + 1]);
  assert.deepEqual(Object.keys(given('--mcp-config').mcpServers), ['kaggle', 'my-docs', 'mlagent']);
  assert.deepEqual(given('--settings').permissions.ask, ['mcp__kaggle', 'mcp__my-docs']);
  assert.match(contexts.at(-1), /outside services as MCP servers: kaggle, my-docs/);
  await exec("$('chat-links').querySelector('[name=kaggle]').click(); $('chat-custom').querySelector('button').click(); actions['chat-toggle'](); document.querySelector('[data-action=settings-back]').click()");
  await until("state.view === 'lab' && $('settings').hidden && !desk().tabs.includes('settings')");
  await exec("actions.overview()");
  assert.deepEqual(await exec("prefs.connections"), { custom: [], kaggle: false });
  assert.match(contexts[0], /project conversation[\s\S]*Identify the cultivar/);
  assert.deepEqual(await exec("[$('new-thread').getAttribute('aria-current'), document.querySelector('#project-nav [aria-current], #thread-list [aria-current]'), document.body.dataset.layout]"), ['page', null, 'home']);
  await exec("chatInput.value = 'draft for overview'; document.querySelector('[data-task=forecast]').click()");
  assert.equal(await exec("state.view"), 'new');
  assert.equal(await exec("document.querySelector('[data-task][aria-pressed=true]').dataset.task"), 'forecast');
  assert.match(await exec("threadContext()"), /Time-series forecasting/);
  await exec("document.querySelector('[data-task=supervised]').click()");
  assert.equal(await exec('chatInput.value'), 'draft for overview');
  await exec("enqueue('Setup question')");
  await until("!chat.working.size && chat.items.length");
  assert.match(contexts[1], /Research thread[\s\S]*Identify the cultivar/);
  const seriesPath=path.join(root, 'series.csv');
  // Semicolons, and one month is missing.
  fs.writeFileSync(seriesPath, 'month;sales\n'+Array.from({length:61},(_,i)=>i+';'+(i%5)).toSpliced(30,1).join('\n'));
  await exec(`setData(${JSON.stringify(seriesPath)})`);
  await exec(`(() => {const select=document.querySelector('[data-field=task]');select.value='forecast';select.dispatchEvent(new Event('change',{bubbles:true}));})()`);
  async function input(selector, value) {
    await exec(`(() => {const el=document.querySelector(${JSON.stringify(selector)});
      el.value=${JSON.stringify(value)}; el.dispatchEvent(new Event('input',{bubbles:true}));})()`);
  }
  await input('[name=period]', '1');
  assert.ok(await exec("$('analysis-form').querySelector('[type=submit]').disabled"));
  await input('[name=period]', '0');
  await input('[name=horizon]', '19');
  assert.match(await exec("main.querySelector('.analysis-feedback').textContent"), /63 rows/);
  await input('[name=horizon]', '5');
  await exec("$('analysis-form').requestSubmit()");
  await until("!state.form.busy");
  assert.equal(await exec("state.form.error"), null);
  assert.ok(await exec("document.querySelector('.analysis-result svg')"));
  assert.match(await exec("main.querySelector('.analysis-result .note').textContent"), /1 missing period filled with the last known value/);
  assert.equal(await exec("main.querySelector('[aria-current=step]').dataset.step"),'2');
  await exec("actions['reset-setup']()");
  assert.ok(await exec("!state.form.data && main.querySelector('[data-action=restore-setup]')"));
  await exec("main.querySelector('[data-action=restore-setup]').click()");
  assert.ok(await exec("main.querySelector('.analysis-result svg')"));
  await exec("actions['reset-setup']()");
  // A column of texts is found by itself. A job that needs an engine says so, and the others run without one.
  const textPath=path.join(root, 'reviews.csv');
  const said=['the parcel came late and the box was crushed','lovely soup and very friendly people at the door','my invoice was wrong and nobody answers the phone'];
  fs.writeFileSync(textPath, 'id,review,stars\n'+Array.from({length:60},(_,i)=>`${i},${said[i%3]} on day ${i},${1+i%5}`).join('\n'));
  await exec(`setData(${JSON.stringify(textPath)})`);
  await exec(`(() => {const select=document.querySelector('[data-field=task]');select.value='text';select.dispatchEvent(new Event('change',{bubbles:true}));})()`);
  assert.equal(await exec("$('analysis-form').elements.column.value"), 'review');
  const models = await exec("api.engine('state','text')");
  await exec("showEngine('text', { version:'', busy:false, line:'', error:'' })");
  await input('[name=job]', 'labels');
  assert.match(await exec("$('analysis-form').textContent"), /Text models are not installed yet/);
  assert.ok(await exec("$('analysis-form').querySelector('[type=submit]').disabled"));
  await exec("showEngine('text', { version:'5', busy:false, line:'', error:'' })");
  assert.match(await exec("main.querySelector('.analysis-feedback').textContent"), /at least two labels/);
  await input('[name=labels]', 'delivery, billing');
  assert.ok(await exec("!$('analysis-form').querySelector('[type=submit]').disabled && !$('analysis-form').querySelector('[data-engine-note]')"));
  await exec(`showEngine('text', ${JSON.stringify(models)})`);
  await input('[name=job]', 'keywords');
  assert.equal(await exec("$('analysis-form').requestSubmit(); main.querySelector('[data-action=analysis-cancel]').disabled"), false);
  await until("!state.form.busy");
  assert.equal(await exec("state.form.error"), null);
  assert.match(await exec("main.querySelector('.analysis-result').textContent"), /Pick out keywords[\s\S]*Read review in 60 rows/);
  assert.ok(await exec("[...main.querySelectorAll('.text-result .ev-scroll')].every(t => t.scrollWidth <= t.clientWidth)"), 'the answers are in view beside the texts');
  if (process.env.MLAGENT_TEST_SHOTS) fs.writeFileSync(path.join(process.env.MLAGENT_TEST_SHOTS, 'text.png'), (await win.webContents.capturePage()).toPNG());
  await exec("main.querySelector('[data-action=analysis-open]').click()");
  await until("state.view === 'studio' && !studioState().busy && studioState().meta");
  assert.ok(await exec("studioState().meta.columns.some(c => (c.name || c) === 'keywords')"));
  await exec("window.confirm = () => true; actions['studio-delete']({ dataset: {} })");
  await until("!studioState().busy && !studioState().library.length");
  await exec("actions.library(), openTab('new')");
  await exec("actions['reset-setup']()");
  // A rating is taken as categories until someone says that it is a number.
  const ratingPath=path.join(root, 'rating.csv');
  fs.writeFileSync(ratingPath, 'size,rating\n'+Array.from({length:120},(_,i)=>i%17+','+(i%9 ? i%8 : '')).join('\n'));
  await exec(`setData(${JSON.stringify(ratingPath)})`);
  await exec("document.querySelector('[data-action=review]').click()");
  await until("document.querySelector('[data-action=start]:enabled')");
  assert.match(await exec("main.querySelector('.facts').textContent"), /Classification into 8 classes[\s\S]*14 rows have no rating[\s\S]*choose “A number”/);
  await exec("main.querySelector('.setup-actions [data-action=setup-step]').click()");
  await exec(`(() => {const select=document.querySelector('[data-field=targetTask]');select.value='regression';select.dispatchEvent(new Event('change',{bubbles:true}));})()`);
  await exec("document.querySelector('[data-action=review]').click()");
  await until("document.querySelector('[data-action=start]:enabled')");
  assert.match(await exec("main.querySelector('.facts').textContent"), /Regression/);
  assert.equal(await exec("main.querySelector('[data-field=metric]').value"), 'neg_root_mean_squared_error');
  await exec("actions['reset-setup']()");
  await exec("document.querySelector('#project-nav [data-view=studio]').click()");
  await until("state.view === 'studio' && !studioState().busy");
  await exec(`const sample = document.querySelector('[data-studio=sample]');
    sample.value = 'wine'; sample.dispatchEvent(new Event('change',{bubbles:true}));`);
  await until("!studioState().busy && document.querySelector('.sheet tbody')");
  assert.equal(await exec("document.querySelectorAll('.sheet tbody tr').length"), 50);
  await exec("document.querySelector('[data-action=studio-page]:enabled').click()");
  await until("!studioState().busy && studioState().page.offset === 50");
  const section = async name => {
    await exec(`document.querySelector('[data-section="${name}"]').click()`);
    await until("!studioState().busy");
  };
  await section('Columns');
  assert.equal(await exec("document.querySelectorAll('.column-index button').length"), 14);
  await section('Quality');
  await exec("document.querySelector('[data-filter=outliers]').click()");
  await until("!studioState().busy && studioState().filter.filter === 'outliers'");
  await section('Correlations');
  assert.equal(await exec("document.querySelectorAll('.heat tbody tr').length"), 14);
  await section('Transform');
  await exec("$('studio-transform').requestSubmit()");
  await until("!studioState().busy && studioState().preview");
  await section('SQL');
  await exec("$('studio-sql').value = 'select * exclude (ash) from data'; $('studio-sql').dispatchEvent(new Event('input',{bubbles:true})); $('studio-transform').requestSubmit()");
  await until("!studioState().busy && studioState().preview");
  await exec("$('studio-sql').dispatchEvent(new Event('input',{bubbles:true}))");
  assert.equal(await exec("!!document.querySelector('[data-action=studio-save]')"), false);
  await exec("$('studio-transform').requestSubmit()");
  await until("!studioState().busy && studioState().preview");
  await exec("document.querySelector('[data-action=studio-save]').click()");
  await until("!studioState().busy && studioState().meta.version === 2");
  await section('Versions');
  await exec("actions.overview()");
  await exec("main.querySelector('.xp details').open = true; refreshRuns()");
  assert.ok(await exec("main.querySelector('.xp details').open"));
  await exec("openStudioVersion(studioState().library.find(m => m.version === 2).id)");
  await until("!studioState().busy && studioState().meta.version === 2");
  await section('Versions');
  assert.equal(await exec("document.querySelectorAll('.version-entry').length"), 2);
  await exec("document.querySelector('[data-action=studio-train]').click()");
  await until("document.querySelector('[data-action=review]:enabled')");
  await exec("main.querySelector('.setup-progress button').click()");
  assert.equal(await exec("$('saved-dataset').elements.version.options.length"), 2);
  await exec("$('saved-dataset').requestSubmit()");
  assert.equal(await exec('state.form.step'), 1);
  await input('[data-field=holdout]', '55');
  assert.ok(await exec("main.querySelector('[data-action=review]').disabled"));
  await input('[data-field=holdout]', '20');
  await exec(`(() => {const select = document.querySelector('[data-field=task]'); select.value='cluster'; select.dispatchEvent(new Event('change',{bubbles:true}));})()`);
  await exec("$('analysis-form').requestSubmit()");
  await until("!state.form.busy");
  assert.equal(await exec("state.form.error"),null);
  assert.ok(await exec("document.querySelector('.analysis-result tbody tr')"));
  assert.ok(await exec("document.querySelectorAll('.cluster-sizes i').length>=2"));
  await exec(`(() => {const select = document.querySelector('[data-field=task]'); select.value='supervised'; select.dispatchEvent(new Event('change',{bubbles:true}));})()`);
  await exec("document.querySelector('[data-action=review]').click()");
  await until("document.querySelector('[data-action=start]:enabled')");
  await input('[data-field=maxExperiments]', '2.5');
  assert.ok(await exec("main.querySelector('[data-action=start]').disabled"));
  await input('[data-field=maxExperiments]', '2');
  assert.ok(await exec("main.querySelector('[data-action=start]:enabled')"));
  assert.deepEqual(await exec("[...$('project-nav').children].map(b => b.dataset.view)"), ['studio', 'runs', 'lab', 'production', 'code']);
  // Features is a step of the setup, and the steps lead back out of it.
  const step = "main.querySelector('.setup-progress [aria-current=step]').textContent.trim()";
  await exec("main.querySelector('.setup-progress [data-step=features]').click()");
  assert.deepEqual(await exec(`[state.view, main.querySelector('h1').textContent, ${step}, $('new-run').getAttribute('aria-current')]`), ['features', 'New run', '+Features optional', 'page']);
  await exec("main.querySelector('.setup-progress [data-step=\"1\"]').click()");
  await until("state.view === 'new' && state.form.step === 1");
  assert.equal(await exec(step), '2Target');
  await exec("actions.features()");
  await exec(`$('fe-step').elements.name.value='interaction';
    $('fe-step').requestSubmit();`);
  await exec("actions['fe-preview']()");
  assert.equal(await exec("featureDraft().error"), '');
  assert.equal(await exec("featureDraft().preview.columns[0]"), 'interaction');
  await exec("actions['fe-apply']()");
  assert.equal(await exec("state.form.features.steps[0].name"), 'interaction');
  await exec("closeTab('features')");
  await exec("main.querySelector('.setup-actions [data-action=setup-step]').click()");
  await exec("main.querySelector('[data-action=review]').click()");
  assert.ok(await exec("state.form.step===2 && !state.form.busy && state.form.features"));
  await exec("main.querySelector('.dataset-selected [data-step]').click()");
  assert.equal(await exec(`setData(${JSON.stringify(path.join(root,'missing.csv'))})`), false);
  assert.match(await exec("main.querySelector('[role=alert]').textContent"), /setup is unchanged/);
  assert.ok(await exec("state.form.review && state.form.features"));
  await exec("main.querySelector('.setup-progress li:last-child button').click()");
  assert.equal(await exec("main.querySelector('[data-field=maxExperiments]').value"),'2');
  await exec("actions.overview(); document.querySelector('[data-task=supervised]').click()");
  assert.equal(await exec("state.form.features.steps[0].name"), 'interaction');
  assert.match(await exec('state.form.data'), /Wine-v2.parquet$/);
  assert.equal(await exec("state.form.columns.includes('ash')"), false);
  await exec("document.querySelector('[data-action=start]').click()");
  await until("state.live?.running");
  await exec('actions.overview()');
  assert.equal(await exec('chatInput.value'), 'draft for overview');
  await until("!state.live && main.querySelector('.workflow')");
  // What waits for a decision about a run stays with the thread that started it, and that thread comes first in the sidebar.
  await until("$('thread-needs').textContent");
  assert.match(await exec("$('thread-needs').textContent"), /Wine-v2\.parquet/);
  assert.match(await exec("(list => list.querySelector('h3').textContent + ' · ' + list.querySelector('[data-id=main]').textContent.trim())($('thread-list'))"), /^Needs you · Main(Register\?|Score dropped)/);
  assert.equal(await exec("$('needs-badge').textContent + main.querySelector('.needs').textContent"), '');
  // An error of 9 on held-out rows is a drop from 5, and no news against 8.5.
  assert.deepEqual(await exec(`(() => {
    const run = projectRuns()[0], keep = { ...run };
    Object.assign(run, { metric: 'neg_root_mean_squared_error', holdout: { score: 9, rows: 50, interval: [8, 10] } });
    const titles = [5, 8.5].map(score => { run.winner = { ...keep.winner, score, score_std: 1 }; return needs()[0].title.match(/did worse|is ready/)[0]; });
    Object.assign(run, keep);
    return titles;
  })()`), ['did worse', 'is ready']);
  await exec("openThread('main')");
  await until("document.body.dataset.layout === 'thread' && $('thread-needs').checkVisibility() && !main.checkVisibility()");
  await exec("$('thread-needs').querySelector('[data-action=dismiss-need]').click()");
  assert.equal(await exec("$('thread-needs').textContent + $('thread-list').querySelector('h3').textContent"), 'Recent');
  await exec("actions.overview()");
  assert.match(await exec("$('run-notice').textContent"), /Run finished/);
  assert.match(await exec('threadContext()'), /Identify the cultivar[\s\S]*Wine-v2/);
  await exec(`document.dispatchEvent(new KeyboardEvent('keydown',{ctrlKey:true,key:'k'}));
    $('command').value='wine fake'; $('command').dispatchEvent(new Event('input'));
    $('command').dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));`);
  await until("state.view === 'run' && state.run.winnerId");
  await until("chat.items.some(item => item.text === 'Setup question')");
  assert.equal(await exec("chat.items.some(item => item.text === 'Project question')"), true);
  assert.equal(await exec("document.querySelectorAll('#tabs [data-key^=\"run:\"][data-action=tab]').length"), 1);
  assert.equal(await exec("document.querySelectorAll('#tabs :is([data-key=studio], [data-key=project])').length"), 0);
  // Its tab names data, target and time. The Runs page lists it under its table, with the thread that started it.
  assert.match(await exec("document.querySelector('.tab[aria-current] button').innerText"), /Wine-v2\.parquet\s+\S+\s+\S.*\s+\d/);
  const runRow = "document.querySelector(`#runs [data-dir=\"${seen.dir}\"]`)";
  await exec("window.seen = { dir: state.run.dir, title: main.querySelector('h1').textContent }; openTool('runs')");
  await until(runRow);
  assert.deepEqual(await exec(`(row => [seen.title.startsWith(row.querySelector('.t').textContent), row.querySelector('.k').textContent,
    row.closest('#runs > li').querySelector('.project span').textContent, $('run-count').textContent])(${runRow})`), [true, 'Main', 'Wine-v2.parquet', '1 run']);
  await exec("$('run-search').value = 'no such run'; $('run-search').dispatchEvent(new Event('input', { bubbles: true }))");
  assert.match(await exec("$('runs').textContent + $('run-count').textContent"), /No matching runs.*0 runs/);
  await exec("$('run-search').value = ''; $('run-search').dispatchEvent(new Event('input', { bubbles: true })); resumeTab(runKey(seen.dir))");
  await until("state.view === 'run' && state.run.dir === seen.dir");
  // Tabs that do not fit are listed in a menu.
  assert.ok(await exec("$('all-tabs').hidden"));
  await exec("$('tabs').style.maxWidth = '90px'; revealCurrentTab(); $('all-tabs').click()");
  assert.equal(await exec("$('tab-menu').querySelectorAll('[data-action=tab]').length"), await exec('openWork().length'));
  await exec("$('tab-menu').querySelector('[data-action=tab]').click()");
  assert.equal(await exec("$('tab-menu').matches(':popover-open')"), false);
  await exec("$('tabs').style.maxWidth = ''; revealCurrentTab()");
  assert.ok(await exec("$('all-tabs').hidden"));
  await exec("document.querySelector('[popovertarget=run-menu]').click()");
  assert.ok(await exec("$('run-menu').matches(':popover-open') && $('schedule') !== null"));
  await exec("$('run-menu').hidePopover()");
  await exec("document.querySelector('[data-action=evaluation]').click()");
  await until("!state.run.evaluation.busy");
  assert.equal(await exec("state.run.evaluation.error"), "");
  assert.equal(await exec("document.querySelectorAll('.ev-matrix tbody tr').length"), 3);
  await exec("const compare = document.querySelector('[data-eval=compare]'); compare.selectedIndex=1; compare.dispatchEvent(new Event('change',{bubbles:true}))");
  await until("!state.run.evaluation.busy");
  assert.ok(await exec("state.run.evaluation.result.alternative"));
  await exec("Array.from(document.querySelectorAll('[data-action=ev-cell]:enabled')).find(b => b.dataset.i !== b.dataset.j).click()");
  await until("!state.run.evaluation.busy");
  await exec("document.querySelector('[data-action=ev-row]').click()");
  await until("!state.run.evaluation.busy");
  assert.equal(await exec("state.run.evaluation.error"), "");
  assert.ok(await exec("state.run.evaluation.original.actual !== state.run.evaluation.original.pred"));
  // The row is scored as it opens, and again while an input moves. The input itself is never replaced.
  assert.ok(await exec("state.run.evaluation.what.output > 0 && main.querySelector('.what-big').textContent.endsWith('%')"));
  await exec("window.scored = state.run.evaluation.what; window.feature = document.querySelector('[data-slide]'); feature.value = feature.max; feature.dispatchEvent(new Event('input',{bubbles:true}))");
  await until("!state.run.evaluation.busy && state.run.evaluation.what !== scored");
  assert.ok(await exec("feature.isConnected && main.querySelector('[data-feature]').value === feature.value && !!main.querySelector('#what-now .ev-why i')"));
  await exec("feature = main.querySelector('[data-feature]'); feature.value = '14'; feature.dispatchEvent(new Event('input',{bubbles:true})); $('ev-predict').requestSubmit()");
  await until("!state.run.evaluation.busy");
  assert.equal(await exec("state.run.evaluation.error"), "");
  // Leaving right after a change must not score a run that is no longer open.
  await exec("feature.dispatchEvent(new Event('input',{bubbles:true})); actions.overview(); new Promise(done => setTimeout(done,150))");
  await exec("document.querySelector('[data-action=tab][data-key^=run]').click()");
  assert.equal(await exec("main.querySelector('[data-feature]').value"), '14');
  await exec("actions['run-results']()");
  const parentDir = await exec('state.run.dir');
  await exec("actions.experiments()");
  await until("document.querySelector('#xp-form')");
  assert.equal(await exec("xpRun().studio.history.length"),2);
  await exec("actions['xp-duplicate']()");
  await exec("actions.overview()");
  await exec("document.querySelector('#project-nav [data-view=lab]').click()");
  assert.ok(await exec("$('xp-form') && xpRun().studio.index === 1"));
  async function setOption(name, value) {
    await exec(`(() => { const el=document.querySelector('[data-xp="${name}"]'); el.value=${JSON.stringify(value)}; el.dispatchEvent(new Event('input',{bubbles:true})); })()`);
  }
  assert.ok(await exec("document.querySelector('[data-xp=model] option[value=xgboost]')"));
  await setOption('model','ridge');
  await setOption('balance','weighted');
  await setOption('hp.alpha','2');
  await setOption('tags','candidate');
  await setOption('workers','2');
  await setOption('size_mb','0.000001');
  await exec("actions['xp-pin'](); openTab('run:" + parentDir + "').then(() => actions.experiments())");
  await until("document.querySelector('#xp-form')");
  assert.equal(await exec("xpRun().studio.queue.candidates[0].plan.hyperparams.alpha"),2);
  await exec("actions['xp-duplicate']()");
  await setOption('hp.alpha','3');
  // Design a network beside them: the drawing, the plan and the queue entry stay in step.
  // The results page leads here, and a second press reopens the same network.
  for (let i = 0; i < 2; i++) {
    await exec("openTab('run:" + parentDir + "').then(() => document.querySelector('.verdict [data-action=design-network]').click())");
    await until("document.querySelector('network-editor')");
    assert.ok(await exec("(r => r.top >= 0 && r.top < innerHeight - 100)(document.querySelector('network-editor').getBoundingClientRect())"), 'the drawing is on screen');
  }
  assert.equal(await exec("xpRun().studio.queue.candidates.filter(c => c.plan.network).length"), 1);
  const net = () => exec("xpRun().studio.queue.candidates.at(-1).plan.network");
  const press = what => exec(`document.querySelector('network-editor [data-net${what}]').click()`);
  const units = async () => (await net()).layers.map(l => l.units);
  assert.deepEqual(await units(), [64,32]);
  assert.ok(await exec("!document.querySelector('[data-xp=scale]')"), 'a network scales its own inputs');
  await press('=add][data-i="2"');
  assert.deepEqual(await units(), [64,32,32]);
  await exec("(el => { el.focus(); el.value = 12; el.dispatchEvent(new Event('input',{bubbles:true})); })(document.querySelector('network-editor [type=range]'))");
  assert.deepEqual(await units(), [64,32,12]);
  assert.equal(await exec("document.querySelector('network-editor [type=number]').value"), '12');
  await press('=left');
  assert.deepEqual(await units(), [64,12,32]);
  assert.equal(await exec("document.activeElement.dataset.net"), 'left', 'the keyboard keeps its place');
  await exec(`(() => {
    const [from, , to] = document.querySelectorAll('.net-layer'), dataTransfer = new DataTransfer();
    for (const [el, type] of [[from,'dragstart'],[to,'dragover'],[to,'drop'],[from,'dragend']]) el.dispatchEvent(new DragEvent(type,{bubbles:true,cancelable:true,dataTransfer}));
  })()`);
  assert.deepEqual(await units(), [12,32,64]);
  for (const kept of [[12,32],[12]]) { await press('=remove'); assert.deepEqual(await units(), kept); }
  assert.ok(await exec("document.querySelector('[data-net=remove]').disabled"), 'one layer has to stay');
  await exec("(el => { el.focus(); el.value = 9999; for (const type of ['input','change']) el.dispatchEvent(new Event(type,{bubbles:true})); })(document.querySelector('network-editor [type=number]'))");
  assert.deepEqual(await units(), [512]);
  await press('=preset][data-i="Deep"');
  for (let i = 0; i < 4; i++) await press('=add][data-i="1"');
  assert.ok(await exec("[...document.querySelectorAll('[data-net=add]')].every(b => b.disabled)"), 'eight layers is the most');
  // The assistant covers part of the page in a window this narrow, so look beneath it.
  assert.equal(await exec(`[...document.querySelectorAll('.net-layer')].filter(card => {
    card.scrollIntoView({block:'center',inline:'center',behavior:'instant'});
    const r = card.getBoundingClientRect();
    return [r.left + 6, r.right - 6].some(x => document.elementsFromPoint(x, r.top + 30).find(el => el.closest('network-editor'))?.closest('.net-layer') !== card);
  }).length`), 0, 'every card can be clicked up to its edges');
  await press('=preset][data-i="Balanced"');
  await exec("(el => { el.value = 'tanh'; el.dispatchEvent(new Event('change',{bubbles:true})); })(document.querySelector('[data-set=activation]'))");
  assert.match(await exec("document.querySelector('.xp-entry[aria-pressed=true]').textContent"), /Neural network\s*64-32 tanh/);
  assert.match(await exec("document.querySelector('network-editor output').textContent"), /≈ [\d,.]+ weights/);

  // PyTorch adds settings to each layer. Without it the queue waits and says where to get it; going back drops them.
  const change = (what, value) => exec(`(el => { el.${typeof value === 'boolean' ? 'checked' : 'value'} = ${JSON.stringify(value)}; el.dispatchEvent(new Event('change',{bubbles:true})); })(document.querySelector('network-editor [data-${what}]'))`);
  const layers = [{ units:64, dropout:.1, batch_norm:true }, { units:32, activation:'gelu' }];
  const torch = await exec("api.engine('state','pytorch')");
  async function deepen() {
    await change('set=engine', 'pytorch');
    await change('layer=dropout', '10');
    await change('layer=batch_norm', true);
    await press('=select][data-i="1"');
    await change('layer=activation', 'gelu');
  }
  assert.ok(await exec("!document.querySelector('[data-layer]')"), 'the built-in engine has one setting per layer');
  await exec("showEngine('pytorch', { version:'', busy:false, line:'', error:'' })");
  await deepen();
  assert.deepEqual(await net(), { layers, activation:'tanh', early_stopping:false, engine:'pytorch' });
  assert.match(await exec("document.querySelector('.xp-entry[aria-pressed=true]').textContent"), /64-32 tanh\/gelu dropout batch norm PyTorch/);
  assert.match(await exec("document.querySelector('network-editor .note').textContent"), /not installed/);
  await exec("$('xp-form').requestSubmit()");
  assert.match(await exec("document.querySelector('.xp .error').textContent"), /needs PyTorch/);
  assert.ok(!(await exec("state.live")));
  await exec("document.querySelector('network-editor .note button').click()");
  await until("state.view === 'settings' && document.querySelector('[data-kind=pytorch] button').checkVisibility()");
  assert.equal(await exec("document.querySelector('[data-kind=pytorch] button').textContent"), 'Install');
  await exec("showEngine('pytorch', { version:'2.16.0', busy:false, line:'', error:'' })");
  assert.match(await exec("document.querySelector('[data-kind=pytorch]').textContent"), /PyTorch 2\.16\.0[\s\S]*Remove/);
  if (process.env.MLAGENT_TEST_SHOTS) fs.writeFileSync(path.join(process.env.MLAGENT_TEST_SHOTS, 'engines.png'), (await win.webContents.capturePage()).toPNG());
  await exec("document.querySelector('[data-action=settings-back]').click()");
  await until("document.querySelector('network-editor')");
  assert.ok(await exec("!document.querySelector('network-editor .note')"));
  await change('set=engine', 'sklearn');
  assert.deepEqual(await net(), { layers:[{ units:64 }, { units:32 }], activation:'tanh', early_stopping:false });
  // Where PyTorch is installed, the run below trains with it.
  await exec(`showEngine('pytorch', ${JSON.stringify(torch)})`);
  if (torch.version) { await press('=select][data-i="0"'); await deepen(); }
  if (process.env.MLAGENT_TEST_SHOTS) {
    await exec("document.querySelector('network-editor').scrollIntoView({block:'center'})");
    for (const theme of ['dark','light']) {
      await exec(`document.documentElement.dataset.theme='${theme}'; new Promise(done => setTimeout(done,300))`);
      fs.writeFileSync(path.join(process.env.MLAGENT_TEST_SHOTS, 'network-' + theme + '.png'), (await win.webContents.capturePage()).toPNG());
    }
  }
  // The queue trains in the run it starts from. The winner it began with is there already, so three models are new.
  const before = await exec("({ winner: xpRun().winnerId, holdout: xpRun().holdout })");
  await exec("$('xp-form').requestSubmit()");
  await until("state.live?.running");
  await until("state.live?.profile || state.live?.error");
  await exec("actions['xp-pause']()");
  await until("!state.live || state.live.error");
  assert.equal(await exec('state.run.dir'), parentDir);
  assert.ok(await exec("state.run.round.paused"));
  assert.match(await exec("main.textContent"), /Paused while trying more models[\s\S]*unchanged/);
  assert.deepEqual(await exec("({ winner: state.run.winnerId, holdout: state.run.holdout })"), before);
  await exec("actions.resume()");
  assert.ok(await exec("state.live?.running"));
  await until("!state.live || state.live.error");
  assert.equal(await exec("state.live?.error || ''"),'');
  assert.equal(await exec("state.run.savedStatus"),"completed");
  assert.equal(await exec('state.run.dir'), parentDir);
  assert.equal(await exec("state.run.experiments.length"),5);
  assert.deepEqual(await exec("state.run.rounds.map(r => [r.planner, r.from])"), [['fake', 0], ['manual', 2]]);
  assert.equal(await exec("rowOf(state.run).round"), false);
  assert.deepEqual(await exec("(e => [e.status, e.plan.network.activation, e.plan.network.layers, e.engine?.torch || ''])(state.run.experiments[4])"),
    ['ok', 'tanh', torch.version ? layers : [{ units:64 }, { units:32 }], torch.version]);
  assert.equal(await exec('state.run.config.features.steps[0].name'), 'interaction');
  assert.match(await exec("state.run.selection"),/No candidate/);
  assert.equal(await exec('state.run.experiments[2].tags'),'candidate');
  assert.equal(await exec('state.run.experiments[2].plan.balance'),'weighted');
  await exec("actions.experiments()");
  await until("document.querySelector('#xp-form')");
  await until("xpRun().studio.history.length === 5");
  assert.equal(await exec("xpRun().dir"), parentDir);
  assert.deepEqual(await exec("xpRun().studio.queue.candidates.map(c => c.source)"), [parentDir + ' #' + await exec("xpRun().winnerId")], 'the next queue starts from the winner');
  await exec("document.querySelectorAll('[data-action=xp-compare]')[3].click()");
  assert.ok(await exec("document.querySelector('#xp-history .folds') !== null"));
  // A queue with nothing new changes nothing and says why.
  await exec("$('xp-form').requestSubmit()");
  await until("state.live?.running");
  await until("!state.live");
  assert.match(await exec("main.querySelector('[role=alert]').textContent"), /already in this run/);
  assert.equal(await exec("state.run.experiments.length"),5);
  // Try more models continues the search with a planner. What the queue has not trained stays in it.
  await exec("actions.experiments()");
  await until("$('xp-form')");
  await exec("actions['xp-add']()");
  await setOption('hp.learning_rate','0.3');
  await exec("openTab('run:" + parentDir + "')");
  await until("main.querySelector('[data-action=more-models]')");
  await exec("main.querySelector('[data-action=more-models]').click()");
  await until("!$('extend-form').querySelector('.btn.primary').disabled");
  await exec("Object.assign($('extend-form').elements.planner, {value:'fake'}); $('extend-form').elements.maxExperiments.value = 1; $('extend-form').requestSubmit()");
  await until("state.live?.running && !$('extend').open");
  await until("!state.live || state.live.error");
  assert.equal(await exec("[state.run.dir, state.run.error, state.run.experiments.length, state.run.rounds.length].join()"), parentDir + ',,6,3');
  assert.match(await exec("main.querySelector('h1').textContent"), /, best of 6$/);
  await exec("openTool('runs')");
  assert.match(await exec(`document.querySelector('#runs [data-dir="${parentDir}"] .s').textContent`), /^best of 6 · /);
  await exec(`resumeTab(runKey('${parentDir}'))`);
  // Other library versions move scores, so the queue gets a run of its own instead.
  const drift = dir => {
    const file = path.join(root, 'runs', dir, 'recipe.json'), recipe = JSON.parse(fs.readFileSync(file, 'utf8'));
    recipe.environment['scikit-learn'] = '0.1';
    fs.writeFileSync(file, JSON.stringify(recipe));
  };
  drift(parentDir);
  await exec("main.querySelector('[data-action=more-models]').click()");
  await until("/scikit-learn/.test($('extend-form').querySelector('.error').textContent)");
  assert.ok(await exec("$('extend-form').querySelector('.btn.primary').disabled"));
  await exec("$('extend').close(); actions.experiments()");
  await until("xpRun()?.experiments.length === 6 && $('xp-form')");
  assert.deepEqual(await exec("[xpRun().studio.queue.candidates.length, xpRun().studio.queue.candidates[0].source, xpRun().studio.queue.candidates[1].plan.hyperparams.learning_rate]"),
    [2, parentDir + ' #' + await exec("xpRun().winnerId"), .3]);
  await exec("$('xp-form').requestSubmit()");
  await until("state.live?.running");
  assert.match(await exec("state.live.status"), /new run, because .*scikit-learn/);
  await until("!state.live || state.live.error");
  assert.equal(await exec('state.run.config.parent_run'),parentDir);
  assert.equal(await exec("state.run.experiments.length"),2);
  await until("document.querySelector('#fe-compare')");
  await exec("$('fe-compare').selectedIndex=1; $('fe-compare').dispatchEvent(new Event('change',{bubbles:true}))");
  await until("document.querySelector('#fe-comparison tbody tr')");
  const childDir = await exec('state.run.dir');
  drift(childDir);
  await exec("actions.experiments()");
  await until("xpRun()?.dir === '" + childDir + "' && $('xp-form')");
  assert.equal(await exec("xpRun().studio.queue.candidates.length"), 1, 'a new run starts from its winner');
  // The parent keeps its own queue, and choosing it here is choosing it everywhere.
  const choose = dir => exec(`(s => { s.value = '${dir}'; s.dispatchEvent(new Event('change',{bubbles:true})); })($('lab-reference'))`);
  await choose(parentDir);
  await until("xpRun()?.dir === '" + parentDir + "' && $('xp-form')");
  assert.deepEqual(await exec("[xpRun().studio.queue.candidates.length, researchFocus().run]"), [2, parentDir]);
  await choose(childDir);
  await until("xpRun()?.dir === '" + childDir + "' && $('xp-form')");
  await exec("actions['open-run']({dataset:{dir:'" + childDir + "'}})");
  await until("state.view === 'run'");
  await exec("chatInput.value='Improve validation accuracy'; chatInput.dispatchEvent(new Event('input'))");
  assert.equal(await exec("$('chat-goal').hidden"),false);
  await exec("$('chat-goal').click()");
  await until("$('lab-plan')");
  assert.equal(await exec("$('lab-plan').elements.objective.value"),'Improve validation accuracy');
  await exec("chatInput.value=''");
  await exec("$('lab-plan').elements.limit.value='2'; $('lab-plan').requestSubmit()");
  await until("!labState().busy");
  assert.equal(await exec("labState().error"),'');
  assert.equal(await exec("labPending().plans.length"),2);
  assert.match(await exec("document.querySelector('.xp-list').textContent"), /Pinned baseline[\s\S]*Suggested #2[\s\S]*Suggested #3/);
  const planReload = loaded();
  win.reload();
  await planReload;
  await until("document.querySelector('#lab-reason') && xpRun()");
  assert.equal(await exec("xpRun().studio.queue.candidates.length"), 3, 'suggestions join the queue once');
  assert.equal(await exec("labState().saved.memory.constraints"),'Only pre-harvest signals');
  await exec("actions['lab-reject']()");
  await until("!labState().busy");
  assert.equal(await exec("labState().saved.history[0].decision"),'reject');
  assert.equal(await exec("xpRun().studio.queue.candidates.length"), 1, 'dismissed suggestions leave it');
  await exec("$('lab-plan').elements.limit.value='2'; $('lab-plan').requestSubmit()");
  await until("!labState().busy");
  assert.equal(await exec("labState().error"),'');
  await exec("actions.overview()");
  assert.match(await exec("$('thread-list').querySelector('[aria-current], [data-id=\"' + researchId() + '\"]').textContent"), /Plan ready/);
  await exec("actions['thread-centre']()");
  await until("document.querySelector('#chat-log [data-action=lab-plan-open]')?.checkVisibility()");
  await exec("document.querySelector('#chat-log [data-action=lab-plan-open]').click()");
  await until("state.view === 'lab' && document.querySelector('.xp-suggest [data-action=lab-reject]')");
  // Drop one suggestion, change the mind, drop it again; then edit the other and train both it and the baseline.
  await exec("actions['xp-edit']({dataset:{index:1}}); actions['xp-remove']()");
  assert.match(await exec("document.querySelector('.xp-suggest').textContent"), /1 in the queue/);
  await exec("actions['lab-restore']()");
  assert.equal(await exec("xpRun().studio.queue.candidates.length"), 3);
  await exec("actions['xp-edit']({dataset:{index:2}}); actions['xp-remove'](); actions['xp-edit']({dataset:{index:1}})");
  await setOption('notes', 'edited');
  await setOption('workers', '1');   // a branch keeps its parent's run settings until they are changed
  await setOption('size_mb', '');
  await setOption('score_target', '0.01');
  if (process.env.MLAGENT_TEST_SHOTS) {
    await exec("showChat(false); main.scrollTop = 0; new Promise(done => setTimeout(done,300))");
    fs.writeFileSync(path.join(process.env.MLAGENT_TEST_SHOTS, 'suggested.png'), (await win.webContents.capturePage()).toPNG());
    await exec("document.querySelector('.xp-layout').scrollIntoView(); new Promise(done => setTimeout(done,300))");
    fs.writeFileSync(path.join(process.env.MLAGENT_TEST_SHOTS, 'queue.png'), (await win.webContents.capturePage()).toPNG());
  }
  await exec("$('xp-form').requestSubmit()");
  await until("state.live?.running || labState().error");
  assert.equal(await exec("labState().error"),'');
  await until("!state.live || state.live.error");
  assert.equal(await exec("state.live?.error || ''"),'');
  assert.equal(await exec("state.run.stopReason"),'goal_reached');
  assert.equal(await exec("state.run.queue.candidates.length"),2);
  assert.equal(await exec("state.run.experiments.length"),1);
  assert.equal(await exec("state.run.queue.candidates[1].notes"),'edited');
  assert.deepEqual(await exec("(h => [h.decision, h.selected.length, h.score_target, h.run === state.run.dir])(labState().saved.history[0])"), ['approve', 1, .01, true]);
  const reload = loaded();
  win.reload();
  await reload;
  await until("document.querySelector('.verdict')");
  assert.equal(await exec("project.name"), 'Wine study');
  assert.equal(await exec("featureSets().length"), 1);
  await exec("actions['move-run'](); $('move-form').requestSubmit()");
  await until("project.id === 'local' && state.view === 'run'");
  assert.doesNotMatch(await exec('threadContext()'), /Identify the cultivar|Only pre-harvest/);
  assert.equal(await exec('labState().saved.history.length'),0);
  await exec("document.querySelector('[data-action=close-tab]').click()");
  assert.equal(await exec('state.view'), 'project');
  // Cut-off by cost, run names, stars and the Trash, on a two-class run.
  await training;
  fs.renameSync(binary, path.join(root, 'runs', 'binary'));
  await exec("refreshRuns()");
  await exec("actions['open-run']({dataset:{dir:'binary'}})");
  await until("state.view === 'run' && document.querySelector('.verdict')");
  assert.deepEqual(await exec("[...main.querySelectorAll('nav[aria-label=Run] button')].map(b => b.textContent.trim().split(' ')[0])"), ['Results','Diagnose','Try','Reproduce','Experiments','Code']);
  await exec("actions.evaluation()");
  await until("state.run.evaluation.result && !state.run.evaluation.busy");
  // A ? opens the longer story of the line it stands beside.
  await exec("main.querySelector('.cutoff .why').click()");
  assert.match(await exec("$('hint').matches(':popover-open') ? $('hint').innerText : 'closed'"), /chosen on validation rows/);
  await exec("$('hint').hidePopover()");
  await exec(`for (const [key,value] of [['miss','50'],['alarm','1']]) {
    const el = main.querySelector('[data-cost='+key+']'); el.focus(); el.value = value;
    el.dispatchEvent(new Event('input',{bubbles:true})); el.dispatchEvent(new Event('change',{bubbles:true})); }`);
  await until("!state.run.evaluation.busy && state.run.evaluation.query.threshold != null");
  assert.ok(await exec(`(() => { const d = state.run.evaluation, at = d.query.threshold;
    const cost = t => { const [,,alarms,missed] = d.result.cutoffs[Math.round(t*100)]; return 50*missed + alarms; };
    return at < .5 && d.result.cutoffs.every(([t]) => cost(t) >= cost(at)); })()`));
  // Moves made while an answer is in flight must end on the last one, with matching counts.
  await exec(`for (const v of [.2,.6,.9]) { const el = main.querySelector('[data-eval=threshold]'); el.value = v;
    el.dispatchEvent(new Event('input',{bubbles:true})); el.dispatchEvent(new Event('change',{bubbles:true})); }`);
  await until("!state.run.evaluation.busy && document.querySelector('[data-action=ev-register]')");
  assert.ok(await exec(`(() => { const d = state.run.evaluation, [,,alarms,missed] = d.result.cutoffs[90];
    return d.query.threshold === .9 && d.result.matrix[0][1] === alarms && d.result.matrix[1][0] === missed; })()`));
  // The chosen cut-off outlives the page, so registering the run from anywhere takes it along.
  assert.equal(await exec("prodCutoff('binary')?.threshold"), .9);
  // The strip that drags the window must not take the clicks of the buttons in it.
  assert.deepEqual(await exec(`[...document.querySelectorAll('.brand button, .assistant-title button, .workspace-bar button')].filter(b => {
    const r = b.getBoundingClientRect(), hit = document.elementFromPoint(r.x+r.width/2, r.y+r.height/2);
    return b.checkVisibility({visibilityProperty:true}) && r.width && r.x >= 0 && r.right <= innerWidth && !b.contains(hit); }).map(b => b.id || b.title || b.className)`), []);
  await exec("actions['run-results'](); actions['rename-run'](); $('rename-form').elements.name.value='Tumour check'; $('rename-form').requestSubmit()");
  await until("!$('rename').open && rowOf(state.run).name === 'Tumour check'");
  await exec("actions['star-run']()");
  await until("rowOf(state.run).star");
  assert.equal(await exec("runName(rowOf(state.run))"), 'Tumour check');
  await exec("window.confirm = () => true; 0");
  await exec("actions['trash-run']()");
  assert.equal(await exec('state.view'), 'project');
  assert.equal(await exec("state.runs.some(r => r.dir === 'binary')"), false);
  assert.ok(fs.existsSync(path.join(trash, 'binary', 'run.json')));
  await exec("actions.studio()");
  await until("state.view === 'studio' && !studioState().busy");
  assert.equal(await exec("studioState().library.length"), 0);
  await exec("switchProject(projects.find(p => p.name === 'Wine study'))");
  await until("chat.items.some(item => item.text === 'Project question')");
  assert.equal(await exec("projectRuns().length"), 2);
  await exec("actions.studio()");
  await until("state.view === 'studio' && !studioState().busy");
  assert.equal(await exec("studioState().library.length"), 2);
  await exec("actions['thread-branch'](); $('thread-form').elements.title.value='Alternate'; $('thread-form').requestSubmit()");
  await until("researchId()!=='main' && chat.items.some(i=>i.text==='Project question')");
  assert.ok(await exec("chat.items.some(i=>i.kind==='artifact' && i.type==='features')"));
  await exec("actions['thread-create'](); $('thread-form').elements.title.value='Blank'; $('thread-form').requestSubmit()");
  await until("currentResearch().name==='Blank' && chat.items.length===0");
  assert.equal(await exec("referenceRun()"),undefined);
  assert.equal(await exec("$('thread-list').querySelectorAll('[data-id]').length"), 3);
  assert.equal(await exec("document.body.dataset.layout"), 'thread');
  assert.equal(await exec("$('thread-list').querySelector('[aria-current] span').textContent"),'Blank');
  await exec("document.querySelector('[data-action=thread-open][data-id=main]').click()");
  await until("chat.items.some(i=>i.text==='Setup question')");
  // A run links to any number of threads, from its own page. A link opens the thread and keeps the run on screen.
  await exec("window.wasOn = currentTab(); openTab(runKey(projectRuns()[0].dir))");
  await until("main.querySelector('#run-link')");
  const blank = await exec("project.threads.find(t => t.name === 'Blank').id"), chip = `main.querySelector('.run-threads [data-action=thread-open][data-id="${blank}"]')`;
  assert.equal(await exec(`!!${chip}`), false);
  await exec(`(s => { s.value = '${blank}'; s.dispatchEvent(new Event('change', { bubbles: true })); })($('run-link'))`);
  await until(chip);
  assert.equal(await exec("researchId()"), 'main', 'linking to a thread does not open it');
  assert.match(await exec(`$('thread-list').querySelector('[data-id="${blank}"]').title`), /^Blank · 1 linked run$/);
  // The agent may work in one thread while you read another.
  await exec("chat.working.set(threadKey('main'), { agent: 'claude', draft: '', stopping: false }); renderChat()");
  await exec(`${chip}.click()`);
  await until("currentResearch().name === 'Blank' && state.view === 'run' && chat.items.length === 1");
  assert.match(await exec("$('thread-list').querySelector('[data-id=main]').textContent"), /Working/);
  await exec("chat.working.clear(); renderChat()");
  assert.equal(await exec("$('thread-runs').querySelector('[aria-current]').dataset.dir === state.run.dir"), true);
  await exec(`main.querySelector('[data-action=run-unlink][data-id="${blank}"]').click()`);
  await until(`!${chip} && !chat.items.length && !$('thread-runs').children.length`);
  await exec("changeThread('main')");
  await until("researchId() === 'main' && chat.items.some(i=>i.text==='Setup question')");
  await exec("openTab(wasOn)");
  await until("currentTab() === wasOn");
  assert.equal(await exec("state.view"), 'thread', 'from the sidebar a thread opens in the centre');
  assert.ok(await exec("chat.items.some(i=>i.text==='Setup question')"));
  // Every project on one page. Runs move between them several at a time, and an archived project steps aside.
  await exec("$('all-projects').click()");
  await until("state.view === 'projects' && main.querySelectorAll('.project-card').length === 2");
  assert.equal(await exec("$('all-projects').getAttribute('aria-current') + $('project-count').textContent"), 'page2');
  assert.match(await exec("main.querySelector('.project-card.current').innerText"), /Wine study\s+Current\s+Identify the cultivar[\s\S]*2 runs/);
  assert.match(await exec("chatScope() + threadContext()"), /Project brief[\s\S]*Identify the cultivar[\s\S]*No page is open beside the thread/);
  await exec("main.querySelector('[data-tab=runs]').click()");
  const mine = "main.querySelector('[data-project=\"' + project.id + '\"]')";
  await exec(`${mine}.querySelector('[data-all]').click()`);
  assert.equal(await exec("$('sort-count').textContent"), '2 runs selected');
  await exec(`${mine}.querySelector('[name=run]').click()`);
  assert.ok(await exec(`${mine}.querySelector('[data-all]').indeterminate && !main.querySelector('.sort-bar').hidden`));
  // Typing a filter keeps the page and what is ticked. A new list of runs does too.
  await exec("window.filter = $('sort-filter'); filter.focus(); filter.value = 'no such run'; filter.dispatchEvent(new Event('input',{bubbles:true}))");
  assert.equal(await exec("main.querySelectorAll('.sort-row:not([hidden])').length"), 0);
  assert.equal(await exec("$('sort-count').textContent"), '1 run selected, 1 hidden by the filter');
  await exec("filter.value = 'wine'; filter.dispatchEvent(new Event('input',{bubbles:true})); renderRuns()");
  assert.ok(await exec("filter.isConnected && document.activeElement === filter && sorting.picked.size === 1"));
  const sent = await exec("[...sorting.picked]");
  await exec("$('sort-to').value = 'local'; $('sort-to').dispatchEvent(new Event('change',{bubbles:true})); main.querySelector('[data-action=sort-move]').click()");
  await until("/Moved 1 run to Local workspace/.test($('sort-note').textContent)");
  assert.deepEqual(await exec("[projectRuns().length, projectRuns(home()).length, main.querySelector('.sort-bar').hidden]"), [1, 2, true]);
  const moved = await exec("projectRuns(home()).map(r => r.dir)");
  const index = () => JSON.parse(fs.readFileSync(path.join(root, 'runs/.workspace/projects.json'), 'utf8'));
  assert.deepEqual(moved.map(dir => index().assignments[dir]), ['local', 'local']);
  // Archiving the project on screen puts Local workspace in its place. Only this page still names the archived one.
  await exec("main.querySelector('[data-tab=projects]').click(); main.querySelector('.project-card.current [data-action=archive-project]').click()");
  await until("project.id === 'local' && main.querySelector('.archived-projects')");
  assert.equal(await exec("document.activeElement.dataset.action"), 'restore-project');
  assert.equal(await exec("!main.querySelector('.project-card [data-action=archive-project]')"), true);
  assert.deepEqual(await exec("[state.view, $('project-picker').options.length, main.querySelectorAll('.project-card, .studio-sections').length]"), ['projects', 1, 1]);
  assert.equal(await exec("openPalette(); $('command').value = 'wine study'; searchCommands(); $('palette').close(); matches.length"), 0);
  assert.equal(index().projects.find(p => p.name === 'Wine study').archived, true);
  await exec("main.querySelector('[data-action=restore-project]').click()");
  await until("!main.querySelector('.archived-projects') && $('project-picker').options.length === 2");
  // Delete in a card's editor removes that card's project, whichever project is on screen.
  await exec("actions['create-project'](); $('project-form').elements.name.value = 'Scrap'; $('project-form').requestSubmit()");
  await until("project.name === 'Scrap' && main.querySelectorAll('.project-card').length === 3");
  await exec("window.scrap = project.id; switchProject(home(), 'projects')");
  await until("project.id === 'local' && state.view === 'projects'");
  await exec("main.querySelector(`.project-card [data-action=edit-project][data-id='${scrap}']`).click(); $('delete-project').click()");
  await until("!$('editor').open && main.querySelectorAll('.project-card').length === 2");
  assert.deepEqual(await exec("[project.id, state.view, projects.some(p => p.id === scrap)]"), ['local', 'projects', false]);
  assert.ok(!index().projects.some(p => p.name === 'Scrap'));
  await exec("main.querySelector('.project-card:not(.current) [data-action=open-project]').click()");
  await until("project.name === 'Wine study' && state.view === 'project'");
  // The run goes back, because the steps below count what this project holds.
  await exec(`api.moveRun(${JSON.stringify(sent)}, project.id).then(refreshRuns)`);
  await until("projectRuns().length === 2");
  assert.deepEqual(errors, []);
  // A second run waits its turn and can be taken out of the queue.
  const prepare = async () => {
    await exec("openTab('project').then(() => actions.sample({dataset:{sample:'breast_cancer'}}))");
    await until("document.querySelector('[data-action=review]:enabled')");
    await exec("document.querySelector('[data-action=review]').click()");
    await until("document.querySelector('[data-action=start]:enabled')");
  };
  await prepare();
  // Of two classes the second is caught, until the run is asked for the first.
  assert.deepEqual(await exec("[main.querySelector('[data-field=positive]').value, state.form.positive]"), ['1', '']);
  await exec(`(() => {const select=document.querySelector('[data-field=positive]');select.value='0';select.dispatchEvent(new Event('change',{bubbles:true}));})()`);
  assert.match(await exec('threadContext()'), /to catch 0/);
  await exec("document.querySelector('[data-action=start]').click()");
  await until("state.live?.running");
  assert.match(await exec("api.archiveProject(project.id, true).then(() => 'archived', errText)"), /training or waiting/);
  await prepare();
  assert.equal(await exec("state.form.positive"), '');
  assert.equal(await exec("document.querySelector('[data-action=start]').textContent"), 'Add to queue');
  await exec("document.querySelector('[data-action=start]').click()");
  await until("state.queued.length === 1 && state.run?.waiting");
  assert.match(await exec("$('runs-badge').textContent + $('thread-list').textContent"), /Training[\s\S]*Working/);
  await exec("openTool('runs')");
  assert.match(await exec("$('runs').textContent"), /Starts next/);
  await exec("$('runs').querySelector('[data-action=cancel-queued]').click()");
  await until("!state.queued.length && !state.run?.waiting");
  await until("state.live.budget?.experiments");
  await exec("actions['open-live']().then(() => actions.stop())");
  await until("!state.live");
  assert.equal(await exec("state.run.savedStatus"), 'completed');
  assert.equal(await exec("state.run.profile.positive"), '0');
  assert.match(await exec("main.textContent"), /Outcome to catch\s*“0”/);
  await exec("actions.evaluation()");
  await until("state.run.evaluation.result && !state.run.evaluation.busy");
  assert.equal(await exec("state.run.evaluation.result.caught"), 0);
  assert.match(await exec("main.textContent"), /Missing a “0” costs/);
  // Deleting threads, feature sets, dataset versions and the project. Nothing may keep pointing at what is gone.
  assert.equal(await exec("project.name"), 'Wine study');
  await exec("window.asked = ''; window.confirm = text => { asked = text; return true; }; 0");
  await exec("window.told = ''; window.alert = text => { told = text; }; 0");
  // A message sent from Home starts a thread named after its first line, and opens it in the centre.
  assert.deepEqual(await exec("[threadTitle('\\n  Why did   recall drop?\\nmore', []), threadTitle('main', ['Main', 'main 2']), threadTitle('x'.repeat(30) + ' ' + 'y'.repeat(30), [])]"),
    ['Why did recall drop?', 'main 3', 'x'.repeat(30) + '…']);
  await exec("actions.overview()");
  await until("document.body.dataset.layout === 'home' && $('home-composer').contains(chatInput) && $('chat-send').textContent === 'Start thread'");
  await exec("chatInput.value = 'Which column leaks?\\nIt scores too well.'; $('chat-form').requestSubmit()");
  await until("currentResearch().name === 'Which column leaks?' && state.view === 'thread' && !chat.working.size && chat.items.some(i => i.text?.startsWith('Which column leaks?'))");
  assert.ok(await exec("$('assistant-panel').contains(chatInput) && chatInput.checkVisibility() && !main.checkVisibility() && told === ''"));
  // A reply is Markdown, escaped first. Underscores in a column name are not emphasis, and only a web address becomes a link.
  const reply = ['## Result', '<b>worst_radius_mean</b> and *nothing* else, see [the docs](https://example.com/a?b=1&c=2) or [a file](file:///etc/passwd).', '',
    '1. First', '   wrapped', '2. `a*b*c`', '   - nested **`a_b`:**', '', '3. Third', '   1. inner', '', '| Model | Score |', '|---|---|', '| Ridge | **0.91** |', '', '> quoted', 'tail'].join('\n');
  assert.equal(await exec(`md(${JSON.stringify(reply)})`), '<h4>Result</h4>'
    + '<p>&lt;b&gt;worst_radius_mean&lt;/b&gt; and <i>nothing</i> else, see <a href="https://example.com/a?b=1&amp;c=2" title="https://example.com/a?b=1&amp;c=2">the docs</a> or [a file](file:///etc/passwd).</p>'
    + '<ol start="1"><li>First wrapped</li><li><code>a*b*c</code><ul><li>nested <b><code>a_b</code>:</b></li></ul></li><li>Third<ol start="1"><li>inner</li></ol></li></ol>'
    + '<div class="md-table"><table><thead><tr><th>Model</th><th>Score</th></tr></thead><tbody><tr><td>Ridge</td><td><b>0.91</b></td></tr></tbody></table></div>'
    + '<blockquote>quoted</blockquote><p>tail</p>');
  // What the agent did between two messages folds into one row, which stays open once opened. A lone step stays a line.
  await exec(`chat.items.push({ kind: 'tool', text: 'Listed runs' }, { kind: 'tool', text: 'Ran pytest (exit 1)' }, { kind: 'tool', text: 'Profiled a dataset' },
    { kind: 'text', text: 'Done.' }, { kind: 'tool', text: 'Queried a dataset' }); renderChat()`);
  assert.deepEqual(await exec("[...chatLog.querySelectorAll('.steps summary b, #chat-log > .tool')].map(e => e.textContent)"), ['3 steps, 1 failed', 'Queried a dataset']);
  assert.equal(await exec("chatLog.querySelector('.steps summary span').textContent"), 'Profiled a dataset');
  await exec("chatLog.querySelector('.steps summary').click(); new Promise(done => setTimeout(done))");
  await exec("renderChat()");
  assert.deepEqual(await exec("(d => [d.open, d.querySelectorAll('li.tool').length])(chatLog.querySelector('.steps details'))"), [true, 3]);
  // A run's card keeps the label it was given and adds how the run stands now.
  await exec("chat.items.push({ kind: 'artifact', type: 'run', ref: projectRuns()[0].dir, label: 'Inspected validation · ' + projectRuns()[0].dir, at: Date.now() }); renderChat()");
  assert.deepEqual(await exec(`(card => [card.querySelector('span').firstChild.textContent, card.querySelector('span small').textContent.startsWith(runName(projectRuns()[0]) + ' · '),
    card.querySelector('b').firstChild.textContent])([...chatLog.querySelectorAll('.artifact button')].at(-1))`), ['Inspected validation', true, await exec('headline(projectRuns()[0]).text')]);
  // The last look at a run is the one that is linked, a script takes one line, and a card ends its turn, below the reply that came after it.
  await exec(`chat.items.push({ kind: 'artifact', type: 'run', ref: projectRuns()[0].dir, label: 'Again', at: Date.now() },
    { kind: 'card', id: 'x', at: Date.now(), card: { kind: 'extend', run: projectRuns()[0].dir, experiments: 5, budget: 60, reason: 'Climbing.' } },
    { kind: 'tool', text: 'Ran cat <<EOF\\nline\\nEOF (failed)' }, { kind: 'text', text: 'A long reply. '.repeat(900) }); renderChat()`);
  assert.equal(await exec("chatLog.querySelectorAll('.artifact [data-type=run][data-ref=\"' + projectRuns()[0].dir + '\"]').length"), 1);
  assert.equal(await exec("[...chatLog.querySelectorAll('.tool')].at(-1).textContent"), 'Ran cat <<EOF … (failed)');
  assert.deepEqual(await exec("(c => [c.matches('.plan'), [...c.querySelectorAll('.btn')].map(b => b.textContent)])(chatLog.lastElementChild)"), [true, ['Review and start', 'Start now']]);
  // The log follows its end through a change of size, stays put for someone who scrolled up, and comes back when they write.
  const gap = "Math.round(chatLog.scrollHeight - chatLog.scrollTop - chatLog.clientHeight)", settle = "new Promise(done => setTimeout(done, 150))";
  await exec(`document.documentElement.style.setProperty('--chat-width', '330px'); ${settle}`);
  assert.ok(await exec(gap) < 2, 'the log keeps to its end');
  await exec(`chatLog.scrollTop = 0; ${settle}`);
  await exec("renderChat()");
  assert.equal(await exec("chatLog.scrollTop"), 0);
  await exec(`document.documentElement.style.removeProperty('--chat-width'); following = true; renderChat(); ${settle}`);
  assert.ok(await exec(gap) < 2);
  // The agent works in the project's own folder, may read the guide and the runs, and what it leaves there is listed with its diff.
  const home = fs.realpathSync(root), own = path.join(home, 'runs', '.workspace', 'code', await exec('project.id'));
  await exec("enqueue('Please write a script')");
  await until("!chat.working.size && chat.items.some(i => i.kind === 'changes')");
  assert.equal(places.at(-1), own);
  assert.match(contexts.at(-1), /You are working in [^,]+\.workspace\/code\/[\s\S]*Run Python with [\s\S]*docs\/guide\.md is the complete guide/);
  assert.deepEqual(JSON.parse(launches.at(-1)[launches.at(-1).indexOf('--settings') + 1]).permissions.allow, [`Read(/${home}/docs/**)`, `Read(/${home}/runs/**)`]);
  assert.deepEqual(await exec("(i => [i.files, i.repo === project.id])(chat.items.find(i => i.kind === 'changes'))"), [[{ status: 'A', path: 'made.py' }], true]);
  await exec("chatLog.querySelector('.changes summary').click()");
  await until("chatLog.querySelector('.changes .diff').textContent.includes('print(1)')");
  assert.ok(fs.existsSync(path.join(own, 'made.py')) && !fs.existsSync(path.join(own, '.git')));
  // The Code page follows the file while it holds no edits, and leaves edits alone.
  const from = await exec('currentTab()'), shown = "main.querySelector('.dev-source .cm-content').innerText.trim()";
  await exec("openTab('code')");
  await exec("desk().code.ready.then(() => desk().code.dispatch('read', 'made.py'))");
  assert.equal(await exec(shown), 'print(1)');
  await exec("enqueue('Please write a script')");
  await until(`!chat.working.size && ${shown} === 'print(1)\\nprint(1)'`);
  await exec("main.querySelector('.dev-edit input').dispatchEvent(new Event('input')); enqueue('Please write a script')");
  await until("!chat.working.size && main.querySelector('.dev-error').textContent.startsWith('The assistant changed made.py')");
  assert.equal(await exec(shown), 'print(1)\nprint(1)');
  await exec(`desk().code.dispatch('read', 'made.py').then(() => resumeTab(${JSON.stringify(from)}))`);
  // Two threads work side by side. Each keeps its own reply, and what changes in their folder could be the work of either.
  const waits = await exec('researchId()');
  await exec("enqueue('Please wait here')");
  await until("chatLog.querySelector('.draft')?.textContent === 'Looking' && $('chat-send').textContent === 'Queue'");
  await exec("actions.overview()");
  await until("$('chat-send').textContent === 'Start thread'");
  await exec("chatInput.value = 'Now write a script'; $('chat-form').requestSubmit()");
  await until("currentResearch().name === 'Now write a script' && chat.items.some(i => i.kind === 'changes') && !chat.working.has(chat.thread)");
  assert.deepEqual(await exec(`[chat.items.find(i => i.kind === 'changes').shared, chatLog.textContent.includes('Looking'), [...chat.working.keys()], $('chat-stop').hidden, $('chat-send').textContent]`),
    [true, false, [`research:${await exec('project.id')}:${waits}`], true, 'Send']);
  assert.match(await exec(`$('thread-list').querySelector('[data-id="${waits}"]').textContent`), /Working/);
  await exec(`actions['thread-delete'](); openThread('${waits}')`);
  await until("researchId() !== 'main' && chatLog.querySelector('.draft')?.textContent === 'Looking' && !$('chat-stop').hidden");
  fs.writeFileSync(path.join(own, '.go'), '');
  await until("!chat.working.size && !chatLog.querySelector('.draft') && project.threads.every(t => t.name !== 'Now write a script')");
  // The assistant works the pages: what its tools look at or change opens beside the thread, and the thread stays the wider one.
  const pass = name => fs.writeFileSync(path.join(own, name), '');
  const work = async (name, input, output) => {
    const event = event => ({ type: 'stream_event', event: { index: 0, ...event } });
    fs.writeFileSync(path.join(own, '.stream'), [event({ type: 'content_block_start', content_block: { type: 'tool_use', id: 't', name: 'mcp__mlagent__' + name } }),
      event({ type: 'content_block_delta', delta: { type: 'input_json_delta', partial_json: JSON.stringify(input) } }), event({ type: 'content_block_stop' }),
      { type: 'user', message: { content: [{ type: 'tool_result', tool_use_id: 't', content: [{ type: 'text', text: JSON.stringify(output) }, { type: 'text', text: 'While you worked, …' }] }] } }].map(m => JSON.stringify(m) + '\n').join(''));
    await exec("enqueue('Please work the pages')");
  };
  const usualSize = win.getSize();
  win.setSize(1440, 900);
  await until('!narrowWindow.matches');
  await exec("openTab('thread'); showChat(true)");
  await until("state.view === 'thread'");
  const table = await exec("studioState().library[0].id"), finished = await exec("projectRuns().find(r => r.winner && r.hasRecipe).dir");
  await exec('chatInput.focus()');
  await work('query_data', { dataset: table, sql: 'SELECT count(*) AS n FROM data' }, { rows: 1, columns: ['n'], first: [[1]] });
  await until("!chat.working.size && state.view === 'studio' && studioState().preview && $('studio-sql')?.value.includes('AS n')");
  assert.ok(await exec("document.activeElement === chatInput && $('assistant-panel').offsetWidth >= main.offsetWidth && $('page-close').checkVisibility()"));
  const column = await exec(`api.readRun('${finished}').then(r => Object.keys(r.profile.columns)[0])`);
  await work('inspect_validation', { run: finished, group: column }, { rows: 1 });
  await until(`!chat.working.size && state.run?.dir === '${finished}' && state.run.page === 'evaluation' && state.run.evaluation.result?.groups`);
  await work('show', { page: 'experiments' }, { status: 'ok' });
  await until("!chat.working.size && state.view === 'lab'");
  // A page the person is using is left alone until they write again. The thread's last line names the step meanwhile.
  await exec("enqueue('Please show your work')");
  pass('.one1');
  await until("$('step-now')?.textContent.startsWith('Running ls data')");
  await exec("openTool('runs')");
  const at = await exec("(b => ({ x: Math.round(b.left + 4), y: Math.round(b.top + 4) }))(main.querySelector('h1').getBoundingClientRect())");
  for (const type of ['mouseDown', 'mouseUp']) win.webContents.sendInputEvent({ type, ...at, button: 'left', clickCount: 1 });
  await until('hands');
  pass('.one2'); pass('.two1'); pass('.two2');
  await until("!chat.working.size && chat.items.some(i => i.text === 'Queried a dataset')");
  assert.equal(await exec('state.view'), 'runs');
  // What changed by hand goes along with the next message, once, and the conversation does not show it.
  const told = () => JSON.parse(fs.readFileSync(path.join(own, '.message'), 'utf8')).message.content;
  await exec(`api.labelRun('${finished}', { name: 'Keeper', star: true })`);
  await exec("known = { ...handState(), setup: 'as it was' }; state.form.data = 'demo:wine'; state.form.target = 'target'; enqueue('Anything new?')");
  await until('!chat.working.size');
  assert.match(told(), new RegExp(`^<app>\\nChanged in the app since your last reply[\\s\\S]*- Named run ${finished} "Keeper" and starred it\\n- Set up New run, not started: [\\s\\S]*</app>\\n\\nAnything new\\?$`));
  assert.equal(await exec("chat.items.findLast(i => i.kind === 'user').text"), 'Anything new?');
  await exec(`Object.assign(state.form, { data: null, target: '' }); api.labelRun('${finished}', { name: '', star: false })`);
  await exec("enqueue('And now?')");
  await until('!chat.working.size');
  assert.doesNotMatch(told(), /Keeper|Set up/);
  await exec("chat.agent = 'opencode'; enqueue('Tick')");
  await until("!chat.working.size && chat.items.at(-1).text === 'done'");
  assert.ok(await exec("chat.items.some(i => i.text === 'Ran echo tick')"));
  await exec("chat.agent = 'claude'; openTab('thread')");
  win.setSize(...usualSize);
  // @ offers runs and dataset versions, and the agent is told what a picked name stands for. / fills in a question or runs a command.
  const type = text => exec(`chatInput.focus(); chatInput.value = ${JSON.stringify(text)}; chatInput.dispatchEvent(new Event('input')); offers.map(x => x.name)`);
  const key = name => exec(`chatInput.dispatchEvent(new KeyboardEvent('keydown', { key: '${name}', bubbles: true, cancelable: true })); [chatInput.value, offers.length, $('offers').matches(':popover-open')]`);
  const named = await exec("(m => [studioName(m), m.id])(studioState().library[0])");
  assert.ok((await type('Compare @')).length > 1);
  assert.deepEqual([await type(`Compare @${named[0].slice(0, 4).toLowerCase()}`).then(names => names.includes(named[0])), await type('me@example.com'), await type('see /tmp')], [true, [], []]);
  assert.deepEqual(await type(`Compare @${named[0]}`), [named[0]]);
  assert.deepEqual(await key('Enter'), [`Compare @${named[0]} `, 0, false]);
  assert.deepEqual(await type(`Compare @${named[0]} to the last one`), []);
  assert.equal(await exec("mentions(chatInput.value)"), `Names in this message (from the app): @${named[0]} is the dataset version ${named[1]}.\n`);
  assert.equal(await exec(`mentions('@${named[0]}0')`), '');
  await exec("$('chat-form').requestSubmit()");
  await until("!chat.working.size && chat.items.some(i => i.text?.startsWith('Compare @'))");
  assert.ok(contexts.at(-1).includes(`@${named[0]} is the dataset version ${named[1]}`));
  assert.deepEqual(await type('/runs'), ['/runs']);
  assert.deepEqual(await key('Escape'), ['/runs', 0, false]);
  await type('/runs');
  assert.deepEqual(await key('Enter'), ['', 0, false]);
  await until("state.view === 'runs'");
  const [question] = await exec("showChat(true); starterPrompts()");
  assert.ok((await type('/')).includes(question));
  assert.equal((await key('Tab'))[0], question);
  await exec("chatInput.value = ''; openTab('thread')");
  // A card the assistant's tool left becomes part of its conversation. It fills in a page and starts nothing.
  const cards = path.join(root, 'runs', '.workspace', await exec('project.id') + '.cards');
  const thread = await exec('researchId()'), parentRun = await exec("projectRuns().find(r => r.winner && r.hasRecipe).dir");
  fs.mkdirSync(cards, { recursive: true });
  [{ kind: 'run', data: 'demo:wine', target: 'alcohol', task: 'regression', positive: '', metric: 'r2', use: 'groups', column: 'target', holdout: 25, reason: 'Alcohol varies by cultivar.' },
    { kind: 'run', data: '/etc/hosts', target: 'x', task: '', positive: '', metric: '', use: 'rows', column: '', holdout: 20, reason: 'Not a table of theirs.' },
    { kind: 'extend', run: parentRun, experiments: 7, budget: 120, reason: 'Still climbing.' },
    { kind: 'query', dataset: named[1], other: '', sql: 'SELECT * FROM data LIMIT 5', reason: 'A small sample.' },
    { kind: 'register', run: parentRun, name: 'cultivar', note: 'First version.', reason: 'It held up.' },
  ].forEach((card, i) => fs.writeFileSync(path.join(cards, i + '.json'), JSON.stringify({ id: String(i).repeat(32), thread, created: i, ...card })));
  await exec("enqueue('What next?')");
  await until("!chat.working.size && chat.items.some(i => i.kind === 'card')");
  assert.deepEqual([fs.readdirSync(cards), await exec("chat.items.filter(i => i.kind === 'card').map(i => i.card.kind)")], [[], ['run', 'extend', 'query', 'register']]);
  const card = kind => `chatLog.querySelector('[data-action=card-open][data-id="' + chat.items.find(i => i.card?.kind === '${kind}').id + '"]')`;
  assert.match(await exec("chatLog.querySelector('.msg.plan').innerText"), /Run plan[\s\S]*wine sample[\s\S]*alcohol as a number[\s\S]*New groups of target · 25% held out[\s\S]*R²[\s\S]*Alcohol varies/);
  await exec(card('register') + ".click()");
  await until("state.view === 'production' && $('prod-form')");
  assert.deepEqual(await exec("['dir', 'name', 'note'].map(k => $('prod-form').elements[k].value)"), [parentRun, 'cultivar', 'First version.']);
  await exec("Object.assign(prodState(), { add: false, name: '', note: '', dir: '' }); 0");
  await exec(card('query') + ".click()");
  await until("state.view === 'studio' && !studioState().busy && $('studio-sql')");
  assert.deepEqual(await exec("[$('studio-sql').value, studioState().meta.id, studioState().preview]"), ['SELECT * FROM data LIMIT 5', named[1], null]);
  await exec(card('extend') + ".click()");
  await until("$('extend').open && !$('extend-form').querySelector('.primary').disabled");
  assert.deepEqual(await exec("(f => [f.maxExperiments.value, f.budget.value, state.run.dir, !!state.live])($('extend-form').elements)"), ['7', '120', parentRun, false]);
  await exec("$('extend').close()");
  await exec(card('run') + ".click()");
  await until("state.view === 'new' && state.form.data === 'demo:wine' && state.form.target === 'alcohol' && !state.form.busy");
  assert.deepEqual(await exec("(f => [f.step, f.targetTask, f.use, f.groupCol, f.holdout, f.metric, !!state.live, f.error])(state.form)"), [1, 'regression', 'groups', 'target', 25, 'r2', false, null]);
  // Within its group, the thread that was written in last comes first, also after its file is all that is left to tell.
  const order = () => exec(`(rows => rows.filter(b => b.querySelector('i').className === rows.find(b => b.dataset.id === '${thread}').querySelector('i').className).map(b => b.dataset.id))([...$('thread-list').querySelectorAll('[data-id]')])`);
  assert.ok((await order()).length > 1);
  assert.equal((await order())[0], thread);
  await exec("desk().last = {}; loadLinks()");
  await until("Object.values(desk().last).some(Boolean)");
  assert.equal((await order())[0], thread);
  await exec("actions['thread-delete']()");
  await until("researchId() === 'main' && state.view === 'project' && project.threads.length === 2");
  const wine = await exec('project.id'), space = path.join(root, 'runs', '.workspace');
  assert.ok(await exec("document.querySelector('[data-action=thread-delete]').hidden"));
  const [alternate] = await exec("project.threads.map(t => t.id)");
  await exec(`changeThread('${alternate}')`);
  await until("currentResearch().name === 'Alternate' && chat.items.some(i => i.type === 'data')");
  await exec("actions['thread-branch'](); $('thread-form').elements.title.value='Leaf'; $('thread-form').requestSubmit()");
  await until("currentResearch().name === 'Leaf'");
  await exec(`changeThread('${alternate}'); actions['thread-delete']()`);
  await until("researchId() === 'main' && project.threads.length === 2");
  // A branch names the thread it came from. Leaf came from the deleted one, so it moves up to that one's parent.
  assert.deepEqual(await exec("[...$('thread-list').querySelectorAll('[data-id]')].map(b => b.querySelector('span').textContent + (b.querySelector('em')?.textContent || '')).sort()"), ['Blank', 'LeafMain', 'Main']);
  assert.equal(await exec("state.view"), 'project', 'deleting a thread leads Home');
  assert.ok(fs.existsSync(path.join(trash, `${wine}.${alternate}.chat.json`)) && !fs.existsSync(path.join(space, `${wine}.${alternate}.chat.json`)));
  await exec("actions.features()");
  await until("state.view === 'features'");
  await exec("main.querySelector('[data-action=fe-delete]').click()");
  await until("!featureSets().length && !main.querySelector('.fe-saved')");
  await exec("openStudioVersion(studioState().library.find(m => m.version === 2).id)");
  await until("!studioState().busy && studioState().meta?.version === 2");
  await exec("setData(studioState().meta.path)");
  await until("!state.form.busy && state.form.data.endsWith('Wine-v2.parquet')");
  await exec("actions.studio()");
  await until("state.view === 'studio'");
  await section('Versions');
  await exec("main.querySelector('[aria-label=\"Delete v1\"]').click()");
  await until("!studioState().busy && studioState().library.length === 1");
  assert.equal(await exec("studioState().meta.version + main.querySelectorAll('.version-entry').length"), 3);
  // A schedule on the version blocks the delete while it trains, and is removed with it afterwards.
  const [version] = await exec("studioState().library.map(m => ({ id: m.id, path: m.path }))");
  const schedule = path.join(root, 'runs', '.schedules', 'abc.json');
  const planned = last => fs.writeFileSync(schedule, JSON.stringify({ key: 'abc', data: version.path, target: 'target', every: 'daily', next: 9e9, last }));
  fs.mkdirSync(path.dirname(schedule));
  planned({ running: true, at: 1, dir: 'x' });
  await exec("refreshSchedules()");
  await exec("main.querySelector('[aria-label=\"Delete v2\"]').click()");
  await until("!studioState().busy && studioState().error");
  assert.match(await exec("studioState().error"), /^A scheduled job is using this/);
  assert.ok(fs.existsSync(version.path));
  planned(null);
  await exec("main.querySelector('[aria-label=\"Delete v2\"]').click()");
  await until("!studioState().busy && !studioState().library.length");
  assert.match(await exec("asked"), /3 runs trained on this data[\s\S]*Schedules that read it stop/);
  assert.ok(!fs.existsSync(schedule) && fs.existsSync(path.join(trash, version.id, 'Wine-v2.parquet')));
  assert.equal(await exec("state.form.data || studioState().meta || main.querySelector('.source-file[title*=Wine]') || ''"), '');
  // The reference run trained on the deleted version. Its thread opens the library instead of failing to import it.
  await exec("updateFocus({ run: projectRuns().find(r => r.data.endsWith('Wine-v2.parquet')).dir, data: undefined }); actions.overview().then(() => actions['thread-data']())");
  await until("state.view === 'studio' && !studioState().busy");
  assert.equal(await exec("studioState().error + studioState().library.length"), '0');
  const doomed = await exec("projectRuns().map(r => r.dir)");
  assert.equal(doomed.length, 3);
  await exec("refreshRuns().then(() => actions.overview())");
  await exec("actions['edit-project'](); $('delete-project').click()");
  await until("project.id === 'local' && !$('editor').open && !projects.some(p => p.name === 'Wine study')");
  assert.match(await exec("asked"), /Its 3 runs, 0 dataset versions/);
  await until("!state.runs.some(r => r.project !== 'local')");
  assert.ok(doomed.every(dir => fs.existsSync(path.join(trash, dir, 'run.json')) && !fs.existsSync(path.join(root, 'runs', dir))));
  assert.ok(!fs.readdirSync(space, { recursive: true }).some(name => name.includes(wine)));
  assert.equal(await exec("$('project-picker').options.length + JSON.stringify(localStorage).includes('Wine study')"), 1);
  await exec("actions['edit-project']()");
  assert.ok(await exec("$('delete-project').hidden && state.runs.length === 1"));
  await exec("$('editor').close()");
  assert.equal(await exec('told'), '');
  // A run put back from the Trash opens in Local workspace.
  fs.renameSync(path.join(trash, doomed[0]), path.join(root, 'runs', doomed[0]));
  await exec('refreshRuns()');
  assert.equal(await exec(`state.runs.find(r => r.dir === '${doomed[0]}').project`), 'local');
  // The thread panel is dragged at its edge, within limits that leave the page its room, and the width is kept.
  win.setSize(1440, 900);
  const [wide] = win.getContentSize();
  await until(`innerWidth === ${wide}`);
  if (wide >= 1300) {   // a smaller display has no room to drag in
    await exec("openTool('runs'); showChat(true)");
    await until("document.body.dataset.layout === 'page' && $('chat-resize').checkVisibility()");
    const panel = "$('assistant-panel').offsetWidth", usual = await exec(panel);
    await exec("actions['side-toggle']()");
    assert.deepEqual(await exec("[document.querySelector('.side').checkVisibility(), $('side-unfold').checkVisibility(), document.activeElement.id, remembered('mlagent.sideFolded')]"), [false, true, 'side-unfold', true]);
    await exec("openSettings()");
    assert.ok(await exec("$('settings-nav').checkVisibility() && !$('side-unfold').checkVisibility() && !$('assistant-panel').checkVisibility()"), 'Settings keeps its list, and no thread comes between the two');
    await exec("actions['settings-back']()");
    const press = key => exec(`document.dispatchEvent(new KeyboardEvent('keydown', { key: '${key}', metaKey: true, ctrlKey: true })); document.body.className`);
    assert.doesNotMatch(await press('b'), /side-folded/);
    assert.match(await press('j'), /chat-hidden/);
    assert.doesNotMatch(await press('j'), /chat-hidden/);
    const mouse = (type, x) => win.webContents.sendInputEvent({ type, x, y: 400, button: 'left', clickCount: 1 });
    // The thread stands between the sidebar and the page, and its right edge is the one that moves.
    const rail = await exec("document.querySelector('.side').offsetWidth");
    assert.deepEqual(await exec("[$('assistant-panel'), main].map(e => Math.round(e.getBoundingClientRect().left))"), [rail, rail + usual]);
    mouse('mouseDown', rail + usual + 3); mouse('mouseMove', rail + 480); mouse('mouseMove', rail + 500); mouse('mouseUp', rail + 500);
    await until(`${panel} === 500 && remembered('mlagent.threadWidth') === 500`);
    mouse('mouseMove', rail + 600);   // let go: moving no longer resizes
    await exec("$('chat-resize').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }))");
    assert.equal(await exec(panel), 524);
    assert.deepEqual(await exec(`[(chatWidth(10), ${panel}), (chatWidth(5000), main.offsetWidth >= 420)]`), [300, true]);
    await exec("$('chat-resize').dispatchEvent(new MouseEvent('dblclick'))");
    assert.deepEqual(await exec(`[${panel}, remembered('mlagent.threadWidth')]`), [usual, 0]);
    await exec("actions['thread-centre']()");
    await until("document.body.dataset.layout === 'thread' && !$('chat-resize').checkVisibility()");
    assert.doesNotMatch(await press('j'), /chat-hidden/);   // there is no page for the thread to sit beside
    await press('n');
    await until("document.body.dataset.layout === 'home' && document.activeElement === chatInput");
  }
  assert.deepEqual(errors, []);
  console.log('Electron workspace smoke test passed');
  app.quit();
}).catch(err => { console.error(err); app.exit(1); });
app.on('will-quit', () => fs.rmSync(root, { recursive: true, force: true }));
