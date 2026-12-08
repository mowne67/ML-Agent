// Electron main process. Owns the window and the one Python child; the renderer only
// ever reaches the Python CLI through the handlers below.
const { app, BrowserWindow, dialog, ipcMain, nativeTheme, shell } = require('electron');

nativeTheme.themeSource = 'dark';   // the app is dark only, native dialogs and menus included
const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
const { spawn, execFileSync } = require('node:child_process');

// Opened from Finder (no TERM), macOS hands the app a bare PATH; borrow the login shell's
// so the claude and codex planners are found.
if (process.platform === 'darwin' && !process.env.TERM) {
  try {
    const out = execFileSync(process.env.SHELL || '/bin/zsh', ['-ilc', 'echo "__PATH__$PATH"'],
      { encoding: 'utf8', timeout: 5000, stdio: ['ignore', 'pipe', 'ignore'] });
    process.env.PATH = out.split('__PATH__').pop().trim() || process.env.PATH;
  } catch { /* keep the bare PATH; the fake planner still works */ }
}

// The checkout holding mlagent/ and .venv. `npm start` runs inside it; the packaged app
// does not, so it asks once and remembers the folder.
let ROOT, RUNS, PYTHON;
const isCheckout = (dir) => !!dir && fs.existsSync(path.join(dir, 'mlagent', 'cli.py'));

function findRoot() {
  const saved = path.join(app.getPath('userData'), 'checkout.txt');
  let remembered = '';
  try { remembered = fs.readFileSync(saved, 'utf8').trim(); } catch { /* first launch */ }
  const known = [path.resolve(__dirname, '..'), process.env.MLAGENT_ROOT, remembered].find(isCheckout);
  if (known) return known;
  for (;;) {
    const [dir] = dialog.showOpenDialogSync({
      title: 'Choose your ML-Agent folder',
      message: 'MLAgent runs the mlagent package from a local checkout. Choose the folder that holds mlagent/ and .venv.',
      properties: ['openDirectory'],
    }) || [];
    if (!dir) return null;
    if (isCheckout(dir)) {
      fs.mkdirSync(path.dirname(saved), { recursive: true });
      fs.writeFileSync(saved, dir);
      return dir;
    }
    dialog.showMessageBoxSync({ type: 'warning', message: `${dir} has no mlagent/cli.py. Choose the ML-Agent checkout.` });
  }
}
const PLANNERS = new Set(['fake', 'claude', 'codex', 'llm']);

let win = null;
let child = null;

function mlagent(args) {
  return spawn(PYTHON, ['-m', 'mlagent.cli', ...args], {
    cwd: ROOT,
    env: { ...process.env, PYTHONUNBUFFERED: '1' },
  });
}

// Python prints SystemExit messages and tracebacks to stderr; the last line is the one a person needs.
const lastLine = (text) => text.trim().split('\n').pop() || 'mlagent exited without a message';

function collectJson(args) {
  return new Promise((resolve, reject) => {
    const proc = mlagent(args);
    let out = '';
    let err = '';
    proc.stdout.on('data', (d) => { out += d; });
    proc.stderr.on('data', (d) => { err += d; });
    proc.on('error', (e) => reject(new Error(`could not start ${PYTHON}: ${e.message}. Run uv sync first.`)));
    proc.on('close', (code) => (code === 0 ? resolve(JSON.parse(out)) : reject(new Error(lastLine(err)))));
  });
}

// Everything from the renderer is checked here before it becomes an argument. Flags use
// --name=value and the data path comes after `--`, so no value can be read as an option.
const str = (v, name) => {
  if (typeof v !== 'string' || !v) throw new Error(`${name} is required`);
  return v;
};
const num = (v, name, lo, hi) => {
  const n = Number(v);
  if (!Number.isFinite(n) || n < lo || n > hi) throw new Error(`${name} must be between ${lo} and ${hi}`);
  return n;
};

function splitFlags(o) {
  const flags = [`--holdout=${num(o.holdout, 'holdout', 0, 0.5)}`];
  if (o.groupCol) flags.push(`--group-col=${str(o.groupCol, 'group column')}`);
  if (o.timeCol) flags.push(`--time-col=${str(o.timeCol, 'time column')}`);
  return flags;
}

function insideRuns(dir) {
  const full = path.resolve(RUNS, String(dir));
  if (path.dirname(full) !== RUNS) throw new Error('not a run directory');
  return full;
}

ipcMain.handle('pick-data', async () => {
  const res = await dialog.showOpenDialog(win, {
    properties: ['openFile'],
    filters: [{ name: 'Tables', extensions: ['csv', 'parquet', 'pq'] }],
  });
  return res.canceled ? null : res.filePaths[0];
});

ipcMain.handle('kaggle-search', (_e, q) => collectJson(['kaggle', 'search', '--', str(q, 'search words')]));
ipcMain.handle('kaggle-tables', (_e, ref) => collectJson(['kaggle', 'tables', '--', str(ref, 'dataset')]));

ipcMain.handle('columns', (_e, data) => collectJson(['profile', '--', str(data, 'data')]));

ipcMain.handle('review', (_e, o) =>
  collectJson(['profile', `--target=${str(o.target, 'target')}`, ...splitFlags(o), '--', str(o.data, 'data')]));

ipcMain.handle('start-run', (_e, o) => {
  if (child) throw new Error('a run is already in progress');
  if (!PLANNERS.has(o.planner)) throw new Error('unknown planner');
  const name = new Date().toISOString().replace(/[-:]/g, '').slice(0, 15);
  const allow = (o.allow || []).map((c) => str(c, 'allowed column'));
  const args = [
    'run', '--events', `--out=${path.join(RUNS, name)}`,
    `--target=${str(o.target, 'target')}`, ...splitFlags(o),
    `--planner=${o.planner}`,
    `--budget=${num(o.budget, 'time budget', 10, 86400)}`,
    `--max-experiments=${num(o.maxExperiments, 'experiment limit', 1, 200)}`,
    ...(allow.length ? ['--allow', ...allow] : []),
    '--', str(o.data, 'data'),
  ];

  child = mlagent(args);
  // The conversation held while setting this run up becomes the run's own.
  const draft = threads.get('');
  if (draft?.items.length) {
    threads.delete('');
    draft.dir = name;
    threads.set(name, draft);
  }
  let err = '';
  const send = (ev) => win && !win.isDestroyed() && win.webContents.send('run-event', ev);
  readline.createInterface({ input: child.stdout }).on('line', (line) => {
    try { send(JSON.parse(line)); } catch { /* a stray print is not an event */ }
  });
  child.stderr.on('data', (d) => { err = (err + d).slice(-8000); });
  child.on('error', (e) => { err = `could not start ${PYTHON}: ${e.message}`; });
  child.on('close', (code) => {
    child = null;
    if (threads.has(name)) saveThread(threads.get(name));   // a chat held while the run had no folder yet
    send({ event: 'exit', code, message: code ? lastLine(err) : null, dir: name });
  });
  return { dir: name };
});

// SIGINT becomes KeyboardInterrupt in Python, which the controller turns into "stop and keep best".
ipcMain.handle('stop-run', () => { if (child) child.kill('SIGINT'); });

// Two runs of one file with the same split settings hold out exactly the same rows.
const splitOf = (c = {}) => [c.holdout, c.group_col, c.time_col, c.seed].join('|');
// The table's size, holdout included: what a run without a recorded data file is known by.
const shapeOf = (r) => ({
  rows: (r.profile?.n_rows ?? 0) + (r.validation_protocol?.holdout_rows ?? 0), features: r.profile?.n_features ?? 0,
});

ipcMain.handle('list-runs', () => {
  if (!fs.existsSync(RUNS)) return [];
  return fs.readdirSync(RUNS, { withFileTypes: true })
    .filter((d) => d.isDirectory() && fs.existsSync(path.join(RUNS, d.name, 'run.json')))
    .map((d) => {
      const file = path.join(RUNS, d.name, 'run.json');
      try {
        const r = JSON.parse(fs.readFileSync(file, 'utf8'));
        return {
          dir: d.name, mtime: fs.statSync(file).mtimeMs, target: r.profile?.target,
          data: r.config?.data ?? null, winner: r.winner, holdout: r.holdout ?? null,
          planner: r.planner, split: splitOf(r.config), ...shapeOf(r),
        };
      } catch {
        return null;
      }
    })
    .filter(Boolean)
    .sort((a, b) => b.mtime - a.mtime);
});

ipcMain.handle('read-run', (_e, dir) => {
  const r = JSON.parse(fs.readFileSync(path.join(insideRuns(dir), 'run.json'), 'utf8'));
  return { ...r, split: splitOf(r.config), ...shapeOf(r) };
});
ipcMain.handle('open-report', (_e, dir) => shell.openPath(path.join(insideRuns(dir), 'report.md')));
ipcMain.handle('reveal', (_e, dir) => shell.showItemInFolder(path.join(insideRuns(dir), 'run.json')));

// ------------------------------------------------------------------ chat
// Every chat belongs to a thread: a run, with its conversation saved beside it in
// runs/<id>/chat.json. The run being set up on the New run screen is thread '': its conversation
// lives in memory and moves into the run when it starts. Agents always work in the checkout.
// One agent works at a time, run as its own CLI. The message goes in on stdin, so nothing typed
// in the chat can become a command-line flag.
const AGENTS = {
  claude: (session, context) => ['claude', ['-p', '--output-format', 'stream-json', '--verbose',
    '--permission-mode', 'auto', '--append-system-prompt', context, ...(session ? ['--resume', session] : [])]],
  codex: (session) => ['codex', ['exec', ...(session ? ['resume'] : []), '--json', '--skip-git-repo-check',
    '-c', 'sandbox_mode="workspace-write"', '-c', 'approval_policy="never"', ...(session ? [session] : []), '-']],
};
const AGENT_NAMES = { claude: 'Claude Code', codex: 'Codex' };
let chat = null;          // the agent process, while it works
const threads = new Map();   // run dir, or '' -> { dir, agent, sessions: { agent: session id }, items }

function thread(dir) {
  dir = dir ? String(dir) : '';
  if (threads.has(dir)) return threads.get(dir);
  const file = dir && path.join(insideRuns(dir), 'chat.json');
  let saved = {};
  if (file) try { saved = JSON.parse(fs.readFileSync(file, 'utf8')) || {}; } catch { /* no conversation yet */ }
  const t = {
    dir, agent: Object.hasOwn(AGENTS, saved.agent) ? saved.agent : null,
    sessions: { ...saved.sessions }, items: Array.isArray(saved.items) ? saved.items : [],
  };
  threads.set(dir, t);
  return t;
}

function saveThread(t) {
  // A run in progress has no folder until it finishes; its chat is written when the run closes.
  if (!t.dir || !fs.existsSync(insideRuns(t.dir))) return;
  fs.writeFileSync(path.join(insideRuns(t.dir), 'chat.json'),
    JSON.stringify({ agent: t.agent, sessions: t.sessions, items: t.items }));
}

// `about` is the page's own account of the thread: the run's setup and results so far.
function chatContext(runPath, about) {
  const lines = [
    `The user is talking to you from the chat panel of the MLAgent desktop app. You are working in ${ROOT}, the MLAgent checkout: the mlagent/ Python package, the gui/ desktop app, and finished runs in runs/<id>/ with run.json and report.md.`,
    runPath
      ? `This conversation is about one run, the one in ${runPath}. Unless the user says otherwise, "this run", "the model" and "the data" mean that run. A finished run is a record: do not edit its files. To try something different, start a new run with the mlagent CLI (README.md has the commands) and let it write to a new folder under runs/. The app lists it beside this one.`
      : 'This conversation is about a run the user is setting up and has not started. It becomes that run\'s conversation when the run starts.',
  ];
  if (about) lines.push(`What the app shows for it right now:\n${about}`);
  return lines.join('\n\n');
}

const short = (p) => (p && p.startsWith(ROOT + path.sep) ? path.relative(ROOT, p) : p);
// Agents often wrap commands in a shell call or a `cd` into the folder they already run in.
const command = (c) => String(c).replace(/^\/bin\/\w+ -lc /, '').replace(/^"([\s\S]*)"$|^'([\s\S]*)'$/, '$1$2')
  .replace(/^cd ("[^"]*"|'[^']*'|\S+) && /, '');

function claudeTool(name, i = {}) {
  if (name === 'Bash') return `Ran ${command(i.command)}`;
  if (['Edit', 'Write', 'MultiEdit', 'NotebookEdit'].includes(name)) return `Edited ${short(i.file_path || i.notebook_path)}`;
  if (name === 'Read') return `Read ${short(i.file_path)}`;
  if (name === 'Grep' || name === 'Glob') return `Searched for ${i.pattern}`;
  return `Used ${name}`;
}

// Both CLIs stream JSON lines; the panel only needs text, one-line tool notes and errors.
function fromClaude(e, emit, t) {
  if (e.type === 'system' && e.subtype === 'init') t.sessions.claude = e.session_id;
  else if (e.type === 'assistant') {
    for (const c of e.message.content) {
      if (c.type === 'text' && c.text.trim()) emit({ kind: 'text', text: c.text });
      else if (c.type === 'tool_use') emit({ kind: 'tool', text: claudeTool(c.name, c.input) });
    }
  } else if (e.type === 'result' && e.is_error) emit({ kind: 'error', text: e.result || e.subtype });
}

function fromCodex(e, emit, t) {
  const it = e.item || {};
  if (e.type === 'thread.started') t.sessions.codex = e.thread_id;
  else if (e.type === 'turn.failed') emit({ kind: 'error', text: e.error?.message || 'The turn failed.' });
  else if (e.type === 'error') emit({ kind: 'error', text: e.message });
  else if (e.type !== 'item.completed') return;
  else if (it.type === 'agent_message') emit({ kind: 'text', text: it.text });
  else if (it.type === 'command_execution') {
    emit({ kind: 'tool', text: `Ran ${command(it.command)}${it.exit_code ? ` (exit ${it.exit_code})` : ''}` });
  } else if (it.type === 'file_change') emit({ kind: 'tool', text: `Edited ${it.changes.map((c) => short(c.path)).join(', ')}` });
  else if (it.type === 'web_search') emit({ kind: 'tool', text: `Searched the web for ${it.query}` });
  else if (it.type === 'mcp_tool_call') emit({ kind: 'tool', text: `Used ${it.server} ${it.tool}` });
  // reasoning, todo lists and Codex's startup warnings stay out of the transcript
}

ipcMain.handle('chat-load', (_e, dir) => {
  const t = thread(dir);
  return { agent: t.agent, items: t.items };
});

// Forgets the conversation: the transcript and the agents' sessions.
ipcMain.handle('chat-new', (_e, dir) => {
  if (chat) throw new Error('Wait for the agent to finish, or stop it, first.');
  const t = thread(dir);
  t.sessions = {};
  t.items = [];
  saveThread(t);
});

ipcMain.handle('chat-send', (_e, o) => {
  if (chat) throw new Error('The agent is still working on the last message.');
  if (!Object.hasOwn(AGENTS, o.agent)) throw new Error('unknown agent');
  const text = str(o.text, 'message');
  const t = thread(o.thread);
  const context = chatContext(t.dir ? insideRuns(t.dir) : null, typeof o.about === 'string' ? o.about.slice(0, 12000) : '');
  const resumed = t.sessions[o.agent];
  const [cmd, args] = AGENTS[o.agent](resumed, context);
  const send = (ev) => win && !win.isDestroyed() && win.webContents.send('chat-event', { thread: t.dir, ...ev });
  const emit = (item) => { t.items.push(item); send(item); };
  const translate = o.agent === 'claude' ? fromClaude : fromCodex;
  let err = '';
  let answered = false;
  let finished = false;
  const finish = (ev) => {
    if (finished) return;
    finished = true;
    chat = null;
    if (ev.error) emit({ kind: 'error', text: ev.error });
    if (ev.stopped) emit({ kind: 'note', text: 'Stopped.' });
    if (ev.error && resumed && !answered) {
      // Most likely the CLI no longer has the session. Without this, every later message would fail the same way.
      delete t.sessions[o.agent];
      emit({ kind: 'note', text: `${AGENT_NAMES[o.agent]} could not pick this conversation up again. Your next message starts a fresh one; it will not remember the messages above.` });
    }
    saveThread(t);
    send({ kind: 'done' });
  };

  if (t.agent && t.agent !== o.agent && t.items.length) {
    emit({ kind: 'note', text: `Switched to ${AGENT_NAMES[o.agent]}. It only knows its own part of this conversation.` });
  }
  t.agent = o.agent;
  emit({ kind: 'user', text });
  saveThread(t);

  chat = spawn(cmd, args, { cwd: ROOT, env: process.env });
  chat.stdin.on('error', () => { /* the process failed to start; 'error' below reports it */ });
  chat.stdin.end(o.agent === 'codex' ? `${context}\n\n${text}` : text);
  readline.createInterface({ input: chat.stdout }).on('line', (line) => {
    try {
      translate(JSON.parse(line), (item) => { answered ||= item.kind !== 'error'; emit(item); }, t);
    } catch { /* not an event */ }
  });
  chat.stderr.on('data', (d) => { err = (err + d).slice(-8000); });
  chat.on('error', (e) => finish({
    error: e.code === 'ENOENT' ? `${cmd} was not found. Install it, or check that it is on your login shell's PATH.` : e.message,
  }));
  chat.on('close', (code, signal) => finish({ error: code && !signal ? lastLine(err) : null, stopped: !!signal }));
});

ipcMain.handle('chat-stop', () => { if (chat) chat.kill('SIGTERM'); });

app.whenReady().then(() => {
  ROOT = findRoot();
  if (!ROOT) return app.quit();
  RUNS = path.join(ROOT, 'runs');
  PYTHON = process.env.MLAGENT_PYTHON
    || path.join(ROOT, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  win = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1000,
    minHeight: 560,
    title: 'MLAgent',
    backgroundColor: '#0d1330',   // matches --paper, so no white flash before the page paints
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  win.loadFile(path.join(__dirname, 'index.html'));
});

app.on('before-quit', () => {
  if (child) child.kill('SIGINT');
  if (chat) chat.kill('SIGTERM');
});
app.on('window-all-closed', () => app.quit());
