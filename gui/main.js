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
  let err = '';
  const send = (ev) => win && !win.isDestroyed() && win.webContents.send('run-event', ev);
  readline.createInterface({ input: child.stdout }).on('line', (line) => {
    try { send(JSON.parse(line)); } catch { /* a stray print is not an event */ }
  });
  child.stderr.on('data', (d) => { err = (err + d).slice(-8000); });
  child.on('error', (e) => { err = `could not start ${PYTHON}: ${e.message}`; });
  child.on('close', (code) => {
    child = null;
    send({ event: 'exit', code, message: code ? lastLine(err) : null, dir: name });
  });
  return { dir: name };
});

// SIGINT becomes KeyboardInterrupt in Python, which the controller turns into "stop and keep best".
ipcMain.handle('stop-run', () => { if (child) child.kill('SIGINT'); });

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
        };
      } catch {
        return null;
      }
    })
    .filter(Boolean)
    .sort((a, b) => b.mtime - a.mtime);
});

ipcMain.handle('read-run', (_e, dir) => JSON.parse(fs.readFileSync(path.join(insideRuns(dir), 'run.json'), 'utf8')));
ipcMain.handle('open-report', (_e, dir) => shell.openPath(path.join(insideRuns(dir), 'report.md')));
ipcMain.handle('reveal', (_e, dir) => shell.showItemInFolder(path.join(insideRuns(dir), 'run.json')));

app.whenReady().then(() => {
  ROOT = findRoot();
  if (!ROOT) return app.quit();
  RUNS = path.join(ROOT, 'runs');
  PYTHON = process.env.MLAGENT_PYTHON
    || path.join(ROOT, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  win = new BrowserWindow({
    width: 1240,
    height: 860,
    minWidth: 760,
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

app.on('before-quit', () => { if (child) child.kill('SIGINT'); });
app.on('window-all-closed', () => app.quit());
