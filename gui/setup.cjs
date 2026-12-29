// First launch on a computer without a source checkout. The app carries the mlagent package and uv;
// uv fetches Python and the locked libraries into the app's own folder. Runs live beside them
// and are never touched by an update.
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');

const PARTS = ['mlagent', 'docs', 'pyproject.toml', 'uv.lock'];   // docs holds the guide the assistant answers from
const ready = (home, version) => {
  try { return fs.readFileSync(path.join(home, 'version.txt'), 'utf8') === version; } catch { return false; }
};

// LightGBM and XGBoost look for OpenMP where Homebrew puts it. Without Homebrew, scikit-learn's own copy serves them.
function useOpenMP(root) {
  const lib = path.join(root, '.venv', 'lib');
  const python = process.platform === 'darwin' && fs.existsSync(lib) && fs.readdirSync(lib).find((name) => name.startsWith('python3'));
  if (!python) return;
  process.env.DYLD_FALLBACK_LIBRARY_PATH = [path.join(lib, python, 'site-packages', 'sklearn', '.dylibs'), '/usr/local/lib', '/usr/lib'].join(':');
}

// macOS scans every new library the first time it loads: over a minute in all. Loading them here
// proves the engine starts and keeps that wait out of the user's first click.
const WARM = `import contextlib, mlagent.cli, mlagent.persistence
mlagent.persistence.environment()
for name in ("lightgbm", "xgboost", "catboost", "optuna", "duckdb", "onnxruntime", "tokenizers", "skl2onnx", "statsmodels.api", "matplotlib.pyplot", "fastapi"):
    with contextlib.suppress(Exception): __import__(name)`;

// Runs one command. `onLine` hears the last line of its progress, which uv writes to stderr.
function step(command, args, options, onLine) {
  let said = '';
  const proc = spawn(command, args, options);
  proc.stderr.on('data', (data) => {
    said = (said + data).slice(-600);
    onLine(said.trim().split('\n').pop());
  });
  const done = new Promise((resolve, reject) => {
    proc.on('error', reject);
    proc.on('close', (code) => (code === 0 ? resolve() : reject(new Error(said.replace(/^[^]*?(?=error:|×)/, '').split(/\n\s*help:/)[0].trim() || 'Setup stopped.'))));
  });
  return { proc, done };
}

// Copies the bundled engine and installs what it needs. `onLine` hears the progress.
// `fetchOnly` stops once the libraries are installed, which is how an update gets them ahead of time.
function install(bundled, home, version, onLine, fetchOnly = false) {
  let proc, cancelled = false;
  const run = (command, args) => {
    const env = { ...process.env, UV_PROJECT_ENVIRONMENT: '.venv' };
    delete env.VIRTUAL_ENV;
    const running = step(command, args, { cwd: home, env }, onLine);
    proc = running.proc;
    return running.done;
  };
  const work = async () => {
    fs.mkdirSync(home, { recursive: true });
    fs.rmSync(path.join(home, 'version.txt'), { force: true });   // until this finishes, the next launch starts over
    for (const part of PARTS) {
      fs.rmSync(path.join(home, part), { recursive: true, force: true });
      fs.cpSync(path.join(bundled, part), path.join(home, part), { recursive: true });
    }
    const sync = ['sync', '--frozen', '--no-dev', '--managed-python', '--python', '3.12'];
    // Without a connection, what uv already downloaded is enough unless this version needs something new.
    await run(path.join(bundled, 'uv'), sync).catch((error) => {
      if (cancelled) throw error;
      return run(path.join(bundled, 'uv'), [...sync, '--offline']).catch(() => { throw error; });
    });
    if (fetchOnly) return home;
    onLine(`Checking the libraries.${process.platform === 'darwin' ? ' macOS scans each one the first time.' : ''}`);
    useOpenMP(home);
    await run(path.join(home, '.venv', 'bin', 'python'), ['-c', WARM]);
    fs.writeFileSync(path.join(home, 'version.txt'), version);
    return home;
  };
  return { done: work(), cancel: () => { cancelled = true; proc?.kill(); } };
}

const PAGE = 'data:text/html;charset=utf-8,' + encodeURIComponent(`<!doctype html><meta name="color-scheme" content="light dark"><title>MLAgent</title>
  <style>body{overflow:hidden;font:14px/1.5 system-ui;margin:0;padding:34px 38px;user-select:none}h1{font-size:19px;margin:0 0 6px}p{margin:0 0 18px;opacity:.75}
  progress{width:100%}output{display:block;margin-top:10px;font-size:12px;opacity:.7;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}</style>
  <h1>Setting up MLAgent</h1><p>Fetching Python and the machine-learning libraries. This takes a few minutes the first time.</p>
  <progress aria-label="Setting up"></progress><output role="status">Starting…</output>`);

// Returns { root, window }: the window stays open until the app's own window replaces it.
async function prepare({ BrowserWindow, dialog, bundled, home, version }) {
  if (ready(home, version)) return { root: home };
  const window = new BrowserWindow({ width: 520, height: 230, useContentSize: true, resizable: false, minimizable: false, autoHideMenuBar: true, title: 'MLAgent',
    webPreferences: { sandbox: true, contextIsolation: true } });
  window.loadURL(PAGE);
  let job, closed = false;
  window.on('closed', () => { closed = true; job?.cancel(); });
  for (;;) {
    job = install(bundled, home, version, (line) => {
      if (!closed) window.webContents.executeJavaScript(`document.querySelector('output').textContent=${JSON.stringify(line)};0`).catch(() => {});
    });
    try {
      return { root: await job.done, window };
    } catch (error) {
      if (closed) return {};
      const { response } = await dialog.showMessageBox(window, { type: 'error', buttons: ['Try again', 'Quit'], defaultId: 0, cancelId: 1,
        message: 'MLAgent could not finish setting up.', detail: `${error.message}\n\nCheck the internet connection. Your runs are not affected.` });
      if (response) { window.destroy(); return {}; }
    }
  }
}

module.exports = { step, install, prepare, ready, useOpenMP };
