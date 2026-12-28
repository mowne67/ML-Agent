// Optional training libraries. Each lives in engines/ beside the engine's code, a folder that setup.cjs
// leaves alone, so an app update keeps it. mlagent/engines.py finds it there.
const fs = require('node:fs');
const path = require('node:path');
const { step } = require('./setup.cjs');
const TORCH = 'torch==2.16.0';

function engines({ root, python, uv, onChange, check = 'import numpy, torch; print(torch.__version__, end="")' }) {
  const folder = path.join(root, 'engines', 'pytorch'), marker = path.join(folder, 'version.txt');
  let job = null, line = '', error = '';
  const state = () => {
    let version = '';
    try { version = fs.readFileSync(marker, 'utf8').trim(); } catch { /* not installed */ }
    return { version, busy: !!job, line, error };
  };
  const tell = (text) => { line = text; onChange(state()); };
  async function install() {
    let cancelled = false;
    const run = async (command, args) => {
      if (cancelled) return '';
      const env = { ...process.env };
      delete env.VIRTUAL_ENV;
      const { proc, done } = step(command, args, { cwd: root, env }, tell);
      job.proc = proc;
      let out = '';
      proc.stdout.on('data', (data) => { out += data; });
      await done;
      return out;
    };
    job = { cancel() { cancelled = true; this.proc?.kill(); } };
    error = '';
    tell('Starting…');
    try {
      fs.rmSync(folder, { recursive: true, force: true });   // what an interrupted install left
      const own = path.join(folder, 'bin', 'python');
      await run(uv, ['venv', '--python', python, folder]);
      // Without this, Linux also fetches several gigabytes of CUDA libraries. Training uses the processor.
      await run(uv, ['pip', 'install', '--python', own, ...(process.platform === 'linux' ? ['--torch-backend', 'cpu'] : []), TORCH, 'numpy']);
      if (!cancelled) tell(`Checking PyTorch.${process.platform === 'darwin' ? ' macOS scans it the first time.' : ''}`);
      const version = await run(own, ['-I', '-c', check]);
      if (!cancelled) fs.writeFileSync(marker, version);   // last, because it says the install is complete
    } catch (problem) {
      if (!cancelled) error = problem.message;
    } finally {
      job = null;
      if (!state().version) fs.rmSync(folder, { recursive: true, force: true });
      tell('');
    }
  }
  return {
    state,
    install() { if (!job && !state().version) install(); return state(); },
    cancel() { job?.cancel(); return state(); },
    remove() {
      if (job) throw new Error('Wait for the installation to finish.');
      fs.rmSync(marker, { force: true });   // first, so a removal that stops halfway does not look installed
      fs.rmSync(folder, { recursive: true, force: true });
      return state();
    },
  };
}
module.exports = { engines };
