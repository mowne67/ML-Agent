// Keep one Python worker warm for paging, sorting and exact preview-to-save handoff.
const { spawn } = require('node:child_process');
const readline = require('node:readline');

function studioWorker(root, python, moduleName = 'mlagent.studio', title = 'Data Studio') {
  let active;
  function close(folder) {
    if (!active || folder && active.folder !== folder) return;
    const worker = active;
    active = null;
    worker.proc.kill('SIGKILL');
    worker.pending?.reject(new Error(`${title} operation cancelled.`));
  }

  function start(folder) {
    const proc = spawn(python, ['-m', moduleName, folder], { cwd: root });
    const worker = { proc, folder };
    let error = '';
    proc.stderr.on('data', chunk => { error = (error + chunk).slice(-2000); });
    const fail = err => {
      if (active !== worker) return;
      worker.pending?.reject(err);
      close();
    };
    proc.on('error', fail);
    proc.stdin.on('error', fail);
    proc.on('exit', () => fail(new Error(error.trim().split('\n').pop() || `${title} stopped. Try again.`)));
    readline.createInterface({ input: proc.stdout }).on('line', line => {
      if (!worker.pending) return;
      try {
        const response = JSON.parse(line);
        if (response.error) worker.pending.reject(new Error(response.error));
        else worker.pending.resolve(response.data);
        worker.pending = null;
      } catch { fail(new Error(`Unexpected response from ${title}.`)); }
    });
    active = worker;
  }

  async function request(folder, options) {
    if (active?.pending) throw new Error(`Another ${title} operation is in progress.`);
    if (active?.folder !== folder) { close(); start(folder); }
    const worker = active;
    const timer = setTimeout(() => {
      worker.pending?.reject(new Error(`${title} timed out after 90 seconds. Try a smaller query.`));
      close();
    }, 90000);
    try {
      return await new Promise((resolve, reject) => {
        worker.pending = { resolve, reject };
        worker.proc.stdin.write(JSON.stringify(options) + '\n');
      });
    } finally { clearTimeout(timer); }
  }
  return { request, close };
}
module.exports = { studioWorker };
