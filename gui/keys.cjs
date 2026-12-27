// API keys the app can save. The Python side reads them from .env in the engine's folder, where a value
// already in the environment wins. The page learns only whether a key is there, never the key itself.
const fs = require('node:fs');
const path = require('node:path');
const NAMES = ['KAGGLE_API_TOKEN', 'OPENAI_API_KEY'];

const file = (root) => path.join(root, '.env');
const read = (root) => { try { return fs.readFileSync(file(root), 'utf8'); } catch (error) { if (error.code === 'ENOENT') return ''; throw error; } };
// The same reading of a line as load_env in mlagent/cli.py.
const nameOf = (line) => (line.trim().startsWith('#') || !line.includes('=') ? null : line.slice(0, line.indexOf('=')).trim());

function status(root, env = process.env) {
  const saved = read(root).split(/\r?\n/).filter((line) => line.slice(line.indexOf('=') + 1).trim()).map(nameOf);
  return Object.fromEntries(NAMES.map((name) => [name, env[name] ? 'environment' : saved.includes(name) ? 'saved' : '']));
}

// An empty value removes the key. Every other line stays as it was.
function save(root, name, value) {
  if (!NAMES.includes(name)) throw new Error('Unknown key.');
  if (typeof value !== 'string' || !/^[^\s"']{0,1000}$/.test(value)) throw new Error('A key has no spaces, quotes or line breaks. Copy it again.');
  const lines = read(root).split(/\r?\n/).filter((line) => nameOf(line) !== name);
  while (lines.length && !lines.at(-1)) lines.pop();
  if (value) lines.push(`${name}=${value}`);
  fs.writeFileSync(file(root), lines.length ? lines.join('\n') + '\n' : '', { mode: 0o600 });
  fs.chmodSync(file(root), 0o600);   // the mode above is only for a new file
  return status(root);
}

module.exports = { status, save };
