// VS Code themes: reading the files, finding them on a stand-in for Open VSX, and keeping text readable.
const test = require('node:test');
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { deflateRawSync } = require('node:zlib');
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const { search, install, open, omarchy, followOmarchy, contrast } = require('../gui/themes.cjs');

// A ZIP archive with only the fields a reader needs.
function zip(files) {
  const parts = [], list = [];
  let at = 0;
  for (const [name, content] of Object.entries(files)) {
    const data = deflateRawSync(typeof content === 'string' ? content : JSON.stringify(content));
    const local = Buffer.alloc(30), entry = Buffer.alloc(46);
    local.writeUInt32LE(0x04034b50, 0); local.writeUInt16LE(name.length, 26);
    entry.writeUInt32LE(0x02014b50, 0); entry.writeUInt16LE(8, 10); entry.writeUInt32LE(data.length, 20);
    entry.writeUInt16LE(name.length, 28); entry.writeUInt32LE(at, 42);
    parts.push(local, Buffer.from(name), data); list.push(entry, Buffer.from(name));
    at += 30 + name.length + data.length;
  }
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(Object.keys(files).length, 10); end.writeUInt32LE(at, 16);
  return Buffer.concat([...parts, ...list, end]);
}
const TEXTMATE = `<?xml version="1.0"?><!DOCTYPE plist><plist version="1.0"><dict><key>name</key><string>Old</string><key>settings</key><array>
  <dict><key>settings</key><dict><key>background</key><string>#101820</string><key>foreground</key><string>#dddddd</string></dict></dict>
  <dict><key>scope</key><string>comment, string.quoted</string><key>settings</key><dict><key>foreground</key><string>#80c0a0</string></dict></dict></array></dict></plist>`;
const PACKAGE = zip({
  'extension/package.json': { displayName: 'Sample', contributes: { themes: [
    { label: '%night%', uiTheme: 'vs-dark', path: './themes/night.json' }, { label: 'Day', uiTheme: 'vs', path: './themes/day.json' },
    { label: 'Old', uiTheme: 'vs-dark', path: './themes/old.tmTheme' }, { label: 'Loop', path: './themes/loop.json' }, { label: 'Outside', path: '../../../etc/passwd' }] } },
  'extension/package.nls.json': { night: 'Night' },
  'extension/themes/base.json': `{ /* shared */ "colors": { "editor.background": "#222233", "sideBar.background": "#1a1a28", "focusBorder": "#fff0" }, // https://example.com
    "tokenColors": [{ "scope": "keyword", "settings": { "foreground": "#ff8800" } }], }`,
  'extension/themes/night.json': { include: './base.json', colors: { 'editor.foreground': '#ccccdd', 'button.background': '#8866ff80', 'terminal.ansiRed': '#f55', 'list.hoverBackground': 'red;}' },
    tokenColors: [{ scope: ['keyword.control', 'string'], settings: { foreground: '#00ccff' } }] },
  'extension/themes/day.json': { colors: { 'editor.background': '#fafafa', 'editor.foreground': '#aaaaaa', 'sideBar.background': '#101010', errorForeground: '#ffcccc' } },
  'extension/themes/old.tmTheme': TEXTMATE,
  'extension/themes/loop.json': { include: './loop.json' },
});
const SITE = 'https://open-vsx.org/api/';
const registry = (sum = createHash('sha256').update(PACKAGE).digest('hex')) => async (url) => {
  if (url.startsWith(SITE + '-/search?')) return Response.json({ extensions: ['sample', 'icons'].map((name) => ({
    namespace: 'me', name, version: '1.0.0', url: `${SITE}me/${name}`, downloadCount: 5 })) });
  if (url.endsWith('sample/1.0.0/file/package.json')) return Response.json({ contributes: { themes: [{}, {}] } });
  if (url.endsWith('icons/1.0.0/file/package.json')) return Response.json({ contributes: { iconThemes: [{}] } });
  if (url === SITE + 'me/sample') return Response.json({ files: { download: SITE + 'a.vsix', sha256: SITE + 'a.sha256' } });
  if (url === SITE + 'me/elsewhere') return Response.json({ files: { download: 'https://example.com/a.vsix', sha256: SITE + 'a.sha256' } });
  return url.endsWith('.vsix') ? new Response(PACKAGE) : url.endsWith('.sha256') ? new Response(sum) : new Response('', { status: 404 });
};

test('a search leaves out extensions without colour themes', async () => {
  assert.deepEqual((await search(registry(), 'x')).map((r) => [r.id, r.count]), [['me.sample', 2]]);
  await assert.rejects(search(async () => { throw new Error('offline'); }, 'x'), /could not be reached/);
});

test('an extension gives every theme that can be read', async () => {
  const found = await install(registry(), 'me.sample');
  assert.deepEqual(found.map((t) => [t.id, t.light]), [['Sample/Night', false], ['Sample/Day', true], ['Sample/Old', false]]);
  const [night, day, old] = found.map((t) => t.vars);
  assert.equal(night['--paper'], '#222233');          // from the included file
  assert.equal(night['--primary'], '#554499');        // half see-through over the paper
  assert.equal(night['--term-red'], '#ff5555');
  assert.equal(night['--code-keyword'], '#00ccff');   // the longer rule wins
  assert.equal(old['--paper'], '#101820');
  assert.equal(old['--code-string'], '#80c0a0');
  assert.notEqual(day['--ink'], '#101010', 'a dark sidebar would hide the text it shares with the light page');
  for (const vars of [night, day, old]) {
    for (const value of Object.values(vars)) assert.match(value, /^#([0-9a-f]{6}|[0-9a-f]{8})$/);
    for (const text of ['fg', 'dim', 'ink-fg', 'signal', 'danger', 'amber', 'success']) for (const on of ['paper', 'ink', 'surface', 'surface-hover', 'chat-bg']) {
      assert.ok(contrast(vars['--' + text], vars['--' + on]) >= 4.5, `${text} on ${on}`);
    }
    assert.ok(contrast(vars['--on-primary'], vars['--primary']) >= 4.5);
  }
});

test('a download is refused when it is altered, elsewhere or unknown', async () => {
  await assert.rejects(install(registry('0'.repeat(64)), 'me.sample'), /checksum/);
  await assert.rejects(install(registry(), 'me.elsewhere'), /unexpected answer/);
  await assert.rejects(install(registry(), 'me.missing'), /does not have this theme/);
  await assert.rejects(install(registry(), '../user'), /not an extension/);
});

test('a file from this computer opens, and one that is not a theme says so', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mlagent-themes-'));
  const file = (name, content) => { fs.writeFileSync(path.join(root, name), content); return path.join(root, name); };
  try {
    assert.equal(open(file('a.vsix', PACKAGE)).length, 3);
    assert.equal(open(file('old.tmTheme', TEXTMATE))[0].name, 'Old');
    assert.equal(open(file('My theme.json', '{"tokenColors":[{"scope":"string","settings":{"foreground":"#abcdef"}}]}'))[0].name, 'My theme');
    assert.throws(() => open(file('b.json', '{"dependencies":{}}')), /no theme colours/);
    assert.throws(() => open(file('c.json', 'hello')), /could not be read/);
    assert.throws(() => open(file('d.vsix', 'hello')), /not an extension package/);
  } finally { fs.rmSync(root, { recursive: true, force: true }); }
});

test('the Omarchy theme is read with the colours T3 Code gets, and followed through a switch', async () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'mlagent-omarchy-')), before = process.env.HOME;
  const current = path.join(home, '.local/state/omarchy/current');
  // As Omarchy does it: the whole folder is deleted, then the next one takes its name.
  const set = (type, paper, t3) => {
    const next = path.join(current, 'next-theme');
    fs.mkdirSync(next, { recursive: true });
    fs.writeFileSync(path.join(next, 'vscode-theme.json'), JSON.stringify({ type, colors: { 'editor.background': paper, 'sideBar.background': paper, 'button.background': '#6bff9e' } }));
    if (t3) fs.writeFileSync(path.join(next, 't3code.json'), JSON.stringify({ colors: t3 }));
    fs.rmSync(path.join(current, 'theme'), { recursive: true, force: true });
    fs.renameSync(next, path.join(current, 'theme'));
  };
  let watcher;
  process.env.HOME = home;
  try {
    assert.equal(omarchy(), null);
    assert.equal(followOmarchy(() => {}), null);
    set('dark', '#010603', { sidebar: '#010402', error: '{{ red }}' });
    const dark = omarchy();
    assert.deepEqual([dark.id, dark.light, dark.vars['--paper'], dark.vars['--ink'], dark.vars['--primary']], ['omarchy', false, '#010603', '#010402', '#6bff9e']);
    const switched = new Promise((done) => { watcher = followOmarchy(done); });
    set('light', '#eff1f5');
    const light = await switched;
    assert.deepEqual([light.light, light.vars['--paper']], [true, '#eff1f5']);
    set('dark', '{{ background }}');
    assert.equal(omarchy(), null, 'a theme without its colours is skipped');
  } finally { watcher?.close(); process.env.HOME = before; fs.rmSync(home, { recursive: true, force: true }); }
});
