// VS Code colour themes: finds them on Open VSX, the open extension registry, or in a file, and turns
// each into a value for the app's own CSS variables. Only #rrggbb strings leave this module.
const { createHash } = require('node:crypto');
const { inflateRawSync } = require('node:zlib');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path').posix;

const SITE = 'https://open-vsx.org/', MB = 1024 * 1024;

// ------------------------------------------------------------------ colours, as [r, g, b]

const HEX = /^#(?:[0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/i;
const WHITE = [255, 255, 255], BLACK = [0, 0, 0];
const mix = (a, b, share) => a.map((v, i) => v + (b[i] - v) * share);
const hex = (color) => '#' + color.map((v) => Math.round(v).toString(16).padStart(2, '0')).join('');
// A theme colour as it looks on `ground`, since many are see-through.
function parse(text, ground) {
  if (typeof text !== 'string' || !HEX.test(text)) return null;
  const digits = text.length < 6 ? text.slice(1).replace(/./g, '$&$&') : text.slice(1);
  const [r, g, b, a = 255] = digits.match(/../g).map((pair) => parseInt(pair, 16));
  return mix(ground, [r, g, b], a / 255);
}
function luminance(color) {
  const [r, g, b] = color.map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
function contrast(a, b) {
  const [low, high] = [luminance(a), luminance(b)].sort((x, y) => x - y);
  return (high + 0.05) / (low + 0.05);
}
// The colour, moved toward black or white only as far as it takes to read on every ground.
function legible(color, grounds, wanted = 4.5) {
  const pole = contrast(WHITE, grounds[0]) > contrast(BLACK, grounds[0]) ? WHITE : BLACK;
  for (let share = 0; share < 1; share += 0.05) {
    const next = mix(color, pole, share);
    // Measured as it will be written, so that rounding cannot undo it.
    if (grounds.every((ground) => contrast(next.map(Math.round), ground.map(Math.round)) >= wanted)) return next;
  }
  return pole;
}

// ------------------------------------------------------------------ one theme to one palette

// The colour a theme gives a TextMate scope: the longest matching rule, and the later one of two equals.
// ponytail: rules that depend on a parent scope are skipped, except "source.python …". Match whole scope stacks if a theme looks off in the editor.
function tokenColor(rules, ...scopes) {
  for (const scope of scopes) {
    let found = null, best = 0;
    for (const rule of rules) {
      if (!HEX.test(rule.settings?.foreground)) continue;
      for (const part of [rule.scope].flat().join(',').split(',')) {
        const wanted = part.trim().replace(/^source(\.python)? /, '');
        if (wanted.length < best || !wanted || !(scope + '.').startsWith(wanted + '.')) continue;
        [found, best] = [rule.settings.foreground, wanted.length];
      }
    }
    if (found) return found;
  }
  return null;
}

const ANSI = ['black', 'red', 'green', 'yellow', 'blue', 'magenta', 'cyan', 'white'];

function palette({ colors = {}, tokenColors: rules = [] }, dark) {
  const pick = (ground, ...keys) => {
    for (const key of keys) { const color = parse(colors[key], ground); if (color) return color; }
    return null;
  };
  // VS Code's own defaults, for a theme that only colours code.
  const base = dark ? [30, 30, 30] : WHITE;
  const paper = pick(base, 'editor.background') || base;
  const isLight = (color) => contrast(BLACK, color) > contrast(WHITE, color);
  const light = isLight(paper);
  const text = pick(paper, 'editor.foreground', 'foreground') || (light ? [31, 31, 31] : [212, 212, 212]);
  // The app puts the same text on all of these, so one that clashes with it (a dark sidebar beside a light editor) is derived instead.
  const ground = (color, fallback) => (color && isLight(color) === light && contrast(color, text) >= Math.min(3, contrast(paper, text)) ? color : fallback);
  const ink = ground(pick(paper, 'sideBar.background', 'activityBar.background'), mix(paper, BLACK, light ? 0.03 : 0.2));
  const surface = ground(pick(paper, 'editorWidget.background', 'input.background', 'dropdown.background'), mix(paper, text, 0.05));
  const listed = pick(surface, 'list.hoverBackground');
  const hover = ground(listed && contrast(listed, surface) >= 1.05 ? listed : null, mix(surface, text, 0.08));
  const grounds = [paper, ink, surface, hover];
  const fg = legible(text, grounds);

  // The first colour with some life in it. Many themes keep their buttons and focus rings grey.
  const accents = ['button.background', 'activityBarBadge.background', 'focusBorder', 'textLink.foreground',
    'progressBar.background', 'badge.background', 'editorCursor.foreground']
    .map((key) => pick(paper, key)).filter((color) => color && contrast(color, paper) >= 1.5);
  const accent = accents.find((color) => Math.max(...color) - Math.min(...color) >= 50) || accents[0]
    || (light ? [81, 65, 195] : [179, 173, 255]);
  const signal = legible(accent, grounds, 5);   // a little spare, as it also sits on a tint of itself
  const button = pick(paper, 'button.background');
  const primary = button && contrast(button, paper) >= 1.3 ? button : accent;
  // Borders outline every field here, so an invisible one is replaced and a loud one is softened.
  // High contrast themes ask for loud ones.
  const border = (on, share, ...keys) => {
    const color = pick(on, 'contrastBorder', ...keys);
    if (!color || contrast(color, on) < 1.15) return mix(on, text, share);
    let soft = 0;
    if (!pick(on, 'contrastBorder')) while (contrast(mix(color, on, soft), on) > 2) soft += 0.05;
    return mix(color, on, soft);
  };
  const readable = (fallback, ...keys) => legible(pick(paper, ...keys) || parse(fallback, paper), grounds);
  const quiet = pick(paper, 'descriptionForeground');
  const terminal = pick(paper, 'terminal.background', 'panel.background') || ink;

  const found = {
    paper, surface, 'surface-hover': hover, fg, ink,
    'chat-bg': mix(paper, ink, 0.5),
    dim: legible(quiet && contrast(quiet, text) >= 1.15 ? quiet : mix(text, paper, 0.35), grounds),
    'ink-fg': legible(pick(ink, 'sideBar.foreground') || text, grounds),
    rule: border(paper, 0.17, 'panel.border', 'editorGroup.border'),
    'ink-rule': border(ink, 0.13, 'sideBar.border'),
    slate: mix(paper, text, 0.5),
    signal, 'on-signal': legible(paper, [signal]),
    primary, 'on-primary': legible(pick(primary, 'button.foreground') || WHITE, [primary]),
    amber: readable('#cca700', 'editorWarning.foreground', 'terminal.ansiYellow'),
    danger: readable('#f14c4c', 'errorForeground', 'editorError.foreground', 'terminal.ansiRed'),
    success: readable('#23a578', 'terminal.ansiGreen', 'gitDecoration.addedResourceForeground'),
    'term-bg': terminal,
    'term-fg': legible(pick(terminal, 'terminal.foreground') || text, [terminal]),
    'term-cursor': pick(terminal, 'terminalCursor.foreground', 'editorCursor.foreground') || signal,
    'term-selection': pick(terminal, 'terminal.selectionBackground', 'editor.selectionBackground') || mix(terminal, text, 0.25),
  };
  found['ink-dim'] = found.dim;
  const code = {
    keyword: ['keyword.control.flow.python', 'storage.type.function.python'], string: ['string.quoted.single.python'],
    number: ['constant.numeric.dec.python'], comment: ['comment.line.number-sign.python'],
    function: ['entity.name.function.python', 'support.function.builtin.python'],
  };
  for (const [name, scopes] of Object.entries(code)) {
    const color = parse(tokenColor(rules, ...scopes), paper);
    // Themes mean comments to recede, so code keeps a lower bar than the app's own text.
    if (color) found['code-' + name] = legible(color, [paper, surface], 3);
  }
  for (const name of ANSI) {
    const key = name[0].toUpperCase() + name.slice(1);
    for (const [variable, setting] of [[name, 'ansi' + key], ['bright-' + name, 'ansiBright' + key]]) {
      const color = pick(terminal, 'terminal.' + setting);
      if (color) found['term-' + variable] = color;
    }
  }
  const vars = Object.fromEntries(Object.entries(found).map(([name, color]) => ['--' + name, hex(color)]));
  return { light, vars: { ...vars, '--band': vars['--signal'] + '18', '--tint': vars['--signal'] + '0b' } };
}

// ------------------------------------------------------------------ theme files

// JSON with comments and trailing commas, as VS Code reads it.
function jsonc(text) {
  const outside = (pattern, from) => from.replace(new RegExp(String.raw`("(?:\\.|[^"\\])*")|` + pattern, 'g'), '$1');
  const value = JSON.parse(outside(String.raw`,(?=\s*[}\]])`, outside(String.raw`\/\/[^\n]*|\/\*[\s\S]*?\*\/`, text.replace(/^\uFEFF/, ''))));
  if (!value || typeof value !== 'object') throw new Error('This file is not a theme.');
  return value;
}

// The dictionaries, lists and strings of a TextMate theme.
function plist(text) {
  const tags = [...text.replace(/<!--[\s\S]*?-->/g, '').matchAll(/<(\/?[a-z]+\/?)[^>]*>([^<]*)/g)]
    .filter(([, tag]) => tag !== 'plist' && (tag === '/dict' || tag === '/array' || tag[0] !== '/'));
  let at = 0;
  const value = () => {
    const [, tag, body] = tags[at++] || [];
    if (tag !== 'dict' && tag !== 'array') return body;
    const items = [], end = '/' + tag;
    while (at < tags.length && tags[at][1] !== end) {
      if (tag === 'array') items.push(value());
      else { const key = tags[at++][2]; items.push([key, value()]); }
    }
    at++;
    return tag === 'array' ? items : Object.fromEntries(items);
  };
  return value() || {};
}

// A theme with everything it includes. `read` returns a file's text by its path.
function load(read, file, depth = 0) {
  if (depth > 8) throw new Error('This theme includes itself.');
  const beside = (name) => (typeof name === 'string'
    ? load(read, path.join(path.dirname(file), name.replaceAll('\\', '/')), depth + 1) : {});
  const text = read(file);
  const theme = /^\uFEFF?\s*</.test(text) ? plist(text) : jsonc(text);
  const base = beside(theme.include), linked = beside(theme.tokenColors);
  const own = [theme.tokenColors, theme.settings].find(Array.isArray) || [];
  const rules = [base.tokenColors, linked.tokenColors, own].flatMap((list) => list || []).filter((rule) => rule && typeof rule === 'object');
  // TextMate themes keep the editor's own colours in a rule without a scope.
  const plain = rules.findLast((rule) => !rule.scope && rule.settings)?.settings || {};
  return { ...theme, tokenColors: rules, colors: {
    ...plain.background && { 'editor.background': plain.background }, ...plain.foreground && { 'editor.foreground': plain.foreground },
    ...plain.caret && { 'editorCursor.foreground': plain.caret }, ...base.colors, ...linked.colors, ...theme.colors } };
}

// The files of a ZIP archive, by name.
function unzip(zip) {
  const end = zip.lastIndexOf('PK\x05\x06', undefined, 'latin1');
  if (end < 0) throw new Error('This file is not an extension package.');
  const files = new Map();
  let at = zip.readUInt32LE(end + 16);
  for (let left = zip.readUInt16LE(end + 10); left > 0; left--) {
    const [name, extra, comment] = [28, 30, 32].map((offset) => zip.readUInt16LE(at + offset));
    files.set(zip.toString('utf8', at + 46, at + 46 + name),
      { packed: zip.readUInt16LE(at + 10) !== 0, size: zip.readUInt32LE(at + 20), start: zip.readUInt32LE(at + 42) });
    at += 46 + name + extra + comment;
  }
  return (name) => {
    const file = files.get(name);
    if (!file) throw new Error(`${name} is missing from the extension.`);
    const start = file.start + 30 + zip.readUInt16LE(file.start + 26) + zip.readUInt16LE(file.start + 28);
    const data = zip.subarray(start, start + file.size);
    return (file.packed ? inflateRawSync(data, { maxOutputLength: 4 * MB }) : data).toString('utf8');
  };
}

const entry = (theme, name, from, dark) => ({ id: `${from}/${name}`, name, from, ...palette(theme, dark) });

// Every colour theme an extension package carries.
function unpack(zip) {
  const read = unzip(zip), manifest = jsonc(read('extension/package.json'));
  let words = {};
  try { words = jsonc(read('extension/package.nls.json')); } catch { /* only translated extensions have one */ }
  const say = (text) => { const word = words[/^%(.+)%$/.exec(text)?.[1]]; return String(word?.message ?? word ?? text).slice(0, 80); };
  const from = say(manifest.displayName || manifest.name), listed = manifest.contributes?.themes;
  const found = new Map();
  let failure;
  for (const theme of Array.isArray(listed) ? listed : []) {
    try {
      const made = entry(load(read, path.join('extension', theme.path)), say(theme.label || theme.id || from), from, !/^(vs|hc-light)$/.test(theme.uiTheme));
      found.set(made.id, made);
    } catch (error) { failure = error; }   // one broken file does not cost the others
  }
  if (!found.size) throw new Error(failure ? `The themes in ${from} could not be read.` : `${from} has no colour themes.`);
  return [...found.values()];
}

// ------------------------------------------------------------------ Open VSX

async function get(fetch, url, limit, seconds = 20) {
  if (typeof url !== 'string' || !url.startsWith(SITE)) throw new Error('Open VSX sent an unexpected answer.');
  let response;
  const chunks = [];
  let size = 0;
  try {
    response = await fetch(url, { signal: AbortSignal.timeout(seconds * 1000) });
    if (response.ok) for await (const chunk of response.body) {
      if ((size += chunk.length) > limit) break;
      chunks.push(chunk);
    }
  } catch { throw new Error('Open VSX could not be reached. Check your connection and try again.'); }
  if (!response.ok) throw new Error(response.status === 404 ? 'Open VSX does not have this theme.' : `Open VSX answered ${response.status}. Try again later.`);
  if (size > limit) throw new Error('This extension is too large.');
  return Buffer.concat(chunks);
}
const getJson = async (fetch, url) => JSON.parse(await get(fetch, url, 4 * MB));

async function search(fetch, query) {
  const params = new URLSearchParams({ query, category: 'Themes', sortBy: 'downloadCount', sortOrder: 'desc', size: '20' });
  const { extensions } = await getJson(fetch, `${SITE}api/-/search?${params}`);
  // The category also holds icon themes, and only the manifest tells them apart.
  const found = await Promise.all(extensions.map(async (item) => {
    try {
      const manifest = await getJson(fetch, `${item.url}/${encodeURIComponent(item.version)}/file/package.json`);
      const count = manifest.contributes?.themes?.length;
      return count ? { id: `${item.namespace}.${item.name}`, name: item.displayName || item.name, publisher: item.namespace,
        about: item.description || '', downloads: item.downloadCount || 0, count } : null;
    } catch { return null; }
  }));
  return found.filter(Boolean);
}

async function install(fetch, id) {
  const [, space, name] = /^([\w-]+)\.([\w.-]+)$/.exec(id) || [];
  if (!name) throw new Error('This is not an extension.');
  const { files } = await getJson(fetch, `${SITE}api/${space}/${name}`);
  const [zip, sum] = await Promise.all([get(fetch, files?.download, 40 * MB, 120), get(fetch, files?.sha256, 1024)]);
  if (createHash('sha256').update(zip).digest('hex') !== sum.toString().trim().split(/\s/)[0].toLowerCase()) {
    throw new Error('The download does not match its published checksum.');
  }
  return unpack(zip);
}

// A theme file or an extension package from this computer.
function open(file) {
  if (/\.vsix$/i.test(file)) return unpack(fs.readFileSync(file));
  let theme;
  try { theme = load((name) => fs.readFileSync(name, 'utf8'), file); } catch { throw new Error('This file could not be read as a VS Code theme.'); }
  if (!Object.keys(theme.colors).length && !theme.tokenColors.length) throw new Error('This file has no theme colours.');
  const name = String(theme.name || path.basename(file).replace(/\.[^.]+$/, '')).slice(0, 80);
  return [entry(theme, name, 'From a file', !/light/.test(theme.type))];
}

// ------------------------------------------------------------------ Omarchy

// Omarchy writes its current theme for VS Code, and for T3 Code with a sidebar, borders and alerts of its own.
// Reading both gives this app the same look. Every switch replaces the folder.
const desktop = () => path.join(os.homedir(), '.local/state/omarchy/current');
function omarchy() {
  const read = (name) => fs.readFileSync(path.join(desktop(), 'theme', name), 'utf8');
  try {
    const theme = load(read, 'vscode-theme.json');
    let t3 = {};
    try { t3 = jsonc(read('t3code.json')).colors || {}; } catch { /* an older Omarchy has none */ }
    const shared = { 'sideBar.background': t3.sidebar, 'sideBar.border': t3.sidebarBorder, 'panel.border': t3.border,
      errorForeground: t3.error, 'editorWarning.foreground': t3.warning };
    for (const [key, color] of Object.entries(shared)) if (HEX.test(color)) theme.colors[key] = color;
    if (!HEX.test(theme.colors['editor.background'])) return null;
    return { ...entry(theme, 'Omarchy', 'Omarchy', theme.type !== 'light'), id: 'omarchy' };
  } catch { return null; }   // not Omarchy, or between two themes
}
// Calls back with each new theme. The folder above is watched, as the theme's own is deleted on every switch.
function followOmarchy(changed) {
  let timer, last = JSON.stringify(omarchy());
  try {
    return fs.watch(desktop(), () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        const theme = omarchy(), text = JSON.stringify(theme);
        if (theme && text !== last) { last = text; changed(theme); }
      }, 100);
    }).on('error', () => { /* the theme stays as it is until the next launch */ });
  } catch { return null; }   // not Omarchy
}

module.exports = { search, install, open, omarchy, followOmarchy, contrast: (a, b) => contrast(parse(a, WHITE), parse(b, WHITE)) };
