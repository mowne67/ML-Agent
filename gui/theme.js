// Apply the saved palette before the stylesheet paints; dark is the first-run default.
// Dark and light each remember their own theme: the app's palette, or a VS Code theme that themes.cjs
// turned into values for the variables in style.css.
// On Omarchy the app follows the desktop's theme, light or dark, until another one is chosen.
(() => {
  const root = document.documentElement;
  root.dataset.os = navigator.platform.split(' ')[0].toLowerCase();
  const el = (id) => document.getElementById(id);
  const save = (key, value) => { try { localStorage.setItem(key, value); return true; } catch { return false; } };   // storage is optional
  let mode = 'dark', themes = { installed: [], dark: null, light: null }, untouched = true;
  let omarchy = window.mlagent?.omarchy ?? null;
  try {
    untouched = localStorage.getItem('mlagent.theme') == null;
    if (localStorage.getItem('mlagent.theme') === 'light') mode = 'light';
    // ponytail: palettes are kept as they were made, so a later change to the mapping needs the theme added again.
    themes = { ...themes, ...JSON.parse(localStorage.getItem('mlagent.themes')) };
  } catch { /* an unreadable list starts over */ }
  const following = () => !!omarchy && (themes.omarchy ?? untouched);
  const current = () => (following() ? omarchy : themes.installed.find((t) => t.id === themes[mode]));

  function apply() {
    if (following()) mode = omarchy.light ? 'light' : 'dark';
    const vars = current()?.vars ?? {};
    root.dataset.theme = mode;
    for (const name of [...root.style].filter((n) => n.startsWith('--'))) root.style.removeProperty(name);
    for (const [name, value] of Object.entries(vars)) root.style.setProperty(name, value);
    const label = `Switch to ${mode === 'dark' ? 'light' : 'dark'} mode`;
    const button = el('theme-toggle');
    if (button) { button.setAttribute('aria-label', label); button.title = label; }
    window.mlagent?.setTheme?.(mode, vars['--paper'])?.catch(() => {});
    document.dispatchEvent(new Event('themechange'));
  }
  function choose(nextMode, id = following() ? 'omarchy' : themes[nextMode]) {
    mode = nextMode;
    themes.omarchy = id === 'omarchy';
    if (!themes.omarchy) themes[mode] = id;
    save('mlagent.theme', mode);
    const kept = save('mlagent.themes', JSON.stringify(themes));
    apply();
    return kept;
  }
  apply();

  // ---------------------------------------------------------------- Appearance, in Settings
  let results = [], busy = '';
  const swatch = (vars) => `<span class="theme-swatch" aria-hidden="true">${['--paper', '--ink', '--signal', '--success', '--amber']
    .map((name) => `<i style="background:${esc(vars[name])}"></i>`).join('')}</span>`;
  const own = [{ id: null, name: 'MLAgent Dark', light: false,
    vars: { '--paper': '#171923', '--ink': '#12141e', '--signal': '#b3adff', '--success': '#8acbb1', '--amber': '#edbc7a' } },
  { id: null, name: 'MLAgent Light', light: true,
    vars: { '--paper': '#ffffff', '--ink': '#f6f7fb', '--signal': '#5141c3', '--success': '#087e71', '--amber': '#926018' } }];

  function drawList() {
    const group = (title, from, list) => `<fieldset><legend>${esc(title)}${from == null ? ''
      : `<button class="link" type="button" data-action="theme-remove" data-from="${esc(from)}" aria-label="Remove ${esc(from)}">Remove</button>`}</legend>
      ${list.map((t) => { const kind = t.light ? 'light' : 'dark', on = kind === mode && t.id === (current()?.id ?? null);
        return `<label><input type="radio" name="theme" data-mode="${kind}" value="${esc(t.id ?? '')}"${on ? ' checked' : ''}>${esc(t.name)}${swatch(t.vars)}</label>`; }).join('')}</fieldset>`;
    el('theme-list').innerHTML = (omarchy ? group('Follows your desktop', null, [omarchy]) : '') + group('Built in', null, own)
      + [...Map.groupBy(themes.installed, (t) => t.from)].map(([from, list]) => group(from, from, list)).join('');
  }
  function drawResults() {
    el('theme-results').innerHTML = results.map((r) => `<li><div><b>${esc(r.name)}</b><small title="${esc(r.about)}">${esc(r.publisher)} · ${
      r.count === 1 ? '1 theme' : `${r.count} themes`} · ${Intl.NumberFormat('en', { notation: 'compact' }).format(r.downloads)} downloads</small></div>
      <button class="btn" type="button" data-action="theme-add" data-id="${esc(r.id)}" aria-label="Add ${esc(r.name)}"${busy ? ' disabled' : ''}>${busy === r.id ? 'Adding…' : 'Add'}</button></li>`).join('');
    el('theme-search').querySelector('button').disabled = !!busy;
  }
  // One request at a time. `work` returns the line to show when it is done.
  async function during(name, text, work) {
    if (busy) return;
    busy = name;
    el('theme-error').textContent = '';
    el('theme-status').textContent = text;
    drawResults();
    let done = '';
    try { done = await work() ?? ''; } catch (error) { el('theme-error').textContent = errText(error); }
    busy = '';
    el('theme-status').textContent = done;
    drawResults();
    el('theme-list').querySelector('label:has(:checked)')?.scrollIntoView({ block: 'nearest' });
  }
  function add(found) {
    if (!found.length) return '';   // the file window was closed
    const before = structuredClone(themes), beforeMode = mode, ids = new Set(found.map((t) => t.id));
    themes.installed = [...themes.installed.filter((t) => !ids.has(t.id)), ...found];
    const first = found.find((t) => t.light === (mode === 'light')) ?? found[0];
    if (!choose(first.light ? 'light' : 'dark', first.id)) {
      themes = before;
      choose(beforeMode);
      throw new Error('There is no room for this theme. Remove another one first.');
    }
    drawList();
    return `Now using ${first.name}.`;
  }

  // Heard from the start: the desktop may change while the page still loads, before there is a list to draw.
  window.mlagent?.onOmarchy?.((theme) => {
    omarchy = theme;
    if (following()) apply();
    if (document.readyState !== 'loading') drawList();
  });
  document.addEventListener('DOMContentLoaded', () => {
    apply();
    drawList();
    el('theme-toggle').addEventListener('click', () => {
      const next = mode === 'dark' ? 'light' : 'dark';
      choose(next, themes[next]);
      drawList();
    });
    el('theme-list').addEventListener('change', (e) => choose(e.target.dataset.mode, e.target.value || null));
    el('theme-search').addEventListener('submit', (e) => {
      e.preventDefault();
      const query = e.target.elements.query.value.trim();
      if (query) during('search', 'Searching…', async () => {
        results = [];
        drawResults();
        results = await window.mlagent.themeSearch(query);
        return results.length ? '' : 'No colour themes found. Try another name.';
      });
    });
    Object.assign(actions, {
      'theme-add': (button) => during(button.dataset.id, 'Downloading…', async () => add(await window.mlagent.themeInstall(button.dataset.id))),
      'theme-file': () => during('file', '', async () => add(await window.mlagent.themeOpen())),
      'theme-remove'(button) {
        themes.installed = themes.installed.filter((t) => t.from !== button.dataset.from);
        for (const kind of ['dark', 'light']) if (!themes.installed.some((t) => t.id === themes[kind])) themes[kind] = null;
        choose(mode);
        drawList();
        el('theme-list').querySelector(':checked').focus();
      },
    });
  });
})();
