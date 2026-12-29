// The Settings page. Its markup is in index.html and stays there, so what is typed survives a redraw.
// theme.js owns Appearance; renderer.js owns the pickers and connections the assistant uses.
const settingsSections = {
  general: 'General, notifications and updates', appearance: 'Appearance and VS Code themes', runs: 'Defaults for new runs', engines: 'Engines · PyTorch and text models',
  assistant: 'Assistant agent, model and permissions', connections: 'Connections and MCP servers', keys: 'API keys',
};
let settingsSection = 'general';

async function openSettings(section = settingsSection) {
  settingsSection = section;
  if (narrowWindow.matches) showChat(false);
  if (state.view === 'settings') render();
  else {
    await openTab('settings');
    $('settings').focus({ preventScroll: true });
  }
  $('settings').scrollTop = 0;
}

function renderSettings() {
  for (const el of document.querySelectorAll('#settings > section')) el.hidden = el.dataset.section !== settingsSection;
  for (const el of $('settings-nav').children) {
    if (el.dataset.section === settingsSection) el.setAttribute('aria-current', 'page');
    else el.removeAttribute('aria-current');
  }
  syncPickers();
}

function fillRunDefaults() {
  const values = runDefaults();
  for (const el of $('run-defaults').elements) {
    if (el.type === 'checkbox') el.checked = values[el.name];
    else el.value = values[el.name];
  }
}
function saveRunDefaults(values) {
  remember('mlagent.runs', values);
  // A setup without a table yet was made with the old defaults.
  for (const { form } of desks.values()) if (!form.data && !form.busy) Object.assign(form, runDefaults(), { model: '' });
}

const KEY_STATUS = { '': 'Not set', saved: 'Saved', environment: 'Set by your environment, which wins over a key saved here' };
function showKeys(status) {
  for (const form of document.querySelectorAll('.key-form')) {
    const now = status[form.dataset.key];
    form.querySelector('output').textContent = KEY_STATUS[now];
    form.querySelector('[data-action=key-remove]').hidden = now !== 'saved';
    form.elements.value.placeholder = now === 'saved' ? 'Replace the saved key' : 'Paste the key';
  }
}
async function saveKey(form, value) {
  const error = form.querySelector('.error');
  error.textContent = '';
  try {
    showKeys(await api.saveKey(form.dataset.key, value));
    form.reset();
  } catch (err) { error.textContent = errText(err); }
}

// Each kind in engines.cjs, with what it reports. Other pages read this to say what still has to be installed.
const onMac = navigator.platform.startsWith('Mac');
const ENGINES = {
  embeddings: { name: 'Text embeddings', about: 'Compares English texts by meaning instead of by the words they share, in runs, topics and search.',
    size: 'Downloads 90 MB.' },
  text: { name: 'Text models', about: 'Finds sentiment, names and labels, summarizes, translates and answers questions, and trains a language model on your own texts. Everything runs on this computer. Each job downloads its model from Hugging Face the first time, 90 MB to 1.6 GB.',
    size: `Downloads ${onMac ? 'about 160 MB and takes 800 MB' : 'up to 300 MB and takes up to 1.2 GB'} on disk, before any model.` },
  pytorch: { name: 'PyTorch', about: 'Adds dropout, batch normalization, more activations and a separate activation for each layer of a neural network.',
    size: `Downloads ${onMac ? 'about 125 MB and takes 600 MB' : 'up to 250 MB and takes up to 1 GB'} on disk.` },
};
const engines = Object.fromEntries(Object.keys(ENGINES).map((kind) => [kind, { version: '', busy: false, line: '', error: '' }]));
// The first engine a plan needs and this computer lacks.
const missingEngine = (plan) => [plan, ...(plan.members || []).map((m) => m.plan)].flatMap((p) => [p.network?.engine === 'pytorch' && 'pytorch',
  p.model === 'transformer' ? 'text' : p.encode_text === 'embeddings' && 'embeddings']).find((kind) => kind && !engines[kind].version);
const engineNote = (kind) => (engines[kind].version ? '' : `<p class="note" role="status" data-engine-note="${kind}">${ENGINES[kind].name} ${kind === 'pytorch' ? 'is' : 'are'} ${engines[kind].busy ? 'being installed.' : 'not installed yet.'}
  <button type="button" class="link" data-action="settings" data-section="engines">Open Settings</button></p>`);
function showEngine(kind, now) {
  const { name, about, size } = ENGINES[kind], row = $('engines').querySelector(`[data-kind=${kind}]`);
  engines[kind] = now;
  row.querySelector('span').innerHTML = `<b>${name} ${kind === 'embeddings' ? '' : esc(now.version)}</b><small>${about} ${now.version ? '' : size}</small>
    <small role="status">${esc(now.line)}</small><small class="error" role="alert">${esc(now.error)}</small>`;
  row.querySelector('button').textContent = now.busy ? 'Cancel' : now.version ? 'Remove' : 'Install';
  row.querySelector('button').setAttribute('aria-label', `${row.querySelector('button').textContent} ${name}`);
  for (const el of document.querySelectorAll('network-editor')) el.draw();
  for (const el of document.querySelectorAll(`[data-engine-note=${kind}]`)) el.outerHTML = engineNote(kind);
  if ($('analysis-form')) validateAnalysis($('analysis-form'));
}

function bindSettings() {
  $('engines').innerHTML = Object.keys(ENGINES).map((kind) => `<div class="setting" data-kind="${kind}"><span></span><button class="btn" data-action="engine"></button></div>`).join('');
  api.onEngine(showEngine);
  for (const kind of Object.keys(ENGINES)) api.engine('state', kind).then((now) => showEngine(kind, now));
  const runs = $('run-defaults');
  runs.elements.planner.innerHTML = studioOptions(Object.entries(PLANNERS));
  fillRunDefaults();
  runs.onsubmit = (e) => e.preventDefault();
  runs.onchange = () => {
    if (!runs.reportValidity()) return;
    saveRunDefaults(Object.fromEntries(Object.keys(RUN_DEFAULTS).map((k) => {
      const el = runs.elements[k];
      return [k, el.type === 'checkbox' ? el.checked : el.type === 'number' ? el.valueAsNumber : el.value];
    })));
  };
  for (const el of $('settings').querySelectorAll('[data-remember]')) {   // off until switched on
    el.checked = remembered(el.dataset.remember, false);
    el.onchange = () => { remember(el.dataset.remember, el.checked); renderChat(); };
  }
  $('notify').checked = remembered('mlagent.notify', true);
  $('notify').onchange = (e) => remember('mlagent.notify', e.target.checked);
  for (const form of document.querySelectorAll('.key-form')) {
    form.onsubmit = (e) => { e.preventDefault(); saveKey(form, form.elements.value.value.trim()); };
  }
  api.keys().then(showKeys).catch((err) => { document.querySelector('.key-form .error').textContent = errText(err); });
  api.version().then(({ version, updates }) => {
    $('version').textContent = 'MLAgent ' + version;
    $('update-check').hidden = !updates;
    if (!updates) $('version-note').textContent = 'This copy runs from a source folder and does not update itself.';
  });
  Object.assign(actions, {
    settings: (el) => openSettings(el?.dataset.section), 'settings-back': () => resumeTab(desk().active), tour: startTour,
    'runs-reset'() { saveRunDefaults({}); fillRunDefaults(); },
    async engine(el) {
      const { kind } = el.closest('[data-kind]').dataset, now = engines[kind];
      try { showEngine(kind, await api.engine(now.busy ? 'cancel' : now.version ? 'remove' : 'install', kind)); }
      catch (err) { showEngine(kind, { ...now, error: errText(err) }); }
    },
    'key-remove': (el) => saveKey(el.form, ''),
    async 'update-check'(el) {
      el.disabled = true;
      $('version-note').textContent = 'Checking…';
      const { problem, state: found } = await api.updateCheck();
      $('version-note').textContent = found ? `MLAgent ${found.version} is out. ${found.ready ? 'It installs when you quit.' : 'The sidebar links to the download.'}`
        : problem ? 'Could not check for updates. ' + problem : 'You have the latest version.';
      el.disabled = false;
    },
  });
}
