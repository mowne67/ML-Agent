// The Settings page. Its markup is in index.html and stays there, so what is typed survives a redraw.
// theme.js owns Appearance; renderer.js owns the pickers and connections the assistant uses.
const settingsSections = {
  general: 'General, notifications and updates', appearance: 'Appearance and VS Code themes', runs: 'Defaults for new runs', engines: 'Engines and PyTorch',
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

// What engines.cjs reports. The layer editor reads it too, to say what still has to be installed.
let torch = { version: '', busy: false, line: '', error: '' };
function showEngine(now) {
  torch = now;
  $('torch-name').textContent = ('PyTorch ' + now.version).trim();
  $('torch-size').textContent = now.version ? '' : `Downloads ${navigator.platform.startsWith('Mac') ? 'about 125 MB and takes 600 MB' : 'up to 250 MB and takes up to 1 GB'} on disk.`;
  $('torch-line').textContent = now.line;
  $('torch-error').textContent = now.error;
  $('torch-button').textContent = now.busy ? 'Cancel' : now.version ? 'Remove' : 'Install';
  for (const el of document.querySelectorAll('network-editor')) el.draw();
}

function bindSettings() {
  api.onEngine(showEngine);
  api.engine('state').then(showEngine);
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
    async engine() {
      try { showEngine(await api.engine(torch.busy ? 'cancel' : torch.version ? 'remove' : 'install')); }
      catch (err) { showEngine({ ...torch, error: errText(err) }); }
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
