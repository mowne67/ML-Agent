// The list above the message box. @ names a run or a dataset version, and / at the start runs a command or fills in a question.
// The message keeps the name as it reads. What each picked name stands for goes to the agent beside the message.
const picked = new Map();   // name -> { project, type, ref }
let offers = [], offer = 0;

function mentionable() {
  const runs = [...state.runs].filter((r) => r.project === project.id && r.winner), names = runs.map(runName);
  const once = (list, x) => list.indexOf(x) === list.lastIndexOf(x);
  const timed = runs.map((r, i) => (once(names, names[i]) ? names[i] : `${names[i]} · ${when(r.mtime)}`));
  return [
    ...studioState().library.map((m) => ({ name: studioName(m), type: 'dataset version', ref: m.id, detail: 'Dataset' })),
    ...runs.map((r, i) => ({ name: once(timed, timed[i]) ? timed[i] : r.dir, type: 'run', ref: r.dir, detail: `${tableName(r)} · ${headline(r).text}` })),
  ];
}

function slashCommands() {
  const go = (name, detail, run) => ({ name, detail, run }), home = state.view === 'project';
  return [
    ...starterPrompts().map((text) => ({ name: text, detail: 'Ask', text })),
    go('/run', 'Set up a new run', actions.new),
    go('/data', 'Open Data', actions.studio),
    go('/runs', 'Open Runs', () => openTool('runs')),
    go('/experiments', 'Open Experiments', actions.lab),
    go('/models', 'Open Models', actions.production),
    go('/code', 'Open Code', actions.code),
    // On Home the thread these act on is out of sight.
    ...(home ? [] : [go('/new', 'Start another thread', actions['thread-new']), go('/branch', 'Branch this thread', actions['thread-branch'])]),
    ...(home || researchId() === 'main' ? [] : [go('/rename', 'Rename this thread', actions['thread-rename'])]),
    ...(home || !chat.items.length || chat.working.has(chat.thread) ? [] : [go('/clear', 'Clear this conversation', actions['chat-new'])]),
  ];
}

// What the text up to the cursor asks for, or nothing. A name can hold spaces, so what follows @ must be part of one as it stands.
function offered(text) {
  const command = /^\/([^\n]*)$/.exec(text), mention = /(?:^|\s)@([^@\n]{0,80})$/.exec(text);
  if (command) {
    const q = command[1].toLowerCase();
    return slashCommands().filter((x) => x.name.toLowerCase().includes(q) || x.run && x.detail.toLowerCase().includes(q));
  }
  if (!mention || [...picked.keys()].some((name) => mention[1].startsWith(name))) return [];
  return mentionable().filter((x) => x.name.toLowerCase().includes(mention[1].toLowerCase())).slice(0, 8);
}

function hideOffers() {
  offers = [];
  if ($('offers').matches(':popover-open')) $('offers').hidePopover();
  chatInput.setAttribute('aria-expanded', 'false');
  chatInput.removeAttribute('aria-activedescendant');
}

function showOffers() {
  const at = chatInput.selectionStart;
  offers = at === chatInput.selectionEnd ? offered(chatInput.value.slice(0, at)) : [];
  if (!offers.length) return hideOffers();
  $('offers').innerHTML = offers.map((x, i) => `<button type="button" id="offer-${i}" role="option" tabindex="-1" data-index="${i}"><span>${esc(x.name)}</span><small>${esc(x.detail)}</small></button>`).join('');
  $('offers').showPopover();
  chatInput.setAttribute('aria-expanded', 'true');
  selectOffer(0);
}

function selectOffer(i) {
  $('offers').querySelector('[aria-selected=true]')?.removeAttribute('aria-selected');
  offer = (i + offers.length) % offers.length;
  const item = $('offer-' + offer);
  item.setAttribute('aria-selected', 'true');
  chatInput.setAttribute('aria-activedescendant', item.id);
  item.scrollIntoView({ block: 'nearest' });
}

function takeOffer(i) {
  const x = offers[i], at = chatInput.selectionStart;
  hideOffers();
  if (!x) return;
  if (x.ref) {
    picked.set(x.name, { project: project.id, type: x.type, ref: x.ref });
    chatInput.setRangeText(x.name + ' ', chatInput.value.lastIndexOf('@', at - 1) + 1, at, 'end');
  } else chatInput.value = x.text || '';
  updateGoalButton();
  chatInput.focus();
  return x.run?.();
}

// The names in a message that were picked from the list, longest first so that v1 is not found inside v10.
function mentions(text) {
  const found = [];
  for (const [name, x] of [...picked].sort((a, b) => b[0].length - a[0].length)) {
    const rest = text.replace(new RegExp('@' + RegExp.escape(name) + '(?!\\w)', 'g'), ' ');
    if (rest !== text && x.project === project.id) found.push(`@${name} is the ${x.type} ${x.ref}`);
    text = rest;
  }
  return found.length ? `Names in this message (from the app): ${found.join('; ')}.\n` : '';
}

function bindComposer() {
  chatInput.addEventListener('input', showOffers);
  chatInput.addEventListener('blur', hideOffers);
  // The list has the keys while it is open, before the box sends the message on Enter.
  chatInput.addEventListener('keydown', (e) => {
    if (!offers.length || e.isComposing) return;
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (step) selectOffer(offer + step);
    else if (e.key === 'Escape') hideOffers();
    else if (['Enter', 'Tab'].includes(e.key) && !e.shiftKey) takeOffer(offer);
    else return;
    e.preventDefault();
    e.stopImmediatePropagation();
  }, true);
  $('offers').onpointerdown = (e) => e.preventDefault();   // the box keeps the cursor
  $('offers').onclick = (e) => { const i = e.target.closest('[data-index]')?.dataset.index; if (i) takeOffer(Number(i)); };
}
