// The layer editor. <network-editor value="{…}" rows="400" inputs="20" outputs="3" output="3 classes">
// redraws only itself and reports each change as a `network` event, so the page around it keeps its focus.
// policy.py and planner.py hold the limits that count. These only keep the controls inside them.
const NET_LAYERS = 8, NET_UNITS = 512;
const NET_PRESETS = { Small: [32], Balanced: [64, 32], Wide: [256], Deep: [64, 64, 64, 64] };
const NET_ACTIVATIONS = [['relu', 'ReLU'], ['tanh', 'Tanh'], ['logistic', 'Sigmoid']];

// Early stopping holds back a tenth of the rows. That is too few to judge by on a small table,
// and a random tenth is not allowed when rows are split by time or group.
const newNetwork = (rows = 0, structured = false) => ({ layers: NET_PRESETS.Balanced.map(units => ({ units })), activation: 'relu', early_stopping: !structured && rows >= 300 });
const networkText = n => n.layers.map(l => l.units).join('-') + ' ' + n.activation;
const validNetwork = n => !!n && Array.isArray(n.layers) && n.layers.length > 0 && n.layers.length <= NET_LAYERS
  && n.layers.every(l => Number.isInteger(l?.units) && l.units >= 1 && l.units <= NET_UNITS)
  && NET_ACTIVATIONS.some(([k]) => k === n.activation);

// Inputs after encoding, as near as the profile can tell: a fold can miss a rare category.
function networkInputs(profile, plan) {
  const steps = [...(profile.features?.steps || []), ...(plan.features || [])];
  const unused = new Set([...plan.drop_columns, ...steps.filter(s => s.derived_only).map(s => s.column)]);
  const width = Object.entries(profile.columns).filter(([c]) => !unused.has(c))
    .reduce((n, [, i]) => n + (i.dtype === 'categorical' && plan.encode_categorical === 'onehot' ? i.n_unique : 1), steps.length);
  return Math.min(width, profile.features?.keep || width);
}
function networkEditor(plan, profile) {
  const classes = profile.classes?.length;
  const outputs = classes > 2 ? classes : 1;   // two classes share one unit
  return `<network-editor value="${esc(JSON.stringify(plan.network))}" inputs="${networkInputs(profile, plan)}" outputs="${outputs}"
    output="${classes ? classes + ' classes' : '1 number'}" ${profile.structured_split ? 'structured' : ''}></network-editor>`;
}

customElements.define('network-editor', class extends HTMLElement {
  connectedCallback() {
    if (this.net) return;
    this.net = JSON.parse(this.getAttribute('value'));
    this.at = 0;
    this.onclick = e => {
      const el = e.target.closest('[data-net]');
      if (!el) return;
      const { net: action, i } = el.dataset, layers = this.net.layers;
      if (action === 'select') { this.at = Number(i); this.draw(`[data-net=select][data-i="${i}"]`); return; }
      if (action === 'preset') { this.net.layers = NET_PRESETS[i].map(units => ({ units })); this.at = 0; }
      if (action === 'add') {
        // Start as wide as the layer before it.
        layers.splice(Number(i), 0, { ...layers[Math.max(0, i - 1)] });
        this.at = Number(i);
      }
      if (action === 'remove') { layers.splice(this.at, 1); this.at = Math.min(this.at, layers.length - 1); }
      if (action === 'left') this.move(this.at, this.at - 1);
      if (action === 'right') this.move(this.at, this.at + 1);
      this.changed(['add', 'remove'].includes(action) ? `[data-net=select][data-i="${this.at}"]` : `[data-net="${action}"]${i == null ? '' : `[data-i="${i}"]`}`);
    };
    // The page listens for these too, and would take them for a setting of its own.
    this.oninput = this.onchange = e => {
      e.stopPropagation();
      const el = e.target, key = el.dataset.set;
      if (key === 'units') {
        const units = Math.round(Number(el.value));
        // Typing passes through empty and oversized numbers. Leaving the box settles them.
        if (e.type === 'input' && !(units >= 1 && units <= NET_UNITS)) return;
        this.net.layers[this.at].units = Math.min(NET_UNITS, Math.max(1, units));
        if (e.type === 'change') el.value = this.net.layers[this.at].units;
        this.changed('', el);
      } else if (key && e.type === 'change') {
        this.net[key] = el.type === 'checkbox' ? el.checked : el.value;
        this.changed('');
      }
    };
    this.ondragstart = e => {
      this.dragged = Number(e.target.closest('[draggable]')?.dataset.i);
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', '');
    };
    this.ondragover = e => { if (this.dragged >= 0 && e.target.closest('[draggable]')) e.preventDefault(); };
    this.ondrop = e => {
      const to = e.target.closest('[draggable]');
      if (!(this.dragged >= 0) || !to) return;
      e.preventDefault();
      this.move(this.dragged, Number(to.dataset.i));
      this.changed(`[data-net=select][data-i="${to.dataset.i}"]`);
    };
    this.ondragend = () => { this.dragged = -1; };
    this.innerHTML = '<div class="net-body"><div class="net-graph"></div><div class="net-tools"></div></div>';
    this.draw();
  }

  move(from, to) {
    const layers = this.net.layers;
    if (to < 0 || to >= layers.length) return;
    layers.splice(to, 0, ...layers.splice(from, 1));
    this.at = to;
  }

  changed(focus, editing) {
    this.setAttribute('value', JSON.stringify(this.net));
    this.draw(focus, editing);
    this.dispatchEvent(new CustomEvent('network', { bubbles: true, detail: structuredClone(this.net) }));
  }

  weights() {
    const sizes = [Number(this.getAttribute('inputs')), ...this.net.layers.map(l => l.units), Number(this.getAttribute('outputs'))];
    return sizes.slice(1).reduce((sum, n, i) => sum + (sizes[i] + 1) * n, 0);
  }

  // `focus` finds the control to return to. The slider or number box being edited stays in place.
  draw(focus, editing) {
    const { layers } = this.net, at = this.at, inputs = Number(this.getAttribute('inputs'));
    // More units draw more dots, on a log scale: 4 for 16, 9 for 512.
    const dots = n => Math.min(n || 6, Math.max(3, Math.round(Math.log2(n || 64))), 10);
    const ys = n => Array.from({ length: dots(n) }, (_, i) => 60 + (i - (dots(n) - 1) / 2) * 11);
    const column = (n, title, text, i) => {
      const inner = `<svg viewBox="0 0 24 120" aria-hidden="true">${ys(n).map(y => `<circle cx="12" cy="${y}" r="4"/>`).join('')}</svg><b>${title}</b><small>${text}</small>`;
      return i == null ? `<div class="net-end">${inner}</div>`
        : `<button type="button" class="net-layer" draggable="true" data-net="select" data-i="${i}" aria-pressed="${i === at}" aria-label="Layer ${i + 1}, ${n} neurons">${inner}</button>`;
    };
    const full = layers.length >= NET_LAYERS;
    const gap = (a, b, i) => `<div class="net-gap"><svg viewBox="0 0 56 120" preserveAspectRatio="none" aria-hidden="true"><path d="${
      ys(a).flatMap(y => ys(b).map(z => `M0 ${y}L56 ${z}`)).join('')}"/></svg>
      <button type="button" data-net="add" data-i="${i}" aria-label="Add a layer ${i ? 'after layer ' + i : 'before layer 1'}" title="${full ? `Up to ${NET_LAYERS} layers` : 'Add a layer here'}" ${full ? 'disabled' : ''}>+</button></div>`;
    const activation = NET_ACTIVATIONS.find(([k]) => k === this.net.activation)[1];
    const outputs = Number(this.getAttribute('outputs')) || 1;
    const graph = this.querySelector('.net-graph'), scrolled = graph.scrollLeft;
    graph.innerHTML = column(inputs, 'Inputs', inputs ? '≈ ' + inputs : 'your columns')
      + layers.map((l, i) => gap(i ? layers[i - 1].units : inputs, l.units, i) + column(l.units, 'Layer ' + (i + 1), l.units + ' · ' + activation, i)).join('')
      + gap(layers.at(-1).units, outputs, layers.length) + column(outputs, 'Output', esc(this.getAttribute('output') || 'prediction'));
    graph.scrollLeft = scrolled;
    const total = inputs ? `≈ ${this.weights().toLocaleString()} weights` : '';
    const tools = this.querySelector('.net-tools');
    if (editing) {
      for (const el of tools.querySelectorAll('[data-set=units]')) if (el !== editing) el.value = layers[at].units;
      tools.querySelector('output').textContent = total;
      return;
    }
    const button = (action, text, off = false, i) => `<button type="button" class="btn" data-net="${action}" ${i ? `data-i="${i}"` : ''} ${off ? 'disabled' : ''}>${text}</button>`;
    const structured = this.hasAttribute('structured');
    tools.innerHTML = `<fieldset><legend>Layer ${at + 1}</legend>
        <label>Neurons<span><input type="range" data-set="units" min="1" max="${NET_UNITS}" value="${layers[at].units}" aria-label="Neurons in layer ${at + 1}">
          <input type="number" data-set="units" min="1" max="${NET_UNITS}" required value="${layers[at].units}" aria-label="Neurons in layer ${at + 1}, exact"></span></label>
        <div class="actions">${button('left', '← Move', !at)}${button('right', 'Move →', at === layers.length - 1)}${button('remove', 'Remove', layers.length === 1)}</div></fieldset>
      <fieldset><legend>Whole network</legend>
        <label>Activation<select data-set="activation">${NET_ACTIVATIONS.map(([k, name]) => `<option value="${k}" ${k === this.net.activation ? 'selected' : ''}>${name}</option>`).join('')}</select></label>
        <label class="net-check"><input type="checkbox" data-set="early_stopping" ${this.net.early_stopping ? 'checked' : ''} ${structured && !this.net.early_stopping ? 'disabled' : ''}>Stop early</label>
        <small>${structured ? 'Not available when rows are split by time or group.' : 'Holds back a tenth of the training rows and stops when they stop improving.'}</small></fieldset>
      <div class="net-foot"><span>Start from</span>${Object.keys(NET_PRESETS).map(name => button('preset', name, false, name)).join('')}<output>${total}</output></div>`;
    if (focus) this.querySelector(focus + ':not(:disabled)')?.focus({ preventScroll: true });
  }
});
