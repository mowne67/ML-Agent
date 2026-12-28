// The layer editor. <network-editor value="{…}" rows="400" inputs="20" outputs="3" output="3 classes">
// redraws only itself and reports each change as a `network` event, so the page around it keeps its focus.
// policy.py and planner.py hold the limits that count. These only keep the controls inside them.
const NET_LAYERS = 8, NET_UNITS = 512;
const NET_PRESETS = { Small: [32], Balanced: [64, 32], Wide: [256], Deep: [64, 64, 64, 64] };
const NET_ACTIVATIONS = [['relu', 'ReLU'], ['tanh', 'Tanh'], ['logistic', 'Sigmoid'], ['leaky_relu', 'Leaky ReLU'], ['gelu', 'GELU'], ['silu', 'SiLU']];
const NET_BUILT_IN = NET_ACTIVATIONS.slice(0, 3);   // what scikit-learn has; the rest needs PyTorch

// Early stopping holds back a tenth of the rows. That is too few to judge by on a small table,
// and a random tenth is not allowed when rows are split by time or group.
const newNetwork = (rows = 0, structured = false) => ({ layers: NET_PRESETS.Balanced.map(units => ({ units })), activation: 'relu', early_stopping: !structured && rows >= 300 });
const usesTorch = plan => plan.network?.engine === 'pytorch' || !!plan.members?.some(m => usesTorch(m.plan));
// The same words as network_label in planner.py.
function networkText(n) {
  const own = n.layers.map(l => l.activation || n.activation);
  return [n.layers.map(l => l.units).join('-'), new Set(own).size === 1 ? own[0] : own.join('/'), ...(n.layers.some(l => l.dropout) ? ['dropout'] : []),
    ...(n.layers.some(l => l.batch_norm) ? ['batch norm'] : []), ...(n.engine === 'pytorch' ? ['PyTorch'] : [])].join(' ');
}
function validNetwork(n) {
  const deep = n?.engine === 'pytorch', known = k => (deep ? NET_ACTIVATIONS : NET_BUILT_IN).some(([name]) => name === k);
  return !!n && (deep || n.engine == null || n.engine === 'sklearn') && known(n.activation)
    && Array.isArray(n.layers) && n.layers.length > 0 && n.layers.length <= NET_LAYERS
    && n.layers.every(l => Number.isInteger(l?.units) && l.units >= 1 && l.units <= NET_UNITS
      && (deep ? (l.activation == null || known(l.activation)) && (l.dropout == null || l.dropout >= 0 && l.dropout <= .9) : !l.activation && !l.dropout && !l.batch_norm));
}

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
      } else if (el.dataset.layer && e.type === 'change') {
        const layer = this.net.layers[this.at], name = el.dataset.layer;
        const value = name === 'batch_norm' ? el.checked : name === 'dropout' ? Math.min(90, Math.max(0, Math.round(el.valueAsNumber || 0))) / 100 : el.value;
        if (value) layer[name] = value; else delete layer[name];   // unused settings stay out of the saved plan
        this.changed(`[data-layer=${name}]`);
      } else if (key === 'engine' && e.type === 'change') {
        if (el.value === 'pytorch') this.net.engine = 'pytorch';
        else {
          delete this.net.engine;
          this.net.layers = this.net.layers.map(({ units }) => ({ units }));
          if (!NET_BUILT_IN.some(([k]) => k === this.net.activation)) this.net.activation = 'relu';
        }
        this.changed('[data-set=engine]');
      } else if (key && e.type === 'change') {
        this.net[key] = el.type === 'checkbox' ? el.checked : el.value;
        this.changed(`[data-set=${key}]`);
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
    return sizes.slice(1).reduce((sum, n, i) => sum + (sizes[i] + 1 + (this.net.layers[i]?.batch_norm ? 2 : 0)) * n, 0);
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
    const deep = this.net.engine === 'pytorch';
    const activation = l => NET_ACTIVATIONS.find(([k]) => k === (l.activation || this.net.activation))[1];
    const extras = l => [...(l.batch_norm ? ['batch norm'] : []), ...(l.dropout ? ['drop ' + Math.round(l.dropout * 100) + '%'] : [])].map(t => `<small>${t}</small>`).join('');
    const outputs = Number(this.getAttribute('outputs')) || 1;
    const graph = this.querySelector('.net-graph'), scrolled = graph.scrollLeft;
    graph.innerHTML = column(inputs, 'Inputs', inputs ? '≈ ' + inputs : 'your columns')
      + layers.map((l, i) => gap(i ? layers[i - 1].units : inputs, l.units, i) + column(l.units, 'Layer ' + (i + 1), l.units + ' · ' + activation(l) + '</small>' + extras(l) + '<small>', i)).join('')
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
    const options = (list, value) => list.map(([k, name]) => `<option value="${k}" ${k === value ? 'selected' : ''}>${name}</option>`).join('');
    const layer = layers[at];
    tools.innerHTML = `<fieldset><legend>Layer ${at + 1}</legend>
        <label>Neurons<span><input type="range" data-set="units" min="1" max="${NET_UNITS}" value="${layer.units}" aria-label="Neurons in layer ${at + 1}">
          <input type="number" data-set="units" min="1" max="${NET_UNITS}" required value="${layer.units}" aria-label="Neurons in layer ${at + 1}, exact"></span></label>
        ${deep ? `<label>Activation of this layer<select data-layer="activation">${options([['', 'Same as the network'], ...NET_ACTIVATIONS], layer.activation || '')}</select></label>
        <label>Dropout, %<input type="number" data-layer="dropout" min="0" max="90" step="1" value="${Math.round((layer.dropout || 0) * 100)}"></label>
        <label class="net-check"><input type="checkbox" data-layer="batch_norm" ${layer.batch_norm ? 'checked' : ''}>Batch normalization</label>` : ''}
        <div class="actions">${button('left', '← Move', !at)}${button('right', 'Move →', at === layers.length - 1)}${button('remove', 'Remove', layers.length === 1)}</div></fieldset>
      <fieldset><legend>Whole network</legend>
        <label>Engine<select data-set="engine">${options([['sklearn', 'Built-in'], ['pytorch', 'PyTorch']], this.net.engine || 'sklearn')}</select></label>
        ${deep && !torch.version ? `<p class="note" role="status">${torch.busy ? 'PyTorch is being installed.' : 'PyTorch is not installed yet.'} <button type="button" class="link" data-action="settings" data-section="engines">Open Settings</button></p>` : ''}
        <label>Activation<select data-set="activation">${options(deep ? NET_ACTIVATIONS : NET_BUILT_IN, this.net.activation)}</select></label>
        <label class="net-check"><input type="checkbox" data-set="early_stopping" ${this.net.early_stopping ? 'checked' : ''} ${structured && !this.net.early_stopping ? 'disabled' : ''}>Stop early</label>
        <small>${structured ? 'Not available when rows are split by time or group.' : 'Holds back a tenth of the training rows and stops when they stop improving.'}</small></fieldset>
      <div class="net-foot"><span>Start from</span>${Object.keys(NET_PRESETS).map(name => button('preset', name, false, name)).join('')}<output>${total}</output></div>`;
    if (focus) this.querySelector(focus + ':not(:disabled)')?.focus({ preventScroll: true });
  }
});
