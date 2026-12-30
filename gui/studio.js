// A project's Studio holds the current snapshot and page. Only the worker sees the full table.
const studioSections = ['Table', 'Columns', 'Quality', 'Correlations', 'Transform', 'SQL', 'Versions'];
const operations = { deduplicate: 'Remove duplicate rows', drop_missing: 'Remove rows with missing values',
  drop: 'Drop column', rename: 'Rename column', fill: 'Fill missing values with a constant', trim: 'Trim whitespace', number: 'Convert text to numbers' };
const newStudio = (library = []) => ({ library, busy: false, error: '', section: 'Table' });
const studioState = () => desk().studio ??= newStudio();
function latestVersions(library) {
  const seen = new Set();
  return library.filter(m => !seen.has(m.family) && seen.add(m.family));
}
function openStudioVersion(id) {
  openTab('studio');
  return studioRequest({action: 'open', id});
}
// A run can outlive the dataset version it trained on. A moved run may use one of another project.
const versionGone = path => /[\\/]\.workspace[\\/]datasets[\\/]/.test(path)
  && ![...desks.values()].some(d => d.studio?.library.some(m => m.path === path));
const studioName = m => `${m.name} · v${m.version}`;
const studioNum = v => v == null ? '—' : v.toLocaleString(undefined, { maximumSignificantDigits: 6 });
const studioCols = d => d.stats.columns.map(c => c.name);
const studioNumeric = d => d.stats.columns.filter(c => c.min != null).map(c => c.name);
const studioOptions = (items, selected) => items.map(([value, text]) =>
  `<option value="${esc(value)}" ${value === selected ? 'selected' : ''}>${esc(text)}</option>`).join('');
const columnOptions = (d, selected) => studioOptions(studioCols(d).map(c => [c, c]), selected);
const studioVersions = (d, selected) => studioOptions(d.library.map(m =>
  [m.id, studioName(m) + ' · ' + when(m.created)]), selected);

function studioContext() {
  const d = studioState();
  if (!d.meta) return 'Data Studio library';
  const columns = d.stats.columns.slice(0, 60).map(c => [c.name, c.dtype, c.missing, c.unique, c.outliers]);
  return `Data Studio, ${d.section}. ${studioName(d.meta)}, ${d.stats.rows} rows, ${d.stats.duplicates} duplicate rows. Columns [name, type, missing, distinct, IQR outliers]: ${JSON.stringify(columns).slice(0, 3600)}. SQL table is named data. Do not modify snapshots.`;
}

function adoptSnapshot(d, result) {
  Object.assign(d, result, { section: 'Table', filter: {}, preview: null, matrix: null, other: '', diff: null, connect: null,
    recipe: { op: 'deduplicate', column: result.stats.columns[0].name, value: '' },
    sql: 'SELECT *\nFROM data\nLIMIT 100', selected: result.stats.columns[0].name });
  d.corrNames = studioNumeric(d).slice(0, 16);
}

async function studioRequest(options) {
  const d = studioState(), owner = project.id;
  if (d.busy) return;
  const target = threadOwner();
  d.busy = options.action;
  d.error = '';
  const active = () => project.id === owner && state.view === 'studio';
  const left = main.querySelector('.sheet')?.scrollLeft || 0;
  if (active()) render();
  try {
    const result = await api.studio(owner, { id: d.meta?.id, ...options });
    switch (options.action) {
      case 'page':
        d.page = result;
        d.filter = { ...options };
        delete d.filter.action;
        d.section = 'Table';
        break;
      case 'correlation': d.matrix = result; break;
      case 'preview': d.preview = result; break;
      case 'diff': d.diff = { ...result, other: options.other }; break;
      default:
        adoptSnapshot(d, result);
        updateFocus({data:d.meta.id},target);
        if (['import','save','connect'].includes(options.action)) recordWork('data', d.meta.id, studioName(d.meta)+' · '+plural(d.stats.rows,'row'),target);
    }
  } catch (err) {
    d.error = errText(err);
  } finally {
    d.busy = false;
    if (project.id === owner && state.view === 'project') paintHome();
    if (active()) {
      render();
      const sheet = main.querySelector('.sheet');
      if (sheet && options.action === 'page') sheet.scrollLeft = left;
      if (d.error) main.querySelector('.studio-error')?.scrollIntoView({ block: 'nearest' });
    }
  }
}

// Runs load their table as they start, so one that waits still needs it.
const trainingOn = paths => [state.live?.running && state.live, ...state.queued].some(r => r && paths.has(r.data));

async function deleteVersions(list) {
  const owner = project, d = studioState();
  const paths = new Set(list.map(m => m.path)), name = list.length > 1 ? `all ${list.length} versions of “${list[0].name}”` : `“${studioName(list[0])}”`;
  if (d.busy || state.form.busy) return alert('Wait for the current step to finish.');
  if (trainingOn(paths)) return alert('A run is training on this data or waiting to. Stop it or remove it from the queue first.');
  const used = state.runs.filter(r => paths.has(r.data)).length;
  const scheduled = [...Object.values(schedules), ...scoring].some(s => paths.has(s.data));
  const kept = d.library.some(m => m.family === list[0].family && !paths.has(m.path));
  if (!confirm([`Move ${name} to the Trash?`,
    kept && 'Other versions keep their own copy of the rows.',
    used && `${plural(used, 'run')} trained on this data. Their models and scores stay, but they can no longer be resumed, forked or checked against its rows.`,
    scheduled && 'Schedules that read it stop.',
    'To undo this, put the folder back and reopen MLAgent.'].filter(Boolean).join(' '))) return;
  d.busy = 'delete';
  d.error = '';
  render();
  try {
    await api.trashDatasets(owner.id, list.map(m => m.id));
    // Every thread can have the version open or in a run setup, also in another project that a run on it was moved to.
    for (const s of [...desks.values()].flatMap(k => [k, ...(k.threadDrafts?.values() || [])])) {
      if (s.studio) {
        const library = s.studio.library.filter(m => !paths.has(m.path));
        if (paths.has(s.studio.meta?.path)) s.studio = newStudio(library);
        else if (library.length < s.studio.library.length) Object.assign(s.studio, { library, diff: null, other: '', preview: null });
      }
      if (paths.has(s.form?.data)) s.form = newForm();
      if (paths.has(s.previousSetup?.data)) s.previousSetup = null;
    }
    state.form = desk().form;
    if (scheduled) refreshSchedules();
  } catch (err) { d.error = errText(err); }
  d.busy = false;
  if (project === owner) render();
}

function importStudio(source) {
  const d = studioState();
  if (source && !d.busy) return studioRequest({ action: 'import', source });
}

function renderStudio() {
  const d = studioState();
  const m = d.meta;
  const head = `<header class="studio-title"><div><h1>Data Studio</h1>
    ${m ? `<p>${plural(m.rows, 'row')} · ${plural(m.columns.length, 'column')} · ${d.stats.missing.toLocaleString()} missing cells</p>` : '<p>Project datasets and saved versions</p>'}</div>
    <div class="actions">${m ? '<button class="btn" data-action="library">All datasets</button>' : ''}
    <button class="btn ${m ? '' : 'primary'}" data-action="studio-pick">${icon('upload')} Import file</button>
    ${m ? '<button class="btn primary" data-action="studio-train">Train on v' + m.version + '</button>' : ''}</div></header>`;
  const status = d.busy ? `<div role="status" class="studio-status"><span class="busy">${({ import: 'Profiling dataset', open: 'Opening version', page: 'Reading rows', correlation: 'Calculating correlations', preview: 'Preparing preview', save: 'Saving version', diff: 'Comparing versions', connect: 'Reading the source', refresh: 'Reading the source', delete: 'Moving to the Trash' })[d.busy]}…</span>
    ${d.busy === 'delete' ? '' : '<button class="link" data-action="studio-cancel">Cancel</button>'}</div>` : '';
  const error = d.error ? `<p class="error studio-error" role="alert">${esc(d.error)}</p>` : '';
  return `<div class="studio">${status}${error}<div ${d.busy ? 'inert' : ''}>${head}${m ? studioDocument(d) : studioLibrary(d)}</div></div>`;
}

const studioSources = { postgres: ['PostgreSQL', 'postgresql://user:password@host:5432/database'], mysql: ['MySQL', 'host=localhost user=me password=… database=shop'],
  sqlite: ['SQLite file', '/path/to/data.sqlite'], duckdb: ['DuckDB file', '/path/to/data.duckdb'], s3: ['S3 object', 's3://bucket/folder/table.parquet'] };
function studioConnect(d) {
  const c = d.connect || {}, kind = c.kind || 'postgres', field = (name, label, extra = '') =>
    `<label>${label}<input name="${name}" value="${esc(c[name] ?? '')}" autocomplete="off" spellcheck="false" ${extra}></label>`;
  return `<details class="studio-connect" ${d.connect ? 'open' : ''}><summary>Connect a database or bucket</summary>
    <form id="studio-connect"><label>Source<select name="kind" data-studio="connect-kind">${studioOptions(Object.entries(studioSources).map(([k,[label]]) => [k,label]), kind)}</select></label>
    ${field('target', kind === 's3' ? 'Address' : ['sqlite','duckdb'].includes(kind) ? 'File' : 'Connection', `required placeholder="${esc(studioSources[kind][1])}" ${['postgres','mysql'].includes(kind) ? 'type="password"' : ''}`)}
    ${kind === 's3' ? field('key', 'Access key ID', 'placeholder="Leave empty for a public object"') + field('secret', 'Secret access key', 'type="password"') + field('region', 'Region', 'placeholder="us-east-1"') : ''}
    <label>Query<textarea name="sql" rows="3" spellcheck="false" ${kind === 's3' ? '' : 'required'} placeholder="${kind === 's3' ? 'Optional. Defaults to every row of the object.' : 'SELECT * FROM orders'}">${esc(c.sql ?? '')}</textarea></label>
    ${field('name', 'Dataset name', 'maxlength="80" placeholder="Optional"')}
    <button class="btn primary">Import query result</button>
    <p class="studio-note">The connection and keys are used once and never saved. The query is. ${hint('Reads up to 1,000,000 rows through a read-only DuckDB connection. The first use of a source downloads its DuckDB extension.')}</p></form></details>`;
}

function studioDiff(d) {
  const c = d.diff, moved = c.changes.filter(x => x.shift >= .005 || Math.abs(x.missing - x.prior) >= .005).slice(0, 20);
  return `<article class="version-entry"><strong>From ${esc(studioName(d.library.find(m => m.id === c.other)))} to ${esc(studioName(d.meta))}</strong>
    <p>Rows ${c.rows[0].toLocaleString()} → ${c.rows[1].toLocaleString()}${c.added.length ? ' · Added ' + esc(c.added.join(', ')) : ''}${c.removed.length ? ' · Removed ' + esc(c.removed.join(', ')) : ''}
    ${c.retyped.length ? ' · Retyped ' + esc(c.retyped.map(r => r.name + ' ' + r.before + ' → ' + r.after).join(', ')) : ''}</p>
    ${moved.length ? `<div class="prod-drift"><div><b>Column</b><b>Shift</b><b>Missing · before → now</b></div>${moved.map(x =>
      `<div><span>${esc(x.name)}</span><span><meter min="0" max="1" value="${x.shift}"></meter> ${prodPct(x.shift)}</span><span>${prodPct(x.prior)} → ${prodPct(x.missing)}</span></div>`).join('')}</div>
      <p class="studio-note">Shift is the share of rows that moved.</p>`
      : '<p class="dim">No shared column changed its distribution.</p>'}</article>`;
}

function studioLibrary(d) {
  const latest = latestVersions(d.library);
  const recent = [...new Set(projectRuns().map(r => r.data).filter(p => p && !versionGone(p) && !d.library.some(m => m.path === p || m.recipe.source === p)))];
  return `<section class="studio-drop" data-drop="studio">
    ${icon('table')}<div><h2>Drop a table to create a snapshot</h2><p>CSV, Parquet or Excel · First worksheet · Up to 500 MB</p></div>
    <select aria-label="Import a sample" data-studio="sample"><option value="">Try a sample…</option><option value="wine">Wine</option><option value="diabetes">Diabetes</option><option value="breast_cancer">Breast cancer</option></select>
    </section>
    <h2>Saved datasets</h2>
    ${latest.map(m => `<button class="recent" data-action="studio-open" data-id="${esc(m.id)}">
      <span>${esc(m.name)}<small>Version ${m.version}</small></span><span>${plural(m.rows, 'row')}<small>${plural(m.columns.length, 'column')}</small></span>
      <span>${esc(when(m.created))}<small>Open →</small></span></button>`).join('') || '<p class="dim">Nothing saved yet.</p>'}
    ${recent.length ? '<h2>Import from project runs</h2>' + recent.map(p => `<button class="btn source-file" title="${esc(p)}" data-action="studio-import" data-source="${esc(p)}">${icon('table')}${esc(basename(p))}</button>`).join('') : ''}
    ${studioConnect(d)}
    <p class="studio-note">Keep your final test data out of here.</p>`;
}

function studioDocument(d) {
  const content = { Table: studioTable, Columns: studioProfile, Quality: studioQuality, Correlations: studioCorrelations,
    Transform: studioTransform, SQL: studioTransform, Versions: studioHistory };
  return `<div class="version-picker">${icon('table')}<select aria-label="Dataset version" data-studio="version">${studioVersions(d, d.meta.id)}</select></div>
    <nav class="studio-sections" aria-label="Data Studio tools">${studioSections.map(section =>
      `<button data-action="studio-section" data-section="${section}" aria-pressed="${section === d.section}">${section}</button>`).join('')}</nav>
    ${content[d.section](d)}`;
}

function spark(c) {
  const max = Math.max(1, ...c.bars);
  return `<span class="distribution">${c.bars.map((v, i) =>
    `<i title="${esc(c.labels[i])} · ${plural(v, 'row')}" style="height:${100*v/max}%"></i>`).join('')}</span>`;
}

function sheet(stats, page, filter = null) {
  return `<div class="sheet"><table><thead><tr><th>#</th>${stats.columns.map(c => {
    const attr = filter ? `data-action="studio-sort" data-col="${esc(c.name)}"` : 'disabled';
    return `<th><button ${attr} title="${esc(c.name)}"><b>${esc(c.name)} ${filter?.sort === c.name ? (filter.desc ? '↓' : '↑') : ''}</b>
      <small>${esc(c.dtype)} ${c.missing ? '· ' + c.missing + ' missing' : ''}</small>${spark(c)}</button></th>`;
  }).join('')}</tr></thead><tbody>${page.rows.map(row => '<tr>' + row.map(v =>
    v === null ? '<td class="null-cell">NULL</td>' : `<td title="${esc(v)}">${esc(v)}</td>`).join('') + '</tr>').join('')}</tbody></table>
    ${page.rows.length ? '' : '<p class="studio-note">No rows match.</p>'}</div>`;
}

function studioTable(d) {
  const f = d.filter, p = d.page;
  return `<form id="studio-search" class="studio-tools">
    <input type="search" name="search" aria-label="Search rows" placeholder="Search rows…" value="${esc(f.search)}">
    <button class="btn">Find</button>
    ${f.filter || f.search || f.sort ? `<button class="link" type="button" data-action="studio-clear">Clear ${esc(f.filter || 'view')} ${esc(f.column)}</button>` : ''}
    <span class="pager">${p.total ? p.offset+1 : 0}–${p.offset+p.rows.length} of ${p.total.toLocaleString()}
    <button type="button" class="btn" data-action="studio-page" data-offset="${p.offset-50}" aria-label="Previous rows" ${!p.offset ? 'disabled' : ''}>‹</button>
    <button type="button" class="btn" data-action="studio-page" data-offset="${p.offset+50}" aria-label="Next rows" ${p.offset+p.rows.length >= p.total ? 'disabled' : ''}>›</button></span>
    </form>${sheet(d.stats, p, f)}<p class="studio-note">Select a header to sort. ${hint('The small charts cover the whole version. Cells show up to 300 characters.')}</p>`;
}

function studioProfile(d) {
  const c = d.stats.columns.find(c => c.name === d.selected);
  const values = [['Distinct', c.unique], ['Missing', c.missing], ['Minimum', c.min], ['Median', c.median], ['Mean', c.mean], ['Maximum', c.max], ['Std. deviation', c.std]];
  return `<section class="profile-layout"><div class="column-index">${d.stats.columns.map(x =>
    `<button data-action="studio-profile" aria-pressed="${x === c}" data-col="${esc(x.name)}"><span>${esc(x.name)}<small>${esc(x.dtype)}</small></span>${spark(x)}</button>`).join('')}</div>
    <div class="column-detail"><h2>${esc(c.name)}</h2><p class="dim">${esc(c.dtype)} · ${plural(d.stats.rows, 'row')}</p>
    <dl>${values.filter(([,v]) => v !== undefined).map(([k,v]) => `<div><dt>${k}</dt><dd>${studioNum(v)}</dd></div>`).join('')}</dl>
    <h3>${c.min == null ? 'Most frequent values' : 'Distribution'}</h3>
    ${c.bars.map((v,i) => `<div class="frequency"><span title="${esc(c.labels[i])}">${esc(c.labels[i])}</span><i style="width:${100*v/Math.max(...c.bars,1)}%"></i><span>${v.toLocaleString()}</span></div>`).join('') || '<p>No non-missing values.</p>'}</div></section>`;
}

const blanksNote = (c, n) => `${esc(c)}: ${plural(n, 'blank cell')} ${n === 1 ? 'counts' : 'count'} as missing.`;
function studioQuality(d) {
  const s = d.stats;
  const count = (type, n, col) => n ? `<button class="link" data-action="studio-filter" data-filter="${type}" ${col ? 'data-col="' + esc(col) + '"' : ''}>${n.toLocaleString()}</button>` : '0';
  return `<h2>Data quality ${hint('Select a count to see its rows. Duplicate groups include the first occurrence. Outliers fall beyond 1.5 times the interquartile range from either quartile.')}</h2>
    <p class="quality-sum">${count('missing', s.missing)} missing cells · ${count('duplicates', s.duplicates)} duplicate rows beyond the first · ${s.columns.filter(c => c.unique === 1).length} constant columns</p>
    ${Object.entries(s.blanks || {}).map(([c, n]) => `<p class="note">${blanksNote(c, n)}</p>`).join('')}
    <div class="sheet"><table class="quality"><thead><tr><th>Column</th><th>Distinct</th><th>Missing</th><th>Infinite</th><th>Outliers</th><th>Check</th></tr></thead><tbody>
    ${s.columns.map(c => `<tr><td>${esc(c.name)}</td><td>${c.unique}</td><td>${count('missing',c.missing,c.name)}</td><td>${count('infinite',c.infinite,c.name)}</td><td>${count('outliers',c.outliers,c.name)}</td>
      <td>${c.numbers_as_text ? `Numbers kept as text <button class="link" data-action="studio-number" data-col="${esc(c.name)}">Convert…</button>` : !c.unique ? 'Empty' : c.unique === 1 ? 'Constant' : c.unique === s.rows ? 'All unique' : '—'}</td></tr>`).join('')}</tbody></table></div>`;
}

function studioCorrelations(d) {
  const names = studioNumeric(d);
  if (names.length < 2) return '<p>At least two numeric columns are needed.</p>';
  const label = i => String(i+1).padStart(2,'0');
  return `<div class="studio-tools"><h2>Pearson correlation</h2><span class="scale">−1 <i></i> +1</span></div>
    <details class="corr-picker"><summary>Choose columns · ${d.corrNames.length} selected</summary>
    ${names.map(n => `<label><input type="checkbox" data-studio="correlate" value="${esc(n)}" ${d.corrNames.includes(n) ? 'checked' : ''}> ${esc(n)}</label>`).join('')}
    <button class="btn" data-action="studio-matrix">Calculate</button></details>
    <p class="studio-note" id="corr-note">Hover over a cell to see its pair.</p>
    ${d.matrix ? `<div class="sheet"><table class="heat"><thead><tr><th></th>${d.corrNames.map((n,i) => `<th title="${esc(n)}">${label(i)}</th>`).join('')}</tr></thead><tbody>
      ${d.matrix.map((row,i) => `<tr><td>${label(i)} &nbsp; ${esc(d.corrNames[i])}</td>${row.map((v,j) =>
        `<td title="${esc(d.corrNames[i])} × ${esc(d.corrNames[j])} · ${v == null ? 'undefined' : v.toFixed(4)}" style="background:color-mix(in srgb,var(${v < 0 ? '--negative' : '--positive'}) ${Math.abs(v)*100}%,var(--paper));${Math.abs(v) > .68 ? 'color:white' : ''}">${v == null ? '—' : v.toFixed(2)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>` : ''}`;
}

function studioTransform(d) {
  const sql = d.section === 'SQL', { op, column, value } = d.recipe;
  const p = d.preview;
  return `<form id="studio-transform">
    ${sql ? `<label class="studio-tools"><span>Query <code>data</code> with DuckDB</span>
      <select data-studio="other" aria-label="Optional join table"><option value="">Join another version as other…</option>${studioVersions(d,d.other)}</select></label>
      <textarea id="studio-sql" aria-label="SQL query" rows="5" spellcheck="false">${esc(d.sql)}</textarea>`
    : `<div class="studio-tools"><select data-studio="op" aria-label="Transformation">${studioOptions(Object.entries(operations),op)}</select>
      ${op === 'deduplicate' ? '' : `<select data-studio="column" aria-label="Column">${op === 'drop_missing' ? '<option value="">Any column</option>' : ''}${columnOptions(d,column)}</select>`}
      ${['rename','fill'].includes(op) ? `<input name="value" required placeholder="${op === 'rename' ? 'New column name' : 'Replacement value'}" aria-label="Value" value="${esc(value)}">` : ''}</div>`}
    <div class="studio-tools"><button class="btn primary">${sql ? 'Run query' : 'Preview changes'}</button>
      ${p && p.stats.rows ? '<button class="btn" type="button" data-action="studio-save">Save as new version</button>' : ''}
    </div></form>
    ${!sql && op === 'number' ? '<p class="studio-note">Text such as “unknown” becomes missing. Leave codes like postcodes as text.</p>' : ''}
    <p class="studio-note">The original stays untouched. ${hint('Changes apply to the whole table. Do not compute what a model should learn, such as a mean per category: that belongs inside the training folds.')}</p>
    ${p ? `<div class="studio-preview"><h2>Preview · first ${p.page.rows.length} rows</h2><p class="studio-note">Rows ${d.stats.rows} → ${p.stats.rows} &nbsp; · &nbsp; Columns ${d.stats.columns.length} → ${p.stats.columns.length} &nbsp; · &nbsp; Missing cells ${d.stats.missing} → ${p.stats.missing}</p>${sheet(p.stats,p.page)}</div>` : ''}`;
}

function studioHistory(d) {
  const history = d.library.filter(m => m.family === d.meta.family);
  const source = history.findLast(m => m.recipe.source)?.recipe.source;
  return `<div class="studio-tools"><h2>Version history</h2>
    ${source && !/^(demo|kaggle|db):/.test(source) ? '<button class="btn" data-action="studio-refresh">Snapshot source again</button>' : ''}
    ${history.length > 1 ? '<button class="btn" data-action="studio-delete">Delete all versions</button>' : ''}</div><p class="studio-note">Open a version to train on it or branch from it.</p>
    ${d.diff ? studioDiff(d) : ''}
    ${history.map(m => {
      const parent = history.find(r => r.id === m.parent);
      const t = m.recipe, joined = t.other && d.library.find(r => r.id === t.other);
      const added = m.columns.filter(c => !parent?.columns.includes(c));
      const dropped = parent?.columns.filter(c => !m.columns.includes(c)) || [];
      return `<article class="version-entry"><div class="studio-tools"><strong>v${m.version}${parent ? ' from v' + parent.version : ''} · ${esc(operations[t.op] || (t.op === 'sql' ? 'SQL query' : 'Import'))}</strong>
        <span class="dim">${esc(when(m.created))}</span><button class="btn" data-action="studio-open" data-id="${esc(m.id)}" ${m.id === d.meta.id ? 'disabled' : ''}>${m.id === d.meta.id ? 'Current' : 'Open'}</button>
        ${m.id === d.meta.id ? '' : `<button class="btn" data-action="studio-diff" data-id="${esc(m.id)}">Compare</button>`}
        <button class="btn" data-action="studio-delete" data-id="${esc(m.id)}" aria-label="Delete v${m.version}">Delete</button></div>
        <p>${plural(m.rows,'row')} · ${plural(m.columns.length,'column')}${parent ? ' · Δ rows ' + (m.rows-parent.rows) : ''}</p>
        ${parent && added.length ? '<p>Added ' + esc(added.join(', ')) + '</p>' : ''}${dropped.length ? '<p>Removed ' + esc(dropped.join(', ')) + '</p>' : ''}
        <pre>${esc(t.sql || t.source || [t.column, t.value].filter(Boolean).join(' → '))}${t.other ? '\nJoined with ' + (joined ? esc(studioName(joined)) : 'a deleted version') : ''}</pre></article>`;
    }).join('')}`;
}

function bindStudio() {
  const changePage = overrides => studioRequest({ ...studioState().filter, offset: 0, ...overrides, action: 'page' });
  const invalidate = d => {
    d.preview = null;
    main.querySelector('[data-action=studio-save]')?.remove();
    main.querySelector('.studio-preview')?.remove();
  };
  Object.assign(actions, {
    studio: () => openTab('studio'),
    'studio-version': el => openStudioVersion(el.dataset.id),
    library() {
      const d = studioState();
      desk().studio = newStudio(d.library);
      render();
    },
    async 'studio-source'() {
      const source = state.form.data;
      const d = studioState();
      if (d.busy) return;
      openTab('studio');
      const version = d.library.find(m => m.path === source);
      if (version) await studioRequest({ action: 'open', id: version.id });
      else await importStudio(source);
    },
    async 'studio-pick'() {
      const owner = project.id;
      const file = await api.studioPick();
      if (file && owner === project.id) importStudio(file);
    },
    'studio-number'(el) {
      Object.assign(studioState(), { section: 'Transform', preview: null, recipe: { op: 'number', column: el.dataset.col, value: '' } });
      render();
    },
    'studio-import': el => importStudio(el.dataset.source),
    'studio-cancel': () => api.studioCancel(),
    'studio-open': el => studioRequest({ action: 'open', id: el.dataset.id }),
    'studio-section'(el) {
      const d = studioState();
      if (d.section !== el.dataset.section) d.preview = null;
      d.section = el.dataset.section;
      d.error = '';
      if (d.section === 'Correlations' && !d.matrix && d.corrNames.length >= 2) actions['studio-matrix']();
      else render();
    },
    'studio-profile'(el) {
      const top = main.querySelector('.column-index').scrollTop;
      studioState().selected = el.dataset.col;
      render();
      main.querySelector('.column-index').scrollTop = top;
    },
    'studio-matrix': () => studioRequest({action:'correlation', columns:studioState().corrNames}),
    'studio-refresh': () => studioRequest({ action: 'refresh' }),
    'studio-diff': el => studioRequest({ action: 'diff', other: el.dataset.id }),
    'studio-delete'(el) {
      const { library, meta } = studioState();
      return deleteVersions(library.filter(m => el.dataset.id ? m.id === el.dataset.id : m.family === meta.family));
    },
    'studio-save': () => studioRequest({action:'save', token:studioState().preview.token}),
    'studio-page': el => changePage({ offset: Number(el.dataset.offset) }),
    'studio-clear': () => studioRequest({ action: 'page' }),
    'studio-filter': el => studioRequest({ action: 'page', filter: el.dataset.filter, column: el.dataset.col }),
    'studio-sort'(el) {
      const f = studioState().filter;
      changePage({ sort: el.dataset.col, desc: el.dataset.col === f.sort && !f.desc });
    },
    async 'studio-train'() {
      if (state.form.busy) return alert('Wait for the current setup to finish.');
      const path = studioState().meta.path;
      if (state.form.data && state.form.data !== path && !confirm('Replace your current run setup with this version?')) return;
      openTab('new');
      await setData(path);
    },
  });
  main.addEventListener('mouseover', e => {
    const cell = e.target.closest('.heat td[title]');
    if (cell) $('corr-note').textContent = cell.title;
  });
  main.addEventListener('input', e => {
    if (state.view !== 'studio') return;
    const d = studioState();
    if (e.target.id === 'studio-sql') { d.sql = e.target.value; invalidate(d); }
    if (e.target.name === 'value') { d.recipe.value = e.target.value; invalidate(d); }
    // Kept in memory only, so a failed attempt does not lose what was typed.
    if (e.target.form?.id === 'studio-connect') (d.connect ??= {})[e.target.name] = e.target.value;
  });
  main.addEventListener('change', e => {
    const key = e.target.dataset.studio;
    if (!key) return;
    const d = studioState(), value = e.target.value;
    if (key === 'sample' && !value) return;
    d.preview = null;
    if (key === 'sample') return importStudio('demo:' + value);
    if (key === 'connect-kind') return render();
    if (key === 'version') return studioRequest({action:'open', id:value});
    if (key === 'correlate') {
      d.matrix = null;
      d.corrNames = [...main.querySelectorAll('.corr-picker input:checked')].map(c => c.value);
      main.querySelector('.corr-picker summary').textContent = 'Choose columns · ' + d.corrNames.length + ' selected';
      main.querySelector('.heat')?.remove();
      return;
    }
    if (key === 'op') d.recipe = { op: value, column: value === 'drop_missing' ? '' : studioCols(d)[0], value: '' };
    if (key === 'column') d.recipe.column = value;
    if (key === 'other') d.other = value;
    render();
  });
  main.addEventListener('submit', e => {
    if (state.view !== 'studio') return;
    e.preventDefault();
    const d = studioState();
    if (e.target.id === 'studio-search') return changePage({ search: e.target.elements.search.value });
    if (e.target.id === 'studio-connect') return studioRequest({ action: 'connect', kind: 'postgres', ...d.connect });
    if (e.target.id === 'studio-transform') {
      const recipe = d.section === 'SQL' ? { op:'sql', sql:d.sql, other:d.other } :
        { ...d.recipe, column: d.recipe.op === 'deduplicate' ? null : d.recipe.column || null };
      d.preview = null;
      studioRequest({action:'preview', recipe});
    }
  });
}
