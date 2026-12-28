// Built locally by esbuild. Keep each project's editors alive across tab changes.
import {basicSetup} from 'codemirror';
import {Compartment, EditorState} from '@codemirror/state';
import {EditorView, keymap} from '@codemirror/view';
import {indentWithTab} from '@codemirror/commands';
import {indentUnit, syntaxHighlighting, HighlightStyle} from '@codemirror/language';
import {tags} from '@lezer/highlight';
import {python, pythonLanguage} from '@codemirror/lang-python';
import {markdown} from '@codemirror/lang-markdown';
import {Terminal} from '@xterm/xterm';
import {FitAddon} from '@xterm/addon-fit';
import '@xterm/xterm/css/xterm.css';
import './developer.css';
import {pipelineGraph} from './pipeline-graph.js';
import {panels,plot} from './code-panels.js';

const colors = HighlightStyle.define([
  {tag:[tags.keyword,tags.bool,tags.null], color:'var(--code-keyword,var(--signal))',fontWeight:'600'},
  {tag:[tags.string,tags.regexp], color:'var(--code-string,var(--success))'},
  {tag:tags.number,color:'var(--code-number,var(--amber))'},
  {tag:tags.comment,color:'var(--code-comment,var(--dim))',fontStyle:'italic'},
  {tag:[tags.function(tags.variableName),tags.className],color:'var(--dev-fn)'}
]);
// The terminal draws on a canvas, so it needs the palette's values rather than its variables.
function terminalTheme() {
  const style=getComputedStyle(document.documentElement);
  const value=name=>style.getPropertyValue('--term-'+name).trim()||undefined;
  const ansi=['black','red','green','yellow','blue','magenta','cyan','white'].flatMap(name=>[
    [name,value(name)],['bright'+name[0].toUpperCase()+name.slice(1),value('bright-'+name)]]);
  return {...Object.fromEntries(ansi.filter(([,color])=>color)),background:value('bg')||'#151925',foreground:value('fg')||'#e1e7f4',
    ...value('bg')&&{cursor:value('cursor'),selectionBackground:value('selection')}};
}
const asText = value => Array.isArray(value) ? value.join('') : String(value ?? '');
const outputText = cell => (cell.outputs || []).map(o=>asText(o.text ?? o.data?.['text/plain'] ?? o.traceback?.join('\n'))).join('');
const uid = ()=>crypto.randomUUID();
const newCell = (type,source='') => ({cell_type:type,source,id:uid(),metadata:{},
  ...(type==='code'?{execution_count:null,outputs:[]}: {})});
const example = 'from mlagent.cli import load_frame\n\nframe = load_frame("demo:wine")\nprint(frame.shape)\nprint(frame.head())\n';
const starter = () => ({nbformat:4,nbformat_minor:5,
  metadata:{kernelspec:{name:'python3',display_name:'Python 3',language:'python'}},
  cells:[newCell('code',example.split('print(')[0].trim()),newCell('code','frame.describe().T')]});

function workbench(id) {
  const readOnly=new Compartment();
  const root=document.createElement('section');
  root.className='dev';
  root.innerHTML=`
    <div class="dev-bar">
      <select aria-label="Project files" class="dev-files"></select>
      <button data-do="reload" title="Reload saved file">Reload</button>
      <div class="dev-group" role="group" aria-label="Create a file">
        <button data-do="new">+ Script</button><button data-do="book">+ Notebook</button>
        <button data-do="import">Import</button>
      </div>
      <button data-do="packages">Environment</button>
      <div class="dev-group" role="group" aria-label="Open project in">
        <button data-do="folder">Folder</button><button data-do="vscode">VS Code</button><button data-do="cursor">Cursor</button>
      </div>
      <select class="dev-runs" aria-label="Open a winning pipeline"></select>
    </div>
    <div class="dev-bar dev-edit">
      <input aria-label="Filename" spellcheck="false">
      <button data-do="graph">Pipeline graph</button>
      <button data-do="candidate" title="Copy only the JSON plan into the run’s queue in Experiments. Python overrides stay in this file.">Queue plan</button>
      <button data-do="save" title="Save (⌘/Ctrl S)">Save</button>
      <button data-do="export">Export</button>
      <span class="dev-status" role="status"></span>
      <button data-do="reset">Reset Python</button>
      <button data-do="stop">Stop</button>
      <button data-do="run" class="dev-run">▶ Run</button>
    </div>
    <p class="dev-error" role="alert" hidden></p>
    <section class="dev-packages" hidden>
      <h3>Python environment</h3><p></p>
      <button data-op="list">Refresh</button><button data-op="create" hidden>Create project environment</button>
      <button data-op="select" hidden>Use project</button><button data-op="default" hidden>Use MLAgent</button>
      <div class="dev-install" hidden><input aria-label="Package specification" placeholder="package or name==version">
        <button data-op="install">Install</button><button data-op="uninstall">Remove</button></div>
      <ul></ul>
    </section>
    <div class="dev-graph" hidden></div>
    <div class="dev-source"></div>
    <div class="dev-bar dev-console">
      <button data-do="output">Output</button><button data-do="python">Python console</button><button data-do="terminal">Terminal</button>
      <button data-do="variables">Variables</button>
      <span class="dev-env"></span><button data-do="clear">Clear</button>
      <button data-do="end">End shell</button><button data-do="toggle" aria-label="Toggle bottom panel">⌄</button>
    </div>
    <div class="dev-panel">
      <div class="dev-python" hidden><pre class="dev-history"></pre>
        <div><textarea rows="2" class="dev-prompt" placeholder="Enter to run · Shift+Enter for a new line" aria-label="Python console"></textarea>
        <button data-do="submit">Execute</button><button data-do="python-reset">Reset console</button></div></div>
      <pre class="dev-log"></pre><div class="dev-term" hidden></div><div class="dev-vars dev-table" hidden></div>
    </div>`;
  const q=selector=>root.querySelector(selector);
  const button=action=>q('[data-do="'+action+'"]');
  const source=q('.dev-source'), file=q('.dev-files'), input=q('input'), runs=q('.dev-runs');
  const status=q('.dev-status'), log=q('.dev-log'), termBox=q('.dev-term'), panel=q('.dev-panel');
  const call=(action,options={})=>api.developer(id,{action,...options});
  const session=sessionKey+'.code.'+id;
  let files=[], name='', version=null, book, cells=[], editors=[], dirty=false, busy=false, locked=false;
  let token, terminal, shellToken, fit, pending=[], active=-1, tab='output', frame;
  const error = message=>{q('.dev-error').textContent=message; q('.dev-error').hidden=!message;};
  const graph=pipelineGraph(q('.dev-graph'),()=>editors[0],()=>api.experimentOptions());
  // The live session behind the open file: a notebook's kernel, or the Python console for a script.
  const kernel=()=>book?{token}:{token:tools.token(),console:true};
  const tools=panels(root,call,error,list,kernel);
  // Names and attributes from that session, beside the editor's own completions.
  async function complete(context) {
    const line=context.state.doc.lineAt(context.pos), text=line.text.slice(0,context.pos-line.from);
    if(!context.explicit && !/[\w.]$/.test(text)) return null;
    const found=await call('complete',{...kernel(),line:text}).catch(()=>null);
    // IPython answers an attribute with its dot (".head" for ".he") and offers magics, which a file cannot use.
    const dot=found?.text.startsWith('.')?1:0;
    const options=(found?.matches||[]).filter(m=>!m.startsWith('%')).map(m=>({label:m.slice(dot),type:dot?'property':'variable'}));
    return options.length?{from:context.pos-found.text.length+dot,options,validFor:/^\w*$/}:null;
  }
  function refresh() {
    button('graph').hidden=!!book;
    button('candidate').hidden=!!book || !cells[0]?.source.startsWith('# MLAgent reference ');
    button('candidate').disabled=busy || locked;
    input.disabled=busy || locked;
    file.disabled=runs.disabled=busy || locked;
    for(const action of ['new','book','import','save','export','run']) button(action).disabled=busy || locked;
    button('reload').disabled=!version || busy || locked;
    button('reset').disabled=locked;
    button('stop').disabled=locked;
    button('reset').hidden=!book || busy;
    button('reset').textContent=token?'Restart kernel':'Kernel idle';
    button('reset').disabled=locked||!token;
    button('stop').hidden=!busy;
    button('run').textContent=book?'▶ Run all':'▶ Run';
    source.querySelectorAll('button').forEach(b=>b.disabled=busy || locked);
    for(const view of editors) {
      if(view.state.readOnly!==(busy || locked))
        view.dispatch({effects:readOnly.reconfigure(EditorState.readOnly.of(busy || locked))});
    }
    status.textContent=busy?'Running…':dirty?'Unsaved':version?'Saved':'New file';
    button('end').hidden=tab!=='terminal'|| !shellToken;
    button('terminal').textContent=shellToken?'Terminal •':'Terminal';
  }
  function changed() {
    dirty=true;
    status.textContent='Unsaved';
  }
  input.oninput=changed;
  function show(which) {
    tab=which;
    panel.hidden=false;
    log.hidden=which!=='output';
    termBox.hidden=which!=='terminal';
    tools.show(which);
    for(const item of ['output','terminal','python','variables']) button(item).setAttribute('aria-pressed',item===which);
    button('toggle').textContent='⌄';
    refresh();
    if(which==='terminal') requestAnimationFrame(()=>{fit?.fit(); terminal?.focus();});
  }
  function paint() {
    frame=null;
    if (active>=0 && book) {
      const cell=cells[active];
      const node=source.children[active];
      if(!node || !cell) return;
      node.querySelector('pre').textContent=outputText(cell);
      node.querySelector('.dev-count').textContent=busy?'[∗]':'['+(cell.execution_count??' ')+']';
    }
    log.scrollTop=log.scrollHeight;
  }
  function draw() {
    editors.forEach(view=>view.destroy());
    editors=[];
    source.replaceChildren();
    active=-1;
    cells.forEach((cell,i)=>{
      const code=cell.cell_type==='code';
      const node=document.createElement('article');
      node.className=book?'dev-cell':'dev-script';
      node.innerHTML=(book?`<header>
        <span class="dev-count">${code?'['+(cell.execution_count??' ')+']':'MD'}</span>
        <button data-do="cell" data-i="${i}">${code?'▶ Run cell':'Preview'}</button>
        <span></span>
        <button data-do="up" data-i="${i}" aria-label="Move cell up">↑</button>
        <button data-do="down" data-i="${i}" aria-label="Move cell down">↓</button>
        <button data-do="remove" data-i="${i}">Delete</button></header>`:'')+
        '<div class="dev-editor"></div><pre></pre>';
      source.append(node);
      node.querySelector('pre').textContent=outputText(cell);
      const view=new EditorView({parent:node.querySelector('.dev-editor'),doc:asText(cell.source),
        extensions:[readOnly.of(EditorState.readOnly.of(false)),keymap.of([indentWithTab]),basicSetup,indentUnit.of('    '),syntaxHighlighting(colors),
          code?[python(),pythonLanguage.data.of({autocomplete:complete})]:markdown(),EditorView.contentAttributes.of({'aria-label':book?'Cell '+(i+1):'Python source'}),
          EditorView.updateListener.of(update=>{
            if(update.docChanged) {cell.source=update.state.doc.toString(); changed();if(!book)graph.changed();}
          })]});
      editors.push(view);
    });
    if(book) cells.forEach((cell,i)=>{for(const out of cell.outputs||[]) plot(source.children[i],out.data);});
    if(book) source.insertAdjacentHTML('beforeend','<footer><button data-do="add">+ Code</button><button data-do="markdown">+ Markdown</button></footer>');
    refresh();
  }
  function setDoc(filename,text,revision=null) {
    const notebook=filename.endsWith('.ipynb')?JSON.parse(text):null;
    if (filename.endsWith('.ipynb') && (notebook?.nbformat!==4 || !Array.isArray(notebook.cells) ||
        notebook.cells.some(c=>!['markdown','code'].includes(c?.cell_type) || (c.outputs && !Array.isArray(c.outputs)))))
      throw Error('Choose a Jupyter v4 notebook containing Python and Markdown cells.');
    q('.dev-graph').hidden=true;
    book=notebook;
    cells=book?book.cells:[newCell('code',text)];
    name=input.value=filename;
    version=revision;
    dirty=!revision && !!text && text!==example;
    active=-1;
    log.textContent='Run trusted code only. Scripts, notebooks and the shell have your local permissions.';
    draw();
    file.value=version?name:'';
    source.scrollTop=0;
    remember(session,version?name:null);
  }
  async function list() {
    const data=await call('list');
    files=data.files;
    file.replaceChildren(new Option('Project files',''),...files.map(f=>new Option(f,f)));
    file.value=version?name:'';
    q('.dev-env').textContent='Python · '+data.python;
    q('.dev-env').title=data.cwd;
  }
  function unique(base,ext) {
    let f=base+ext;
    for(let i=2;files.includes(f);i++) f=base+'-'+i+ext;
    return f;
  }
  async function save() {
    const target=input.value.trim();
    if(!target.endsWith(book?'.ipynb':'.py')) throw Error('Keep the current file extension.');
    const text=book?JSON.stringify(book,null,2)+'\n':cells[0].source;
    const owner=threadOwner(id);
    const next=await call('save',{name:target,text,version:target===name?version:null});
    if(name!==target && token) await reset();
    if (version!==next || name!==target) recordWork('code',target+'/'+next,target+' · '+next.slice(0,8),owner);
    name=input.value=target;
    updateFocus({file:target},owner);
    version=next;
    dirty=false;
    remember(session,name);
    await list();
  }
  async function reset() {
    graph.end(false);
    token=null;
    pending=[];
    busy=false;
    if(active>=0) paint();
    active=-1;
    await call('stop');
    log.textContent='Python session reset.';
    refresh();
  }
  async function open(action,value) {
    if (dirty && !confirm('Discard unsaved changes to '+name+'?')) return;
    let next;
    if(action==='revision') {
      const saved=await call('revision',value);
      const pos=value.name.lastIndexOf('.');
      next=saved.current ? {...value,text:saved.text} :
        {name:unique(value.name.slice(0,pos)+'_'+value.version.slice(0,8),value.name.slice(pos)),text:saved.text};
    }
    if(action==='read') next={name:value,...await call('read',{name:value})};
    if(action==='import') {
      next=await call('import');
      if(!next) return;
      const split=next.name.lastIndexOf('.');
      next.name=unique(next.name.slice(0,split),next.name.slice(split));
    }
    if(action==='pipeline') {
      const dir=typeof value==='string'?value:value.dir;
      const template=await call('pipeline',{dir});
      const text=value.plan?template.replace(/^plan = \{[\s\S]*?\}\nconfig = /m,()=> 'plan = '+JSON.stringify(value.plan,null,4)+'\nconfig = '):template;
      next={name:unique('pipeline','.py'),text};
    }
    if(action==='template') {
      const estimator=value==='classification'?'ExtraTreesClassifier':'ExtraTreesRegressor';
      next={name:unique('component','.py'),text:`# Save, then choose this file in Experiments → Local Python experiments.
# Keep any subset of these three objects. Training occurs inside each fold.
from sklearn.ensemble import ${estimator}
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, ${value==='classification'?'balanced_accuracy_score':'mean_absolute_error'}

transformer = StandardScaler()  # after encoding, before the estimator
estimator = ${estimator}(n_estimators=80, random_state=42)

# Uncomment to evaluate a custom metric. Scorers maximize their return value.
# scorer = make_scorer(${value==='classification'?'balanced_accuracy_score':'mean_absolute_error, greater_is_better=False'})
# metric_name = "${value==='classification'?'Balanced accuracy':'Negative MAE'}"
`};
    }
    if(action==='new') next={name:unique('script','.py'),text:example};
    if(action==='book') next={name:unique('notebook','.ipynb'),text:JSON.stringify(starter())};
    if(token) await reset();
    setDoc(next.name,next.text,next.version);
    if(action==='pipeline') {
      if (project.id===id) selectReference(projectRuns().find(r=>r.dir===(value.dir || value)));
      await graph.toggle();
    }
    if(action==='book') dirty=false;
    show('output');
  }
  async function runNext() {
    active=pending.shift();
    const cell=cells[active];
    cell.outputs=[];
    source.children[active].querySelectorAll('img,.dev-table').forEach(img=>img.remove());
    cell.execution_count=null;
    changed();
    refresh();
    paint();
    source.children[active].scrollIntoView({block:'nearest'});
    await call('cell',{token,name,source:asText(cell.source)});
  }
  async function run(i) {
    if(book && i!=null && cells[i].cell_type==='markdown') {
      const node=source.children[i];
      let preview=node.querySelector('.dev-preview');
      if(preview) preview.remove();
      else {
        preview=document.createElement('div');
        preview.className='dev-preview';
        preview.innerHTML=md(asText(cells[i].source));
        node.append(preview);
      }
      return;
    }
    await save();
    show('output');
    log.textContent='';
    if(book) {
      pending=i==null?cells.map((c,k)=>c.cell_type==='code'?k:null).filter(k=>k!=null):[i];
      if(!pending.length) throw Error('Add a code cell first.');
      busy=true;
      token??=uid();
      await runNext();
    } else {
      busy=true;
      token=uid();
      graph.start();
      await call('run',{name,version,token});
    }
  }
  async function shell() {
    show('terminal');
    if(!terminal) {
      terminal=new Terminal({fontSize:13,fontFamily:getComputedStyle(document.documentElement).getPropertyValue('--mono'),cursorBlink:true,
        theme:terminalTheme(),scrollback:3000});
      document.addEventListener('themechange',()=>{terminal.options.theme=terminalTheme();});
      fit=new FitAddon();
      terminal.loadAddon(fit);
      terminal.open(termBox);
      terminal.onData(data=>{if(shellToken) call('input',{token:shellToken,data});});
      terminal.onResize(size=>{if(shellToken) call('resize',{token:shellToken,...size});});
      new ResizeObserver(()=>{if(termBox.clientWidth) fit.fit();}).observe(termBox);
    }
    if(!shellToken) {
      shellToken=uid();
      try { await call('terminal',{token:shellToken}); }
      catch(err) {shellToken=null; throw err;}
      fit.fit();
      await call('resize',{token:shellToken,cols:terminal.cols,rows:terminal.rows});
    }
    refresh();
    terminal.focus();
  }
  function receive(event) {
    if(event.kind==='console') return tools.receive(event);
    if(event.kind==='terminal') {
      if(shellToken!==event.token) return;
      if(event.exit) {shellToken=null;terminal.writeln('\r\nShell closed.');refresh();}
      else terminal.write(event.data);
      return;
    }
    if(event.token!==token) return;
    if(event.rich && book && active>=0) {
      if(cells[active].outputs.length>100) return;
      cells[active].outputs.push({output_type:'display_data',metadata:{},data:event.rich});
      plot(source.children[active],event.rich);
    }
    if(event.kind==='script' && event.data) graph.log(log.textContent.slice(-50)+event.data);
    if(event.data) {
      if(book && active>=0) {
        const cell=cells[active];
        const text=(outputText(cell)+event.data).slice(-100000);
        cell.outputs=[{output_type:'stream',name:event.stderr?'stderr':'stdout',text},...cell.outputs.filter(o=>o.data)];
      } else log.textContent=(log.textContent+event.data).slice(-200000);
      if(!frame) frame=requestAnimationFrame(paint);
    }
    if(event.done) {
      cells[active].execution_count=event.count;
      busy=false;
      paint();
      log.textContent+='Cell '+(active+1)+(event.failed?' failed':' finished')+'\n';
      if(!event.failed && pending.length) {
        busy=true;
        runNext().catch(failed);
      } else refresh();
    }
    if(event.exit) {
      graph.end(event.code===0);
      log.textContent+='\nProcess exited · '+(event.signal ?? event.code);
      busy=false;
      token=null;
      pending=[];
      paint();
      refresh();
    }
  }
  function failed(err) {
    graph.end(false);
    error(errText(err));
    busy=false;
    paint();
    refresh();
  }
  async function dispatch(action,value) {
    error('');
    if(action==='stop' || action==='reset') {
      if(locked) return;
      await reset();
      log.textContent=action==='stop'?'Process stopped.':'Python session reset.';
      return;
    }
    if(action==='graph') return graph.toggle();
    if(action==='candidate') {
      const {dir,plan}=graph.candidate();
      return actions['xp-from-code'](dir,plan,name);
    }
    if(action==='python' || action==='variables') return show(action);
    if(['packages','vscode','cursor','submit','python-reset'].includes(action)||(action==='clear'&&tab==='python')) return tools.action(action);
    if(action==='terminal') return shell();
    if(action==='end') {shellToken=null; await call('end'); terminal.writeln('\r\nShell closed.');refresh();return;}
    if(action==='output') return show('output');
    if(action==='toggle') {panel.hidden=!panel.hidden; button('toggle').textContent=panel.hidden?'⌃':'⌄';return;}
    if(action==='clear') {if(tab==='terminal') terminal.clear(); else log.textContent='';return;}
    if(action==='folder') {error(await call('folder'));return;}
    if(locked || busy) {if(action==='pipeline') error('Stop the current process before opening a pipeline.');return;}
    locked=true;
    refresh();
    try {
      if(action==='reload') {await open('read',name);await list();}
      if(['new','book','read','revision','import','pipeline','template'].includes(action)) await open(action,value);
      if(action==='save' || action==='export') {
        await save();
        if(action==='export') await call('export',{name});
      }
      if(action==='run' || action==='cell') await run(value);
      if(['add','markdown','up','down','remove'].includes(action)) {
        let i=value;
        if(action==='remove') {
          if(!confirm('Delete this cell and its output?')) return;
          cells.splice(i,1);
        } else if(action==='up'||action==='down') {
          const target=i+(action==='up'?-1:1);
          if(!cells[target]) return;
          cells.splice(target,0,cells.splice(i,1)[0]);
          i=target;
        } else i=cells.push(newCell(action==='add'?'code':'markdown'))-1;
        changed();
        draw();
        editors[i]?.focus();
      }
    } catch(err) {failed(err);}
    finally {locked=false;refresh();file.value=version?name:'';}
  }
  root.onclick=e=>{
    const b=e.target.closest('[data-do]');
    if(b) dispatch(b.dataset.do,b.dataset.i==null?undefined:Number(b.dataset.i)).catch(err=>error(errText(err)));
  };
  root.addEventListener('keydown',e=>{
    if(e.target.closest('.xterm')) return;
    if((e.metaKey || e.ctrlKey) && e.key.toLowerCase()==='s') {e.preventDefault();dispatch('save');}
    if(e.shiftKey && e.key==='Enter' && e.target.closest('.dev-editor')) {
      e.preventDefault();
      e.stopPropagation();
      dispatch(book?'cell':'run',editors.findIndex(v=>v.dom.contains(e.target)));
    }
  },true);
  file.onchange=()=>{if(file.value) dispatch('read',file.value);};

  runs.onchange=()=>{if(runs.value) dispatch('pipeline',runs.value);runs.value='';};
  window.addEventListener('focus',()=>{
    if(root.isConnected && !busy && !locked) list().catch(err=>error(errText(err)));
  });
  const ready=list().then(async()=>{
    const last=remembered(session,null);
    if(files.includes(last)) await dispatch('read',last);
    else setDoc(unique('script','.py'),example);
    show('output');
  }).catch(failed);
  // The assistant changed files in this folder. An open file follows only when that loses neither edits nor a live kernel.
  async function wrote(paths) {
    await ready;
    if(paths.includes(name) && !dirty && !busy && !locked && !token) await dispatch('read',name);
    else if(paths.includes(name)) error('The assistant changed '+name+'. Reload opens its version.');
    await list();
  }
  return {root,ready,receive,dispatch,unsaved:()=>dirty,wrote:paths=>wrote(paths).catch(err=>error(errText(err))),
    attach(rows){
      runs.replaceChildren(new Option('Open pipeline…',''),...rows.filter(r=>r.winner && r.status==='completed' && r.datasetId && r.data)
        .map(r=>new Option(tableName(r)+' · '+r.target+' · '+when(r.mtime),r.dir)));
      if(root.parentNode!==main) main.replaceChildren(root);
      if(name) list().catch(err=>error(errText(err)));
      editors.forEach(view=>view.requestMeasure());
    }};
}

window.codeTools={
  mount(){
    const current=desk().code??=workbench(project.id);
    current.attach(projectRuns());
  },
  bind(){
    actions.code=()=>openTab('code');
    actions['code-run']=async()=>{
      const dir=state.run.dir, owner=desk();
      await openTab('code');
      await owner.code.ready;
      await owner.code.dispatch('pipeline',dir);
    };
    api.onDeveloper(event=>desks.get(event.id)?.code?.receive(event));
    window.addEventListener('beforeunload',e=>{
      if([...desks.values()].some(d=>d.code?.unsaved())) {
        e.preventDefault();
        e.returnValue=false;
      }
    });
  }
};
