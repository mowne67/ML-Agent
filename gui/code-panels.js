// Only PNG data and text enter the live document. Imported HTML is never mounted.
export function plot(parent,data) {
  const rows=data?.['application/vnd.mlagent.table+json'];
  if(Array.isArray(rows)&&rows.length&&rows.every(Array.isArray)) {
    const box=document.createElement('div'), table=document.createElement('table');
    box.className='dev-table';
    for(const row of rows.slice(0,101)) {
      const tr=table.insertRow();
      for(const cell of row.slice(0,50)) tr.insertCell().textContent=String(cell??'');
    }
    box.append(table);
    parent.append(box);
  }
  const value=data?.['image/png'];
  if(!value) return;
  const png=(Array.isArray(value)?value.join(''):String(value)).replace(/\s/g,'');
  if(!png.startsWith('iVBOR') || png.length>8000000) return;
  const img=document.createElement('img');
  img.alt='Python plot';
  img.src='data:image/png;base64,'+png;
  parent.append(img);
}

export function panels(root,call,error,list,kernel) {
  const q=s=>root.querySelector(s);
  const box=q('.dev-python'), history=q('.dev-history'), prompt=q('.dev-prompt'), vars=q('.dev-vars');
  // What the live session holds. A DataFrame can be saved as a dataset version.
  async function variables() {
    const session=kernel();
    const rows=await call('variables',session).catch(()=>null);
    const note=document.createElement('p');
    note.textContent=rows?(session.console?'Python console':'Notebook kernel')+' · '+rows.length+(rows.length===1?' variable':' variables')
      :'No idle Python session. '+(session.console?'Run something in the Python console':'Run a cell')+', then open this tab again.';
    const table=document.createElement('table');
    for(const v of rows||[]) {
      const tr=table.insertRow();
      for(const text of [v.name,v.type,v.size,v.preview]) tr.insertCell().textContent=text;
      const cell=tr.insertCell();
      if(!v.frame) continue;
      const open=document.createElement('button');
      open.textContent='Open in Data Studio';
      open.onclick=async()=>{
        try {
          const file=await call('frame',{...session,variable:v.name});
          await openTab('studio');
          await importStudio(file);
        } catch(err) {error(err.message);}
      };
      cell.append(open);
    }
    vars.replaceChildren(note,table);
  }
  let token, running=false;
  const update=()=>{
    prompt.disabled=running;
    q('[data-do=submit]').disabled=running;
    q('[data-do=python-reset]').textContent=running?'Interrupt':'Reset console';
  };
  const write=text=>{
    history.append(document.createTextNode(text));
    history.scrollTop=history.scrollHeight;
  };
  async function submit() {
    if(running || !prompt.value.trim()) return;
    const source=prompt.value;
    token??=crypto.randomUUID();
    running=true;
    write('>>> '+source+'\n');
    prompt.value='';
    update();
    try { await call('console',{source,token}); }
    catch(err) {running=false;update();error(err.message);}
  }
  prompt.onkeydown=e=>{
    if(e.key==='Enter' && !e.shiftKey) {e.preventDefault();submit();}
  };
  const env=q('.dev-packages');
  let state;
  async function manage(op) {
    const spec=env.querySelector('input').value.trim();
    if(['install','uninstall'].includes(op) && !confirm((op==='install'?'Install ':'Remove ')+spec+' in the project environment?')) return;
    const info=env.querySelector('p');
    info.textContent=op==='create'?'Creating project environment…':'Reading environment…';
    env.querySelectorAll('button').forEach(b=>b.disabled=true);
    try {
      state=await call('environment',{op,spec});
      info.textContent=(state.project?'Project · ':'MLAgent · ')+state.python;
      env.querySelector('[data-op=create]').hidden=state.exists;
      env.querySelector('[data-op=select]').hidden=!state.exists||state.project;
      env.querySelector('[data-op=default]').hidden=!state.project;
      env.querySelector('.dev-install').hidden=!state.project;
      env.querySelector('ul').replaceChildren(...state.packages.map(p=>{
        const li=document.createElement('li'); li.textContent=p.name+' · '+p.version; return li;
      }));
      await list();
    } catch(err) {info.textContent=err.message;}
    finally {env.querySelectorAll('button').forEach(b=>b.disabled=false);}
  }
  env.addEventListener('click',e=>{if(e.target.dataset.op) manage(e.target.dataset.op);});
  return {
    token:()=>token,
    show(which) {
      box.hidden=which!=='python';
      vars.hidden=which!=='variables';
      if(!box.hidden) prompt.focus();
      if(!vars.hidden) variables();
    },
    receive(e) {
      if(e.token!==token) return;
      if(e.data) write(e.data);
      if(e.rich) plot(history,e.rich);
      if(e.done||e.exit) {
        if(e.exit) {token=null;write('Console closed.\n');}
        running=false; update(); prompt.focus();
      }
    },
    async action(key) {
      if(key==='submit') return submit();
      if(key==='python-reset') {
        token=null; running=false; update(); await call('console-stop'); write('Session reset.\n');
      }
      if(key==='packages') {env.hidden=!env.hidden; if(!env.hidden) await manage('list');}
      if(key==='vscode'||key==='cursor') await call('editor',{editor:key==='cursor'?'Cursor':'Visual Studio Code'});
      if(key==='clear') history.replaceChildren();
    }
  };
}
