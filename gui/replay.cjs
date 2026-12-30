// Keep file choices in the main process. An archive may describe a plan but never select a local path.
const fs = require('node:fs');
const path = require('node:path');
const {randomUUID} = require('node:crypto');

function replayManager({runs, projects, dialog, command}) {
  const selections=new Map();
  const running=new Map();
  function cancel(id) {
    const proc=running.get(id);
    if(proc) proc.kill('SIGTERM');
  }
  async function request(id, opts) {
    projects.project(id);
    const {action,dir}=opts;
    if(action==='cancel') return cancel(id);
    if(running.has(id)) throw Error('Wait for the current replay to finish.');
    if(!['archive','table','check','rebuild','export'].includes(action)) throw Error('Unknown replay action.');
    // Each run keeps its own checks and chosen table, and an open ZIP has a place of its own.
    const slot=id+'/'+(action==='archive'?'':dir || '');
    let selection=selections.get(slot);
    if(action==='archive') {
      const file=await dialog.showOpenDialog({properties:['openFile'],filters:[{name:'MLAgent replay',extensions:['zip']}]});
      if(file.canceled) return null;
      selection={archive:file.filePaths[0],key:randomUUID()};
      selections.set(slot,selection);
    } else if(dir) {
      if(path.basename(dir)!==dir || dir.startsWith('.') || projects.read().assignments[dir]!==id)
        throw Error('Choose a run in this project.');
      if(!selection || opts.reset) {
        selection={dir};
        selections.set(slot,selection);
      }
    } else if(!selection?.archive || opts.key!==selection.key) throw Error('Choose a replay ZIP first.');
    const source=selection.archive || path.join(runs,dir);
    if(selection.archive && !fs.lstatSync(source).isFile()) throw Error('Choose a regular ZIP file.');
    if(action==='table') {
      const input=await dialog.showOpenDialog({properties:['openFile'],filters:[{name:'Original table',extensions:['csv','parquet','pq','xlsx']}]});
      if(input.canceled) return null;
      selection.table=input.filePaths[0];
    }
    const args=['reproduce'];
    if(action==='export' || action==='rebuild') {
      if(!selection.fingerprint) throw Error('Check the run first.');
      args.push('--expect='+selection.fingerprint);
    }
    if(selection.table) args.push('--data='+selection.table);
    let created, filename;
    if(action==='rebuild') {
      created='replay-'+randomUUID();
      args.push('--out='+path.join(runs,created));
    }
    if(action==='export') {
      if(selection.archive) throw Error('Select a local run to export.');
      const save=await dialog.showSaveDialog({defaultPath:'replay.zip', filters:[{name:'Replay',extensions:['zip']}]});
      if(save.canceled) return null;
      args.push('--export='+save.filePath);
      if(opts.includeData===true) args.push('--include-data');
      filename=path.basename(save.filePath);
    }
    if(running.has(id)) throw Error('A replay is already running.');
    const proc=command([...args,'--',source],true);
    running.set(id,proc);
    let output='', error='';
    proc.stdout.setEncoding('utf8').on('data',data=>{output+=data;});
    proc.stderr.setEncoding('utf8').on('data',data=>{error=(error+data).slice(-3000);});
    try {
      const code=await new Promise((resolve,reject)=>{
        proc.once('error',reject);
        proc.once('close',resolve);
      });
      if(code!==0) throw Error(proc.killed?'Replay stopped.':error.trim().split('\n').pop() || 'Replay failed.');
      const data=JSON.parse(output);
      selection.fingerprint=data.fingerprint;
      if(created) projects.assign(created,id);
      return {...data,created,filename,dir:selection.dir,key:selection.key,
        archive:selection.archive && path.basename(selection.archive),table:selection.table && path.basename(selection.table)};
    } finally {running.delete(id);}
  }
  return {request,close(){for(const id of running.keys()) cancel(id);}};
}

// Show registry status on the overview without starting an inference worker.
function attachVersions(root, rows) {
  const registrations=new Map();
  for(const id of new Set(rows.map(row=>row.project))) {
    const folder=path.join(root,'.workspace','production',id);
    try {
      for(const v of JSON.parse(fs.readFileSync(path.join(folder,'registry.json'),'utf8'))) {
        if(!/^[a-f0-9]{32}$/.test(v.id)) continue;
        const key=id+'/'+v.run;
        const list=registrations.get(key) || [];
        list.push({id:v.id,name:v.name,version:v.version,stage:v.stage,winner:v.winner?.id,decision:v.decision,
          checked:fs.existsSync(path.join(folder,v.id,'batch.json')) || fs.existsSync(path.join(folder,v.id,'traffic.json'))});
        registrations.set(key,list);
      }
    } catch(err) {
      if(err.code!=='ENOENT') console.warn('Could not read registry for project',id);
    }
  }
  return rows.map(row=>({...row,versions:registrations.get(row.project+'/'+row.dir) || []}));
}
module.exports={replayManager,attachVersions};
