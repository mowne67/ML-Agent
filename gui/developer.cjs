const fs = require('node:fs');
const path = require('node:path');
const {spawn,execFile} = require('node:child_process');
const execute = require('node:util').promisify(execFile);
const {createInterface} = require('node:readline');
const {createHash, randomUUID} = require('node:crypto');

const digest = text => createHash('sha256').update(text).digest('hex');
const allowed = name => typeof name === 'string' && /^[\p{L}\p{N}_][\p{L}\p{N} _.()-]{0,120}\.(py|ipynb)$/u.test(name);
const maxBytes = 8 * 1024 * 1024;

function pipelineScript(record, root) {
  const config = {...record.config};
  if (!/^(kaggle|demo):/.test(config.data)) config.data = path.resolve(root, config.data);
  const plan = record.experiments.find(e=>e.id===record.winner.id).plan;
  // Quote data as Python values, including user-supplied paths and column names.
  function literal(value, pad='') {
    if (value===null) return 'None';
    if (typeof value==='boolean') return value?'True':'False';
    if (Array.isArray(value)) return '['+value.map(v=>literal(v,pad)).join(', ')+']';
    if (typeof value!=='object') return JSON.stringify(value);
    const next=pad+'    ';
    return '{\n'+Object.entries(value).map(([k,v])=>next+JSON.stringify(k)+': '+literal(v,next)+',').join('\n')+'\n'+pad+'}';
  }
  const estimator = record.profile.task==='classification'?'ExtraTreesClassifier':'ExtraTreesRegressor';
  return [
    '# MLAgent task ' + record.profile.task,
    '# Run with the MLAgent Python environment. Only development folds are scored.',
    'from sklearn.model_selection import cross_val_score',
    'from mlagent.developer import reference',
    'from mlagent.tools import scorer',
    '',
    'plan = ' + JSON.stringify(plan,null,4),
    'config = ' + literal(config),
    'fingerprint = ' + JSON.stringify(record.dataset_id),
    'print("[pipeline:0] Verifying data and validation split")',
    'X, y, folds, pipeline = reference(config, fingerprint, plan)',
    'print("[pipeline:1] Prepared preprocessing steps")',
    '',
    '# Customize preprocessing or replace the estimator here. For example,',
    '# from sklearn.ensemble import ' + estimator,
    '# pipeline.set_params(model=' + estimator + '(random_state=config["seed"]))',
    'print("[pipeline:2] Configured estimator")',
    'print(pipeline)',
    'metric = config["metric"]',
    'print("[pipeline:3] Cross-validating the complete pipeline")',
    'scores = cross_val_score(pipeline, X, y, cv=folds, scoring=scorer(metric), error_score="raise")',
    'if metric.startswith("neg_"):',
    '    scores = -scores',
    'print("Folds", scores.round(6))',
    'print(metric.removeprefix("neg_"), "CV", round(float(scores.mean()), 6))',
    'print("Reference CV", ' + JSON.stringify(record.winner.score) + ')',
    '',
    '# Optional: save a model fitted on development rows in this project.',
    '# import joblib',
    '# joblib.dump(pipeline.fit(X, y), "custom.joblib")',
    ''
  ].join('\n');
}

function developer({root,runs,projects,python,send,dialog,shell}) {
  const jobs = new Map();
  function stop(key) {
    const job = jobs.get(key);
    if (!job) return;
    jobs.delete(key);
    const {proc,kind} = job;
    if (kind==='terminal') proc.stdin.end();
    else if (kind!=='custom' && process.platform!=='win32' && proc.pid) {
      try { process.kill(-proc.pid,'SIGKILL'); } catch { /* exited */ }
    } else proc.kill();
    const timer = setTimeout(()=>proc.kill('SIGKILL'),1500);
    timer.unref();
    proc.once('close',()=>clearTimeout(timer));
  }
  const updating = new Set();
  function envPaths(id) {
    const dir=path.join(runs,'.workspace','environments',id);
    const exe=path.join(dir,process.platform==='win32'?'Scripts/python.exe':'bin/python');
    const marker=path.join(dir,'.use-project');
    const ready=path.join(dir,'.mlagent-ready');
    const exists=fs.existsSync(exe) && fs.existsSync(ready);
    if(fs.existsSync(dir) && fs.realpathSync(dir)!==path.join(fs.realpathSync(runs),'.workspace','environments',id))
      throw Error('Invalid environment directory.');
    return {dir,exe,exists,marker,ready,selected:exists && fs.existsSync(marker)?exe:python};
  }
  async function manage(id,o) {
    const env=envPaths(id);
    const run=async(bin,args,extra={})=>(await execute(bin,args,{cwd:root,timeout:300000,
      maxBuffer:2*1024*1024,env:{...process.env,...extra}})).stdout;
    if(updating.has(id)) throw Error('Environment is busy.');
    if(o.op!=='list') {
      if([...jobs.keys()].some(k=>k.startsWith(id+':'))) throw Error('Reset Python and the console, and end the terminal before changing environments.');
      updating.add(id);
      try {
        if(o.op==='create' && !env.exists) {
          await run('uv',['sync','--locked','--no-dev','--no-install-project','--python',python],
                    {UV_PROJECT_ENVIRONMENT:env.dir});
          fs.writeFileSync(env.ready,'1');
          fs.writeFileSync(env.marker,'1');
        } else if(o.op==='default') fs.rmSync(env.marker,{force:true});
        else if(o.op==='select' && env.exists) fs.writeFileSync(env.marker,'1');
        else if(['install','uninstall'].includes(o.op) && env.selected===env.exe) {
          if(!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,100}(==[a-zA-Z0-9][a-zA-Z0-9.+_-]{0,80})?$/.test(o.spec))
            throw Error('Enter one package name or name==version.');
          await run('uv',['pip',o.op,'--python',env.exe,o.spec]);
        } else throw Error('Choose a project environment first.');
      } finally { updating.delete(id); }
    }
    const info=envPaths(id);
    return {exists:info.exists,project:info.selected===info.exe,python:info.selected,
      packages:JSON.parse(await run('uv',['pip','list','--format','json','--python',info.selected]))};
  }
  function launch(id,kind,cwd,name,token) {
    if(updating.has(id)) throw Error('Environment is busy.');
    const interpreter=envPaths(id).selected;
    const key=id+':'+(kind==='terminal'?'shell':kind==='console'?'console':'python');
    if (jobs.has(key)) throw Error('Stop the running process first.');
    const args = kind==='script' ? ['-u',name] : ['-u',path.join(__dirname,'runtime.py'),kind];
    const proc=spawn(interpreter,args,{cwd,detached:process.platform!=='win32',
      env:{...process.env,TERM:'xterm-256color',VIRTUAL_ENV:path.dirname(path.dirname(interpreter)),PATH:path.dirname(interpreter)+path.delimiter+process.env.PATH,
        PYTHONPATH:[root,process.env.PYTHONPATH].filter(Boolean).join(path.delimiter)},
      stdio:['pipe','pipe','pipe',['notebook','console'].includes(kind)?'pipe':'ignore']});
    const job={proc,kind,token,name,busy:false,count:0,asks:new Map(),next:0};
    jobs.set(key,job);
    const emit = event => { if (jobs.get(key)===job) send({id,kind,token,...event}); };
    // Coalesce noisy training loops before they reach the renderer. The terminal
    // needs the raw byte sequence for cursor movement and escape sequences.
    let buffered='', isError=false, timer;
    const limit=kind==='script'?200000:100000;
    function flush() {
      clearTimeout(timer);
      timer=null;
      if(buffered) emit({data:buffered,stderr:isError});
      buffered='';
    }
    function output(data,stderr) {
      if(kind==='terminal') return emit({data,stderr});
      if(stderr!==isError) flush();
      isError=stderr;
      buffered=(buffered+data).slice(-limit);
      timer??=setTimeout(flush,25);
    }
    for (const stream of [proc.stdout,proc.stderr]) {
      stream.setEncoding('utf8').on('data',data=>output(data,stream===proc.stderr));
    }
    proc.stdin.on('error',()=>{});
    if (kind==='notebook'||kind==='console') {
      proc.stdin.end();
      const channel=proc.stdio[3];
      channel.on('error',()=>{});
      // Linux reports a stopped session as a connection reset, which readline passes on.
      createInterface({input:channel}).on('error',()=>{}).on('line',line=>{
        let result;
        try { result=JSON.parse(line); } catch { proc.kill(); return; }
        if (result.reply!=null) { job.asks.get(result.reply)?.(result); return; }
        if (result.rich) { flush(); emit({rich:result.rich}); return; }
        if (typeof result.data==='string') output(result.data,!!result.stderr);
        else {
          flush();
          job.busy=false;
          emit({done:true,failed:!!result.failed,count:job.count});
        }
      });
    } else if (kind==='script') proc.stdin.end();
    proc.on('error',err=>emit({data:err.message,stderr:true}));
    proc.on('close',(code,signal)=>{
      for(const settle of job.asks.values()) settle({result:null});
      flush();
      emit({exit:true,code,signal});
      if (jobs.get(key)===job) jobs.delete(key);
    });
    return job;
  }
  // A question for an idle IPython session. It answers between cells, so a busy one is not asked.
  function ask(job,message) {
    if(!job || job.busy || !['notebook','console'].includes(job.kind)) return null;
    return new Promise((resolve,reject)=>{
      const n=++job.next;
      const timer=setTimeout(()=>job.asks.get(n)?.({result:null}),5000);
      job.asks.set(n,r=>{
        clearTimeout(timer);
        job.asks.delete(n);
        if(r.error) reject(Error(r.error)); else resolve(r.result);
      });
      job.proc.stdio[3].write(JSON.stringify({...message,id:n})+'\n');
    });
  }
  function folder(id) {
    projects.project(id);
    const dir=path.join(runs,'.workspace','code',id);
    fs.mkdirSync(dir,{recursive:true});
    if (fs.realpathSync(dir)!==path.join(fs.realpathSync(runs),'.workspace','code',id))
      throw Error('Invalid project code directory.');
    return dir;
  }
  function read(file) {
    const info=fs.lstatSync(file);
    if (!info.isFile() || info.size>maxBytes) throw Error('Choose a regular file under 8 MB.');
    return fs.readFileSync(file,'utf8');
  }
  async function request(id,o) {
    const cwd=folder(id);
    const key=id+':python', term=id+':shell';
    const {action,name,token}=o;
    if(action==='environment') return manage(id,o);
    if(action==='editor') {
      if(!['Visual Studio Code','Cursor'].includes(o.editor)) throw Error('Choose VS Code or Cursor.');
      if(process.platform==='darwin') await execute('/usr/bin/open',['-a',o.editor,cwd]);
      else await execute(o.editor==='Cursor'?'cursor':'code',[cwd]);
      return;
    }
    if(action==='stop-component') return stop(id+':custom');
    if(['complete','variables','frame'].includes(action)) {
      let job=jobs.get(o.console?id+':console':key);
      if(job?.token!==token) job=null;
      if(action==='complete') return typeof o.line==='string' && o.line.length<=2000 ? ask(job,{ask:'complete',line:o.line}) : null;
      if(action==='variables') return ask(job,{ask:'variables'});
      if(typeof o.variable!=='string' || !/^[A-Za-z_]\w{0,80}$/.test(o.variable)) throw Error('Choose a variable.');
      // One file per variable name, so Data Studio's refresh picks up a later export.
      const file=path.join(cwd,'.frames',o.variable+'.parquet');
      fs.mkdirSync(path.dirname(file),{recursive:true});
      if(await ask(job,{ask:'export',name:o.variable,path:file})==null) throw Error('Wait for the Python session to finish.');
      return file;
    }
    if(action==='console-stop') return stop(id+':console');
    if(action==='console') {
      const job=jobs.get(id+':console') || launch(id,'console',cwd,null,token);
      if(job.busy || job.token!==token) throw Error('Reset the console first.');
      job.busy=true;
      job.proc.stdio[3].write(JSON.stringify({source:o.source,count:++job.count})+'\n');
      return;
    }
    if (action==='list') return {cwd,python:envPaths(id).selected,files:fs.readdirSync(cwd,{withFileTypes:true})
      .filter(f=>f.isFile() && allowed(f.name)).map(f=>f.name).sort()};
    if (action==='folder') return shell.openPath(cwd);
    if (action==='import') {
      const result=await dialog.showOpenDialog({properties:['openFile'],filters:[{name:'Python or notebook',extensions:['py','ipynb']}]});
      if (result.canceled) return;
      return {name:path.basename(result.filePaths[0]),text:read(result.filePaths[0])};
    }
    if (['components','evaluate-component','component-folder'].includes(action)) {
      const dir=o.dir;
      if(!dir || path.basename(dir)!==dir || dir.startsWith('.') || projects.read().assignments[dir]!==id)
        throw Error('Choose a run in this project.');
      const folder=path.join(runs,dir);
      if(!fs.lstatSync(folder).isDirectory()) throw Error('Invalid reference run.');
      const history=path.join(cwd,'.experiments',dir);
      if(action==='components') {
        const files=(await request(id,{action:'list'})).files.filter(n=>n.endsWith('.py'))
          .map(name=>({name,version:digest(read(path.join(cwd,name)))}));
        const results=!fs.existsSync(history)?[]:fs.readdirSync(history).filter(k=>/^[0-9]+-[a-f0-9-]+$/.test(k))
          .sort().reverse().flatMap(k=>{
            try { return [{...JSON.parse(read(path.join(history,k,'result.json'))),key:k}]; }
            catch { return []; }
          });
        return {files,results};
      }
      if(action==='component-folder') {
        if(!/^[0-9]+-[a-f0-9-]+$/.test(o.key)) throw Error('Invalid experiment.');
        return shell.openPath(path.join(history,o.key));
      }
      if(!allowed(name)||!name.endsWith('.py')) throw Error('Choose a Python module.');
      const file=path.join(cwd,name);
      if(digest(read(file))!==o.version) throw Error('File changed. Reopen the Experiments tab.');
      if(updating.has(id)||jobs.has(id+':custom')) throw Error('A local job is running.');
      const out=path.join(history,Date.now()+'-'+randomUUID());
      const job=execute(envPaths(id).selected,['-m','mlagent.developer',folder,file,o.version,out],
        {cwd:root,timeout:900000,maxBuffer:2*1024*1024,env:{...process.env,PYTHONPATH:[root,cwd].join(path.delimiter),OMP_NUM_THREADS:'1'}});
      jobs.set(id+':custom',{proc:job.child,kind:'custom'});
      try { await job; }
      catch(err) { throw Error(err.stderr?.trim().split('\n').pop()||err.message); }
      finally { if(jobs.get(id+':custom')?.proc===job.child) jobs.delete(id+':custom'); }
      return request(id,{action:'components',dir});
    }
    if (action==='pipeline') {
      const dir=o.dir;
      if (!dir || path.basename(dir)!==dir || dir.startsWith('.') || projects.read().assignments[dir]!==id)
        throw Error('Choose a run in this project.');
      const base=path.join(runs,dir);
      if (!fs.lstatSync(base).isDirectory()) throw Error('Invalid run.');
      const record=JSON.parse(fs.readFileSync(path.join(base,'run.json'),'utf8'));
      if (record.status!=='completed' || !record.winner || !record.config.data || !record.dataset_id)
        throw Error('Choose a completed run with saved data.');
      return '# MLAgent reference ' + JSON.stringify(dir) + '\n' + pipelineScript(record,root);
    }
    if (action==='stop') return stop(key);
    if (action==='end') return stop(term);
    if (action==='terminal') {
      if (process.platform==='win32') throw Error('The terminal requires a POSIX shell.');
      launch(id,'terminal',cwd,null,token);
      return;
    }
    if (action==='input' || action==='resize') {
      const job=jobs.get(term);
      if (!job || job.token!==token) return;
      const msg=action==='input'?{data:String(o.data)}:{cols:o.cols,rows:o.rows};
      if (action==='resize' && ![o.cols,o.rows].every(n=>Number.isInteger(n)&&n>0&&n<65536)) return;
      job.proc.stdin.write(JSON.stringify(msg)+'\n');
      return;
    }
    if (!allowed(name)) throw Error('Use a simple .py or .ipynb filename.');
    const file=path.join(cwd,name);
    if (action==='read') {
      const text=read(file);
      return {text,version:digest(text)};
    }
    if (action==='revision') {
      if (!/^[0-9a-f]{64}$/.test(o.version)) throw Error('Invalid revision.');
      const text = read(path.join(cwd,'.revisions',o.version));
      if (digest(text)!==o.version) throw Error('Revision contents changed.');
      return {text,current:fs.existsSync(file) && digest(read(file))===o.version};
    }
    if (action==='save') {
      if (typeof o.text!=='string' || Buffer.byteLength(o.text)>maxBytes) throw Error('File exceeds 8 MB.');
      if (o.version==null) {
        try { fs.writeFileSync(file,o.text,{flag:'wx',mode:0o600}); }
        catch(err) {
          if(err.code==='EEXIST') throw Error('File already exists. Choose a different filename.');
          throw err;
        }
      }
      else {
        if (digest(read(file))!==o.version) throw Error('File changed on disk. Save a copy or reload.');
        const tmp=file+'.'+randomUUID();
        fs.writeFileSync(tmp,o.text,{flag:'wx',mode:0o600});
        fs.renameSync(tmp,file);
      }
      const version = digest(o.text);
      const revisions = path.join(cwd,'.revisions');
      fs.mkdirSync(revisions,{recursive:true});
      const snapshot = path.join(revisions,version);
      if (!fs.existsSync(snapshot)) fs.writeFileSync(snapshot,o.text,{flag:'wx',mode:0o600});
      return version;
    }
    if (action==='export') {
      const result=await dialog.showSaveDialog({defaultPath:name});
      if (!result.canceled) fs.writeFileSync(result.filePath,read(file));
      return;
    }
    if (action==='run' && name.endsWith('.py')) {
      if (digest(read(file))!==o.version) throw Error('File changed since saving.');
      launch(id,'script',cwd,name,token);
      return;
    }
    if (action==='cell' && name.endsWith('.ipynb')) {
      const job=jobs.get(key) || launch(id,'notebook',cwd,name,token);
      if (job.busy || job.name!==name || job.token!==token) throw Error('Reset the Python session first.');
      job.busy=true;
      job.proc.stdio[3].write(JSON.stringify({source:o.source,count:++job.count})+'\n');
      return;
    }
    throw Error('Unknown developer action.');
  }
  // The saved text of a local experiment, a file the user already chose to run on this reference.
  function component(id,dir,key) {
    if(!dir || path.basename(dir)!==dir || dir.startsWith('.') || projects.read().assignments[dir]!==id ||
       !/^[0-9]+-[a-f0-9-]+$/.test(key)) throw Error('Choose a local experiment of this project.');
    const saved=path.join(folder(id),'.experiments',dir,key);
    const result=JSON.parse(read(path.join(saved,'result.json')));
    if(!result.components.some(k=>k!=='scorer')) throw Error('Only an estimator or transformer can be packaged.');
    return {name:result.module,source:read(path.join(saved,'source.py'))};
  }
  function release(id) {
    if(updating.has(id)) throw Error('Wait for the Python environment to finish updating.');
    for(const key of jobs.keys()) if(key.startsWith(id+':')) stop(key);
  }
  return {request,component,release,close(){for(const key of jobs.keys()) stop(key);}};
}
module.exports={developer,pipelineScript};
