const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');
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
    '# Run with the MLAgent Python environment. Only development folds are scored.',
    'from sklearn.model_selection import cross_val_score',
    'from mlagent.developer import reference',
    '',
    'plan = ' + literal(plan),
    'config = ' + literal(config),
    'fingerprint = ' + JSON.stringify(record.dataset_id),
    'X, y, folds, pipeline = reference(config, fingerprint, plan)',
    '',
    '# Customize preprocessing or replace the estimator here. For example,',
    '# from sklearn.ensemble import ' + estimator,
    '# pipeline.set_params(model=' + estimator + '(random_state=config["seed"]))',
    'print(pipeline)',
    'metric = config["metric"]',
    'scores = cross_val_score(pipeline, X, y, cv=folds, scoring=metric, error_score="raise")',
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
    else if (process.platform!=='win32' && proc.pid) {
      try { process.kill(-proc.pid,'SIGKILL'); } catch { /* exited */ }
    } else proc.kill();
    const timer = setTimeout(()=>proc.kill('SIGKILL'),1500);
    timer.unref();
    proc.once('close',()=>clearTimeout(timer));
  }
  function launch(id,kind,cwd,name,token) {
    const key=id+':'+(kind==='terminal'?'shell':'python');
    if (jobs.has(key)) throw Error('Stop the running process first.');
    const args = kind==='script' ? ['-u',name] : ['-u',path.join(__dirname,'runtime.py'),kind];
    const proc=spawn(python,args,{cwd,detached:process.platform!=='win32',
      env:{...process.env,TERM:'xterm-256color',PATH:path.dirname(python)+path.delimiter+process.env.PATH,
        PYTHONPATH:[root,process.env.PYTHONPATH].filter(Boolean).join(path.delimiter)},
      stdio:['pipe','pipe','pipe',kind==='notebook'?'pipe':'ignore']});
    const job={proc,kind,token,name,busy:false,count:0};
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
    if (kind==='notebook') {
      proc.stdin.end();
      const channel=proc.stdio[3];
      channel.on('error',()=>{});
      createInterface({input:channel}).on('line',line=>{
        let result;
        try { result=JSON.parse(line); } catch { proc.kill(); return; }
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
      flush();
      emit({exit:true,code,signal});
      if (jobs.get(key)===job) jobs.delete(key);
    });
    return job;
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
    if (action==='list') return {cwd,python,files:fs.readdirSync(cwd,{withFileTypes:true})
      .filter(f=>f.isFile() && allowed(f.name)).map(f=>f.name).sort()};
    if (action==='folder') return shell.openPath(cwd);
    if (action==='import') {
      const result=await dialog.showOpenDialog({properties:['openFile'],filters:[{name:'Python or notebook',extensions:['py','ipynb']}]});
      if (result.canceled) return;
      return {name:path.basename(result.filePaths[0]),text:read(result.filePaths[0])};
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
      return pipelineScript(record,root);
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
      return digest(o.text);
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
  return {request,close(){for(const key of jobs.keys()) stop(key);}};
}
module.exports={developer,pipelineScript};
