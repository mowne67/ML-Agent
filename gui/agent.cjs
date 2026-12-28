// Project decisions live outside chat transcripts and immutable training records.
const fs = require('node:fs');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { spawn } = require('node:child_process');

function agentLab({ root, projects, python, runs, start }) {
  const jobs = new Map();
  const file = id => path.join(runs, '.workspace', projects.project(id).id + '.agent.json');
  const read = id => {
    const src = file(id);
    const state = fs.existsSync(src) ? JSON.parse(fs.readFileSync(src, 'utf8')) : { memory:{}, history:[] };
    // One open proposal per research thread. Earlier files held a single one.
    if (!state.pending || state.pending.id) state.pending = state.pending ? {main:state.pending} : {};
    return state;
  };
  function save(id, state) {
    const dst = file(id);
    fs.mkdirSync(path.dirname(dst), {recursive:true});
    const tmp = dst + '.' + randomUUID();
    fs.writeFileSync(tmp, JSON.stringify(state,null,2), {mode:0o600});
    fs.renameSync(tmp,dst);
    return state;
  }
  function parent(id, dir) {
    const {assignments} = projects.read();
    if (typeof dir !== 'string' || !dir || dir.startsWith('.') || path.basename(dir)!==dir ||
        assignments[dir]!==id) throw new Error('Choose a run in this project.');
    const folder = path.join(runs,dir);
    if (!fs.lstatSync(folder).isDirectory() || !fs.existsSync(path.join(folder,'recipe.json')))
      throw new Error('A saved training recipe is required.');
    const record = JSON.parse(fs.readFileSync(path.join(folder,'run.json'),'utf8'));
    if (record.status!=='completed' || !record.config.data || !record.winner) throw new Error('Choose a completed run.');
    return record;
  }
  function generate(id, payload) {
    return new Promise((resolve,reject)=>{
      const proc = spawn(python,['-m','mlagent.agent'],{cwd:root,detached:process.platform!=='win32'});
      let out='', err='', cancelled='';
      const cancel = reason => {
        cancelled = reason;
        try {
          if (process.platform!=='win32' && proc.pid) process.kill(-proc.pid,'SIGTERM');
          else proc.kill();
        } catch { /* already closed */ }
      };
      const timer = setTimeout(()=>cancel('Planning timed out. Try fewer candidates.'), 600000);
      jobs.set(id,cancel);
      proc.on('error',e=>{ err=e.message; });
      proc.stderr.on('data',b=>{ err=(err+b).slice(-3000); });
      proc.stdout.setEncoding('utf8').on('data',b=>{ out+=b; });
      proc.on('close',code=>{
        clearTimeout(timer);
        jobs.delete(id);
        if (cancelled || code) return reject(new Error(cancelled || err.trim().split('\n').pop() || 'Planner failed.'));
        try { resolve(JSON.parse(out)); } catch { reject(new Error('Invalid planner response.')); }
      });
      proc.stdin.on('error',()=>{});
      proc.stdin.end(JSON.stringify(payload));
    });
  }
  // Proposals an assistant left through its tools. Each becomes the open proposal of its thread.
  function collect(id) {
    const inbox = path.join(runs, '.workspace', projects.project(id).id + '.proposals');
    const state = read(id), added = [];
    for (const name of fs.existsSync(inbox) ? fs.readdirSync(inbox).filter(n=>n.endsWith('.json')).sort() : []) {
      const src = path.join(inbox,name);
      try {
        const {thread,...plan} = JSON.parse(fs.readFileSync(src,'utf8'));
        parent(id,plan.dir);
        if (/^(main|[a-f0-9-]{36})$/.test(thread) && typeof plan.id==='string' && Array.isArray(plan.plans)
            && typeof plan.objective==='string' && !state.pending[thread]) {
          state.pending[thread]=plan;
          added.push({thread,plan});
        }
      } catch { /* an unreadable or stale proposal is dropped */ }
      fs.rmSync(src,{force:true});
    }
    if (added.length) save(id,state);
    return {state,added};
  }
  // Run plans an assistant left through its tools. A plan only fills in New run, and only for a table the person already
  // has: a sample, a dataset version of this project, or a file they attached to the conversation.
  const SAMPLES = ['demo:breast_cancer','demo:wine','demo:diabetes'];
  const METRICS = {classification:['accuracy','balanced_accuracy','f1_macro','f1_weighted','neg_log_loss'],
    regression:['neg_root_mean_squared_error','neg_mean_absolute_error','r2']};
  function collectRuns(id, attached=[]) {
    const owner = projects.project(id).id, inbox = path.join(runs,'.workspace',owner+'.runplans');
    const versions = path.join(runs,'.workspace','datasets',owner)+path.sep, plans = [];
    const text = (v,max) => typeof v==='string' && v.length<=max;
    for (const name of fs.existsSync(inbox) ? fs.readdirSync(inbox).filter(n=>n.endsWith('.json')).sort() : []) {
      const src = path.join(inbox,name);
      try {
        const p = JSON.parse(fs.readFileSync(src,'utf8'));
        const known = SAMPLES.includes(p.data) || attached.includes(p.data) || text(p.data,4096) && path.resolve(p.data).startsWith(versions);
        if (known && /^(main|[a-f0-9-]{36})$/.test(p.thread) && /^[a-f0-9]{32}$/.test(p.id) && text(p.target,300) && p.target
            && ['','classification','regression'].includes(p.task) && text(p.positive,300)
            && (!p.metric || METRICS[p.task]?.includes(p.metric)) && ['rows','groups','time'].includes(p.use)
            && text(p.column,300) && (p.use==='rows')===!p.column && Number.isFinite(p.holdout) && p.holdout>=5 && p.holdout<=50
            && text(p.reason,600) && p.reason) {
          plans.push({thread:p.thread, plan:{id:p.id, data:p.data, target:p.target, task:p.task, positive:p.positive,
            metric:p.metric||'', use:p.use, column:p.column, holdout:p.holdout, reason:p.reason}});
        }
      } catch { /* an unreadable plan is dropped */ }
      fs.rmSync(src,{force:true});
    }
    return plans;
  }
  // A deleted thread takes its open proposal with it.
  function forget(id, thread) {
    const state = read(id);
    if (!state.pending[thread]) return;
    delete state.pending[thread];
    save(id,state);
  }
  async function request(id, o) {
    const state = read(id);
    const thread = o.thread ?? 'main';
    if (!/^(main|[a-f0-9-]{36})$/.test(thread)) throw new Error('Unknown thread.');
    if (o.action==='cancel') { jobs.get(id)?.('Planning cancelled.'); return; }
    if (jobs.has(id)) throw new Error('Planning is already in progress.');
    if (o.action==='memory') {
      for (const key of ['dataset','constraints','risks','decisions','questions']) {
        const v = o.memory[key] ?? '';
        if (typeof v!=='string' || v.length>900) throw new Error('Use up to 900 characters per memory field.');
        state.memory[key]=v.trim();
      }
      return {state:save(id,state)};
    }
    if (o.action==='plan') {
      if (state.pending[thread]) throw new Error('Review the pending plan first.');
      const original = parent(id,o.dir);
      if (!['offline','codex','claude','opencode','llm'].includes(o.provider) ||
          !['explore','refine','speed'].includes(o.focus) || typeof o.objective!=='string' ||
          !o.objective.trim() || o.objective.length>1000 || !Number.isInteger(o.limit) || o.limit<1 || o.limit>5 ||
          !Number.isInteger(o.budget) || o.budget<10 || o.budget>86400 ||
          (o.score_target!==null && !Number.isFinite(o.score_target))) throw new Error('Check the goal and limits.');
      const p = projects.project(id);
      const spec = { objective:o.objective.trim(), focus:o.focus, provider:o.provider, limit:o.limit,
        score_target:o.score_target, budget:o.budget, memory:{goal:p.goal,notes:p.notes,...state.memory},
        decisions:state.history.slice(0,6).map(h=>({objective:h.objective,decision:h.decision,reason:h.reason})) };
      const files = [o.dir,...Object.entries(projects.read().assignments)
        .filter(([dir,owner])=>owner===id && dir!==o.dir && !dir.startsWith('.') && path.basename(dir)===dir)
        .map(([dir])=>dir).sort().reverse().slice(0,30)]
        .map(dir=>path.join(runs,dir,'run.json')).filter(f=>fs.existsSync(f));
      const declined = state.history.filter(h=>h.dir===o.dir && h.decision==='reject')
        .slice(0,6).flatMap(h=>h.plans);
      const result = await generate(id,{files,spec:{...spec,declined}});
      if (parent(id,o.dir).dataset_id!==original.dataset_id) throw new Error('Parent data changed.');
      const {memory,decisions,...settings} = spec;
      state.pending[thread]={...result,...settings,id:randomUUID(),dir:o.dir,created:Date.now()};
      return {state:save(id,state)};
    }
    const owner = Object.keys(state.pending).find(key=>state.pending[key].id===o.id);
    const plan = state.pending[owner];
    if (!plan) throw new Error('This plan is no longer pending.');
    if (!['approve','reject'].includes(o.action)) throw new Error('Unknown plan decision.');
    const entry = {...plan,decision:o.action,reason:String(o.reason||'').slice(0,500),decided:Date.now()};
    let launch;
    if (o.action==='approve') {
      const r = parent(id,plan.dir);
      if (r.dataset_id!==plan.dataset_id) throw new Error('The parent changed. Generate a fresh plan.');
      // The person may have edited the suggestions or added their own candidates, so their queue is what trains.
      const queue = o.queue, sources = Array.isArray(queue?.candidates) ? queue.candidates.map(c=>c?.source) : [];
      if (queue?.candidates?.some?.(c=>c?.component)) throw new Error('Package local Python from its experiment row.');
      entry.selected=plan.plans.map((_,i)=>i).filter(i=>sources.includes(plan.provider+' proposal '+plan.id+' #'+(i+1)));
      if (!entry.selected.length) throw new Error('Keep at least one suggestion in the queue.');
      const {dir,queued,separate} = await start(id,plan.dir,queue,o.budget);
      Object.assign(state,read(id));   // another request can have saved while the start was being checked
      Object.assign(entry,{run:dir,budget:o.budget,score_target:queue.score_target ?? null});
      launch={dir,queued,separate,queue,target:r.config.target,data:r.config.data};
    }
    delete state.pending[owner];
    state.history.unshift(entry);
    return {state:save(id,state),launch};
  }
  return {read,request,collect,collectRuns,forget,close(){ for (const cancel of jobs.values()) cancel('Closing app.'); }};
}
module.exports={agentLab};
