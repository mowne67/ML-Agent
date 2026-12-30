const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {workspace} = require('../gui/workspace.cjs');
const {agentLab} = require('../gui/agent.cjs');

function fixture(t) {
  const runs = fs.mkdtempSync(path.join(os.tmpdir(),'agent-test-'));
  t.after(()=>fs.rmSync(runs,{recursive:true,force:true}));
  const projects=workspace(runs);
  const launches=[];
  const lab=agentLab({projects,runs,start(...args){launches.push(args);return {dir:'child'};}});
  const id=projects.save({name:'one',goal:'',notes:''}).id;
  projects.assign('base',id);
  fs.mkdirSync(path.join(runs,'base'));
  fs.writeFileSync(path.join(runs,'base','recipe.json'),'{}');
  fs.writeFileSync(path.join(runs,'base','run.json'),JSON.stringify({dataset_id:'test',winner:{id:1},
    status:'completed',config:{data:'source',target:'y'}}));
  const plan={id:'review',dir:'base',dataset_id:'test',baseline_id:1,baseline:{model:'rf'},
    plans:[{model:'ridge'},{model:'logreg'}],provider:'offline',budget:60,score_target:.9};
  fs.writeFileSync(path.join(runs,'.workspace',id+'.agent.json'),JSON.stringify({memory:{},history:[],pending:plan}));
  return {lab,launches,id,projects,runs};
}

test('each thread holds its own proposal, and an assistant\'s arrive through the inbox',async t=>{
  const {lab,id,runs}=fixture(t);
  const inbox=path.join(runs,'.workspace',id+'.proposals'), thread='11111111-1111-4111-8111-111111111111';
  const plan={id:'second',dir:'base',dataset_id:'test',baseline_id:1,baseline:{model:'rf'},plans:[{model:'ridge'}],
    budget:60,score_target:null,objective:'Try a linear model'};
  fs.mkdirSync(inbox);
  fs.writeFileSync(path.join(inbox,'a.json'),JSON.stringify({...plan,thread}));
  fs.writeFileSync(path.join(inbox,'b.json'),JSON.stringify({...plan,id:'third',thread:'main'}));
  fs.writeFileSync(path.join(inbox,'c.json'),JSON.stringify({...plan,id:'fourth',dir:'../elsewhere',thread}));
  fs.writeFileSync(path.join(inbox,'d.json'),'{');
  // One thread's turn never takes what another thread's assistant left.
  assert.deepEqual(lab.collect(id).added,[]);
  assert.deepEqual(fs.readdirSync(inbox),['a.json','c.json']);
  assert.deepEqual(lab.collect(id,thread).added.map(a=>a.plan.id),['second']);
  assert.deepEqual(fs.readdirSync(inbox),[]);
  assert.deepEqual(Object.keys(lab.read(id).pending).sort(),[thread,'main']);
  await assert.rejects(lab.request(id,{action:'plan',thread}),/Review the pending plan/);
  await lab.request(id,{action:'reject',id:'second'});
  assert.deepEqual(Object.keys(lab.read(id).pending),['main']);
  assert.equal(lab.read(id).pending.main.id,'review');
  // Deleting a thread drops its own proposal and no other.
  lab.forget(id,thread);
  assert.deepEqual(Object.keys(lab.read(id).pending),['main']);
  lab.forget(id,'main');
  assert.deepEqual(lab.read(id).pending,{});
});

test('a card from the assistant is kept only when it names what the person already has',t=>{
  const {lab,id,runs}=fixture(t);
  const inbox=path.join(runs,'.workspace',id+'.cards'), datasets=path.join(runs,'.workspace','datasets',id), saved='a'.repeat(32);
  const version=path.join(datasets,saved,'churn.parquet');
  fs.mkdirSync(path.dirname(version),{recursive:true});
  fs.writeFileSync(path.join(datasets,saved,'version.json'),'{}');
  const plan={kind:'run',data:'demo:wine',target:'target',task:'',positive:'',metric:'',use:'rows',column:'',holdout:20};
  let made=0;
  const leave=(card)=>fs.writeFileSync(path.join(inbox,`${++made}.json`),JSON.stringify({id:made.toString(16).padStart(32,'0'),thread:'main',created:made,reason:'A first look.',...card}));
  const kept=()=>{ const cards=lab.collectCards(id,'main',['/tmp/attached.csv']); assert.deepEqual(fs.readdirSync(inbox),[]); return cards; };
  fs.mkdirSync(inbox,{recursive:true});
  leave(plan);
  leave({...plan,data:version,task:'classification',metric:'f1_macro',use:'time',column:'signup'});
  leave({...plan,data:'/tmp/attached.csv'});
  leave({...plan,data:'/etc/passwd'});                                    // not a table the person gave
  leave({...plan,data:path.join(version,'..','..','..','other','x.parquet')});   // another project's version
  leave({...plan,metric:'r2'});                                           // a metric without its task
  leave({...plan,use:'groups'});                                          // groups without a column
  leave({...plan,holdout:90});
  leave({...plan,kind:'constructor'});
  fs.writeFileSync(path.join(inbox,'broken.json'),'{');
  const plans=kept();
  assert.deepEqual(plans.map(p=>p.data),['demo:wine',version,'/tmp/attached.csv']);
  assert.deepEqual(plans[1],{id:'2'.padStart(32,'0'),kind:'run',data:version,target:'target',task:'classification',positive:'',
    metric:'f1_macro',use:'time',column:'signup',holdout:20,reason:'A first look.'});
  // The other cards name a run or a dataset version of this project.
  const more={kind:'extend',run:'base',experiments:10,budget:600}, query={kind:'query',dataset:saved,other:'',sql:'SELECT 1'}, register={kind:'register',run:'base',name:'churn',note:''};
  for (const card of [more,query,register]) leave(card);
  for (const run of ['../base','missing','.workspace','']) leave({...more,run});
  leave({...more,experiments:1000});
  leave({...more,budget:'600; rm'});
  leave({...query,dataset:'b'.repeat(32)});
  leave({...query,other:'..'});
  const key='f'.repeat(32), model=path.join(runs,'.workspace','production',id,key);
  fs.mkdirSync(model,{recursive:true}); fs.writeFileSync(path.join(model,'schema.json'),'{}');
  leave({kind:'live',run:'base',name:'',note:'',decision:{threshold:.3,calibrate:false}});
  leave({kind:'live',version:key});
  leave({kind:'project',name:'Churn',goal:''});
  leave({kind:'live',version:'a'.repeat(32)});
  leave({kind:'live',version:'../'+key.slice(3)});
  leave({...register,decision:{threshold:3,calibrate:false}});
  leave({...register,decision:{threshold:.3,calibrate:false,rules:[]}});
  leave({kind:'project',name:' ',goal:''});
  leave({...register,name:'x'.repeat(81)});
  leave({...register,reason:''});
  assert.deepEqual(kept().map(c=>c.kind),['extend','query','register','live','live','project']);
  lab.collect(id);
  assert.deepEqual(lab.collectCards(id,'main'),[]);   // each card is read once
  const other='11111111-1111-4111-8111-111111111111';
  leave({...plan,thread:other});
  assert.deepEqual([lab.collectCards(id,'main').length,lab.collectCards(id,other).length,fs.readdirSync(inbox).length],[0,1,0]);
});

test('approval trains the queue as edited, once, and records which suggestions were kept',async t=>{
  const {lab,id,launches,runs}=fixture(t);
  // Another queue gave the run a new winner meanwhile. The suggestions can still be approved.
  const file=path.join(runs,'base','run.json');
  fs.writeFileSync(file,JSON.stringify({...JSON.parse(fs.readFileSync(file)),winner:{id:2}}));
  const kept={plan:{model:'logreg',hyperparams:{C:2}},source:'offline proposal review #2'}, own={plan:{model:'rf'},source:''};
  const action={action:'approve',id:'review',queue:{candidates:[own,kept,kept],score_target:.8},budget:90};
  for (const candidates of [[own],[{...kept,source:'offline proposal other #1'}],undefined])
    await assert.rejects(lab.request(id,{...action,queue:{candidates}}),/Keep at least one/);
  await assert.rejects(lab.request(id,{...action,queue:{candidates:[kept,{...own,component:{}}]}}),/Package local Python/);
  await assert.rejects(lab.request('local',action),/no longer pending/);
  assert.equal(launches.length,0);
  await lab.request(id,action);
  await assert.rejects(lab.request(id,action),/no longer pending/);
  assert.equal(launches.length,1);
  assert.deepEqual(launches[0],[id,'base',action.queue,90]);
  const {run,selected,budget,score_target}=lab.read(id).history[0];
  assert.deepEqual({run,selected,budget,score_target},{run:'child',selected:[1],budget:90,score_target:.8});
});

test('moved parents cannot launch and rejection preserves the decision in its own project',async t=>{
  const {lab,id,launches,projects}=fixture(t);
  projects.assign('base','local');
  await assert.rejects(lab.request(id,{action:'approve',id:'review'}),/this project/);
  await lab.request(id,{action:'reject',id:'review',reason:'Data changed'});
  assert.equal(lab.read(id).history[0].reason,'Data changed');
  assert.deepEqual(lab.read('local').history,[]);
  assert.equal(launches.length,0);
});
