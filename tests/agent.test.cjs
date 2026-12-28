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
  assert.deepEqual(lab.collect(id).added.map(a=>a.plan.id),['second']);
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

test('a run plan from the assistant is kept only for a table the person already has',t=>{
  const {lab,id,runs}=fixture(t);
  const inbox=path.join(runs,'.workspace',id+'.runplans'), version=path.join(runs,'.workspace','datasets',id,'a'.repeat(32),'churn.parquet');
  const plan={thread:'main',data:'demo:wine',target:'target',task:'',positive:'',metric:'',use:'rows',column:'',holdout:20,reason:'A first look.'};
  const leave=(n,change)=>fs.writeFileSync(path.join(inbox,n+'.json'),JSON.stringify({...plan,id:String(n).repeat(32),...change}));
  fs.mkdirSync(inbox,{recursive:true});
  leave(1,{});
  leave(2,{data:version,task:'classification',metric:'f1_macro',use:'time',column:'signup'});
  leave(3,{data:'/tmp/attached.csv'});
  leave(4,{data:'/etc/passwd'});                                    // not a table the person gave
  leave(5,{data:path.join(version,'..','..','..','other','x.parquet')});   // another project's version
  leave(6,{metric:'r2'});                                           // a metric without its task
  leave(7,{use:'groups'});                                          // groups without a column
  leave(8,{holdout:90});
  leave(9,{thread:'../main'});
  fs.writeFileSync(path.join(inbox,'broken.json'),'{');
  const kept=lab.collectRuns(id,['/tmp/attached.csv']);
  assert.deepEqual(kept.map(k=>k.plan.id[0]),['1','2','3']);
  assert.deepEqual(kept[1],{thread:'main',plan:{id:'2'.repeat(32),data:version,target:'target',task:'classification',positive:'',
    metric:'f1_macro',use:'time',column:'signup',holdout:20,reason:'A first look.'}});
  assert.deepEqual(fs.readdirSync(inbox),[]);   // each plan is read once
  assert.deepEqual(lab.collectRuns(id),[]);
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
