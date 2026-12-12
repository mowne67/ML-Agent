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
    plans:[{model:'ridge'},{model:'logreg'}],budget:60,score_target:.9};
  fs.writeFileSync(path.join(runs,'.workspace',id+'.agent.json'),JSON.stringify({memory:{},history:[],pending:plan}));
  return {lab,launches,id,projects};
}

test('approval uses the stored proposal once, with the selected plans in order',async t=>{
  const {lab,id,launches}=fixture(t);
  const action={action:'approve',id:'review',selected:[1,1],budget:9999};
  await assert.rejects(lab.request(id,{...action,selected:[2]}),/Select proposed/);
  await assert.rejects(lab.request('local',action),/no longer pending/);
  assert.equal(launches.length,0);
  await lab.request(id,action);
  await assert.rejects(lab.request(id,action),/no longer pending/);
  assert.equal(launches.length,1);
  assert.equal(launches[0][3],60);
  assert.deepEqual(launches[0][2].candidates.map(c=>c.plan.model),['rf','logreg']);
  assert.equal(lab.read(id).history[0].run,'child');
});

test('moved parents cannot launch and rejection preserves the decision in its own project',async t=>{
  const {lab,id,launches,projects}=fixture(t);
  projects.assign('base','local');
  await assert.rejects(lab.request(id,{action:'approve',id:'review',selected:[0]}),/this project/);
  await lab.request(id,{action:'reject',id:'review',reason:'Data changed'});
  assert.equal(lab.read(id).history[0].reason,'Data changed');
  assert.deepEqual(lab.read('local').history,[]);
  assert.equal(launches.length,0);
});
