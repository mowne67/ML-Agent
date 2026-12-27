const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {setTimeout: delay} = require('node:timers/promises');
const {developer} = require('../gui/developer.cjs');
const {workspace} = require('../gui/workspace.cjs');

function fixture(t, options={}) {
  const runs = fs.mkdtempSync(path.join(os.tmpdir(),'mlagent-code-'));
  const projects = workspace(runs);
  const second = projects.save({name:'Second',goal:'',notes:''}).id;
  const events = [];
  const dev = developer({root:process.cwd(),runs,projects,python:process.env.MLAGENT_PYTHON ||
    path.resolve('.venv/bin/python'),send:event=>events.push(event),...options});
  t.after(()=>{dev.close(); fs.rmSync(runs,{recursive:true,force:true});});
  const request = (action,options={},id='local')=>dev.request(id,{action,...options});
  async function wait(predicate) {
    for (let i=0;i<500;i++) {
      if(events.some(predicate)) return;
      await delay(10);
    }
    assert.fail('Missing event: '+JSON.stringify(events).slice(-500));
  }
  return {request,second,events,wait};
}

test('editor rejects conflicting writes, changed sources and paths outside a project',async t=>{
  const {request,second} = fixture(t);
  const name='analysis.py';
  const {cwd}=await request('list');
  const version=await request('save',{name,text:'print(42)'});
  assert.deepEqual(await request('read',{name}),{text:'print(42)',version});
  assert.deepEqual((await request('list',{},second)).files,[]);
  await assert.rejects(request('save',{name,text:'overwrite'}),/already exists/);
  fs.writeFileSync(path.join(cwd,name),'changed');
  await assert.rejects(request('save',{name,version,text:'rewrite'}),/changed/);
  await assert.rejects(request('run',{name,version,token:'run'}),/changed/);
  await assert.rejects(request('read',{name:'../analysis.py'}),/filename/);
  await assert.rejects(request('list',{},'unknown'));
  fs.symlinkSync(path.join(cwd,name),path.join(cwd,'link.py'));
  await assert.rejects(request('read',{name:'link.py'}),/regular/);
  await assert.rejects(request('pipeline',{dir:'unassigned'}),/project/);
});

test('notebook state persists between cells, survives errors and resets per project',async t=>{
  const {request,second,events,wait}=fixture(t);
  async function cell(source,id='local') {
    events.length=0;
    await request('cell',{name:'test.ipynb',source,token:id},id);
    await wait(e=>e.done);
    assert.ok(events.every(e=>e.id===id));
    return {text:events.map(e=>e.data).join(''),...events.at(-1)};
  }
  assert.equal((await cell('v = 41\nprint("first")\nv + 1')).text,'first\n42\n');
  assert.equal((await cell('v',second)).failed,true);
  assert.match((await cell('input()')).text,/EOFError/);
  const again=await cell('v');
  assert.equal(again.text,'41\n');
  assert.equal(again.count,3);
  assert.equal((await cell("print('α' * 90000)")).text.length,90001);
  await request('stop');
  assert.match((await cell('v')).text,/NameError/);
});

test('stopping a running script frees its slot and prevents stale output',async t=>{
  const {request,events,wait}=fixture(t);
  const name='train.py';
  let version=await request('save',{name,text:'import time\nprint("starting")\ntime.sleep(60)'});
  await request('run',{name,version,token:'first'});
  await wait(e=>e.data?.includes('starting'));
  await assert.rejects(request('run',{name,version,token:'duplicate'}),/Stop/);
  await request('stop');
  events.length=0;
  version=await request('save',{name,version,text:'print("done")'});
  await request('run',{name,version,token:'second'});
  await wait(e=>e.exit && e.code===0);
  assert.ok(events.every(e=>e.token==='second'));
  assert.equal(events.map(e=>e.data).join(''),'done\n');
});

test('IPython magics, plots and dedicated console are isolated',async t=>{
  const {request,events,wait}=fixture(t);
  await request('console',{token:'c',source:'%time answer=42\nanswer'});
  await wait(e=>e.done);
  assert.match(events.map(e=>e.data).join(''),/42/);
  events.length=0;
  await request('cell',{name:'plots.ipynb',token:'b',source:'%matplotlib inline\nimport matplotlib.pyplot as plt\nprint("answer" in globals())\nplt.plot([1,3,2]);'});
  await wait(e=>e.done);
  assert.match(events.map(e=>e.data).join(''),/False/);
  assert.ok(events.some(e=>e.rich?.['image/png']?.startsWith('iVBOR')),events.map(e=>e.data).join(''));
});

test('environment changes require idle sessions and cannot install into app Python', async t=>{
  const {request}=fixture(t);
  const info=await request('environment',{op:'list'});
  assert.equal(info.project,false);
  assert.ok(info.packages.some(p=>p.name.toLowerCase()==='ipython'));
  await assert.rejects(request('environment',{op:'install',spec:'requests'}),/project environment/);
  await request('console',{token:'c',source:'1'});
  await assert.rejects(request('environment',{op:'create'}),/Reset/);
});

test('packages are read with the uv the app carries', async t=>{
  const folder=fs.mkdtempSync(path.join(os.tmpdir(),'mlagent-uv-')), uv=path.join(folder,'uv');
  t.after(()=>fs.rmSync(folder,{recursive:true,force:true}));
  fs.writeFileSync(uv,`#!/bin/sh\necho '[{"name":"carried","version":"1"}]'\n`,{mode:0o755});
  const {request}=fixture(t,{uv});
  assert.equal((await request('environment',{op:'list'})).packages[0].name,'carried');
});

test('project Python, package operations and editor selection are scoped to a project',async t=>{
  const {request}=fixture(t);
  const info=await request('environment',{op:'create'});
  assert.equal(info.project,true);
  assert.ok(info.packages.some(p=>p.name==='scikit-learn'));
  assert.equal((await request('list')).python,info.python);
  await assert.rejects(request('environment',{op:'install',spec:'--system'}),/name/);
  const added=await request('environment',{op:'install',spec:'iniconfig'});
  assert.ok(added.packages.some(p=>p.name==='iniconfig'));
  const removed=await request('environment',{op:'uninstall',spec:'iniconfig'});
  assert.ok(!removed.packages.some(p=>p.name==='iniconfig'));
  assert.equal((await request('environment',{op:'default'})).project,false);
  assert.equal((await request('environment',{op:'select'})).python,info.python);
  await assert.rejects(request('editor',{editor:'anything'}),/Cursor/);
});

test('older code revisions reopen without overwriting a newer file',async t=>{
  const {request,second}=fixture(t);
  const name='pipeline.py';
  const version=await request('save',{name,text:'print(1)'});
  await request('save',{name,text:'print(2)',version});
  assert.deepEqual(await request('revision',{name,version}),{current:false,text:'print(1)'});
  assert.equal((await request('read',{name})).text,'print(2)');
  await assert.rejects(request('revision',{name,version},second));
  await assert.rejects(request('revision',{name,version:'../invalid'}));
});

test('an idle session completes names, lists variables and exports a DataFrame',async t=>{
  const {request,events,wait}=fixture(t);
  const session={name:'test.ipynb',token:'local'};
  assert.equal(await request('variables',session),null);
  events.length=0;
  await request('cell',{...session,source:'import pandas as pd\nframe = pd.DataFrame({"a":[1,2,3],"b":[4,5,6]}).set_index("a")\ncount = 3'});
  assert.equal(await request('complete',{...session,line:'frame.he'}),null);
  await wait(e=>e.done);
  const found=await request('complete',{...session,line:'x = frame.he'});
  assert.deepEqual([found.text,found.matches.includes('.head')],['.he',true]);
  assert.deepEqual((await request('variables',session)).map(v=>[v.name,v.type,v.size,v.frame]),
    [['frame','DataFrame','3 × 1',true],['count','int','',false]]);
  const file=await request('frame',{...session,variable:'frame'});
  assert.equal(path.basename(file),'frame.parquet');
  assert.ok(fs.statSync(file).size>0);
  await assert.rejects(request('frame',{...session,variable:'count'}),/DataFrame/);
  await assert.rejects(request('frame',{...session,variable:'../x'}),/variable/);
  assert.equal(await request('variables',{...session,token:'other'}),null);
});
