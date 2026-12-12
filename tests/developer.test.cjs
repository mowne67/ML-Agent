const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {setTimeout: delay} = require('node:timers/promises');
const {developer} = require('../gui/developer.cjs');
const {workspace} = require('../gui/workspace.cjs');

function fixture(t) {
  const runs = fs.mkdtempSync(path.join(os.tmpdir(),'mlagent-code-'));
  const projects = workspace(runs);
  const second = projects.save({name:'Second',goal:'',notes:''}).id;
  const events = [];
  const dev = developer({root:process.cwd(),runs,projects,python:process.env.MLAGENT_PYTHON ||
    path.resolve('.venv/bin/python'),send:event=>events.push(event)});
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
