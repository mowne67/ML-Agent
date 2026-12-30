// Native offline workflow. Set MLAGENT_TEST_TUNNEL=1 to test serving the Wine demo through a temporary public tunnel.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const {app,BrowserWindow,dialog} = require('electron');
const {execFileSync,spawn,execFile} = require('node:child_process');
const runFile = require('node:util').promisify(execFile);
const root=fs.mkdtempSync(path.join(os.tmpdir(),'mlagent-production-'));
app.setPath('userData',path.join(root,'profile'));
for(const name of ['mlagent','.venv']) fs.symlinkSync(path.resolve(name),path.join(root,name),'dir');
fs.cpSync('gui',path.join(root,'gui'),{recursive:true,filter:f=>path.basename(f)!=='node_modules'});
const base=path.join(root,'runs','base');
execFileSync('.venv/bin/python',['-m','mlagent.cli','run','demo:wine','--planner=fake','--target=target',
  '--folds=2','--max-experiments=1','--out',base]);
fs.cpSync(base,path.join(root,'runs','second'),{recursive:true});
const csv=path.join(root,'test.csv');
execFileSync('.venv/bin/python',['-c','from mlagent.cli import load_frame;import sys;load_frame("demo:wine").to_csv(sys.argv[1],index=False)',csv]);
dialog.showOpenDialog=async()=>({filePaths:[csv]});
dialog.showSaveDialog=async opts=>({filePath:path.join(root,opts.defaultPath)});
require(path.join(root,'gui/main.js'));
const errors=[];
let tunnel;
app.on('web-contents-created',(_,wc)=>wc.on('console-message',m=>{if(m.level==='error') errors.push(m.message);}));
app.whenReady().then(async()=>{
  const win=BrowserWindow.getAllWindows()[0];
  const exec=code=>win.webContents.executeJavaScript(code);
  async function until(code) {
    const started=Date.now();
    while(!await exec('!!('+code+')')) {
      if(errors.length || await exec("!!document.querySelector('.production [role=alert]')") || Date.now()-started>25000)
        throw Error(code+' '+errors.join(' ')+' '+await exec('document.body.innerText.slice(-900)'));
      await new Promise(resolve=>setTimeout(resolve,80));
    }
  }
  if(win.webContents.isLoading()) await new Promise(resolve=>win.webContents.once('did-finish-load',resolve));
  const click=async action=>{
    await exec(`document.querySelector('[data-prod="${action}"]').click()`);
    await until("!prodState().busy && !prodState().error");
  };
  await until("document.querySelector('.overview')");
  await until("$('tour')?.open");   // a new profile starts with the tour
  await exec("$('tour-skip').click()");
  for(const dir of ['base','second']) {
    await exec(`openTab('run:${dir}')`);
    await exec("document.querySelector('[data-action=prod-run]').click()");
    await until("document.getElementById('prod-form')");
    assert.equal(await exec("document.querySelector('#prod-form select').value"),dir);
    await exec("document.getElementById('prod-form').requestSubmit()");
    await until("document.querySelector('[data-prod=approve]')");
    await click('approve');
    await click('promote');
  }
  await click('rollback');
  assert.equal(await exec("prodSelected(prodState().data).version"),1);
  await click('monitor');
  await exec("const select=document.querySelector('[name=challenger]');select.selectedIndex=1;select.dispatchEvent(new Event('input',{bubbles:true}))");
  await click('predict');
  assert.equal(await exec("prodState().data.batch.challenger.disagreement"),0);
  assert.equal(await exec("prodState().data.batch.score.rows"),178);
  assert.ok(fs.existsSync(path.join(root,'predictions.csv')));
  assert.equal(await exec("document.querySelectorAll('.prod-trends svg').length"),0);
  await click('batch');
  assert.equal(await exec("document.querySelectorAll('.prod-trends svg').length"),2);
  assert.equal(await exec("document.querySelectorAll('.prod-history tr').length"),3);
  assert.ok(await exec("productionContext().includes('\"checks\":[{')"));
  // A scoring that finished in the background shows up without a click, with what the schedule did before.
  const shown=JSON.parse(await exec("JSON.stringify({id:prodState().data.id,project:project.id,model:prodSelected(prodState().data).name})"));
  const history=path.join(root,'runs','.workspace','production',shown.project,shown.id,'history.jsonl');
  fs.appendFileSync(history,fs.readFileSync(history,'utf8').split('\n')[0]+'\n');
  fs.mkdirSync(path.join(root,'runs','.schedules'));
  const last={at:Date.now(),text:'Scored 178 rows.',running:false};
  fs.writeFileSync(path.join(root,'runs','.schedules','k.json'),JSON.stringify({key:'k',kind:'score',project:shown.project,model:shown.model,
    data:csv,output:path.join(root,'scored.csv'),every:'daily',next:Date.now()/1000+9999,last,history:[{at:1,text:'Scoring failed. No file.',failed:true},last]}));
  await exec("refreshSchedules()");
  await until("document.querySelectorAll('.prod-history tr').length===4");
  assert.ok(await exec("document.querySelector('.scoring details').textContent.includes('No file')"));
  // An unchanged poll leaves an opened list alone.
  await exec("document.querySelector('.scoring details').open=true;refreshSchedules()");
  assert.ok(await exec("document.querySelector('.scoring details').open"));
  await click('deploy');
  // One button takes a version from its registration to a running server, and quitting then asks first.
  await exec("prodRequest('list',{id:prodState().data.versions.find(v=>v.stage==='approved').id})");
  await click('golive');
  assert.deepEqual(await exec("(v=>[v.stage,prodState().data.live.id===v.id,prodState().tab,$('prod-badge').textContent])(prodSelected(prodState().data))"),['production',true,'deploy','Live']);
  await click('test');
  assert.ok(await exec("prodState().reply.results.length===1 && /Predicts/.test(main.innerText)"));
  const asked=[], box=dialog.showMessageBox;
  dialog.showMessageBox=async(_,o)=>{asked.push(o.message);return {response:1};};
  app.quit();
  await new Promise(resolve=>setTimeout(resolve,300));
  assert.match(asked.join(),/^\S+ v2 is live on this computer\.$/);
  assert.equal(await exec("api.production(project.id,{action:'list'}).then(d=>!!d.live)"),true);
  dialog.showMessageBox=box;
  await click('stop');
  await click('export');
  assert.ok(fs.existsSync(path.join(root,'model.zip')));
  if(process.env.MLAGENT_TEST_TUNNEL==='1') {
    await click('start');
    const port=await exec('new URL(prodState().data.live.url).port');
    tunnel=spawn('cloudflared',['tunnel','--url','http://localhost:'+port]);
    const url=await new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>reject(Error('No tunnel URL')),30000);
      tunnel.on('error',reject);
      tunnel.stderr.on('data',chunk=>{
        const match=chunk.toString().match(/https:\/\/[a-z0-9-]+\.trycloudflare\.com/);
        if(match) {clearTimeout(timer);resolve(match[0]);}
      });
    });
    console.log('Temporary native smoke-test tunnel',url);
    await click('test');
    assert.equal(await exec("prodState().reply.results.length"),1);
    assert.equal(await exec("prodState().data.traffic.rows"),1);
    assert.ok(!await exec("threadContext().includes(prodState().data.live.token)"));
    const host=new URL(url).hostname;
    let address;
    for(let attempt=0;attempt<12 && !address;attempt++) {
      await new Promise(resolve=>setTimeout(resolve,1200));
      const ips=await require('node:dns').promises.resolve4(host).catch(()=>[]);
      address=ips[0];
    }
    const resolve=address?['--resolve',host+':443:'+address]:[];
    const {stdout}=await runFile('curl',[...resolve,'--fail','--silent','--show-error','--retry','8','--retry-all-errors',
      '--retry-delay','3','--max-time','8',url+'/health']);
    assert.equal(JSON.parse(stdout).status,'ready');
    tunnel.kill();
    await click('stop');
    assert.equal(await exec("prodState().data.live"),null);
  }
  win.reload();
  await new Promise(resolve=>win.webContents.once('did-finish-load',resolve));
  await until("document.querySelector('.prod-event')");
  assert.equal(await exec("prodState().data.versions.length"),2);
  assert.deepEqual(errors,[]);
  console.log('Production workflow passed');
  app.quit();
}).catch(err=>{tunnel?.kill();console.error(err);app.exit(1);});
app.on('will-quit',()=>{tunnel?.kill();fs.rmSync(root,{recursive:true,force:true});});
