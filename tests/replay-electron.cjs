// Native, offline project → portable ZIP → replay → registry.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const {app,BrowserWindow,dialog} = require('electron');
const {execFileSync} = require('node:child_process');
const root=fs.mkdtempSync(path.join(os.tmpdir(),'mlagent-replay-'));
app.setPath('userData',path.join(root,'profile'));
for(const name of ['mlagent','.venv']) fs.symlinkSync(path.resolve(name),path.join(root,name),'dir');
fs.cpSync('gui',path.join(root,'gui'),{recursive:true,filter:f=>path.basename(f)!=='node_modules'});
const base=path.join(root,'runs','base');
execFileSync('.venv/bin/python',['-m','mlagent.cli','run','demo:wine','--planner=fake','--target=target',
  '--folds=2','--max-experiments=1','--out',base]);
const archive=path.join(root,'example.zip');
dialog.showOpenDialog=async()=>({filePaths:[archive]});
dialog.showSaveDialog=async()=>({filePath:archive});
require(path.join(root,'gui/main.js'));
const errors=[];

app.on('web-contents-created',(_,wc)=>wc.on('console-message',m=>{if(m.level==='error') errors.push(m.message);}));
app.whenReady().then(async()=>{
  const win=BrowserWindow.getAllWindows()[0];
  const exec=code=>win.webContents.executeJavaScript(code);
  async function until(code) {
    const started=Date.now();
    while(!await exec('!!('+code+')')) {
      if(errors.length || await exec("!!document.querySelector('.page [role=alert]')") || Date.now()-started>25000)
        throw Error(code+' '+errors.join(' ')+' '+await exec('document.body.innerText.slice(-900)'));
      await new Promise(resolve=>setTimeout(resolve,80));
    }
  }
  if(win.webContents.isLoading()) await new Promise(resolve=>win.webContents.once('did-finish-load',resolve));
  const click=selector=>exec('document.querySelector('+JSON.stringify(selector)+').click()');
  await until("document.querySelector('.workflow [data-step=reproduce]')");
  await until("$('tour')?.open");   // a new profile starts with the tour
  await exec("$('tour-skip').click()");
  await click('[data-step=reproduce]');
  await until("document.querySelector('[data-op=export]')");
  assert.deepEqual(await exec("[state.view,state.run.dir,main.querySelector('.studio-sections [aria-pressed=true]').textContent]"),['run','base','Reproduce']);
  assert.equal(await exec("$('replay-rows').checked"),false);
  await click('#replay-rows');
  await click('[data-op=export]');
  await until("replayState().info.filename");
  assert.ok(fs.existsSync(archive));
  await exec("openTool('runs')");
  await click('.runs-page [data-action=replay-import]');
  await until("replayState().info?.archive");
  assert.equal(await exec("replayState().info.data"),'matched');
  await click('[data-op=rebuild]');
  await until("document.querySelector('.replay-diff')");
  assert.equal(await exec("replayState().info.comparison.status"),'matched');
  const dir=await exec('replayState().info.created');
  assert.equal(await exec('projectRuns().length'),2);
  // An older run that was opened last is the one Overview shows, so it is also the one to reproduce.
  assert.equal(await exec('workflowRuns()[0].dir'),dir);
  await exec("resumeTab(runKey('base'))");
  await until("state.run?.dir==='base'");
  assert.equal(await exec("state.run.page+replayState().info.filename"),'replayexample.zip');   // its checks are still there
  await exec("actions.overview()");
  assert.equal(await exec("$('wf-run').value"),'base');
  await exec("openPalette(); $('command').value='reproduce verify'; searchCommands(); $('results').querySelector('button').click()");
  await until("state.run?.page==='replay' && !replayState().busy");
  assert.equal(await exec("state.run.dir"),'base');
  assert.match(await exec("threadContext()"),/Offline replay/);
  await until("document.querySelector('.replay-diff')");   // the rebuilt copy is compared here too
  await click('.replay-diff [data-step=register]');
  await until("document.getElementById('prod-form')");
  assert.equal(await exec("document.querySelector('#prod-form select').value"),dir);
  await exec("document.getElementById('prod-form').requestSubmit()");
  await until("document.querySelector('[data-prod=approve]')");
  await exec("actions.overview()");
  await until("document.querySelector('.workflow [data-step=version]')");
  await click('.workflow [data-step=version]');
  await until("document.querySelector('[data-prod=approve]')");
  assert.equal(await exec("prodSelected(prodState().data).replay.status"),'matched');
  await exec("actions.overview()");
  await click('.workflow [data-step=evaluation]');
  await until("state.run?.evaluation && !state.run.evaluation.busy && !state.run.evaluation.error");
  assert.deepEqual(errors,[]);
  console.log('Replay workflow passed');
  app.quit();
}).catch(err=>{console.error(err);app.exit(1);});
app.on('will-quit',()=>fs.rmSync(root,{recursive:true,force:true}));
