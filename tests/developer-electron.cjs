// Run from checkout root after npm --prefix gui run build:code.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const {app, BrowserWindow} = require('electron');
const {execFileSync} = require('node:child_process');
const root = fs.mkdtempSync(path.join(os.tmpdir(),'mlagent-dev-'));
app.setPath('userData',path.join(root,'profile'));
for(const name of ['mlagent','.venv']) fs.symlinkSync(path.resolve(name),path.join(root,name),'dir');
fs.cpSync('gui',path.join(root,'gui'),{recursive:true,filter:f=>path.basename(f)!=='node_modules'});
process.env.SHELL='/bin/sh';
execFileSync('.venv/bin/python',['-m','mlagent.cli','run','demo:wine','--planner=fake','--target=target',
  '--folds=2','--max-experiments=1','--out',path.join(root,'runs','base')]);
require(path.join(root,'gui/main.js'));
const errors=[];
app.on('web-contents-created',(_,wc)=>wc.on('console-message',m=>{ if(m.level==='error') errors.push(m.message); }));
app.whenReady().then(async()=>{
  const win=BrowserWindow.getAllWindows()[0];
  const exec=code=>win.webContents.executeJavaScript(code);
  const until=async code=>{
    const started=Date.now();
    while(!await exec('!!('+code+')')) {
      if(errors.length || Date.now()-started>20000)
        throw Error(code+' '+errors.join(' ')+' '+await exec('document.body.innerText.slice(-1400)'));
      await new Promise(resolve=>setTimeout(resolve,80));
    }
  };
  if(win.webContents.isLoading()) await new Promise(resolve=>win.webContents.once('did-finish-load',resolve));
  await until("document.querySelector('.overview')");
  await exec("openTab('run:base')");
  await exec("actions['code-run']()");
  await until("document.querySelector('.cm-content')");
  const click=action=>exec(`document.querySelector('[data-do="${action}"]').click()`);
  const snapshot=async label=>{
    if(process.env.MLAGENT_TEST_SHOTS) fs.writeFileSync('/tmp/ml13-'+label+'.png',(await win.webContents.capturePage()).toPNG());
  };
  await click('run');
  await until("document.querySelector('.dev-log').textContent.includes('Process exited')");
  const log=await exec("document.querySelector('.dev-log').textContent");
  assert.match(log,/Process exited · 0/);
  const match=log.match(/accuracy CV ([\d.]+)\s+Reference CV ([\d.]+)/);
  assert.ok(match,log);
  assert.equal(match[1],match[2]);
  await snapshot('pipeline');
  const editor=".dev-script .cm-content";
  const pipeline=fs.readFileSync(path.join(root,'runs/.workspace/code/local/pipeline.py'),'utf8');
  const modified=pipeline.replace('# from sklearn.ensemble','from sklearn.ensemble')
    .replace('# pipeline.set_params','pipeline.set_params');
  await exec(`document.querySelector('${editor}').focus()`);
  win.webContents.selectAll();
  await win.webContents.insertText(modified);
  await until("document.querySelector('.dev-status').textContent==='Unsaved'");
  win.webContents.sendInputEvent({type:'keyDown',keyCode:'Enter',modifiers:['shift']});
  win.webContents.sendInputEvent({type:'keyUp',keyCode:'Enter',modifiers:['shift']});
  await until("document.querySelector('.dev-status').textContent==='Running…'");
  await until("document.querySelector('.dev-log').textContent.includes('Process exited')");
  const custom=await exec("document.querySelector('.dev-log').textContent");
  assert.match(custom,/ExtraTreesClassifier/);
  assert.match(custom,/Process exited · 0/);
  assert.equal(fs.readFileSync(path.join(root,'runs/.workspace/code/local/pipeline.py'),'utf8'),modified);
  await click('book');
  await until("document.querySelectorAll('.dev-cell').length===2 && !document.querySelector('[data-do=run]').disabled");
  await click('run');
  await until("document.querySelector('.dev-log').textContent.includes('Cell 2 finished')");
  assert.match(await exec("document.querySelectorAll('.dev-cell pre')[1].textContent"),/alcohol/);
  await click('save');
  await until("document.querySelector('.dev-status').textContent==='Saved'");
  await snapshot('notebook');
  await click('terminal');
  await until("document.querySelector('.xterm textarea')");
  await until("document.querySelector('.xterm-rows').textContent.includes('$')");
  await until("document.activeElement.matches('.xterm textarea') && !document.querySelector('[data-do=end]').hidden");
  for (const keyCode of 'echo $((729+39))') {
    for (const type of ['keyDown','char','keyUp']) win.webContents.sendInputEvent({type,keyCode});
  }
  win.webContents.sendInputEvent({type:'keyDown',keyCode:'Enter'});
  await until("document.querySelector('.xterm-rows').textContent.includes('768')");
  await click('end');
  win.reload();
  await new Promise(resolve=>win.webContents.once('did-finish-load',resolve));
  await until("document.querySelectorAll('.dev-cell').length===2");
  assert.match(await exec("document.querySelectorAll('.dev-cell pre')[1].textContent"),/alcohol/);
  assert.deepEqual(errors,[]);
  console.log('Developer workflow passed');
  app.quit();
}).catch(err=>{ console.error(err);app.exit(1); });
app.on('will-quit',()=>fs.rmSync(root,{recursive:true,force:true}));
