const fs = require('node:fs');
const path = require('node:path');
const {studioWorker} = require('./studio.cjs');

function production({root, runs, python, projects, dialog}) {
  const workers = new Map();
  async function request(id, options) {
    projects.project(id);
    const folder = path.join(runs, '.workspace', 'production', id);
    fs.mkdirSync(folder,{recursive:true});
    if(fs.realpathSync(folder)!==path.join(fs.realpathSync(runs),'.workspace','production',id))
      throw Error('Invalid registry directory.');
    const {action, id:key, note, name, body, challenger, rules, decision} = options;
    const params = {action, id:key, note, name, body, challenger, rules, decision};
    if(action==='register' || action==='assess') {
      const dir=options.dir;
      if(!dir || path.basename(dir)!==dir || dir.startsWith('.') || projects.read().assignments[dir]!==id)
        throw Error('Choose a completed run in this project.');
      params.run=path.join(runs,dir);
    }
    if(action==='batch') {
      const input=await dialog.showOpenDialog({properties:['openFile'], filters:[{name:'Tables',extensions:['csv','parquet','pq','xlsx']}]});
      if(input.canceled) return null;
      params.input=input.filePaths[0];
    }
    const ext=action==='export'?'zip':action==='onnx'?'onnx':action==='batch' && options.save?'csv':null;
    if(ext) {
      const save=await dialog.showSaveDialog({defaultPath:(ext==='csv'?'predictions':'model')+'.'+ext,
        filters:[{name:ext.toUpperCase(),extensions:[ext]}]});
      if(save.canceled) return null;
      if(path.extname(save.filePath).toLowerCase()!=='.'+ext) throw Error('Choose a .'+ext+' destination.');
      params.output=save.filePath;
    }
    if(!workers.has(id)) workers.set(id,studioWorker(root,python,'mlagent.production','Production'));
    const data=await workers.get(id).request(folder,params);
    if(params.output) data.saved=path.basename(params.output);
    return data;
  }
  return {request,close(){for(const worker of workers.values()) worker.close();workers.clear();}};
}
module.exports={production};
