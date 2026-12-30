const fs = require('node:fs');
const path = require('node:path');
const {studioWorker} = require('./studio.cjs');

function production({root, runs, python, projects, dialog, collectJson, startScheduler}) {
  const workers = new Map(), live = new Map();   // live: project -> the version its server answers with
  async function request(id, options) {
    projects.project(id);
    const folder = path.join(runs, '.workspace', 'production', id);
    fs.mkdirSync(folder,{recursive:true});
    if(fs.realpathSync(folder)!==path.join(fs.realpathSync(runs),'.workspace','production',id))
      throw Error('Invalid registry directory.');
    const {action, id:key, note, name, body, challenger, rules, decision} = options;
    const params = {action, id:key, note, name, body, challenger, rules, decision};
    if(action==='schedule') {
      // Read one table and replace one CSV on a schedule, with whatever version is in production then.
      if(!['daily','weekly','off'].includes(options.every) || typeof name!=='string') throw Error('Unknown schedule.');
      let {input,output}=options;
      if(options.every!=='off') {
        const table=await dialog.showOpenDialog({title:'Table to score each time',properties:['openFile'], filters:[{name:'Tables',extensions:['csv','parquet','pq','xlsx']}]});
        if(table.canceled) return null;
        const save=await dialog.showSaveDialog({title:'Predictions, replaced each time',defaultPath:'predictions.csv',filters:[{name:'CSV',extensions:['csv']}]});
        if(save.canceled) return null;
        input=table.filePaths[0]; output=save.filePath;
      }
      const saved=await collectJson(['schedule','score',`--root=${runs}`,`--registry=${folder}`,`--model=${name}`,
        `--data=${input}`,...(output?[`--output=${output}`]:[]),`--every=${options.every}`]);
      if(options.every!=='off') startScheduler();
      return {scheduled:saved};
    }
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
    const serving=data.live && data.versions.find(v=>v.id===data.live.id);
    if(serving) live.set(id,serving.name+' v'+serving.version); else live.delete(id);
    if(params.output) data.saved=path.basename(params.output);
    return data;
  }
  return {request,serving:()=>[...live.values()],close(id){if(id) live.delete(id);else live.clear();for(const [key,worker] of workers) if(!id || key===id) {worker.close();workers.delete(key);}}};
}
module.exports={production};
