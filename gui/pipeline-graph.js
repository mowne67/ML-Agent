// Edit just the generated plan literal. Never evaluate the surrounding script.
export function pipelineGraph(box, getView, options) {
  let bounds, running=false, stage=-1, outcome='', drawing=false;
  const parse=()=>{
    const text=getView()?.state.doc.toString()||'';
    const match=/^plan = (\{[\s\S]*?\})\nconfig = /m.exec(text);
    if(!match) return;
    const plan=JSON.parse(match[1]);
    if(!plan || !plan.hyperparams || !Array.isArray(plan.drop_columns)) throw Error('Invalid plan');
    if(!plan.members && (plan.model==='mlp' ? !validNetwork(plan.network) : plan.network)) throw Error('Invalid network');
    const from=match.index+'plan = '.length;
    return {plan,from,to:from+match[1].length};
  };
  const input=(node,title,key,values,value)=>{
    const label=document.createElement('label');
    label.append(title);
    const el=document.createElement('select');
    el.setAttribute('aria-label',title);
    el.dataset.plan=key;
    for(const v of values) el.add(new Option(v,v,false,v===value));
    el.disabled=running;
    label.append(el);
    node.append(label);
  };
  function progress() {
    box.querySelectorAll('article').forEach((node,i)=>{
      const state=i<stage?'Done':i===stage?outcome||'Running':'Ready';
      node.dataset.state=state;
      node.querySelector('small').textContent=state;
    });
    for(const el of box.querySelectorAll('select,input')) el.disabled=running;
    const net=box.querySelector('network-editor');
    if(net) net.inert=running;
  }
  function render() {
    if(box.hidden) return;
    box.replaceChildren();
    let data;
    try { data=parse(); } catch { /* incomplete edit */ }
    if(!data) {
      box.textContent='Open a winner from Open pipeline, or restore the generated double-quoted plan dictionary above config. Other Python stays editable in Code.';
      return;
    }
    const {plan:p}=data;
    const nodes=['Inputs','Preprocess','Estimator','Validation'].map(title=>{
      const node=document.createElement('article');
      const head=document.createElement('b');
      head.textContent=title;
      node.append(head,document.createElement('small'));
      box.append(node);
      return node;
    });
    nodes[0].append('Development rows · '+p.drop_columns.length+' excluded');
    nodes[0].title=p.drop_columns.join(', ');
    if(Array.isArray(p.members)) {
      nodes[1].append('Each model keeps its own');
      nodes[2].append('Weighted average · '+p.members.map(m=>Math.round(100*m.weight)+'% '+m.plan.model).join(' + '));
      nodes[3].append('Original folds · no holdout');
      const note=document.createElement('span');
      note.textContent='Edit the members and weights in the plan dictionary. Weights must sum to 1.';
      box.append(note);
      progress();
      return;
    }
    input(nodes[1],'Impute','impute_numeric',['median','mean'],p.impute_numeric);
    input(nodes[1],'Encode','encode_categorical',['onehot','ordinal'],p.encode_categorical);
    if(p.encode_text&&p.model!=='transformer') input(nodes[1],'Read text as','encode_text',['words','characters','embeddings'],p.encode_text);
    if(p.network) nodes[1].append('The network scales its own inputs');
    else input(nodes[1],'Scale','scale',['none','standard'],p.scale);
    const classification=getView().state.doc.toString().includes('# MLAgent task classification');
    const models=Object.keys(bounds||{[p.model]:{}}).filter(k=>p.model===k||(k!=='logreg'||classification)&&(k!=='transformer'||p.encode_text));
    input(nodes[2],'Model','model',models,p.model);
    if(classification && !['stacking','blending'].includes(p.model))
      input(nodes[2],'Balance','balance',['none',...(p.model==='knn'?[]:['weighted']),'oversample','undersample'],p.balance||'none');
    for(const [key,[min,max,integer]] of Object.entries(bounds?.[p.model]||{})) {
      const label=document.createElement('label'), field=document.createElement('input');
      field.type='number';field.min=min;field.max=max;field.step=integer?'1':'any';
      field.placeholder='Default';field.value=p.hyperparams[key]??'';field.dataset.hp=key;
      label.append(key,field);nodes[2].append(label);
    }
    nodes[3].append('Original folds · no holdout');
    if(p.network) {
      const net=document.createElement('network-editor');
      net.setAttribute('value',JSON.stringify(p.network));
      box.prepend(net);   // the part people came to edit; the estimator's settings are a long column
    }
    const note=document.createElement('span');
    note.textContent='Controls edit the generated plan only. Later Python overrides still apply.';
    box.append(note);
    progress();
  }
  const write=(from,to,plan)=>getView().dispatch({changes:{from,to,insert:JSON.stringify(plan,null,4)}});
  box.onchange=e=>{
    const el=e.target;
    if(!el.reportValidity()||running) return;
    const {plan,from,to}=parse();
    if(el.dataset.hp) {
      if(el.value==='') delete plan.hyperparams[el.dataset.hp];
      else plan.hyperparams[el.dataset.hp]=Number(el.value);
    } else {
      if(el.dataset.plan==='model') {plan.hyperparams={};plan.balance='none';if(plan.model==='transformer') plan.encode_text='words';if(el.value==='transformer') delete plan.encode_text;delete plan.network;if(el.value==='mlp') {plan.network=newNetwork();plan.scale='none';}}
      plan[el.dataset.plan]=el.value;
    }
    write(from,to,plan);
  };
  // The layer editor has already drawn its own change. Rebuilding it here would drop the selected layer and the focus.
  box.addEventListener('network',e=>{
    if(running) return;
    const {plan,from,to}=parse();
    plan.network=e.detail;
    drawing=true;
    try {write(from,to,plan);} finally {drawing=false;}
  });
  return {
    candidate() {
      const text = getView()?.state.doc.toString() || '';
      const source = /^# MLAgent reference (.+)$/m.exec(text);
      const data = parse();
      if (!source || !data) throw Error('Open a generated pipeline with its reference and JSON plan intact.');
      return {dir:JSON.parse(source[1]),plan:data.plan};
    },
    async toggle() {box.hidden=!box.hidden; if(!box.hidden) {bounds??=await options();render();}},
    changed() {stage=-1;outcome='';if(drawing) progress();else render();},
    start() {stage=0;outcome='';running=true;progress();},
    log(text) {
      if(!running) return;
      for(const match of text.matchAll(/^\[pipeline:(\d)\]/gm)) stage=Number(match[1]);
      progress();
    },
    end(ok) {if(!running)return;running=false;outcome=ok?'Done':'Stopped';if(ok)stage=4;progress();}
  };
}
