import { createFactoryRenderer } from "./factory-renderer.js";

const $=id=>document.getElementById(id);
const query=new URLSearchParams(location.search);
const runId=query.get("run");
const publicId=query.get("public");
const sandboxRequested=query.get("sandbox")==="1";
const runSelection=publicId?{public:publicId}:{run:runId};
const referenceData=window.factoryReplays;
const phases=[
  "navigation","stocked_racks","charging_dock","pack_and_stage",
  "multiple_layouts","shared_aisles","two_learning_robots","continuous_fulfillment",
];

async function loadSavedRun(){
  const id=publicId??runId;
  if(!id)return null;
  const sandboxSearch=publicId&&sandboxRequested?"?sandbox=1":"";
  const response=await fetch(`/api/${publicId?"public-runs":"runs"}/${encodeURIComponent(id)}${sandboxSearch}`);
  const payload=await response.json();
  if(!response.ok)throw new Error(payload.error||"Saved run could not be loaded.");
  const factory=payload.archive?.factory;
  const frames=payload.archive?.replay?.frames??factory?.frames;
  if(!factory?.floor||!Array.isArray(frames)||frames.length<2){
    throw new Error("This saved run does not include a replay for Factory Display.");
  }
  return payload;
}
function savedRunData(savedRun){
  const {archive,name}=savedRun;
  const phase=Math.max(0,phases.indexOf(archive.config?.environment));
  const recordedPhases=[];
  recordedPhases[phase]={
    title:archive.factory.title||name,
    description:`Saved training run “${name}”. The replay uses the policy outcome captured when the completed run was saved.`,
    scenarios:{"Captured policy replay":{
      floor:archive.factory.floor,frames:archive.replay?.frames??archive.factory.frames,
    }},
  };
  return {
    phases:recordedPhases,
    chargers:archive.factory.chargers??referenceData.chargers,
    queue:archive.factory.queue??referenceData.queue,
  };
}
let savedRun=null;
let savedRunError="";
try{savedRun=await loadSavedRun()}catch(error){savedRunError=error.message}
const data=savedRun?savedRunData(savedRun):referenceData;
const requestedPhase=query.has("phase")?Number(query.get("phase")):7;
const initialPhase=savedRun?data.phases.findIndex(Boolean):data.phases[requestedPhase]?requestedPhase:7;
const immersive=document.body.classList.contains("floor-mode");
const hasPolicy=[1,2].includes(savedRun?.archive.policy?.version);
const runnable=immersive&&hasPolicy&&(!publicId||sandboxRequested);
const sandboxAvailable=immersive&&initialPhase===7&&(hasPolicy||
  (publicId&&!sandboxRequested&&savedRun?.sandbox_enabled)||(!savedRun&&!savedRunError));
const sandboxMode=sandboxAvailable&&sandboxRequested;
const sandboxHistory=240;
const canvas=$("scene"), labelCanvas=$("sceneLabels"), ctx=labelCanvas.getContext("2d");
const renderStatus=$("sceneStatus");
let renderer;
const motion=matchMedia("(prefers-reduced-motion: reduce)");
const state={phase:initialPhase,scenario:"Paced arrivals",tick:0,selected:0,mode:"orbit",yaw:.74,pitch:.79,zoom:1,panX:0,panZ:0,play:!sandboxMode&&!motion.matches&&!savedRun&&(!immersive||initialPhase===7),ambient:0};
let live;
const unitNames=["AMR 01","AMR 02"];
const theme=getComputedStyle(document.documentElement);
const colors=["--amr-first","--amr-second"].map(property=>theme.getPropertyValue(property).trim());
const materials={
  backdrop:theme.getPropertyValue("--studio-backdrop").trim(),
  guideBackdrop:theme.getPropertyValue("--surface").trim(),
  concrete:["#E3DFD7","#E8E5DE"],
  rackSteel:"#51656F",
  rackBeam:"#B97649",
  cartons:["#BE9A6E","#D1AC7C"],
  charge:"#A698BC",
  pick:"#D5BD93",
  pack:"#94ACB4",
  dock:"#95A888",
  waiting:"#C9D1BB",
  forklift:"#DBA028",
  supportVehicle:"#7C898D",
};
try {
  renderer=createFactoryRenderer(canvas,immersive?materials.backdrop:materials.guideBackdrop);
} catch(error) {
  console.error("Could not start the warehouse renderer",error);
}
renderStatus.hidden=Boolean(renderer);
if(!renderer)renderStatus.textContent="The 3D view needs WebGL 2. Replay controls are still available.";
canvas.addEventListener("webglcontextlost",()=>{
  renderStatus.textContent="The 3D view is temporarily unavailable.";
  renderStatus.hidden=false;
});
canvas.addEventListener("webglcontextrestored",()=>{
  renderStatus.hidden=true;
  drawScene();
});
let drawnAt=0;
const minmax=(v,a,b)=>Math.min(b,Math.max(a,v));
let seq, floor, bounds, last=0, key="", projector, width=0, height=0, density=1;
let routeTick=-1, routeUnit=-1;
let controlsHeight=0;
const label=(id,text)=>{$(id).textContent=text};
const visibleTick=()=>Math.min(Math.floor(state.tick),maxTick());
const current=()=>seq[visibleTick()];
const maxTick=()=>seq.length-1;
const visibleEndTick=()=>live?.result?maxTick():live?.horizon??maxTick();
const loopsReference=()=>immersive&&!savedRun&&!sandboxMode&&state.phase===7;
const clean=value=>value==null?"—":String(value).replaceAll("_"," ");
const tickText=t=>String(t).padStart(2,"0");
function node(tag,txt){const n=document.createElement(tag);if(txt!=null)n.textContent=txt;return n}
function button(txt,fn){const b=node("button",txt);b.type="button";b.addEventListener("click",fn);return b}
function renderPhases(){
  const nav=$("phases");
  data.phases.forEach(({title},phase)=>{const b=button(null,()=>activate(phase));b.append(node("span",`V${phase}`),node("strong",title));nav.append(b)});
}
function displayUrl(path){
  const selection=new URLSearchParams(savedRun?runSelection:{phase:state.phase,scenario:state.scenario});
  return `${path}?${selection}`;
}
async function fetchRunOptions(path,unavailableStatus){
  const response=await fetch(path);
  if(response.status===unavailableStatus)return [];
  if(!response.ok)throw new Error(`Run library returned ${response.status}.`);
  return (await response.json()).runs;
}
async function loadRunOptions(){
  const select=$("replay-run");
  if(sandboxMode)select.options[0].textContent="Deterministic dispatch";
  const base=immersive?`/?phase=${state.phase}`:"/factory/";
  select.addEventListener("change",()=>{
    const params=new URLSearchParams(select.value);
    if(sandboxMode)params.set("sandbox","1");
    const target=select.value?`/?${params}`:sandboxMode?`${base}&sandbox=1`:base;
    location.assign(target);
  });

  const [mine,published]=await Promise.allSettled([
    fetchRunOptions("/api/runs",401),
    fetchRunOptions("/api/public-runs",404),
  ]);
  const matchesPhase=run=>!immersive||run.environment===phases[state.phase];
  const myRuns=(mine.value??[]).filter(matchesPhase);
  const myPublicIds=new Set(myRuns.map(run=>run.public_id).filter(Boolean));
  const publicRuns=(published.value??[]).filter(run=>
    matchesPhase(run)&&!myPublicIds.has(run.id)&&(!sandboxMode||run.sandbox_enabled));
  if(savedRun&&publicId&&!myPublicIds.has(publicId)&&!publicRuns.some(run=>run.id===publicId)){
    publicRuns.push(savedRun);
  }

  const myGroup=node("optgroup");
  myGroup.label="My runs";
  for(const run of myRuns){
    const name=run.public_id?`${run.name} · Published`:run.name;
    myGroup.append(new Option(name,`run=${encodeURIComponent(run.id)}`));
  }
  const publicGroup=node("optgroup");
  publicGroup.label="Public runs";
  for(const run of publicRuns){
    publicGroup.append(new Option(run.name,`public=${encodeURIComponent(run.id)}`));
  }
  if(myGroup.children.length)select.append(myGroup);
  if(publicGroup.children.length)select.append(publicGroup);

  if(savedRun){
    const current=new URLSearchParams(runSelection).toString();
    if(!Array.from(select.options).some(option=>option.value===current)){
      const preview=new Option(publicId?"Viewing published replay":savedRun.name,current);
      preview.disabled=true;
      select.add(preview);
    }
    select.value=current;
  }
  if(mine.status==="rejected"||published.status==="rejected"){
    const status=$("replay-library-status");
    status.hidden=false;
    status.textContent=mine.status==="rejected"
      ?published.status==="rejected"?"Saved runs are temporarily unavailable.":"My runs are temporarily unavailable."
      :"Public runs are temporarily unavailable.";
  }
}

async function factoryRequest(action, payload){
  if(window.warehouseRequest){
    const input=action==="factory-start"&&savedRun?{...payload,archive:savedRun.archive}:payload;
    return window.warehouseRequest(action,input);
  }
  const response=await fetch(`/api/${action}`,{
    method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload),
  });
  const body=await response.json();
  if(!response.ok)throw new Error(body.error||"Could not run the evaluation.");
  return body;
}

function evaluationStatus(message){
  const status=$("evaluation-status");
  status.hidden=!message;
  status.textContent=message;
}

async function startEvaluation(scenario=null,sample=0,autoplay=!motion.matches){
  const evaluation=live={loading:true,scenario,sample,parcels:[]};
  state.play=false;
  $("play").disabled=true;
  if(sandboxMode)updateSandboxRelease();
  evaluationStatus(sandboxMode?"Opening Live Sandbox…":"Starting live evaluation…");
  try{
    const initial=await factoryRequest("factory-start",{run_id:runId,scenario,sample,sandbox:sandboxMode});
    if(evaluation!==live)return;
    Object.assign(evaluation,initial);
    if(sandboxMode){
      $("sandbox-items").replaceChildren(...initial.items.map(item=>button(`Add ${item[0]}${item.slice(1).toLowerCase()}`,()=>{
        if(!live.loading&&!live.failed&&live.parcels.length<live.parcel_limit){
          live.parcels.push(item);
          updateSandboxRelease();
        }
      })));
    }else{
      const scenarioSelect=$("scenario");
      scenarioSelect.replaceChildren(...initial.scenarios.map((name,index)=>new Option(name,index)));
      scenarioSelect.value=initial.scenario;
      scenarioSelect.closest("label").hidden=initial.scenarios.length<2;
      const sampleSelect=$("sample");
      sampleSelect.replaceChildren(...Array.from({length:initial.samples},(_,index)=>new Option(`Sample ${index+1}`,index)));
      sampleSelect.value=sample;
      sampleSelect.closest("label").hidden=initial.samples<2;
    }
    seq=[initial.frame];floor=initial.floor;
    state.tick=0;state.play=autoplay;key="";
    buildScene();update();drawScene();
    evaluationStatus("");
  }catch(error){
    if(evaluation!==live)return;
    evaluation.failed=true;
    evaluationStatus(error.message);
  }finally{
    if(evaluation===live){
      evaluation.loading=false;
      $("play").disabled=false;
      if(sandboxMode)updateSandboxRelease();
    }
  }
}

async function nextEvaluationFrame(){
  const evaluation=live;
  const cursor=seq.at(-1).tick;
  const parcels=sandboxMode?evaluation.parcels.slice():null;
  const payload={evaluation_id:evaluation.evaluation_id,cursor};
  if(sandboxMode)payload.parcels=parcels;
  evaluation.pending=true;
  try{
    const {frame,result}=await factoryRequest("factory-step",payload);
    if(evaluation!==live)return;
    seq.push(frame);
    if(sandboxMode){
      evaluation.parcels.splice(0,parcels.length);
      if(seq.length>sandboxHistory+1){
        seq.shift();
        state.tick=Math.max(0,state.tick-1);
        routeTick=-1;
      }
      updateSandboxRelease();
    }
    evaluation.result=result;
    update();drawScene();
  }catch(error){
    if(evaluation!==live)return;
    state.play=false;
    evaluation.failed=true;
    evaluationStatus(error.message);
    if(sandboxMode)updateSandboxRelease();
    update();
  }finally{
    evaluation.pending=false;
  }
}

function updateSandboxRelease(){
  const status=$("sandbox-status");
  const count=live.parcels.length;
  const message=live.failed?"Restart to open a new sandbox.":live.loading?"Opening the sandbox…":
    count?`${count} ${count===1?"parcel":"parcels"} ready to release on the next step.`:
    "Parcels release on the next tick.";
  if(status.textContent!==message)status.textContent=message;
  for(const control of $("sandbox-items").children){
    control.disabled=live.loading||live.failed||count>=live.parcel_limit;
  }
}

function updateRunControls(info){
  $("phase").value=state.phase;
  label("runContext",sandboxMode?`${savedRun?.name??"Deterministic dispatch"} · Live Sandbox`:
    savedRun?`${savedRun.name} · ${runnable?"Live evaluation":"Recorded replay"}`:`V${state.phase} · Reference demo`);
  label("replayDescription",sandboxMode
    ?savedRun?"The saved policy runs with greedy action selection. Dispatch receives the same parcels at the same ticks.":"Deterministic dispatch controls the robots. Choose a saved V7 policy to compare."
    :runnable
    ?"The saved policy chooses actions in a fresh simulation. Its learned parameters stay fixed throughout the evaluation."
    :savedRunError||info.description);
  if(publicId&&savedRun&&sandboxRequested&&!sandboxMode){
    label("replayDescription","Live Sandbox access is unavailable for this published run. You can watch its recorded replay.");
  }
  if(loopsReference()){
    label("replayDescription",`${info.description} This recorded reference shift repeats. Select a saved V7 policy to run a live evaluation.`);
  }
  $("results-link").href=savedRun?`/runs.html?${new URLSearchParams(runSelection)}`:"/runs.html";
  const sandboxLink=$("sandbox-link");
  sandboxLink.hidden=!sandboxAvailable;
  if(sandboxAvailable){
    const target=new URLSearchParams(savedRun?runSelection:{phase:"7"});
    if(!sandboxMode)target.set("sandbox","1");
    sandboxLink.href=`/?${target}`;
    sandboxLink.textContent=sandboxMode?"Exit sandbox":"Live Sandbox";
  }
}
function activate(phase, scenario){
  const info=data.phases[phase],scenarioNames=Object.keys(info.scenarios);
  state.phase=phase; state.scenario=scenario??scenarioNames[0];
  Object.assign(state,{tick:0,selected:0});
  const scenarioSelect=$("scenario");
  scenarioSelect.replaceChildren(...scenarioNames.map(name=>{const n=node("option",name);n.value=name;return n}));
  scenarioSelect.value=state.scenario;
  scenarioSelect.closest("label").hidden=scenarioNames.length<2;
  if(immersive){
    updateRunControls(info);
    $("display-link").href=displayUrl("/factory/");
  }else{
    [...$("phases").children].forEach((b,i)=>b.setAttribute("aria-pressed",String(i===phase)));
    label("phaseTag",`V${phase} · ${savedRun?"SAVED RUN":"REFERENCE DEMO"}`);label("phaseTitle",info.title);label("contextTitle",savedRun?"Captured policy replay":`What changed in V${phase}?`);
    label("phaseDescription",info.description);
    $("fullscreen-link").href=displayUrl("/factory/floor.html");
  }
  const frames=info.scenarios[state.scenario].frames;
  $("shift").hidden=!frames.some(frame=>frame.shift);
  const unitCount=frames[0]?.fleet?.length??1;
  $("units").replaceChildren(...unitNames.slice(0,unitCount).map((name,i)=>button(name,()=>selectUnit(i))));
  ({floor,frames:seq}=info.scenarios[state.scenario]);
  if(runnable||sandboxMode)seq=seq.slice(0,1);
  buildScene();key="";
  update();drawScene();
}
function selectUnit(i, inspect=false){
  state.selected=i;key="";
  update();drawScene();
  if(inspect&&immersive){
    const inspector=$("floorInspector");
    inspector.open=true;
    inspector.querySelector("summary").focus({preventScroll:true});
  }
}
function resetCamera(mode="orbit"){
  Object.assign(state,{mode,yaw:.74,pitch:mode==="follow"?.66:.79,zoom:1,panX:0,panZ:0});
}
function selectMode(mode){if(state.mode!==mode)resetCamera(mode);update();drawScene()}
function togglePlay(){
  if(live?.failed){
    startEvaluation(live.scenario,live.sample,!sandboxMode);
    return;
  }
  if(!state.play&&state.tick>=maxTick()){
    if(live?.result){
      startEvaluation(live.scenario,live.sample,true);
      return;
    }
    if(!live)state.tick=0;
  }
  state.play=!state.play;update();drawScene();
}
function go(t){state.tick=minmax(Number(t),0,maxTick());state.play=false;update();drawScene()}
function fleet(frame){return frame.fleet??[frame]}
function orderEvents(frame,unit){
  const names=[["release_tick","Order released"],["pickup_tick","Picked from rack"],["queue_tick","Entered pack queue"],["pack_start_tick","Packing started"],["pack_tick","Packing finished"],["delivery_tick","Shipment staged"]];
  if(frame.shift&&unit.order_id!=null){
    const end=(sandboxMode?frame:seq.at(-1)).shift.orders.find(order=>order.id===unit.order_id);
    return names.filter(([field])=>end?.[field]!=null).map(([field,title])=>[title,end[field]]);
  }
  const end=fleet(seq.at(-1))[state.selected];
  return names.filter(([field])=>end?.[field]!=null).map(([field,title])=>[title,end[field]]);
}
function update(){
  const f=current(), u=fleet(f)[state.selected], shift=f.shift, index=visibleTick();
  $("play").textContent=state.play?"Pause":"Play";
  for(const id of ["orbit","plan","follow"])$(id).setAttribute("aria-pressed",String(id===state.mode));
  if(!u)return;
  const end=sandboxMode?maxTick():visibleEndTick(), slider=$("tick");
  if(Number(slider.max)!==end)slider.max=end;
  if(Number(slider.value)!==index)slider.value=index;
  const currentKey=[state.phase,state.scenario,f.tick,state.selected,end].join("/");
  if(currentKey===key)return;
  key=currentKey;
  label("readout",sandboxMode?`Tick ${f.tick}`:tickText(index)+" / "+tickText(end));
  slider.setAttribute("aria-valuetext",sandboxMode?`Tick ${f.tick}`:"Tick "+index+" of "+end);
  label("unitCount",String(fleet(f).length).padStart(2,"0")+" ON FLOOR");
  label("unitTitle",unitNames[state.selected]);
  const selectedOrder=shift?.orders?.find(o=>o.id===u.order_id);
  const status=u.outcome==="depleted"?"Battery depleted":u.denied?"Movement held":selectedOrder?.delivery_tick!=null?"Returning to charge":
    selectedOrder?.id===shift?.packing_id&&selectedOrder!=null?"At packing station":
    selectedOrder&&shift.queue.includes(selectedOrder.id)?"Waiting to pack":
    u.cargo?"Carrying order":u.order?"Assigned to order":u.delivery_tick!=null?"Shipment delivered":
    sandboxMode?"Available for orders":"Navigating";
  label("unitState",status);
  label("order",u.order_id!=null?"#"+tickText(u.order_id)+" · "+clean(u.order):clean(u.order));
  label("cargo",u.cargo?clean(u.cargo):"Empty");
  label("battery",u.charge==null?"Not modeled":Math.round(100*u.charge/u.charge_capacity)+"%");
  label("action",clean(u.action));
  [...$("units").children].forEach((b,i)=>b.setAttribute("aria-pressed",String(i===state.selected)));
  if(shift){label("done",shift.orders_completed);label("queue",shift.queue.length);label("backlog",shift.backlog)}
  if(sandboxMode){
    $("sandbox-comparison").hidden=!f.reference;
    if(f.reference){
      for(const [group,totals] of [["policy",shift],["ref",f.reference]]){
        label(`sandbox-${group}-staged`,totals.orders_completed);
        label(`sandbox-${group}-backlog`,totals.backlog);
        label(`sandbox-${group}-cycle`,clean(totals.mean_cycle_ticks));
        label(`sandbox-${group}-depleted`,totals.depletions);
      }
    }
  }
  const startTick=sandboxMode?seq[0].tick:0;
  const events=orderEvents(f,u).filter(([,t])=>t>=startTick);
  const eventsKey=JSON.stringify([state.phase,state.scenario,state.selected,u.order_id,events]);
  if($("events").dataset.key!==eventsKey){
    $("events").dataset.key=eventsKey;
    $("events").replaceChildren(...(events.length?events.map(([title,t])=>{
      const li=node("li"),b=button(null,()=>go(t-(sandboxMode?seq[0].tick:0)));b.dataset.tick=t;
      b.append(node("span",title),node("span","T"+tickText(t)));li.append(b);return li;
    }):[node("li","No linked order events")]));
  }
  const eventTick=sandboxMode?f.tick:index;
  const future=[...$("events").querySelectorAll("button")].find(b=>Number(b.dataset.tick)>=eventTick);
  for(const b of $("events").querySelectorAll("button")){
    b.classList.toggle("next",b===future);b.classList.toggle("past",Number(b.dataset.tick)<eventTick);
    if(Number(b.dataset.tick)===eventTick)b.setAttribute("aria-current","step");else b.removeAttribute("aria-current");
  }
}
function rect(x,y,z,w,h,d,c){return {x,y,z,w,h,d,c}}
function buildScene(){
  const boxes=[], add=(...args)=>boxes.push(rect(...args));
  add(4.5,-.20625,4.5,10.1,.3275,10.1,"#B8B2A8");
  add(11.475,-.1775,4.5,3.85,.275,10.1,"#8F999A");
  for(let z=0;z<10;z++)for(let x=0;x<10;x++){
    add(x,-.025,z,.99,.035,.99,materials.concrete[(x+z)%2]);
    if(floor.cells[z][x]!=="#"||x<1||x>8||z<1||z>8)continue;
    for(const off of [-.29,.29]) for(const d of [-.31,.31])add(x+off,.30,z+d,.045,.65,.048,materials.rackSteel);
    for(const y of [.14,.36,.60]){
      add(x,y,z,.70,.052,.76,materials.rackBeam);
      if(state.phase>=1&&(x+z+Math.round(y*10))%4!==0){
        for(const off of [-.17,.17])add(x+off,y+.10,z,.26,.15,.57,materials.cartons[Number((z+x)%3===0)]);
      }
    }
  }
  const back="#C9D3D4";
  add(4.5,.31,-.44,10,.65,.09,back); add(-.44,.31,4.5525,.09,.65,9.895,back);
  for(let k=0;k<10;k+=2){add(k,.35,-.44,.09,.75,.15,"#79898D");add(-.44,.35,k,.15,.75,.09,"#79898D");}
  add(11.45,-.025,4.5,3.80,.03,9.95,"#A5AEAE");
  for(let z=.4;z<9;z+=.73)add(11.45,.001,z,.042,.024,.42,"#f4f4f4");
  for(const [x,z] of [[10,1.1],[10,8.7],[13.05,1.2],[12.95,8.5]]){
    add(x,.36,z,.06,.72,.06,materials.rackSteel);add(x,.75,z,.23,.10,.12,"#C5CDCB");
  }
  for(const [x,z] of [[10.5,1.4],[11.11,1.4],[10.72,7.9],[10.72,8.52]]){
    add(x,.067,z,.51,.13,.49,"#887E6F");add(x,.26,z,.44,.26,.42,"#BAA288");
  }
  function station(p,c,bench=false){
    if(!p)return;const [x,z]=p;
    add(x,.016,z,.89,.03,.87,c);
    if(bench){add(x+.27,.22,z+.30,.28,.40,.26,materials.pack);add(x+.27,.46,z+.30,.36,.08,.40,materials.rackSteel)}
  }
  station(floor.dock,materials.dock);
  station(floor.charger,state.phase>=2?materials.charge:"#C5B7A7");
  if(state.phase>=1)for(const pick of Object.values(floor.pick_bays))station(pick[1],materials.pick);
  if(state.phase>=3)station(floor.packing_station,materials.pack,true);
  if(state.phase>=6)station(data.chargers[1],materials.charge);
  if(state.phase===7)for(const point of data.queue)station(point,materials.waiting);
  for(const z of [0,9]) {
    for(const x of [1,3,6,8]){
      add(x,.017,z,.76,.018,.047,"#b4b4b4");
      add(x,.017,z+.09,.76,.018,.029,"#f5f5f5");
    }
  }
  if(state.phase===7){
    for(const z of [3.75,5.25,6.75]){
      add(9.55,.072,z,.90,.15,.77,"#B8B2A8");
      add(9.78,.32,z-.39,.06,.63,.06,materials.rackSteel);add(9.78,.32,z+.39,.06,.63,.06,materials.rackSteel);
      add(9.78,.64,z,.08,.12,.86,materials.supportVehicle);
    }
    for(const [x,z] of [[13.18,1.75],[13.18,8.05],[10.1,8.1]]){
      add(x,.08,z,.55,.13,.55,"#B8B2A8");add(x,.24,z,.075,.28,.075,materials.rackSteel);
      add(x,.52,z,.43,.32,.42,materials.supportVehicle);add(x+.04,.70,z-.04,.31,.19,.33,"#BDA573");
    }
  }
  const min=[Infinity,Infinity,Infinity], max=[-Infinity,-Infinity,-Infinity];
  for(const box of boxes){
    const position=[box.x,box.y,box.z], half=[box.w/2,box.h/2,box.d/2];
    for(let axis=0;axis<3;axis++){
      min[axis]=Math.min(min[axis],position[axis]-half[axis]);
      max[axis]=Math.max(max[axis],position[axis]+half[axis]);
    }
  }
  bounds={center:min.map((value,axis)=>(value+max[axis])/2), half:min.map((value,axis)=>(max[axis]-value)/2)};
  renderer?.setBoxes("floor",boxes);
  routeTick=-1;
}
function pose(i){
  const k=visibleTick(), f=seq[k], next=seq[Math.min(k+1,maxTick())];
  const get=x=>{
    if(i==="fork")return x.forklift;
    if(i==="script")return x.scripted_robot;
    const unit=fleet(x)[i];
    return savedRun&&unit?.present===false?null:unit?.robot;
  };
  const a=get(f), b=get(next)??a; if(!a||!b)return null;
  const s=motion.matches?0:minmax(state.tick-k,0,1);
  return [a[0]+(b[0]-a[0])*s,a[1]+(b[1]-a[1])*s];
}
function cameraProjection(){
  const followed=pose(state.selected),follow=state.mode==="follow"&&followed;
  const plan=state.mode==="plan";
  const yaw=plan?0:state.yaw,s=Math.sin(yaw),c=Math.cos(yaw);
  const sp=plan?1:Math.sin(state.pitch),cp=plan?0:Math.cos(state.pitch);
  const [centerX,centerY,centerZ]=bounds.center,[halfX,halfY,halfZ]=bounds.half;
  const span=Math.abs(s)*halfX+Math.abs(c)*halfZ;
  const orbitRadius=Math.hypot(halfX,halfZ);
  const horizontal=plan?halfX:orbitRadius;
  const vertical=plan?halfZ:Math.hypot(orbitRadius,halfY);
  const depthCenter=(centerX*s+centerZ*c)*cp+centerY*sp;
  const depthRadius=span*cp+halfY*sp+1;
  const far=2*depthRadius+1;
  const top=immersive?height<540||width<700?68:30:0;
  const bottom=immersive?controlsHeight+24:0;
  const viewHeight=Math.max(1,height-top-bottom);
  const scale=Math.min(
    Math.max(1,width-(immersive?28:20))/(2*horizontal),
    Math.max(1,viewHeight-20)/(2*vertical),
  )*state.zoom*(follow?1.85:1);
  const x=(follow?followed[0]:centerX)+state.panX;
  const y=follow?.20:centerY;
  const z=(follow?followed[1]:centerZ)+state.panZ;
  return {
    s,c,sp,cp,scale,follow,cy:top+viewHeight/2,
    focusX:x*c-z*s,focusY:y*cp-(x*s+z*c)*sp,
    distance:depthCenter+depthRadius+1,near:.5,far,
  };
}
function updateRoute(){
  const tick=$("route").checked?visibleTick():-1;
  const unit=state.selected;
  if(tick===routeTick&&unit===routeUnit)return;
  const boxes=[], segments=new Set();
  for(let step=1;step<=tick;step++){
    const a=fleet(seq[step-1])[unit]?.robot,b=fleet(seq[step])[unit]?.robot;
    if(!a||!b||(a[0]===b[0]&&a[1]===b[1]))continue;
    const segment=[a.join(","),b.join(",")].sort().join("/");
    if(segments.has(segment))continue;
    segments.add(segment);
    boxes.push(rect((a[0]+b[0])/2,.035,(a[1]+b[1])/2,Math.abs(a[0]-b[0])+.055,.012,Math.abs(a[1]-b[1])+.055,colors[unit]));
  }
  renderer.setBoxes("route",boxes);
  routeTick=tick;routeUnit=unit;
}
function drawScene(){
  if(!width||!height||!seq)return;
  canvas.dataset.camera=[state.mode,state.yaw,state.pitch,state.zoom,state.panX,state.panZ].join(",");
  if(!renderer||!renderStatus.hidden)return;
  const projection=cameraProjection(), {follow}=projection;
  renderer.setCamera(projection);
  projector=renderer.project;
  updateRoute();
  const frameBoxes=[], addItem=box=>frameBoxes.push(box);
  const cur=current(), elapsed=state.ambient;
  function robot(pos,idx,color,big,cargo){
    if(!pos)return;
    const [x,z]=pos,w=big?.59:.44;
    addItem(rect(x,idx===state.selected?.051:.041,z,w+.11,.008,w+.10,"#b4b4b4"));
    addItem(rect(x,.075,z,w+.04,.10,w,"#37474F"));
    addItem(rect(x,.18,z,w,.16,w-.03,color));
    addItem(rect(x,.267,z,w*.73,.031,w*.63,"#e6e6e6"));
    addItem(rect(x+w*.28,.18,z+w*.47,.073,.053,.018,"#efefef"));
    if(cargo)addItem(rect(x,.352,z,w*.51,.155,w*.54,materials.cartons[1]));
    if(idx===state.selected)addItem(rect(x,.040,z,w+.33,.009,w+.25,"#BCCBC7"));
  }
  const f=fleet(cur);
  for(let i=0;i<f.length;i++)robot(pose(i),i,colors[i],true,f[i].cargo);
  robot(pose("fork"),-1,materials.forklift,true,false);
  robot(pose("script"),-1,materials.supportVehicle,true,true);
  if(state.phase===7){
    const lane=(offset,span)=>{const t=(elapsed+offset)%span/span;return t<.5?t*2:(1-t)*2};
    for(const [i,x] of [10.28,11.20,12.78].entries()){
      const lanePos=lane(i*2400,12800+i*2200), z=2+lanePos*5.16;
      robot([x,z],-1,i===1?"#BDA573":materials.supportVehicle,false,lanePos>.43);
    }
    const x=12.0,z=2.15+lane(3000,19000)*4.63;
    addItem(rect(x,.10,z,.53,.17,1.05,"#37474F"));
    addItem(rect(x,.36,z-.18,.52,.43,.64,"#E9E8DE"));
    addItem(rect(x,.265,z+.36,.54,.27,.37,"#C49A4A"));
    if(cur.shift?.packing_id!=null){const [px,pz]=floor.packing_station;addItem(rect(px+.27,.56,pz+.30,.17,.15,.17,materials.cartons[1]))}
  }
  renderer.setBoxes("vehicles",frameBoxes);
  renderer.render();
  ctx.setTransform(density,0,0,density,0,0);
  ctx.clearRect(0,0,width,height);
  const pins=[0,1].map(i=>{
    const pos=pose(i);
    return pos?projector([pos[0],f[i]?.cargo ? .46 : .34,pos[1]]):null;
  });
  if(pins[0]&&pins[1]&&Math.abs(pins[0][0]-pins[1][0])<33&&Math.abs(pins[0][1]-pins[1][1])<25){
    const direction=pins[0][0]<=pins[1][0]?-1:1;
    pins[0][0]+=direction*14;pins[1][0]-=direction*14;
  }
  drawZoneLabels(pins,follow);
  pins.forEach((point,i)=>{
    const pin=$("pin"+i);if(!point){pin.hidden=true;return}
    const [x,y]=point;
    pin.hidden=x<16||x>width-16||y<37||y>height-38;
    pin.style.left=x+"px";pin.style.top=y+"px";pin.classList.toggle("active",i===state.selected);
    pin.setAttribute("aria-pressed",String(i===state.selected));
  });
}
function drawZoneLabels(pins,follow){
  const labels=[[state.phase>=3?"Staging":"Dock",floor.dock],[state.phase>=2?"Charge":"Home",floor.charger]];
  if(state.phase>=6)labels.push(["Charge",data.chargers[1]]);
  if(state.phase>=3)labels.push(["Pack",floor.packing_station]);
  if(state.phase>=1)for(const pick of Object.values(floor.pick_bays))labels.push(["Pick "+pick[0],pick[1]]);
  if(state.phase===7&&!follow)labels.push(["Loading yard",[11.6,8.8]]);
  const occupied=pins.filter(Boolean).map(([x,y])=>[x-18,y-40,x+18,y]);
  ctx.textAlign="center";ctx.textBaseline="middle";ctx.font=`600 ${width<500?11:12}px system-ui`;
  for(const [name,[x,z]] of labels){
    const [px,py]=projector([x,.05,z+.37]), widthHalf=ctx.measureText(name).width/2+5;
    if(px<7||px>width-7||py<25||py>height-24)continue;
    for(const offset of [0,17,-17,34]){
      const pyOffset=py+offset;
      const box=[px-widthHalf,pyOffset-8,px+widthHalf,pyOffset+8];
      if(box[0]<2||box[2]>width-2||box[1]<2||box[3]>height-2)continue;
      if(occupied.some(other=>box[0]<other[2]+2&&box[2]>other[0]-2&&box[1]<other[3]+2&&box[3]>other[1]-2))continue;
      occupied.push(box);
      ctx.fillStyle="#fffffff2";ctx.fillRect(box[0],box[1],widthHalf*2,16);
      ctx.fillStyle="#202A31";ctx.fillText(name,px,pyOffset);
      break;
    }
  }
}
function resize(){
  const box=canvas.getBoundingClientRect();width=box.width;height=box.height;density=Math.min(devicePixelRatio||1,2);
  renderer?.resize(width,height,density);
  labelCanvas.width=Math.round(width*density);labelCanvas.height=Math.round(height*density);drawScene();
}
function animate(now){
  const delta=last?Math.min(45,now-last):0;last=now;let dirty=false;
  if(state.play){
    state.tick+=delta/475*Number($("speed").value);
    if(live){
      state.tick=Math.min(state.tick,maxTick());
      if(live.result&&state.tick>=maxTick()){
        state.play=false;
        const result=live.result;
        const completed=result.orders_completed!=null?` · ${result.orders_completed} orders staged`:"";
        evaluationStatus(`${clean(result.outcome)} · ${result.steps} ticks${completed}`);
      }else if(!live.result&&!live.pending&&state.tick>=maxTick()-.5){
        nextEvaluationFrame();
      }
    }else if(state.tick>=maxTick()){
      if(loopsReference()){
        if(state.tick>=maxTick()+2)state.tick=0;
      }else{
        state.tick=maxTick();state.play=false;
      }
    }
    dirty=true;
  }
  if(state.phase===7&&!motion.matches){state.ambient+=delta;dirty=true}
  if(dirty&&now-drawnAt>=26){drawnAt=now;update();drawScene()}else if(!state.play&&Number($("tick").value)!==visibleTick()){update();drawScene()}
  requestAnimationFrame(animate);
}
$("scenario").addEventListener("change",e=>{
  if(runnable)startEvaluation(Number(e.target.value),live.sample);
  else activate(state.phase,e.target.value);
});
if(immersive){
  const stage=$("stage"), runPanel=$("runPanel"), inspector=$("floorInspector"), toolbar=$("floorControls");
  const toggle=$("togglePanels");
  const compact=matchMedia("(max-width: 700px), (max-height: 540px)");
  if(sandboxMode){
    stage.setAttribute("data-sandbox","");
    runPanel.open=!compact.matches;
    toggle.setAttribute("aria-controls",`${toggle.getAttribute("aria-controls")} sandbox-controls`);
  }
  const panels=toggle.getAttribute("aria-controls").split(" ").map($);
  $("phase").replaceChildren(...referenceData.phases.map(({title},phase)=>{
    const option=node("option",`V${phase} · ${title}`);
    option.value=phase;
    return option;
  }));
  $("phase").addEventListener("change",e=>location.assign(`/?phase=${e.target.value}`));
  $("sample").addEventListener("change",e=>startEvaluation(live.scenario,Number(e.target.value)));
  function togglePanels(){
    const hidden=stage.toggleAttribute("data-panels-hidden");
    for(const panel of panels)panel.hidden=hidden;
    toggle.textContent=hidden?"Show panels":"Hide panels";
  }
  toggle.addEventListener("click",togglePanels);
  for(const [panel, other] of [[runPanel,inspector],[inspector,runPanel]]){
    panel.addEventListener("toggle",()=>{
      if(panel.open&&compact.matches)other.open=false;
    });
  }
  compact.addEventListener("change",()=>{
    if(compact.matches&&inspector.open)runPanel.open=false;
  });
  document.addEventListener("keydown",event=>{
    if(event.key!=="Escape"||event.defaultPrevented)return;
    if(stage.hasAttribute("data-panels-hidden")){
      togglePanels();
      toggle.focus();
      return;
    }
    const panel=event.target.closest?.("details[open]") || [inspector,runPanel].find(entry=>entry.open);
    if(panel){
      panel.open=false;
      panel.querySelector("summary").focus();
    }
  });
  new ResizeObserver(()=>{
    if(stage.hasAttribute("data-panels-hidden"))return;
    controlsHeight=toolbar.offsetHeight;
    if(sandboxMode)stage.style.setProperty("--studio-controls-height",`${controlsHeight}px`);
    drawScene();
  }).observe(toolbar);
}
$("tick").addEventListener("input",e=>go(e.target.value));
$("play").addEventListener("click",togglePlay);
$("restart").addEventListener("click",()=>{
  if(live)startEvaluation(live.scenario,live.sample,sandboxMode?false:!motion.matches);
  else go(0);
});
$("route").addEventListener("change",drawScene);
for(const id of ["orbit","plan","follow"])$(id).addEventListener("click",()=>selectMode(id));
function pan(dx,dy){
  const {s,c,sp,scale}=cameraProjection();
  state.panX=minmax(state.panX-(dx*c+dy*s/sp)/scale,-12,12);
  state.panZ=minmax(state.panZ-(-dx*s+dy*c/sp)/scale,-12,12);
}
function zoom(ratio,x=width/2,y=cameraProjection().cy){
  const previous=state.zoom;
  state.zoom=minmax(previous*ratio,.45,3.5);
  const actual=state.zoom/previous;
  pan((x-width/2)*(1-actual),(y-cameraProjection().cy)*(1-actual));
  drawScene();
}
function orbit(dx,dy){
  if(state.mode==="plan"){pan(dx,dy);return}
  state.yaw=(state.yaw-dx*.008)%(Math.PI*2);
  state.pitch=minmax(state.pitch+dy*.006,.33,1.42);
}
function fitView(){
  resetCamera();
  update();
  drawScene();
}
$("zoomIn").addEventListener("click",()=>zoom(1.18));
$("zoomOut").addEventListener("click",()=>zoom(1/1.18));
$("resetCamera").addEventListener("click",fitView);
for(let i=0;i<2;i++)$("pin"+i).addEventListener("click",()=>selectUnit(i,true));
const pointers=new Map();
function local(e){const box=canvas.getBoundingClientRect();return [e.clientX-box.left,e.clientY-box.top]}
function inspectRobotAt(x,y){
  if(!immersive||$("unitLabels").hidden||!renderStatus.hidden||!projector)return;
  let nearest=-1, limit=Math.max(11,cameraProjection().scale*.38);
  for(let index=0;index<fleet(current()).length;index++){
    const position=pose(index);
    if(!position)continue;
    const [px,py]=projector([position[0],.2,position[1]]);
    const distance=Math.hypot(x-px,y-py);
    if(distance<limit){nearest=index;limit=distance}
  }
  if(nearest>=0)selectUnit(nearest,true);
}
function pairMetrics(){
  const [a,b]=[...pointers.values()];
  return {x:(a.x+b.x)/2,y:(a.y+b.y)/2,span:Math.hypot(a.x-b.x,a.y-b.y)};
}
canvas.addEventListener("pointerdown",e=>{
  if(e.button>2)return;
  const [x,y]=local(e);pointers.set(e.pointerId,{x,y,pan:e.shiftKey||e.button>0,moved:false});
  if(pointers.size>1)for(const pointer of pointers.values())pointer.moved=true;
  canvas.setPointerCapture(e.pointerId);
  if(e.pointerType==="mouse")canvas.focus({preventScroll:true});
});
canvas.addEventListener("pointermove",e=>{
  const p=pointers.get(e.pointerId);if(!p)return;
  const [x,y]=local(e),dx=x-p.x,dy=y-p.y;
  if(!p.moved&&Math.hypot(dx,dy)<4)return;
  const before=pointers.size>=2?pairMetrics():null;
  Object.assign(p,{x,y,moved:true});
  if(before){
    const after=pairMetrics();pan(after.x-before.x,after.y-before.y);
    if(before.span>8){zoom(after.span/before.span,after.x,after.y);return}
  }else if(p.pan||e.shiftKey){pan(dx,dy)}
  else orbit(dx,dy);
  drawScene();
});
canvas.addEventListener("pointerup",event=>{
  const pointer=pointers.get(event.pointerId);
  if(pointer&&!pointer.moved&&!pointer.pan&&!event.shiftKey)inspectRobotAt(...local(event));
});
for(const type of ["pointerup","pointercancel","lostpointercapture"])canvas.addEventListener(type,e=>pointers.delete(e.pointerId));
canvas.addEventListener("contextmenu",e=>e.preventDefault());
canvas.addEventListener("wheel",e=>{
  if(e.ctrlKey||e.metaKey||(!immersive&&!e.shiftKey)||!e.deltaY)return;
  e.preventDefault();const [x,y]=local(e);
  const units=e.deltaMode===1?15:e.deltaMode===2?height:1;
  zoom(Math.exp(-minmax(e.deltaY*units,-180,180)*.0026),x,y);
},{passive:false});
canvas.addEventListener("keydown",e=>{
  const arrows={ArrowLeft:[-24,0],ArrowRight:[24,0],ArrowUp:[0,-24],ArrowDown:[0,24]};
  if(arrows[e.key]){(e.shiftKey?pan:orbit)(...arrows[e.key]);drawScene()}
  else if(e.key==="+"||e.key==="=")zoom(1.18);
  else if(e.key==="-")zoom(1/1.18);
  else if(e.key==="Home")fitView();
  else return;
  e.preventDefault();
});
motion.addEventListener("change",e=>{if(e.matches){state.play=false;update();drawScene()}});
document.addEventListener("visibilitychange",()=>{last=0});
if(savedRun&&!immersive){
  $("factory-lede").textContent="Review a completed training result as a recorded, interactive factory replay.";
  $("factory-source").textContent="Saved training run";
  $("factory-source-note").textContent=`${savedRun.name} · preserved replay`;
}else if(savedRunError&&!immersive){
  $("factory-lede").textContent=`The requested saved run could not be opened. ${savedRunError}`;
}
if(immersive&&savedRunError){
  $("runPanel").open=true;
  evaluationStatus(savedRunError);
}
if(!immersive&&!savedRun)renderPhases();
const initialScenarios=data.phases[initialPhase].scenarios;
const requestedScenario=query.get("scenario");
activate(initialPhase,Object.hasOwn(initialScenarios,requestedScenario)?requestedScenario:undefined);
loadRunOptions();
if(sandboxMode){
  $("sandbox-controls").hidden=false;
  $("scenario").closest(".run-fields").hidden=true;
  startEvaluation(null,0,false);
}else if(runnable)startEvaluation();
new ResizeObserver(resize).observe(canvas);requestAnimationFrame(animate);
