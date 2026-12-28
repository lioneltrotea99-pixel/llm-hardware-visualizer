"use strict";
const $ = id => document.getElementById(id);
const C = {teal:"#29d6df",green:"#56e5a8",blue:"#5b9fff",purple:"#b8a1ff",amber:"#efb568",
  text:"#eaf2fc",muted:"#93a8bd",dim:"#34465a"};
const num = v => typeof v === "number" && Number.isFinite(v) && v >= 0;
const clamp = (v,min,max) => Math.max(min,Math.min(max,v));
const pct = v => num(v) ? Math.round(v)+"%" : "—";
const gib = v => num(v) ? (v/1024).toFixed(2)+" GiB" : "—";
const tokens = v => num(v) ? (v>=1024 ? (v/1024).toFixed(v%1024===0?0:1)+"K" : String(Math.round(v))) : "—";
const rate = v => num(v) ? (v>=1000 ? (v/1000).toFixed(2)+" GB/s" : v.toFixed(v>=10?0:1)+" MB/s") : "—";
const bytesRate = v => num(v) ? (v>=1e6 ? (v/1e6).toFixed(2)+" MB/s" : (v/1e3).toFixed(1)+" kB/s") : "—";
const ratio = (x,y) => num(x)&&num(y)&&y>0?clamp(x/y*100,0,100):0;
const fresh = (v,ms=10000) => v && Number.isFinite(Date.parse(v.at)) && Date.now()-Date.parse(v.at)<ms;
const set = (id,v) => {$(id).textContent=v};
const bar = (id,v) => {$(id).style.width=clamp(v||0,0,100)+"%"};
let live = {}, mode = "live", demoKey="dense", paused = matchMedia("(prefers-reduced-motion: reduce)").matches;
let conn = false, angleIndex=0, angle=-0.34, targetAngle=-0.34, fanAngle=0, lastFrame=0, animClock=0;
let shownModel=null, sample={gpu:null,host:null,runtimes:null,model:null};
let coolingMode="load", aioAngle=0, gpuMotion=0, aioMotion=0;
let previousGPU=null, allocationDelta=null;
let bankGPU=null, bankRAM=null;
// Angular speed is a visual scale, never a claim of physical RPM.
function motionIntensity(load,sensor,mode,isCpu=false){
  if(mode==="sensor")return num(sensor)?clamp(sensor/(isCpu?2500:100),0,1):0;
  if(!num(load))return 0;
  return clamp((load-(isCpu?0:5))/(isCpu?100:95),0,1);
}
const aioRPM = s => {
  const values=s?.cooling?.sensors?.map(x=>x.rpm).filter(num)||[];
  return values.length?Math.max(...values):null;
};

const scenarios={
  dense:{name:"Dense 12B · example Q4",type:"Dense",size:7800,vram:7800,other:0,ctx:131072,max:262144,
    gpu:88,used:12250,ram:24400,fan:53,rx:620,tx:45,read:9000000,write:400000,
    structure:"Illustrative weights and cache; model fully GPU-resident in this scenario."},
  moe:{name:"MoE 35B / 3B active · example",type:"MoE",size:32768,vram:12000,other:20768,ctx:131072,max:262144,
    gpu:83,used:14800,ram:42000,fan:70,rx:5800,tx:470,read:18000000,write:450000,
    structure:"Illustrative expert placement. Active experts pulse; real routing requires engine instrumentation."},
  tight:{name:"Dense 30B · example quantised",type:"Dense",size:17408,vram:13900,other:3508,ctx:4096,max:131072,
    gpu:100,used:15750,ram:32000,fan:84,rx:2900,tx:380,read:6000000,write:100000,
    structure:"Illustrative offload with constrained context. Dense models may also use system RAM."}
};

function demoSnapshot(){
  const d=scenarios[demoKey], t=Date.now()/1000, wave=(Math.sin(t*.7)+1)/2, idle=(Math.sin(t*.19)+1)/2;
  const intensity=0.25+0.75*idle, stamp=new Date().toISOString();
  return {gpu:{at:stamp,name:"Example 16 GiB GPU · illustrative",total_mib:16303,used_mib:d.used,
    util_pct:Math.round(d.gpu*intensity),temp_c:34+37*intensity,power_w:30+265*intensity,
    fan_pct:Math.round(d.fan*intensity),rx_mb_s:d.rx*(.3+wave*.7)*intensity,tx_mb_s:d.tx*intensity,pcie_at:stamp},
    host:{at:stamp,ram_total_mib:63100,ram_available_mib:63100-d.ram,cpu_percent:demoKey==="tight"?Math.round(100*intensity):19+28*intensity,
      disk_read_bytes_s:d.read*(.2+wave*.8),disk_write_bytes_s:d.write,storage:{total_bytes:4096787476480,free_bytes:2019058466816},gpu_processes:[]},
    cooling:{at:stamp,sensors:[{name:"Illustrative radiator",rpm:Math.round(400+1900*intensity)}]},
    runtimes:{at:stamp,services:[],models:[]},model:{name:d.name,type:d.type,state:"illustrative",runtime:"Scenario",
      size_mib:d.size,vram_mib:d.vram,remainder_mib:d.other,context:d.ctx,max_context:d.max,source:"Illustrative scenario",structure:d.structure}};
}

function observedModel(runtimes,host){
  const rows=runtimes?.models;
  if(Array.isArray(rows) && rows.length){
    // Do not join an unrelated process to a runtime by guesswork.
    const m=rows.find(x=>x.state==="active")||rows.find(x=>x.state==="loading")||rows.find(x=>x.allocation_kind==="weights")||rows.find(x=>num(x.vram_mib))||rows[0];
    return {...m, matchCount:rows.length};
  }
  let process=host?.gpu_processes?.find(p => p.name && /llama|ollama|basalt/i.test(p.name) && (p.dedicated_mib||0)>64);
  if(!process && host?.llama_listeners?.length){
    // Process identity survives a counter refresh gap; do not invent allocation.
    const listener=host.llama_listeners[0];
    process=host.processes?.find(p=>p.pid===listener.pid && p.started===listener.started && p.name==="llama-server");
  }
  if(!process) return null;
  const m=process.model;
  return {name:m?.name || `${process.name} · PID ${process.pid}`,type:m?.type||"Architecture unconfirmed",
    state:"process observed",source:m ? m.source+" + OS process counters" : num(process.dedicated_mib)?"Windows process counter; model not identified":"Windows listener/process observed; GPU allocation unavailable",
    static_size_mib:m?.size_mib, pid:process.pid, dedicated_mib:process.dedicated_mib,
    shared_mib:process.shared_mib,ws_mib:process.ws_mib,context_requested:process.context_requested,
    max_context:m?.advertised_context, gpu_layers_requested:process.gpu_layers_requested,
    experts:m?.experts,active_experts_per_token:m?.active_experts_per_token};
}

function activeSnapshot(){
  if(mode==="demo") return demoSnapshot();
  const gpu=fresh(live.gpu,9000)? {...live.gpu}:null;
  if(gpu && !fresh({at:gpu.pcie_at},9000)){gpu.rx_mb_s=null;gpu.tx_mb_s=null;}
  const host=fresh(live.host,12000)?live.host:null;
  const primary=fresh(live.runtimes,40000)?live.runtimes:null;
  const direct=fresh(live.direct_llama,20000)?live.direct_llama:null;
  const directServices=direct?.services||[];
  const listenerFallback=(host?.llama_listeners||[]).filter(l=>!directServices.some(s=>s.port===l.port)).map(l=>({name:`llama.cpp PID ${l.pid}`,port:l.port,state:"listener"}));
  const runtimes=primary||direct||listenerFallback.length?{models:[...(direct?.models||[]),...(primary?.models||[])],
    services:[...(primary?.services||[]),...directServices,...listenerFallback]}:null;
  const cooling=fresh(live.cooling,45000)?live.cooling:null;
  return {gpu,host,runtimes,cooling,model:observedModel(runtimes,host)};
}

function status(text,kind){ const el=$("connection");el.className="status "+kind;el.lastChild.textContent=text; }
function textNode(tag,text,cls){const e=document.createElement(tag);if(cls)e.className=cls;e.textContent=text;return e;}

function renderMetrics(){
  sample=activeSnapshot();
  const {gpu:g,host:h,runtimes:r,model:m}=sample;
  status(mode==="demo"?"Illustrative simulation":g||h?"Live · local":conn?"Awaiting telemetry":"Disconnected",
    mode==="demo"?"demo":g||h?"live":"pending");
  set("gpuUtil",pct(g?.util_pct));bar("gpuBar",g?.util_pct);set("gpuDetail",num(g?.power_w)?g.power_w.toFixed(0)+" W · GPU compute":"GPU utilisation");
  set("vram",gib(g?.used_mib));bar("vramBar",ratio(g?.used_mib,g?.total_mib));set("vramDetail",num(g?.total_mib)?gib(g.total_mib)+" total · "+pct(ratio(g.used_mib,g.total_mib)):"Device total unavailable");
  const usedRAM=num(h?.ram_total_mib)&&num(h?.ram_available_mib)?Math.max(0,h.ram_total_mib-h.ram_available_mib):null;
  const rpm=aioRPM(sample);
  set("cpu",pct(h?.cpu_percent));bar("cpuBar",h?.cpu_percent);
  set("aioDetail",num(rpm)?Math.round(rpm)+" RPM · "+(mode==="demo"?"illustrative":"reported radiator sensor"):"AIO RPM unavailable");
  set("coolingNote",coolingMode==="load"?
    "Load response • Fan animation accelerates with GPU or CPU utilisation. Sensor readings above remain independent; physical fan speed is not controlled.":
    "Sensor motion • GPU follows reported fan percentage; AIO follows identifiable radiator RPM when exposed. Unknown sensors remain stationary. Visual speed is scaled.");
  set("gpuBankValue",num(g?.total_mib)?gib(g.used_mib)+" / "+gib(g.total_mib):"-");
  set("ramBankValue",num(h?.ram_total_mib)?gib(usedRAM)+" / "+gib(h.ram_total_mib):"-");
  const weights=mode==="demo"||m?.allocation_kind==="weights";
  set("gpuBankDetail",weights&&num(m?.vram_mib)?gib(m.vram_mib)+" weights (purple blocks)":"All device occupancy · weights unknown");
  set("ramBankDetail",weights&&num(m?.remainder_mib)?gib(m.remainder_mib)+" weights (purple blocks)":"All host occupancy · weights unknown");
  if(mode==="live"&&g&&g.at!==previousGPU?.at){
    allocationDelta=previousGPU&&num(g.used_mib)&&num(previousGPU.used_mib)&&Date.parse(g.at)-Date.parse(previousGPU.at)<12000?g.used_mib-previousGPU.used_mib:null;
    previousGPU=g;
  }
  let activity="Unknown",detail="Waiting for runtime evidence";
  if(mode==="demo"){activity="Scenario";detail="Illustrative inference activity";}
  else if(m?.state==="loading"){activity="Model loading";detail="Runtime-reported state";}
  else if(m?.state==="active"||m?.metrics?.processing>0){activity="Inference active";detail="Runtime-reported work";}
  else if(g&&num(Math.abs(allocationDelta??NaN))&&Math.abs(allocationDelta)>=64){activity="VRAM changed";detail=(allocationDelta>0?"+":"−")+gib(Math.abs(allocationDelta))+" device-wide; cause unknown";}
  else if(m){activity="Process observed";detail="Inference / loading not established";}
  else if(g){activity="GPU observed";detail="Model identity unavailable";}
  set("activityState",activity);set("activityDetail",detail);
  set("ram",gib(usedRAM));bar("ramBar",ratio(usedRAM,h?.ram_total_mib));set("ramDetail",num(h?.ram_available_mib)?gib(h.ram_available_mib)+" available":"Windows counters unavailable");
  set("fan",pct(g?.fan_pct));bar("fanBar",g?.fan_pct);set("fanDetail",(num(g?.temp_c)?g.temp_c.toFixed(1)+" °C · ":"")+(num(g?.fan_pct)?"reported fan %":"fan sensor unavailable"));
  const storage=h?.storage, diskUsed=num(storage?.total_bytes)&&num(storage?.free_bytes)?storage.total_bytes-storage.free_bytes:null;
  set("ssd",num(storage?.free_bytes)?(storage.free_bytes/2**40).toFixed(2)+" TiB free":"—");
  bar("ssdBar",ratio(diskUsed,storage?.total_bytes));set("ssdDetail",num(storage?.total_bytes)?(storage.total_bytes/2**40).toFixed(2)+" TiB total · "+(storage.scope||"selected volume"):"Storage capacity unavailable");
  set("rx",rate(g?.rx_mb_s));set("tx",rate(g?.tx_mb_s));set("read",bytesRate(h?.disk_read_bytes_s));set("write",bytesRate(h?.disk_write_bytes_s));
  set("sceneTag",mode==="demo"?"ILLUSTRATIVE SIMULATION":"OBSERVED HARDWARE");
  set("sceneSubtitle",mode==="demo"?"Compare possible model-loading arrangements":"Device activity and measured transfer rates");
  set("flowNote",mode==="demo"?"Illustrative data and placement. No model is loaded or modified by these scenarios.":
    "Particles respond to measured device-wide PCIe and all-disk I/O. Chip fills show overall capacity, not physical chip-level residency. Exact tensor transfers are not traced.");
  renderModel(m,h);
  const services=$("services");services.replaceChildren();
  const sr=mode==="demo"?[]:r?.services||[];
  for(const s of sr.length?sr:[{name:"Ollama",port:11434}]){
    const e=textNode("div","","service"), dot=textNode("span","","dot "+(s.state==="observed"?"green":"amber"));
    e.append(dot,textNode("strong",s.name),textNode("small",mode==="demo"?"Not queried in scenario":s.state==="observed"?`127.0.0.1:${s.port} · observed`:`:${s.port} · ${s.state==="auth_required"?"authentication required":s.state==="listener"?"listener found; metadata unavailable":s.state==="unavailable"?"not reachable":"not sampled"}`));
    if(s.active)e.append(textNode("small","Active: "+s.active));if(s.uncertain)e.append(textNode("small","Lease uncertain"));
    services.append(e);
  }
  const age=g?Math.max(0,Math.round((Date.now()-Date.parse(g.at))/1000)):null;
  set("sampleAge",mode==="demo"?"Simulated values":num(age)?`GPU sample ${age}s ago · host counters independent`:"No fresh GPU reading");
  if(w>0)draw();
}

function renderModel(m,h){
  shownModel=m;
  set("modelName",m?.name||"No identified model");
  set("modelType",m?.type||"Architecture unavailable");
  set("modelSource",m?.source||"Waiting for runtime or process evidence");
  set("modelStatus",m?.state?.toUpperCase()||"UNKNOWN");$("modelStatus").className="chip"+(m?" active":"");
  const split=num(m?.vram_mib)&&num(m?.remainder_mib)&&m.vram_mib+m.remainder_mib>0;
  const exactWeights=m?.allocation_kind==="weights";
  const buffer=$("bufferBreakdown");
  buffer.classList.toggle("hidden",!exactWeights);
  buffer.textContent=exactWeights?"GPU KV "+gib(m.gpu_kv_mib)+" · CPU KV "+gib(m.host_kv_mib)+" | GPU compute "+gib(m.gpu_compute_mib)+" · CPU compute "+gib(m.host_compute_mib):"";
  set("decodeRate",num(m?.metrics?.decode_tps)?m.metrics.decode_tps.toFixed(1)+" tok/s":"-");
  set("activeRequests",num(m?.metrics?.processing)?String(m.metrics.processing):"-");
  if(split){
    bar("allocGPU",ratio(m.vram_mib,m.vram_mib+m.remainder_mib));
    bar("allocRAM",ratio(m.remainder_mib,m.vram_mib+m.remainder_mib));bar("allocUnknown",0);
    set("allocGPUValue",gib(m.vram_mib));set("allocRAMValue",gib(m.remainder_mib));set("otherLabel",mode==="demo"?"CPU/RAM":"Non-VRAM");
    set("allocationEvidence",mode==="demo"?"Illustrative":"Runtime-reported");
    set("allocationNote",mode==="demo"?"Illustrative allocation, including the model's offloaded portion.": "Reported runtime size minus VRAM is non-VRAM allocation; it is not a measured unique physical RAM footprint or a per-tensor split.");
    if(exactWeights){set("otherLabel","CPU weights");set("allocationNote","Runtime-reported effective model weight buffers, separated from KV cache and compute. Not a per-tensor trace.");}
  }else{
    bar("allocGPU",0);bar("allocRAM",0);bar("allocUnknown",100);
    set("allocGPUValue",num(m?.dedicated_mib)?gib(m.dedicated_mib):"—");
    set("allocRAMValue",num(m?.shared_mib)?gib(m.shared_mib):"—");
    set("otherLabel",num(m?.shared_mib)?"Shared GPU":"Non-VRAM");
    set("allocationEvidence",num(m?.dedicated_mib)?"Process scope":"Unknown");
    set("allocationNote",num(m?.dedicated_mib)?
      "Windows GPU memory for this PID and adapter instance, not isolated model weights. Shared memory is not CPU offload. Exact weight/KV split unknown.":
      "The runtime has not reported a verified GPU/CPU weight split.");
  }
  if(num(m?.static_size_mib))$("allocationNote").textContent+=" Model file: "+gib(m.static_size_mib)+".";
  const ctx=num(m?.context)?m.context:m?.context_requested;
  set("contextValue",tokens(ctx));
  set("contextKind",num(m?.context)?(mode==="demo"?"Illustrative context":"Runtime-reported context"):num(m?.context_requested)?"Requested launch context":"Allocated context unavailable");
  bar("contextFill",num(ctx)&&num(m?.max_context)?ratio(ctx,m.max_context):0);
  set("contextMeta",num(m?.max_context)?`Advertised maximum ${tokens(m.max_context)}. ${mode==="demo"?"Illustrative ratio.":"Actual KV occupancy not established."}`:
    num(m?.context_requested)?"Configured context does not establish current token occupancy.":"Advertised capacity and actual token occupancy are distinct.");
  const grid=$("tensorGrid");grid.replaceChildren();
  $("tensorLegend").classList.toggle("hidden",mode!=="demo");
  for(let i=0;i<36;i++){
    const tile=document.createElement("span");
    if(mode==="demo"){
      if(demoKey==="dense")tile.className=i<29?"g":i<34?"k":"off";
      else if(demoKey==="moe")tile.className=i<12?"g":i<32?"r":"k";
      else tile.className=i<27?"g":i<35?"r":"k";
      if(demoKey==="moe"&&i<32&&((i+Math.floor(Date.now()/450))%11===0))tile.classList.add("on");
    }
    grid.append(tile);
  }
  set("tensorNote",mode==="demo"?scenarios[demoKey].structure:
    num(m?.experts)?`${m.experts} experts declared${num(m.active_experts_per_token)?` · ${m.active_experts_per_token} selected per token by architecture`:""}. Individual expert activation is not observed.`:
    "Exact tensor and expert placement unavailable. Grey tiles deliberately represent unknown data.");
  const list=$("processes");list.replaceChildren();
  if(mode==="demo"){list.append(textNode("div","Scenario only — no live process attribution.","empty"));return;}
  const procs=h?.gpu_processes?.filter(p=>p.name && (p.dedicated_mib||0)>10).slice(0,5)||[];
  if(!procs.length){list.append(textNode("div","No qualified GPU process rows in this sample.","empty"));return;}
  for(const p of procs){
    const e=textNode("div","","process");const id=textNode("div","","process-id"), val=textNode("div","","process-data");
    id.append(textNode("strong",p.name+" · PID "+p.pid),textNode("small","Adapter "+p.adapter));
    val.append(textNode("strong",gib(p.dedicated_mib)),textNode("small","Dedicated"));
    e.append(id,val);list.append(e);
  }
}

async function poll(){
  try{
    const response=await fetch("/api/telemetry",{cache:"no-store",signal:AbortSignal.timeout(4500)});
    if(!response.ok)throw new Error("Unavailable");
    const data=await response.json();if(data.schema!=="mission-control-v1")throw new Error("Invalid sample");
    live=data;conn=true;
  }catch{conn=false;}
  renderMetrics();setTimeout(poll,1700);
}

function changeMode(value){
  mode=value;
  bankGPU=null;bankRAM=null;previousGPU=null;allocationDelta=null;
  $("liveBtn").classList.toggle("selected",value==="live");$("liveBtn").setAttribute("aria-pressed",String(value==="live"));
  $("demoBtn").classList.toggle("selected",value==="demo");$("demoBtn").setAttribute("aria-pressed",String(value==="demo"));
  $("scenarios").classList.toggle("hidden",value!=="demo");renderMetrics();draw();
}
$("liveBtn").addEventListener("click",()=>changeMode("live"));
$("demoBtn").addEventListener("click",()=>changeMode("demo"));
$("fanModeBtn").addEventListener("click",()=>{
  coolingMode=coolingMode==="load"?"sensor":"load";
  $("fanModeBtn").textContent=coolingMode==="load"?"Fans: load response":"Fans: sensor motion";
  $("fanModeBtn").setAttribute("aria-pressed",String(coolingMode==="load"));
  renderMetrics();draw();
});
document.querySelectorAll("[data-demo]").forEach(b=>b.addEventListener("click",()=>{
  demoKey=b.dataset.demo;document.querySelectorAll("[data-demo]").forEach(x=>{
    x.classList.toggle("selected",x===b);x.setAttribute("aria-pressed",String(x===b));
  });renderMetrics();draw();
}));
$("pauseBtn").addEventListener("click",()=>{paused=!paused;$("pauseBtn").textContent=paused?"Resume motion":"Pause motion";$("pauseBtn").setAttribute("aria-pressed",String(paused));draw();});
$("viewBtn").addEventListener("click",()=>{angleIndex=(angleIndex+1)%3;targetAngle=[-.34,.28,-.72][angleIndex];if(paused)angle=targetAngle;draw();});
if(paused){$("pauseBtn").textContent="Resume motion";$("pauseBtn").setAttribute("aria-pressed","true");}

// Orthographic 3-D scene: geometry is built in x/y/z then projected each frame.
// The canvas has a bounded resolution and frame rate to limit browser overhead.
const canvas=$("scene"), ctx=canvas.getContext("2d",{alpha:false});
let w=0,h=0,scale=1,ox=0,oy=0,dpr=1;
function resize(){
  const r=canvas.getBoundingClientRect();w=Math.max(1,r.width);h=Math.max(1,r.height);
  dpr=Math.min(devicePixelRatio||1,1.5,1600/w,1000/h);
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);
  scale=Math.min(w/13.2,h/7.6);ox=w*.5;oy=h*.58;draw();
}
new ResizeObserver(resize).observe(canvas);
function P(x,y,z=0){
  const c=Math.cos(angle),s=Math.sin(angle);
  return [ox+(x*c-y*s)*scale,oy+((x*s+y*c)*.61-z*.92)*scale];
}
function poly(points,fill,stroke=null,width=1){
  if(!points.length)return;
  ctx.beginPath();const p=P(...points[0]);ctx.moveTo(...p);
  for(let i=1;i<points.length;i++)ctx.lineTo(...P(...points[i]));
  ctx.closePath();if(fill){ctx.fillStyle=fill;ctx.fill();}if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();}
}
function path(points,color,width=1,dash=[]){
  ctx.beginPath();ctx.moveTo(...P(...points[0]));for(let i=1;i<points.length;i++)ctx.lineTo(...P(...points[i]));
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
}
function box(x,y,z,l,d,t,top,front,side,edge="#40546b"){
  const aa=[x,y,z+t],b=[x+l,y,z+t],c=[x+l,y+d,z+t],dd=[x,y+d,z+t];
  poly([dd,c,[x+l,y+d,z],[x,y+d,z]],front,edge,.75);
  const right=Math.sin(angle)<0?[b,c,[x+l,y+d,z],[x+l,y,z]]:[aa,dd,[x,y+d,z],[x,y,z]];
  poly(right,side,edge,.75);poly([aa,b,c,dd],top,edge,.8);
}
function ring(x,y,z,r,fill,stroke,width=1){
  const pts=[];for(let i=0;i<48;i++){const a=i/48*Math.PI*2;pts.push([x+Math.cos(a)*r,y+Math.sin(a)*r,z]);}
  poly(pts,fill,stroke,width);
}
function rectTop(x,y,z,l,d,color,stroke=null){poly([[x,y,z],[x+l,y,z],[x+l,y+d,z],[x,y+d,z]],color,stroke,.65);}
function label(text,sub,wx,wy,wz,color,dx=0,dy=0){
  let [x,y]=P(wx,wy,wz);x+=dx;y+=dy;
  const font=Math.max(10,Math.min(13,w/72)),subfont=Math.max(9,font-2);
  ctx.font=`600 ${font}px Segoe UI, sans-serif`;
  let width=Math.max(ctx.measureText(text).width,sub?sub.length*subfont*.54:0)+17;
  const height=sub?37:23;
  x=clamp(x-width/2,5,w-width-5);y=clamp(y-height/2,40,h-height-5);
  ctx.fillStyle="#0b1624ed";ctx.strokeStyle=color+"90";ctx.lineWidth=1;
  ctx.beginPath();ctx.roundRect(x,y,width,height,5);ctx.fill();ctx.stroke();
  ctx.fillStyle=color;ctx.fillRect(x+5,y+6,3,height-12);
  ctx.fillStyle=C.text;ctx.font=`600 ${font}px Segoe UI, sans-serif`;ctx.fillText(text,x+12,y+font+3);
  if(sub){ctx.fillStyle=C.muted;ctx.font=`${subfont}px Segoe UI, sans-serif`;ctx.fillText(sub,x+12,y+height-6);}
}
function surfaceGrid(){
  // Faint PCB-like floor and traces.
  box(-5.4,-3,-.29,10.8,6,.14,"#112335","#091522","#0b1725","#274359");
  for(let i=-5;i<=5;i+=.5)path([[i,-2.95,-.14],[i,2.95,-.14]],"#1b3449",.55);
  for(let j=-2.5;j<=2.5;j+=.5)path([[-5.35,j,-.14],[5.35,j,-.14]],"#1b3449",.55);
  for(let i=0;i<7;i++){
    const a=-4.8+i*.32;path([[a,-.38,-.12],[a,.5+i*.09,-.12],[-.3,.5+i*.09,-.12]],"#244255",1);
  }
  for(let i=0;i<7;i++){
    const a=.52+i*.09;path([[.8,a,-.12],[2.1,a,-.12],[2.1,2.56+i*.04,-.12],[4.9,2.56+i*.04,-.12]],"#244255",1);
  }
  for(const x of [-5.05,5.05])for(const y of [-2.75,2.75]){ring(x,y,-.13,.13,"#172d3c","#687c8e");ring(x,y,-.12,.045,"#081420");}
}
function fanDisk(x,y,z,r,theta,speedKnown,intensity=0){
  ring(x,y,z-.015,r,"#09131d","#516879",1.6);
  ring(x,y,z,r*.91,"#0d202c","#2c4559",1);
  if(intensity>.65)ring(x,y,z+.012,r*.82,"#4b637388","#5b7484",1);
  for(let i=0;i<9;i++){
    const a=theta+i*Math.PI*2/9;
    const blade=[[x+Math.cos(a)*r*.22,y+Math.sin(a)*r*.22,z+.025],
      [x+Math.cos(a-.36)*r*.68,y+Math.sin(a-.36)*r*.68,z+.025],
      [x+Math.cos(a-.16)*r*.87,y+Math.sin(a-.16)*r*.87,z+.025],
      [x+Math.cos(a+.28)*r*.86,y+Math.sin(a+.28)*r*.86,z+.025],
      [x+Math.cos(a+.51)*r*.52,y+Math.sin(a+.51)*r*.52,z+.025]];
    poly(blade,intensity>.75?"#7890a1a0":i%2?"#627889":"#7890a1","#334d61",.7);
  }
  ring(x,y,z+.04,r*.22,"#344b5c","#a3b4bd",1.1);
  ring(x,y,z+.05,r*.09,speedKnown?"#43aaa6":"#627185");
}
function gpuCard(g){
  // Full three-dimensional GPU case with backplate, heatsink and three axial fans.
  box(-4.86,-2.65,.20,6.42,2.02,.13,"#395064","#172938","#1c2e3e","#516578");
  for(let i=0;i<24;i++){
    const x=-4.68+i*.25;box(x,-2.55,.32,.13,1.78,.19,"#576c7b","#253b4b","#334b5b","#405363");
  }
  box(-4.86,-2.67,.49,6.42,2.06,.25,"#233645","#172733","#13222d","#738798");
  poly([[-4.86,-2.67,.76],[-4.40,-2.67,.76],[-4.66,-2.16,.76],[-4.86,-1.1,.76]],"#4e6678");
  poly([[1.56,-2.67,.76],[1.56,-.61,.76],[1.12,-.61,.76],[1.27,-1.12,.76]],"#465f73");
  const fanKnown=num(g?.fan_pct);
  for(let i=0;i<3;i++){
    const x=-3.79+i*1.99;fanDisk(x,-1.64,.78,.79,fanAngle+i*.75,fanKnown,gpuMotion);
  }
  // Capacity indicator blocks: not a physical VRAM chip map.
  const filled=num(g?.used_mib)&&num(g?.total_mib)?Math.round(20*ratio(g.used_mib,g.total_mib)/100):0;
  for(let i=0;i<20;i++)rectTop(-4.66+i*.30,-.83,.77,.20,.12,i<filled?C.green:"#354b5d");
  // Backplate heat-pipe / PCIe edge.
  box(-4.98,-2.57,.17,.15,1.86,.66,"#637687","#2b3e4f","#354b5d","#7c8e9a");
  for(let i=0;i<15;i++)rectTop(-1.2+i*.13,-.54,.24,.081,.12,"#cba35d");
}
function ramModules(hd){
  const usage=num(hd?.ram_total_mib)&&num(hd?.ram_available_mib)?ratio(hd.ram_total_mib-hd.ram_available_mib,hd.ram_total_mib):null;
  for(let j=0;j<2;j++){
    const x=2.25,y=-.02+j*1.04;
    box(x,y,.03,2.83,.68,.09,"#21504b","#16433c","#17413b","#426a66");
    box(x+.04,y+.05,.12,2.75,.58,.23,"#334d63","#172839","#24394b","#5d7790");
    for(let i=0;i<8;i++)rectTop(x+.18+i*.31,y+.19,.36,.22,.23,num(usage)&&i+j*8<Math.round(16*usage/100)?"#7aacf5":"#2d445b","#7396b0");
    for(let i=0;i<23;i++)rectTop(x+.06+i*.116,y+.60,.135,.065,.045,"#c6a66e");
    rectTop(x+.07,y+.085,.36,2.68,.07,"#739bb0");
  }
}
function ssdDevice(){
  const x=-4.75,y=1.15;
  box(x,y,.02,3.05,.89,.09,"#23534d","#123d36","#17433c","#527b72");
  box(x+.25,y+.13,.11,.65,.61,.12,"#304153","#152838","#233449");
  box(x+1.02,y+.13,.11,.81,.61,.12,"#2a3f51","#182b3a","#213342");
  box(x+1.94,y+.13,.11,.7,.61,.12,"#2a3f51","#182b3a","#213342");
  rectTop(x+.38,y+.35,.24,.39,.1,"#8aabb8");
  for(let i=0;i<8;i++)rectTop(x+2.83,y+.08+i*.094,.115,.19,.048,"#d3b46d");
  ring(x+.12,y+.45,.12,.07,"#071619","#bac9cb");
}
function cpuDevice(){
  box(-.37,.50,.02,1.66,1.62,.12,"#273e4c","#1a2a3a","#233849","#60778a");
  box(-.18,.69,.14,1.28,1.24,.15,"#7c8f9d","#3b5263","#4d6575","#a3b3c1");
  rectTop(.04,.91,.30,.83,.79,"#213746","#a4b6c4");
  for(let i=0;i<8;i++)rectTop(.09+i*.088,.98,.31,.048,.61,"#496b7b");
}
function radiator(){
  // Separate triple-fan radiator and hoses. No fan-control interface.
  path([[.9,.85,.31],[1.55,.85,.55],[1.7,-1.8,.55],[2.23,-1.8,.50]],"#415666",7);
  path([[.95,1.13,.31],[1.7,1.13,.64],[1.86,-1.55,.64],[2.23,-1.55,.50]],"#667b8b",6);
  box(2.18,-2.68,.13,3.00,1.31,.28,"#35495a","#192936","#223643","#678093");
  for(let i=0;i<3;i++)fanDisk(2.69+i*.99,-2.025,.44,.445,aioAngle+i*.5,num(aioRPM(sample)),aioMotion);
}
function memoryRack(x,y,z,l,d,count,used,total,model,color){
  box(x,y,z,l,d,.10,"#152b38","#203847","#13212b",color);
  const valid=num(used)&&num(total)&&total>0;
  const filled=valid?ratio(used,total)*count/100:0;
  const weights=valid&&num(model)?Math.min(filled,ratio(model,total)*count/100):0;
  const step=l/count;
  for(let i=0;i<count;i++){
    const fraction=clamp(filled-i,0,1),active=fraction>.005,knownWeight=i+.5<weights;
    const top=knownWeight?"#b6a0fa":active?color:"#293a4e";
    const front=knownWeight?"#7460ab":active?color+"a0":"#1c2b3b";
    box(x+i*step+.015,y+.035,z+.10,step-.03,d-.07,.10+.38*fraction,top,front,knownWeight?"#54438c":active?"#304c59":"#182b39",active?color+"80":"#435266");
  }
}
const P_RX=[[2.25,.34,.25],[1.96,.34,.18],[1.96,-.31,.18],[.53,-.31,.22],[.53,-.60,.38]];
const P_TX=[[.28,-.60,.42],[.28,-.12,.22],[1.73,-.12,.18],[1.73,1.16,.18],[2.25,1.16,.25]];
const D_READ=[[-1.68,1.40,.19],[-1.25,1.40,.19],[-1.25,.93,.18],[-.37,.93,.18]];
const D_WRITE=[[-.37,1.76,.18],[-1.05,1.76,.18],[-1.05,1.72,.18],[-1.68,1.72,.18]];
function flow(points,rateValue,color,time,scaleFactor=1){
  path(points,color+"35",3);path(points,color+"78",1.3,[4,5]);
  if(!num(rateValue)||rateValue<=0)return;
  // Relative, log-scaled animation intensity, not actual bytes per particle.
  const strength=clamp(Math.log10(1+rateValue*scaleFactor)/4,0.04,1);
  const pp=points.map(p=>P(...p)),segments=[];let length=0;
  for(let i=1;i<pp.length;i++){const d=Math.hypot(pp[i][0]-pp[i-1][0],pp[i][1]-pp[i-1][1]);segments.push(d);length+=d;}
  const count=Math.max(1,Math.round(2+strength*8)),speed=18+95*strength;
  ctx.save();ctx.shadowColor=color;ctx.shadowBlur=7;
  for(let i=0;i<count;i++){
    let pos=(time*speed+i*length/count)%length;
    for(let j=0;j<segments.length;j++){
      if(pos<=segments[j]||j===segments.length-1){
        const f=segments[j]>0?clamp(pos/segments[j],0,1):0;
        const x=pp[j][0]+(pp[j+1][0]-pp[j][0])*f,y=pp[j][1]+(pp[j+1][1]-pp[j][1])*f;
        ctx.beginPath();ctx.arc(x,y,1.6+strength*1.6,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();break;
      }pos-=segments[j];
    }
  }
  ctx.restore();
}
function draw(){
  if(!ctx||!w||!h)return;
  const {gpu:g,host:hd}=sample;
  const bg=ctx.createRadialGradient(w*.48,h*.42,5,w*.48,h*.42,w*.65);bg.addColorStop(0,"#172e45");bg.addColorStop(1,"#08121d");ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
  surfaceGrid();
  // Topology conceptual: Host-side endpoint is CPU/RAM complex. No assertion of a
  // measured exact physical or tensor route through these chips.
  flow(P_RX,g?.rx_mb_s,C.teal,animClock);
  flow(P_TX,g?.tx_mb_s,C.green,animClock);
  flow(D_READ,hd?.disk_read_bytes_s,C.purple,animClock,.000001);
  flow(D_WRITE,hd?.disk_write_bytes_s,C.amber,animClock,.000001);
  radiator();gpuCard(g);cpuDevice();ramModules(hd);ssdDevice();
  const m=sample.model,weights=mode==="demo"||m?.allocation_kind==="weights";
  const usedRAM=num(hd?.ram_total_mib)&&num(hd?.ram_available_mib)?hd.ram_total_mib-hd.ram_available_mib:null;
  memoryRack(-4.68,-2.66,1.02,6.03,.36,16,num(g?.used_mib)?(paused?g.used_mib:bankGPU??g.used_mib):null,g?.total_mib,weights?m?.vram_mib:null,C.green);
  memoryRack(2.25,.02,.72,2.83,.35,16,num(usedRAM)?(paused?usedRAM:bankRAM??usedRAM):null,hd?.ram_total_mib,weights?m?.remainder_mib:null,C.blue);
  const compact=w<550;
  label("GPU · VRAM bank",compact?null:num(g?.used_mib)?gib(g.used_mib)+" / "+gib(g.total_mib):"Capacity unknown",-1.65,-2.7,1.62,C.green,0,-7);
  label("CPU AIO radiator",compact?null:coolingMode==="load"?pct(hd?.cpu_percent)+" CPU load":num(aioRPM(sample))?Math.round(aioRPM(sample))+" RPM":"RPM unknown",3.7,-2.4,.58,C.amber,0,-14);
  label("System RAM",compact?null:num(hd?.ram_available_mib)?gib(hd.ram_available_mib)+" available":"Capacity unknown",3.67,2.03,.23,C.blue,0,20);
  label("NVMe SSD",compact?null:"Selected volume · all-disk I/O",-3.3,2.23,.18,C.purple,0,23);
  label("CPU",compact?null:pct(hd?.cpu_percent)+" utilisation",.46,2.45,.25,C.teal,0,20);
}
function animate(t){
  requestAnimationFrame(animate);
  if(document.hidden||t-lastFrame<40)return;
  const dt=clamp((t-lastFrame)/1000,0,.1);lastFrame=t;
  if(paused)return;
  const movingCamera=Math.abs(targetAngle-angle)>.001;
  angle+=(targetAngle-angle)*.14;animClock+=dt;
  const targetGPU=motionIntensity(sample.gpu?.util_pct,sample.gpu?.fan_pct,coolingMode);
  const targetAIO=motionIntensity(sample.host?.cpu_percent,aioRPM(sample),coolingMode,true);
  const gUsed=sample.gpu?.used_mib, host=sample.host;
  const rUsed=num(host?.ram_total_mib)&&num(host?.ram_available_mib)?host.ram_total_mib-host.ram_available_mib:null;
  const bankMoving=(num(gUsed)&&num(bankGPU)&&Math.abs(gUsed-bankGPU)>1)||(num(rUsed)&&num(bankRAM)&&Math.abs(rUsed-bankRAM)>1);
  bankGPU=num(gUsed)?(bankGPU===null?gUsed:bankGPU+(gUsed-bankGPU)*.16):null;
  bankRAM=num(rUsed)?(bankRAM===null?rUsed:bankRAM+(rUsed-bankRAM)*.16):null;
  gpuMotion+=(targetGPU-gpuMotion)*.16;aioMotion+=(targetAIO-aioMotion)*.16;
  if(gpuMotion>.005)fanAngle=(fanAngle+dt*12*gpuMotion)%(Math.PI*2);
  if(aioMotion>.005)aioAngle=(aioAngle+dt*12*aioMotion)%(Math.PI*2);
  if(movingCamera||bankMoving||gpuMotion>.005||aioMotion>.005||[sample.gpu?.rx_mb_s,sample.gpu?.tx_mb_s,
     sample.host?.disk_read_bytes_s,sample.host?.disk_write_bytes_s].some(v=>num(v)&&v>0))draw();
}
requestAnimationFrame(animate);resize();renderMetrics();poll();
setInterval(()=>{if(mode==="demo"){renderMetrics();if(paused)draw();}else if(paused)draw();},1000);
