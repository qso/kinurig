// Fixed-step horizontal turn, hold and release with no idle clip. Compare each
// garment's tip against its own attachment, never against the moving camera.
const fs=require("node:fs"),path=require("node:path"),progress=require("./solver_progress.cjs");
async function sample(dir){
  const read=name=>fs.readFileSync(path.join(dir,name));
  const config=JSON.parse(read("wallpaper_config.json"));
  const {instance}=await WebAssembly.instantiate(read("p2l_runtime.wasm"));
  const rt=instance.exports,bytes=read(config.modelPath),buf=rt.p2l_alloc(bytes.length),err=rt.p2l_alloc(512);
  new Uint8Array(rt.memory.buffer).set(bytes,buf);
  const rig=rt.p2l_rig_load(buf,bytes.length,err,512);
  const text=ptr=>{const data=new Uint8Array(rt.memory.buffer);return new TextDecoder().decode(data.subarray(ptr,data.indexOf(0,ptr)));};
  if(!rig)throw Error(text(err));
  rt.p2l_behaviors(rig,0);
  rt.p2l_set_advanced(rig,rt.p2l_advanced_available(rig)&~12);
  const names=Array.from({length:rt.p2l_parameter_count(rig)},(_,i)=>text(rt.p2l_parameter_id(rig,i)));
  const axes=Object.entries({ParamAngleX:27,ParamBodyAngleX:7,ParamBodyAngleZ:1.5})
    .map(([k,v])=>[names.indexOf(k),v]).filter(([i])=>i>=0);
  const crest=18,end=198,release=end+18;
  const controls=config.partControls||[];
  const parts=[];
  function vertices(i){
    return new Float32Array(rt.memory.buffer,rt.p2l_mesh_vertices(rig,i),2*rt.p2l_mesh_vertex_count(rig,i));
  }
  rt.p2l_evaluate(rig);
  for(let i=0;i<rt.p2l_mesh_count(rig);i++){
    const mesh=text(rt.p2l_mesh_id(rig,i)), part=controls.find(p=>p.mesh===mesh);
    if(rt.p2l_mesh_opacity(rig,i)<.15 || !(part?.profile==="ribbon"||/Bottomwear|Skirt|Drape/i.test(mesh)))continue;
    const xy=vertices(i);
    const byY=Array.from({length:xy.length/2},(_,j)=>2*j).sort((a,b)=>xy[a+1]-xy[b+1]);
    if(byY.length<6)continue;
    const n=Math.max(2,Math.round(byY.length*.15));
    parts.push({mesh,layer:part?.layer||text(rt.p2l_mesh_name(rig,i)),i,root:byY.slice(0,n),tip:byY.slice(-n),values:[]});
  }
  if(!parts.length||!axes.length)return {status:"not_applicable"};
  const ramp=t=>.5-.5*Math.cos(Math.PI*Math.max(0,Math.min(1,t/18)));
  for(let f=-60;f<=release+180;f++){
    const factor=ramp(f)-ramp(f-end);
    for(const [i,value] of axes)rt.p2l_set_parameter_override(rig,i,value*factor,1);
    rt.p2l_update(rig,1/60);
    if(f%30===0)progress();
    if(f<0)continue;
    for(const part of parts){
      const xy=vertices(part.i);
      const center=a=>a.reduce((s,j)=>s+xy[j],0)/a.length;
      part.values.push(center(part.tip)-center(part.root));
    }
  }
  rt.p2l_rig_free(rig);
  const round=n=>Math.round(n*1000)/1000;
  function measure(values,start){
    const a=values.slice(start,start+181);
    const tail=a.slice(120);
    const settled=tail.reduce((s,n)=>s+n,0)/tail.length;
    const excursion=Math.max(...a.map(x=>Math.abs(x-settled)));
    const threshold=Math.max(.5,excursion*.05);
    return {peak_px:round(excursion),last_second_span_px:round(Math.max(...tail)-Math.min(...tail)),
      settle_s:round((1+a.findLastIndex(n=>Math.abs(n-settled)>threshold))/60)};
  }
  const samples=parts.map(({mesh,layer,values})=>({mesh,layer,hold:measure(values,crest),release:measure(values,release),
    trace_px:values.filter((_,i)=>i%3===0).map(v=>round(v-values[0]))}));
  const worst=Math.max(...samples.flatMap(r=>[r.hold.last_second_span_px,r.release.last_second_span_px]));
  return {status:worst<=1?"pass":"review",fps:60,trace_interval_frames:3,hold_start:crest,release_start:release,
    inputs:Object.fromEntries(axes.map(([i,v])=>[names[i],v])),max_tail_span_px:worst,samples};
}
sample(process.argv[2]).then(r=>process.stdout.write(JSON.stringify(r))).catch(e=>{console.error(e);process.exitCode=1;});
