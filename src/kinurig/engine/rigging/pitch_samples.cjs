// Measure conjugate eye translation at the existing Y keyforms of a fitted face.
const fs = require("node:fs"), path = require("node:path");
const progress = require('../qa/solver_progress.cjs');
(async function() {
  const [folder, encoded] = process.argv.slice(2);
  const {meshes, angles} = JSON.parse(encoded);
  const bytes = fs.readFileSync(path.join(folder, "character.p2lrt"));
  const {instance} = await WebAssembly.instantiate(fs.readFileSync(path.join(folder, "p2l_runtime.wasm")));
  const rt=instance.exports, data=rt.p2l_alloc(bytes.length), error=rt.p2l_alloc(512);
  const mem=()=>new Uint8Array(rt.memory.buffer);
  const str=p=>new TextDecoder().decode(mem().subarray(p,mem().indexOf(0,p)));
  mem().set(bytes, data);
  const rig=rt.p2l_rig_load(data,bytes.length,error,512); if (!rig) throw Error(str(error));
  const params=Array.from({length:rt.p2l_parameter_count(rig)},(_,i)=>str(rt.p2l_parameter_id(rig,i)));
  const ids=Array.from({length:rt.p2l_mesh_count(rig)},(_,i)=>str(rt.p2l_mesh_id(rig,i)));
  const selected=meshes.map(m=>ids.indexOf(m));
  if (selected.includes(-1) || !params.includes("ParamAngleY")) throw Error("Missing measured eye geometry");
  rt.p2l_behaviors(rig,0);rt.p2l_set_advanced(rig,rt.p2l_advanced_available(rig));
  const rows=[];
  for (const y of [0,...angles]) {
    rt.p2l_set_parameter(rig,params.indexOf("ParamAngleY"),y);
    for(let n=0;n<120;n++)rt.p2l_update(rig,1/60);
    progress();
    const centers=selected.map(i=>{
      const v=new Float32Array(rt.memory.buffer,rt.p2l_mesh_vertices(rig,i),2*rt.p2l_mesh_vertex_count(rig,i));
      let min=Infinity,max=-Infinity;
      for(let j=0;j<v.length;j+=2){min=Math.min(min,v[j]);max=Math.max(max,v[j]);}
      return (min+max)/2;
    });
    rows.push({y, iris:centers[1]-centers[0], white:centers[3]-centers[2]});
  }
  process.stdout.write(JSON.stringify({status: 'measured', rows}));
})().catch(e=>{console.error(e.message);process.exitCode=1;});
