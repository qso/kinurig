// Capture paired attachment and supporting meshes, in canvas pixels, without
// secondary animation. Select the same vertices across all body keyforms.
const fs = require('node:fs'), path = require('node:path');
const progress = require('../qa/solver_progress.cjs');
(async function() {
  const [folder, encoded] = process.argv.slice(2);
  const {meshes, poses} = JSON.parse(encoded);
  const bytes = fs.readFileSync(path.join(folder,"character.p2lrt"));
  const {instance} = await WebAssembly.instantiate(fs.readFileSync(path.join(folder,"p2l_runtime.wasm")));
  const rt = instance.exports, data = rt.p2l_alloc(bytes.length), error = rt.p2l_alloc(512);
  const mem = () => new Uint8Array(rt.memory.buffer);
  const str = p => new TextDecoder().decode(mem().subarray(p,mem().indexOf(0,p)));
  mem().set(bytes,data);
  const rig = rt.p2l_rig_load(data,bytes.length,error,512);
  if(!rig) throw Error(str(error));
  const parameters = Array.from({length:rt.p2l_parameter_count(rig)},(_,i)=>str(rt.p2l_parameter_id(rig,i)));
  const ids = Array.from({length:rt.p2l_mesh_count(rig)},(_,i)=>str(rt.p2l_mesh_id(rig,i)));
  const selected = meshes.map(id=>ids.indexOf(id));
  if (selected.includes(-1)) throw Error("Missing attachment mesh");
  rt.p2l_behaviors(rig,0);
  rt.p2l_set_advanced(rig,0);
  const frames = [];
  for(const pose of [{}, ...poses]) {
    rt.p2l_clear_parameter_overrides(rig);
    for(const [name,v] of Object.entries(pose)){
      const k = parameters.indexOf(name);
      if(k<0)throw Error("Missing axis "+name);
      rt.p2l_set_parameter_override(rig,k,v,1);
    }
    for(let n=0;n<5;n++)rt.p2l_update(rig,1/60);
    frames.push(Object.fromEntries(selected.map(i=>{
      const p=rt.p2l_mesh_vertices(rig,i);
      return [ids[i],Array.from(new Float32Array(rt.memory.buffer,p,2*rt.p2l_mesh_vertex_count(rig,i)))];
    })));
    progress();
  }
  process.stdout.write(JSON.stringify({status:'measured',frames}));
})().catch(e=>{console.error(e.message);process.exitCode=1;});
