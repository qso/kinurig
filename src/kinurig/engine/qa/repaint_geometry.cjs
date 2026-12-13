// Compare the same authored rig in two independently compiled WebAssembly exports.
const fs = require('node:fs');
const path = require('node:path');

async function open(dir) {
  const bytes = fs.readFileSync(path.join(dir, 'character.p2lrt'));
  const rt = (await WebAssembly.instantiate(fs.readFileSync(path.join(dir, 'p2l_runtime.wasm')))).instance.exports;
  const model = rt.p2l_alloc(bytes.length), scratch = rt.p2l_alloc(512);
  new Uint8Array(rt.memory.buffer, model, bytes.length).set(bytes);
  const rig = rt.p2l_rig_load(model, bytes.length, scratch, 512);
  if (!rig) throw Error('Cannot load compiled rig: ' + dir);
  rt.p2l_set_advanced(rig, 0);
  rt.p2l_behaviors(rig, 0);
  const list = kind => Array.from({length: rt['p2l_' + kind + '_count'](rig)}, (_, i) => {
    const memory = new Uint8Array(rt.memory.buffer), start = rt['p2l_' + kind + '_id'](rig, i);
    return new TextDecoder().decode(memory.subarray(start, memory.indexOf(0, start)));
  });
  const ids = list('parameter'), ranges = ids.map((_, i) => {
    rt.p2l_parameter_range(rig, i, scratch, scratch + 4, scratch + 8);
    return Array.from(new Float32Array(rt.memory.buffer, scratch, 3));
  });
  return {rt, rig, scratch, ids, ranges, meshes:list('mesh'),
    clips:list('clip'), expressions:list('expression'), bones:list('bone'), hits:list('hit_area')};
}

function geometry(model, index) {
  const {rt, rig, scratch} = model;
  const count = rt.p2l_mesh_vertex_count(rig, index);
  const ptr = rt.p2l_mesh_indices(rig, index, scratch);
  const length = new Uint32Array(rt.memory.buffer, scratch, 1)[0];
  return {points:new Float32Array(rt.memory.buffer, rt.p2l_mesh_vertices(rig,index), count * 2),
    indices:new Uint32Array(rt.memory.buffer, ptr, length), opacity:rt.p2l_mesh_opacity(rig, index)};
}

async function compare(before, after, options) {
  const [a, b] = await Promise.all([open(before), open(after)]);
  const checks = {};
  for (const key of ['ids','ranges','meshes','clips','expressions','bones','hits']) {
    checks[key] = JSON.stringify(a[key]) === JSON.stringify(b[key]);
  }
  const base = {checks, parameters:a.ids.length, meshes:a.meshes.length,
    clips:a.clips.length, expressions:a.expressions.length, bones:a.bones.length};
  if (!Object.values(checks).every(Boolean)) return {...base,pass:false};

  const retired = new Set(options.retired || []), edited = new Set(options.edited || []);
  // These ranges are normalized between the actual native default and the indicated endpoint.
  const mixed = [
    ['left_up', {ParamAngleX:-.9, ParamAngleY:.8, ParamEyeBallX:-.9}],
    ['right_down', {ParamAngleX:.9, ParamAngleY:-.8, ParamEyeBallX:.9}],
    ['upper_body', {ParamBodyAngleY:.45, ParamArmRA:.3, ParamArmLA:.3}],
  ];
  const controls = a.ids.filter(id => /^(ParamPose|ParamFan|ParamStudio|ParamLeg)/.test(id));
  const poses = [['neutral', {}], ...mixed, ...controls.flatMap(id =>
    [[id + ' min', {[id]:-1}], [id + ' max', {[id]:1}]])];
  const shots = [];
  const topology = a.meshes.every((id, i) => {
    const x = geometry(a, i), y = geometry(b, i);
    return x.points.length === y.points.length && x.indices.length === y.indices.length
      && x.indices.every((value,k) => value === y.indices[k]);
  });
  checks.topology = topology;
  if (!topology) return {...base,pass:false};

  // Physics and clocks are disabled; every sample begins at its saved native default.
  for (const [name, values] of poses) {
    for (const model of [a,b]) {
      for (let i=0;i<model.ids.length;i++) {
        const [lo,hi,neutral] = model.ranges[i], f = values[model.ids[i]] || 0;
        model.rt.p2l_set_parameter(model.rig,i,neutral + Math.abs(f) * ((f<0?lo:hi)-neutral));
      }
      model.rt.p2l_evaluate(model.rig);
    }
    let max = 0, maxEdited = 0, maxOpacity = 0, worst = null, retiredOpacity = 0;
    a.meshes.forEach((id,i) => {
      const x = geometry(a,i), y = geometry(b,i);
      if (retired.has(id)) {retiredOpacity = Math.max(retiredOpacity,y.opacity); return;}
      maxOpacity = Math.max(maxOpacity,Math.abs(x.opacity-y.opacity));
      let travel = 0;
      for (let k=0;k<x.points.length;k+=2) {
        const delta = Math.hypot(x.points[k]-y.points[k], x.points[k+1]-y.points[k+1]);
        if (!Number.isFinite(delta)) throw Error('Non-finite point in ' + id);
        travel = Math.max(travel,delta);
      }
      if (edited.has(id)) maxEdited = Math.max(maxEdited,travel);
      else if (travel>max) {max=travel;worst=id;}
    });
    shots.push({name,other_max_px:max,other_mesh:worst,edited_max_px:maxEdited,
      opacity_delta:maxOpacity,retired_opacity:retiredOpacity});
  }
  const allowed = options.vertexTolerancePx ?? .10;
  checks.pose_samples = shots.every(s => s.other_max_px<=allowed && s.opacity_delta<=.0001 && s.retired_opacity<=.0001);
  return {...base,pass:Object.values(checks).every(Boolean),vertex_tolerance_px:allowed,shots};
}
module.exports = compare;
if (require.main === module) compare(process.argv[2],process.argv[3],JSON.parse(fs.readFileSync(process.argv[4])))
  .then(report => {console.log(JSON.stringify(report));process.exitCode = report.pass?0:1;})
  .catch(error=>{console.error(error);process.exitCode=2;});
