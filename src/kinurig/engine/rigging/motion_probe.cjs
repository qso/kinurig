// Read shipped geometry through the public p2l runtime ABI. Units are model canvas pixels.
const fs = require("node:fs");
const path = require("node:path");
const progress = require('../qa/solver_progress.cjs');

async function measure(folder, features, boundParts = []) {
  const configPath = path.join(folder, "wallpaper_config.json");
  const config = fs.existsSync(configPath) ? JSON.parse(fs.readFileSync(configPath)) : {};
  const bytes = fs.readFileSync(path.join(folder, config.modelPath || "character.p2lrt"));
  const {instance} = await WebAssembly.instantiate(fs.readFileSync(path.join(folder, "p2l_runtime.wasm")));
  const rt = instance.exports;
  const memory = () => new Uint8Array(rt.memory.buffer);
  const text = ptr => new TextDecoder().decode(memory().subarray(ptr, memory().indexOf(0, ptr)));
  const ptr = rt.p2l_alloc(bytes.length), error = rt.p2l_alloc(512);
  memory().set(bytes, ptr);
  const load = () => {
    const rig = rt.p2l_rig_load(ptr, bytes.length, error, 512);
    if (!rig) throw Error(text(error));
    rt.p2l_behaviors(rig, 0);
    rt.p2l_set_advanced(rig, rt.p2l_advanced_available(rig));
    return rig;
  };
  const rig = load();
  const ids = (count, get) => Array.from({length: rt[count](rig)}, (_, i) => text(rt[get](rig, i)));
  const meshIds = ids("p2l_mesh_count", "p2l_mesh_id");
  const params = ids("p2l_parameter_count", "p2l_parameter_id");
  const clips = ids("p2l_clip_count", "p2l_clip_name");
  function vertices(r, id) {
    const i = meshIds.indexOf(id);
    if (i < 0) return [];
    return Array.from(new Float32Array(rt.memory.buffer, rt.p2l_mesh_vertices(r, i), 2 * rt.p2l_mesh_vertex_count(r, i)));
  }
  const steps = (r, frames) => {
    for (let i = 0; i < frames; i++) rt.p2l_update(r, 1 / 60);
    progress();
  };
  const dimensions = rt.p2l_alloc(8);
  rt.p2l_canvas(rig, dimensions, dimensions + 4);
  const [width, height] = Array.from(new Float32Array(rt.memory.buffer, dimensions, 2));
  const displacement = (a, b) => {
    const vals = [];
    for (let i = 0; i < a.length; i += 2) vals.push(Math.hypot(a[i]-b[i], a[i+1]-b[i+1]));
    return vals;
  };
  const round = v => Math.round(v * 10000) / 10000;
  function endpoints(axis, value, mesh) {
    const fresh = load(), i = params.indexOf(axis);
    if (i < 0) return null;
    rt.p2l_evaluate(fresh);
    const neutral = vertices(fresh, mesh);
    rt.p2l_set_parameter(fresh, i, value);
    rt.p2l_evaluate(fresh);
    const posed = vertices(fresh, mesh);
    rt.p2l_rig_free(fresh);
    return {mesh, parameter: axis, value, max_vertex_travel_px: round(Math.max(0, ...displacement(neutral, posed)))};
  }
  const limbs = [];
  for (const b of features.skeleton?.bones || []) {
    if (!b.drawables.length || !["THIGH", "UPPER_ARM"].includes(b.role)) continue;
    const axis = b.role === "THIGH" ? "ParamSkelCrouch" : "ParamArm" + b.side[0] + "A";
    const entry = endpoints(axis, b.role === "THIGH" ? 0.45 : 50, b.drawables[0]);
    if (entry) limbs.push(entry);
  }
  const sim = [];
  const clothMeshes = (features.simulations || []).flatMap(body => body.meshes);
  if (clothMeshes.length) {
    // Each rig already solves every cloth body. Read all surfaces from the same
    // two matched worlds after the identical still/wind history.
    const still = load(), wind = load();
    steps(still, 60); steps(wind, 60);
    rt.p2l_sim_wind(wind, 300, 0);
    steps(still, 90); steps(wind, 90);
    for (const id of clothMeshes) {
      const base = vertices(still, id), moved = vertices(wind, id), diff = displacement(base, moved);
      const order = diff.map((_, i) => i).sort((a,b) => base[2*a+1]-base[2*b+1]);
      const n = Math.max(1, Math.floor(order.length / 5));
      const mean = ids => ids.reduce((s,i) => s+diff[i],0) / ids.length;
      sim.push({mesh: id, fixed_end_mean_px: round(mean(order.slice(0,n))),
        loose_end_mean_px: round(mean(order.slice(-n))), max_vertex_travel_px: round(Math.max(0,...diff))});
    }
    rt.p2l_rig_free(still); rt.p2l_rig_free(wind);
  }
  steps(rig, 100);
  const geometry = require("./mesh_strain.cjs")(rt, rig, meshIds, vertices, features);
  const contacts = {};
  const centerY = values => values.reduce((sum, v, i) => sum + (i % 2 ? v : 0), 0) / (values.length / 2);
  const faceId = meshIds.find(id => /^ArtMeshFace\d*$/.test(id));
  const faceY = faceId ? centerY(vertices(rig, faceId)) : null;
  for (const side of ["LEFT", "RIGHT"]) {
    const bones = (features.skeleton?.bones || []).filter(b => b.side === side);
    const sole = ["FOOT", "SHIN", "THIGH"].map(role => bones.find(b => b.role === role && b.drawables?.length)).find(Boolean);
    if (!sole || faceY === null) continue;
    for (const id of sole.drawables) {
      const base = vertices(rig,id);
      if (!base.length) continue;
      const down = centerY(base) > faceY ? 1 : -1;
      const y = base.filter((_,i) => i%2).map(v => down*v);
      const low = Math.min(...y), high = Math.max(...y);
      const indices = y.map((v,i) => v >= high - 0.15*(high-low) ? i : -1).filter(i => i >= 0);
      if (indices.length) contacts[id] = {base, indices};
    }
  }
  const soleTravel = {};
  const clipInfo = rt.p2l_alloc(20);
  const curves = {};
  for (const name of ["Studio Idle", ...(features.motions || [])]) {
    const i = clips.indexOf(name);
    if (i < 0) continue;
    const r = load();
    steps(r, 100);
    const selected = params.filter(p => /^(ParamAngle[XYZ]|ParamBodyAngle[XYZ]|Param(?:Arm|Leg)[LR][AB]|ParamFoot[LR]|ParamSkel(?:Weight|Crouch|Hop))$/.test(p));
    const ranges = Object.fromEntries(selected.map(p => [p,[Infinity,-Infinity]]));
    rt.p2l_play(r, i);
    const hasInfo = rt.p2l_clip_info(r, i, clipInfo, clipInfo+4, clipInfo+8, clipInfo+12, clipInfo+16);
    const seconds = hasInfo ? new DataView(rt.memory.buffer).getFloat32(clipInfo, true) : (name === "Studio Idle" ? 12 : 3);
    // Include the landing of a short clip and its immediate cloth response.
    const frameCount = Math.max(180, Math.ceil(seconds*60));
    const inspectShape = ["Cheer","Wave","LegKick","Weight Shift","Soft Knee Bend"].includes(name);
    for (let frame = 1; frame <= frameCount; frame++) {
      rt.p2l_update(r,1/60);
      if (frame % 60 === 0) progress();
      if (inspectShape) geometry.sample(name,r,frame/60);
      if (name === "Weight Shift" || name === "Soft Knee Bend") {
        const clipSoles = soleTravel[name] ||= {};
        for (const [id, {base, indices}] of Object.entries(contacts)) {
          const posed = vertices(r,id);
          const dx = indices.reduce((sum, i) => sum + posed[2*i]-base[2*i], 0) / indices.length;
          const dy = indices.reduce((sum, i) => sum + posed[2*i+1]-base[2*i+1], 0) / indices.length;
          const row = clipSoles[id] ||= {max_horizontal_px:0, max_vertical_px:0};
          row.max_horizontal_px = Math.max(row.max_horizontal_px, Math.abs(dx));
          row.max_vertical_px = Math.max(row.max_vertical_px, Math.abs(dy));
        }
      }
      const current = new Float32Array(rt.memory.buffer, rt.p2l_parameter_current(r), params.length);
      for (const p of selected) {
        const value=current[params.indexOf(p)];
        ranges[p][0]=Math.min(ranges[p][0],value); ranges[p][1]=Math.max(ranges[p][1],value);
      }
    }
    curves[name]=Object.fromEntries(Object.entries(ranges).filter(([,v])=>v[1]-v[0]>0.01).map(([k,v])=>[k,v.map(round)]));
    rt.p2l_rig_free(r);
  }
  rt.p2l_dealloc(clipInfo, 20);
  // Check the iris carrier itself; translation alone does not change its width/height.
  const irisIds = meshIds.filter(n=>/^ArtMeshIrides[LR]\d*$/.test(n));
  const eye = {};
  if (params.includes("ParamEyeBallForm")) {
    const r = load(), p = params.indexOf("ParamEyeBallForm");
    function shape(id) {
      const v = vertices(r,id), x=[], y=[];
      for (let i=0;i<v.length;i+=2) { x.push(v[i]); y.push(v[i+1]); }
      return [Math.max(...x)-Math.min(...x), Math.max(...y)-Math.min(...y)];
    }
    rt.p2l_evaluate(r);
    const neutral = Object.fromEntries(irisIds.map(id=>[id,shape(id)]));
    rt.p2l_set_parameter(r,p,1); rt.p2l_evaluate(r);
    for (const id of irisIds) eye[id]=shape(id).map((v,i)=>round(v-neutral[id][i]));
    rt.p2l_rig_free(r);
  }
  const available = rt.p2l_advanced_available(rig); steps(rig, 1);
  const packed = config.partControls || [];
  // A segmented ribbon has one attachment. An interior overlap is supposed
  // to travel. Join only measured chains, without hiding an unbound segment.
  const controls = packed.length ? packed : boundParts;
  const byId = new Map(controls.map(p => [p.mesh,p]));
  const chains = features.material_motion?.streamers || {};
  const parts = [];
  for (const p of controls) {
    const group = chains[p.mesh]?.members;
    if (!group?.length) {
      parts.push(p);
      continue;
    }
    if (!group.includes(p.mesh) || group.some(id => !byId.has(id) || !meshIds.includes(id))) {
      throw Error("Incomplete ribbon " + p.mesh);
    }
    if (group[0] === p.mesh) parts.push({...p,members:group});
  }
  const response = require("./drapery_response.cjs")(rt, load, vertices, params.indexOf("ParamBodyAngleY"), parts, progress);
  const result = {status:'measured', canvas:[width,height], advanced_flags:available, colliders:rt.p2l_sim_colliders(rig,0,0),
    limbs, cloth_wind_300_px_s2:sim, drapery_body_y_pulse:response,
    drapery_control_source:packed.length ? "wallpaper_config" : "compiled_layer_mapping",
    clip_geometry:geometry.result(), grounded_sole_travel:soleTravel, clip_ranges:curves, iris_size_delta_px:eye};
  rt.p2l_rig_free(rig);
  return result;
}
module.exports = measure;
if (require.main === module) {
  const features = JSON.parse(fs.readFileSync(process.argv[3]));
  measure(process.argv[2], features.rig_features || features, features.part_controls || [])
    .then(data => process.stdout.write(JSON.stringify(data, (_key, value) =>
      typeof value === "number" ? +value.toFixed(4) : value)))
    .catch(error => { console.error(error.message); process.exitCode=1; });
}
