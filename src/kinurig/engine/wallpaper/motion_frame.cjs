// Measure painted meshes in model coordinates, including cloth after a clip ends.
const fs = require("node:fs");
const path = require("node:path");
const progress = require("../qa/solver_progress.cjs");

async function measure(folder) {
  const config = path.join(folder, "wallpaper_config.json");
  const model = fs.existsSync(config) ? JSON.parse(fs.readFileSync(config)).modelPath : null;
  const bytes = fs.readFileSync(path.join(folder, model || "character.p2lrt"));
  const {instance} = await WebAssembly.instantiate(fs.readFileSync(path.join(folder, "p2l_runtime.wasm")));
  const rt = instance.exports, buffer = rt.p2l_alloc(bytes.length), scratch = rt.p2l_alloc(512);
  new Uint8Array(rt.memory.buffer).set(bytes, buffer);
  const bounds = [Infinity, Infinity, -Infinity, -Infinity];
  let samples = 0;
  function include(rig) {
    for (let i = 0; i < rt.p2l_mesh_count(rig); i++) {
      if (rt.p2l_mesh_opacity(rig, i) < 0.05) continue;
      const vertices = new Float32Array(rt.memory.buffer, rt.p2l_mesh_vertices(rig, i), 2 * rt.p2l_mesh_vertex_count(rig, i));
      for (let v = 0; v < vertices.length; v += 2) {
        bounds[0] = Math.min(bounds[0], vertices[v]); bounds[2] = Math.max(bounds[2], vertices[v]);
        bounds[1] = Math.min(bounds[1], vertices[v+1]); bounds[3] = Math.max(bounds[3], vertices[v+1]);
      }
    }
    samples++;
  }
  function load() {
    const rig = rt.p2l_rig_load(buffer, bytes.length, scratch, 512);
    if (!rig) throw Error("读取全身动作范围时无法载入模型");
    rt.p2l_behaviors(rig, 0);
    rt.p2l_set_advanced(rig, rt.p2l_advanced_available(rig));
    rt.p2l_evaluate(rig);
    return rig;
  }
  const neutral = load();
  rt.p2l_canvas(neutral, scratch, scratch+4);
  const [width, height] = new Float32Array(rt.memory.buffer, scratch, 2);
  const clips = rt.p2l_clip_count(neutral);
  include(neutral);
  const neutralBounds = bounds.slice();
  rt.p2l_rig_free(neutral);
  for (let clip = 0; clip < clips; clip++) {
    const rig = load();
    try {
      for (let f = 0; f < 60; f++) rt.p2l_update(rig, 1/60);
      rt.p2l_clip_info(rig, clip, scratch, scratch+4, scratch+8, scratch+12, scratch+16);
      const seconds = new DataView(rt.memory.buffer).getFloat32(scratch, true);
      rt.p2l_play(rig, clip);
      const count = Math.ceil(seconds * 60) + 24;
      for (let f = 1; f <= count; f++) {
        rt.p2l_update(rig, 1/60);
        if (f % 4 === 1 || f === count) include(rig);
        if (f % 60 === 0) progress();
      }
    } finally { rt.p2l_rig_free(rig); }
  }
  rt.p2l_dealloc(buffer, bytes.length); rt.p2l_dealloc(scratch, 512);
  if (!bounds.every(Number.isFinite) || !(width > 0 && height > 0)) throw Error("全身动作范围为空");
  return {status:"measured", canvas:[width,height], bounds, neutral_bounds:neutralBounds, clips, samples};
}
measure(process.argv[2]).then(v => console.log(JSON.stringify(v))).catch(e => {console.error(e.message); process.exitCode = 1;});
