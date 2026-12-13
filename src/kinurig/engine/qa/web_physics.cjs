// Evaluate the shipped WASM with a repeatable character motion and a separately settled body pulse.
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const draperyResponse = require("../rigging/drapery_response.cjs");

async function sample(folder, meshFile, out) {
  const config = JSON.parse(fs.readFileSync(path.join(folder, "wallpaper_config.json")));
  const selected = JSON.parse(fs.readFileSync(meshFile));
  const bytes = fs.readFileSync(path.join(folder, config.modelPath));
  const wasm = fs.readFileSync(path.join(folder, "p2l_runtime.wasm"));
  const {instance} = await WebAssembly.instantiate(wasm);
  const rt = instance.exports;
  const buffer = rt.p2l_alloc(bytes.length), error = rt.p2l_alloc(512);
  new Uint8Array(rt.memory.buffer).set(bytes, buffer);
  function string(pointer) {
    const memory = new Uint8Array(rt.memory.buffer);
    return new TextDecoder().decode(memory.subarray(pointer, memory.indexOf(0, pointer)));
  }
  function load() {
    const rig = rt.p2l_rig_load(buffer, bytes.length, error, 512);
    if (!rig) throw Error(string(error));
    rt.p2l_behaviors(rig, 0);
    rt.p2l_set_advanced(rig, rt.p2l_advanced_available(rig));
    return rig;
  }
  const rig = load();
  const params = Array.from({length: rt.p2l_parameter_count(rig)}, (_, i) => string(rt.p2l_parameter_id(rig, i)));
  const parts = selected.map(index => {
    const mesh = string(rt.p2l_mesh_id(rig, index));
    const source = (config.partControls || []).find(p => p.mesh === mesh);
    return {index, mesh, layer: source?.layer || mesh, profile: source?.profile || "long"};
  });
  function vertices(handle, index) {
    return new Float32Array(rt.memory.buffer, rt.p2l_mesh_vertices(handle, index), 2 * rt.p2l_mesh_vertex_count(handle, index));
  }
  const indices = parts.map(part => {
    const count = rt.p2l_mesh_vertex_count(rig, part.index), n = Math.min(150, count);
    return Array.from({length: n}, (_, i) => Math.floor(i * count / n));
  });
  const dims = rt.p2l_alloc(8);
  rt.p2l_canvas(rig, dims, dims + 4);
  const canvas = Array.from(new Float32Array(rt.memory.buffer, dims, 2));
  const size = canvas.map(v => Math.max(1, Math.round(500 * v / Math.max(...canvas))));
  const pixelCount = size[0] * size[1] * 4, pixels = rt.p2l_alloc(pixelCount);
  const shots = [89, 137, 185, 233, 281], sampled = [], nativeMs = [];
  const axes = [["ParamAngleX",24,1.6],["ParamAngleY",13,1.3],["ParamBodyAngleY",5,2.15],
    ["ParamBodyAngleX",4,1.6],["ParamBodyAngleZ",4,0.85]].map(([name,amplitude,rate]) =>
      [params.indexOf(name),amplitude,rate]).filter(([index]) => index >= 0);
  for (let frame = 0; frame <= shots.at(-1); frame++) {
    const t = Math.max(0,(frame-90)/60);
    for (const [axis, amplitude, rate] of axes)
      rt.p2l_set_parameter_override(rig, axis, amplitude * Math.sin(t * rate), 1);
    const start = performance.now();
    rt.p2l_update(rig, 1/60);
    if (frame >= 90) nativeMs.push(performance.now() - start);
    if (frame >= 89 && (frame+1)%12 === 6) {
      sampled.push(parts.map((part, j) => {
        const xy = vertices(rig, part.index);
        return indices[j].flatMap(i => [xy[2*i], xy[2*i+1]]);
      }));
    }
    if (shots.includes(frame)) {
      if (!rt.p2l_render(rig, pixels, ...size, 0, 1)) throw Error("Runtime rendering failed");
      fs.writeFileSync(path.join(out, frame+".rgba"), new Uint8Array(rt.memory.buffer, pixels, pixelCount));
    }
  }
  rt.p2l_rig_free(rig);
  const axis = params.indexOf("ParamBodyAngleY");
  const down = {...rt, p2l_set_parameter_override: (h, i, v, w) =>
    rt.p2l_set_parameter_override(h, i, i === axis ? -v : v, w)};
  const meshIds = new Map(parts.map(p => [p.mesh, p.index]));
  // SIMS supplies the targets directly, including custom cloth types which may
  // not be classified as a hand-operated long-hair or ribbon control.
  const measuredParts = parts.map(p => ({...p, profile: "long"}));
  const curves = draperyResponse(down, load, (h, mesh) => vertices(h, meshIds.get(mesh)), axis, measuredParts, () => {}, true);
  return {
    sha256: crypto.createHash("sha256").update(bytes).digest("hex"),
    runtime_sha256: crypto.createHash("sha256").update(wasm).digest("hex"),
    canvas, size, shots, parts, sampled, nativeMs, curves,
  };
}
sample(...process.argv.slice(2)).then(result => console.log(JSON.stringify(result))).catch(error => {
  console.error(error); process.exitCode = 1;
});
