// Read the public Web runtime's evaluated vertices. The stored artifact contains
// only the compiled neutral topology of the user's own character, no SDK or runtime code.
const fs = require("node:fs"),
  path = require("node:path");
(async () => {
  const dir = process.argv[2],
    read = (name) => fs.readFileSync(path.join(dir, name));
  const { instance } = await WebAssembly.instantiate(read("p2l_runtime.wasm"));
  const rt = instance.exports,
    bytes = read("character.p2lrt"),
    data = rt.p2l_alloc(bytes.length),
    scratch = rt.p2l_alloc(512);
  const mem = () => new Uint8Array(rt.memory.buffer),
    str = (p) =>
      new TextDecoder().decode(mem().subarray(p, mem().indexOf(0, p)));
  mem().set(bytes, data);
  const rig = rt.p2l_rig_load(data, bytes.length, scratch, 512);
  if (!rig) throw Error("Cannot read model");
  rt.p2l_behaviors(rig, 0);
  rt.p2l_set_advanced(rig, 0);
  for (let step = 0; step < 5; step++) rt.p2l_update(rig, 1 / 60);
  const records = Array.from({ length: rt.p2l_mesh_count(rig) }, (_, i) => {
    const at = rt.p2l_mesh_indices(rig, i, scratch),
      count = new Uint32Array(rt.memory.buffer, scratch, 1)[0];
    const indices = Array.from(new Uint32Array(rt.memory.buffer, at, count));
    const xy = Array.from(
      new Float32Array(
        rt.memory.buffer,
        rt.p2l_mesh_vertices(rig, i),
        2 * rt.p2l_mesh_vertex_count(rig, i),
      ),
      (v) => Math.round(v * 100) / 100,
    );
    return {
      id: str(rt.p2l_mesh_id(rig, i)),
      name: str(rt.p2l_mesh_name(rig, i)),
      indices,
      xy,
    };
  });
  process.stdout.write(JSON.stringify(records));
})().catch(() => {
  process.exitCode = 1;
});
