// Find an ankle response that preserves both shoe geometry and the original kick travel.
const fs = require('node:fs');
const path = require('node:path');
const observeGeometry = require('./mesh_strain.cjs');

async function sample(folder, anatomy, tryGains) {
  const footwear = anatomy.feet || anatomy;
  const legMeshes = anatomy.legs || {};
  const bytes = fs.readFileSync(path.join(folder, 'character.p2lrt'));
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(path.join(folder, 'p2l_runtime.wasm')));
  const rt = instance.exports;
  const address = rt.p2l_alloc(bytes.length),
    error = rt.p2l_alloc(512);
  new Uint8Array(rt.memory.buffer).set(bytes, address);
  function string(pointer) {
    const memory = new Uint8Array(rt.memory.buffer);
    return new TextDecoder().decode(memory.subarray(pointer, memory.indexOf(0, pointer)));
  }
  function fresh() {
    const rig = rt.p2l_rig_load(address, bytes.length, error, 512);
    if (!rig) throw Error(string(error));
    rt.p2l_behaviors(rig, 0);
    rt.p2l_set_advanced(rig, rt.p2l_advanced_available(rig));
    for (let i = 0; i < 100; i++) rt.p2l_update(rig, 1 / 60);
    return rig;
  }
  const rig = fresh();
  const ids = (count, get) => Array.from({ length: rt[count](rig) }, (_, i) => string(rt[get](rig, i)));
  const meshes = ids('p2l_mesh_count', 'p2l_mesh_id');
  const parameters = ids('p2l_parameter_count', 'p2l_parameter_id');
  const clip = ids('p2l_clip_count', 'p2l_clip_name').indexOf('LegKick');
  const sides = Object.entries(footwear).filter(
    ([axis, parts]) => parameters.includes(axis) && parts.some((p) => meshes.includes(p))
  );
  if (clip < 0 || !sides.length) return { status: 'not_applicable' };
  const drivenMeshes = (axis, list) =>
    [...new Set([...list, ...(legMeshes[axis] || [])])].filter((id) => meshes.includes(id));
  const selected = new Set(sides.flatMap(([axis, list]) => drivenMeshes(axis, list)));
  const vertices = (pose, id) => {
    const index = meshes.indexOf(id);
    const start = rt.p2l_mesh_vertices(pose, index);
    return Float32Array.from(
      new Float32Array(rt.memory.buffer, start, 2 * rt.p2l_mesh_vertex_count(pose, index))
    );
  };
  const rest = Object.fromEntries(
    [...selected].filter((id) => meshes.includes(id)).map((id) => [id, vertices(rig, id)])
  );
  const meta = rt.p2l_alloc(20);
  rt.p2l_clip_info(rig, clip, meta, meta + 4, meta + 8, meta + 12, meta + 16);
  const frames = Math.ceil((new DataView(rt.memory.buffer).getFloat32(meta, true) + 0.25) * 60);
  const angles = [];
  const controls = sides
    .flatMap(([axis]) => [axis, 'ParamLeg' + axis.slice(-1) + 'A', 'ParamLeg' + axis.slice(-1) + 'B'])
    .filter((axis) => parameters.includes(axis));
  const slot = Object.fromEntries(controls.map((axis) => [axis, parameters.indexOf(axis)]));
  rt.p2l_play(rig, clip);
  for (let f = 0; f < frames; f++) {
    rt.p2l_update(rig, 1 / 60);
    const values = new Float32Array(rt.memory.buffer, rt.p2l_parameter_current(rig), parameters.length);
    angles.push(Object.fromEntries(controls.map((axis) => [axis, values[slot[axis]]])));
  }
  function trial(gains) {
    const pose = fresh();
    const geometry = observeGeometry(rt, pose, meshes, vertices, {}, selected);
    const travel = Object.fromEntries([...selected].map((id) => [id, 0]));
    rt.p2l_play(pose, clip);
    for (let f = 0; f < frames; f++) {
      for (const [axis, gain] of Object.entries(gains))
        rt.p2l_set_parameter_override(pose, slot[axis], angles[f][axis] * gain, 1);
      rt.p2l_update(pose, 1 / 60);
      geometry.sample('LegKick', pose, (f + 1) / 60);
      for (const [id, base] of Object.entries(rest)) {
        const moved = vertices(pose, id);
        for (let j = 0; j < base.length; j += 2)
          travel[id] = Math.max(travel[id], Math.hypot(moved[j] - base[j], moved[j + 1] - base[j + 1]));
      }
    }
    rt.p2l_rig_free(pose);
    const shape = geometry.result().LegKick;
    return Object.fromEntries(
      Object.entries(shape).map(([id, metrics]) => [id, { ...metrics, travel_px: travel[id] }])
    );
  }
  const before = trial({});
  const failed = sides.filter(([axis, list]) =>
    drivenMeshes(axis, list).some((id) => before[id]?.max_edge_ratio > 1.65)
  );
  const gains = {};
  const strategy = {};
  function accepts(axis, feet, result) {
    return (
      drivenMeshes(axis, feet).every((id) => result[id] && result[id].max_edge_ratio <= 1.58) &&
      feet.every(
        (id) =>
          result[id] &&
          result[id].travel_px >= before[id].travel_px * 0.8 &&
          result[id].travel_px <= Math.max(before[id].travel_px * 1.3, before[id].travel_px + 2)
      )
    );
  }
  if (tryGains && failed.length) {
    for (const gain of [0.8, 0.7, 0.6, 0.55, 0.4, 0.25, 0]) {
      const pending = failed.filter(([axis]) => !(axis in gains));
      if (!pending.length) break;
      const change = Object.fromEntries(pending.map(([axis]) => [axis, gain]));
      const results = trial({ ...gains, ...change });
      for (const [axis, list] of pending) {
        if (accepts(axis, list, results)) {
          gains[axis] = gain;
          strategy[axis] = 'ankle';
        }
      }
    }
    // Some frontal boot meshes fold under the sampled shin rotation even when the
    // ankle is neutral. Test a progressively more hip-led dance extension on that
    // side only and keep the deepest knee bend whose whole leg remains intact.
    for (const [axis, list] of failed) {
      if (axis in gains) continue;
      const hip = 'ParamLeg' + axis.slice(-1) + 'A',
        knee = 'ParamLeg' + axis.slice(-1) + 'B';
      if (!(hip in slot) || !(knee in slot)) continue;
      const peak = (id) => Math.max(...angles.map((frame) => Math.abs(frame[id])));
      const original = [peak(hip), peak(knee), peak(axis)];
      if (original.some((value) => value < 0.1)) continue;
      for (const targets of [
        [17, 18, 11],
        [20, 12, 10],
        [23, 8, 10],
        [26, 5, 9],
        [26, 2, 9],
        [24, 1, 8],
        [29, 0, 7]
      ]) {
        const trialGains = Object.fromEntries(
          [hip, knee, axis].map((id, i) => [id, targets[i] / original[i]])
        );
        if (accepts(axis, list, trial({ ...gains, ...trialGains }))) {
          Object.assign(gains, trialGains);
          strategy[axis] = 'hip_led_extension';
          break;
        }
      }
    }
  }
  return {
    status: failed.length ? 'review' : 'pass',
    before,
    gains,
    strategy,
    measured_frames: frames,
    fps: 60
  };
}

sample(process.argv[2], JSON.parse(fs.readFileSync(0, 'utf8')), process.argv[3] === 'fit')
  .then((result) =>
    process.stdout.write(JSON.stringify(result, (_key, v) => (typeof v === 'number' ? +v.toFixed(5) : v)))
  )
  .catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
