// Locate the actual fastener on the exported triangles. One cuff may have
// cloth above AND below its pin. The top edge is then a moving perimeter.
function fastener(rt, rig, index, rest, [x, y]) {
  const count = rt.p2l_alloc(4);
  const pointer = rt.p2l_mesh_indices(rig, index, count);
  const tri = new Uint32Array(rt.memory.buffer, pointer, new Uint32Array(rt.memory.buffer, count, 1)[0]).slice();
  rt.p2l_dealloc(count, 4);
  for (let n = 0; n + 2 < tri.length; n += 3) {
    const a = tri[n]*2, b = tri[n+1]*2, c = tri[n+2]*2;
    const u = rest[b]-rest[a], v = rest[b+1]-rest[a+1];
    const w = rest[c]-rest[a], h = rest[c+1]-rest[a+1];
    const det = u*h-v*w;
    if (Math.abs(det)<1e-6) continue;
    const s = ((x-rest[a])*h-(y-rest[a+1])*w)/det;
    const t = ((y-rest[a+1])*u-(x-rest[a])*v)/det;
    if (Math.min(s,t,1-s-t)<-1e-5) continue;
    return moved => {
      const delta = i => (moved[i]-rest[i])*(1-s-t)+(moved[b+i-a]-rest[b+i-a])*s+(moved[c+i-a]-rest[c+i-a])*t;
      return delta(a)**2+delta(a+1)**2;
    };
  }
  return null;
}

// Measure whether a hand control changes its own mesh and leaves neighbours in place.
module.exports = function measureIsolation(rt, rig, meshIds, parameterIds, controls, progress = () => {}) {
  if (!controls?.length) return {status: "not_applicable", count: 0};
  const settle = frames => {
    for (let i = 0; i < frames; i++) rt.p2l_update(rig, 1 / 60);
    progress();
  };
  const vertices = index => new Float32Array(rt.memory.buffer, rt.p2l_mesh_vertices(rig, index),
                                             rt.p2l_mesh_vertex_count(rig, index) * 2);
  rt.p2l_set_advanced(rig, 0);
  rt.p2l_behaviors(rig, 0);
  // The baked pendulums may still be settling after load, even with auto behaviors disabled.
  settle(250);
  const neutral = meshIds.map((_, i) => vertices(i).slice());
  const samples = [];
  for (const {parameter, mesh, layer, dependent_meshes = [], clasp} of controls) {
    const shadows = new Set(dependent_meshes.filter(id => {
      if (typeof id !== "string") return false;
      const token = id.split(":").at(-1);
      if (id === "shadow:" + mesh) return true;
      if (!/^modifier:[^:]+:(?:[a-f\d]{2})+$/i.test(id)) return false;
      // The receiver's clipped paint pass is allowed to follow its own
      // vertices. Never exclude another cloth panel or the caster itself.
      const owner = Buffer.from(token,"hex").toString("utf8");
      return owner === "cast:" + mesh || owner === "merged:" + mesh;
    }));
    const axis = parameterIds.indexOf(parameter), target = meshIds.indexOf(mesh);
    if (axis < 0 || target < 0) {
      samples.push({layer, parameter, mesh, pass: false, reason: "导出包缺少目标网格或参数"});
      continue;
    }
    const measurePin = clasp?.pivot_px && fastener(rt, rig, target, neutral[target], clasp.pivot_px);
    if (clasp?.pivot_px && !measurePin) {
      samples.push({layer, parameter, mesh, pass:false, reason:"袖扣落在网格外", pivot_px:clasp.pivot_px});
      continue;
    }
    let fixedBandEnd = -Infinity, clothSpan = 0;
    if (clasp) {
      const rest = neutral[target];
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (let n = 0; n < rest.length; n += 2) {
        minX = Math.min(minX, rest[n]); maxX = Math.max(maxX, rest[n]);
        minY = Math.min(minY, rest[n + 1]); maxY = Math.max(maxY, rest[n + 1]);
      }
      if (!measurePin) fixedBandEnd = minY + (maxY - minY) * clasp.pinned_top_fraction;
      clothSpan = Math.hypot(maxX - minX, maxY - minY);
    }
    const endpoints = [];
    for (const value of [-1, 1]) {
      rt.p2l_set_parameter(rig, axis, value);
      settle(90);
      let targetTravel = 0, neighborTravel = 0, neighbor = null, rootMaxSq = 0;
      const shadowTravel = {};
      meshIds.forEach((id, i) => {
        const v = vertices(i), ref = neutral[i];
        let maxSq = 0;
        for (let n = 0; n < v.length; n += 2) {
          const dx = v[n] - ref[n], dy = v[n + 1] - ref[n + 1];
          const distSq = dx * dx + dy * dy;
          maxSq = Math.max(maxSq, distSq);
          if (i === target && ref[n + 1] <= fixedBandEnd) rootMaxSq = Math.max(rootMaxSq, distSq);
        }
        const travel = Math.sqrt(maxSq);
        if (i === target) {
          targetTravel = travel;
          if (measurePin) rootMaxSq = measurePin(v);
        }
        else if (shadows.has(id)) shadowTravel[id] = travel;
        else if (travel > neighborTravel) { neighborTravel = travel; neighbor = id; }
      });
      endpoints.push({value, target_px: targetTravel, other_max_px: neighborTravel, other_mesh: neighbor,
        caster_shadow_px:shadowTravel, ...(clasp ? {clasp_max_px: Math.sqrt(rootMaxSq),
          excursion_fraction: targetTravel / clothSpan} : {})});
    }
    samples.push({parameter, mesh, layer, endpoints, pass: endpoints.every(e => e.target_px > 0.20 &&
      e.other_max_px <= 0.01 && (!clasp || (e.clasp_max_px <= 0.5 &&
        e.excursion_fraction <= clasp.max_excursion_fraction)))});
    rt.p2l_set_parameter(rig, axis, 0);
    settle(90);
  }
  return {
    status: samples.every(s => s.pass) ? "pass" : "review", count: samples.length,
    method: "Single native parameter at -1 and +1, neutral fixed body and both eyes open, advanced physics and behaviors off, maximum Euclidean vertex travel in model pixels.",
    min_target_px: 0.20, max_neighbor_px: 0.01, samples
  };
};
