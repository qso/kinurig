// Compare posed triangles and edges with their own rest geometry in native canvas pixels.
// Rigid translation and rotation leave these measurements unchanged.
function signedArea(vertices, a, b, c) {
  const abx = vertices[2 * b] - vertices[2 * a];
  const aby = vertices[2 * b + 1] - vertices[2 * a + 1];
  const acx = vertices[2 * c] - vertices[2 * a];
  const acy = vertices[2 * c + 1] - vertices[2 * a + 1];
  return abx * acy - aby * acx;
}

function edgeLength(vertices, a, b) {
  return Math.hypot(vertices[2 * a] - vertices[2 * b], vertices[2 * a + 1] - vertices[2 * b + 1]);
}

module.exports = function observeGeometry(rt, rig, meshIds, vertices, features, only = null) {
  const records = new Map();
  const selected = new Set([
    ...(features.simulations || []).flatMap(body => body.meshes),
    ...(features.skeleton?.bones || []).flatMap(bone => bone.drawables || []),
  ]);
  const count = rt.p2l_alloc(4);
  for (const [index, id] of meshIds.entries()) {
    if (only) {
      if (!only.has(id)) continue;
    } else if (!selected.has(id) && !/^ArtMesh(?:Footwear|Legwear|Handwear|Bottomwear|BackHair|FrontHair)/.test(id)) {
      continue;
    }
    const rest = vertices(rig, id);
    const pointer = rt.p2l_mesh_indices(rig, index, count);
    const size = new Uint32Array(rt.memory.buffer, count, 1)[0];
    const indices = new Uint32Array(rt.memory.buffer, pointer, size);
    const faces = [];
    const edges = new Map();
    let totalArea = 0;
    for (let j = 0; j + 2 < size; j += 3) {
      const a = indices[j], b = indices[j + 1], c = indices[j + 2];
      const area = signedArea(rest, a, b, c);
      if (Math.abs(area) < 4) continue; // Subpixel slivers amplify rounding errors.
      faces.push([a, b, c, area]);
      totalArea += Math.abs(area);
      for (const [v, w] of [[a, b], [b, c], [c, a]]) {
        const key = Math.min(v, w) + ',' + Math.max(v, w);
        if (edges.has(key)) continue;
        const length = edgeLength(rest, v, w);
        if (length > 2) edges.set(key, [v, w, length]);
      }
    }
    if (totalArea) records.set(id, {faces, edges, totalArea});
  }
  rt.p2l_dealloc(count, 4);

  const byClip = {};
  function sample(name, clipRig, seconds) {
    const result = byClip[name] ||= {};
    for (const [id, reference] of records) {
      const posed = vertices(clipRig, id);
      const row = result[id] ||= {
        max_edge_ratio: 1, max_flip_area_fraction: 0,
        min_projected_area_fraction: 1, peak_stretch_seconds: 0,
      };
      let flippedRestArea = 0;
      let projectedArea = 0;
      for (const [a, b, c, restArea] of reference.faces) {
        const area = signedArea(posed, a, b, c);
        projectedArea += Math.abs(area);
        if (Math.sign(area) !== Math.sign(restArea)) flippedRestArea += Math.abs(restArea);
      }
      for (const [a, b, restLength] of reference.edges.values()) {
        const stretch = edgeLength(posed, a, b) / restLength;
        if (stretch > row.max_edge_ratio) {
          row.max_edge_ratio = stretch;
          row.peak_stretch_seconds = seconds;
        }
      }
      row.max_flip_area_fraction = Math.max(row.max_flip_area_fraction, flippedRestArea / reference.totalArea);
      row.min_projected_area_fraction = Math.min(row.min_projected_area_fraction, projectedArea / reference.totalArea);
    }
  }
  return {sample, result: () => byClip};
};
