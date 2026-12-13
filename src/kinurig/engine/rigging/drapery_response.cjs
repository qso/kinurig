// A matched, idle-free pair isolates motion remaining after a short vertical body impulse.
module.exports = function measureDrapery(rt, load, vertices, axis, parts, progress = () => {}, recordCurve = false) {
  const movable = parts.filter(part => ["long", "rear", "ribbon", "fringe", "lock", "scalp"].includes(part.profile));
  if (axis < 0 || !movable.length) return [];
  const moved = load(), still = load();
  try {
    for (let frame = 0; frame < 100; frame++) {
      rt.p2l_update(moved, 1 / 60);
      rt.p2l_update(still, 1 / 60);
      if ((frame + 1) % 30 === 0) progress();
    }
    const read = (handle, part) => part.members
      ? part.members.flatMap(id => Array.from(vertices(handle, id)))
      : vertices(handle, part.mesh);
    const samples = [];
    for (const part of movable) {
      const neutral = read(still, part);
      const order = Array.from({length: neutral.length / 2}, (_, i) => i)
        .sort((a, b) => neutral[2*a+1] - neutral[2*b+1]);
      if (order.length < 3) continue;
      const count = Math.max(1, Math.round(order.length / 5));
      const middle = Math.floor((order.length - count) / 2);
      samples.push({
        part, bands: [order.slice(0, count), order.slice(middle, middle + count), order.slice(-count)],
        maxima: [0, 0, 0], frames: [0, 0, 0], last: [0, 0, 0], curve: [],
      });
    }
    const pulse = 16;
    for (let frame = 0; frame < pulse + 90; frame++) {
      const value = frame < pulse ? 10 * Math.sin(Math.PI * (frame + 1) / pulse) ** 2 : 0;
      rt.p2l_set_parameter_override(moved, axis, value, 1);
      rt.p2l_set_parameter_override(still, axis, 0, 1);
      rt.p2l_update(moved, 1 / 60);
      rt.p2l_update(still, 1 / 60);
      if ((frame + 1) % 30 === 0) progress();
      if (frame < pulse) continue;
      for (const entry of samples) {
        const a = read(moved, entry.part), b = read(still, entry.part);
        entry.bands.forEach((indices, band) => {
          const distance = indices.reduce((sum, i) =>
            sum + Math.hypot(a[2*i] - b[2*i], a[2*i+1] - b[2*i+1]), 0) / indices.length;
          entry.last[band] = distance;
          if (distance > entry.maxima[band]) {
            entry.maxima[band] = distance;
            entry.frames[band] = frame - pulse;
          }
        });
        if (recordCurve) entry.curve.push(entry.last.map(value => Math.round(value * 100) / 100));
      }
    }
    return samples.map(({part, maxima, frames, last, curve}) => ({
      layer: part.layer, mesh: part.mesh, profile: part.profile,
      ...(part.members ? {members:part.members} : {}),
      peak_displacement_px: {root: maxima[0], middle: maxima[1], tip: maxima[2]},
      peak_frame_after_release: {root: frames[0], middle: frames[1], tip: frames[2]},
      final_displacement_px: {root: last[0], middle: last[1], tip: last[2]},
      ...(recordCurve ? {recovery_curve_px: curve} : {}),
    }));
  } finally {
    rt.p2l_rig_free(still);
    rt.p2l_rig_free(moved);
  }
};
