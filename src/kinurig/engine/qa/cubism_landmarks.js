async ({mocPath, surfaces, yaw, allowPartial = false}) => {
  // A second native instance keeps physics, expressions and the live camera out of the measurement.
  const response = await fetch(mocPath);
  if (!response.ok) throw new Error("无法读取测量用 MOC");
  const moc = CubismStudioSDK.CubismMoc.create(await response.arrayBuffer(), true);
  if (!moc) throw new Error("Cubism Core 无法载入测量用 MOC");
  const model = moc.createModel();
  const unavailable = reason => ({status: "not_measured", reason});
  try {
    const eyes = surfaces?.orbital_paint;
    if (!Array.isArray(eyes) || eyes.length !== 2) return unavailable("需要标注两侧眼窝的网格");
    let ids = [...eyes, surfaces.nose, surfaces.mouth];
    if (!ids.every(id => typeof id === "string" && id.length) || new Set(ids).size !== 4)
      return unavailable("眼窝、鼻部和嘴部需要四个不同的网格");
    const drawables = new Map(), parameters = new Map();
    for (let i = 0; i < model.getDrawableCount(); i++) drawables.set(model.getDrawableId(i).getString().s, i);
    for (let i = 0; i < model.getParameterCount(); i++) parameters.set(model.getParameterId(i).getString().s, i);
    const missing = ids.filter(id => !drawables.has(id));
    if (missing.length && (!allowPartial || eyes.some(id => missing.includes(id))))
      return { ...unavailable("无法取得标注的五官网格"), missing };
    // Some flat portraits have no separate nose or closed-lip stroke. Never
    // substitute the face origin or a zero parallax for absent paint.
    ids = ids.filter(id => drawables.has(id));
    const axis = parameters.get("ParamAngleX");
    if (axis === undefined || model.getParameterMinimumValue(axis) > -yaw || model.getParameterMaximumValue(axis) < yaw)
      return unavailable("模型的转头范围没有覆盖所选角度");
    for (const [id, value] of Object.entries({ParamEyeLOpen: 1, ParamEyeROpen: 1, ParamEyeBallX: 0,
      ParamEyeBallY: 0, ParamMouthOpenY: 0, ParamAngleY: 0, ParamAngleZ: 0})) {
      if (parameters.has(id)) model.setParameterValueByIndex(parameters.get(id), value);
    }
    function bounds(id) {
      const index = drawables.get(id), vertices = model.getDrawableVertexPositions(index);
      if (!vertices.length || model.getDrawableOpacity(index) < .035 || !model.getDrawableDynamicFlagIsVisible(index)) return null;
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < vertices.length; i += 2) {
        lo = Math.min(lo, vertices[i]);
        hi = Math.max(hi, vertices[i]);
      }
      return hi > lo ? {x: (hi + lo) / 2, width: hi - lo} : null;
    }
    const frames = {};
    for (const angle of [0, -yaw, yaw]) {
      model.setParameterValueByIndex(axis, angle);
      model.update();
      const frame = Object.fromEntries(ids.map(id => [id, bounds(id)]));
      if (ids.some(id => !frame[id])) return unavailable("取样角度中有指定网格不可见或宽度为零");
      frames[angle] = frame;
    }
    const rest = frames[0];
    const [left, right] = [...eyes].sort((a, b) => rest[a].x - rest[b].x);
    const spacing = rest[right].x - rest[left].x;
    if (!(spacing > 0)) return unavailable("正脸的两个眼窝中心重合");
    const midpoint = frame => (frame[left].x + frame[right].x) / 2;
    const states = {};
    for (const angle of [-yaw, 0, yaw]) {
      const frame = frames[angle];
      const [far, near] = angle <= 0 ? [left, right] : [right, left];
      const shift = id => (angle < 0 ? -1 : 1) *
        ((frame[id].x - midpoint(frame)) - (rest[id].x - midpoint(rest))) / spacing;
      states[angle] = {
        far_near_width_relative_to_rest: (frame[far].width / frame[near].width) / (rest[far].width / rest[near].width),
        ...(frame[surfaces.nose] && {nose_delta_relative_to_orbits_in_neutral_eye_spacings: shift(surfaces.nose)}),
        ...(frame[surfaces.mouth] && {lip_delta_relative_to_orbits_in_neutral_eye_spacings: shift(surfaces.mouth)}),
      };
    }
    // Keep the yaw-only result for old reports. Return native coordinates
    // transiently so comparisons and the fitter use the same eye-line frame.
    const pitchAxis = parameters.get("ParamAngleY");
    const pitch = pitchAxis === undefined ? 0 : Math.max(0, Math.min(25,
      -model.getParameterMinimumValue(pitchAxis), model.getParameterMaximumValue(pitchAxis)));
    const grid = {poses: [], xy: Object.fromEntries(ids.map(id => [id, []]))};
    for (const x of [0, -yaw, yaw]) {
      for (const y of (pitch ? [0, -pitch, pitch] : [0])) {
        model.setParameterValueByIndex(axis, x);
        if (pitchAxis !== undefined) model.setParameterValueByIndex(pitchAxis, y);
        model.update();
        if (ids.some(id => !bounds(id))) {
          grid.unavailable = "组合角度中标注绘面不可见";
          continue;
        }
        grid.poses.push({ParamAngleX: x, ParamAngleY: y});
        for (const id of ids) {
          const coords = model.getDrawableVertexPositions(drawables.get(id));
          grid.xy[id].push(Array.from(coords, p => p * model.getPixelsPerUnit()));
        }
      }
    }
    const reference_surfaces = {orbital_paint: [left, right]};
    for (const role of ["nose", "mouth"]) if (rest[surfaces[role]]) reference_surfaces[role] = surfaces[role];
    return {status: missing.length ? "partial" : "measured", missing, reference_surfaces, states, pitch, grid};
  } finally {
    moc.deleteModel(model);
    moc.release();
  }
}
