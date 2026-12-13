async () => {
  const catalog = await (await fetch("cubism-view.json")).json();
  const bytes = await (await fetch(catalog.moc)).arrayBuffer();
  const moc = CubismStudioSDK.CubismMoc.create(bytes, true),
    model = moc.createModel();
  // A second instance holds time and physics constant while testing authored geometry.
  const indices = new Map();
  for (let i = 0; i < model.getParameterCount(); i++) indices.set(model.getParameterId(i).getString().s, i);
  model.update();
  const visible = [];
  const reference = new Map();
  for (let i = 0; i < model.getDrawableCount(); i++) {
    if (model.getDrawableOpacity(i) < 0.02 || !model.getDrawableDynamicFlagIsVisible(i)) continue;
    visible.push(i);
    reference.set(i, Float32Array.from(model.getDrawableVertexPositions(i)));
  }
  const samples = {};
  for (const id of ["ParamAngleX", "ParamAngleY", "ParamMouthOpenY", "ParamEyeBallX"]) {
    const index = indices.get(id);
    if (index === undefined) continue;
    const home = model.getParameterDefaultValue(index),
      max = model.getParameterMaximumValue(index);
    const edge = max === home ? model.getParameterMinimumValue(index) : max;
    model.setParameterValueByIndex(index, home + (edge - home) * 0.8);
    model.update();
    let maxShift = 0,
      changed = 0;
    for (const i of visible) {
      const from = reference.get(i),
        to = model.getDrawableVertexPositions(i);
      let dist = 0;
      for (let j = 0; j < from.length; j += 2)
        dist = Math.max(dist, Math.hypot(to[j] - from[j], to[j + 1] - from[j + 1]));
      maxShift = Math.max(maxShift, dist);
      if (dist > 1e-6) changed++;
    }
    samples[id] = {
      value: model.getParameterValueByIndex(index),
      changed_meshes: changed,
      max_shift_model_units: maxShift,
    };
    model.setParameterValueByIndex(index, home);
    model.update();
  }
  const result = {
    drawables: model.getDrawableCount(),
    visible_drawables: visible.length,
    parameters: indices.size,
    samples,
    textures: catalog.textures.length,
    physics: catalog.physicsGroups || 0,
    expressions: catalog.expressions.length,
    motions: catalog.clips.length,
  };
  moc.deleteModel(model);
  CubismStudioSDK.CubismMoc.delete(moc);
  return result;
};
