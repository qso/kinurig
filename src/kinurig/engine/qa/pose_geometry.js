async ({ pack, native, pinFraction }) => {
  let ids, vertices, opacity, setValue, getValue, parameterIds, evaluate, player, beginMotion, advanceMotion;
  let dispose = () => {};
  if (native) {
    const response = await fetch('/qa-character.moc3');
    const data = await response.arrayBuffer(), sdk = window.CubismStudioSDK;
    sdk.CubismFramework.startUp();
    sdk.CubismFramework.initialize(Math.max(64 * 1024 * 1024, Math.ceil(data.byteLength * 4 / 65536) * 65536));
    const moc = sdk.CubismMoc.create(data, true), model = moc.createModel();
    ids = Array.from({length: model.getDrawableCount()}, (_, i) => model.getDrawableId(i).getString().s);
    const params = Array.from({length: model.getParameterCount()}, (_, i) => model.getParameterId(i).getString().s);
    parameterIds = params;
    getValue = name => model.getParameterValueByIndex(params.indexOf(name));
    vertices = i => model.getDrawableVertexPositions(i);
    opacity = i => model.getDrawableOpacity(i);
    setValue = (name, value) => {
      const index = params.indexOf(name);
      if (index < 0) throw Error('Missing MOC3 channel ' + name);
      model.setParameterValueByIndex(index, value);
    };
    evaluate = () => model.update();
    const motionBytes = await (await fetch('/qa-flourish.motion3.json')).arrayBuffer();
    const motion = sdk.CubismMotion.create(motionBytes, motionBytes.byteLength);
    motion.setEffectIds(new sdk.csmVector(), new sdk.csmVector());
    const manager = new sdk.CubismMotionManager();
    beginMotion = () => { model.saveParameters(); manager.startMotionPriority(motion, false, 3); };
    advanceMotion = () => { model.loadParameters(); manager.updateMotion(model, 1 / 60); model.update(); };
    dispose = () => { manager.release(); motion.release(); moc.deleteModel(model); moc.release(); };
  } else {
    player = window.posePackPlayer();
    player.play(null);
    player.expression(null);
    player.rt.p2l_behaviors(player.rig, 0);
    player.setAdvanced(0);
    for (const param of player.parameterRanges()) player.setParameter(param.id, param.default);
    ids = player.meshIds;
    parameterIds = player.parameters;
    getValue = name => player.parameterValues()[parameterIds.indexOf(name)];
    vertices = i => player.meshVertices(i);
    opacity = i => player.rt.p2l_mesh_opacity(player.rig, i);
    setValue = (name, value) => {
      if (!player.parameters.includes(name)) throw Error('Missing P2L channel ' + name);
      player.setParameter(name, value);
    };
    evaluate = () => player.rt.p2l_evaluate(player.rig);
    beginMotion = () => player.play(pack.motion);
    advanceMotion = () => player.update(1 / 60);
  }
  const names = {rest: pack.neutral_meshes, arm: [pack.arm_mesh, ...(pack.foreground_arm_meshes || [])],
    hand: [pack.hand_mesh], fan: pack.blade_meshes};
  const groups = {};
  for (const [role, meshes] of Object.entries(names)) {
    groups[role] = meshes.map(name => ids.indexOf(name));
    if (groups[role].includes(-1)) throw Error('Missing exported drawable for ' + role);
  }
  function fanHullArea() {
    const points = [];
    for (const index of groups.fan) {
      const xy = vertices(index);
      for (let n = 0; n < xy.length; n += 2) points.push([xy[n], xy[n + 1]]);
    }
    points.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cross = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    function halfHull(list) {
      const outer = [];
      for (const point of list) {
        while (outer.length >= 2 && cross(outer.at(-2), outer.at(-1), point) <= 0) outer.pop();
        outer.push(point);
      }
      outer.pop();
      return outer;
    }
    const hull = [...halfHull(points), ...halfHull(points.reverse())];
    let twiceArea = 0;
    for (const [i, a] of hull.entries()) {
      const b = hull[(i + 1) % hull.length];
      twiceArea += a[0] * b[1] - b[0] * a[1];
    }
    return Math.abs(twiceArea * 0.5);
  }
  function measure(includeHull = true) {
    const state = includeHull ? {fan_hull: fanHullArea()} : {};
    for (const [role, indices] of Object.entries(groups)) {
      const values = indices.map(opacity);
      state[role] = [Math.min(...values), Math.max(...values)];
    }
    return state;
  }
  function sample(pose, opening, includeHull = true) {
    setValue(pack.pose, pose);
    setValue(pack.opening, opening);
    evaluate();
    return measure(includeHull);
  }
  // Estimate how far each ArtMesh carries the brass pin. A tapered pleat seldom has
  // a vertex exactly at the hinge, so interpolate its displacement by least squares.
  function affinePinOffset(rest, folded, pin) {
    const count = rest.length / 2;
    let centerX = 0, centerY = 0, moveX = 0, moveY = 0;
    for (let j = 0; j < rest.length; j += 2) {
      centerX += rest[j] / count;
      centerY += rest[j + 1] / count;
      moveX += (folded[j] - rest[j]) / count;
      moveY += (folded[j + 1] - rest[j + 1]) / count;
    }
    let xx = 0, xy = 0, yy = 0, ux = 0, uy = 0, vx = 0, vy = 0;
    for (let j = 0; j < rest.length; j += 2) {
      const x = rest[j] - centerX, y = rest[j + 1] - centerY;
      const u = folded[j] - rest[j] - moveX, v = folded[j + 1] - rest[j + 1] - moveY;
      xx += x * x;
      xy += x * y;
      yy += y * y;
      ux += u * x;
      uy += u * y;
      vx += v * x;
      vy += v * y;
    }
    const determinant = xx * yy - xy * xy;
    if (determinant <= 0) return [Infinity, Infinity];
    const relX = pin[0] - centerX, relY = pin[1] - centerY;
    const a = (relX * yy - relY * xy) / determinant;
    const b = (relY * xx - relX * xy) / determinant;
    return [moveX + ux * a + uy * b, moveY + vx * a + vy * b];
  }
  function localPinOffset(rest, now, pin) {
    const nearest = Array.from({length: rest.length / 2}, (_, i) => i * 2)
      .sort((a,b) => Math.hypot(rest[a]-pin[0],rest[a+1]-pin[1])-Math.hypot(rest[b]-pin[0],rest[b+1]-pin[1]))
      .slice(0, 9);
    const support = points => nearest.flatMap(i => [points[i], points[i+1]]);
    return affinePinOffset(support(rest), support(now), pin);
  }
  const posed = state => state.rest[1] < 0.02 && Math.min(state.arm[0], state.hand[0], state.fan[0]) > 0.94;
  const atRest = state => state.rest[0] > 0.94 && Math.max(state.arm[1], state.hand[1], state.fan[1]) < 0.02;
  try {
    const gleam = pack.glint_parameter, gleams = (pack.glint_meshes || []).map(id => ids.indexOf(id));
    if (gleams.includes(-1)) throw Error('Missing animated gilt in the exported model');
    if (gleams.length) setValue(gleam, 0);
    const neutral = sample(0, 1), folded = sample(1, 0), middle = sample(1, 0.5);
    const opened = sample(1, 1), returned = sample(0, 1);
    const closedArea = folded.fan_hull / opened.fan_hull;
    const halfArea = middle.fan_hull / opened.fan_hull;
    const checks = {
      rest_and_release: atRest(neutral) && atRest(returned),
      posed_layers_exclusive: posed(opened) && posed(folded),
      articulated_fold: closedArea > 0 && closedArea < 0.6 && halfArea > closedArea + 0.09 && halfArea < 0.97,
    };
    const switchSamples = Array.from({length: 201}, (_, i) => sample(i / 200, 1, false));
    const overlap = Math.max(...switchSamples.map(state => Math.min(state.rest[1], state.arm[1])));
    checks.no_double_arm_through_switch = overlap < 0.02;
    const evidence = {neutral, folded, middle, opened, returned, blade_count: groups.fan.length,
      folded_area_fraction: closedArea, half_area_fraction: halfArea,
      max_simultaneous_arm_opacity: overlap, checks};
    if (gleams.length) {
      function optics(pose, open, phase) {
        setValue(gleam, phase);
        sample(pose, open, false);
        return gleams.map(opacity);
      }
      const staticPoses = [optics(1, 1, 0), optics(1, 1, 1), optics(0, 1, 0.5), optics(1, 0.5, 0.5),
        optics(0.25, 0, 0), optics(0.5, 0, 0), optics(0.7, 0.1, 0.5)];
      const peaks = gleams.map((_, i) => optics(1, 1, (i + 1) / (gleams.length + 1)));
      evidence.gilt = {peaks, maximum_in_static_or_folded: Math.max(...staticPoses.flat())};
      checks.gilt_sweeps_each_rib_and_stays_dark_in_static_poses =
        evidence.gilt.maximum_in_static_or_folded < 0.035 && peaks.every(
          (levels, i) => levels[i] > 0.93 && levels.every((n, j) => i === j || n < 0.055));
      setValue(gleam, 0);
    }
    if (pack.hinge) {
      sample(1, 1);
      const openShapes = groups.fan.map(index => Array.from(vertices(index)));
      const extent = {left: Infinity, bottom: Infinity, right: -Infinity, top: -Infinity};
      for (const xy of openShapes) {
        for (let j = 0; j < xy.length; j += 2) {
          extent.left = Math.min(extent.left, xy[j]);
          extent.right = Math.max(extent.right, xy[j]);
          extent.bottom = Math.min(extent.bottom, xy[j + 1]);
          extent.top = Math.max(extent.top, xy[j + 1]);
        }
      }
      const width = extent.right - extent.left, height = extent.top - extent.bottom;
      const pin = native
        ? [extent.left + width * pinFraction[0], extent.bottom + height * (1 - pinFraction[1])]
        : pack.hinge;
      if (!native) evidence.pin_fraction = [(pin[0] - extent.left) / width, (pin[1] - extent.bottom) / height];
      sample(1, 0);
      const travel = groups.fan.map((index, i) => Math.hypot(...affinePinOffset(openShapes[i], vertices(index), pin)));
      const maximum = Math.max(...travel);
      if (!native) evidence.hinge_max_travel_px = maximum;
      evidence.hinge_travel_fraction = maximum / Math.max(width, height);
      checks.pivot_stays_in_grip = evidence.hinge_travel_fraction < 0.0175;
      sample(1, 1);
      const handRest = Array.from(vertices(groups.hand[0])), sweeps = [];
      const previous = {};
      for (const commands of [
        {ParamAngleX:-25,ParamBodyAngleX:-8,ParamBodyAngleZ:-6},
        {ParamAngleX:25,ParamBodyAngleX:8,ParamBodyAngleY:5},
        {ParamSkelCrouch:.5,ParamBodyAngleY:4,ParamBodyAngleZ:6}
      ]) {
        const applied = {};
        for (const [axis, value] of Object.entries(commands)) if (parameterIds.includes(axis)) {
          if (!(axis in previous)) previous[axis] = getValue(axis);
          setValue(axis,value);
          applied[axis]=value;
        }
        if (!Object.keys(applied).length) continue;
        evaluate();
        const grip = localPinOffset(handRest, vertices(groups.hand[0]), pin);
        const relative = groups.fan.map((index,i) => {
          const offset = localPinOffset(openShapes[i], vertices(index), pin);
          return Math.hypot(offset[0]-grip[0], offset[1]-grip[1]);
        });
        const peak = Math.max(...relative);
        sweeps.push({pose:applied, max_grip_separation_fraction:peak/Math.max(width,height),
          ...(!native ? {max_grip_separation_px:peak} : {})});
        for (const axis of Object.keys(applied)) setValue(axis, previous[axis]);
      }
      if (sweeps.length) {
        evidence.grip_during_body_motion = sweeps;
        checks.hand_holds_pin_during_body_motion = sweeps.every(v=>v.max_grip_separation_fraction < 0.018);
      }
    }
    if (player)
      checks.declared_performances = player.expressions.includes(pack.expression) && player.clips.includes(pack.motion);
    sample(0, 1);
    beginMotion();
    const frames = {};
    const sequence = [];
    for (let frame = 1; frame <= 210; frame++) {
      advanceMotion();
      if ([20, 77, 183, 210].includes(frame)) frames[frame] = measure();
      if (gleams.length) {
        const lights = gleams.map(opacity), peak = Math.max(...lights), at = lights.indexOf(peak);
        if (peak > 0.65 && sequence.at(-1) !== at) sequence.push(at);
      }
    }
    checks.played_flourish = posed(frames[20]) && posed(frames[77]) && atRest(frames[210]) &&
      frames[77].fan_hull > Math.max(frames[20].fan_hull, frames[183].fan_hull) * 1.4;
    evidence.motion_frames_at_60_fps = frames;
    if (gleams.length) {
      evidence.gilt.playback_order = sequence;
      checks.flourish_plays_gilt_in_order =
        sequence.length === gleams.length && sequence.every((v, i) => v === i);
    }
    if (player) player.play(null);
    return evidence;
  } finally { dispose(); }
};
