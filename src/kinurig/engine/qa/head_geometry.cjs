// Rehearse combinations on the exported rig. All distances are in model-canvas pixels.
const fs = require('node:fs');
const path = require('node:path');
const { createHash } = require('node:crypto');
const progress = require('./solver_progress.cjs');

async function measure(folder, angles, hooks = {}) {
  const configPath = path.join(folder, 'wallpaper_config.json');
  const config = fs.existsSync(configPath) ? JSON.parse(fs.readFileSync(configPath)) : {};
  const bytes = fs.readFileSync(path.join(folder, config.modelPath || 'character.p2lrt'));
  const model_sha256 = createHash('sha256').update(bytes).digest('hex');
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(path.join(folder, 'p2l_runtime.wasm')));
  const rt = instance.exports;
  const buffer = rt.p2l_alloc(bytes.length),
    error = rt.p2l_alloc(512);
  new Uint8Array(rt.memory.buffer).set(bytes, buffer);
  const rig = rt.p2l_rig_load(buffer, bytes.length, error, 512);
  function string(ptr) {
    const mem = new Uint8Array(rt.memory.buffer);
    return new TextDecoder().decode(mem.subarray(ptr, mem.indexOf(0, ptr)));
  }
  if (!rig) throw Error(string(error));
  const ids = (count, get) => Array.from({ length: rt[count](rig) }, (_, i) => string(rt[get](rig, i)));
  const meshIds = ids('p2l_mesh_count', 'p2l_mesh_id');
  const meshNames = ids('p2l_mesh_count', 'p2l_mesh_name');
  const params = ids('p2l_parameter_count', 'p2l_parameter_id');
  const index = (id) => meshIds.indexOf(id);
  const meshOf = (reg) => meshIds.filter((id) => reg.test(id));
  const face = meshOf(/^ArtMeshFace\d*$/)[0];
  const neck = meshOf(/^ArtMeshNeck\d*$/)[0];
  const eyes = meshOf(/^ArtMeshEyewhite[LR]\d*$/);
  if (!face || eyes.length < 2)
    return { status: 'not_applicable', model_sha256, reason: 'No bilateral eye whites and face' };
  const details = meshOf(/^ArtMesh(?:Iris|Irides|Eyewhite|Eyelash|Eyebrow|EyeClose|Mouth|Tongue|Tooth|Nose)/);
  const get = (id) => {
    const i = index(id),
      n = rt.p2l_mesh_vertex_count(rig, i),
      ptr = rt.p2l_mesh_vertices(rig, i);
    return Float32Array.from(new Float32Array(rt.memory.buffer, ptr, 2 * n));
  };
  const opacity = (id) => rt.p2l_mesh_opacity(rig, index(id));
  function bounds(v) {
    let l = Infinity,
      t = Infinity,
      r = -Infinity,
      b = -Infinity;
    for (let i = 0; i < v.length; i += 2) {
      l = Math.min(l, v[i]);
      r = Math.max(r, v[i]);
      t = Math.min(t, v[i + 1]);
      b = Math.max(b, v[i + 1]);
    }
    return {
      l,
      t,
      r,
      b,
      width: r - l,
      height: b - t,
      x: (l + r) / 2,
      y: (t + b) / 2,
      diagonal: Math.hypot(r - l, b - t)
    };
  }
  const set = (id, value) => {
    const i = params.indexOf(id);
    if (i >= 0) rt.p2l_set_parameter_override(rig, i, value, 1);
  };
  const pose = (x, y, z, gaze, mouth, aperture) => {
    rt.p2l_clear_parameter_overrides(rig);
    for (const [key, value] of Object.entries({
      ParamAngleX: x,
      ParamAngleY: y,
      ParamAngleZ: z,
      ParamEyeBallX: (gaze * x) / angles[0],
      ParamEyeBallY: (gaze * y) / angles[1],
      ParamMouthOpenY: mouth,
      ParamEyeLOpen: aperture,
      ParamEyeROpen: aperture,
      ParamBodyAngleX: x / 8,
      ParamBodyAngleY: y / 6,
      ParamBodyAngleZ: z / 4,
      ParamBodyLean: y / 10
    }))
      set(key, value);
    for (let f = 0; f < 42; f++) rt.p2l_update(rig, 1 / 60);
    progress();
  };
  rt.p2l_behaviors(rig, 0);
  rt.p2l_set_advanced(rig, rt.p2l_advanced_available(rig));
  pose(0, 0, 0, 0, 0, 1);
  const neutral = Object.fromEntries(meshIds.map((id) => [id, get(id)]));
  const neutralBox = Object.fromEntries(Object.entries(neutral).map(([id, v]) => [id, bounds(v)]));
  const area = neutralBox[face];
  const mainEye = (side) =>
    eyes
      .filter((id) => new RegExp('Eyewhite' + side + '\\d*$').test(id))
      .sort((a, b) => neutralBox[b].diagonal - neutralBox[a].diagonal)[0];
  const left = mainEye('L'),
    right = mainEye('R');
  if (!left || !right) return { status: 'not_applicable', model_sha256, reason: 'Bilateral eye roles are incomplete' };
  const ocularSpan = Math.abs(neutralBox[left].x - neutralBox[right].x);
  const irisSurfaces = ['L', 'R'].flatMap((side) => {
    const candidates = meshOf(new RegExp('^ArtMesh(?:Iris|Irides)' + side + '\\d*$'))
      .filter((id) => opacity(id) > 0.1 && !/highlight|catchlight|glint|expr/i.test(meshNames[index(id)]))
      .sort((a, b) => neutralBox[b].diagonal - neutralBox[a].diagonal);
    if (!candidates.length) return [];
    const id = candidates[0];
    const observer = require('../rigging/mesh_strain.cjs')(
      rt,
      rig,
      meshIds,
      (_r, mesh) => get(mesh),
      {},
      new Set([id])
    );
    return [{ id, observer }];
  });
  const count = rt.p2l_alloc(4);
  const elements = rt.p2l_mesh_indices(rig, index(face), count);
  const triangles = Uint32Array.from(
    new Uint32Array(rt.memory.buffer, elements, new Uint32Array(rt.memory.buffer, count, 1)[0])
  );
  rt.p2l_dealloc(count, 4);
  // Register the center of each eye white to the actual drawn face at rest. Its
  // containing triangle gives an independent cheek-surface landmark in every pose.
  function registerLandmark(id) {
    const { x, y } = neutralBox[id],
      v = neutral[face];
    for (let n = 0; n + 2 < triangles.length; n += 3) {
      const a = triangles[n] * 2,
        b = triangles[n + 1] * 2,
        c = triangles[n + 2] * 2;
      const bx = v[b] - v[a],
        by = v[b + 1] - v[a + 1],
        cx = v[c] - v[a],
        cy = v[c + 1] - v[a + 1];
      const det = bx * cy - by * cx;
      if (Math.abs(det) < 0.1) continue;
      const wb = ((x - v[a]) * cy - (y - v[a + 1]) * cx) / det;
      const wc = (bx * (y - v[a + 1]) - by * (x - v[a])) / det;
      if (wb >= -1e-5 && wc >= -1e-5 && wb + wc <= 1.00001) return { id, a, b, c, wa: 1 - wb - wc, wb, wc };
    }
    return null;
  }
  const landmarks = [left, right].map(registerLandmark).filter(Boolean);
  const nose = meshOf(/^ArtMeshNose\d*$/)[0];
  const bridge = nose ? registerLandmark(nose) : null;
  const noseTravel = {};
  // Register fixed material points at rest. The centroid of a *posed* AABB can
  // change its extremal vertices and the eyeballs lie near the axis of yaw;
  // neither is a reliable substitute for the projecting nose and the neck root.
  function centerlinePoint(id, depth) {
    if (!id) return null;
    const v = neutral[id], b = neutralBox[id];
    if (!v.length || Math.min(b.width, b.height) < 1) return null;
    const towardBody = neck && neutralBox[neck].y < area.y ? -1 : 1;
    const targetY = b.y + towardBody * (depth - 0.5) * b.height;
    const candidates = [];
    for (let i = 0; i < v.length; i += 2) {
      const distance = Math.hypot((v[i] - b.x) / b.width, (v[i + 1] - targetY) / b.height);
      candidates.push({i, distance});
    }
    const nearest = candidates.sort((a, b) => a.distance - b.distance).slice(0, 4);
    const scale = nearest.reduce((s, p) => s + 1 / Math.max(p.distance, 0.001), 0);
    return {id, x: posed => nearest.reduce((total, p) =>
      total + posed[id][p.i] / (Math.max(p.distance, 0.001) * scale), 0)};
  }
  const neckRoot = centerlinePoint(neck, 0.87);
  const noseTip = bridge && opacity(nose) > 0.2 ? centerlinePoint(nose, 0.69) : null;
  const yawLandmarks = [];
  function pair(a, b, useNeck = false) {
    if (!a || !b) return null;
    const va = neutral[a],
      vb = neutral[b],
      ra = neutralBox[a],
      rb = neutralBox[b];
    let best = Infinity,
      chosen;
    for (let i = 0; i < va.length; i += 2) {
      if (va[i + 1] < ra.t + ra.height * (useNeck ? 0.64 : 0.48)) continue;
      for (let j = 0; j < vb.length; j += 2) {
        if (vb[j + 1] > rb.t + rb.height * (useNeck ? 0.7 : 0.25)) continue;
        const d = Math.hypot(va[i] - vb[j], va[i + 1] - vb[j + 1]);
        if (d < best) {
          best = d;
          chosen = { a, b, i, j, rest: d };
        }
      }
    }
    return chosen;
  }
  const pendants = ['L', 'R']
    .map((side) =>
      pair(
        meshOf(new RegExp('^ArtMeshEars' + side + '\\d*$'))[0],
        meshOf(new RegExp('^ArtMeshEarwear' + side + '\\d*$'))[0]
      )
    )
    .filter(Boolean);
  // The closest point in the top quarter can be a corner of the
  // gemstone. Track the registered stud instead and retain the corner
  // excursion separately. Indices stay fixed throughout the sweep.
  const pins = [];
  const center = (xy, indices) => {
    let x = 0, y = 0;
    for (const i of indices) {
      x += xy[2*i]; y += xy[2*i + 1];
    }
    return [x / indices.length, y / indices.length];
  };
  for (const pendant of pendants) {
    const {a,b} = pendant;
    const indices = hooks[b];
    if (!indices?.length) continue;
    if (indices.some(i => !Number.isInteger(i) || i < 0 || 2*i >= neutral[b].length))
      throw Error('Invalid ear hook indices: ' + b);
    const [x,y] = center(neutral[b], indices);
    let rest = Infinity, nearest = -1;
    for (let i=0; i<neutral[a].length; i+=2) {
      const d = Math.hypot(neutral[a][i]-x, neutral[a][i+1]-y);
      if (d < rest) { nearest = i; rest = d; }
    }
    pins.push({a,b,indices,nearest,rest});
  }
  const chin = pair(face, neck, true);
  const worst = {};
  const poseSequence = [];
  const byMesh = {};
  const yawPositions = [],
    pitchPositions = [];
  let samples = 0,
    profileSamples = 0;
  const record = (metric, value, context) => {
    if (!Number.isFinite(value)) throw Error('Non-finite head geometry at ' + JSON.stringify(context));
    if (!(metric in worst) || value > worst[metric].value) worst[metric] = { value, ...context };
  };
  const directions = [];
  for (const yaw of [-1, -0.6, 0, 0.6, 1])
    for (const pitch of [-1, -0.55, 0, 0.55, 1])
      directions.push({ yaw, pitch, rollBound: angles[2], scope: 'profile' });
  // Studio's manual sliders may exceed the cursor or camera mapping. Exercise
  // the compiled low/high bounds too; extending a preset must stay safe.
  const rangeOut = rt.p2l_alloc(12);
  function range(axis, fallback) {
    const slot = params.indexOf(axis);
    if (slot < 0) return [-fallback, fallback];
    rt.p2l_parameter_range(rig, slot, rangeOut, rangeOut + 4, rangeOut + 8);
    return Array.from(new Float32Array(rt.memory.buffer, rangeOut, 2));
  }
  const manual = ['X', 'Y', 'Z'].map((axis, i) => range('ParamAngle' + axis, angles[i]));
  rt.p2l_dealloc(rangeOut, 12);
  for (const x of manual[0])
    for (const y of manual[1])
      directions.push({
        yaw: x / angles[0],
        pitch: y / angles[1],
        rollBound: Math.max(...manual[2].map(Math.abs)),
        scope: 'sliders'
      });
  for (const { yaw, pitch, rollBound, scope } of directions) {
    for (const [roll, gaze, mouth, aperture] of [
      [0, 1, 0, 1],
      [0.65, -1, 0.8, 1],
      [-0.65, 1, 0.55, 0.25],
      [-1, -1, 0.9, 0],
      [1, 0.5, 0.2, 1.65]
    ]) {
      const x = yaw * angles[0],
        y = pitch * angles[1],
        z = roll * Math.sign(yaw || 1) * rollBound;
      const context = { x, y, z, gaze, mouth, aperture, scope };
      poseSequence.push(context);
      rt.p2l_sim_wind(rig, 200 * roll, 40 * pitch);
      pose(x, y, z, gaze, mouth, aperture);
      const posed = Object.fromEntries(meshIds.map((id) => [id, get(id)]));
      const box = bounds(posed[face]);
      for (const id of details) {
        if (opacity(id) < 0.08) continue;
        const b = bounds(posed[id]),
          ref = neutralBox[id];
        if (ref.diagonal < 1) continue;
        const span = b.diagonal / ref.diagonal;
        record('detail_span_ratio', span, { ...context, mesh: id });
        const outside = Math.max(0, box.l - b.l, b.r - box.r, box.t - b.t, b.b - box.b) / area.width;
        record('detail_outside_face', outside, { ...context, mesh: id });
        const feature = (byMesh[id] ||= { span_ratio: 0, outside_face: 0 });
        feature.span_ratio = Math.max(feature.span_ratio, span);
        feature.outside_face = Math.max(feature.outside_face, outside);
      }
      for (const anchor of [...pendants, ...(chin ? [chin] : [])]) {
        const a = posed[anchor.a],
          b = posed[anchor.b];
        const d = Math.hypot(a[anchor.i] - b[anchor.j], a[anchor.i + 1] - b[anchor.j + 1]);
        record(
          anchor === chin ? 'chin_neck_separation' : hooks[anchor.b]?.length ? 'pendant_rim_gap' : 'pendant_root_gap',
          Math.max(0, d - anchor.rest) / area.width,
          { ...context, mesh: anchor.b, delta_px: d - anchor.rest }
        );
      }
      for (const {a,b,indices,nearest,rest} of pins) {
        const [x,y] = center(posed[b], indices);
        const d = Math.hypot(posed[a][nearest]-x, posed[a][nearest+1]-y);
        record('pendant_root_gap', Math.abs(d-rest) / area.width,
          {...context, mesh:b, delta_px:Math.abs(d-rest), root_vertices:indices, ear_vertex:nearest/2});
      }
      const centerL = bounds(posed[left]),
        centerR = bounds(posed[right]);
      if (aperture >= 0.9)
        for (const { id, observer } of irisSurfaces) {
          if (opacity(id) > 0.2) observer.sample('open', rig, samples);
        }
      if (aperture >= 0.9)
        record(
          'eye_pair_contraction',
          1 - ((centerL.x - centerR.x) * Math.sign(neutralBox[left].x - neutralBox[right].x)) / ocularSpan,
          context
        );
      if (aperture >= 0.9)
        for (const anchor of landmarks) {
          const facePose = posed[face],
            eye = bounds(posed[anchor.id]);
          const interpolated = (axis) =>
            anchor.wa * facePose[anchor.a + axis] +
            anchor.wb * facePose[anchor.b + axis] +
            anchor.wc * facePose[anchor.c + axis];
          record(
            'orbit_offset_face_width',
            Math.hypot(eye.x - interpolated(0), eye.y - interpolated(1)) / area.width,
            { ...context, mesh: anchor.id }
          );
        }
      if (roll === 0 && scope === 'profile') {
        const neckBox = neck ? bounds(posed[neck]) : { x: 0, y: 0 };
        if (pitch === 0 && Math.abs(yaw) === 1) {
          const eyeMid = (centerL.x + centerR.x) / 2;
          const anterior = noseTip ? noseTip.x(posed) : eyeMid;
          const root = neckRoot ? neckRoot.x(posed) : neckBox.x;
          yawPositions.push(anterior - root);
          yawLandmarks.push({angle_x: x, eye_mid_x: eyeMid, neck_box_x: neckBox.x,
            anterior_x: anterior, neck_root_x: root});
          if (bridge) {
            const skin = posed[face];
            const x = bridge.wa * skin[bridge.a] + bridge.wb * skin[bridge.b] + bridge.wc * skin[bridge.c];
            noseTravel[yaw < 0 ? 'left' : 'right'] = bounds(posed[nose]).x - x;
          }
        }
        if (yaw === 0 && Math.abs(pitch) === 1) pitchPositions.push((centerL.y + centerR.y) / 2 - neckBox.y);
      }
      samples++;
      if (scope === 'profile') profileSamples++;
    }
  }
  rt.p2l_rig_free(rig);
  const openIrises = Object.assign({}, ...irisSurfaces.map(({ observer }) => observer.result().open || {}));
  for (const geometry of Object.values(openIrises)) {
    geometry.peak_stretch_pose = poseSequence[geometry.peak_stretch_seconds];
    delete geometry.peak_stretch_seconds;
  }
  return {
    status: 'measured',
    model_sha256,
    poses: samples,
    profile_poses: profileSamples,
    manual_ranges: manual,
    angles,
    face_width: area.width,
    yaw_span_face_width: (Math.max(...yawPositions) - Math.min(...yawPositions)) / area.width,
    yaw_landmarks: {
      anterior: noseTip ? nose : [left, right], anchor: neckRoot?.id || null,
      method: 'Horizontal travel of the registered anterior nose from the fitted lower cervical root across both yaw endpoints. Uses bilateral eye centers when no independent nose paint is on the face.',
      legacy_eye_mid_to_neck_box_span: (Math.max(...yawLandmarks.map(v => v.eye_mid_x-v.neck_box_x)) -
        Math.min(...yawLandmarks.map(v => v.eye_mid_x-v.neck_box_x))) / area.width,
      samples: yawLandmarks,
    },
    nod_span_face_height: (Math.max(...pitchPositions) - Math.min(...pitchPositions)) / area.height,
    socket_landmarks: landmarks.length,
    nose_parallax_px: noseTravel,
    open_iris_geometry: openIrises,
    meshes: details.map((id) => [id, meshNames[index(id)]]),
    by_mesh: byMesh,
    worst
  };
}
if (require.main === module)
  measure(process.argv[2], JSON.parse(process.argv[3] || '[40,30,28]'), JSON.parse(process.argv[4] || '{}'))
    .then((r) =>
      process.stdout.write(JSON.stringify(r, (_k, v) => (typeof v === 'number' ? +v.toFixed(4) : v)))
    )
    .catch((e) => {
      console.error(e.message);
      process.exitCode = 1;
    });
module.exports = measure;
