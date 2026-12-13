// Sample the exported model with the same WASM solver as the interactive wallpaper.
const fs = require("node:fs");
const path = require("node:path");
const measureIsolation = require("./part_isolation.cjs");
const progress = require("./solver_progress.cjs");

const spacingLimitPct = 3;
const extendedLimitPct = 5;
const isolatedLimitPct = 0.5;
const pitchSamples = [-12, -9, -6, -3, 3, 6, 9, 12];

async function measure(folder) {
  const config = JSON.parse(fs.readFileSync(path.join(folder, "wallpaper_config.json")));
  const bytes = fs.readFileSync(path.join(folder, config.modelPath));
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(path.join(folder, "p2l_runtime.wasm")));
  const rt = instance.exports;
  const data = rt.p2l_alloc(bytes.length);
  new Uint8Array(rt.memory.buffer, data, bytes.length).set(bytes);
  const error = rt.p2l_alloc(512);
  const rig = rt.p2l_rig_load(data, bytes.length, error, 512);
  function stringAt(pointer) {
    const memory = new Uint8Array(rt.memory.buffer);
    return new TextDecoder().decode(memory.subarray(pointer, memory.indexOf(0, pointer)));
  }
  if (!rig) throw Error(stringAt(error));
  const meshIds = Array.from({length: rt.p2l_mesh_count(rig)}, (_, i) => stringAt(rt.p2l_mesh_id(rig, i)));
  const parameterIds = Array.from({length: rt.p2l_parameter_count(rig)}, (_, i) => stringAt(rt.p2l_parameter_id(rig, i)));
  function bounds(index) {
    const v = new Float32Array(rt.memory.buffer, rt.p2l_mesh_vertices(rig, index), 2 * rt.p2l_mesh_vertex_count(rig, index));
    let l = Infinity, r = -Infinity, t = Infinity, b = -Infinity;
    for (let i = 0; i < v.length; i += 2) {
      l = Math.min(l, v[i]); r = Math.max(r, v[i]);
      t = Math.min(t, v[i + 1]); b = Math.max(b, v[i + 1]);
    }
    return {x: (l + r) / 2, y: (t + b) / 2, width: r - l, height: b - t};
  }
  function settle() {
    for (let i = 0; i < 120; i++) rt.p2l_update(rig, 1 / 60);
    progress();
  }
  const isolation = measureIsolation(rt, rig, meshIds, parameterIds, config.partControls, progress);
  rt.p2l_behaviors(rig, 0);
  rt.p2l_set_advanced(rig, rt.p2l_advanced_available(rig));
  settle();
  function largest(prefix) {
    const pattern = new RegExp("^ArtMesh" + prefix + "[0-9]*$");
    const candidates = meshIds.map((id, index) => ({id, index})).filter(m => pattern.test(m.id));
    return candidates.sort((a, b) => bounds(b.index).width - bounds(a.index).width)[0]?.index;
  }
  const indices = ["IridesR", "IridesL", "EyewhiteR", "EyewhiteL"].map(largest);
  const axes = ["ParamAngleX", "ParamAngleY", "ParamEyeBallX", "ParamEyeBallY", "ParamBodyAngleY"];
  if (indices.includes(undefined) || axes.some(id => !parameterIds.includes(id))) {
    return {status: "not_measured", reason: "未识别到成对的虹膜、眼白网格或完整的姿态参数", part_isolation: isolation};
  }
  function sample(settings = {}) {
    for (const axis of axes) rt.p2l_set_parameter(rig, parameterIds.indexOf(axis), settings[axis] ?? 0);
    settle();
    const [ir, il, wr, wl] = indices.map(bounds);
    return {
      parameters: settings, iris_spacing_px: Math.abs(il.x - ir.x), white_spacing_px: Math.abs(wl.x - wr.x),
      white_mid_y: (wr.y + wl.y) / 2, iris_minus_white_y: (ir.y + il.y - wr.y - wl.y) / 2,
      right_iris_offset_x: ir.x - wr.x, left_iris_offset_x: il.x - wl.x,
      right_iris_aspect: ir.width / Math.max(1e-6, ir.height), left_iris_aspect: il.width / Math.max(1e-6, il.height),
      mean_white_width_px: (wr.width + wl.width) / 2, mean_white_height_px: (wr.height + wl.height) / 2
    };
  }
  const neutral = sample();
  if (![neutral.iris_spacing_px, neutral.white_spacing_px, neutral.mean_white_height_px].every(v => Number.isFinite(v) && v > 0)) {
    return {status: "not_measured", reason: "中性眼部网格尺寸无效", part_isolation: isolation};
  }
  const pitch = pitchSamples.map(v => sample({ParamAngleY: v}));
  const extended = [-20, 20].map(v => sample({ParamAngleY: v}));
  const profile = typeof config.motionProfile === "string" ? config.motionProfile : config.motionProfile?.name;
  const pitchLimit = {lively: 24, dancer: 30}[profile];
  const profilePitch = pitchLimit ? [-pitchLimit, pitchLimit].map(v => sample({ParamAngleY: v})) : [];
  const gaze = [-1, 1].map(v => sample({ParamEyeBallY: v}));
  const lateralGaze = [-1, 1].map(v => sample({ParamEyeBallX: v}));
  const torso = [-1.5, 1.5].map(v => sample({ParamBodyAngleY: v}));
  const diagonal = [-18, 18].flatMap(x => [-10, 10].map(y => sample({ParamAngleX: x, ParamAngleY: y})));
  function drift(samples, field) {
    return Math.max(...samples.map(s => 100 * Math.abs(s[field] / neutral[field] - 1)));
  }
  const irisDrift = drift(pitch, "iris_spacing_px"), whiteDrift = drift(pitch, "white_spacing_px");
  const maxDrift = samples => Math.max(drift(samples, "iris_spacing_px"), drift(samples, "white_spacing_px"));
  const nodTravel = pitch[0].white_mid_y - pitch.at(-1).white_mid_y;
  const gazeTravel = gaze[0].iris_minus_white_y - gaze[1].iris_minus_white_y;
  const xTravel = ["left_iris_offset_x","right_iris_offset_x"].map(key => lateralGaze[1][key] - lateralGaze[0][key]);
  const aspectDrift = Math.max(...["right_iris_aspect","left_iris_aspect"].map(key => drift([...gaze,...lateralGaze],key)));
  const checks = {
    regular_pitch: Math.max(irisDrift, whiteDrift) <= spacingLimitPct,
    extended_pitch: maxDrift(extended) <= extendedLimitPct,
    isolated_gaze_and_body: Math.max(maxDrift(gaze), maxDrift(torso)) <= isolatedLimitPct,
    nod_moves_eyes: nodTravel > neutral.mean_white_height_px * 0.05,
    gaze_moves_inside_eye: gazeTravel > neutral.mean_white_height_px * 0.05
  };
  if (profilePitch.length) {
    checks.profile_pitch = maxDrift(profilePitch) < spacingLimitPct;
    checks.lateral_gaze_in_both_eyes = xTravel[0]*xTravel[1] > 0 &&
      Math.min(...xTravel.map(Math.abs)) > .05*neutral.mean_white_width_px;
  }
  return {
    status: Object.values(checks).every(Boolean) ? "pass" : "review", checks, part_isolation: isolation,
    method: "Horizontal distance between deformed mesh bounding-box centers in model pixels; largest iris per side, open eyes. Drift relative to frontal neutral. Advanced solver on, idle and auto behaviors off, 120 frames at 60 Hz per pose.",
    meshes: indices.map(i => meshIds[i]),
    limits: {regular_deg: 12, regular_pct: spacingLimitPct, extended_deg: 20, extended_pct: extendedLimitPct,
      isolated_pct: isolatedLimitPct, profile_pitch_deg: pitchLimit, minimum_vertical_travel_in_white_heights: 0.05},
    summary: {pitch_iris_drift_pct: irisDrift, pitch_white_drift_pct: whiteDrift, extended_drift_pct: maxDrift(extended),
      gaze_only_drift_pct: maxDrift(gaze), body_only_drift_pct: maxDrift(torso), nod_travel_px: nodTravel,
      iris_in_eye_travel_px: gazeTravel, lateral_iris_travel_px: xTravel,
      gaze_only_iris_aspect_drift_pct: aspectDrift,
      ...(profilePitch.length ? {profile_pitch_drift_pct: maxDrift(profilePitch)} : {})},
    samples: {neutral, pitch, extended, profilePitch, gaze, lateralGaze, torso, diagonal}
  };
}
measure(process.argv[2]).then(result => process.stdout.write(JSON.stringify(result))).catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
