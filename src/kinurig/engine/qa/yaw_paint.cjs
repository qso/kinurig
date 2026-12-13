// Measure fixed, authored keyforms. Wind and tracking are disabled for this projection comparison.
const fs = require('node:fs');
const path = require('node:path');
const progress = require('./solver_progress.cjs');

async function measureProjection(folder) {
  const config = JSON.parse(fs.readFileSync(path.join(folder, 'wallpaper_config.json')));
  const bytes = fs.readFileSync(path.join(folder, config.modelPath));
  const wasm = fs.readFileSync(path.join(folder, 'p2l_runtime.wasm'));
  const { instance } = await WebAssembly.instantiate(wasm);
  const rt = instance.exports;
  const input = rt.p2l_alloc(bytes.length);
  const error = rt.p2l_alloc(512);
  function stringAt(pointer) {
    const memory = new Uint8Array(rt.memory.buffer);
    return new TextDecoder().decode(memory.subarray(pointer, memory.indexOf(0, pointer)));
  }
  new Uint8Array(rt.memory.buffer).set(bytes, input);
  const rig = rt.p2l_rig_load(input, bytes.length, error, 512);
  if (!rig) throw Error(stringAt(error));
  const meshes = Array.from({ length: rt.p2l_mesh_count(rig) }, (_, i) => stringAt(rt.p2l_mesh_id(rig, i)));
  const params = Array.from({ length: rt.p2l_parameter_count(rig) }, (_, i) => stringAt(rt.p2l_parameter_id(rig, i)));
  const yaw = params.indexOf('ParamAngleX');
  function horizontalBounds(id) {
    const index = meshes.indexOf(id);
    const count = 2 * rt.p2l_mesh_vertex_count(rig, index);
    const vertices = new Float32Array(rt.memory.buffer, rt.p2l_mesh_vertices(rig, index), count);
    let left = Infinity, right = -Infinity;
    for (let vertex = 0; vertex < vertices.length; vertex += 2) {
      left = Math.min(left, vertices[vertex]);
      right = Math.max(right, vertices[vertex]);
    }
    return { x: (left + right) / 2, width: right - left };
  }
  function largestVisible(pattern) {
    return meshes.filter((id, i) => pattern.test(id) && rt.p2l_mesh_opacity(rig, i) > 0.2)
      .sort((a, b) => horizontalBounds(b).width - horizontalBounds(a).width)[0];
  }
  try {
    rt.p2l_behaviors(rig, 0);
    rt.p2l_set_advanced(rig, 0);
    rt.p2l_evaluate(rig);
    const ids = {
      eyeL: largestVisible(/^ArtMeshEyewhiteL\d*$/),
      eyeR: largestVisible(/^ArtMeshEyewhiteR\d*$/),
      nose: largestVisible(/^ArtMeshNose\d*$/),
      lips: largestVisible(/^ArtMeshMouthClose\d*$/),
      face: largestVisible(/^ArtMeshFace\d*$/)
    };
    if (yaw < 0 || !Object.values(ids).every(Boolean)) return { status: 'not_applicable' };
    const companions = {};
    for (const side of ['L', 'R']) {
      const closed = new RegExp('^ArtMeshEyeClose' + side + '\\d*$');
      companions[ids['eye' + side]] = [
        largestVisible(new RegExp('^ArtMesh(?:Iris|Irides)' + side + '\\d*$')),
        largestVisible(new RegExp('^ArtMeshEyelash' + side + '\\d*$')),
        meshes.find(id => closed.test(id))
      ].filter(Boolean);
    }
    companions[ids.lips] = meshes.filter(id => /^ArtMeshMouthOpen\d*$/.test(id));
    const surfaces = {};
    for (const angle of [0, -30, 30]) {
      rt.p2l_set_parameter(rig, yaw, angle);
      rt.p2l_evaluate(rig);
      surfaces[angle] = Object.fromEntries(Object.entries(ids).map(([key, id]) => [key, horizontalBounds(id)]));
      progress();
    }
    const rest = surfaces[0];
    const eyes = ['eyeL', 'eyeR'].sort((a, b) => rest[a].x - rest[b].x);
    const separation = Math.abs(rest.eyeL.x - rest.eyeR.x);
    if (separation < 1 || eyes.some(key => rest[key].width < 1)) return { status: 'not_applicable' };
    const offset = (form, part) => (form[part].x - (form.eyeL.x + form.eyeR.x) / 2) / separation;
    const sides = {};
    for (const [index, angle] of [-30, 30].entries()) {
      const form = surfaces[angle], far = eyes[index], near = eyes[1 - index];
      const neutralWidthRatio = rest[far].width / rest[near].width;
      sides[angle] = {
        far: ids[far],
        far_near_ratio: (form[far].width / form[near].width) / neutralWidthRatio,
        nose_parallax: Math.sign(angle) * (offset(form, 'nose') - offset(rest, 'nose')),
        lip_parallax: Math.sign(angle) * (offset(form, 'lips') - offset(rest, 'lips'))
      };
    }
    return { status: 'measured', ids, companions, sides, surfaces };
  } finally {
    rt.p2l_rig_free(rig);
  }
}

measureProjection(process.argv[2])
  .then(result => process.stdout.write(JSON.stringify(result)))
  .catch(error => { console.error(error.message); process.exitCode = 1; });
