import { fullBodyZoom } from "./framing.js";

// Inspect the evaluated vertices and raster output of the exported model.
export function installPerformanceProbe(player, canvas, neutral) {
  window.posePackPlayer = () => player;
  const rt = player.rt, rig = player.rig;
  const labels = (ids, read) => ids.map((id, i) => ({id, name: player.string(read(rig, i))}));
  const clips = labels(player.clips, rt.p2l_clip_name);
  const meta = rt.p2l_alloc(20);
  try {
    clips.forEach((clip,i) => {
      if (rt.p2l_clip_info(rig,i,meta,meta+4,meta+8,meta+12,meta+16))
        clip.seconds = new DataView(rt.memory.buffer).getFloat32(meta,true);
    });
  } finally { rt.p2l_dealloc(meta,20); }
  window.performanceCatalog = () => clips;
  const expressions = labels(player.expressions, rt.p2l_expression_name);
  const meshes = labels(player.meshIds, rt.p2l_mesh_name);
  const steps = frames => { for (let i = 0; i < frames; i++) player.update(1 / 60); };
  const base = () => {
    player.play(null);
    player.expression(null);
    player.wind(0, 0);
    player.setAdvanced(player.advancedFeatures);
    for (const [id, value] of Object.entries(neutral)) player.setParameter(id, value);
    steps(100);
  };
  function picture() {
    player.draw();
    return canvas.toDataURL('image/png').split(',')[1];
  }
  const vertices = () => meshes.map((_, i) => Float32Array.from(player.meshVertices(i)));
  // The 95th percentile avoids basing travel on one extrapolated mesh vertex.
  function travel(ref, now, i) {
    const previous = ref[i], changed = now[i], lengths = [];
    for (let j = 0; j < previous.length; j += 2) {
      lengths.push(Math.hypot(changed[j] - previous[j], changed[j+1] - previous[j+1]));
    }
    lengths.sort((a, b) => a - b);
    return lengths[Math.floor(0.95 * (lengths.length-1))] || 0;
  }
  function matching(pattern) {
    return meshes.flatMap(({id, name}, index) => pattern.test(id + ' ' + name) ? [index] : []);
  }
  const arms = {left: matching(/(?:arm|sleeve)[ _.-]*l(?:eft|\d|\b)/i),
                right: matching(/(?:arm|sleeve)[ _.-]*r(?:ight|\d|\b)/i)};
  let legs = matching(/(?:leg|shoe|foot|boot)[ _.-]*[lr]/i);
  const maxTravel = (ref, now, candidates) =>
    candidates.length ? Math.max(...candidates.map(i => travel(ref, now, i))) : null;
  window.characterPerformance = features => {
    const bones = features.skeleton?.bones || [];
    const indices = list => [...new Set(list.flatMap(b => b.drawables || []))]
      .map(id => player.meshIds.indexOf(id)).filter(i => i >= 0);
    for (const side of ['left','right']) {
      const mapped = indices(bones.filter(b => b.role === 'UPPER_ARM' && b.side.toLowerCase() === side));
      if (mapped.length) arms[side] = mapped;
    }
    const thighs = indices(bones.filter(b => b.role === 'THIGH'));
    if (thighs.length) legs = thighs;
    base();
    const ref = vertices();
    const armsMoved = {};
    for (const [side, axis] of [['left','ParamArmLA'], ['right','ParamArmRA']]) {
      if (!player.parameters.includes(axis)) continue;
      base();
      player.setParameter(axis, 45);
      steps(30);
      const now = vertices();
      armsMoved[side] = {axis, command:45, meshes:arms[side].map(i => meshes[i].id),
        travel_px:maxTravel(ref,now,arms[side]),
        opposite_travel_px:maxTravel(ref,now,arms[side==='left'?'right':'left'])};
    }
    base();
    player.setParameter('ParamSkelCrouch', 0.5);
    steps(30);
    const crouch = maxTravel(ref,vertices(),legs);
    base();
    const enabled = player.advancedFeatures;
    base();
    const idle = clips.find(c => c.id === 'studio_idle');
    const ranges = {};
    if (idle) {
      player.play(idle.id);
      for (let n=0;n<720;n++) {
        player.update(1/60);
        const values = player.parameterValues();
        player.parameters.forEach((id,i) => {
          if (!/^(ParamAngle[XYZ]|ParamBodyAngle[XYZ]|ParamArm[LR][AB]|ParamSkelCrouch)$/.test(id)) return;
          const v=values[i], span=ranges[id] || [v,v];
          ranges[id]=[Math.min(v,span[0]),Math.max(v,span[1])];
        });
      }
    }
    base();
    return {canvas:[player.width,player.height],model_bones:player.bones,advanced:enabled,
      arms:armsMoved, crouch_leg_travel_px:crouch,
      idle_ranges:ranges, clips, expressions, hit_areas:player.hitAreas};
  };
  const showFullBody = () => {
    player.view.zoom = fullBodyZoom(player.width, player.height, canvas.clientWidth, canvas.clientHeight, window.performanceFrame);
  };
  window.performancePicture = ({clip, expression, seconds, pose, fullBody}) => {
    base();
    if (pose) for (const [id,value] of Object.entries(pose)) player.setParameter(id,value);
    if (clip) player.play(clip);
    if (expression) player.expression(expression);
    steps(Math.max(1, Math.round((seconds ?? 0.5)*60)));
    if (!fullBody) return picture();
    const zoom = player.view.zoom;
    showFullBody();
    try { return picture(); } finally { player.view.zoom = zoom; }
  };
  const video = document.createElement('canvas');
  video.width = 704;
  video.height = 768;
  const graphics = video.getContext('2d');
  window.actionFrames = ({clip, frames, reset}) => {
    if (reset) { base(); player.play(clip); }
    const zoom = player.view.zoom;
    showFullBody();
    const result = [];
    for (let f = 0; f < frames; f++) {
      steps(2);
      player.draw();
      graphics.fillStyle = '#171a26';
      graphics.fillRect(0, 0, video.width, video.height);
      const scale = Math.min((video.width-16)/canvas.width, (video.height-26)/canvas.height);
      const w = canvas.width*scale, h = canvas.height*scale;
      graphics.drawImage(canvas, (video.width-w)/2, (video.height-h)/2+6, w, h);
      graphics.font = '17px sans-serif';
      graphics.fillStyle = '#e5e7ed';
      const label = clips.find(c => c.id === clip)?.name || clip;
      graphics.fillText(label, 13, 24);
      result.push(video.toDataURL('image/jpeg', 0.92).split(',')[1]);
    }
    player.view.zoom = zoom;
    return result;
  };
  window.expressionEvidence = ({preset, parameter}) => {
    base();
    player.setAdvanced(0);
    const before = meshes.map((_, i) => rt.p2l_mesh_opacity(rig, i));
    player.expression(preset);
    steps(60);
    const changes = meshes.flatMap((mesh, i) => {
      const delta = rt.p2l_mesh_opacity(rig,i) - before[i];
      return Math.abs(delta) > .2 ? [{mesh:mesh.id, delta}] : [];
    });
    return {preset, parameter, value:player.parameterValues()[player.parameters.indexOf(parameter)] ?? null,
            opacity_changes:changes};
  };
}
