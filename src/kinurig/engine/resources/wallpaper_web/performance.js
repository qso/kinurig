// The packaged 3.9 player wraps expressions and hits. Its MIT WASM Runtime also publishes
// the motion-manager ABI, including duration and a second track above the idle clip.
function named(player, ids, readName) {
  return ids.map((id, i) => ({id, name: readName && player.string(readName(player.rig, i)) || id}));
}

function clipTable(player) {
  const rt = player.rt;
  const result = named(player, player.clips, rt.p2l_clip_name);
  const data = rt.p2l_alloc(20);
  try {
    result.forEach((clip, i) => {
      if (rt.p2l_clip_info(player.rig, i, data, data + 4, data + 8, data + 12, data + 16)) {
        clip.seconds = new DataView(rt.memory.buffer).getFloat32(data, true);
      }
    });
  } finally {
    rt.p2l_dealloc(data, 20);
  }
  return result.filter(c => c.seconds > 0);
}

function findAction(items, patterns) {
  for (const pattern of patterns) {
    const hit = items.find(({id, name}) => pattern.test(id) || pattern.test(name));
    if (hit) return hit.id;
  }
  return null;
}

export function performanceControls(player, notify, packs = {}) {
  const {rt} = player;
  const clips = clipTable(player);
  const base = clips.find(c => c.id === 'studio_follow') ||
    clips.find(c => c.id === 'studio_idle') || clips.find(c => /idle/i.test(c.name)) || clips[0];
  const canLayer = typeof player.playLayer === 'function' || typeof rt.p2l_play_layer === 'function';
  const actions = canLayer ? clips.filter(c => c.id !== base?.id && !/^studio_(idle|follow)$/.test(c.id)) : [];
  const expressions = named(player, player.expressions, rt.p2l_expression_name);
  const facialClips = actions.some(c => c.id === 'show_huff')
    ? new Set(actions.filter(c => ['Sway','Weight Shift','Soft Knee Bend','Wave','HeadTilt','Shy','Huff'].includes(c.name)).map(c => c.id))
    : new Set();
  const moods = new Set(['angry','gloom','sad','shy','sleepy','smile','surprised']);
  const hitAreas = named(player, player.hitAreas, rt.p2l_hit_area_name);
  const shortcuts = [], poses = new Map(), held = new Set();
  const usedKeys = new Set();
  function shortcutKey(preferred) {
    const key=[preferred,'H','J','K','L'].find(k => k && /^[A-Z]$/.test(k) && !usedKeys.has(k));
    if (key) usedKeys.add(key);
    return key ? {key:'Key'+key,hint:key} : {key:'',hint:''};
  }
  for (const [name,pack] of Object.entries(packs)) {
    const index=player.parameters.indexOf(pack.pose);
    const expression=expressions.find(e=>e.id===pack.expression || e.name===pack.label);
    if (index<0 || !expression) continue;
    const clip=actions.find(c=>c.id===pack.motion || (pack.motion_label && c.name===pack.motion_label));
    poses.set(expression.id,{index,side:pack.side,clip:clip?.id});
    shortcuts.push({id:expression.id,label:pack.label || expression.name,kind:'pose',
      ...shortcutKey(pack.key || (name==='hand_fan'?'F':'H'))});
    if(clip) shortcuts.push({id:clip.id,label:pack.motion_label || clip.name,kind:'motion',
      ...shortcutKey(pack.motion_key || (name==='hand_fan'?'G':null))});
  }
  let active = null, remaining = 0, selected = null, temporary = 0;
  let overlayExpression = null;
  const publish = (hit = null) => notify({clip:active, expression:overlayExpression || selected, poses:[...held], hit});
  function releasePose(id) {
    held.delete(id);
    rt.p2l_set_parameter_override(player.rig,poses.get(id).index,0,0);
  }
  function togglePose(id) {
    const target=poses.get(id);
    if (!target) return;
    if (held.has(id)) releasePose(id);
    else {
      for(const other of held) if(target.side && poses.get(other).side===target.side) releasePose(other);
      held.add(id);
    }
    publish();
  }
  function playLayer(id) {
    const index = id === null ? -1 : player.clips.indexOf(id);
    if (typeof player.playLayer === 'function') return player.playLayer(1, id, 2);
    return rt.p2l_play_layer(player.rig, 1, index, 2);
  }
  function play(id) {
    const clip = actions.find(c => c.id === id);
    if (!clip || playLayer(id) === false) return false;
    active = id;
    if (facialClips.has(id) && moods.has(selected)) {
      selected = null;
      if (!temporary) player.expression(null);
    }
    for(const id of held) {const p=poses.get(id);if(active===p.clip) rt.p2l_set_parameter_override(player.rig,p.index,0,0);}
    remaining = clip.seconds;
    publish();
    return true;
  }
  function select(id) {
    if (id !== null && !expressions.some(e => e.id === id)) return;
    temporary = 0;
    overlayExpression = null;
    selected = id;
    player.expression(id);
    publish();
  }
  function touch(x, y) {
    const area = player.hitTest(x, y);
    if (!area) return;
    const name = hitAreas.find(h => h.id === area)?.name || '';
    const head = /head|face|头|臉|脸/i.test(area + name);
    const motion = findAction(actions, head ? [/head.?tilt/i, /shy/i, /nod/i] : [/wave/i, /cheer/i, /sway/i]);
    const expr = findAction(expressions, head ? [/blush|脸红|頰紅/i, /smile|happy/i] : [/star/i, /heart/i, /happy|smile/i]);
    if (!motion && !expr) return;
    if (motion) play(motion);
    if (expr) {
      overlayExpression = expr;
      temporary = 1.6;
      player.expression(expr);
    }
    publish(area);
  }
  function stop() {
    if (active) playLayer(null);
    active = null;
    remaining = 0;
    if (temporary) player.expression(selected);
    temporary = 0;
    overlayExpression = null;
    publish();
  }
  function step(dt) {
    if (active && (remaining -= dt) <= 0) {
      playLayer(null);
      active = null;
      publish();
    }
    if (temporary > 0 && (temporary -= dt) <= 0) {
      overlayExpression = null;
      player.expression(selected);
      publish();
    }
    for(const id of held) {const p=poses.get(id);if(active!==p.clip) rt.p2l_set_parameter_override(player.rig,p.index,1,1);}
  }
  return {get active() {return active;}, get poses() {return held;}, base:base?.id ?? null,
    actions, expressions, hitAreas, shortcuts, play, select, togglePose, stop, step, touch};
}
