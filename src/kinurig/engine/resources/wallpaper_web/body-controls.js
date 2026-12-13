// Momentary controls are qualified by moving the actual mesh before the first draw.
// A parameter name alone is insufficient: some older exports declare unbound limbs.
const channels = [
  {id:'talk', label:'说话', key:'Space', hint:'空格', role:'mouth'},
  {id:'arm-left', label:'左手', key:'KeyQ', hint:'Q', role:'arm', side:'L'},
  {id:'arm-right', label:'右手', key:'KeyE', hint:'E', role:'arm', side:'R'},
  {id:'leg-left', label:'左腿', key:'KeyA', hint:'A', role:'leg', side:'L'},
  {id:'leg-right', label:'右腿', key:'KeyD', hint:'D', role:'leg', side:'R'},
];

function target(range, desired) {
  let direction = desired < 0 ? -1 : 1;
  const high = range.max-range.default, low = range.default-range.min;
  if ((direction>0 && high<=0) || (direction<0 && low<=0)) direction *= -1;
  const span = direction>0 ? high : low;
  if (span<=0) return range.default;
  const delta = range.max-range.min > 12 ? Math.min(span*.82, Math.abs(desired)) : span*.82;
  return range.default + direction*delta;
}
const semantic = {
  mouth:/mouth|lip|tongue|teeth|口|唇|嘴|舌/,
  arm:/arm(?!ent)|sleeve|hand|wrist|elbow|手|袖|臂/,
  leg:/leg|thigh|shin|knee|foot|shoe|boot|ankle|腿|膝|靴|足|脚/,
};
function sideOf(text) {
  if (/left|左/i.test(text) || /(?:[a-z_ -])L(?:[0-9_. -]|$)|(?:^|[_ -])l(?:[0-9_. -]|$)/.test(text)) return 'L';
  if (/right|右/i.test(text) || /(?:[a-z_ -])R(?:[0-9_. -]|$)|(?:^|[_ -])r(?:[0-9_. -]|$)/.test(text)) return 'R';
  return '';
}
function specs(channel, ranges, large) {
  const side = channel.side;
  const ids = channel.role === 'mouth' ? ['ParamMouthOpenY','ParamMouthOpen','ParamJawOpen'] :
    channel.role === 'arm' ? ['ParamArm'+side+'A','ParamArm'+side,'ParamArm'+side+'Swing','ParamHand'+side] :
    ['ParamLeg'+side+'A','ParamLeg'+side,'ParamLeg'+side+'Swing','ParamFoot'+side];
  const canonical = new Set(ids);
  for (const r of ranges) {
    if (canonical.has(r.id)) continue;
    const name=r.id+' '+r.name;
    const match=channel.role==='mouth' ? /(?:mouth|jaw).*open|口开闭|口開閉|嘴部开合/i.test(name) :
      semantic[channel.role].test(name.toLowerCase()) && sideOf(name)===side && !/finger|thumb|手指/i.test(name);
    if (match) ids.push(r.id);
  }
  const primary = channel.role === 'leg' ? (large?11:9) : (large?24:18);
  return {ids, primary, extra:channel.role==='arm' ? [['ParamArm'+side+'B',large?14:10]] :
    channel.role==='leg' ? [['ParamLeg'+side+'B',large?-12:-8],['ParamFoot'+side,4]] : []};
}

// Relative RMS error after the best 2D rigid fit. A boot can translate and rotate
// as far as the hip permits without penalty, but folding its shaft changes this score.
function shapeError(rest, pose) {
  const count=rest.length/2;
  if (!count) return 0;
  let ax=0,ay=0,bx=0,by=0;
  for (let i=0;i<rest.length;i+=2) {ax+=rest[i];ay+=rest[i+1];bx+=pose[i];by+=pose[i+1];}
  ax/=count;ay/=count;bx/=count;by/=count;
  let before=0, after=0, dot=0, cross=0;
  for (let i=0;i<rest.length;i+=2) {
    const x=rest[i]-ax,y=rest[i+1]-ay,u=pose[i]-bx,v=pose[i+1]-by;
    before+=x*x+y*y;after+=u*u+v*v;dot+=x*u+y*v;cross+=x*v-y*u;
  }
  return before>1 ? Math.sqrt(Math.max(0,before+after-2*Math.hypot(dot,cross))/before) : 0;
}

function discover(player, ranges, large, independentMeshes) {
  const rt=player.rt, rig=player.rig, maxDim=Math.max(player.width,player.height);
  if (typeof rt.p2l_evaluate !== 'function' || typeof rt.p2l_parameter_values !== 'function' ||
      typeof rt.p2l_set_parameter_override !== 'function' || typeof rt.p2l_mesh_opacity !== 'function') {
    return {controls:[], unbound:[]};
  }
  const catalog=player.meshIds.map((id,index)=>{
    const name=rt.p2l_mesh_name?player.string(rt.p2l_mesh_name(rig,index)):id;
    return {id,index,name,side:sideOf(name)||sideOf(id),text:(name+' '+id).toLowerCase()};
  });
  const byId=new Map(ranges.map((r,i)=>[r.id,{...r,index:i,
    name:rt.p2l_parameter_name?player.string(rt.p2l_parameter_name(rig,i)):r.id}]));
  const raw=new Float32Array(new Float32Array(rt.memory.buffer,rt.p2l_parameter_values(rig),ranges.length));
  const snapshot=i=>({v:new Float32Array(player.meshVertices(i)),a:rt.p2l_mesh_opacity(rig,i)});
  rt.p2l_evaluate(rig);
  const rest=catalog.map(m=>snapshot(m.index));
  const controls=[], unbound=new Set();
  function probe(range, value, candidates) {
    if (value===range.default) return new Map();
    const moved=new Map();
    try {
      player.setParameter(range.id,value);rt.p2l_evaluate(rig);
      for (const m of candidates) {
        const base=rest[m.index], v=player.meshVertices(m.index);
        const opacity=rt.p2l_mesh_opacity(rig,m.index);
        if (Math.max(opacity,base.a)<.05) continue;
        let d2=0;
        for (let k=0;k<v.length;k+=2) d2=Math.max(d2,(v[k]-base.v[k])**2+(v[k+1]-base.v[k+1])**2);
        const alpha=Math.abs(opacity-base.a);
        // A switched closed lip / eye texture is visible even without vertex travel.
        const strength=Math.max(Math.sqrt(d2)/maxDim,alpha*.05);
        if (strength>.001) moved.set(m.index,strength);
      }
    } finally {
      player.setParameter(range.id,raw[range.index]);rt.p2l_evaluate(rig);
    }
    return moved;
  }
  for (const ch of channels) {
    const semanticMeshes=catalog.filter(m=>semantic[ch.role].test(m.text));
    // An attached drape can travel further than the hand and has its own control.
    // Prefer the actual limb for qualification and hit testing when it was painted separately.
    const anatomical=semanticMeshes.filter(m=>!independentMeshes.has(m.id));
    const ownAnatomy=anatomical.some(m=>!ch.side || m.side===ch.side);
    const relevant=ownAnatomy?anatomical:(semanticMeshes.length?semanticMeshes:catalog);
    const own=relevant.filter(m=>!ch.side || !m.side || m.side===ch.side);
    const other=relevant.filter(m=>ch.side && m.side && m.side!==ch.side);
    const {ids,primary,extra}=specs(ch,[...byId.values()],large);
    const parts=[], meshes=new Set();
    let dominantMesh;
    function tryParam(id, amount) {
      const range=byId.get(id);
      if (!range) return false;
      const to=target(range,amount), moved=probe(range,to,relevant);
      const best=Math.max(0,...own.map(m=>moved.get(m.index)||0));
      if (!best || Math.max(0,...other.map(m=>moved.get(m.index)||0))>best*.33) {
        unbound.add(id);return false;
      }
      if (!parts.length) dominantMesh=own.find(m=>moved.get(m.index)===best).index;
      for (const m of own) if ((moved.get(m.index)||0)>best*.035) meshes.add(m.index);
      parts.push({id:range.id,home:raw[range.index],to,index:range.index});
      return true;
    }
    for (const id of ids) if (tryParam(id,primary)) break;
    if (!parts.length) continue;
    for (const [id,amount] of extra) if (!parts.some(p=>p.id===id)) tryParam(id,amount);
    if (ch.role==='leg' && parts.length>1) {
      const shoes=[...meshes].filter(i=>rest[i].a>.15 && /foot|shoe|boot|靴|足|脚/.test(catalog[i].text));
      // The strongest safe relative bend is rig-specific. Fused artwork often
      // seats the nominal ankle inside the boot, especially on asymmetrical poses.
      let bend=.35;
      if (shoes.length) {
        const legMeshes=[...meshes].filter(i=>rest[i].a>.15 && !shoes.includes(i));
        try {
          for (bend of [1,.5,.25,0]) {
            parts.forEach((p,i)=>player.setParameter(p.id,p.home+(p.to-p.home)*(i?bend:1)));
            rt.p2l_evaluate(rig);
            if (shoes.every(i=>shapeError(rest[i].v,player.meshVertices(i))<=.105) &&
                legMeshes.every(i=>shapeError(rest[i].v,player.meshVertices(i))<=.09)) break;
          }
        } finally {
          for (const p of parts) player.setParameter(p.id,p.home);
          rt.p2l_evaluate(rig);
        }
      }
      for (const p of parts.slice(1)) p.to=p.home+(p.to-p.home)*bend;
    }
    controls.push({...ch,parts,dominantMesh,meshes:[...meshes],level:0,age:0,minimum:0,sources:new Set()});
  }
  player.update(0);
  // Two differently named directional inputs can both drive the same limb on an
  // older rig. A pair must have distinct primary meshes to advertise two limbs.
  return {controls:controls.filter(c=>!c.side || !controls.some(other=>
    other.role===c.role && other.side!==c.side && other.dominantMesh===c.dominantMesh)), unbound:[...unbound]};
}

function pointInMesh(p,index,x,y,margin) {
  const v=p.meshVertices(index), triangles=p.meshes[index].indices;
  let l=Infinity,r=-Infinity,t=Infinity,b=-Infinity;
  for (let i=0;i<v.length;i+=2) {l=Math.min(l,v[i]);r=Math.max(r,v[i]);t=Math.min(t,v[i+1]);b=Math.max(b,v[i+1]);}
  if (x<l-margin||x>r+margin||y<t-margin||y>b+margin) return false;
  const edge=(a,b,c,d)=>(x-a)*(d-b)-(y-b)*(c-a);
  for (let k=0;k<triangles.length;k+=3) {
    const a=triangles[k]*2,b=triangles[k+1]*2,c=triangles[k+2]*2;
    const area=(v[b]-v[a])*(v[c+1]-v[a+1])-(v[b+1]-v[a+1])*(v[c]-v[a]);
    if (Math.abs(area)<1e-5) continue;
    const u=edge(v[a],v[a+1],v[b],v[b+1]),v2=edge(v[b],v[b+1],v[c],v[c+1]),w=edge(v[c],v[c+1],v[a],v[a+1]);
    if ((u>=0&&v2>=0&&w>=0)||(u<=0&&v2<=0&&w<=0)) return true;
  }
  return margin>0 && x>=l-margin && x<=r+margin && y>=t-margin && y<=b+margin;
}

export function bodyControls(player,ranges,large,onChange,parts=[]) {
  const independentMeshes=new Set(parts.map(part=>part.mesh).filter(Boolean));
  const {controls,unbound}=discover(player,ranges,large,independentMeshes);
  const byId=new Map(controls.map(c=>[c.id,c]));
  const notify=()=>onChange(controls.filter(c=>c.sources.size>0).map(c=>c.id));
  function press(id,source) {
    const c=byId.get(id);if (!c || c.sources.has(source)) return false;
    if (!c.sources.size) {c.age=0;c.minimum=.14;}
    c.sources.add(source);notify();return true;
  }
  function release(source) {
    let changed=false;
    for (const c of controls) if(c.sources.delete(source)) changed=true;
    if(changed) notify();
  }
  function releaseAll() {
    for(const c of controls) {c.sources.clear();c.minimum=0;}
    notify();
  }
  function step(dt,fixed) {
    for(const c of controls) {
      const down=c.sources.size>0 || c.minimum>0;
      if(!down && c.level===0) continue;
      c.age+=dt;c.minimum=Math.max(0,c.minimum-dt);
      c.level+=((down?1:0)-c.level)*(1-Math.exp(-dt/(down ? 0.085 : 0.13)));
      if(!down && c.level<.002) c.level=0;
      const syllable=c.role==='mouth' ? Math.max(0,(.55+Math.sin(c.age*12+.75*Math.sin(c.age*6.7)))/1.55) : 1;
      for(const p of c.parts) {
        const to=p.home+(p.to-p.home)*syllable;
        if(fixed?.has(p.id)){
          const base=fixed.get(p.id);
          player.rt.p2l_set_parameter_override(player.rig,p.index,base+(to-base)*c.level,1);
        }else player.rt.p2l_set_parameter_override(player.rig,p.index,to,c.level);
      }
    }
  }
  function pick(clientX,clientY,touch) {
    const [x,y]=player.toRig(clientX,clientY),scale=player.layout().scale;
    let top=-Infinity, chosen=null;
    for (const c of controls) for(const i of c.meshes) {
      const rt=player.rt;
      if(rt.p2l_mesh_opacity(player.rig,i)<.14) continue;
      const rank=rt.p2l_mesh_draw_order?.(player.rig,i) ?? i;
      if(rank<top) continue;
      const margin=c.role==='mouth'?(touch?5:2.5)/scale:0;
      if(pointInMesh(player,i,x,y,margin)) {top=rank;chosen=c.id;}
    }
    return chosen;
  }
  return {controls:controls.map(({id,label,key,hint,parts,meshes})=>({id,label,key,hint,
    parameters:parts.map(p=>p.id), meshes:meshes.map(i=>player.meshIds[i])})),unbound,press,release,releaseAll,step,pick};
}

// This is also mounted over earlier exported index.html files in the Studio sandbox.
export function mountInteractionDock({body, canvas, views, setView, performance, action}) {
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-label','角色舞台');
  if (!document.querySelector('link[data-wallpaper-controls]')) {
    const sheet = document.createElement('link');
    sheet.rel = 'stylesheet';
    sheet.dataset.wallpaperControls = '';
    sheet.href = new URL('./controls.css', import.meta.url).href;
    document.head.append(sheet);
  }
  const dock = document.createElement('nav');
  dock.id = 'interaction-dock';
  dock.setAttribute('aria-label', '角色互动');
  const abort = new AbortController();
  function on(node, event, handler) { node.addEventListener(event, handler, {signal:abort.signal}); }
  const buttons = new Map();
  const group = document.createElement('div');
  group.className = 'gesture-group';
  if (body.controls.length) {
    const hint = document.createElement('span');
    hint.className = 'hold-hint';
    hint.textContent = '按住';
    group.append(hint);
  }
  for (const c of body.controls) {
    const b = document.createElement('button');
    b.type = 'button'; b.dataset.gesture = c.id;
    b.title = '按住' + (c.id === 'talk' ? '说话' : '抬起角色的' + c.label) + '，松开回位';
    b.setAttribute('aria-pressed', 'false');
    b.setAttribute('aria-keyshortcuts', c.key === 'Space' ? 'Space' : c.hint);
    const key = document.createElement('kbd'); key.textContent = c.hint;
    b.append(document.createTextNode(c.label), key); group.append(b); buttons.set(c.id, b);
  }
  const settings = document.createElement('div');
  settings.className = 'scene-settings';
  function menu(title, choices, changed) {
    const select = document.createElement('select');
    select.setAttribute('aria-label', title); select.title = title;
    for (const [id,name] of choices) select.add(new Option(name, id));
    on(select, 'change', () => changed(select.value, select));
    settings.append(select);
    return select;
  }
  const camera = menu('取景', views, setView);
  const shortcuts = performance.shortcuts || [];
  const shortcutButtons = new Map();
  for (const shortcut of shortcuts) {
    const b = document.createElement('button'), key = document.createElement('kbd');
    b.type = 'button'; b.dataset.shortcut = shortcut.id;
    if (shortcut.kind === 'pose') b.setAttribute('aria-pressed','false');
    key.textContent = shortcut.hint; b.append(shortcut.label, key);
    on(b, 'click', () => action(shortcut));
    settings.append(b); shortcutButtons.set(shortcut.id,b);
  }
  const names = {wave:'挥手',sway:'摆动',legkick:'踢腿',cheer:'欢呼',headtilt:'歪头',shy:'害羞',
    weightshift:'移换重心',softkneebend:'轻屈膝',fanflourish:'展扇',handfan:'执扇',
    blush:'脸红',stareyes:'星星眼',hearteyes:'爱心眼',tears:'泪光',idle:'待机',blink:'眨眼',nod:'点头',shake:'摇头',talk:'说话'};
  const displayName = item => names[item.name.toLowerCase().replace(/[ _-]/g,'')] || item.name;
  const motion = performance.actions.length && menu('播放动作', [
    ['', '动作…'], ...performance.actions.map(a => [a.id,displayName(a)])
  ], (id,select) => { if (id) action({kind:'motion', id}); select.value = ''; });
  const faceExpressions = performance.expressions.filter(a => !shortcuts.some(s => s.kind==='pose' && s.id===a.id));
  if (faceExpressions.length) menu('切换表情', [
    ['', '表情 · 自然'], ...faceExpressions.map(a => [a.id, displayName(a)])
  ], id => action({kind:'expression', id:id || null}));
  dock.append(group,settings);
  document.body.append(dock);
  const fromPointer = id => 'pointer-' + id;
  // Ignore the trailing native click from an already-handled canvas gesture.
  const directPointers = new Set(), consumed = new Map(), keyboard = new Map();
  function hold(ev, id, element) {
    if (!id || ev.button !== 0 || !body.press(id, fromPointer(ev.pointerId))) return;
    ev.preventDefault();
    if (element === canvas) canvas.focus({preventScroll:true});
    try { element.setPointerCapture(ev.pointerId); } catch { /* A cancelled pointer already ended. */ }
    if (element === canvas) directPointers.add(ev.pointerId);
  }
  for (const [id, button] of buttons) {
    on(button, 'pointerdown', ev => hold(ev,id,button));
    // Assistive technologies can activate buttons without a keyboard or pointer event.
    on(button, 'click', ev => {
      if (ev.detail !== 0 || keyboard.size) return;
      if (body.press(id,'assistive-'+id)) body.release('assistive-'+id);
    });
  }
  on(canvas, 'pointerdown', ev => {
    consumed.delete(ev.pointerId);
    hold(ev, body.pick(ev.clientX, ev.clientY, ev.pointerType === 'touch'), canvas);
  });
  function pointerEnd(ev) {
    if (directPointers.delete(ev.pointerId) && ev.type === 'pointerup') {
      consumed.set(ev.pointerId, {x:ev.clientX,y:ev.clientY,at:ev.timeStamp});
    }
    body.release(fromPointer(ev.pointerId));
  }
  on(window, 'pointerup', pointerEnd);
  on(window, 'pointercancel', pointerEnd);
  on(window, 'lostpointercapture', pointerEnd);
  on(canvas, 'click', ev => {
    let handled = false;
    for (const [id, last] of consumed) {
      if (ev.timeStamp - last.at < 600 &&
          Math.hypot(ev.clientX-last.x, ev.clientY-last.y) < 5 &&
          (ev.pointerId === id || ev.pointerId == null)) handled = true;
      if (handled || ev.timeStamp - last.at >= 600) consumed.delete(id);
    }
    if (!handled) action({kind:'hit',x:ev.clientX,y:ev.clientY});
  });
  const byKey = new Map(body.controls.map(c => [c.key,c.id]));
  const editable = node => node instanceof Element && node.closest('select,input,textarea,[contenteditable="true"]');
  on(window, 'keydown', ev => {
    if (ev.altKey || ev.metaKey || ev.ctrlKey || ev.isComposing || editable(ev.target)) return;
    const shortcut = shortcuts.find(s => s.key===ev.code);
    if (shortcut) {
      ev.preventDefault();
      if (!ev.repeat && !shortcutButtons.get(shortcut.id).disabled) action(shortcut);
      return;
    }
    if (ev.code==='Space' && !ev.target.closest?.('[data-gesture]') && ev.target.closest?.('button')) return;
    const onButton = ev.target.closest?.('[data-gesture]')?.dataset.gesture;
    const id = onButton && (ev.code === 'Space' || ev.code === 'Enter') ? onButton : byKey.get(ev.code);
    if (!id) return;
    ev.preventDefault();
    if (!ev.repeat && !keyboard.has(ev.code)) {
      keyboard.set(ev.code,id); body.press(id, 'key-'+ev.code);
    }
  });
  on(window,'keyup', ev => {
    if (keyboard.delete(ev.code)) { ev.preventDefault(); body.release('key-'+ev.code); }
  });
  function clear() {
    directPointers.clear(); consumed.clear(); keyboard.clear(); body.releaseAll();
  }
  on(window, 'blur', clear);
  return {
    display(active) {
      for (const [id,b] of buttons) b.setAttribute('aria-pressed',String(active.includes(id)));
    },
    showView(focus) { camera.value = focus; },
    showPoses(ids) {
      for (const s of shortcuts) if (s.kind==='pose') {
        const b=shortcutButtons.get(s.id), value=String(ids.has(s.id));
        if (b.getAttribute('aria-pressed')!==value) b.setAttribute('aria-pressed',value);
      }
    },
    setFixed(fixed) {
      for (const s of shortcuts) if (s.kind==='motion') shortcutButtons.get(s.id).disabled=fixed;
      if (motion) {motion.disabled = fixed; motion.title = fixed ? '取消固定姿态即可播放动作' : '播放动作';}
    },
    clear,
    dispose() { clear(); abort.abort(); dock.remove(); },
  };
}
