/* Isolated Studio adapter for authored moc3 packages. All assets load from this local model. */
"use strict";
(async function () {
  const canvas = document.querySelector("canvas");
  const progress = document.getElementById("progress");
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const emit = (data) => {
    if (window.parent !== window) parent.postMessage(data, "*");
  };
  const read = async (path) => {
    const response = await fetch(path);
    if (!response.ok) throw new Error("读取失败：" + path);
    return response;
  };
  try {
    const config = await (await read("cubism-view.json")).json();
    config.idle ??= null;
    const sdk = window.CubismStudioSDK;
    const core = window.Live2DCubismCore;
    if (!sdk || !core) throw new Error("无法载入本机 Cubism SDK");
    const gl = canvas.getContext("webgl", { alpha: true, premultipliedAlpha: true, antialias: true });
    if (!gl) throw new Error("当前浏览器无法创建 WebGL 上下文");
    canvas.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      progress.hidden = false;
      progress.textContent = "正在恢复图形上下文…";
    });
    canvas.addEventListener("webglcontextrestored", () => location.reload());
    sdk.CubismFramework.startUp();
    const binary = await (await read(config.moc)).arrayBuffer();
    sdk.CubismFramework.initialize(
      Math.max(64 * 1024 * 1024, Math.ceil((binary.byteLength * 4) / 65536) * 65536),
    );
    const moc = sdk.CubismMoc.create(binary, true);
    if (!moc) throw new Error("Cubism Core 无法打开此版本的模型");
    const model = moc.createModel();
    model.update();
    const indices = new Map();
    const parameters = [];
    for (let i = 0; i < model.getParameterCount(); i++) {
      const id = model.getParameterId(i).getString().s;
      indices.set(id, i);
      parameters.push({
        id,
        ...(config.parameters[id] || { name: id, group: "其他参数" }),
        min: model.getParameterMinimumValue(i),
        max: model.getParameterMaximumValue(i),
        default: model.getParameterDefaultValue(i),
      });
    }
    // Fit the neutral, visible artwork; commercial model canvas padding can be very large.
    const bounds = { left: Infinity, right: -Infinity, top: -Infinity, bottom: Infinity };
    for (let i = 0; i < model.getDrawableCount(); i++) {
      if (model.getDrawableOpacity(i) < 0.04 || !model.getDrawableDynamicFlagIsVisible(i)) continue;
      const p = model.getDrawableVertexPositions(i);
      for (let j = 0; j < p.length; j += 2) {
        bounds.left = Math.min(bounds.left, p[j]);
        bounds.right = Math.max(bounds.right, p[j]);
        bounds.top = Math.max(bounds.top, p[j + 1]);
        bounds.bottom = Math.min(bounds.bottom, p[j + 1]);
      }
    }
    if (!(bounds.right > bounds.left && bounds.top > bounds.bottom)) throw new Error("模型没有可见网格");
    // Transfer the measured excursion about the neutral silhouette into Cubism units.
    // This keeps the head camera independent of the extra room for a waving sleeve.
    let performanceWidth = 1, performanceHeight = 1;
    if (config.performanceFrame?.neutral_bounds?.length === 4 && config.performanceFrame.bounds?.length === 4) {
      const [l,t,r,b] = config.performanceFrame.neutral_bounds;
      const [left,top,right,bottom] = config.performanceFrame.bounds;
      if ([l,t,r,b,left,top,right,bottom].every(Number.isFinite) && r>l && b>t) {
        performanceWidth = Math.max(1, (l+r-2*left)/(r-l), (2*right-l-r)/(r-l));
        performanceHeight = Math.max(1, (t+b-2*top)/(b-t), (2*bottom-t-b)/(b-t));
      }
    }
    const renderer = new sdk.Renderer();
    const masks = model.getDrawableMasks(),
      maskCounts = model.getDrawableMaskCounts();
    const maskSets = new Set();
    for (let i = 0; i < maskCounts.length; i++) {
      if (maskCounts[i])
        maskSets.add(
          Array.from(masks[i])
            .sort((a, b) => a - b)
            .join(","),
        );
    }
    renderer.initialize(model, Math.max(1, Math.ceil(maskSets.size / 32)));
    renderer.setClippingMaskBufferSize(512);
    renderer.startUp(gl);
    renderer.setIsPremultipliedAlpha(true);
    for (const [slot, src] of config.textures.entries()) {
      progress.textContent = "载入原画贴图 " + (slot + 1) + " / " + config.textures.length;
      const bitmap = await createImageBitmap(await (await read(src)).blob(), {
        premultiplyAlpha: "premultiply",
      });
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
      bitmap.close();
      renderer.bindTexture(slot, tex);
    }
    const loadBinary = async (path, type) => {
      if (!path) return null;
      const buf = await (await read(path)).arrayBuffer();
      return type.create(buf, buf.byteLength);
    };
    const raw = config.physics ? await (await read(config.physics)).arrayBuffer() : null;
    const physics = raw ? sdk.CubismPhysics.create(raw, raw.byteLength) : null;
    const structure = inspectCubism(model,config,raw ? JSON.parse(new TextDecoder().decode(raw)) : null,parameters,canvas,emit);
    let capture=null, lastCapture=0;
    const filters = new Map();
    function drive(id,value,dt) {
      const i=indices.get(id);
      if(i===undefined || !Number.isFinite(value)) return;
      const p=parameters[i];
      const tau=/^Param(Skel|Leg)/.test(id)?.19:/^Param(Body|Arm)/.test(id)?.145:/Open|EyeBall/.test(id)?.032:.068;
      const next=clamp(value,p.min,p.max);
      const current=next+((filters.get(id)??p.default)-next)*Math.exp(-dt/tau);
      filters.set(id,current);
      model.setParameterValueByIndex(i,current);
    }
    const pose = await loadBinary(config.pose, sdk.CubismPose);
    const motions = new Map();
    for (const clip of config.clips) {
      const motion = await loadBinary(clip.path, sdk.CubismMotion);
      const ids = (name) => {
        const vector = new sdk.csmVector();
        for (const id of config.groups[name] || [])
          if (indices.has(id)) vector.pushBack(model.getParameterId(indices.get(id)));
        return vector;
      };
      motion.setEffectIds(ids("EyeBlink"), ids("LipSync"));
      if (clip.id === config.idle) motion.setLoop(true);
      motions.set(clip.id, motion);
    }
    const manager = new sdk.CubismMotionManager();
    const expressions = new Map(config.expressions.map((x) => [x.id, { ...x, weight: 0, on: false }]));
    const moods = new Set(config.moods || []);
    const facialClips = new Set(config.facialClips || []);
    function setExpression(expr, enabled) {
      if (enabled && moods.has(expr.id)) {
        for (const other of expressions.values()) {
          if (other !== expr && moods.has(other.id)) {
            clearTimeout(other.timeout);
            other.on = false;
          }
        }
      }
      expr.on = enabled;
    }
    const manual = new Map();
    const mouthIndex = indices.get("ParamMouthOpenY");
    const mouth = parameters[mouthIndex];
    let audition = null;
    // A short, silent lip check from closed to partial openings, full Ah,
    // and back. Do not write over face tracking or a saved slider setting.
    const syllables = [[0,0],[.16,.12],[.37,.47],[.55,.16],[.70,0],[.91,.82],
      [1.08,.54],[1.27,.17],[1.39,.36],[1.57,0],[1.81,.10],[2.13,1],[2.46,1],[2.93,0],[3.1,0]];
    function sampleMouth(dt) {
      if (audition === null) return;
      audition += dt;
      const right = syllables.findIndex(([t]) => t > audition);
      if (capture || right < 1) {
        audition = null;
        sync();
        return;
      }
      const [a,x] = syllables[right - 1], [b,y] = syllables[right];
      const t = .5 - .5 * Math.cos(Math.PI * (audition - a) / (b - a));
      const level = x + (y-x) * t;
      const span = Math.min(1, mouth.max) - mouth.default;
      model.setParameterValueByIndex(mouthIndex, mouth.default + level * span);
    }
    let clipId = null,
      tracking = true,
      freezeMotion = false,
      framing = "model",
      zoom = 1,
      viewX = 0,
      viewY = 0;
    const startClip = (id) => {
      if (!motions.has(id)) {
        manager.stopAllMotions();
        clipId = null;
        return;
      }
      // Authored performances include facial acting. Release any latched
      // stock mood with its own fade; leave accessories and user sliders alone.
      if (facialClips.has(id)) {
        for (const key of moods) {
          const expr = expressions.get(key);
          if (!expr) continue;
          clearTimeout(expr.timeout);
          expr.on = false;
        }
      }
      manager.startMotionPriority(motions.get(id), false, 3);
      clipId = id;
    };
    startClip(config.idle);
    const target = { x: 0, y: 0, active: false },
      look = { x: 0, y: 0 };
    let replayingCursor=false;
    canvas.addEventListener("pointermove", (e) => {
      if(replayingCursor)return;
      const rect = canvas.getBoundingClientRect();
      target.x = clamp((2 * (e.clientX - rect.left)) / Math.max(rect.width, 1) - 1, -1, 1);
      target.y = clamp(1 - (2 * (e.clientY - rect.top)) / Math.max(rect.height, 1), -1, 1);
      target.active = true;
    });
    const release = () => {
      target.x = 0;
      target.y = 0;
      target.active = false;
    };
    for(const event of ["pointerleave","pointercancel"])canvas.addEventListener(event,()=>{
      if(!replayingCursor)release();
    });
    const publicState = () => ({
      type: "cubism-state",
      clip: clipId,
      expressions: [...expressions.values()].filter((x) => x.on).map((x) => x.id),
      tracking,
      zoom,
      framing,
      audition: audition !== null,
      manual: Object.fromEntries(manual),
    });
    const caps = {
      kind: "cubism",
      exposureProbe:true,
      detailFrame: true,
      mouthCheck: !!mouth && Math.min(1,mouth.max) > mouth.default,
      performanceWidth,performanceHeight,
      parts:structure.parts, meshes:structure.meshes, chains:structure.chains,
      inputs:config.inputs || [],
      bendCurve:config.bendCurve,
      parameters,
      clips: config.clips.map(({ id, name, seconds }) => ({ id, name, seconds })),
      expressions: config.expressions.map(({ id, name }) => ({ id, name })),
      physics: config.physicsGroups || 0,
      textures: config.textures.length,
      drawables: model.getDrawableCount(),
      idle: config.idle || null,
      bindings: config.bindings || [],
    };
    function sync() {
      emit(publicState());
    }
    function reset() {
      audition = null;
      manual.clear(); filters.clear();
      for (const x of expressions.values()) x.on = false;
      tracking = true;
      freezeMotion = false;
      framing = "model";
      zoom = 1;
      viewX = 0;
      viewY = 0;
      release();
      startClip(config.idle);
    }
    const bindings = config.bindings || [],
      down = new Set(),
      engaged = new Map();
    function trigger(binding, on) {
      if (binding.kind === "clear" && on) for (const expr of expressions.values()) expr.on = false;
      if (binding.kind === "clip" && on) startClip(binding.id);
      if (binding.kind === "expression" && expressions.has(binding.id)) {
        const expr = expressions.get(binding.id);
        if (binding.hold) setExpression(expr, on);
        else if (on) setExpression(expr, !expr.on);
        if (on && expr.on && binding.seconds > 0) {
          clearTimeout(expr.timeout);
          expr.timeout = setTimeout(() => {
            expr.on = false;
            sync();
          }, binding.seconds * 1000);
        }
      }
      sync();
    }
    function key(code, pressed) {
      const alias = {
        ControlLeft: "LeftControl",
        ControlRight: "RightControl",
        ShiftLeft: "LeftShift",
        ShiftRight: "RightShift",
        AltLeft: "LeftAlt",
        AltRight: "RightAlt",
        Space: "Space",
      };
      const name = alias[code] || code.replace(/^Key/, "").replace(/^(Digit|Numpad)([0-9])$/, "N$2");
      if (pressed) down.add(name);
      else down.delete(name);
      let handled = false;
      for (const b of bindings) {
        if (!b.keys.includes(name)) continue;
        handled = true;
        const active = b.keys.every((k) => down.has(k));
        if (active && !engaged.has(b)) {
          engaged.set(b, true);
          trigger(b, true);
        }
        if (!active && engaged.delete(b) && b.hold) trigger(b, false);
      }
      return handled;
    }
    function clearKeys() {
      for (const b of engaged.keys()) if (b.hold) trigger(b, false);
      engaged.clear();
      down.clear();
    }
    canvas.addEventListener("pointerdown", (e) => {
      canvas.focus({ preventScroll: true });
      canvas.setPointerCapture(e.pointerId);
      key(e.button === 2 ? "RightMouseButton" : "LeftMouseButton", true);
    });
    canvas.addEventListener("pointerup", (e) =>
      key(e.button === 2 ? "RightMouseButton" : "LeftMouseButton", false),
    );
    canvas.addEventListener("pointercancel", clearKeys);
    window.addEventListener("blur", clearKeys);
    for (const event of ["keydown", "keyup"])
      window.addEventListener(event, (e) => {
        if (!e.repeat && key(e.code, event === "keydown")) e.preventDefault();
      });
    function blinkCenter(id, width, height) {
      const index = indices.get(id);
      if (index === undefined) return null;
      const saved = model.getParameterValueByIndex(index);
      const opened = Math.min(1, model.getParameterMaximumValue(index));
      const closed = model.getParameterMinimumValue(index);
      if (opened <= closed) return null;
      const surfaces = [], centers = [];
      try {
        model.setParameterValueByIndex(index, opened);
        model.update();
        for (let d = 0; d < model.getDrawableCount(); d++) {
          const opacity = model.getDrawableOpacity(d);
          if (opacity > .15 && model.getDrawableDynamicFlagIsVisible(d))
            surfaces.push([d, new Float32Array(model.getDrawableVertexPositions(d)), opacity]);
        }
        model.setParameterValueByIndex(index, closed);
        model.update();
        for (const [d, rest, opacity] of surfaces) {
          const next = model.getDrawableVertexPositions(d);
          let l=Infinity, r=-Infinity, b=Infinity, t=-Infinity, move=0;
          for (let i=0; i<rest.length; i+=2) {
            const x=rest[i], y=rest[i+1];
            l=Math.min(l,x); r=Math.max(r,x); b=Math.min(b,y); t=Math.max(t,y);
            move=Math.max(move,Math.hypot(x-next[i],y-next[i+1]));
          }
          if (r-l>width*.28 || t-b>height*.10 || !Number.isFinite(l)) continue;
          if (move>width*.001 || Math.abs(model.getDrawableOpacity(d)-opacity)>.2)
            centers.push([(l+r)/2,(b+t)/2]);
        }
      } finally {
        model.setParameterValueByIndex(index,saved);
        model.update();
      }
      if (!centers.length) return null;
      const middle = axis => {
        const a=centers.map(p=>p[axis]).sort((u,v)=>u-v);
        return (a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])/2;
      };
      return [middle(0),middle(1)];
    }
    function frameHead(close = false) {
      const w=bounds.right-bounds.left, h=bounds.top-bounds.bottom;
      const cw=canvas.clientWidth,ch=canvas.clientHeight;
      if (!cw || !ch) return false;
      const axes=['ParamAngleX','ParamAngleY','ParamAngleZ','ParamEyeBallX','ParamEyeBallY']
        .map(id=>indices.get(id)).filter(i=>i!==undefined);
      const saved=axes.map(i=>model.getParameterValueByIndex(i));
      try {
        for (const i of axes) model.setParameterValueByIndex(i,model.getParameterDefaultValue(i));
        model.update();
        const left=blinkCenter('ParamEyeLOpen',w,h), right=blinkCenter('ParamEyeROpen',w,h);
        if (left && right) {
          const span=Math.abs(left[0]-right[0]);
          if (span>w*.012 && span<w*.55 && Math.abs(left[1]-right[1])<span*.65) {
            const natural=Math.min(cw/w,ch/h)*.93;
            const across = close ? 2.8 : 4.2, tall = close ? 2.35 : 4.6;
            zoom=clamp(Math.min(cw/(across*span),ch/(tall*span))/natural,1,32);
            viewX=(left[0]+right[0]-bounds.left-bounds.right)/w;
            viewY=(left[1]+right[1]-bounds.bottom-bounds.top-(close ? .48 : 1.25)*span)/h;
            canvas.dataset.headAnchor='bilateral blink';
            canvas.dataset.eyeSeparationPx=(span*natural*zoom).toFixed(2);
            return true;
          }
        }
        delete canvas.dataset.eyeSeparationPx;
        canvas.dataset.headAnchor='gaze';
        return frameGaze();
      } finally {
        axes.forEach((i,n)=>model.setParameterValueByIndex(i,saved[n]));
        model.update();
      }
    }
    function frameGaze() {
      const index = indices.get("ParamEyeBallX");
      if (index === undefined) return false;
      const original = model.getParameterValueByIndex(index);
      const w=bounds.right-bounds.left, h=bounds.top-bounds.bottom, neutral=[];
      const eyes={l:Infinity,r:-Infinity,b:Infinity,t:-Infinity};
      try {
        model.setParameterValueByIndex(index,model.getParameterDefaultValue(index));
        model.update();
        for(let d=0;d<model.getDrawableCount();d++) if(model.getDrawableOpacity(d)>.15 && model.getDrawableDynamicFlagIsVisible(d))
          neutral.push([d,new Float32Array(model.getDrawableVertexPositions(d))]);
        model.setParameterValueByIndex(index,model.getParameterMaximumValue(index));
        model.update();
        for(const [d,rest] of neutral) {
          const next=model.getDrawableVertexPositions(d);
          let moved=0,l=Infinity,r=-Infinity,b=Infinity,t=-Infinity;
          for(let i=0;i<rest.length;i+=2) {
            const x=rest[i], y=rest[i+1];
            moved=Math.max(moved,Math.hypot(x-next[i],y-next[i+1]));
            l=Math.min(x,l);r=Math.max(x,r);b=Math.min(y,b);t=Math.max(y,t);
          }
          if (moved<w*.00045 || r-l>w*.40 || t-b>h*.12) continue;
          eyes.l=Math.min(eyes.l,l);eyes.r=Math.max(eyes.r,r);
          eyes.b=Math.min(eyes.b,b);eyes.t=Math.max(eyes.t,t);
        }
      } finally {
        model.setParameterValueByIndex(index,original);model.update();
      }
      const span=eyes.r-eyes.l, cw=canvas.clientWidth, ch=canvas.clientHeight;
      if (!(span>w*.015 && span<w*.70 && cw && ch)) return false;
      const natural=Math.min(cw/w,ch/h)*.93;
      zoom=clamp(Math.min(cw/(span*3.0),ch/(span*3.2))/natural,1,24);
      viewX=(eyes.l+eyes.r-bounds.left-bounds.right)/w;
      viewY=(eyes.b+eyes.t-bounds.bottom-bounds.top-span*.9)/h;
      return true;
    }
    // Fit the selected paint once. Tracking the box every frame would
    // cancel the motion the artist is trying to inspect.
    function frameMesh(id) {
      const ids=new Set(Array.isArray(id)?id:[id]);
      let l=Infinity,r=-Infinity,b=Infinity,t=-Infinity;
      for(const [i,mesh] of structure.meshes.entries()){
        if(!ids.has(mesh.id))continue;
        const pos=model.getDrawableVertexPositions(i);
        for(const j of model.getDrawableVertexIndices(i)){
          const x=pos[j*2],y=pos[j*2+1];
          l=Math.min(l,x);r=Math.max(r,x);b=Math.min(b,y);t=Math.max(t,y);
        }
      }
      const w=bounds.right-bounds.left,h=bounds.top-bounds.bottom;
      const cw=canvas.clientWidth,ch=canvas.clientHeight;
      if(!(r>l && t>b && cw && ch))return;
      const natural=Math.min(cw/w,ch/h)*.93;
      zoom=clamp(.75*Math.min(cw/(r-l),ch/(t-b))/natural,1,32);
      viewX=(l+r-bounds.left-bounds.right)/w;
      viewY=(b+t-bounds.bottom-bounds.top)/h;
      framing="mesh";
      sync();
    }
    let exposure=null;
    function finishExposure(value){
      emit({type:"mesh-exposure",id:exposure.id,ticket:exposure.ticket,...value});
      exposure=null;
    }
    function readExposure(now) {
      const item=exposure;
      if(!item || now<item.next)return;
      try{
        if(!item.probe){
          item.probe=structure.exposure(item.id,draw,480);
          item.start=now;
        }
        item.probe.sample(item.count++,matrix.getArray());
        item.next=now+100;
        const elapsed=now-item.start;
        if(elapsed>=5000) {
          const result=item.probe.report(true);
          finishExposure({...result,elapsed});
        } else {
          emit({type:"mesh-exposure",id:item.id,ticket:item.ticket,status:"sampling",elapsed});
        }
      }catch(err){
        finishExposure({status:"error",message:err.message});
      }finally{
        draw();
      }
    }
    window.addEventListener("message", (evt) => {
      if (evt.source !== window.parent || !evt.data || evt.data.type !== "cubism-control") return;
      const { kind, id, value } = evt.data;
      if(exposure && ["structure","frame-mesh","frame","zoom","reset","exposure","cancel-exposure"].includes(kind))
        finishExposure({status:"cancelled"});
      if(kind==="exposure"){
        frameMesh(id);
        exposure={id,ticket:value,count:0,next:0};
        return;
      }
      if (kind === "structure") return structure.select(value);
      if (kind === "frame-mesh") return frameMesh(id);
      if (kind === "probe") return structure.probe(id);
      if (kind === "backdrop") {document.body.dataset.backdrop=id; return;}
      if (kind === "margin" && Number.isFinite(value?.width) && Number.isFinite(value?.height)) {
        performanceWidth=Math.max(performanceWidth,value.width);
        performanceHeight=Math.max(performanceHeight,value.height);
        return;
      }
      if(kind==="cursor" && Number.isFinite(value?.x) && Number.isFinite(value?.y)){
        if(!replayingCursor){
          replayingCursor=tracking=freezeMotion=true;
          if(clipId!==config.idle)startClip(config.idle);
          manual.clear();filters.clear();look.x=look.y=0;
        }
        Object.assign(target,{active:true,x:clamp(value.x,-1,1),y:clamp(value.y,-1,1)});
        return;
      }
      if (kind === "turn") {
        if(replayingCursor){
          replayingCursor=tracking=false;
          release();filters.clear();look.x=look.y=0;
        }
        freezeMotion=evt.data.fixed===true;
        for (const axis of ["ParamAngleX","ParamBodyAngleX","ParamBodyAngleZ","ParamSkelWeight"]) {
          const v=evt.data.face?.[axis],p=parameters[indices.get(axis)];
          if (freezeMotion && p && Number.isFinite(v)) manual.set(axis,clamp(v,p.min,p.max));
          else manual.delete(axis);
        }
        return;
      }
      if (kind === "capture") {
        if (value && !capture) {manual.clear();filters.clear();release();sync();}
        if (!value) {filters.clear(); release();}
        capture=value;lastCapture=performance.now();return;
      }
      if (kind === "key") {
        key(id, value === true);
        return;
      }
      if (kind === "release-keys") {
        clearKeys();
        return;
      }
      if (kind === "audition" && caps.mouthCheck) {
        audition = !capture && audition === null ? 0 : null;
      } else if (kind === "parameter" && indices.has(id)) {
        if (id === "ParamMouthOpenY") audition = null;
        if (value === null) manual.delete(id);
        else if (Number.isFinite(value)) {
          const p = parameters[indices.get(id)];
          manual.set(id, clamp(value, p.min, p.max));
        }
      } else if (kind === "expression" && expressions.has(id))
        setExpression(expressions.get(id), !expressions.get(id).on);
      else if (kind === "clip") startClip(motions.has(id) ? id : config.idle);
      else if (kind === "reset") reset();
      else if (kind === "tracking") {
        tracking = value === true;filters.clear();
        release();
      } else if (kind === "hold") freezeMotion = value === true;
      else if (kind === "frame" && ["model","head","half","face"].includes(id)) {
        framing=id;
        zoom=1;viewX=0;viewY=0;
        // Preserve the neutral top margin when switching to the waist-up
        // framing. A smaller offset can crop the crown during a nod.
        if(id==="half"){zoom=1.8;viewY=1-1/zoom;}
        if((id==="head" || id==="face") && !frameHead(id==="face")) { zoom=3.3;viewY=(1-1/zoom)*.8; }
      } else if (kind === "zoom" && Number.isFinite(value)) {
        framing="zoom";
        viewX=0;
        zoom = clamp(value, 1, 4);
        viewY = (1 - 1 / zoom) * 0.8;
      } else return;
      sync();
    });
    const matrix = new sdk.CubismMatrix44();
    function draw() {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(canvas.clientWidth * ratio)),
        height = Math.max(1, Math.round(canvas.clientHeight * ratio));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      const w = bounds.right - bounds.left,
        h = bounds.top - bounds.bottom;
      const normal = Math.min(width / w, height / h) * 0.93;
      let scale = normal * zoom, centreY = viewY;
      if (framing === "half" && facialClips.size && config.performanceFrame) {
        // Keep the crown and the outermost point of a gesture in a fixed frame.
        scale = Math.min(scale, .956 * width / (w * performanceWidth));
        centreY = Math.max(0, 1 - normal / scale);
      } else if (framing === "model") {
        scale = Math.min(scale, .97 * width / (w * performanceWidth), .97 * height / (h * performanceHeight));
      }
      const mx = (2 * scale) / width,
        my = (2 * scale) / height;
      const m = matrix.getArray();
      m[0] = mx;
      m[5] = my;
      m[12] = -mx * ((bounds.left + bounds.right) / 2 + (viewX * w) / 2);
      m[13] = -my * ((bounds.top + bounds.bottom) / 2 + (centreY * h) / 2);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, width, height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      renderer.setRenderState(null, [0, 0, width, height]);
      renderer.setMvpMatrix(matrix);
      renderer.drawModel();
      structure.paint(m);
    }
    let previous = 0,
      handle = 0;
    function tick(now) {
      handle = 0;
      if (document.hidden || gl.isContextLost()) return;
      const dt = previous ? Math.min(0.05, (now - previous) / 1000) : 1 / 60;
      previous = now;
      for (const [i, p] of parameters.entries()) model.setParameterValueByIndex(i, p.default);
      if (manager.isFinished() && clipId !== config.idle) {
        startClip(config.idle);
        sync();
      }
      if (!freezeMotion) manager.updateMotion(model, dt);
      if (capture && now-lastCapture>650) {capture=null;filters.clear();release();}
      const ease = 1 - Math.exp(-dt * 24);
      look.x += (target.x - look.x) * ease;
      look.y += (target.y - look.y) * ease;
      if (capture) {
        for(const [id,value] of Object.entries(capture)) drive(id,value,dt);
      } else if (tracking && (!clipId || clipId===config.idle) &&
        (target.active || Math.abs(look.x)+Math.abs(look.y)>.001 || filters.size)) {
        for (const [id, n] of [
          ["ParamAngleX", look.x],
          ["ParamAngleY", look.y],
          ["ParamEyeBallX", look.x],
          ["ParamEyeBallY", look.y],
          ["ParamBodyAngleX", look.x * 0.88],
          ["ParamBodyAngleY", look.y * (config.coordinatedMotion ? .96 : .31)],
          ["ParamBodyAngleZ", look.x * 0.24],
          ["ParamBodyLean", look.y * (config.coordinatedMotion ? 1 : .16)],
          ["ParamSkelWeight", look.x * 0.13],
        ]) {
          if (!indices.has(id)) continue;
          const i = indices.get(id),
            p = parameters[i],
            range = config.tracking[id] || [p.min, p.max];
          drive(id,p.default+Math.abs(n)*(range[n<0?0:1]-p.default),dt);
        }
      }
      if (!target.active && !capture && [...filters].every(([id,v])=>
          Math.abs(v-parameters[indices.get(id)].default)<.002)) filters.clear();
      for (const expr of expressions.values()) {
        const fade = expr.on ? (expr.FadeInTime ?? 0.2) : (expr.FadeOutTime ?? 0.2);
        expr.weight = clamp(expr.weight + ((expr.on ? 1 : -1) * dt) / Math.max(0.016, fade), 0, 1);
        if (!expr.weight) continue;
        for (const v of expr.values) {
          const i = indices.get(v.id);
          if (i === undefined) continue;
          const current = model.getParameterValueByIndex(i);
          const next =
            v.blend === "Multiply"
              ? current * v.value
              : v.blend === "Overwrite"
                ? v.value
                : current + v.value;
          model.setParameterValueByIndex(i, current + (next - current) * expr.weight);
        }
      }
      const overrides = () => {
        for (const [id, v] of manual) model.setParameterValueByIndex(indices.get(id), v);
      };
      overrides();
      if (physics) physics.evaluate(model, dt);
      if (pose) pose.updateParameters(model, dt);
      overrides();
      sampleMouth(dt);
      model.update();
      draw();
      if(exposure)readExposure(now);
      if (canvas.dataset.ready !== "yes") {
        canvas.dataset.parameterCount = String(parameters.length);
        canvas.dataset.drawableCount = String(model.getDrawableCount());
        if (typeof model.getPartCount === "function") canvas.dataset.partCount = String(model.getPartCount());
        canvas.dataset.ready = "yes";
        progress.hidden = true;
        emit({ type: "live2d-controls-ready", capabilities: caps });
        sync();
      }
      handle = requestAnimationFrame(tick);
    }
    function schedule() {
      if (!document.hidden && !handle) {
        previous = 0;
        handle = requestAnimationFrame(tick);
      }
    }
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        cancelAnimationFrame(handle);
        handle = 0;
      } else schedule();
    });
    schedule();
  } catch (e) {
    progress.hidden = false;
    progress.textContent = "原生模型试玩失败 · " + e.message;
    console.error(e);
    emit({ type: "cubism-load-error", message: progress.textContent });
  }
})();
