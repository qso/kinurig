// Observe the instance already running the published wallpaper. Inputs come only
// from Playwright's mouse. No parameter, animation, expression or clock is set here.
async () => {
  const {P2LPlayer} = await import("./p2l.js");
  const original = P2LPlayer.prototype.update;
  const probe = window.wallpaperObservation = {time:0, player:null, click:null};
  let rt, rig, scratch, expressionTable, clipTable, textureMeshes, extents, params;
  const hotIds = ["ParamAngleX","ParamAngleY","ParamAngleZ","ParamEyeBallX","ParamEyeBallY",
    "ParamBodyAngleX","ParamBodyAngleY","ParamBodyAngleZ","ParamBodyLean"];
  const norm = s => s.toLowerCase().replace(/[^a-z0-9]/g, "");
  function named(player, ids, read) {
    return ids.map((id,i) => ({id, name:read ? player.string(read(rig,i)) : id}));
  }
  function track(index) {
    if (!rt.p2l_layer_state || !rt.p2l_layer_state(rig,index,scratch,scratch+4,scratch+8,scratch+12)) return null;
    const view=new DataView(rt.memory.buffer), i=view.getInt32(scratch,true);
    return {id:clipTable[i]?.id ?? null, time:view.getFloat32(scratch+4,true)};
  }
  function playingExpressions() {
    if (!rt.p2l_expressions_playing) return [];
    const n=rt.p2l_expressions_playing(rig,scratch+32,expressionTable.length);
    return Array.from(new Uint32Array(rt.memory.buffer,scratch+32,Math.min(n,expressionTable.length)), i=>expressionTable[i]?.id).filter(Boolean);
  }
  function artwork() {
    return Object.fromEntries(textureMeshes.map(m=>[m.id,rt.p2l_mesh_opacity(rig,m.index)]));
  }
  function begin(event) {
    const base=track(0);
    probe.click={
      actual_area:probe.player.hitTest(event.clientX,event.clientY),
      at:[event.clientX,event.clientY], elapsed:0, base_id:base?.id, last_base_time:base?.time ?? 0,
      base_continuous:true, base_advance_s:0, base_under_overlay:false,
      overlays:{}, expressions:[], initial_opacity:artwork(), opacity_increase:{}, param_peaks:{},
      released:false, overlay_now:null, expressions_now:[],
    };
  }
  function watchClick(dt) {
    const c=probe.click;
    if (!c) return;
    c.elapsed+=dt;
    const base=track(0), top=track(1);
    if (!base?.id || base.id!==c.base_id) c.base_continuous=false;
    if (base?.id && base.id===c.base_id) {
      const delta=base.time-c.last_base_time;
      const period=clipTable.find(item=>item.id===base.id)?.seconds || 0;
      c.base_advance_s+=Math.max(0,delta<-.05 ? delta+period : delta);
      c.last_base_time=base.time;
    }
    c.overlay_now=top?.id ?? null;
    if (top?.id) {
      c.base_under_overlay ||= Boolean(base?.id && base.id===c.base_id);
      c.overlays[top.id]=Math.max(top.time,c.overlays[top.id] || 0);
    }
    c.expressions_now=playingExpressions();
    for (const id of c.expressions_now) if (!c.expressions.includes(id)) c.expressions.push(id);
    const values=probe.player.parameterValues();
    for (const [id,i] of params) if (/^ParamExpr/i.test(id)) c.param_peaks[id]=Math.max(c.param_peaks[id] || 0,values[i]);
    for (const m of textureMeshes) c.opacity_increase[m.id]=Math.max(c.opacity_increase[m.id] || 0,
      rt.p2l_mesh_opacity(rig,m.index)-c.initial_opacity[m.id]);
    c.released=!c.overlay_now && !c.expressions_now.length && c.elapsed>.8;
  }
  function init(p) {
    probe.player=p;
    rt=p.rt;rig=p.rig;
    const size=32+4*Math.max(1,p.expressions.length);
    scratch=rt.p2l_alloc(size);
    clipTable=named(p,p.clips,rt.p2l_clip_name);
    for (const [i,c] of clipTable.entries()) {
      if (rt.p2l_clip_info?.(rig,i,scratch,scratch+4,scratch+8,scratch+12,scratch+16)) c.seconds=new DataView(rt.memory.buffer).getFloat32(scratch,true);
    }
    expressionTable=named(p,p.expressions,rt.p2l_expression_name);
    const exprParams=p.parameters.filter(id=>/^ParamExpr/i.test(id));
    textureMeshes=p.meshIds.flatMap((id,i)=>{
      const name=rt.p2l_mesh_name?p.string(rt.p2l_mesh_name(rig,i)):id;
      const parameter=exprParams.find(param=>norm(name).includes(norm(param.slice(9))));
      return parameter && rt.p2l_mesh_opacity ? [{id,name,index:i,parameter}] : [];
    });
    params=p.parameters.map((id,i)=>[id,i]).filter(([id])=>hotIds.includes(id) || /^ParamExpr/i.test(id));
    extents=Object.fromEntries(p.parameterRanges().filter(r=>hotIds.includes(r.id)).map(r=>[r.id,[r.min,r.max]]));
    p.canvas.addEventListener("click",begin,true);
    probe.meta=()=>({
      canvas:[p.width,p.height], clips:clipTable, expressions:expressionTable, ranges:extents,
      hit_areas:named(p,p.hitAreas,rt.p2l_hit_area_name), available_features:p.advancedFeatures,
      texture_meshes:textureMeshes.map(({id,name,parameter})=>({id,name,parameter})),
      has_layer_state:Boolean(rt.p2l_layer_state), has_expression_state:Boolean(rt.p2l_expressions_playing),
    });
    probe.stop=()=>{P2LPlayer.prototype.update=original;p.canvas.removeEventListener("click",begin,true);rt.p2l_dealloc(scratch,size);};
  }
  P2LPlayer.prototype.update=function(dt) {
    const result=original.call(this,dt);
    if (!probe.player && this.canvas===document.querySelector('#character-canvas')) init(this);
    if (probe.player===this) {probe.time+=dt;watchClick(dt);}
    return result;
  };
  probe.snapshot=()=>{
    const values=probe.player.parameterValues();
    return {time:probe.time, parameters:Object.fromEntries(params.filter(([id])=>hotIds.includes(id)).map(([id,i])=>[id,values[i]])),
      scene:[...document.querySelectorAll('.scene-layer')].map(el=>{
        const s=getComputedStyle(el), transform=s.transform==="none"?new DOMMatrix():new DOMMatrix(s.transform);
        return {path:decodeURIComponent(new URL(el.currentSrc || el.src,location.href).pathname.slice(1)), x:transform.e, y:transform.f,
          loaded:el.tagName==="VIDEO"?el.readyState>=2:el.complete && el.naturalWidth>0};
      })};
  };
  // Choose a point safely inside the runtime's actual hit area, even while the
  // model is moving. Sampling the area avoids assuming the character's screen position.
  probe.hitPoint=id=>{
    const p=probe.player, r=p.canvas.getBoundingClientRect(), points=[];
    const step=Math.max(5,Math.min(r.width,r.height)/70);
    for(let y=r.top+2;y<r.bottom;y+=step) for(let x=r.left+2;x<r.right;x+=step) {
      if(p.hitTest(x,y)===id) points.push([x,y]);
    }
    if (!points.length) return null;
    if (id===null) return points[0];
    const [cx,cy]=points.reduce(([a,b],[x,y])=>[a+x/points.length,b+y/points.length],[0,0]);
    points.sort((a,b)=>Math.hypot(a[0]-cx,a[1]-cy)-Math.hypot(b[0]-cx,b[1]-cy));
    return points.find(([x,y])=>[[step,0],[-step,0],[0,step],[0,-step]].every(([dx,dy])=>p.hitTest(x+dx,y+dy)===id)) || points[0];
  };
}
