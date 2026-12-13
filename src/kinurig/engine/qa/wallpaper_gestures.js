// Observe the already-rendering MIT player. Read vertices after each real update;
// only the public wallpaper UI receives inputs and changes the pose.
(independentMeshes = []) => {
  const player = wallpaperObservation.player, rt = player.rt, rig = player.rig;
  const groups = ["talk", "arm-left", "arm-right", "leg-left", "leg-right"];
  const empty = () => ({p95_px:0, max_px:0, opacity_delta:0});
  function groupFor(text) {
    if (/mouth|lip|tongue|teeth|嘴|舌|唇/i.test(text)) return "talk";
    const left = /left|左/i.test(text) || /(?:[a-z_ -])L(?:\d|[_. -]|$)|(?:^|[_. -])l(?:\d|[_. -]|$)/.test(text);
    const right = /right|右/i.test(text) || /(?:[a-z_ -])R(?:\d|[_. -]|$)|(?:^|[_. -])r(?:\d|[_. -]|$)/.test(text);
    const side = left ? "left" : right ? "right" : null;
    if (!side) return null;
    if (/arm(?!ent)|sleeve|hand|elbow|wrist|腕|袖|臂|手/i.test(text)) return "arm-"+side;
    if (/leg|knee|foot|shoe|boot|thigh|shin|ankle|腿|膝|靴|足|脚/i.test(text)) return "leg-"+side;
    return null;
  }
  const candidates = player.meshIds.flatMap((id,index) => {
    const name = rt.p2l_mesh_name ? player.string(rt.p2l_mesh_name(rig,index)) : id;
    const group = groupFor(name+" "+id);
    return group ? [{id, name, index, group}] : [];
  });
  // A loose sleeve is allowed to settle while the performer speaks. Use the
  // separately painted anatomical part to measure unintended limb motion.
  const secondary = new Set(independentMeshes);
  const anatomicalGroups = new Set(candidates.filter(m=>!secondary.has(m.id)).map(m=>m.group));
  const meshes = candidates.filter(m=>!secondary.has(m.id) || !anatomicalGroups.has(m.group));
  const scratch = rt.p2l_alloc(16);
  function baseTrack() {
    if (!rt.p2l_layer_state?.(rig,0,scratch,scratch+4,scratch+8,scratch+12)) return null;
    const info = new DataView(rt.memory.buffer), id=player.clips[info.getInt32(scratch,true)];
    return id ? {id,time:info.getFloat32(scratch+4,true)} : null;
  }
  const baseline = new Map();
  function neutral() {
    for (const m of meshes) baseline.set(m.index,{
      vertices:Float32Array.from(player.meshVertices(m.index)), opacity:rt.p2l_mesh_opacity(rig,m.index),
    });
  }
  function snapshot() {
    const result = Object.fromEntries(measuredGroups.map(id => [id,empty()]));
    for (const m of meshes) {
      const ref = baseline.get(m.index), opacity = rt.p2l_mesh_opacity(rig,m.index);
      if (Math.max(opacity,ref.opacity)<.05) continue;
      const v = player.meshVertices(m.index), dist = [];
      for (let i=0;i<v.length;i+=2) dist.push(Math.hypot(v[i]-ref.vertices[i],v[i+1]-ref.vertices[i+1]));
      if (!dist.length) continue;
      dist.sort((a,b)=>a-b);
      const g=result[m.group], high=dist[dist.length-1];
      if (high>g.max_px) {g.max_px=high; g.peak_mesh=m.id;}
      g.p95_px=Math.max(g.p95_px,dist[Math.floor(.95*(dist.length-1))]);
      g.opacity_delta=Math.max(g.opacity_delta,Math.abs(opacity-ref.opacity));
    }
    return result;
  }
  // Largest real triangle centroids are input candidates when the artwork is
  // irregular or its rectangle center falls on a transparent gap.
  function points(group) {
    const candidates=meshes.filter(m => m.group===group && rt.p2l_mesh_opacity(rig,m.index)>.22);
    const layout=player.layout(), all=[];
    for (const m of candidates) {
      const v=player.meshVertices(m.index), ids=player.meshes[m.index].indices, samples=[];
      for (let j=0;j<ids.length;j+=3) {
        const a=ids[j]*2,b=ids[j+1]*2,c=ids[j+2]*2;
        const area=Math.abs((v[b]-v[a])*(v[c+1]-v[a+1])-(v[b+1]-v[a+1])*(v[c]-v[a]));
        if (area<=0) continue;
        const x=layout.rect.left+layout.left+layout.scale*(v[a]+v[b]+v[c])/3;
        const y=layout.rect.top+layout.top+layout.scale*(v[a+1]+v[b+1]+v[c+1])/3;
        if(x>layout.rect.left && x<layout.rect.right && y>layout.rect.top && y<layout.rect.bottom) samples.push({x,y,area,mesh:m.id});
      }
      const priority=/foot|shoe|boot|hand|lip|靴|手|唇/i.test(m.id+" "+m.name)?1:0;
      all.push(...samples.sort((a,b)=>b.area-a.area).slice(0,3).map(s=>({...s,priority})));
    }
    return all.sort((a,b)=>b.priority-a.priority||b.area-a.area).slice(0,10);
  }
  const measuredGroups=groups.filter(id=>meshes.some(m=>m.group===id));
  const mouthPaint=meshes.filter(m=>m.group==="talk");
  const openPaint=mouthPaint.filter(m=>/open|cavity|口内|口腔|张嘴/i.test(m.name+" "+m.id));
  const closedPaint=mouthPaint.filter(m=>/clos|闭口|闭嘴/i.test(m.name+" "+m.id));
  const paintOpacity=items=>items.length ? Math.max(...items.map(m=>rt.p2l_mesh_opacity(rig,m.index))) : null;
  let record = null;
  const update = player.update;
  player.update = function(dt) {
    const value=update.call(this,dt);
    if (record && dt>0) {
      const current=snapshot(); record.frames++; record.time+=dt;
      for (const [group,sample] of Object.entries(current)) {
        const peak=record.peak[group];
        if (sample.max_px>peak.max_px) {peak.max_px=sample.max_px; peak.peak_mesh=sample.peak_mesh;}
        peak.p95_px=Math.max(peak.p95_px,sample.p95_px);
        peak.opacity_delta=Math.max(peak.opacity_delta,sample.opacity_delta);
      }
      // Texture switches and continuous lip geometry both describe a talking mouth.
      if (current.talk) record.mouth.push({seconds:record.time, p95_px:current.talk.p95_px,
        opacity_delta:current.talk.opacity_delta, open_art_opacity:paintOpacity(openPaint),
        closed_art_opacity:paintOpacity(closedPaint)});
    }
    return value;
  };
  window.gestureObservation={
    groups:Object.fromEntries(groups.map(id=>[id,meshes.filter(m=>m.group===id).map(m=>({id:m.id,name:m.name}))])),
    extent:Math.max(player.width,player.height),
    neutral,snapshot,baseTrack,points,
    start(){ record={time:0,frames:0,peak:Object.fromEntries(measuredGroups.map(id=>[id,empty()])),mouth:[]}; },
    end(){const result=record;record=null;return result;},
    fixed(on){window.postMessage({type:"live2d-part-pose",fixed:on,simulation:!on,values:{},face:{},focus:"model"},location.origin);},
    stop(){player.update=update;rt.p2l_dealloc(scratch,16);},
  };
}
