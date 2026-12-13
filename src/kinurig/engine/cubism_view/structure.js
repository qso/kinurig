"use strict";

// Use the Cubism runtime's actual hierarchy. CDI names are optional and not unique.
function inspectCubism(model, catalog, physics, parameters, canvas, emit) {
  const drawables = model.getDrawableCount();
  const parent = model.getPartParentPartIndices();
  const parts = Array.from({length:model.getPartCount()}, (_,i)=>{
    const id = model.getPartId(i).getString().s;
    return {id, name:catalog.parts?.[id] || id, parent:parent[i]};
  });
  const order = model.getDrawableRenderOrders();
  const masks = model.getDrawableMasks();
  // Count indices actually used for drawing. Some skinning exports keep
  // control vertices in the buffer without referencing them in triangles.
  const topology=Array.from({length:drawables},(_,i)=>{
    const tri=model.getDrawableVertexIndices(i), n=model.getDrawableVertexCount(i);
    const used=new Set(), edges=new Map(), rim=new Set();
    for(let j=0;j<tri.length;j++){
      const u=tri[j],v=tri[j%3===2?j-2:j+1];
      used.add(u);
      const key=Math.min(u,v)*n+Math.max(u,v);
      edges.set(key,(edges.get(key)||0)+1);
    }
    for(const [key,count] of edges)if(count===1){
      rim.add(Math.floor(key/n));rim.add(key%n);
    }
    return {rim:[...rim],inner:[...used].filter(v=>!rim.has(v)),triangles:tri.length/3};
  });
  const meshes = Array.from({length:drawables}, (_,i)=>({
    id:model.getDrawableId(i).getString().s, parent:model.getDrawableParentPartIndex(i),
    boundary:topology[i].rim.length,interior:topology[i].inner.length,triangles:topology[i].triangles,
    vertices:model.getDrawableVertexCount(i), sheet:model.getDrawableTextureIndex(i),
    order:order[i], masks:Array.from(masks[i] || []),
  }));
  const names = new Map((physics?.Meta?.PhysicsDictionary || []).map(row=>[row.Id,row.Name]));
  const chains = (physics?.PhysicsSettings || []).map(g=>({
    name:names.get(g.Id)||g.Id, nodes:g.Vertices.length-1,
    inputs:g.Input.map(k=>[k.Source.Id,k.Weight,k.Type]),
    outputs:g.Output.map(k=>[k.Destination.Id,k.VertexIndex,k.Scale]),
  }));
  // Isolate only the paint pass. Keep opacity keys, motion and clipping masks intact.
  let selected = new Set(), mode = "all", wire = false;
  const overlay = document.createElement("canvas");
  overlay.className = "mesh-overlay";
  overlay.hidden = true;
  canvas.after(overlay);
  const ctx = overlay.getContext("2d");
  const original = model.getDrawableOpacity;
  // MOC export can shorten a merged pass ID. The clipping source and
  // receiver topology still identify it without matching translated names.
  const shadowOwners=new Map();
  for (const [key,link] of Object.entries(catalog.garmentShadows || {})) {
    const prefix="modifier:"+key+":";
    const caster=meshes.findIndex(m=>m.id===link.caster);
    if(caster<0)continue;
    const receivers=meshes.flatMap((m,i)=>link.receivers.includes(m.id)?[i]:[]);
    meshes.forEach((pass,i)=>{
      if(!pass.id.startsWith(prefix)||pass.masks.length!==1||
         !meshes[pass.masks[0]].id.startsWith(prefix))return;
      const tri=model.getDrawableVertexIndices(i);
      const possible=receivers.filter(r=>{
        if(meshes[r].vertices!==pass.vertices||meshes[r].order>=pass.order)return false;
        const base=model.getDrawableVertexIndices(r);
        return base.length===tri.length&&base.every((x,n)=>x===tri[n]);
      });
      const receiver=possible.sort((a,b)=>meshes[b].order-meshes[a].order)[0];
      shadowOwners.set(i,[caster,receiver].filter(Number.isInteger));
    });
  }
  model.getDrawableOpacity = function(index) {
    const value = original.call(this,index);
    if (mode==="all" || !selected.size) return value;
    if (mode==="hide") return selected.has(index)||shadowOwners.get(index)?.some(i=>selected.has(i))?0:value;
    return selected.has(index)?value:value*(mode==="solo"?0:0.13);
  };
  function paint(transform){
    if (!wire || !selected.size) return;
    if(overlay.width!==canvas.width || overlay.height!==canvas.height){
      overlay.width=canvas.width; overlay.height=canvas.height;
    }
    const w=canvas.width/2, h=canvas.height/2;
    ctx.clearRect(0,0,2*w,2*h);
    ctx.strokeStyle="#26e6cc";ctx.lineWidth=.75;ctx.beginPath();
    for(const i of selected){
      const pos=model.getDrawableVertexPositions(i), tri=model.getDrawableVertexIndices(i);
      for(let k=0;k<tri.length;k++){
        const t=2*tri[k];
        const x=w*(1+transform[12]+pos[t]*transform[0]);
        const y=h*(1-transform[13]-pos[t+1]*transform[5]);
        if(k%3===0)ctx.moveTo(x,y); else ctx.lineTo(x,y);
        if(k%3===2)ctx.closePath();
      }
    }
    ctx.stroke();
    // A selected chain should show its attachment and internal support even
    // when the artist cut it into multiple drawings. Limit only large overviews.
    if(selected.size>12)return;
    const radius=Math.min(4.4,Math.max(2,canvas.width/320));
    for(const [kind,color] of [["rim","#ffcc56"],["inner","#53bcff"]]){
      ctx.beginPath();
      for(const i of selected){
        const pos=model.getDrawableVertexPositions(i);
        for(const k of topology[i][kind]){
          const x=w*(1+transform[12]+pos[2*k]*transform[0]);
          const y=h*(1-transform[13]-pos[2*k+1]*transform[5]);
          ctx.moveTo(x+radius,y);ctx.arc(x,y,radius,0,2*Math.PI);
        }
      }
      ctx.fillStyle=color;ctx.fill();
      ctx.strokeStyle="#0c2b42cf";ctx.lineWidth=.8;ctx.stroke();
    }
  }
  function select(v){
    mode=v.mode;wire=v.wire;
    selected=new Set(v.indices.filter(i=>Number.isInteger(i)&&i>=0&&i<drawables));
    overlay.hidden=!wire || !selected.size;
  }
  // A transient parameter sweep measures actual changes in geometry and visibility
  // at this pose, including anonymous meshes. Restore the original vector before drawing.
  function probe(id){
    const idx=parameters.findIndex(p=>p.id===id);
    if(idx<0)return;
    const initial=model.getParameterValueByIndex(idx);
    const sample=()=>meshes.map((_,i)=>({
      v:Float32Array.from(model.getDrawableVertexPositions(i)),
      alpha:original.call(model,i), order:model.getDrawableRenderOrders()[i]
    }));
    try{
      model.setParameterValueByIndex(idx,parameters[idx].min);model.update();
      const a=sample();
      model.setParameterValueByIndex(idx,parameters[idx].max);model.update();
      const indices=[];
      sample().forEach((b,i)=>{
        if(Math.abs(a[i].alpha-b.alpha)>.01 || a[i].order!==b.order ||
           b.v.some((n,k)=>Math.abs(n-a[i].v[k])>1e-5))indices.push(i);
      });
      emit({type:"mesh-probe",id,indices});
    }finally{
      model.setParameterValueByIndex(idx,initial);model.update();
    }
  }
  // Only filter drawing. Never advance the physics or touch the parameter vector.
  function exposure(id,draw,limit) {
    return createExposureProbe(model,canvas,id,indices=>{
      const saved={selected,mode,wire};
      try {
        selected=new Set(indices);
        mode="solo";
        wire=false;
        draw();
      } finally {
        ({selected,mode,wire}=saved);
      }
    },limit);
  }
  return {parts, meshes, chains, select, paint, probe, exposure};
}

// Bind points to the receiving mesh once. A moving camera or a translating body
// must not be counted as revealing the previously covered material.
function createExposureProbe(m,canvas,id,drawOnly,limit=Infinity) {
  const scale=Math.min(1,limit/Math.max(canvas.width,canvas.height));
  const width=Math.max(1,Math.round(canvas.width*scale)),height=Math.max(1,Math.round(canvas.height*scale));
  const ids=Array.from({length:m.getDrawableCount()},(_,i)=>m.getDrawableId(i).getString().s);
  const target=ids.indexOf(id);
  if(target<0)throw Error("找不到底层网格 "+id);
  if(m.getDrawableMasks()[target]?.length)throw Error("此网格有裁剪遮罩，请手动移开前景检查。");
  const off=document.createElement("canvas");
  off.width=width;off.height=height;
  const ctx=off.getContext("2d",{willReadFrequently:true});
  function pass(indices){
    if(!indices.length)return new Uint8ClampedArray(width*height*4);
    drawOnly(indices);
    ctx.clearRect(0,0,width,height);
    ctx.drawImage(canvas,0,0,width,height);
    return ctx.getImageData(0,0,width,height).data;
  }
  const tracked=[], observations=[];
  let neutral;
  const project=a=>{
    const v=m.getDrawableVertexPositions(target);
    return Array.from(v,(x,i)=>i%2?height/2*(1-a[13]-x*a[5]):width/2*(1+a[12]+x*a[0]));
  };
  function seed(p,base,over){
    const tri=m.getDrawableVertexIndices(target);
    const seen=new Uint8Array(width*height);
    for(let k=0;k<tri.length;k+=3){
      const a=tri[k]*2,b=tri[k+1]*2,c=tri[k+2]*2;
      const ux=p[b]-p[a],uy=p[b+1]-p[a+1],vx=p[c]-p[a],vy=p[c+1]-p[a+1];
      const det=ux*vy-uy*vx;
      if(Math.abs(det)<.01)continue;
      const l=Math.max(0,Math.floor(Math.min(p[a],p[b],p[c]))),r=Math.min(width,Math.ceil(Math.max(p[a],p[b],p[c])));
      const t=Math.max(0,Math.floor(Math.min(p[a+1],p[b+1],p[c+1]))),d=Math.min(height,Math.ceil(Math.max(p[a+1],p[b+1],p[c+1])));
      for(let y=t;y<d;y++)for(let x=l;x<r;x++){
        const index=y*width+x,i=index*4;
        if(seen[index] || base[i+3]<240 || over[i+3]<240)continue;
        const dx=x+.5-p[a],dy=y+.5-p[a+1],u=(dx*vy-dy*vx)/det,v=(dy*ux-dx*uy)/det;
        if(u<0||v<0||u+v>1)continue;
        seen[index]=1;
        tracked.push({a,b,c,u,v,w:1-u-v,x,y,ever:false});
      }
    }
  }
  function sample(frame,transform){
    const order=m.getDrawableRenderOrders();
    const above=ids.flatMap((_,i)=>order[i]>order[target]?[i]:[]);
    const pos=project(transform);
    const base=pass([target]),over=pass(above);
    if(frame===0){neutral=base;seed(pos,base,over);}
    let visible=0,outside=0;
    for(const point of tracked){
      const {a,b,c,w,u,v}=point;
      const x=Math.floor(pos[a]*w+pos[b]*u+pos[c]*v);
      const y=Math.floor(pos[a+1]*w+pos[b+1]*u+pos[c+1]*v);
      if(x<0||y<0||x>=width||y>=height){outside++;continue;}
      const i=(y*width+x)*4;
      if(base[i+3]>=240 && over[i+3]<=15){
        point.ever=true;
        visible++;
      }
    }
    observations.push({frame,visible,outside});
  }
  function report(raw=false){
    const visible=tracked.filter(s=>s.ever);
    const peak=observations.reduce((a,b)=>b.visible>a.visible?b:a);
    // Display the union in material space, independent of the moving silhouette.
    const map=new ImageData(neutral.slice(),width,height);
    for(const {x,y} of visible)map.data.set([233,55,41,255],(y*width+x)*4);
    if(!raw)ctx.putImageData(map,0,0);
    const heatmap=raw?map:off.toDataURL("image/png").split(",")[1];
    return {id,heatmap,status:tracked.length?"measured":"not_measured",width,height,
      opaque_min:240,clear_max:15,initially_covered:tracked.length,
      exposed_at_least_once:visible.length,peak,observations};
  }
  return {sample,report};
}
