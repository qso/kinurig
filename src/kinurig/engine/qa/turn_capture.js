// Offline sampling inside the delivered Cubism player. Selection redraws the
// same frame, so the isolated plate and the portrait share one physics state.
request => {
  const m = window.subject;
  const params = new Map(), ids = [];
  for (let i = 0; i < m.getParameterCount(); ++i)
    params.set(m.getParameterId(i).getString().s, i);
  for (let i = 0; i < m.getDrawableCount(); ++i)
    ids.push(m.getDrawableId(i).getString().s);
  function range(name, cap) {
    const i = params.get(name);
    if (i === undefined) return 0;
    return Math.max(0, Math.min(cap, -m.getParameterMinimumValue(i), m.getParameterMaximumValue(i)));
  }
  const group = re => ids.flatMap((id, i) => re.test(id) ? [i] : []);
  const face = group(/^ArtMeshFace\d*$/), rear = group(/^ArtMeshBackHair/);
  const neck = group(/^ArtMeshNeck\d*$/), front = group(/^ArtMeshFrontHair/);
  const edge = range("ParamAngleX", 45), yaw = Math.min(edge, 35), pitch = range("ParamAngleY", 25);
  if (face.length !== 1 || !yaw || !pitch)
    return {status:"not_applicable", reason:"没有独立脸底或双轴头姿"};
  if (request?.limits)
    return {status:"measured", yaw:edge, pitch:range("ParamAngleY",30), ids};
  const canvas = document.querySelector("canvas");
  const mask = request?.transitions && document.createElement("canvas");
  const backing = request?.plate ? ids.indexOf(request.plate) : -1;
  if (request?.plate && backing < 0 && !request.inspectPlate) return {status:"not_applicable"};
  function layer(mode, indices) {
    if (!indices.length && mode !== "all") return null;
    drawSelection({mode, indices, wire:false});
    if(mask && !(request.color && mode==="all")){
      if(mask.width!==canvas.width || mask.height!==canvas.height){
        mask.width=canvas.width;mask.height=canvas.height;
      }
      const context=mask.getContext("2d");
      context.globalCompositeOperation="copy";
      context.drawImage(canvas,0,0);
      // Keep isolated masks compact. Review sheets need the full rendered color.
      context.globalCompositeOperation="source-in";
      context.fillRect(0,0,mask.width,mask.height);
      return mask.toDataURL("image/png").split(",")[1];
    }
    return canvas.toDataURL("image/png").split(",")[1];
  }
  const frames = [];
  let tick = -30;
  function record(x, y, count=32, at=0) {
    let actual;
    const drive = {ParamAngleX:x, ParamAngleY:y, ParamAngleZ:0, ParamEyeLOpen:1,
      ParamEyeROpen:1, ParamEyeBallX:0, ParamEyeBallY:0, ParamMouthOpenY:0};
    for (let i = 0; i < count; ++i) {
      actual = stepFrame({frame:tick, drive, view:tick === -30 ? "head" : null}).actual;
      tick++;
    }
    const parts = request?.poses
      ? {detail:layer("solo",ids.flatMap((id,i)=>request.detail===id?[i]:[]))}
      : {rear:mask?null:layer("solo",rear),front:layer("solo",front)};
    if (backing >= 0) {
      // The player has already fitted the head to its viewport. Reuse that
      // same projection, including the translation, for the silhouette budget.
      const t = window.projection;
      parts.scale = t[0]*canvas.width*0.5/m.getPixelsPerUnit();
      parts.plate = Array.from(m.getDrawableVertexPositions(backing), (v,i) => i%2
        ? (1-t[5]*v-t[13])*canvas.height*0.5
        : (1+t[0]*v+t[12])*canvas.width*0.5);
    }
    frames.push({x, y, actual:{x:actual.ParamAngleX,y:actual.ParamAngleY},
      face:layer("solo",face), ...parts, all:layer("all",[]), at});
  }
  if(mask){
    if(!front.length || !rear.length) return {status:"not_applicable"};
    record(0,0,76);
    const limit=range("ParamAngleY",request.pitch ?? 30);
    const extreme=Math.min(edge,request.yaw ?? 45);
    for(const y of [0,limit,-limit]) for(const x of [extreme,-extreme]){
      let last=0;
      for(const at of [1,4,9,15,20,24,28,32,36,42,49,63,75]){
        record(x,y,at-last,at);
        last=at;
      }
    }
    const triangles = request.inspectPlate && backing>=0
      ? Array.from(m.getDrawableVertexIndices(backing)) : null;
    return {status:"measured", frames, triangles};
  }
  if(request?.poses){
    for(const [x,y] of request.poses) record(x,y);
    return frames;
  }
  for (const y of [pitch, 0, -pitch]) for (const x of [-yaw, 0, yaw]) record(x,y);
  if (edge > yaw) {
    for (const x of [-edge,edge]) record(x,0);
    const limit = range("ParamAngleY",30);
    for (const y of [limit,-limit]) for (const x of [-edge,edge]) record(x,y);
  }
  // Measure the neck in canvas units after the photography. Only yaw changes.
  // Hold all other parameters at their defaults, including the torso.
  const sweep = [];
  if (neck.length === 1) {
    for (const i of params.values()) m.setParameterValueByIndex(i,m.getParameterDefaultValue(i));
    for (let i=-18; i<=18; ++i) {
      const x = i * edge / 18;
      m.setParameterValueByIndex(params.get("ParamAngleX"),x);
      m.update();
      sweep.push({x, coordinates:Array.from(m.getDrawableVertexPositions(neck[0]),
        v => v*m.getPixelsPerUnit())});
    }
  }
  return {status:"measured", yaw, pitch, edge, rear_count:rear.length, frames, sweep};
}
