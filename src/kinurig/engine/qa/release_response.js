// Compare fixed-input releases with independent histories. Each direction
// starts at rest. Only score motion *after* the head reaches its target.
({face,plate,yaw,physics}) => {
  const m = window.subject;
  const ids = Array.from({length:m.getDrawableCount()}, (_,i)=>m.getDrawableId(i).getString().s);
  const fi=ids.indexOf(face), hi=ids.indexOf(plate);
  if(fi<0 || hi<0 || !physics) return {status:"not_applicable"};
  const names = Array.from({length:m.getParameterCount()},(_,i)=>m.getParameterId(i).getString().s);
  const values = m.getModel().parameters.values;
  const defaults = Float32Array.from(names.map((_,i)=>m.getParameterDefaultValue(i)));
  values.set(defaults);
  m.update();
  const v=i=>m.getDrawableVertexPositions(i);
  const part=(i,axis)=>Array.from(v(i)).filter((_,j)=>j%2===axis);
  const xs=part(fi,0), ys=part(fi,1), hair=part(hi,1);
  const width=Math.max(...xs)-Math.min(...xs), top=Math.max(...ys);
  const height=top-Math.min(...ys), bottom=Math.min(...hair);
  if(!(width>0 && height>0 && top-bottom>=1.5*height)) return {status:"not_applicable"};
  const group=test=>hair.flatMap((y,j)=>test(y)?[2*j]:[]);
  const root=group(y=>top-y<.70*height), tip=group(y=>y-bottom<.40*height);
  if(Math.min(root.length,tip.length)<3) return {status:"not_measured"};
  const raw = new TextEncoder().encode(physics);
  const fps=60, frames=92, warmup=76;
  const round=x=>+x.toFixed(5);
  const results=[];
  const peak=row=>Math.max(...row.map(Math.abs));
  const jump=row=>peak(row.slice(1).map((v,j)=>v-row[j]));
  for(const [axis,name] of ["ParamAngleX","ParamAngleY"].entries()) {
    const index=names.indexOf(name);
    if(index<0) continue;
    const angle=Math.min(30,yaw,m.getParameterMaximumValue(index),-m.getParameterMinimumValue(index));
    if(!(angle>0)) continue;
    const sample=indices=>indices.reduce((s,j)=>s+v(hi)[j+axis],0)*100/(indices.length*width);
    for(const steps of [1,15,30]) {
      const runs=[];
      for(const sign of [1,-1]) {
        const sim=CubismStudioSDK.CubismPhysics.create(raw.buffer.slice(0),raw.byteLength);
        const rows=[];
        try {
          for(let j=-warmup;j<steps+frames-1;j++) {
            values.set(defaults);
            const t=Math.max(0,Math.min(1,(j+1)/steps));
            m.setParameterValueByIndex(index,sign*angle*(.5-.5*Math.cos(Math.PI*t)));
            sim.evaluate(m,1/fps);
            if(j<steps-1) continue;
            if(Math.abs(values[index]-sign*angle)>.1)
              return {status:"not_measured",reason:"driven_axis_not_held",axis:name};
            m.update();
            rows.push([sample(root),sample(tip)]);
          }
        } finally {
          sim.release?.();
        }
        const relative=i=>rows.map(r=>round(r[i]-rows[0][i]));
        const base=relative(0), end=relative(1);
        if(!base.every(Number.isFinite) || !end.every(Number.isFinite))
          return {status:"not_measured",reason:"non_finite_vertices",axis:name};
        runs.push({target:angle*sign,root:base,tip:end});
      }
      const [right,left]=runs;
      const mirror=right.tip.map((x,j)=>(x+left.tip[j])/2);
      const mean=right.tip.map((x,j)=>(x-left.tip[j])/2);
      results.push({
        axis:name,angle,turn_frames:steps,
        max_root_step:round(Math.max(...runs.map(r=>jump(r.root)))),
        max_tip_step:round(Math.max(...runs.map(r=>jump(r.tip)))),
        root_peak:round(Math.max(...runs.map(r=>peak(r.root)))),
        mirrored_tip_span:round(Math.max(...mean)-Math.min(...mean)),
        half_mirror_error:round(peak(mirror)),runs
      });
    }
  }
  return {status:results.some(r=>r.axis==="ParamAngleX")?"measured":"not_measured",
    units:"pct_of_face_width",fps,frames,warmup,results};
}
