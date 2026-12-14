// Translate once, then hold. The initial head turn includes intended parallax.
// Measure only additional travel after the commanded angle has been reached.
({face, plate, start=-30, yaw}) => {
  const m=subject;
  const ids=Array.from({length:m.getDrawableCount()},(_,i)=>m.getDrawableId(i).getString().s);
  const fi=ids.indexOf(face),hi=ids.indexOf(plate);
  if(fi<0 || hi<0) return {status:"not_applicable"};
  let tick=start;
  function turn(x){
    return stepFrame({view:window.axes?null:"head",frame:tick++,drive:{ParamAngleX:x,ParamAngleY:0,ParamAngleZ:0,
      ParamBodyAngleX:0,ParamBodyAngleZ:0,ParamBodyLean:0}}).actual.ParamAngleX;
  }
  for(let i=0;i<76;i++)turn(0);
  const points=i=>m.getDrawableVertexPositions(i);
  const xs=Array.from(points(fi)).filter((_,i)=>i%2===0);
  const ys=i=>Array.from(points(i)).filter((_,k)=>k%2);
  const y=ys(fi), hair=ys(hi), top=Math.max(...y), height=top-Math.min(...y);
  const width=Math.max(...xs)-Math.min(...xs), base=Math.min(...hair);
  if(!width || !height || top-base<1.5*height) return {status:"not_applicable"};
  const indices=test=>hair.flatMap((p,i)=>test(p)?[2*i]:[]);
  const upper=indices(p=>top-p<.70*height), lower=indices(p=>p-base<.40*height);
  if(upper.length<3 || lower.length<3) return {status:"not_measured"};
  const holds=[];
  for(const x of [yaw,-yaw]){
    if(x<0)for(let j=0;j<76;j++)turn(0);
    const samples=[];
    for(let j=0;j<75;j++){
      const actual=turn(x);
      if(!Number.isFinite(actual)||Math.abs(actual-x)>.1) return {status:"not_measured",reason:"受检角度未达到"};
      const v=points(hi);
      samples.push([upper,lower].map(group=>group.reduce((s,i)=>s+v[i],0)/group.length));
    }
    const curve=samples.map(p=>p.map((v,i)=>+((v-samples[0][i])*100/width).toFixed(4)));
    const peak=i=>Math.max(...curve.map(p=>Math.abs(p[i])));
    holds.push({yaw:x,root_peak_pct:peak(0),tip_peak_pct:peak(1),curve});
  }
  return {status:"measured",face,plate,fps:60,root_vertices:upper.length,
    tip_vertices:lower.length,units:"pct_of_face_width",holds};
}
