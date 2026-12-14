// Use indices referenced by rendered triangles, not spare control vertices.
// Areas use the neutral drawing. Coverage and projected flips are separate:
// neither a colored pixel nor a visible defect is implied by a triangle.
() => {
  const m=window.subject, scale=m.getPixelsPerUnit();
  const names=Array.from({length:m.getParameterCount()},(_,i)=>m.getParameterId(i).getString().s);
  const values=m.getModel().parameters.values, original=values.slice();
  const defaults=Float32Array.from(names.map((_,i)=>m.getParameterDefaultValue(i)));
  const axes=["ParamAngleX","ParamAngleY"].map(k=>names.indexOf(k));
  const extents=axes.map((i,j)=>i<0?[0]:[
    Math.max(m.getParameterMinimumValue(i),j?-25:-45),0,
    Math.min(m.getParameterMaximumValue(i),j?25:45)]);
  const meshes=[], poses=[];
  const area=(v,a,b,c)=>((v[2*b]-v[2*a])*(v[2*c+1]-v[2*a+1])-
    (v[2*b+1]-v[2*a+1])*(v[2*c]-v[2*a]))/2;
  const median=row=>{
    if(!row.length)return null;
    row.sort((a,b)=>a-b);
    return +((row[Math.floor(row.length/2)]+row[Math.floor((row.length-1)/2)])/2).toFixed(3);
  };
  const reset=()=>{
    values.set(defaults);
    for(const i of axes)if(i>=0)m.setParameterValueByIndex(i,0);
  };
  try {
    reset();
    m.update();
    for(let i=0;i<m.getDrawableCount();i++){
      const t=m.getDrawableVertexIndices(i),v=m.getDrawableVertexPositions(i),uv=m.getDrawableVertexUvs(i);
      const n=m.getDrawableVertexCount(i), edges=new Map(), used=new Set(), rim=new Set();
      const base=[], units=[], boundary=[];
      let total=0, packed=0, skinny=0;
      const length=(a,b)=>Math.hypot(v[2*a]-v[2*b],v[2*a+1]-v[2*b+1])*scale;
      for(let j=0;j<t.length;j+=3){
        const a=t[j],b=t[j+1],c=t[j+2];
        const signed=area(v,a,b,c)*scale*scale, texture=Math.abs(area(uv,a,b,c));
        base.push(signed);
        units.push(texture);
        if(Math.abs(signed)>.01) {
          total+=Math.abs(signed);packed+=texture;
          // Smallest altitude relative to the longest edge.
          const longest=Math.max(length(a,b),length(b,c),length(c,a));
          if(2*Math.abs(signed)<.08*longest*longest)skinny++;
        }
        for(const [x,y] of [[a,b],[b,c],[c,a]]){
          used.add(x);
          const key=Math.min(x,y)*n+Math.max(x,y);
          edges.set(key,(edges.get(key)||0)+1);
        }
      }
      for(const [edge,count] of edges)if(count===1){
        const a=Math.floor(edge/n),b=edge%n;
        rim.add(a);rim.add(b);boundary.push(length(a,b));
      }
      meshes.push({i,base,units,info:{mesh:m.getDrawableId(i).getString().s,
        sheet:m.getDrawableTextureIndex(i),boundary:rim.size,interior:used.size-rim.size,
        triangles:base.length,slender:skinny,edge_median_px:median(boundary),
        uv_area_per_px2:total>0?packed/total:null,flipped_max:0,flipped_at:null,
        pose_samples:0,flipped_uv_area:0}});
    }
    for(const x of new Set(extents[0]))for(const y of new Set(extents[1])){
      reset();
      axes.forEach((idx,k)=>{if(idx>=0)m.setParameterValueByIndex(idx,[x,y][k]);});
      m.update();poses.push([x,y]);
      for(const {i,base,units,info} of meshes){
        if(m.getDrawableOpacity(i)<.02)continue;
        info.pose_samples++;
        const t=m.getDrawableVertexIndices(i),v=m.getDrawableVertexPositions(i);
        let flips=0,uv=0;
        for(let j=0;j<base.length;j++){
          if(Math.abs(base[j])<.5) continue;
          const a=area(v,t[3*j],t[3*j+1],t[3*j+2])*scale*scale;
          if(a*base[j]<0 && Math.abs(a)>.05){flips++;uv+=units[j];}
        }
        if(flips>info.flipped_max){info.flipped_max=flips;info.flipped_at=[x,y];}
        info.flipped_uv_area=Math.max(info.flipped_uv_area,uv);
      }
    }
    return {poses,meshes:meshes.map(row=>row.info),parameters:names};
  } finally {
    values.set(original);
    m.update();
  }
}
