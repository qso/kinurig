"""Follow drawn cross sections across one or more native meshes during a cursor sweep."""

import numpy as np

# Intersect triangle edges with rest-space scan lines once. Sample the same edge
# coordinates thereafter, even if the strand has swung out of the original box.
INSTALL = r"""
({strands,pairs,shadows})=>{
 const m=subject, u=m.getPixelsPerUnit();
 const ids=Array.from({length:m.getDrawableCount()},(_,i)=>m.getDrawableId(i).getString().s);
 const pos=i=>m.getDrawableVertexPositions(i);
 const index=id=>{
   const i=ids.indexOf(id);
   if(i<0||!m.getDrawableVertexIndices(i).length)throw Error("没有可绘制的网格 "+id);
   return i;
 };
 const tracks=[], masks=m.getDrawableMasks();
 const sections=strands.map(names=>{
   const edges=[], depths=[];
   for(const name of names){
     const i=index(name), tri=m.getDrawableVertexIndices(i), v=pos(i);
     if(m.getDrawableOpacity(i)<.1)throw Error("挂件未显示 "+name);
     tri.forEach((a,k)=>{
       const b=tri[k%3===2?k-2:k+1];
       depths.push(v[2*a+1]);
       edges.push({i,a,b,ya:v[2*a+1],yb:v[2*b+1]});
     });
   }
   let top=-Infinity,bottom=Infinity;
   for(const y of depths){top=Math.max(top,y);bottom=Math.min(bottom,y)}
   const anchors=Array.from({length:33},(_,n)=>{
     const y=top-(top-bottom)*(.05+n*(.90/32));
     const hits=edges.filter(e=>(e.ya>y)!==(e.yb>y)).map(({i,a,b,ya,yb})=>{
       const t=(y-ya)/(yb-ya), v=pos(i);
       return {i,a,b,t,x:v[2*a]*(1-t)+v[2*b]*t};
     }).sort((a,b)=>a.x-b.x);
     if(hits.length<2)throw Error("截面不连续，请单独测量 "+names.join(","));
     return [hits[0],hits[hits.length-1]];
   });
   return ()=>anchors.map(ends=>[0,1].map(j=>u*.5*ends.reduce((s,{i,a,b,t})=>{
     const v=pos(i);return s+v[2*a+j]*(1-t)+v[2*b+j]*t;
   },0)));
 });
 for(const [id,link] of Object.entries(shadows)){
   const prefix="modifier:"+id+":";
   const paint=ids.flatMap((s,i)=>s.startsWith(prefix)&&masks[i]?.length===1?[i]:[]);
   const clips=[...new Set(paint.map(i=>masks[i][0]))];
   if(clips.length!==1||!ids[clips[0]].startsWith(prefix)||
      paint.length!==link.receivers.length||paint.some(i=>m.getDrawableOpacity(i)<=0))
     throw Error("未核实投影遮罩 "+link.caster);
   pairs.push([link.caster,ids[clips[0]]]);
 }
 const centers=pairs.map(names=>names.map(name=>{
   const i=index(name),used=[...new Set(m.getDrawableVertexIndices(i))];
   return ()=>{const v=pos(i);return u*used.reduce((s,k)=>s+v[2*k],0)/used.length};
 }));
 const base=window.measure;
 window.measure=()=>{
   const row=base();
   tracks.push([sections.map(fn=>fn()),centers.map(pair=>pair.map(fn=>fn()))]);
   return row;
 };
 window.hangingSamples=()=>({tracks,strands,pairs});
}
"""


def options(catalog, strands, pairs):
    registered = catalog.get("garmentShadows", {})
    groups = (
        [s.split(",") for s in strands]
        if strands
        else [[mesh] for mesh in catalog.get("articulated", [])] + catalog.get("streamers", [])
    )
    return {"strands": groups, "pairs": [s.split(",") for s in pairs or ()], "shadows": registered}


def summarize(data):
    tracks = data["tracks"]
    if len(tracks) != 300:
        raise ValueError("流苏分析需要完整的 5 秒横摆")
    report = {"strands": [], "pairs": [], "hz": 60, "release_frame": 192}
    for i, ids in enumerate(data["strands"]):
        p = np.asarray([row[0][i] for row in tracks], float)
        if not np.isfinite(p).all():
            raise ValueError(f"无效截面 {ids}")
        # An endpoint chord gets shorter under pure bending. Integrate a
        # denser polyline as well. Keep the published nine stations stable.
        arc = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)
        if p.shape[1] == 33:
            p = p[:, ::4]
        delta = p - p[:, :1]
        chord = np.linalg.norm(delta[:, -1], axis=1)
        if chord[0] <= 0:
            raise ValueError(f"无效挂点 {ids}")
        x = (delta[:, :, 0] - delta[:1, :, 0]) * 100 / chord[0]
        bow = x[:, 4] - 0.5 * x[:, -1]
        report["strands"].append(
            {
                "meshes": ids,
                "rest_chord_px": round(float(chord[0]), 4),
                "swing_pct": np.ptp(x[:192], axis=0).round(4).tolist(),
                "release_pct": np.ptp(x[192:], axis=0).round(4).tolist(),
                "mid_bow_pct": round(float(np.ptp(bow[:192])), 4),
                "chord_range_pct": round(float(100 * np.ptp(chord) / chord[0]), 4),
                "rest_arc_px": round(float(arc[0]), 4),
                "arc_range_pct": round(float(100 * np.ptp(arc) / arc[0]), 4),
                "arc_sections": len(tracks[0][0][i]),
                "relative_x_pct": x.round(4).tolist(),
            }
        )
    for i, pair in enumerate(data["pairs"]):
        x, y = np.asarray([row[1][i] for row in tracks], float).T
        if not np.isfinite([x, y]).all():
            raise ValueError(f"无效投影位移 {pair}")
        report["pairs"].append(
            {
                "meshes": pair,
                "travel_px": round(float(np.ptp(x)), 4),
                "offset_range_px": round(float(np.ptp(x - y)), 4),
                "correlation": round(float(np.corrcoef(x, y)[0, 1]), 7)
                if min(np.ptp(x), np.ptp(y)) > 1e-6
                else None,
            }
        )
    return report
