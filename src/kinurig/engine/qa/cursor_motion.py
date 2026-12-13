"""Measure the same Cubism cursor orbit for arbitrary rigs without remapping their parameters."""

import math

import numpy as np

HOOK = """
window.inspectModel = (sway=false) => {
 const m=window.subject, unit=m.getPixelsPerUnit();
 const parts=Array.from(m.getPartParentPartIndices(),(p,i)=>[m.getPartId(i).getString().s,p])
 const params=Array.from({length:m.getParameterCount()},(_,i)=>m.getParameterId(i).getString().s)
 const layers=Array.from({length:m.getDrawableCount()},(_,i)=>{
  const id=m.getDrawableId(i).getString().s, v=m.getDrawableVertexPositions(i);
  const a=Array.from({length:v.length/2},(_,j)=>j)
  const ys=a.map(j=>v[2*j+1]),xs=a.map(j=>v[2*j]);
  const u=Math.max(...ys),b=Math.min(...ys), groups=[[0,.16],[.4,.58],[.84,1]].map(([l,h])=>a.filter(j=>ys[j]>=u-(u-b)*h && ys[j]<=u-(u-b)*l))
  return {id,groups:[a,...groups],i,vertices:a.length,triangles:m.getDrawableVertexIndices(i).length/3,parent:m.getDrawableParentPartIndex(i),alpha:m.getDrawableOpacity(i),box:[Math.min(...xs),b,Math.max(...xs),u].map(n=>+(n*unit).toFixed(2))}
 })
 const pendants=sway?layers.filter(l=>l.alpha>.2 && /^ArtMeshEarwear/.test(l.id)):[];
 // Track the same indices from the warmed, neutral frame. Keep the
 // per-triangle work in the browser and send only per-mesh summaries.
 const area2=(p,a,b,c)=>(p[b]-p[a])*(p[c+1]-p[a+1])-(p[b+1]-p[a+1])*(p[c]-p[a]);
 const reports=Object.create(null);
 const surfaces=layers.filter(l=>l.alpha>.035).map(({id,i})=>{
   const tri=m.getDrawableVertexIndices(i),base=m.getDrawableVertexPositions(i);
   const rest=new Float64Array(tri.length/3);
   let tested=0;
   for(let j=0;j<tri.length;j+=3){
     const signed=area2(base,2*tri[j],2*tri[j+1],2*tri[j+2]);
     if(Math.abs(signed)*unit*unit>=1){rest[j/3]=signed;tested++}
   }
   const stats=reports[id]={tested,skipped:rest.length-tested,flip_frames:0,
     first_flip:null,max_flipped:0,min_area_ratio:null,max_area_ratio:null};
   return {i,tri,rest,stats};
 });
 let frame=0;
 window.meshReport=()=>({sample_count:frame,hz:60,min_rest_area_px2:.5,meshes:reports});
 window.sampleTriangles=()=>{
  for(const {i,tri,rest,stats} of surfaces){
    const pos=m.getDrawableVertexPositions(i);
    let flipped=0;
    for(let k=0;k<rest.length;k++){
      if(!rest[k])continue;
      const j=k*3;
      const ratio=area2(pos,2*tri[j],2*tri[j+1],2*tri[j+2])/rest[k];
      if(!Number.isFinite(ratio))throw new Error("Non-finite vertex in mesh "+i);
      if(ratio<=0){
        flipped++;
        const area=Math.abs(rest[k]*ratio)*unit*unit/2;
        if(!stats.worst_fold || area>stats.worst_fold.area_px2){
          stats.worst_fold={frame,triangle:k,area_px2:area,indices:Array.from(tri.slice(j,j+3))};
        }
      }
      stats.min_area_ratio=Math.min(stats.min_area_ratio??Infinity,ratio);
      stats.max_area_ratio=Math.max(stats.max_area_ratio??-Infinity,ratio);
    }
    if(flipped){
      stats.flip_frames++;
      stats.first_flip??=frame;
      stats.max_flipped=Math.max(stats.max_flipped,flipped);
    }
  }
  frame++;
 };
 window.measure=()=>{
  window.sampleTriangles();
  const meters=layers.map(({i,groups})=>{
   const v=m.getDrawableVertexPositions(i), p=[];
   for(const g of groups){
    let x=0,y=0;
    for(const j of g){x+=v[j*2];y+=v[j*2+1]}
    p.push(+(unit*x/g.length).toFixed(3),+(unit*y/g.length).toFixed(3))
   }
   return p
  })
  const result=[meters,params.map((_,i)=>+m.getParameterValueByIndex(i).toFixed(5))];
  if(sway)result.push(Object.fromEntries(pendants.map(l=>[l.id,
    Array.from(m.getDrawableVertexPositions(l.i),v=>+(v*unit).toFixed(4))])));
  return result
 }
 const limits=params.map((_,i)=>[m.getParameterMinimumValue(i),m.getParameterMaximumValue(i)]);
 return {unit,parts,params,limits,layers:layers.map(({groups,...l})=>l)}
}
window.moveCursor=(x,y)=>{
 const c=document.querySelector("canvas"),b=c.getBoundingClientRect()
 c.dispatchEvent(new PointerEvent("pointermove",{clientX:b.left+b.width*(1+x)/2,clientY:b.top+b.height*(1-y)/2,bubbles:true}))
}
"""


def cursor_at(t):
    if t < 0:
        return 0, 0
    if t < 2:
        return 0, 0.95 * math.sin(t * math.pi)
    if t < 2.5:
        return 0.47 * (1 - math.cos((t - 2) * math.pi * 2)), 0
    if t < 5.5:
        a = math.tau * (t - 2.5) / 3
        return 0.94 * math.cos(a), 0.94 * math.sin(a)
    return 0.47 * (1 + math.cos(min(t - 5.5, 0.35) * math.pi / 0.35)), 0


def sway_at(t):
    """Two lateral sweeps followed by a stationary cursor. Seconds at 60 Hz."""
    return (0.88 * math.sin(t * math.pi * 1.25) if 0 <= t < 3.2 else 0), 0


def _rigidity(points):
    """Fit a planar rotation and translation to the pendant below its loop."""
    pos = np.asarray(points, dtype=float).reshape(len(points), -1, 2)
    y = pos[0, :, 1]
    if not np.isfinite(pos).all() or np.ptp(y) < 1:
        return None
    depth = (y.max() - y) / np.ptp(y)
    drop = (depth > 0.32) & (depth < 0.94)
    if drop.sum() < 3:
        return None
    center = pos[:, drop].mean(axis=1, keepdims=True)
    local = pos - center
    part = local[:, drop]
    if np.linalg.matrix_rank(part[0]) < 2:
        return None
    left, _, right = np.linalg.svd(part[0].T @ part)
    left[:, :, -1] *= np.linalg.det(left @ right)[:, None]
    rotation = left @ right
    diff = np.linalg.norm(part[0] @ rotation - part, axis=-1)
    loop = local[:, depth < 0.08].mean(axis=1)
    offset = np.linalg.norm(loop[0] @ rotation - loop, axis=-1)
    theta = np.unwrap(np.arctan2(rotation[:, 0, 1], rotation[:, 0, 0]))
    return {
        "body_vertices": int(drop.sum()),
        "angle_range_deg": round(float(np.degrees(np.ptp(theta))), 3),
        "worst_rms_px": round(float(np.sqrt(np.mean(diff**2, axis=1)).max()), 4),
        "worst_loop_offset_px": round(float(offset.max()), 4),
    }


def summarize_sway(meta):
    """Track signed displacement on fixed vertices, including motion after release."""
    visible = [layer for layer in meta["layers"] if layer["alpha"] > 0.2]
    if not visible or len(meta["samples"]) != 300:
        raise ValueError("横向回摆测量需要 300 个连续样本和可见网格")
    height = max(l["box"][3] for l in visible) - min(l["box"][1] for l in visible)
    if height <= 0:
        raise ValueError("可见模型高度无效")
    meshes = {}
    for layer in visible:
        x = np.array([frame[0][layer["i"]][2:8:2] for frame in meta["samples"]], float)
        x = (x - x[0]) * (100 / height)
        relative = x[:, 2] - x[:, 0]
        if not np.isfinite(relative).all():
            continue
        row = {
            "bands": {
                name: col.round(5).tolist()
                for name, col in zip(("top", "middle", "bottom"), x.T, strict=True)
                if np.isfinite(col).all()
            },
            "relative_range": round(float(np.ptp(relative[:192])), 4),
            "bottom_range": round(float(np.ptp(x[:192, 2])), 4),
            "release_range": round(float(np.ptp(relative[192:])), 4),
            "last_quarter_second_max": round(float(np.max(np.abs(relative[-15:]))), 4),
        }
        points = [f[2][layer["id"]] for f in meta["samples"] if layer["id"] in f[2]]
        if len(points) == 300 and (fit := _rigidity(points)):
            row["rigidity"] = fit
        meshes[layer["id"]] = row
    return {
        "status": "measured",
        "unit": "percent of neutral visible height, positive right",
        "height": height,
        "release_frame": 192,
        "meshes": meshes,
    }


def summarize(meta):
    """Fixed rest-vertex bands, in projected model space. No assumptions about art IDs."""
    visible = [row["box"] for row in meta["layers"] if row["alpha"] > 0.2]
    if not visible or len(meta["samples"]) != 450:
        return {"status": "not_measured"}
    height = max(b[3] for b in visible) - min(b[1] for b in visible)
    if height <= 0:
        return {"status": "not_measured"}
    orbit = slice(150, 330)
    result = {}
    for layer in meta["layers"]:
        if layer["alpha"] <= 0.2:
            continue
        data = np.array([f[0][layer["i"]][:8] for f in meta["samples"]], float)
        diff = data[:, 6:8] - data[:, 2:4]
        span = np.linalg.norm(diff, axis=1)
        if not np.isfinite(data[:, :2]).all():
            continue
        row = {"pitch_travel_pct_height": round(float(np.ptp(data[:120, 1])) / height * 100, 4)}
        if np.isfinite(diff).all() and span.min() > height * 0.001:
            angle = np.degrees(np.unwrap(np.arctan2(diff[:, 1], diff[:, 0])))
            row.update(
                # Remove shared vertical travel before judging hair or fabric
                # flexibility. Record the actual extrema even if motion reverses.
                pitch_relative_y_pct_height=round(float(100 * np.ptp(diff[:120, 1]) / height), 4),
                pitch_lowest_frames={
                    label: int(np.argmin(data[:120, column]))
                    for label, column in (("top", 3), ("middle", 5), ("bottom", 7))
                    if np.isfinite(data[:120, column]).all()
                },
                pitch_bands_pct_height={
                    label: ((data[:120, column] - data[0, column]) * 100 / height).round(5).tolist()
                    for label, column in (("top", 3), ("middle", 5), ("bottom", 7))
                    if np.isfinite(data[:120, column]).all()
                },
                angle_delta_deg=(angle - angle[0]).round(2).tolist(),
                orbit_angle_range_deg=round(float(np.ptp(angle[orbit])), 3),
                orbit_span_range_pct=round(float(100 * np.ptp(span[orbit]) / span[0]), 4),
                pitch_angle_range_deg=round(float(np.ptp(angle[:120])), 3),
                tip_vs_root_x_pct_height=round(float(100 * np.ptp(diff[orbit, 0]) / height), 4),
                tip_vs_root_y_pct_height=round(float(100 * np.ptp(diff[orbit, 1]) / height), 4),
                final_angle_error_deg=round(float(abs(angle[-1] - angle[0])), 3),
            )
        result[layer["id"]] = row
    return {"status": "measured", "height": height, "meshes": result}


# Run only after recording. Inspect all combinations in a fresh default
# pose so a moving root cannot masquerade as a working distal channel.
LIFT_GRID = """
() => {
  const m=subject,n=m.getParameterCount(),idx=new Map();
  const reset=()=>{
    for(let i=0;i<n;i++){
      m.setParameterValueByIndex(i,m.getParameterDefaultValue(i));
      idx.set(m.getParameterId(i).getString().s,i);
    }
    m.update();
  };
  reset();
  const records={};
  for(const [base,p] of idx){
    if(!base.endsWith('Float'))continue;
    const tip=base.slice(0,-5)+'Flex',q=idx.get(tip);
    if(q===undefined)continue;
    const result={},levels=i=>[m.getParameterMinimumValue(i),
      m.getParameterDefaultValue(i),m.getParameterMaximumValue(i)];
    for(const x of levels(p)){
      m.setParameterValueByIndex(p,x);
      m.setParameterValueByIndex(q,levels(q)[0]);
      m.update();
      const rest=Array.from({length:m.getDrawableCount()},(_,i)=>
        m.getDrawableVertexPositions(i).slice());
      m.setParameterValueByIndex(q,levels(q)[2]);
      m.update();
      for(let i=0;i<rest.length;i++){
        let r=rest[i],v=m.getDrawableVertexPositions(i),s=0;
        for(let j=0;j<v.length;j++)s+=(v[j]-r[j])**2;
        const id=m.getDrawableId(i).getString().s;
        (result[id]??=[]).push(Math.sqrt(2*s/v.length)*m.getPixelsPerUnit());
      }
    }
    records[tip]={base,levels:levels(p),meshes:Object.fromEntries(
      Object.entries(result).filter(([,v])=>v[1]>.05)
      .map(([k,v])=>[k,{rms_span_px:v,relative_at_extremes:[v[0]/v[1],v[2]/v[1]]}]))};
    reset();
  }
  return records;
}
"""


def pitch_at(t):
    """Full vertical sweeps at 0.5, 1 and 1.5 Hz, each followed by a release."""
    if not 0 <= t < 12 or t % 4 >= 3:
        return 0, 0
    return 0, math.sin(math.pi * (1 + int(t // 4)) * (t % 4))


def _longest_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(max(edges[1::2] - edges[::2], default=0))


def summarize_pitch(meta):
    """Separate saturation of a native channel from actual mesh dwell."""
    visible = [layer for layer in meta["layers"] if layer["alpha"] > 0.2]
    samples = meta["samples"]
    if not visible or len(samples) != 720:
        raise ValueError("俯仰测量需要完整的 720 个样本和可见网格")
    height = max(x["box"][3] for x in visible) - min(x["box"][1] for x in visible)
    if height <= 0:
        raise ValueError("可见模型高度无效")
    windows = [slice(start, start + 180) for start in (0, 240, 480)]
    values = np.asarray([s[1] for s in samples], dtype=float)
    params = {}
    for k, axis in enumerate(meta["params"]):
        low, high = meta["limits"][k]
        v = values[:, k]
        if np.ptp(v) < 1e-4 or not np.isfinite(v).all():
            continue
        params[axis] = {
            "range": [low, high],
            "values": v.tolist(),
            "longest_limit_frames": [
                max(_longest_run(v[w] <= low + 1e-5), _longest_run(v[w] >= high - 1e-5))
                for w in windows
            ],
        }
    meshes = {}
    for layer in visible:
        y = np.array([s[0][layer["i"]][3:8:2] for s in samples], dtype=float)
        if not np.isfinite(y[:, [0, 2]]).all():
            continue
        y = (y - y[0]) * 100 / height
        relative = y[:, 2] - y[:, 0]
        meshes[layer["id"]] = {
            "vertices": layer["vertices"],
            "triangles": layer["triangles"],
            "bands": {
                name: col.round(5).tolist()
                for name, col in zip(("top", "middle", "bottom"), y.T, strict=True)
                if np.isfinite(col).all()
            },
            "span_pct": [round(float(np.ptp(relative[w])), 5) for w in windows],
            "slow_intervals": [
                _longest_run(np.abs(np.diff(relative[w])) < 0.005 * np.ptp(relative[w]))
                if np.ptp(relative[w]) > 0.05
                else None
                for w in windows
            ],
        }
    return {
        "status": "measured",
        "unit": "percent of neutral visible height, positive up",
        "frequencies_hz": [0.5, 1, 1.5],
        "parameters": params,
        "meshes": meshes,
    }
