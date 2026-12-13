"""Check native mount registration, manual extremes and gravity with the shipped player."""

import itertools

import numpy as np

from ..rigging.mesh_fit import _SAMPLE_POSES, diagnose
from .binding_review import _angles
from .native_motion import _open_player

_LIVE = """
({axes,drops})=>{
  const m=subject, unit=m.getPixelsPerUnit();
  const ids=Array.from({length:m.getDrawableCount()},(_,i)=>m.getDrawableId(i).getString().s);
  const names=Array.from({length:m.getParameterCount()},(_,i)=>m.getParameterId(i).getString().s);
  const byId=Object.fromEntries(axes.map(id=>[id,names.indexOf(id)]));
  if(Object.values(byId).some(i=>i<0))throw Error('缺少已绑定的耳饰参数');
  const zero={ParamAngleX:0,ParamAngleY:0,ParamAngleZ:0};
  const ranges=Object.keys(zero).map(id=>m.getParameterMaximumValue(names.indexOf(id)));
  const maxRoll=Math.min(24,ranges[2]*.8);
  let frame=-60;
  stepFrame({frame:frame++,drive:zero,view:"head"});
  const run=drive=>stepFrame({frame:frame++,drive});
  while(frame<0)run(zero);
  const points=()=>Object.fromEntries(drops.map(k=>[k,Array.from(
     m.getDrawableVertexPositions(ids.indexOf(k)),v=>v*unit)]));
  const held=[points()], series=Object.fromEntries(axes.map(id=>[id,[]]));
  for(const roll of [maxRoll,-maxRoll]){
    for(let j=0;j<96;j++)run({...zero,ParamAngleZ:roll});
    held.push(points());
  }
  for(let j=0;j<90;j++)run(zero);
  for(let i=0;i<240;i++){
    const t=2*Math.PI*i/90;
    run(i<180?{...zero,ParamAngleX:.72*ranges[0]*Math.sin(t),ParamAngleY:.7*ranges[1]*Math.sin(2*t)}:zero);
    for(const [id,k] of Object.entries(byId))series[id].push(m.getParameterValueByIndex(k));
  }
  return {held,series,ranges,maxRoll};
}
"""


def inspect_mounts(browser, folder, follow):
    wings = follow.get("ear_wings", {})
    drops = follow.get("ear_hooks", {})
    items = {
        mesh: row
        for mesh, row in {**wings, **drops}.items()
        if row.get("manual") and row.get("axis")
    }
    if not items:
        return {}
    axes = {v["axis"] for v in items.values()}
    targets = sorted(items.keys() | {row["ear"] for row in wings.values()})
    page = _open_player(browser, folder, 240, track_surfaces=False)
    try:
        live = page.evaluate(
            _LIVE, {"axes": sorted(axes), "drops": list(drops.keys() & items.keys())}
        )
        x, y, _ = live["ranges"]
        # Include off-knot views as well as both limits and the centre pose.
        poses = [{}] + [
            {"ParamAngleX": x * u, "ParamAngleY": y * v, **dict.fromkeys(axes, swing)}
            for u, v, swing in itertools.product(
                (-1, -7 / 9, -0.5, -0.2, 0, 0.2, 0.5, 7 / 9, 1),
                (-1, -2 / 3, 0, 2 / 3, 1),
                (-1, -0.5, 0, 0.5, 1),
            )
        ]
        for key in ("axis", "manual"):
            poses.extend({r[key]: s for r in items.values()} for s in (-1, 1))
        sample = page.evaluate(_SAMPLE_POSES, {"targets": targets, "axes": [], "poses": poses})
    finally:
        page.close()
    xy, tri = {}, {}
    for d in sample["drawables"]:
        xy[d["id"]] = np.asarray(d["positions"]).reshape(len(poses), -1, 2)
        tri[d["id"]] = np.asarray(d["tri"], dtype=int).reshape(-1, 3)
    if not all(np.isfinite(v).all() for v in xy.values()):
        raise ValueError("耳饰坐标无效")
    issues = []
    folds = diagnose({"xy": xy, "tri": tri, "poses": poses})
    for mesh, row in folds.items():
        if row["max_fold_px2"] >= 0.5:
            issues.append(f"{mesh} 耳侧挂件组合姿态翻面")
    results = {}
    for mesh, row in items.items():
        path = xy[mesh]
        signal = np.asarray(live["series"][row["axis"]])
        peak = float(np.max(np.abs(signal)))
        stats = results[mesh] = {
            "physics_peak": round(peak, 4),
            "settled": round(float(signal[-1]), 4),
        }
        if not np.isfinite(signal).all() or peak < 0.01 or abs(signal[-1]) > 0.06:
            issues.append(f"{mesh} 物理未响应或未回稳")
        root = path[:, row["root_vertices"]].mean(1)
        radius = np.linalg.norm(path - root[:, None], axis=2)
        far = radius[0] > 0.5 * radius[0].max()
        if not far.any():
            raise ValueError(f"{mesh} 找不到远端网格")
        span = float(radius[0].max())
        # Isolate each actuator at zero yaw. Perspective foreshortening
        # during a turn is intentional and must not count as material strain.
        for label, pos in (("physics", slice(-4, -2)), ("manual", slice(-2, None))):
            error = float(abs(radius[pos][:, far] / radius[0, far] - 1).max())
            drift = float(np.linalg.norm(root[pos] - root[0], axis=1).max())
            travel = float(np.linalg.norm(path[pos] - path[0], axis=2).max(1).min())
            stats[label] = {
                "root_px": round(drift, 4),
                "relative_length_error": round(error, 5),
                "travel_px": round(travel, 3),
            }
            if error > 0.06 or drift > max(1.0, span * 0.035) or travel < span * 0.025:
                issues.append(f"{mesh} {label} 挂点或形变异常")
        if mesh in wings:
            support = xy[row["ear"]][:, row["ear_vertex"]]
            offset = root - support
            slip = np.linalg.norm(offset[:-4] - offset[0], axis=1)
            stats["max_root_slip_px"] = round(float(slip.max()), 4)
            stats["worst_pose"] = poses[int(slip.argmax())]
            if slip.max() > max(1.0, span * 0.015):
                issues.append(f"{mesh} 翼根偏离耳侧 {slip.max():.2f}px")
        else:
            held = np.asarray([frame[mesh] for frame in live["held"]]).reshape(3, -1, 2)
            tilt = _angles(held[1:], held[0])
            stats["held_roll_error_deg"] = tilt.round(3).tolist()
            if abs(tilt).max() > max(3.0, 0.16 * live["maxRoll"]):
                issues.append(f"{mesh} 歪头停稳后耳坠没有自然回垂")
    return {
        "poses": len(poses) - 5,
        "held_roll_deg": live["maxRoll"],
        "orbit_and_settle_frames": 240,
        "folds": folds,
        "parts": results,
        "issues": issues,
    }
