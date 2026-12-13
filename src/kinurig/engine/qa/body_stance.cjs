// Measure full-body leg geometry and torso travel across BodyAngleX / BodyAngleY / BodyAngleZ.
// Runs directly on the exported MIT p2l_runtime.wasm with zero external dependencies.
const fs = require('node:fs');
const path = require('node:path');
const progress = require('./solver_progress.cjs');

function stringAt(rt, pointer) {
  const memory = new Uint8Array(rt.memory.buffer);
  return new TextDecoder().decode(memory.subarray(pointer, memory.indexOf(0, pointer)));
}

function shapeError(rest, pose) {
  const count = rest.length / 2;
  if (!count) return 0;
  let ax = 0, ay = 0, bx = 0, by = 0;
  for (let i = 0; i < rest.length; i += 2) {
    ax += rest[i]; ay += rest[i + 1];
    bx += pose[i]; by += pose[i + 1];
  }
  ax /= count; ay /= count; bx /= count; by /= count;
  let before = 0, after = 0, dot = 0, cross = 0;
  for (let i = 0; i < rest.length; i += 2) {
    const x = rest[i] - ax, y = rest[i + 1] - ay;
    const u = pose[i] - bx, v = pose[i + 1] - by;
    before += x * x + y * y;
    after += u * u + v * v;
    dot += x * u + y * v;
    cross += x * v - y * u;
  }
  return before > 1 ? Math.sqrt(Math.max(0, before + after - 2 * Math.hypot(dot, cross)) / before) : 0;
}

function boundsOf(verts) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  let sumX = 0, sumY = 0;
  const n = verts.length / 2;
  for (let i = 0; i < verts.length; i += 2) {
    const x = verts[i], y = verts[i + 1];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    sumX += x; sumY += y;
  }
  return {
    minX, maxX, minY, maxY,
    cx: n ? sumX / n : 0,
    cy: n ? sumY / n : 0,
    width: maxX - minX,
    height: maxY - minY,
  };
}

// Compute signed inner gap between left-on-screen leg and right-on-screen leg across vertical slices.
// Negative value means the two legs have crossed/overlapped in that slice.
function minSliceGap(leftVerts, rightVerts, slices = 8) {
  const lb = boundsOf(leftVerts), rb = boundsOf(rightVerts);
  const top = Math.max(lb.minY, rb.minY);
  const bottom = Math.min(lb.maxY, rb.maxY);
  const span = bottom - top;
  if (span <= 2) return 0;
  let worstGap = Infinity;
  // Inspect the lower 75% (from upper-mid thigh down to ankle) where knee/calf crossover happens.
  for (let s = 2; s < slices; s++) {
    const y0 = top + (span * s) / slices;
    const y1 = top + (span * (s + 1)) / slices;
    let leftInner = -Infinity;
    let rightInner = Infinity;
    for (let i = 0; i < leftVerts.length; i += 2) {
      if (leftVerts[i + 1] >= y0 && leftVerts[i + 1] <= y1) {
        if (leftVerts[i] > leftInner) leftInner = leftVerts[i];
      }
    }
    for (let i = 0; i < rightVerts.length; i += 2) {
      if (rightVerts[i + 1] >= y0 && rightVerts[i + 1] <= y1) {
        if (rightVerts[i] < rightInner) rightInner = rightVerts[i];
      }
    }
    if (Number.isFinite(leftInner) && Number.isFinite(rightInner)) {
      const gap = rightInner - leftInner;
      if (gap < worstGap) worstGap = gap;
    }
  }
  return Number.isFinite(worstGap) ? worstGap : 0;
}

async function measureBodyStance(folder) {
  const config = JSON.parse(fs.readFileSync(path.join(folder, 'wallpaper_config.json'), 'utf8'));
  const bytes = fs.readFileSync(path.join(folder, config.modelPath));
  const wasm = fs.readFileSync(path.join(folder, 'p2l_runtime.wasm'));
  const { instance } = await WebAssembly.instantiate(wasm);
  const rt = instance.exports;
  const input = rt.p2l_alloc(bytes.length);
  const error = rt.p2l_alloc(512);
  new Uint8Array(rt.memory.buffer).set(bytes, input);
  const rig = rt.p2l_rig_load(input, bytes.length, error, 512);
  if (!rig) throw Error(stringAt(rt, error));

  try {
    rt.p2l_behaviors(rig, 0);
    rt.p2l_set_advanced(rig, 0);
    rt.p2l_evaluate(rig);

    const meshCount = rt.p2l_mesh_count(rig);
    const meshes = Array.from({ length: meshCount }, (_, i) => ({
      index: i,
      id: stringAt(rt, rt.p2l_mesh_id(rig, i)),
      opacity: rt.p2l_mesh_opacity(rig, i),
    }));
    const paramCount = rt.p2l_parameter_count(rig);
    const params = new Map(
      Array.from({ length: paramCount }, (_, i) => [stringAt(rt, rt.p2l_parameter_id(rig, i)), i])
    );

    const readVerts = (idx) => {
      const count = 2 * rt.p2l_mesh_vertex_count(rig, idx);
      return new Float32Array(new Float32Array(rt.memory.buffer, rt.p2l_mesh_vertices(rig, idx), count));
    };

    const pickLargest = (re) =>
      meshes
        .filter((m) => re.test(m.id) && m.opacity > 0.2)
        .map((m) => ({ ...m, verts: readVerts(m.index) }))
        .map((m) => ({ ...m, bounds: boundsOf(m.verts) }))
        .sort((a, b) => b.bounds.height * b.bounds.width - a.bounds.height * a.bounds.width)[0];

    const legL = pickLargest(/^ArtMesh(?:Legwear|Leg)L\d*$/i);
    const legR = pickLargest(/^ArtMesh(?:Legwear|Leg)R\d*$/i);
    const torso = pickLargest(/^ArtMesh(?:Topwear|Bodice|Shirt|Torso)\d*$/i);

    if (!legL || !legR) {
      return { status: 'not_applicable', reason: 'No bilateral standing leg meshes' };
    }

    const ordered = [legL, legR].sort((a, b) => a.bounds.cx - b.bounds.cx);
    const screenLeft = ordered[0];
    const screenRight = ordered[1];
    const legLength = Math.max(screenLeft.bounds.height, screenRight.bounds.height, 1);
    const restGap = minSliceGap(screenLeft.verts, screenRight.verts);
    const restLeftVerts = screenLeft.verts;
    const restRightVerts = screenRight.verts;
    const restTorsoBounds = torso ? torso.bounds : null;

    // Measure the same ring of vertices in each pose. The lower-leg gap and
    // Procrustes shape error cannot detect a rigid thigh slipping out of a skirt.
    const rootY = Math.min(legL.bounds.minY,legR.bounds.minY);
    const belt = meshes.filter(m=>/^ArtMesh(?:Bottomwear|Skirt|Pants)\d*$/i.test(m.id) && m.opacity>.5)
      .map(m=>({...m, verts:readVerts(m.index)}))
      .map(m=>({...m,bounds:boundsOf(m.verts)}))
      .filter(m=>m.bounds.minY<=rootY+.045*legLength && m.bounds.maxY>rootY+.08*legLength
        && m.bounds.minX<screenLeft.bounds.cx && m.bounds.maxX>screenRight.bounds.cx)
      .sort((a,b)=>a.bounds.height-b.bounds.height)[0];
    function horizontalShift(mesh, v, top, bottom) {
      let sum=0,n=0;
      for(let i=0;i<mesh.verts.length;i+=2) {
        if(mesh.verts[i+1]<top||mesh.verts[i+1]>bottom)continue;
        sum+=v[i]-mesh.verts[i];n++;
      }
      return n?sum/n:null;
    }
    const rootShift=(m,v)=>horizontalShift(m,v,rootY-.025*legLength,rootY+.095*legLength);
    let worstSeam=null,footDrift=0;
    const bx = params.get('ParamBodyAngleX');
    const by = params.get('ParamBodyAngleY');
    const bz = params.get('ParamBodyAngleZ');
    const sweep = [
      { label: 'body_x_neg', values: { ParamBodyAngleX: -10 } },
      { label: 'body_x_pos', values: { ParamBodyAngleX: 10 } },
      { label: 'body_y_neg', values: { ParamBodyAngleY: -10 } },
      { label: 'body_y_pos', values: { ParamBodyAngleY: 10 } },
      { label: 'body_z_neg', values: { ParamBodyAngleZ: -10 } },
      { label: 'body_z_pos', values: { ParamBodyAngleZ: 10 } },
    ];

    for (const x of [-8,8]) for (const y of [-6,6]) for (const z of [-4,4]) {
      sweep.push({label:`turn_${x}_${y}_${z}`, values: {
        ParamBodyAngleX:x, ParamBodyAngleY:y, ParamBodyAngleZ:z,
      }});
    }
    const weight = params.get("ParamSkelWeight");
    for(const sign of [-1,1])sweep.push({
      label:"follow_"+(sign>0?"pos":"neg"),
      values:{ParamBodyAngleX:7*sign,ParamBodyAngleZ:1.5*sign,ParamSkelWeight:.13*sign},
    });
    // Sample the actual exported endpoints. Body rotations alone never exercise
    // the IK inner-knee axis, and the authored motion uses only a small subset.
    const knees=params.get("ParamSkelKneesIn"), bend=params.get("ParamSkelCrouch");
    const range=rt.p2l_alloc(12);
    function peak(index){
      if(index===undefined)return 0;
      rt.p2l_parameter_range(rig,index,range,range+4,range+8);
      return new Float32Array(rt.memory.buffer,range,3)[1];
    }
    const inward=peak(knees), crouch=peak(bend);
    rt.p2l_dealloc(range,12);
    for(const [label,press,sink] of [["knees",1,0],["bend",0,1],["combined",1,1]]){
      if((press&&!inward)||(sink&&!crouch))continue;
      for(const direction of [0,-1,1]){
        sweep.push({label:label+"_"+direction,values:{ParamSkelKneesIn:inward*press,
          ParamSkelCrouch:crouch*sink,ParamSkelWeight:direction*.12,
          ParamBodyAngleX:direction*5,ParamBodyAngleY:-3*sink}});
      }
    }
    const poses = {};
    let maxKneeDrift=0;
    let worstShapeError = 0;
    let worstGapDrop = 0;
    let worstMinGap = Infinity;
    let maxTorsoShiftRatio = 0;
    let maxTorsoDropRatio = 0;

    for (const item of sweep) {
      if(knees!==undefined)rt.p2l_set_parameter(rig,knees,item.values.ParamSkelKneesIn??0);
      if(bend!==undefined)rt.p2l_set_parameter(rig,bend,item.values.ParamSkelCrouch??0);
      if(weight!==undefined)rt.p2l_set_parameter(rig,weight,item.values.ParamSkelWeight??0);
      if (bx !== undefined) rt.p2l_set_parameter(rig, bx, item.values.ParamBodyAngleX ?? 0);
      if (by !== undefined) rt.p2l_set_parameter(rig, by, item.values.ParamBodyAngleY ?? 0);
      if (bz !== undefined) rt.p2l_set_parameter(rig, bz, item.values.ParamBodyAngleZ ?? 0);
      rt.p2l_evaluate(rig);
      progress();

      const lv = readVerts(screenLeft.index);
      const rv = readVerts(screenRight.index);
      const errL = shapeError(restLeftVerts, lv);
      const errR = shapeError(restRightVerts, rv);
      const maxErr = Math.max(errL, errR);
      const gap = minSliceGap(lv, rv);
      const gapDrop = (restGap - gap) / legLength;

      let torsoShiftRatio = 0;
      let torsoDropRatio = 0;
      if (torso && restTorsoBounds) {
        const tb = boundsOf(readVerts(torso.index));
        torsoShiftRatio = Math.abs(tb.cx - restTorsoBounds.cx) / legLength;
        torsoDropRatio = Math.abs(tb.cy - restTorsoBounds.cy) / legLength;
      }

      const shifts=belt?[rootShift(belt,readVerts(belt.index)),rootShift(screenLeft,lv),rootShift(screenRight,rv)]:[];
      let seam=null;
      if(shifts.length && shifts.every(Number.isFinite)){
        const [garment,left,right]=shifts;
        seam={belt_dx_px:garment,left_root_dx_px:left,right_root_dx_px:right,
          slip_px:Math.max(Math.abs(garment-left),Math.abs(garment-right))};
        worstSeam=Math.max(worstSeam||0,seam.slip_px);
        for(const key in seam)seam[key]=Number(seam[key].toFixed(2));
      }
      for(const [m,v] of [[screenLeft,lv],[screenRight,rv]]){
        const dy=m.bounds.minY+legLength*.45;
        const knee=horizontalShift(m,v,dy-.07*legLength,dy+.07*legLength);
        if(knee!==null)maxKneeDrift=Math.max(maxKneeDrift,Math.abs(knee));
        const dx=horizontalShift(m,v,m.bounds.maxY-legLength*.06,m.bounds.maxY);
        if(dx!==null)footDrift=Math.max(footDrift,Math.abs(dx));
      }
      poses[item.label] = {
        inputs:item.values,
        ...(seam?{seam}:{}),
        leg_shape_error_left: Number(errL.toFixed(4)),
        leg_shape_error_right: Number(errR.toFixed(4)),
        min_leg_gap_px: Number(gap.toFixed(2)),
        gap_drop_ratio: Number(gapDrop.toFixed(4)),
        torso_shift_leg_ratio: Number(torsoShiftRatio.toFixed(4)),
        torso_drop_leg_ratio: Number(torsoDropRatio.toFixed(4)),
      };

      if (maxErr > worstShapeError) worstShapeError = maxErr;
      if (gapDrop > worstGapDrop) worstGapDrop = gapDrop;
      if (gap < worstMinGap) worstMinGap = gap;
      if (torsoShiftRatio > maxTorsoShiftRatio) maxTorsoShiftRatio = torsoShiftRatio;
      if (torsoDropRatio > maxTorsoDropRatio) maxTorsoDropRatio = torsoDropRatio;
    }

    return {
      status: 'measured',
      meshes: {
        belt:belt?.id || null,
        screen_left_leg: screenLeft.id,
        screen_right_leg: screenRight.id,
        torso: torso ? torso.id : null,
      },
      leg_widths_px: Object.fromEntries([screenLeft,screenRight].map(m=>[m.id,+m.bounds.width.toFixed(2)])),
      leg_length_px: Number(legLength.toFixed(2)),
      rest_min_leg_gap_px: Number(restGap.toFixed(2)),
      summary: {
        ...(worstSeam!==null?{max_hip_slip_px:+worstSeam.toFixed(2),max_hip_slip_leg_ratio:+(worstSeam/legLength).toFixed(4)}:{}),
        max_ankle_drift_px:+footDrift.toFixed(2),
        max_knee_drift_leg_ratio:+(maxKneeDrift/legLength).toFixed(4),
        max_leg_shape_error: Number(worstShapeError.toFixed(4)),
        worst_min_leg_gap_px: Number(worstMinGap.toFixed(2)),
        max_leg_gap_drop_ratio: Number(worstGapDrop.toFixed(4)),
        max_torso_shift_leg_ratio: Number(maxTorsoShiftRatio.toFixed(4)),
        max_torso_drop_leg_ratio: Number(maxTorsoDropRatio.toFixed(4)),
      },
      poses,
    };
  } finally {
    rt.p2l_rig_free(rig);
  }
}

measureBodyStance(process.argv[2])
  .then((res) => process.stdout.write(JSON.stringify(res)))
  .catch((err) => {
    console.error(err.message);
    process.exitCode = 1;
  });
