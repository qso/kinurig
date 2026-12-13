async ({pack, fan, native}) => {
  let ids, set, update, opacity, vertices, start, step;
  let cleanup = () => {};
  if (native) {
    const sdk = window.CubismStudioSDK, buffer = await (await fetch('/qa-arm.moc3')).arrayBuffer();
    sdk.CubismFramework.startUp();
    sdk.CubismFramework.initialize(Math.max(64*1024*1024,Math.ceil(buffer.byteLength*4/65536)*65536));
    const moc=sdk.CubismMoc.create(buffer,true), model=moc.createModel();
    const params=Array.from({length:model.getParameterCount()},(_,i)=>model.getParameterId(i).getString().s);
    ids=Array.from({length:model.getDrawableCount()},(_,i)=>model.getDrawableId(i).getString().s);
    set=(id,val)=>{const i=params.indexOf(id); if(i<0)throw Error("MOC3 参数缺失 "+id);model.setParameterValueByIndex(i,val);};
    update=()=>model.update();
    opacity=i=>model.getDrawableOpacity(i);
    vertices=i=>Array.from(model.getDrawableVertexPositions(i));
    const clip=await (await fetch('/qa-arm.motion3.json')).arrayBuffer();
    const motion=sdk.CubismMotion.create(clip,clip.byteLength);
    motion.setEffectIds(new sdk.csmVector(),new sdk.csmVector());
    const manager=new sdk.CubismMotionManager();
    start=()=>{model.saveParameters();manager.startMotionPriority(motion,false,3);};
    step=()=>{model.loadParameters();manager.updateMotion(model,1/60);model.update();};
    cleanup=()=>{manager.release();motion.release();moc.deleteModel(model);moc.release();};
  } else {
    const p=window.posePackPlayer();
    p.play(null);p.expression(null);p.rt.p2l_behaviors(p.rig,0);p.setAdvanced(0);
    for(const v of p.parameterRanges())p.setParameter(v.id,v.default);
    ids=p.meshIds;
    set=(id,val)=>{if(!p.parameters.includes(id))throw Error('P2L 参数缺失 '+id);p.setParameter(id,val);};
    update=()=>p.rt.p2l_evaluate(p.rig);
    opacity=i=>p.rt.p2l_mesh_opacity(p.rig,i);
    vertices=i=>Array.from(p.meshVertices(i));
    start=()=>p.play(pack.motion);
    step=()=>p.update(1/60);
    cleanup=()=>p.play(null);
  }
  function index(id){let i=ids.indexOf(id);if(i<0)throw Error("缺少替换网格 "+id);return i;}
  const hand=index(pack.hand_mesh), arm=index(pack.arm_mesh);
  function visible(list){return list.map(id=>opacity(index(id)));}
  function values(){return {
    rest:visible(pack.neutral_meshes), alternate:[opacity(arm),opacity(hand)],
    opposite: fan ? {rest:visible(fan.neutral_meshes), alternate:visible([fan.arm_mesh,fan.hand_mesh,...fan.blade_meshes])} : null,
  };}
  const at=(p,w,f)=>{set(pack.pose,p);set(pack.wrist,w);if(fan)set(fan.pose,f);update();return values();};
  const rest=v=>v.rest.every(n=>n>.92)&&v.alternate.every(n=>n<.04);
  const posed=v=>v.rest.every(n=>n<.04)&&v.alternate.every(n=>n>.92);
  function displacement(a,b){let max=0; for(let i=0;i<a.length;i+=2)max=Math.max(max,Math.hypot(a[i]-b[i],a[i+1]-b[i+1]));return max;}
  try {
    const neutral=at(0,0,0), shown=at(1,-1,0);
    const a=vertices(hand), fixed=vertices(arm);at(1,1,0);
    const b=vertices(hand), armdelta=displacement(fixed,vertices(arm));
    const xs=a.filter((_,i)=>i%2===0),ys=a.filter((_,i)=>i%2);
    const handSize=Math.hypot(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys));
    const wristTravel=displacement(a,b)/Math.max(1e-8,handSize);
    const both=at(1,0,1), fanAlone=at(0,0,1), released=at(0,0,0);
    const checks={neutral_and_release:rest(neutral)&&rest(released), authored_arm:posed(shown),
      separate_wrist:wristTravel>.07&&wristTravel<.62&&armdelta/Math.max(1e-8,handSize)<.035,
      switch_samples:Array.from({length:201},(_,i)=>at(i/200,0,0))
        .every(v=>Math.min(Math.max(...v.rest),Math.max(...v.alternate))<.04)};
    if(fan)checks.both_arms_independent=posed(both)&&posed(both.opposite)&&rest(fanAlone)&&posed(fanAlone.opposite)&&rest(shown.opposite);
    at(0,0,0);start(); const frames={};
    for(let i=1;i<=185;i++){step();if([34,83,181].includes(i))frames[i]=values();}
    checks.native_invitation_and_return=posed(frames[34])&&posed(frames[83])&&rest(frames[181]);
    return {checks, wrist_travel_hand_diagonal:wristTravel, arm_travel_hand_diagonal:armdelta/handSize, neutral,shown,both,fanAlone,released,motion_frames_60fps:frames};
  } finally {cleanup();}
}
