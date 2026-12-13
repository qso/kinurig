async ({retired, edited, tolerance}) => {
  const sdk = window.CubismStudioSDK;
  sdk.CubismFramework.startUp();
  sdk.CubismFramework.initialize(256 * 1024 * 1024);
  const mocs = [], models = [];
  try {
    for (const id of ['before','after']) {
      const bytes = await (await fetch('/' + id + '.moc3')).arrayBuffer();
      const moc = sdk.CubismMoc.create(bytes, true);
      if (!moc) throw Error('Invalid native Cubism MOC3');
      mocs.push(moc); models.push(moc.createModel());
    }
    const [a,b] = models;
    const schema = m => ({
      params:Array.from({length:m.getParameterCount()}, (_,i) => [
        m.getParameterId(i).getString().s, m.getParameterMinimumValue(i),
        m.getParameterMaximumValue(i), m.getParameterDefaultValue(i)]),
      drawables:Array.from({length:m.getDrawableCount()}, (_,i) => m.getDrawableId(i).getString().s),
    });
    const {params,drawables} = schema(a);
    const sameSchema = JSON.stringify(schema(a)) === JSON.stringify(schema(b));
    if (!sameSchema) return {pass:false,reason:'Cubism parameter or drawable contract changed'};
    const topology = drawables.every((_,i) => {
      const x=a.getDrawableVertexIndices(i), y=b.getDrawableVertexIndices(i);
      return a.getDrawableVertexCount(i) === b.getDrawableVertexCount(i)
        && x.length === y.length && x.every((value,k)=>value === y[k]);
    });
    if (!topology) return {pass:false,reason:'Cubism triangle topology changed'};
    const visibleRetired = new Set(retired), modified = new Set(edited);
    const ppu=a.getModel().canvasinfo.PixelsPerUnit;
    if (!(ppu > 0) || ppu!==b.getModel().canvasinfo.PixelsPerUnit) throw Error('Invalid MOC pixels-per-unit');
    const samples=[['neutral',{}],['left/up',{ParamAngleX:-.9,ParamAngleY:.8,ParamEyeBallX:-.9}],
      ['right/down',{ParamAngleX:.9,ParamAngleY:-.8,ParamEyeBallX:.9}],
      ['upper body',{ParamBodyAngleY:.45,ParamArmRA:.3,ParamArmLA:.3}]];
    for (const [id] of params) {
      if (/^(ParamPose|ParamFan|ParamStudio|ParamLeg)/.test(id))
        samples.push([id+' min',{[id]:-1}], [id+' max',{[id]:1}]);
    }
    const shots=[];
    for (const [name,values] of samples) {
      for (const m of models) {
        for (let i=0;i<params.length;i++) {
          const [id,lo,hi,neutral]=params[i], f=values[id]||0;
          m.setParameterValueByIndex(i,neutral+Math.abs(f)*((f<0?lo:hi)-neutral));
        }
        m.update();
      }
      let otherMax=0, editedMax=0, retiredOpacity=0, opacityDelta=0;
      for (let i=0;i<drawables.length;i++) {
        const id=drawables[i];
        if (visibleRetired.has(id)) {
          retiredOpacity=Math.max(retiredOpacity,b.getDrawableOpacity(i));
          continue;
        }
        opacityDelta=Math.max(opacityDelta, Math.abs(a.getDrawableOpacity(i)-b.getDrawableOpacity(i)));
        const x=a.getDrawableVertexPositions(i), y=b.getDrawableVertexPositions(i);
        let worst=0;
        for (let k=0;k<x.length;k+=2) worst=Math.max(worst,Math.hypot(x[k]-y[k],x[k+1]-y[k+1])*ppu);
        if (modified.has(id)) editedMax=Math.max(editedMax,worst);
        else otherMax=Math.max(otherMax,worst);
      }
      shots.push({name,other_max_px:otherMax,edited_max_px:editedMax,retired_opacity:retiredOpacity,opacity_delta:opacityDelta});
    }
    return {pass:shots.every(x=>x.other_max_px<=tolerance&&x.retired_opacity<=.0001&&x.opacity_delta<=.0001),
      parameters:params.length,meshes:drawables.length,topology,vertex_tolerance_px:tolerance,shots};
  } finally {
    models.forEach((model,i)=>mocs[i].deleteModel(model));
    mocs.forEach(moc=>moc.release());
    sdk.CubismFramework.dispose();
  }
}
