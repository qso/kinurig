// Rehearse the native painted meshes, including both the open aperture and closed-only lid.
({poses, box}) => {
  const player = window.posePackPlayer();
  const canvas = player.canvas;
  const draw = player.drawCommand.bind(player);
  const defaults = Object.fromEntries(player.parameterRanges().map(p => [p.id,p.default]));
  const scale = Math.min(1, 2800/player.height);
  canvas.style.width = Math.round(player.width*scale) + 'px';
  canvas.style.height = Math.round(player.height*scale) + 'px';
  player.setAdvanced(player.advancedFeatures);

  const ids = player.meshIds.filter(id => /^ArtMesh(Irides|EyeClose)[LR]\d*$/.test(id));
  const frames = [];
  function crop(id) {
    player.drawCommand = (i, surface) => { if (!id || player.meshIds[i] === id) draw(i, surface); };
    player.draw();
    const sx = canvas.width/player.width, sy = canvas.height/player.height;
    const tile = document.createElement('canvas');
    tile.width = Math.round((box[2]-box[0])*sx);
    tile.height = Math.round((box[3]-box[1])*sy);
    const ctx=tile.getContext('2d');
    ctx.drawImage(canvas,-Math.round(box[0]*sx),-Math.round(box[1]*sy));
    if (!id) return tile.toDataURL().split(',')[1];
    const pix=ctx.getImageData(0,0,tile.width,tile.height).data;
    let sum=0, cen=0, paintedColumns=0, detailedColumns=0;
    for (let x=0; x<tile.width; x++) {
      let points=0;
      const min=[255,255,255], max=[0,0,0];
      for (let y=0; y<tile.height; y++) {
        const i=(y*tile.width+x)*4, alpha=pix[i+3]/255;
        sum+=alpha; cen+=alpha*x;
        if(alpha < .70) continue;
        points++;
        for(let ch=0; ch<3; ch++){min[ch]=Math.min(min[ch],pix[i+ch]);max[ch]=Math.max(max[ch],pix[i+ch]);}
      }
      if(points>=2){
        paintedColumns++;
        if(max.some((v,ch)=>v-min[ch]>=40)) detailedColumns++;
      }
    }
    return {alpha_area:sum, center_x:sum ? cen/sum : 0, painted_columns:paintedColumns,
      detailed_columns:detailedColumns, rendered_scale:sx};
  }
  try {
    for(const [name,values] of poses) {
      for(const [id,value] of Object.entries({...defaults,...values})) player.setParameter(id,value);
      for(let i=0;i<100;i++) player.update(1/60);
      frames.push({name, frame:crop(null), meshes:Object.fromEntries(ids.map(id=>[id,crop(id)]))});
    }
  } finally { player.drawCommand=draw; }
  return frames;
}
