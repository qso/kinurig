// Rehearse the published WebGL rig at deterministic poses, using its own player and solver.
export async function load() {
  const { P2LPlayer } = await import("/p2l.js");
  const data = await (await fetch("/character.p2lrt")).arrayBuffer();
  const wasm = await (await fetch("/p2l_runtime.wasm")).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(wasm);
  const canvas = document.querySelector("canvas");
  const player = await P2LPlayer.fromBytes(canvas, instance.exports, new Uint8Array(data));
  const scale = Math.min(1, 1440 / Math.max(player.width, player.height));
  canvas.style.width = Math.round(player.width * scale) + "px";
  canvas.style.height = Math.round(player.height * scale) + "px";
  player.rt.p2l_behaviors(player.rig, 0);
  player.setAdvanced(0);
  const neutral = Object.fromEntries(player.parameterRanges().map(p => [p.id, p.default]));
  const { installPerformanceProbe } = await import("/performance.js");
  installPerformanceProbe(player, canvas, neutral);
  let dye = null;
  let solo = null;
  const drawCommand = player.drawCommand.bind(player);
  player.drawCommand = function (m, target) {
    if (!solo || solo.test(this.meshIds[m])) drawCommand(m, target);
  };
  const drawMesh = player.drawMesh.bind(player);
  player.drawMesh = function (m) {
    const loc = this.current?.loc;
    if (dye && loc?.multiply && loc?.screen) {
      this.gl.uniform3f(loc.multiply, 0, 0, 0);
      const color = dye.test(this.meshIds[m]) ? 1 : 0;
      this.gl.uniform3f(loc.screen, color, 0, color);
    }
    drawMesh(m);
  };
  function render(values) {
    for (const [id, value] of Object.entries({...neutral, ...values})) player.setParameter(id, value);
    for (let i = 0; i < 120; i++) player.update(1/60);
    player.draw();
  }
  window.capturePose = values => {
    dye = null;
    player.setAdvanced(Object.keys(values).some(id => id.startsWith("ParamStudio")) ? 0 : player.advancedFeatures);
    render(values);
    return canvas.toDataURL("image/png").split(",")[1];
  };
  window.earOpacity = names => Object.fromEntries(names.map(id => {
    const i=player.meshIds.indexOf(id);
    return [id,i<0?null:player.rt.p2l_mesh_opacity(player.rig,i)];
  }));
  window.yawSurfaces = ({values, box}) => {
    const snap = () => {
      const sx = canvas.width / player.width, sy = canvas.height / player.height;
      const tile = document.createElement("canvas");
      tile.width = Math.ceil((box[2] - box[0]) * sx);
      tile.height = Math.ceil((box[3] - box[1]) * sy);
      tile.getContext("2d").drawImage(canvas, -Math.round(box[0]*sx), -Math.round(box[1]*sy));
      return tile.toDataURL("image/png").split(",")[1];
    };
    player.setAdvanced(player.advancedFeatures);
    render(values);
    const pictures = {composite:snap()};
    try {
      // Leave the stencil passes intact. Selecting draw commands isolates the painted
      // skin and lips while still using the real alpha, compiled vertices and masks.
      for (const [key, pattern] of [["skin", /^ArtMeshFace\d*$/], ["lips", /^ArtMeshMouthClose\d*$/]]) {
        solo = pattern;
        player.draw();
        pictures[key] = snap();
      }
      solo = null;
      for (const side of ["L","R"]) {
        dye = new RegExp("^ArtMeshEars?" + side + "\\d*$");
        player.draw();
        pictures["ear"+side] = snap();
      }
    } finally {
      dye = null;
      solo = null;
    }
    return pictures;
  };
  window.measureDye = () => {
    player.setAdvanced(player.advancedFeatures);
    const groups = {
      eye: /^ArtMesh(?:Iris|Irides|Eyewhite)[LR]\d*$/i,
      mouth: /^ArtMesh(?:MouthOpen|Tongue|Teeth|Tooth)/i
    };
    const samples = [];
    for (const [region, pattern] of Object.entries(groups)) {
      dye = pattern;
      const meshes = player.meshIds.filter(name => pattern.test(name));
      const variations = [null];
      if (region === "eye") variations.push(
        ...["ParamExprStarEyes","ParamExprHeartEyes"].filter(id => player.parameters.includes(id)));
      for (const expression of variations) {
        for (const yaw of [-30, 0, 30]) {
          for (const open of [1,0]) {
            render({ParamAngleX: yaw, ParamEyeLOpen: open, ParamEyeROpen: open, ParamMouthOpenY: open,
              ...(expression ? {[expression]:1} : {})});
            const gl = player.gl;
            const pixels = new Uint8Array(canvas.width * canvas.height * 4);
            gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
            let magenta = 0;
            for (let n=0; n<pixels.length; n+=4) {
              if (pixels[n] >= 128 && pixels[n+1] < 32 && pixels[n+2] >= 128) magenta++;
            }
            samples.push({region, meshes, expression, yaw, open, magenta});
          }
        }
      }
    }
    dye = null;
    return {samples, resolution:[canvas.width,canvas.height]};
  };
  return {ids:player.meshIds, parameters:player.parameters};
}
