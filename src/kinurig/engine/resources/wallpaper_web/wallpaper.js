import { P2LPlayer } from "./p2l.js";
import { performanceControls } from "./performance.js";
import { bodyControls, mountInteractionDock } from "./body-controls.js";
import { fullBodyZoom } from "./framing.js";

const stage = document.getElementById("stage");
const canvas = document.getElementById("character-canvas");
const fx = document.getElementById("fx-canvas");
const sceneNodes = [];
const state = {
  parallax: true, multiplier: 1, particles: false, cursor: null,
  x: 0, y: 0, elapsed: 0, last: null, raf: 0,
  hostPaused: false, particleOverride: null, contextLost: false, closed: false, generation: 0,
};
let rig = null;
let config;
let controls = null;

const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
const drawable = () => !state.closed && !state.contextLost && !state.hostPaused &&
  !document.hidden && stage.clientWidth > 0 && stage.clientHeight > 0;

function report(error) {
  const node = document.getElementById("playback-status");
  node.hidden = false;
  node.textContent = "播放器加载失败 · " + error.message;
}

function mountScene() {
  stage.style.backgroundColor = config.baseColor || "#0d1018";
  state.particles = state.particleOverride ?? (config.particles === true);
  for (const layer of [...(config.sceneLayers || [])].sort((a, b) => a.depth - b.depth)) {
    const video = layer.kind === "loop_video";
    const el = video ? Object.assign(document.createElement("video"), {
      loop: true, muted: true, playsInline: true, preload: "auto",
    }) : Object.assign(document.createElement("img"), {alt: layer.name || ""});
    el.className = "scene-layer";
    el.src = layer.path;
    document.getElementById(layer.depth > 0 ? "scene-front" : "scene-back").appendChild(el);
    sceneNodes.push({el, video, strength: Number.isFinite(layer.parallax_strength) ? layer.parallax_strength : 12});
  }
}

function prepareRig(player) {
  const tellParent = data => { if (parent !== window) parent.postMessage(data, location.origin); };
  const performance = performanceControls(player, data => tellParent({type: "live2d-action-state", ...data}), config.posePacks);
  const clip = performance.base;
  const available = player.advancedFeatures;
  // Default to baked 60fps pendulum physics (matching Cubism/VTube Studio) instead of
  // CPU-heavy live XPBD cloth/collision flags (4 | 8) which can jitter or drop frames.
  let enabled = player.setAdvanced(available & ~(4 | 8));
  const baseZoom = config.motionProfile === "dancer" ? 0.94 : 1;
  player.view.zoom = baseZoom;
  player.behaviors(4);
  player.play(clip);
  player.update(0);
  const eyeBounds = new Map();
  player.meshIds.forEach((id, index) => {
    const match = /^ArtMeshEyewhite([LR])(?:[_-]?\d+)?$/i.exec(id);
    if (!match) return;
    const side = match[1].toUpperCase();
    const vertices = player.meshVertices(index);
    const bounds = eyeBounds.get(side) || {left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity};
    for (let i = 0; i < vertices.length; i += 2) {
      bounds.left = Math.min(bounds.left, vertices[i]);
      bounds.right = Math.max(bounds.right, vertices[i]);
      bounds.top = Math.min(bounds.top, vertices[i + 1]);
      bounds.bottom = Math.max(bounds.bottom, vertices[i + 1]);
    }
    if (Number.isFinite(bounds.left)) eyeBounds.set(side, bounds);
  });
  const eyes = [...eyeBounds.values()];
  // An eye split into several meshes should have the same weight as the other eye.
  const cx = eyes.length
    ? eyes.reduce((sum, eye) => sum + (eye.left + eye.right) / 2, 0) / eyes.length
    : player.width / 2;
  const cy = eyes.length
    ? eyes.reduce((sum, eye) => sum + (eye.top + eye.bottom) / 2, 0) / eyes.length
    : player.height / 2;
  const eyeSpan = eyes.length === 2 ? Math.max(...eyes.map(e => e.right)) - Math.min(...eyes.map(e => e.left)) : 0;
  let focus = "model";
  let dock;
  const views = [["model", "全身"]];
  if (config.sceneLayers?.some(layer => layer.depth > 0)) views.push(["scene", "舞台前景"]);
  if (eyeSpan) views.push(["head", "头肩"], ["eyes", "双眼"]);
  function setView(next) {
    if (!views.some(([id]) => id === next)) return;
    focus = next;
    stage.dataset.sceneOcclusion = focus === "scene" ? "front" : "clear";
    dock?.showView(focus);
    frameView();
    tellParent({type:"live2d-view-state", focus});
  }
  function frameView() {
    const width = stage.clientWidth, height = stage.clientHeight;
    if (!width || !height) return;
    if (focus === "model" || focus === "scene" || !eyeSpan) {
      const zoom = fullBodyZoom(player.width, player.height, width, height, config.performanceFrame, baseZoom);
      Object.assign(player.view, {zoom, x: 0, y: 0});
      return;
    }
    const eyesOnly = focus === "eyes";
    const fit = Math.min(width / player.width, height / player.height);
    const scale = Math.min(width / (eyeSpan * (eyesOnly ? 1.7 : 3)), height / (eyeSpan * (eyesOnly ? 1.4 : 3.2)));
    const zoom = clamp(scale / fit, baseZoom, 14);
    const centerY = cy + eyeSpan * (eyesOnly ? 0 : 0.45);
    Object.assign(player.view, {zoom, x:(player.width / 2 - cx) * zoom * fit, y:(player.height / 2 - centerY) * zoom * fit});
  }
  const axes = (config.partControls || []).map(p => p.parameter).filter(id => player.parameters.includes(id));
  const ranges = player.parameterRanges();
  const body = bodyControls(player, ranges, config.motionProfile === "dancer", active => dock?.display(active), config.partControls);
  const byId = new Map(ranges.map((r, i) => [r.id, {...r, index: i}]));
  const directIds = new Set(body.controls.flatMap(c => c.parameters));
  const inspected = ranges.filter(r => /^(ParamAngle[XYZ]|ParamBodyAngle[XYZ]|ParamBodyLean|ParamEyeBall[XY]|ParamEye[LR]Open|ParamMouthOpenY|ParamMouthForm|ParamSkel.*)$/.test(r.id) || directIds.has(r.id));
  const axisIds = new Set(axes);
  let fixed = false, fixedValues = new Map(), useSimulation = false;
  let eyeX = 0, eyeY = 0, bodyX = 0, bodyY = 0, bodyZ = 0, attention = 0;
  const tracking = config.cursorTracking || {lookX:0.38, lookY:0.34, eyeX:0.70, eyeY:0.63, bodyX:2, bodyY:1.5, bodyZ:1.8, lean:0.16};
  const announce = () => tellParent({type: "live2d-controls-ready", capabilities: {
    ranges: inspected, controls: ranges.filter(r => axisIds.has(r.id)), clips: performance.actions,
    expressions: performance.expressions, hitAreas: performance.hitAreas, bones: player.bones.length,
    advanced: available, enabled, canFrameEyes: eyeSpan > 0, profile: config.motionProfile || "calm",
    direct:body.controls, shortcuts:performance.shortcuts, views,
  }});
  function override(id, value, weight) {
    const r = byId.get(id);
    if (r) player.rt.p2l_set_parameter_override(player.rig, r.index, clamp(value, r.min, r.max), weight);
  }

  // P2LPlayer.wind drives vertex simulation; Cubism pendulums use a separate WASM export.
  function wind(value) {
    player.wind(value * Math.max(player.width, player.height) * 0.025, 0);
    player.rt.p2l_physics_wind?.(player.rig, value, 0);
  }
  function pose(input) {
    if (input?.focus && input.focus !== focus) setView(input.focus);
    const next = input?.fixed === true;
    const simulate = input?.simulation === true;
    if (fixed !== next) {
      dock.clear();
      fixed = next;
      dock.setFixed(fixed);
      performance.stop();
      player.play(fixed ? null : clip);
      player.behaviors(fixed ? 0 : 4);
      eyeX = eyeY = bodyX = bodyY = attention = 0;
      player.lookAt(0, 0);
      player.rt.p2l_clear_parameter_overrides(player.rig);
      for (const range of ranges) player.setParameter(range.id, range.default);
      wind(0);
      player.resetSimulation();
    }
    if (simulate !== useSimulation) {
      useSimulation = simulate;
      enabled = player.setAdvanced(simulate ? available : available & ~(4 | 8));
      announce();
    }
    for (const axis of axes) {
      const r = byId.get(axis), value = input?.values?.[axis];
      player.setParameter(axis, Number.isFinite(value) ? clamp(value, r.min, r.max) : r.default);
    }
    fixedValues = new Map(inspected.map(r => {
      const value = input?.face?.[r.id];
      return [r.id, Number.isFinite(value) ? clamp(value, r.min, r.max) : r.default];
    }));
  }
  function render(dt) {
    if (fixed) {
      for (const [id,value] of fixedValues) override(id, value, 1);
    } else {
      let x = 0, y = 0;
      if (state.cursor) {
        const [mx, my] = player.toRig(state.cursor.x, state.cursor.y);
        if (Number.isFinite(mx) && Number.isFinite(my)) {
          x = Math.tanh((mx-cx)/(player.width*0.24));
          y = Math.tanh((cy-my)/(player.height*0.20));
        }
      }
      const eyesBlend = 1 - Math.exp(-dt/0.055), bodyBlend = 1 - Math.exp(-dt/0.22), rollBlend = 1 - Math.exp(-dt/0.30);
      eyeX += (x - eyeX)*eyesBlend;
      eyeY += (y - eyeY)*eyesBlend;
      bodyX += (x - bodyX)*bodyBlend;
      bodyY += (y - bodyY)*bodyBlend;
      bodyZ += (x - bodyZ)*rollBlend;
      attention += ((state.cursor && !performance.active ? 0.85 : 0) - attention)*bodyBlend;
      // LOOK already adds gaze and horizontal body tracking to the pose. Only
      // supply their residual, so eyes don't receive the cursor range twice.
      player.setParameter("ParamEyeBallX", eyeX * (tracking.eyeX - tracking.lookX));
      player.setParameter("ParamEyeBallY", eyeY * (tracking.eyeY - tracking.lookY));
      player.lookAt(x * tracking.lookX, y * tracking.lookY);
      const horizontal = byId.get("ParamBodyAngleX");
      if (horizontal) {
        const builtin = 0.33 * tracking.lookX * Math.max(Math.abs(horizontal.min), horizontal.max);
        override(horizontal.id, bodyX * (tracking.bodyX - builtin), attention);
      }
      override("ParamBodyAngleY", bodyY * tracking.bodyY, attention);
      override("ParamBodyAngleZ", bodyZ * tracking.bodyZ, attention);
      const lean = byId.get("ParamBodyLean");
      if (lean) override(lean.id, bodyY * (bodyY < 0 ? -lean.min : lean.max) * tracking.lean, attention);
      wind(0);
    }
    performance.step(dt);
    dock.showPoses(performance.poses);
    body.step(dt, fixed ? fixedValues : null);
    // The pendulum history survives resetSimulation and parameter overrides.
    // A fixed, unsimulated pose must not inherit the previous turn.
    if (fixed && !useSimulation) player.rt.p2l_physics_reset?.(player.rig);
    player.update(dt);
    player.draw();
  }
  function action(command) {
    if (command.kind === "pose") performance.togglePose(command.id);
    if (command.kind === "expression") performance.select(command.id);
    if (command.kind === "motion" && !fixed) performance.play(command.id);
    if (command.kind === "stop") performance.stop();
    if (command.kind === "hit" && !fixed) performance.touch(command.x, command.y);
    if (command.kind === "gesture-down") body.press(command.id, "studio-"+command.id);
    if (command.kind === "gesture-up") body.release("studio-"+command.id);
  }
  dock = mountInteractionDock({body,canvas,views,setView,performance,action});
  setView("model");
  return {player, pose, action, render, announce, frameView, dock};
}

function drawScene(dt) {
  const w = stage.clientWidth, h = stage.clientHeight;
  const x = state.cursor ? clamp(2*state.cursor.x/w - 1, -1, 1) : 0;
  const y = state.cursor ? clamp(2*state.cursor.y/h - 1, -1, 1) : 0;
  const blend = 1 - Math.exp(-dt/0.2);
  state.x += (x - state.x)*blend;
  state.y += (y - state.y)*blend;
  for (const {el, strength} of sceneNodes) {
    const scale = state.parallax ? -strength*state.multiplier : 0;
    const dx = clamp(state.x*scale, -w*0.04, w*0.04);
    const dy = clamp(state.y*scale, -h*0.04, h*0.04);
    el.style.transform = `translate3d(${dx.toFixed(2)}px, ${dy.toFixed(2)}px, 0)`;
  }
  fx.hidden = !state.particles;
  if (!state.particles) return;
  if (fx.width !== w || fx.height !== h) { fx.width = w; fx.height = h; }
  const ctx = fx.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "rgba(255,250,230,.34)";
  for (let i=0; i<16; i++) {
    const px = ((0.618*i + state.elapsed*(0.005 + (i%3)*0.001)) % 1)*w;
    const py = ((0.413*i + 1 + Math.sin(i + state.elapsed*0.16)*0.035) % 1)*h;
    ctx.beginPath(); ctx.arc(px, py, 0.8 + (i%3)*0.45, 0, Math.PI*2); ctx.fill();
  }
}

function frame(now) {
  state.raf = 0;
  if (!rig || !drawable()) return;
  const dt = clamp((now-(state.last ?? now))/1000, 0, 0.1);
  state.last = now;
  state.elapsed += dt;
  drawScene(dt);
  rig.render(dt);
  state.raf = requestAnimationFrame(frame);
}

function schedule() {
  const running = drawable();
  if (!running) {
    rig?.dock.clear();
    cancelAnimationFrame(state.raf);
    state.raf = 0;
    state.last = null;
  } else if (rig && !state.raf) {
    state.raf = requestAnimationFrame(frame);
  }
  for (const {el, video} of sceneNodes) if (video) {
    if (running && el.paused) el.play().catch(() => {});
    if (!running && !el.paused) el.pause();
  }
}

async function loadRig() {
  const gen = ++state.generation;
  const player = await P2LPlayer.create(canvas, "./p2l_runtime.wasm", config.modelPath);
  player.stop(); // Our single clock advances the rig, scene and optional FX together.
  if (gen !== state.generation || state.closed || state.contextLost) { player.dispose(); return; }
  rig = prepareRig(player);
  if (controls) rig.pose(controls);
  document.getElementById("playback-status").hidden = true;
  rig.announce();
  schedule();
}

window.addEventListener("message", ev => {
  if (ev.source !== parent || ev.origin !== location.origin) return;
  if (ev.data?.type === "live2d-part-pose") {
    controls = ev.data;
    rig?.pose(controls);
  }
  if (ev.data?.type === "live2d-action") rig?.action(ev.data);
});
window.addEventListener("pointermove", ev => {
  if (stage.contains(ev.target) && Number.isFinite(ev.clientX) && Number.isFinite(ev.clientY)) {
    state.cursor = {x:ev.clientX,y:ev.clientY};
  } else if (document.getElementById("interaction-dock")?.contains(ev.target)) {
    state.cursor = null;
  }
});
const recenter = () => { state.cursor = null; };
document.documentElement.addEventListener("pointerleave", recenter);
window.addEventListener("blur", recenter);
window.addEventListener("pointercancel", recenter);
window.addEventListener("pointerup", ev => { if (ev.pointerType === "touch") recenter(); });
document.addEventListener("visibilitychange", schedule);
window.addEventListener("resize", () => {rig?.frameView(); schedule();});
if (typeof ResizeObserver !== "undefined") new ResizeObserver(() => {rig?.frameView(); schedule();}).observe(stage);
canvas.addEventListener("webglcontextlost", ev => {
  ev.preventDefault();
  state.contextLost = true;
  state.generation++;
  schedule();
  rig?.dock.dispose(); rig?.player.dispose(); rig = null;
});
canvas.addEventListener("webglcontextrestored", () => {
  state.contextLost = false;
  if (config && !state.closed) loadRig().catch(report);
});
window.addEventListener("pagehide", () => {
  state.closed = true; state.generation++; schedule();
  rig?.dock.dispose(); rig?.player.dispose(); rig = null;
});
window.addEventListener("pageshow", () => {
  if (state.closed) { state.closed = false; if (config && !state.contextLost) loadRig().catch(report); }
});

window.wallpaperPropertyListener = {
  setPaused(paused) { state.hostPaused = Boolean(paused); schedule(); },
  applyUserProperties(props) {
    if (props.parallax_enabled) state.parallax = Boolean(props.parallax_enabled.value);
    const strength = Number(props.parallax_strength?.value);
    if (Number.isFinite(strength)) state.multiplier = clamp(strength, 0, 2);
    if (props.particles_enabled) {
      state.particleOverride = Boolean(props.particles_enabled.value);
      state.particles = state.particleOverride;
    }
  },
};

(async () => {
  const response = await fetch("./wallpaper_config.json");
  if (!response.ok) throw new Error("读取壁纸配置失败 " + response.status);
  config = await response.json();
  mountScene();
  if (!state.contextLost && !state.closed) await loadRig();
})().catch(report);
