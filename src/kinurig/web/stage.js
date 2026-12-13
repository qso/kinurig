import { $, request } from "./ui.js";
const load = async (src) => {
  const img = new Image();
  img.src = src;
  await img.decode();
  return img;
};
const host = $("#stage"),
  main = $("#drawing"),
  mesh = $("#mesh"),
  native = $("#native");
const ctx = main.getContext("2d"),
  overlay = mesh.getContext("2d");
const zero = () => ({ x: 0, y: 0, blink: 0, mouth: 0 });
function topology(data) {
  if (!data) return null;
  const triangles = data.indices,
    edges = new Map(),
    used = new Set(),
    rim = new Set();
  for (let i = 0; i < triangles.length; i++) {
    const v = triangles[i],
      u = triangles[i % 3 === 2 ? i - 2 : i + 1];
    used.add(v);
    const id = Math.min(v, u) + "," + Math.max(v, u),
      e = edges.get(id);
    if (e) e.n++;
    else edges.set(id, { v, u, n: 1 });
  }
  for (const e of edges.values())
    if (e.n === 1) {
      rim.add(e.v);
      rim.add(e.u);
    }
  return {
    edges: [...edges.values()],
    rim,
    inner: [...used].filter((i) => !rim.has(i)),
    count: triangles.length / 3,
    xy: data.xy,
  };
}
export class Stage {
  constructor(events) {
    this.comparisonId = 0;
    this.events = events;
    this.images = new Map();
    this.version = 0;
    this.manual = false;
    this.mode = "layers";
    this.pose = zero();
    this.wire = false;
    this.reset();
    new ResizeObserver(() => this.draw()).observe(host);
    window.addEventListener("message", (e) => {
      if (
        e.origin !== location.origin ||
        e.source !== this.frame?.contentWindow
      )
        return;
      if (e.data.type === "live2d-controls-ready") {
        this.caps = e.data.capabilities;
        this.send("tracking", null, this.follow);
        this.syncNative();
        this.events.caps(this.caps);
      } else if (e.data.type === "cubism-load-error")
        this.events.error("error");
    });
    host.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button,select,input,a,label") || !this.size) return;
      if (this.pan || e.button === 1 || e.altKey || this.space) {
        host.setPointerCapture(e.pointerId);
        this.drag = [e.clientX - this.dx, e.clientY - this.dy];
        return;
      }
      if (!["layers", "mesh"].includes(this.mode)) return;
      const [x, y] = this.point(e);
      const pixel = document.createElement("canvas");
      pixel.width = pixel.height = 1;
      const c = pixel.getContext("2d", { willReadFrequently: true });
      for (const r of [...this.rows].reverse()) {
        if (!this.shown(r)) continue;
        const { left, top, width, height } = r.rect;
        if (x < left || x >= left + width || y < top || y >= top + height)
          continue;
        c.clearRect(0, 0, 1, 1);
        c.drawImage(this.images.get(r.id), left - x, top - y, width, height);
        if (c.getImageData(0, 0, 1, 1).data[3] > 33) {
          this.events.select(r.id, true);
          return;
        }
      }
    });
    host.addEventListener("pointermove", (e) => {
      if (this.drag) {
        this.dx = e.clientX - this.drag[0];
        this.dy = e.clientY - this.drag[1];
        return this.draw();
      }
    });
    host.addEventListener("pointerleave", () => {
      this.target = null;
      this.drag = null;
    });
    host.addEventListener("lostpointercapture", () => {
      this.drag = null;
    });
    host.addEventListener(
      "wheel",
      (e) => {
        if (this.frame || !this.size) return;
        e.preventDefault();
        const b = host.getBoundingClientRect();
        this.zoomAt(
          Math.exp(-e.deltaY * 0.0017),
          e.clientX - b.left - b.width / 2,
          e.clientY - b.top - b.height / 2,
        );
      },
      { passive: false },
    );
  }
  point(e) {
    const box = host.getBoundingClientRect();
    return [
      (e.clientX - box.left - this.l) / this.scale,
      (e.clientY - box.top - this.t) / this.scale,
    ];
  }
  reset() {
    this.zoom = 1;
    this.dx = this.dy = 0;
    this.hidden = new Set();
    this.shownExtras = new Set();
    this.solo = false;
    this.wipe = 0.5;
    this.pan = false;
    this.pose = zero();
    this.target = null;
    this.playing = false;
    this.follow = true;
    this.wire = false;
    this.caps = null;
    this.manual = false;
    this.comparisonId++;
  }
  stop() {
    this.axisValue = null;
    native.replaceChildren();
    this.frame = null;
    this.caps = null;
  }
  async load(info, base) {
    const token = ++this.version;
    this.stop();
    this.reset();
    this.mode = "layers";
    this.base = base;
    this.images.clear();
    this.rows = [];
    this.geometry = {};
    this.size = null;
    this.still = null;
    this.comparison = null;
    this.net = null;
    this.draw();
    if (!info.canvas) return;
    const [images, geometry, flat] = await Promise.all([
      Promise.all(
        info.layers.map(async (r) => [
          r.id,
          await load(base + "/layer?id=" + encodeURIComponent(r.id)),
        ]),
      ),
      info.geometry ? request(base + "/geometry") : null,
      load(base + "/preview"),
    ]);
    if (token !== this.version) return;
    this.size = info.canvas;
    this.rows = info.layers;
    this.images = new Map(images);
    this.geometry = geometry?.layers || {};
    this.still = flat;
    this.isNative = info.native;
    this.draw();
  }
  async select(key) {
    if (this.selected !== key) this.axisValue = null;
    const previous = this.geometry?.[this.selected]?.parameter;
    if (previous && this.selected !== key)
      this.send("parameter", previous, null);
    this.selected = key;
    this.net = null;
    this.syncNative();
    this.draw();
    if (!key) return;
    this.net = topology(this.geometry[key]);
    this.draw();
    this.events.topology(this.net);
  }
  async compare(base) {
    const id = ++this.comparisonId;
    const img = await load(base + "/preview");
    if (id !== this.comparisonId) return;
    this.comparison = img;
    this.draw();
  }
  setMode(mode) {
    this.stop();
    this.mode = mode;
    this.pose = zero();
    this.manual = false;
    this.wire = false;
    this.playing = false;
    this.target = null;
    this.follow = true;
    this.solo = false;
    if (mode === "motion" && this.size) {
      if (this.isNative) {
        this.frame = document.createElement("iframe");
        this.frame.title = "Cubism";
        this.frame.src = this.base + "/native/index.html";
        native.append(this.frame);
      }
    }
    this.draw();
  }
  send(kind, id, value) {
    this.frame?.contentWindow?.postMessage(
      { type: "cubism-control", kind, id, value },
      location.origin,
    );
  }
  syncNative() {
    if (!this.caps) return;
    const rec = this.geometry[this.selected];
    const indices = this.caps.meshes.flatMap((m, i) =>
      m.id === rec?.id ? [i] : [],
    );
    if (!indices.length && (this.solo || this.wire)) {
      this.solo = false;
      this.wire = false;
      this.events.error("unmapped");
    }
    this.send("structure", null, {
      indices,
      wire: this.wire,
      mode: this.solo ? "solo" : "all",
    });
  }
  setPose(k, value) {
    this.pose[k] = value;
    this.playing = false;
    this.follow = false;
    this.manual = true;
    this.target = null;
    this.send("tracking", null, false);
    this.send("hold", null, true);
    const names = {
      x: ["ParamAngleX"],
      y: ["ParamAngleY"],
      mouth: ["ParamMouthOpenY"],
      blink: ["ParamEyeLOpen", "ParamEyeROpen"],
    };
    for (const id of names[k])
      this.send(
        "parameter",
        id,
        k === "blink"
          ? 1 - value
          : value * ({ x: 26, y: 19, mouth: 0.85 }[k] || 1),
      );
    this.draw();
  }
  shown(row) {
    return this.solo
      ? this.selected === row.id
      : !this.hidden.has(row.id) &&
          (row.visible || this.shownExtras.has(row.id));
  }
  zoomAt(f, x = 0, y = 0) {
    const z = this.zoom;
    this.zoom = Math.min(6, Math.max(0.35, z * f));
    this.dx = x + ((this.dx - x) * this.zoom) / z;
    this.dy = y + ((this.dy - y) * this.zoom) / z;
    this.draw();
  }
  fit() {
    this.zoom = 1;
    this.dx = this.dy = 0;
    this.draw();
    this.send("frame", "model");
  }
  draw() {
    const w = host.clientWidth,
      h = host.clientHeight,
      d = Math.min(2, window.devicePixelRatio || 1);
    for (const canvas of [main, mesh]) {
      if (
        canvas.width !== Math.round(w * d) ||
        canvas.height !== Math.round(h * d)
      ) {
        canvas.width = Math.round(w * d);
        canvas.height = Math.round(h * d);
      }
    }
    for (const c of [ctx, overlay]) {
      c.setTransform(d, 0, 0, d, 0, 0);
      c.clearRect(0, 0, w, h);
    }
    if (!this.size || !h || !w) return;
    const { width: W, height: H } = this.size;
    const s = (this.scale =
      Math.max(0.01, Math.min((w - 40) / W, (h - 58) / H)) * this.zoom);
    const x = (this.l = (w - W * s) / 2 + this.dx),
      y = (this.t = (h - H * s) / 2 + this.dy);
    this.events.zoom(s);
    host.classList.toggle("panning", !!this.pan || !!this.space);
    if (this.mode === "motion") return;
    ctx.imageSmoothingQuality = "high";
    if (this.mode === "compare" && this.comparison) {
      ctx.drawImage(this.still, x, y, W * s, H * s);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, w * this.wipe, h);
      ctx.clip();
      ctx.clearRect(0, 0, w, h);
      const k =
        Math.min(W / this.comparison.width, H / this.comparison.height) * s;
      ctx.drawImage(
        this.comparison,
        x + (W * s - this.comparison.width * k) / 2,
        y + (H * s - this.comparison.height * k) / 2,
        this.comparison.width * k,
        this.comparison.height * k,
      );
      ctx.restore();
      return;
    }
    if (!this.rows.length) {
      ctx.drawImage(this.still, x, y, W * s, H * s);
      return;
    }
    for (const row of this.rows) {
      if (!this.shown(row)) continue;
      const r = row.rect;
      ctx.globalAlpha = this.solo ? 1 : row.opacity;
      ctx.drawImage(
        this.images.get(row.id),
        x + r.left * s,
        y + r.top * s,
        r.width * s,
        r.height * s,
      );
    }
    ctx.globalAlpha = 1;
    const layer = this.rows.find((r) => r.id === this.selected);
    if (!layer || !this.shown(layer)) return;
    if (this.mode === "mesh" && this.net) {
      this.paintMesh(this.net.xy);
      return;
    }
    if (this.mode === "layers") {
      const r = layer.rect;
      overlay.strokeStyle = "#167969";
      overlay.lineWidth = 1.45;
      const len = Math.min(11, (r.width * s) / 3, (r.height * s) / 3);
      for (const i of [0, 1])
        for (const j of [0, 1]) {
          const a = x + (r.left + i * r.width) * s,
            b = y + (r.top + j * r.height) * s;
          overlay.beginPath();
          overlay.moveTo(a + (i ? -len : len), b);
          overlay.lineTo(a, b);
          overlay.lineTo(a, b + (j ? -len : len));
          overlay.stroke();
        }
    }
  }
  paintMesh(xy) {
    if (!this.net) return;
    const c = overlay,
      s = this.scale,
      l = this.l,
      t = this.t;
    const x = (i) => l + xy[2 * i] * s,
      y = (i) => t + xy[2 * i + 1] * s;
    c.beginPath();
    for (const { u, v } of this.net.edges) {
      c.moveTo(x(u), y(u));
      c.lineTo(x(v), y(v));
    }
    c.strokeStyle = "rgba(10,41,57,.56)";
    c.lineWidth = 1.8;
    c.stroke();
    c.strokeStyle = "#70e3ea";
    c.lineWidth = 0.85;
    c.stroke();
    for (const [points, color] of [
      [this.net.inner, "#4cbdff"],
      [this.net.rim, "#ffd66d"],
    ]) {
      c.fillStyle = color;
      c.strokeStyle = "#1b3c47";
      c.lineWidth = 0.85;
      const radius = Math.max(1.75, Math.min(3.6, 2.35 * Math.sqrt(this.zoom)));
      c.beginPath();
      for (const i of points) {
        c.moveTo(x(i) + radius, y(i));
        c.arc(x(i), y(i), radius, 0, 2 * Math.PI);
      }
      c.fill();
      c.stroke();
    }
  }
}
