// A revision may only have a native player, or only a subset of the new checks.
// Never substitute zero for an absent measurement.
import { esc, opt, v } from "./ui.js";
import { t } from "./i18n.js";
import { clipName } from "./names.js";

export function turnStats(qa, kv) {
  const r = qa.turn_review;
  if (!r) return "";
  const rows = [];
  const hint = (key) => `<p class="hint">${esc(t(key))}</p>`;
  if (r.projection_status) {
    const measured = r.projection_status === "measured";
    const label = measured
      ? r.fitted_projection
        ? "fittedTurn"
        : "measuredTurn"
      : r.projection_status === "partial"
        ? "partialTurn"
        : "unknownTurn";
    rows.push(kv(t("faceProjection"), t(label)));
    if (label === "partialTurn") rows.push(hint("partialHint"));
  }
  if (Number.isFinite(r.root_hold_peak_pct_face_width)) {
    for (const [key, n] of [
      ["rootPeak", r.root_hold_peak_pct_face_width],
      ["tipPeak", r.tip_hold_peak_pct_face_width],
    ]) {
      if (Number.isFinite(n)) rows.push(kv(t(key), n.toFixed(2) + "%"));
    }
    rows.push(hint("turnUnits"));
  }
  const quick = r.release_yaw?.["15"];
  if (Number.isFinite(quick?.max_tip_step)) {
    rows.push(kv(t("releaseStep"), quick.max_tip_step.toFixed(2) + "%"));
    if (Number.isFinite(quick.mirrored_tip_span))
      rows.push(kv(t("releaseSpan"), quick.mirrored_tip_span.toFixed(2) + "%"));
    rows.push(hint("releaseHint"));
  }
  if (r.reversal_samples) {
    if (r.reversal_affected != null)
      rows.push(
        kv(t("revealFrames"), `${r.reversal_affected} / ${r.reversal_samples}`),
      );
    if (Number.isFinite(r.max_reversal_gap_px))
      rows.push(kv(t("revealSize"), r.max_reversal_gap_px + " px²"));
    rows.push(hint("turnNote"));
    if (!r.temple_gate && r.reversal_affected > 0)
      rows.push(hint("turnOpen"));
  }
  const groups = qa.strand_review?.groups || [];
  for (const g of groups) {
    const meshes = Object.values(g.meshes);
    if (!meshes.length) continue;
    const count = meshes.reduce((n, m) => n + m.folded_poses, 0);
    rows.push(kv(t("turnFolds"), `${count} / ${g.poses * meshes.length}`));
  }
  return rows.join("") || (r.status === "not_measured" ? hint("turnLack") : "");
}

function bounds(players, id) {
  const ranges = players.map((p) => p.caps.parameters.find((a) => a.id === id));
  if (ranges.some((p) => !p)) return null;
  const lo = Math.ceil(Math.max(...ranges.map((p) => p.min)));
  const hi = Math.floor(Math.min(...ranges.map((p) => p.max)));
  return lo < 0 && hi > 0 ? [lo, hi] : null;
}

function commonClips(players) {
  const lists = players.map((p) =>
    p.caps.clips.filter((c) => c.id !== p.caps.idle),
  );
  const choices = [];
  for (const c of lists[0]) {
    if (!c.name || !Number.isFinite(c.seconds)) continue;
    const matches = lists.map((list) =>
      list.filter(
        (o) => o.name === c.name && Math.abs(o.seconds - c.seconds) < 0.01,
      ),
    );
    if (matches.every((list) => list.length === 1))
      choices.push({ name: c.name, ids: matches.map(([o]) => o.id) });
  }
  return choices;
}

// Work only with the bundled, same-origin Cubism players. Both sides receive
// the same inputs. The native SDK continues to advance each rig's physics.
export function openTurns({ modal, model, catalog, current, chosen, url }) {
  const root = modal.querySelector("#turnRoom");
  const here = (m, r) => ({
    id: r.id,
    title: `${m.name} · ${v(r.number)}${r.workflow ? " / " + r.workflow : ""}`,
    src: url(m.id, r.id) + "/native/index.html",
  });
  const choices = [
    ...model.revisions
      .slice()
      .reverse()
      .filter(
        (r) =>
          r.id !== current.id && ["ready", "needs_review"].includes(r.state),
      )
      .map((r) => here(model, r)),
    ...catalog.models
      .filter((m) => m.id !== model.id && m.native)
      .map((m) => here(m, m.native)),
  ];
  const select = (id, label, values) =>
    `<label>${esc(t(label))}<select id="${id}">${values}</select></label>`;
  const single = opt("", t("turnSolo"), chosen || "");
  const views = [
    ["head", "turnHead"],
    ["model", "whole"],
  ];
  root.innerHTML =
    `<div class="turnOptions">` +
    select(
      "turnPeer",
      "compareWith",
      single + choices.map((m) => opt(m.id, m.title, chosen)).join(""),
    ) +
    select(
      "turnFrame",
      "turnFrame",
      views.map(([k, name]) => opt(k, t(name), "head")).join(""),
    ) +
    `</div><div class="turnStage"></div><div class="turnInput"></div><p class="hint" role="status"></p>`;
  const get = (q) => root.querySelector(q);
  const stage = get(".turnStage"),
    controls = get(".turnInput");
  const peer = get("#turnPeer"),
    camera = get("#turnFrame"),
    status = get('[role="status"]');
  const lifetime = new AbortController();
  let players = [],
    raf = 0,
    failed = false;
  const send = (p, kind, id, value) =>
    p.frame.contentWindow?.postMessage(
      { type: "cubism-control", kind, id, value },
      location.origin,
    );
  const broadcast = (...args) => players.forEach((p) => send(p, ...args));
  const frame = () => broadcast("frame", camera.value);
  const stop = () => {
    cancelAnimationFrame(raf);
    raf = 0;
    controls
      .querySelectorAll("button")
      .forEach((b) => b.setAttribute("aria-pressed", "false"));
  };
  function load() {
    stop();
    failed = false;
    controls.replaceChildren();
    stage.replaceChildren();
    const ref = choices.find((o) => o.id === peer.value);
    status.textContent = t("turnLoading");
    players = [ref, here(model, current)].filter(Boolean).map((item) => {
      const box = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = title.title = item.title;
      const frame = document.createElement("iframe");
      frame.title = item.title;
      frame.src = item.src;
      frame.tabIndex = -1;
      box.append(title, frame);
      stage.append(box);
      return { frame };
    });
  }
  function prepare() {
    const yaw = bounds(players, "ParamAngleX"),
      pitch = bounds(players, "ParamAngleY");
    frame();
    if (!yaw || !pitch) {
      status.textContent = t("turnUnsupported");
      return;
    }
    status.textContent = t(players.length > 1 ? "turnHint" : "turnSame");
    const clips = commonClips(players);
    const slider = (id, label, [lo, hi]) =>
      `<label>${t(label)}<input id="${id}" type="range" min="${lo}" max="${hi}" value="0" aria-label="${t(label)}"><output for="${id}">0°</output></label>`;
    const motions = ["turnSway", "turnLift", "turnCircle"];
    controls.innerHTML =
      `<div class="turnDials">${slider("turnX", "angle", yaw)}${slider("turnY", "pitch", pitch)}</div>` +
      `<div class="turnPad" role="group" aria-label="${t("turnChoose")}"></div>` +
      `<div class="turnPaths">${motions.map((key) => `<button type="button" class="outline">${t(key)}</button>`).join("")}` +
      (clips.length
        ? `<select aria-label="${t(players.length === 1 ? "motion" : "turnMotion")}">${opt("", t(players.length === 1 ? "motion" : "turnMotion"), "")}${clips.map((c, i) => opt(i, clipName(c.name))).join("")}</select>`
        : "") +
      `<button type="button" class="outline">${t("turnStop")}</button></div>`;
    const x = get("#turnX"),
      y = get("#turnY"),
      pad = get(".turnPad");
    const picker = get(".turnPaths select");
    function pose(a, b) {
      stop();
      if (picker) picker.value = "";
      for (const [slider, value] of [
        [x, a],
        [y, b],
      ]) {
        slider.value = value;
        slider.nextElementSibling.value = value + "°";
      }
      for (const node of pad.children)
        node.setAttribute(
          "aria-pressed",
          String(+node.dataset.x === a && +node.dataset.y === b),
        );
      // End any pointer replay on older viewers as well.
      broadcast("turn");
      broadcast("tracking", null, false);
      broadcast("hold", null, true);
      broadcast("parameter", "ParamAngleX", a);
      broadcast("parameter", "ParamAngleY", b);
    }
    const arrows = Array.from("↖↑↗←○→↙↓↘");
    for (const b of [pitch[1], 0, pitch[0]]) {
      for (const a of [yaw[0], 0, yaw[1]]) {
        const button = document.createElement("button");
        button.type = "button";
        button.dataset.x = a;
        button.dataset.y = b;
        button.textContent = arrows.shift();
        button.title = `${t("angle")} ${a}° · ${t("pitch")} ${b}°`;
        button.setAttribute("aria-label", button.title);
        button.onclick = () => pose(a, b);
        pad.append(button);
      }
    }
    x.oninput = y.oninput = () => pose(+x.value, +y.value);
    const paths = get(".turnPaths").querySelectorAll("button");
    function start() {
      pose(0, 0);
      stop();
      broadcast("reset");
      frame();
    }
    const center = () => pose(0, 0);
    paths[paths.length - 1].onclick = center;
    motions.forEach((kind, i) => {
      paths[i].onclick = () => {
        start();
        paths[i].setAttribute("aria-pressed", "true");
        const begin = performance.now();
        function tick(now) {
          const seconds = Math.max(0, (now - begin) / 1000);
          if (seconds >= 3.2) return center();
          const angle = (Math.PI * seconds) / 0.8;
          const dx = kind === "turnLift" ? 0 : Math.sin(angle);
          const dy =
            kind === "turnSway"
              ? 0
              : kind === "turnLift"
                ? Math.sin(angle)
                : Math.cos(angle) *
                  Math.min(1, seconds * 4, (3.2 - seconds) * 4);
          broadcast("cursor", null, { x: dx, y: dy });
          raf = requestAnimationFrame(tick);
        }
        raf = requestAnimationFrame(tick);
      };
    });
    if (picker)
      picker.onchange = () => {
        if (!picker.value) return center();
        const selected = picker.value;
        start();
        picker.value = selected;
        broadcast("tracking", null, false);
        players.forEach((p, i) => send(p, "clip", clips[+selected].ids[i]));
      };
    center();
  }
  camera.onchange = frame;
  peer.onchange = load;
  window.addEventListener(
    "message",
    (event) => {
      if (event.origin !== location.origin || failed || !modal.open) return;
      const p = players.find(
        (item) => event.source === item.frame.contentWindow,
      );
      if (!p) return;
      if (event.data?.type === "cubism-load-error") {
        stop();
        failed = true;
        controls.replaceChildren();
        status.textContent = t("error");
      } else if (!p.caps && event.data?.type === "live2d-controls-ready") {
        p.caps = event.data.capabilities;
        if (players.every((item) => item.caps)) prepare();
      }
    },
    { signal: lifetime.signal },
  );
  modal.addEventListener(
    "close",
    () => {
      lifetime.abort();
      stop();
      root.remove();
    },
    { once: true },
  );
  load();
}
