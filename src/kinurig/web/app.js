import { $, esc, icon, btn, ib, opt, v, request } from "./ui.js";
import { lang, t } from "./i18n.js";
import {
  groupName,
  displayName,
  searchTerms,
  tagName,
  clipName,
  adjustment,
  technical,
} from "./names.js";
import { Stage } from "./stage.js";
import { openTurns, turnStats } from "./turns.js";
const path = (id) => "/api/models/" + id,
  url = (id, r) => path(id) + "/revisions/" + r;
let catalog,
  model,
  info,
  base,
  seq = 0,
  author = localStorage.getItem("kinu.author") || "Studio";
let mode = "mesh",
  tab = "properties",
  query = "",
  openGroups = new Set(),
  selected,
  other,
  otherInfo,
  tree,
  rows = [],
  timer,
  notifyTimer,
  bg = 0;
let submitting = false;
const current = () => info?.revision,
  selectedRow = () => rows.find((r) => r.id === selected);
const keyTitle = (r) =>
  r.note || t(r.kind === "material" ? "materialRev" : r.kind);
const good = (r) => r && !["working", "failed"].includes(r.state);
const validVersions = () =>
  model.revisions.filter(good).filter((r) => r.id !== current().id);
const revs = () => model.revisions.slice().reverse();
const picture = (row, reference = base) =>
  reference + "/layer?id=" + encodeURIComponent(row.id);
const tag = (txt, cls = "") => `<span class="tag ${cls}">${esc(txt)}</span>`;
const authorField = () =>
  `<label>${t("reviewer")}<input name="author" required maxlength="60" value="${esc(author)}"></label>`;
const cap = (k) => catalog.capabilities[k];
function notify(message) {
  $("#notice").textContent = message;
  $("#notice").hidden = false;
  clearTimeout(notifyTimer);
  notifyTimer = setTimeout(() => ($("#notice").hidden = true), 3500);
}
function problem(e) {
  const msg = t(e.message);
  notify(msg === e.message ? t("error") : msg);
}
window.addEventListener("unhandledrejection", (e) => problem(e.reason));
const stage = new Stage({
  select: (id, reveal) => select(id, reveal),
  zoom: (value) => {
    if ($("#zoom")) $("#zoom").textContent = Math.round(100 * value) + "%";
  },
  topology: () => {
    if (tab === "properties") renderPanel();
  },
  pose: (state) => {
    for (const el of document.querySelectorAll("[data-pose]"))
      el.value = state[el.dataset.pose];
  },
  caps: () => {
    renderStrip();
    renderPanel();
  },
  error: (k) => notify(t(k)),
});
function buildTree() {
  const node = (name = "", path = "") => ({
    name,
    path,
    groups: new Map(),
    leaves: [],
    all: [],
  });
  tree = node();
  for (const row of [...rows].reverse()) {
    let n = tree;
    n.all.push(row);
    for (const part of (row.group || "").split("/").filter(Boolean)) {
      if (!n.groups.has(part))
        n.groups.set(
          part,
          node(part, [n.path, part].filter(Boolean).join("/")),
        );
      n = n.groups.get(part);
      n.all.push(row);
    }
    n.leaves.push(row);
  }
  openGroups = new Set(
    [...tree.groups.values()].slice(0, 1).map((n) => n.path),
  );
  revealParents();
}
function revealParents() {
  const parts = (selectedRow()?.group || "").split("/");
  for (let i = 1; i <= parts.length; i++)
    openGroups.add(parts.slice(0, i).join("/"));
}
function select(id, reveal = false) {
  if (!id) return;
  selected = id;
  if (reveal) {
    revealParents();
    query = "";
    if ($("#filter")) $("#filter").value = "";
  }
  stage.select(id).catch(problem);
  renderTree();
  renderPanel();
  renderStrip();
  if (reveal) $("#tree .selected")?.scrollIntoView({ block: "nearest" });
}
function recordUrl() {
  if (model && info)
    history.replaceState(null, "", `#${model.id}/${current().id}/${mode}`);
}
async function openVersion(pid, rid, wanted, keep = false) {
  const id = ++seq;
  clearTimeout(timer);
  dismiss();
  const data = await request("/api");
  if (seq !== id) return;
  catalog = data;
  const empty = !catalog.models.some((m) => m.head);
  document.body.classList.toggle("welcome", empty);
  if (empty) {
    model = null;
    info = null;
    renderHeader();
    $("#empty").innerHTML =
      `<section class="intro"><img src="/ui/mark.svg" alt=""><h2>${t("empty")}</h2><p>${t("welcome")}</p><div class="line">${btn("new", "plus", "new", "primary")}${btn("settings", "gear", "settings", "outline")}</div><code>kinurig new NAME --layout layout_manifest.json</code></section>`;
    return;
  }
  pid =
    catalog.models.find((m) => m.id === pid && m.head)?.id ||
    catalog.models.find((m) => m.head).id;
  const m = await request(path(pid));
  if (seq !== id) return;
  const target = m.revisions.find((r) => r.id === rid)?.id || m.head;
  const b = url(pid, target);
  const d = await request(b);
  if (seq !== id) return;
  if (d.preview) {
    await stage.load(d, b);
  } else {
    await stage.load({ canvas: null }, b);
  }
  if (seq !== id) return;
  model = m;
  info = d;
  base = b;
  rows = d.layers;
  selected =
    keep && rows.some((r) => r.id === selected)
      ? selected
      : rows.find(
          (r) =>
            r.visible && r.material === "fringe" && r.tags.includes("hair"),
        )?.id ||
        rows.find((r) => r.tags.includes("hair") && r.visible)?.id ||
        rows.find((r) => r.visible)?.id;
  other = (
    validVersions().find((r) => r.id === current().parent) ||
    validVersions().at(-1)
  )?.id;
  otherInfo = null;
  query = "";
  buildTree();
  tab = good(current()) ? "properties" : "history";
  const defaultMode = d.native ? "motion" : d.geometry ? "mesh" : "layers";
  mode = wanted && available(wanted) ? wanted : defaultMode;
  renderHeader();
  renderLeft();
  setMode(mode);
  if (selected) select(selected, true);
  document.title = `${m.name} · ${v(current().number)} — KinuRig`;
  if (current().state === "working") poll(id);
}
function poll(id) {
  timer = setTimeout(async () => {
    if (id !== seq) return;
    try {
      const d = await request(base);
      if (id !== seq) return;
      if (d.revision.state !== "working")
        return openVersion(model.id, current().id, null, true);
      info = d;
      emptyState();
      poll(id);
    } catch (e) {
      problem(e);
      poll(id);
    }
  }, 2800);
}
function renderHeader() {
  $("#crumbs").innerHTML = model
    ? `<span class="slash">/</span><label class="picker project"><span>${esc(model.name)}</span>${icon("down", 13)}<select aria-label="${t("models")}" id="models">${catalog.models
        .filter((m) => m.head)
        .map((m) => opt(m.id, m.name, model.id))
        .join(
          "",
        )}</select></label><label class="picker version"><span>${v(current().number)}</span>${icon("down", 12)}<select id="versions" aria-label="${t("switch")}">${revs()
        .map((r) => opt(r.id, v(r.number) + " · " + keyTitle(r), current().id))
        .join(
          "",
        )}</select></label>${model.approved === current().id ? tag(t("approved"), "yes") : ""}`
    : "";
  $("#tools").innerHTML =
    `${btn("new", "plus", "new", "subtle new")}<i class="separator"></i><label class="picker locale" title="${t("language")}">${icon("globe")}<span>${{ en: "EN", zh: "简中", ja: "日本語" }[lang]}</span><select id="language" aria-label="${t("language")}">${[
      ["en", "English"],
      ["zh", "简体中文"],
      ["ja", "日本語"],
    ]
      .map(([id, text]) => opt(id, text, lang))
      .join(
        "",
      )}</select></label>${ib("settings", "gear", "settings")} ${model ? btn("export", "export", "export", "outline export", good(current()) ? "" : "disabled") : ""}`;
}
function renderLeft() {
  $("#left").setAttribute("aria-label", t("parts"));
  $("#modelBar").innerHTML =
    `<div class="line titleRow">${icon("layers", 17)}<h2>${t("parts")}</h2><span class="count">${rows.length}</span><div class="spacer"></div>${ib("fold", "collapse", "collapse")}${ib("dismiss", "close", "close", "drawerClose")}</div>`;
  $("#searchBar").innerHTML =
    `<label class="search">${icon("search", 15)}<input id="filter" type="search" aria-label="${t("search")}" placeholder="${t("search")}" autocomplete="off" value="${esc(query)}"><kbd>/</kbd></label>`;
  renderTree();
}
function renderTree() {
  const q = query.trim().toLowerCase(),
    match = (r) =>
      !q ||
      [...searchTerms(r), t(r.material), stage.geometry?.[r.id]?.parameter]
        .filter(Boolean)
        .some((s) => s.toLowerCase().includes(q));
  const pass = new Set(
    current()
      .reviews.filter((x) => x.kind === "pass")
      .map((x) => x.layer),
  );
  const notes = new Set(
    current()
      .reviews.filter((x) => !x.done)
      .map((x) => x.layer),
  );
  const eye = (key, show, group = false) =>
    ib(
      group ? "groupEye" : "eye",
      show ? "eye" : "hide",
      "visible",
      "eye " + (show ? "" : "off"),
      `data-id="${esc(key)}" aria-pressed="${!!show}"`,
    );
  function branch(n, depth = 0) {
    let html = "";
    for (const g of n.groups.values()) {
      const matches = g.all.filter(match);
      if (!matches.length) continue;
      const open = !!q || openGroups.has(g.path);
      html += `<div class="row folder" style="--depth:${depth}"><button type="button" class="rowLabel" data-action="group" data-id="${esc(g.path)}" aria-expanded="${open}">${icon(open ? "down" : "right", 12)}${icon(open ? "folderOpen" : "folder", 16)}<span>${esc(groupName(g.path))}</span><small>${matches.length}</small></button>${eye(
        g.path,
        g.all.some((r) => stage.shown(r)),
        true,
      )}</div>`;
      if (open) html += branch(g, depth + 1);
    }
    for (const r of n.leaves.filter(match)) {
      const on = selected === r.id,
        show = stage.shown(r);
      html += `<div class="row leaf ${on ? "selected" : ""} ${show ? "" : "muted"}" style="--depth:${depth}"><button data-action="layer" data-id="${esc(r.id)}" aria-pressed="${on}" class="rowLabel" title="${esc(displayName(r))} · ${esc(r.id)}"><img src="${picture(r)}" alt=""><span>${esc(displayName(r))}</span>${notes.has(r.id) ? '<i class="unread"></i>' : pass.has(r.id) ? icon("check", 13) : ""}</button>${eye(r.id, show)}</div>`;
    }
    return html;
  }
  const scroll = $("#tree").scrollTop;
  $("#tree").innerHTML =
    branch(tree) ||
    `<p class="hint inset">${t(rows.length ? "noResults" : "noSource")}</p>`;
  $("#tree").scrollTop = scroll;
  $("#treeFoot").innerHTML =
    `<span>${rows.filter((r) => stage.shown(r)).length} / ${rows.length}</span><div class="spacer"></div>${btn("showAll", "eye", "showAll", "small")}`;
}
function available(k) {
  return (
    k === "layers" ||
    (k === "mesh" && info.geometry) ||
    (k === "compare" && other && good(current())) ||
    (k === "motion" && info.native)
  );
}
const labels = {
  layers: "layers",
  mesh: "mesh",
  motion: "motion",
  compare: "compare",
};
function renderModes() {
  $("#modes").innerHTML =
    ib("left", "layers", "parts", "leftToggle") +
    Object.keys(labels)
      .map((k) =>
        btn(
          "mode",
          k,
          labels[k],
          "tab " + (mode === k ? "active" : ""),
          `data-id="${k}" aria-pressed="${mode === k}"`,
        ),
      )
      .join("") +
    '<div class="spacer"></div>' +
    ib("right", "panel", "properties", "rightToggle");
  $("#inspectTabs").innerHTML =
    ["properties", "review", "history"]
      .map((k) =>
        btn(
          "tab",
          null,
          k,
          "tab " + (k === tab ? "active" : ""),
          `data-id="${k}" aria-pressed="${k === tab}"`,
        ),
      )
      .join("") + ib("dismiss", "close", "close", "drawerClose");
}
function setMode(k) {
  if (!available(k)) {
    notify(
      t(
        k === "compare"
          ? "noCompare"
          : k === "motion"
            ? "noMotion"
            : k === "mesh"
              ? "sourceMesh"
              : "noSource",
      ),
    );
    return;
  }
  mode = k;
  stage.setMode(k);
  if (mode === "compare") {
    tab = "properties";
    compare(other);
  }
  renderModes();
  renderStageTools();
  renderStrip();
  renderTree();
  renderPanel();
  emptyState();
  recordUrl();
  stage.draw();
}
function emptyState() {
  const r = current();
  let html = "";
  if (!good(r))
    html = `<section class="centerState">${r.state === "working" ? '<i class="spin"></i>' : icon("info", 26)}<h2>${t(r.state)}</h2><p>${esc(r.error || stageText(info.stage))}</p><p>${t(r.state === "working" ? "wait" : "recovery")}</p><code>kinurig resume ${model.id}</code></section>`;
  $("#empty").innerHTML = html;
}
function stageText(str) {
  if (lang === "zh") return str;
  const key = /导出|打包/.test(str)
    ? "export"
    : /检查|核验|重测|回放/.test(str)
      ? "checks"
      : /绑定|分组/.test(str)
        ? "build"
        : /待分层/.test(str)
          ? "pending"
          : "cut";
  return t(key);
}
function renderStageTools() {
  const d = info.canvas;
  if (!d) {
    $("#stageUI").innerHTML = "";
    return;
  }
  const native = mode === "motion" && info.native;
  $("#stageUI").innerHTML =
    `<div class="float topLeft">${mode === "compare" ? tag(v(model.revisions.find((r) => r.id === other).number)) : mode === "motion" ? tag(t("native"), "live") : `<span class="coord">${d.width} × ${d.height}</span>`}</div>
  ${mode === "compare" ? `<div class="float topRight">${tag(v(current().number))}</div><label id="divider" style="left:${stage.wipe * 100}%">${icon("swap", 18)}</label><input type="range" aria-label="${t("wipe")}" id="wipe" min="0" max="100" value="${stage.wipe * 100}">` : ""}
  ${mode !== "compare" && !native ? `<div class="float rail">${ib("pick", "cursor", "pick", !stage.pan ? "chosen" : "")}${ib("pan", "hand", "pan", stage.pan ? "chosen" : "")}${ib("solo", "solo", "solo", stage.solo ? "chosen" : "", selected ? "" : "disabled")}${mode === "motion" ? ib("wire", "mesh", "wire", stage.wire ? "chosen" : "") : ""}</div>` : ""}
  ${native ? `<div class="float rail">${ib("solo", "solo", "solo", stage.solo ? "chosen" : "")}${ib("wire", "mesh", "wire", stage.wire ? "chosen" : "")}${ib("fit", "fit", "fit")}</div>` : ""}
  ${!native ? `<div class="float zoom">${ib("out", "minus", "zoomOut")}<button id="zoom" data-action="fit" title="${t("fit")}">${Math.round(stage.scale * 100)}%</button>${ib("in", "plus", "zoomIn")}<i class="separator"></i>${ib("fit", "fit", "fit")}</div>` : ""}
  <div class="float back">${ib("back", "grid", "background")}</div>`;
}
function renderStrip() {
  const r = selectedRow();
  let html = "";
  if (mode === "compare") {
    html = `<label class="line">${icon("compare")}<strong>${t("compareWith")}</strong><select id="diffSelect">${validVersions()
      .map((r) => opt(r.id, v(r.number) + " · " + keyTitle(r), other))
      .join(
        "",
      )}</select></label><div class="spacer"></div>${v(current().number)}`;
  } else if (mode === "motion") {
    const param = (k, key, min) =>
      `<label class="param">${t(key)}<input type="range" data-pose="${k}" aria-label="${t(key)}" min="${min}" max="1" step=".01" value="${stage.pose[k]}"></label>`;
    html = `${ib("play", stage.playing ? "pause" : "play", stage.playing ? "pause" : "play", "play")}${btn("follow", "cursor", "follow", stage.follow ? "chosen" : "")}<i class="separator"></i>${param("x", "angle", -1)}${param("y", "pitch", -1)}${param("mouth", "mouth", 0)}${ib("blink", "eye", "blink")}${ib("reset", "reset", "reset")}`;
  } else if (r) {
    html = `<div class="path">${icon("folder", 15)}${r.group
      .split("/")
      .map((_, i, parts) => esc(groupName(parts.slice(0, i + 1).join("/"))))
      .join(
        icon("right", 11),
      )}${icon("right", 11)}<b>${esc(displayName(r))}</b></div><div class="spacer"></div>${btn("solo", "solo", "solo", "small " + (stage.solo ? "chosen" : ""))}`;
  } else if (info.canvas)
    html = `${icon("layers")}${t(current().state)}<div class="spacer"></div>${t(model.mode)}`;
  $("#strip").innerHTML = html;
}
function section(title, content, tail = "") {
  return `<section class="block"><div class="line sectionTitle"><h3>${esc(title)}</h3>${tail}</div>${content}</section>`;
}
const kv = (key, value) =>
  `<div class="kv"><span>${esc(key)}</span><b>${esc(value)}</b></div>`;
const actionLink = (uri, ico, key) =>
  `<a class="button outline" href="${uri}" download>${icon(ico)}${esc(key)}</a>`;
function layerName(id) {
  if (!id) return t("whole");
  const row = rows.find((r) => r.id === id);
  return row ? displayName(row) : id;
}
function axisControl(row, axis) {
  const value = stage.axisValue ?? axis.default;
  return `<div class="axis"><div class="line"><label for="partAxis">${esc(adjustment(row))}</label><output for="partAxis">${Number(value).toFixed(2)}</output>${ib("resetAxis", "reset", "resetAxis")}</div>
 <input id="partAxis" type="range" data-axis="${esc(axis.id)}" data-neutral="${axis.default}" min="${axis.min}" max="${axis.max}" value="${value}" step="0.01" aria-describedby="axisHint">
 <small id="axisHint">${t("axisHint")}</small></div>`;
}
function bindingDetails(row) {
  const b = row.binding;
  if (!b?.mesh) return "";
  const groups = [
    ["meshId", [b.mesh]],
    ["directAxes", b.axes],
    ["fromParent", b.inherited],
    ["fromPhysics", b.physics],
  ];
  const ids = groups
    .filter(([, list]) => list?.length)
    .map(([key, list]) =>
      '<p class="hint">' + esc(t(key)) + "</p>" +
      list.map((id) => "<code>" + esc(id) + "</code>").join(""),
    )
    .join("");
  const density = Number.isFinite(b.delivered_density)
    ? kv(t("packedDensity"), b.delivered_density.toFixed(2) + "×")
    : "";
  return density + '<details class="sourceIds"><summary>' +
    esc(t("bindingPath")) + "</summary>" + ids + "</details>";
}
function inspector() {
  const r = selectedRow();
  if (!r)
    return section(
      t("sourceRef"),
      `<p>${t("noSource")}</p>` +
        kv(t("framing"), t(model.mode)) +
        kv(t("profile"), t(model.profile)),
    );
  const material = `<select id="material" aria-label="${t("material")}">${catalog.materials.map((m) => opt(m, t(m), r.material)).join("")}</select><div id="decision" hidden><p class="hint">${t("saveHint")}</p>${btn("material", "branch", "save", "primary wide")}</div>`;
  const net = stage.net,
    geo = stage.geometry[selected];
  const metric = (n, k, cls) =>
    `<div><b>${n ?? "–"}</b><small>${cls ? `<i class="point ${cls}"></i>` : ""}${t(k)}</small></div>`;
  const wire = `<div class="metrics">${metric(net?.rim.size, "edges", "gold")}${metric(net?.inner.length, "inner", "blue")}${metric(net?.count, "triangles")}</div>`;
  const rect = r.rect,
    location =
      kv(t("position"), Math.round(rect.left) + " , " + Math.round(rect.top)) +
      kv(t("pixels"), r.size.join(" × ")) +
      kv(t("stack"), `${r.order + 1} / ${rows.length}`) +
      kv(t("opacity"), Math.round(100 * r.opacity) + "%");
  const isChecked = current().reviews.some(
    (x) => x.kind === "pass" && x.layer === selected,
  );
  let performance = "";
  if (mode === "motion" && stage.caps) {
    const c = stage.caps;
    const axis = c.parameters.find((p) => p.id === geo?.parameter);
    performance = section(
      t("performance"),
      `<select id="clip" aria-label="${t("motion")}">${opt("", "— " + t("motion") + " —", "")}${c.clips.map((o) => opt(o.id, clipName(o.name))).join("")}</select><div class="expr">${c.expressions.map((o) => `<button class="small outline" data-action="expression" data-id="${esc(o.id)}">${esc(clipName(o.name))}</button>`).join("")}</div>` +
        kv(t("renderMeshes"), c.meshes.length) +
        kv(t("physicsGroups"), c.chains.length) +
        (axis ? axisControl(r, axis) : ""),
    );
  }
  return (
    `<div class="selectedPlate"><div class="thumb"><img src="${picture(r)}" alt=""></div><div><h2>${esc(displayName(r))}</h2><details class="sourceIds"><summary>${t("ids")}</summary><code>${esc(r.id)}</code>${geo?.parameter || r.parameter ? `<code>${esc(geo?.parameter || r.parameter)}</code>` : ""}</details></div></div>` +
    performance +
    section(t("material"), material) +
    section(
      t("geometry"),
      wire + (!geo ? `<p class="hint">${t("sourceMesh")}</p>` : "") + bindingDetails(r),
      `<small class="dim">${t(geo ? "measured" : "unmapped")}</small>`,
    ) +
    section(
      t("placement"),
      location +
        `<div class="tagline">${r.tags.map((tg) => tag(tagName(tg))).join("")}</div>`,
    ) +
    `<div class="block operation"><div class="pair">${actionLink(picture(r).replace("/layer?", "/plate?"), "export", t("plate"))}${btn("replace", "swap", "replace", "outline")}</div><div class="pair">${btn("pass", "check", isChecked ? "pass" : "checkLayer", isChecked ? "checked" : "", isChecked ? "disabled" : "")}${btn("comment", "chat", "comment")}</div></div>`
  );
}
function reviewPanel() {
  const rev = current(),
    comments = rev.reviews.filter((x) => x.kind === "comment"),
    unresolved = comments.filter((x) => !x.done).length,
    checked = new Set(
      rev.reviews.filter((x) => x.kind === "pass").map((x) => x.layer),
    );
  const stats = `<div class="reviewStats">${kv(t("coverage"), `${checked.size} / ${rows.length}`)}${kv(t("openNotes"), unresolved)}</div>`;
  const findings = info.issues || [],
    qa = info.qa || {};
  const qaText =
    (qa.foreground_match_pct != null
      ? kv(t("match"), Number(qa.foreground_match_pct).toFixed(2) + "%")
      : "") +
    (info.replay
      ? kv(
          t("replay"),
          (info.replay.samples ?? "—") +
            " · " +
            (technical.get(info.replay.status) ?? info.replay.status),
        )
      : "") +
    findings.map((s) => `<p class="warning">${esc(s)}</p>`).join("");
  const differences = Object.entries(info.losses || {})
    .flatMap(([type, entries]) =>
      entries.map((r) =>
        kv(
          `${technical.get(type) ?? type} · ${technical.get(r.feature) ?? r.feature}`,
          `${technical.get(r.handling) ?? r.handling} × ${r.count}`,
        ),
      ),
    )
    .join("");
  const decisions = rev.reviews
    .slice()
    .reverse()
    .map(
      (c) =>
        `<div class="thread ${c.done ? "done" : ""}"><div class="line"><b>${esc(c.author)}</b><small>${new Date(c.at).toLocaleDateString(lang)}</small></div><button class="link" data-action="jump" data-id="${esc(c.layer)}">${esc(layerName(c.layer))}</button><p>${esc(c.kind === "pass" ? t("pass") : c.body)}</p>${c.by ? `<small>${esc(c.by)} · ${t(c.done ? "resolved" : "open")}</small>` : ""}${c.kind === "comment" ? btn(c.done ? "reopen" : "resolve", c.done ? "reset" : "check", c.done ? "reopen" : "resolve", "small outline", `data-id="${c.id}"`) : ""}</div>`,
    )
    .join("");
  return (
    `<div class="block">${stats}${btn("comment", "plus", "comment", "outline wide")}${btn("approve", "check", model.approved === rev.id ? "approved" : "approve", "primary wide", unresolved || model.approved === rev.id ? "disabled" : "")}${unresolved ? `<p class="hint">${t("unresolved")}</p>` : ""}</div>` +
    (info.native
      ? section(
          t("turnReview"),
          turnStats(qa, kv) +
            btn("turn-room", "compare", "turnRoom", "outline wide") +
            (info.artifacts.includes("turn-sheet")
              ? actionLink(base + "/turn-sheet", "export", t("turnSheet"))
              : ""),
        )
      : "") +
    (qaText ? section(t("checks"), qaText) : "") +
    (differences
      ? `<details class="block"><summary>${t("conversion")} · ${qa.export_losses}</summary>${differences}</details>`
      : "") +
    (info.preflight?.length
      ? `<details class="block"><summary>${t("planNotes")} · ${info.preflight.length}</summary>${info.preflight.map((c) => `<p>${esc(c.layer ? layerName(c.layer) : c.layers?.map(layerName).join(", "))} ${esc(c.reason)}</p>`).join("")}</details>`
      : "") +
    section(t("notes"), decisions || `<p class="hint">${t("noNotes")}</p>`)
  );
}
function historyPanel() {
  return `<div class="block">${btn("upload", "upload", "newRev", "outline wide")}</div><div class="timeline">${revs()
    .map((r) => {
      const active = r.id === current().id,
        p = model.revisions.find((x) => x.id === r.parent);
      return `<div class="revision ${active ? "here" : ""}"><button class="snapshot" data-action="version" data-id="${r.id}">
   ${good(r) ? `<img src="${url(model.id, r.id)}/preview" alt="">` : icon("clock", 24)}<div><div class="line"><b>${v(r.number)}</b>${model.approved === r.id ? tag(t("approved"), "yes") : r.id === model.head ? tag(t("latest")) : ""}</div><strong>${esc(keyTitle(r))}</strong><small>${esc(r.author)} · ${new Date(r.created).toLocaleDateString(lang)}</small></div></button>
   <div class="revLine">${p ? `${icon("branch", 13)} ${v(p.number)} · ` : ""}${t(r.state)}</div>
   ${good(r) ? `<div class="line">${!active && good(current()) ? btn("vs", "compare", "compare", "small", `data-id="${r.id}"`) : ""}${btn("restore", "branch", "restore", "small", `data-id="${r.id}"`)}</div>` : ""}</div>`;
    })
    .join("")}</div>`;
}
async function compare(id) {
  other = id;
  otherInfo = null;
  const token = seq;
  const b = url(model.id, id);
  const [d] = await Promise.all([request(b), stage.compare(b)]);
  if (token !== seq || other !== id) return;
  otherInfo = d;
  renderStageTools();
  renderPanel();
  renderStrip();
}
function diffPanel() {
  if (!otherInfo) return '<i class="spin"></i>';
  const map = (x) => new Map(x.layers.map((r) => [r.id, r])),
    a = map(otherInfo),
    b = map(info);
  const oldOrder = otherInfo.layers.filter((r) => b.has(r.id)).map((r) => r.id);
  const newOrder = rows.filter((r) => a.has(r.id)).map((r) => r.id);
  const changes = {
    added: rows.filter((r) => !a.has(r.id)),
    removed: otherInfo.layers.filter((r) => !b.has(r.id)),
    changed: rows.filter(
      (r) =>
        a.has(r.id) &&
        (a.get(r.id).digest !== r.digest ||
          oldOrder.indexOf(r.id) !== newOrder.indexOf(r.id)),
    ),
  };
  const delta = Object.values(changes).flat().length;
  return (
    section(
      t("columns"),
      `<div class="line compareNumbers">${v(otherInfo.revision.number)} ${icon("arrow")} ${v(current().number)}</div>` +
        Object.entries(changes)
          .map(([k, list]) => kv(t(k), list.length))
          .join("") +
        (!delta ? `<p class="hint">${t("same")}</p>` : "") +
        (info.native && otherInfo.native
          ? btn("turn-room", "compare", "turnPair", "outline wide")
          : ""),
    ) +
    Object.entries(changes)
      .map(([k, list]) =>
        list.length
          ? section(
              t(k),
              list
                .map(
                  (r) =>
                    `<button data-action="delta" data-id="${esc(r.id)}" class="diffRow"><img alt="" src="${picture(r, k === "removed" ? url(model.id, other) : base)}"><span>${esc(displayName(r))}</span>${icon("right", 13)}</button>`,
                )
                .join(""),
            )
          : "",
      )
      .join("")
  );
}
function renderPanel() {
  const panel = $("#panel");
  const former = panel.scrollTop;
  panel.innerHTML =
    tab === "history"
      ? historyPanel()
      : !good(current())
        ? ""
        : tab === "review"
          ? reviewPanel()
          : mode === "compare"
            ? diffPanel()
            : inspector();
  if (panel.dataset.tab === tab) panel.scrollTop = former;
  else panel.scrollTop = 0;
  panel.dataset.tab = tab;
  if (info.native_portrait)
    panel.insertAdjacentHTML("afterbegin", alertLine("nativeUsed"));
  const act = current().state === "art" ? "produce" : "build";
  $("#actions").innerHTML = good(current())
    ? `<div class="line"><span class="status ${current().state}">${t(current().state)}</span><small>${t(model.mode)}</small></div>${btn(act, "play", act === "produce" ? "auto" : "build", "primary wide")}`
    : "";
}
const modal = $("#modal");
function dismiss() {
  document.body.removeAttribute("data-drawer");
  $("#veil").hidden = true;
  modal.close();
}
function drawer(side) {
  document.body.dataset.drawer = side;
  $("#veil").hidden = false;
}
const input = (name, key, max = 60) =>
  `<label>${t(key)}<input name="${name}" maxlength="${max}" ${name === "name" ? "required" : ""}></label>`;
const options = (name, key, items) =>
  `<label>${t(key)}<select name="${name}">${items.map((x) => opt(x, t(x), items[0])).join("")}</select></label>`;
const upload = (key, repl = false) =>
  `<label>${t(key)}<input type="file" name="art" required accept="${repl ? "image/png" : "image/png,image/jpeg,image/webp"}"></label>`;
const consent = () =>
  `<label class="consent"><input type="checkbox" name="consent" required>${t("consent")}</label>`;
const alertLine = (key) => `<p class="warning">${esc(t(key))}</p>`;
const files = {
  "turn-sheet": t("turnSheet"),
  "turn-check": t("turnCheck"),
  "edit-index": t("editIndex"),
  "edit-map": t("editMap"),
  "edge-matte": t("matteProof"),
  "strand-check": t("strandCheck"),
  detail: t("detailReport"),
  manifest: t("download0"),
  motion: t("download1"),
  cuts: t("download2"),
  psd: "Photoshop · PSD",
  layout: t("download3"),
  "layers.zip": "PSD + PNG + JSON",
  "sources.zip": t("download4"),
  rig: "PSD2Live",
  "cubism.zip": "Cubism · CMO3 / CAN3",
  "vtube.zip": "VTube Studio · ZIP",
  "web.zip": "Web · ZIP",
  acting: t("download5"),
  poses: t("download6"),
  restack: t("download7"),
  surface: t("download8"),
  preflight: t("download9"),
  eyes: t("download10"),
  diagonal: t("download11"),
  pitch: t("download12"),
};
function dialog(title, body, button, handler, extra = "") {
  modal.innerHTML = `<form><div class="line modalTitle"><h2>${esc(t(title))}</h2><div class="spacer"></div>${ib("dismiss", "close", "close")}</div>${body}<div id="modalError" role="alert"></div>${button ? `<div class="line end">${btn("dismiss", null, "cancel")}${extra}<button type="submit" class="primary">${esc(t(button))}</button></div>` : ""}</form>`;
  const form = modal.querySelector("form");
  form.onsubmit = async (e) => {
    e.preventDefault();
    if (submitting || !handler) return;
    submitting = true;
    const data = new FormData(form),
      f = Object.fromEntries(data.entries());
    const file = f.art;
    delete f.art;
    f.consent = !!f.consent;
    if (f.author) {
      author = f.author.trim();
      localStorage.setItem("kinu.author", author);
    }
    form.querySelectorAll("button").forEach((b) => (b.disabled = true));
    try {
      await handler(f, file, e.submitter?.value);
      dismiss();
    } catch (e) {
      $("#modalError").textContent =
        t(e.message) === e.message ? t("error") : t(e.message);
      form.querySelectorAll("button").forEach((b) => (b.disabled = false));
    } finally {
      submitting = false;
    }
  };
  if (!modal.open) modal.showModal();
}
function settings() {
  const native = cap("portrait_mode") === "native";
  const services = [
    "images",
    ...(native ? [] : ["weights", "torch"]),
    "compiler",
    "node",
    "sdk",
    "browser",
    "ffmpeg",
  ];
  dialog(
    "settings",
    `<p>${t("requirements")}</p>${native ? alertLine("nativeHint") : ""}<div class="services">${services.map((key) => `<div class="line">${key === "images" ? esc(t(key) + " · " + cap("provider")) : t(key)}<div class="spacer"></div>${tag(t(cap(key) ? "configured" : "missing"), cap(key) ? "yes" : "")}</div>`).join("")}</div><p class="hint">${t("setupHelp")}</p><div class="commands"><code>kinurig doctor</code><code>kinurig setup --sdk-zip PATH</code></div>${authorField()}<div class="hint">KinuRig ${esc(catalog.version)} · Workflow ${esc(catalog.workflow)}</div>`,
    "check",
    () => {},
  );
}
async function submit(kind, fields, file, from = current()?.id) {
  const isNew = kind === "new";
  const data = { author, ...fields, kind: isNew ? fields.kind : kind };
  if (!isNew) {
    data.expected = model.head;
    data.base = from;
  }
  const value = await request(
    isNew ? "/api/models" : path(model.id) + "/revisions",
    data,
    file,
  );
  await openVersion(value.id, value.revision, null, true);
}
function newModel(prompt = false) {
  const source = prompt
    ? `<label>${t("prompt")}<textarea name="prompt" rows="4" maxlength="8000" required></textarea></label>${consent()}`
    : upload("artFile");
  dialog(
    "new",
    `${input("name", "name")}<div class="pair">${options("mode", "framing", ["half_body", "full_body"])}${options("profile", "profile", ["dancer", "lively", "calm"])}</div>
 <div class="line">${btn("drawFile", "upload", "upload", !prompt ? "chosen" : "")}${btn("drawPrompt", "pen", "draw", prompt ? "chosen" : "", cap("images") ? "" : "disabled")}</div>${source}${!cap("images") ? `<p class="hint">${t("no_images")}</p>` : ""}`,
    "create",
    (f, file) =>
      submit("new", { ...f, kind: prompt ? "draw" : "upload" }, file),
  );
}
async function review(action, data = {}) {
  const rid = current().id;
  const updated = await request(base + "/review", {
    action,
    author,
    expected: model.head,
    ...data,
  });
  if (current().id !== rid) return;
  model = updated;
  info.revision = model.revisions.find((r) => r.id === rid);
  renderHeader();
  renderTree();
  renderPanel();
  renderModes();
}
function revisionDialog(kind, from) {
  let hint = "",
    more = "";
  if (kind === "material")
    hint = `<p>${esc(displayName(selectedRow()))} · ${esc(t(selectedRow().material))} → ${esc(t($("#material").value))}</p>`;
  if (kind === "replace")
    hint = `<p>${t("replaceHint")}</p><b>${selectedRow().size.join(" × ")} px</b>${upload("replace", true)}`;
  if (kind === "restore")
    hint = `<p>${v(model.revisions.find((x) => x.id === from).number)} · ${t("branchHint")}</p>`;
  if (kind === "upload") hint = upload("artFile");
  if (kind === "build" || kind === "auto") {
    const images = kind === "auto",
      hasRig = cap("binding");
    if ((images && !cap("cutting")) || !hasRig) {
      dialog(
        kind,
        alertLine(
          images && !cap("images")
            ? "no_images"
            : images && !cap("cutting")
              ? "no_portrait"
              : !cap("ffmpeg")
                ? "no_encoder"
                : "no_compiler",
        ) +
          `<p>${t("setupHelp")}</p><div class="commands"><code>kinurig doctor</code><code>kinurig setup --sdk-zip PATH</code></div>${btn("settings", "gear", "settings", "outline")}`,
      );
      return;
    }
    hint =
      `<p>${t(images ? "confirmArt" : "confirmBuild")}</p>` +
      (images && cap("portrait_mode") === "native"
        ? alertLine("nativeHint")
        : "") +
      (images ? consent() : "");
    if (images && hasRig)
      more = `<button type="submit" value="cut" class="outline">${t("cut")}</button>`;
  }
  const ext =
    kind === "material"
      ? { material: $("#material").value, layer: selected }
      : kind === "replace"
        ? { layer: selected }
        : {};
  dialog(
    kind,
    hint + input("note", "note", 240) + authorField(),
    ["build", "auto", "cut"].includes(kind) ? kind : "save",
    (f, file, op) => submit(op || kind, { ...f, ...ext }, file, from),
    more,
  );
}
function toggleRows(list, show) {
  stage.solo = false;
  for (const r of list) {
    if (show) {
      stage.hidden.delete(r.id);
      if (!r.visible) stage.shownExtras.add(r.id);
    } else {
      stage.hidden.add(r.id);
      stage.shownExtras.delete(r.id);
    }
  }
  stage.draw();
  renderTree();
  renderStageTools();
  renderStrip();
}
function changeTab(k) {
  tab = k;
  renderModes();
  renderPanel();
}
function resetAxis() {
  stage.axisValue = null;
  const axis = $("[data-axis]");
  if (!axis) return;
  axis.value = axis.dataset.neutral;
  $(".axis output").textContent = Number(axis.value).toFixed(2);
  stage.send("parameter", axis.dataset.axis, null);
}
function resetPose() {
  resetAxis();
  stage.pose = { x: 0, y: 0, blink: 0, mouth: 0 };
  stage.follow = true;
  stage.manual = false;
  stage.playing = false;
  stage.target = null;
  stage.send("reset");
  stage.send("tracking", null, true);
  stage.send("hold", null, false);
  stage.draw();
  renderStrip();
}
async function click(button) {
  const { action: k, id } = button.dataset;
  if (k === "new" || k === "drawFile") return newModel();
  if (k === "drawPrompt") return newModel(true);
  if (k === "settings") return settings();
  if (k === "dismiss") return dismiss();
  if (k === "left" || k === "right") return drawer(k);
  if (k === "turn-room" && info.native) {
    dialog("turnReview", '<div id="turnRoom"></div>');
    const chosen = mode === "compare" && otherInfo?.native ? other : null;
    return openTurns({
      modal,
      model,
      catalog,
      current: current(),
      chosen,
      url,
    });
  }
  if (k === "export")
    return dialog(
      "export",
      `<h3>${esc(model.name)} / ${v(current().number)}</h3><div class="downloads">${info.artifacts.map((key) => actionLink(`${base}/${key}`, "export", files[key] || key)).join("") || t("none")}</div>`,
    );
  if (k === "tab") return changeTab(id);
  if (k === "mode") return setMode(id);
  if (k === "version") return openVersion(model.id, id, null, true);
  if (k === "vs") {
    other = id;
    dismiss();
    return setMode("compare");
  }
  if (k === "delta") {
    if (!rows.some((r) => r.id === id))
      await openVersion(model.id, other, "layers");
    setMode("layers");
    select(id, true);
    dismiss();
    return;
  }
  if (k === "group") {
    if (openGroups.has(id)) openGroups.delete(id);
    else openGroups.add(id);
    renderTree();
    return;
  }
  if (k === "fold") {
    if (openGroups.size) openGroups.clear();
    else
      for (const r of rows) {
        const parts = r.group.split("/");
        parts.forEach((g, i) =>
          openGroups.add(parts.slice(0, i + 1).join("/")),
        );
      }
    renderTree();
    return;
  }
  if (k === "groupEye" || k === "eye") {
    const list = rows.filter((r) =>
      k === "eye"
        ? r.id === id
        : r.group === id || r.group.startsWith(id + "/"),
    );
    if (mode === "motion" || mode === "compare") setMode("layers");
    return toggleRows(list, !list.some((r) => stage.shown(r)));
  }
  if (k === "showAll") {
    stage.hidden.clear();
    stage.shownExtras.clear();
    stage.solo = false;
    stage.syncNative();
    stage.draw();
    renderTree();
    renderStageTools();
    renderStrip();
    return;
  }
  if (k === "layer" || k === "jump") {
    if (k === "jump" && !id) return;
    if (mode === "compare") setMode("layers");
    if (!good(current())) return;
    select(id, k === "jump");
    if (k === "jump") changeTab("properties");
    if (document.body.dataset.drawer === "left") dismiss();
    return;
  }
  if (k === "in" || k === "out")
    return stage.zoomAt(k === "in" ? 1.2 : 1 / 1.2);
  if (k === "fit") return stage.fit();
  if (
    k === "pan" ||
    k === "pick" ||
    k === "solo" ||
    k === "wire" ||
    k === "back"
  ) {
    if (k === "pan" || k === "pick") stage.pan = k === "pan";
    if (k === "solo") stage.solo = !stage.solo;
    if (k === "wire") stage.wire = !stage.wire;
    if (k === "back") {
      bg = (bg + 1) % 3;
      $("#stage").dataset.bg = bg;
      stage.send("backdrop", ["", "dark", "white"][bg]);
    }
    stage.syncNative();
    stage.draw();
    renderStageTools();
    renderTree();
    renderStrip();
    return;
  }
  if (k === "produce") return revisionDialog("auto");
  if (["build", "replace", "restore", "material", "upload"].includes(k))
    return revisionDialog(k, id);
  if (k === "comment") {
    const html = `<label>${t("review")}<select name="layer">${opt("", t("whole"), selected)}${rows.map((r) => opt(r.id, displayName(r), selected)).join("")}</select></label>${authorField()}<label>${t("notes")}<textarea name="body" maxlength="2000" required rows="4" placeholder="${t("write")}"></textarea></label>`;
    return dialog(k, html, k, async (f) => {
      await review("comment", f);
      changeTab("review");
    });
  }
  if (k === "approve" || k === "pass")
    return dialog(
      k === "pass" ? "checkLayer" : k,
      `<p>${esc(model.name)} / ${v(current().number)} ${k === "pass" ? "· " + esc(displayName(selectedRow())) : "· " + esc(t(current().state))}</p>${authorField()}`,
      "check",
      (f) => review(k, { ...f, layer: k === "pass" ? selected : null }),
    );
  if (k === "resolve" || k === "reopen") return review(k, { thread: id });
  if (k === "expression") {
    stage.send("expression", id);
    button.classList.toggle("chosen");
    return;
  }
  if (k === "resetAxis") return resetAxis();
  if (k === "reset") return resetPose();
  if (k === "blink") {
    stage.setPose("blink", 1);
    renderStrip();
    const ver = seq;
    setTimeout(() => {
      if (ver === seq && mode === "motion") stage.setPose("blink", 0);
    }, 195);
    return;
  }
  if (k === "follow") {
    const next = !stage.follow;
    resetPose();
    stage.follow = next;
    stage.send("tracking", null, next);
    renderStrip();
    return;
  }
  if (k === "play") {
    const play = !stage.playing;
    stage.manual = false;
    stage.follow = false;
    stage.playing = play;
    stage.target = null;
    stage.send("tracking", null, false);
    if (stage.frame) {
      if (play) {
        resetAxis();
        stage.send("reset");
        stage.send("tracking", null, false);
        stage.send(
          "clip",
          $("#clip")?.value ||
            stage.caps?.clips.find((c) => c.name === "Sway")?.id,
        );
      }
      stage.send("hold", null, !play);
    }
    if (!play) stage.manual = true;
    renderStrip();
    return;
  }
}
document.addEventListener("click", (event) => {
  const el = event.target.closest("[data-action]");
  if (el && !el.disabled) click(el).catch(problem);
});
document.addEventListener("input", ({ target: el }) => {
  if (el.id === "filter") {
    query = el.value;
    if (!query.trim()) revealParents();
    renderTree();
    if (!query.trim())
      $("#tree .selected")?.scrollIntoView({ block: "nearest" });
  }
  if (el.id === "wipe") {
    stage.wipe = el.value / 100;
    $("#divider").style.left = el.value + "%";
    stage.draw();
  }
  if (el.dataset.axis) {
    stage.axisValue = Number(el.value);
    $(".axis output").textContent = stage.axisValue.toFixed(2);
    stage.send("parameter", el.dataset.axis, stage.axisValue);
  }
  if (el.dataset.pose) {
    stage.setPose(el.dataset.pose, Number(el.value));
    $("#strip [data-action=follow]").classList.remove("chosen");
    $("#strip [data-action=play]").innerHTML = icon("play");
  }
});
document.addEventListener("change", ({ target: el }) => {
  if (el.id === "models") openVersion(el.value);
  if (el.id === "versions") openVersion(model.id, el.value, null, true);
  if (el.id === "language") {
    localStorage.setItem("kinu.language", el.value);
    location.reload();
  }
  if (el.id === "material")
    $("#decision").hidden = el.value === selectedRow().material;
  if (el.id === "diffSelect") compare(el.value);
  if (el.id === "clip") {
    resetPose();
    stage.send("clip", el.value);
    stage.send("tracking", null, false);
    stage.playing = !!el.value;
    stage.follow = false;
    renderStrip();
  }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !modal.open) dismiss();
  if (
    modal.open ||
    e.ctrlKey ||
    e.metaKey ||
    e.altKey ||
    e.target.matches("input,select,textarea") ||
    !model
  )
    return;
  if (e.key === "/") {
    e.preventDefault();
    if ($("#left").getBoundingClientRect().left < 0) drawer("left");
    $("#filter").focus();
  }
  if ("1234".includes(e.key)) setMode(Object.keys(labels)[Number(e.key) - 1]);
  if (e.key === "0") stage.fit();
  if (e.key === "=" || e.key === "+") stage.zoomAt(1.2);
  if (e.key === "-") stage.zoomAt(1 / 1.2);
  if (e.key === " " && !e.target.closest("button")) {
    e.preventDefault();
    stage.space = true;
    stage.draw();
  }
  if (e.key.toLowerCase() === "s" && selected)
    click({ dataset: { action: "solo" } });
});
document.addEventListener("keyup", (e) => {
  if (e.key === " ") {
    stage.space = false;
    stage.draw();
  }
});
const [pid, rid, initial] = location.hash.slice(1).split("/");
openVersion(pid, rid, Object.hasOwn(labels, initial) ? initial : null).catch(
  problem,
);
