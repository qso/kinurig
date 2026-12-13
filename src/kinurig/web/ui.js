import { t } from "./i18n.js";
const paths = {
  down: "M6 9l6 6 6-6",
  right: "M9 6l6 6-6 6",
  close: "M6 6l12 12M6 18L18 6",
  plus: "M5 12h14M12 5v14",
  minus: "M5 12h14",
  model: "M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5m-9 5v10",
  layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  folder: "M3 19V5h6l2 2h10v12z",
  search: "M17 17l5 5 M19 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0Z",
  folderOpen: "M3 19V5h6l2 2h9v3M3 19l3-9h16l-3 9z",
  eye: "M1.8 12Q12 -3.3 22.2 12 12 27.3 1.8 12ZM15.2 12a3.2 3.2 0 1 1-6.4 0 3.2 3.2 0 1 1 6.4 0Z",
  hide: "M2 2l20 20M3 9l-1 3q4 7 11 7m-5-13q9-3 14 6l-3 4",
  solo: "M12 3a9 9 0 1 1 0 18 9 9 0 1 1 0-18ZM12 9a3 3 0 1 1 0 6 3 3 0 1 1 0-6Z",
  fit: "M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5M8 8h8v8H8z",
  mesh: "M4 5l14-2 3 13-11 5-8-8zM4 5l17 11M18 3l-8 18-6-16M2 13l16-10",
  motion: "M2 12h5l3-9 4 18 3-9h5",
  compare: "M12 2v20M9 5H3v14h6m6 0h6V5h-6",
  clock: "M3 4v6h6M3 10a9 9 0 1 1 2 8m7-11v5l3 2",
  globe:
    "M21.5 12a9.5 9.5 0 1 1-19 0 9.5 9.5 0 1 1 19 0ZM2.5 12h19M12 2.5c-6 5-6 14 0 19 6-5 6-14 0-19Z",
  gear: "M4 6h4m4 0h8M4 12h10m4 0h2M4 18h2m4 0h10M12 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0ZM18 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0ZM10 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0Z",
  export: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  upload: "M12 15V3M7 8l5-5 5 5M4 15v5h16v-5",
  play: "M6 4v16l14-8Z",
  pause: "M8 4v16m8-16v16",
  arrow: "M3 12h17m-6-6 6 6-6 6",
  chat: "M4 4h16v13H9l-5 4zM8 9h8m-8 4h5",
  check: "M4 12l5 5L20 6",
  pin: "M8 3h8l-1 7 4 4H5l4-4zM12 14v7",
  collapse: "M7 3l5 5 5-5M7 21l5-5 5 5",
  cursor: "M4 3l16 9-7 2-3 7z",
  lock: "M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3",
  hand: "M5 13V7a1.8 1.8 0 0 1 3.6 0v5-8a1.8 1.8 0 0 1 3.6 0v8-7a1.8 1.8 0 0 1 3.6 0v8-5a1.8 1.8 0 0 1 3.6 0v7q0 6-6 6H10c-4 0-5-4-8-8q-1-4 3 0Z",
  branch:
    "M6 3v13M6 16Q18 16 18 8 M9 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM21 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0Z",
  reset: "M3 4v6h6M3 10a9 9 0 1 1 2 8",
  grid: "M4 4h16v16H4ZM12 4v16M4 12h16",
  bone: "M6 18L18 6M9 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM21 6a3 3 0 1 1-6 0 3 3 0 1 1 6 0Z",
  pen: "M4 20l5-1L21 7l-4-4L5 15zM14 6l4 4",
  panel: "M3 4h18v16H3ZM15 4v16",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 11v5m0-9v.25",
  swap: "M3 8h17l-4-4m5 12H4l4 4",
};
export const $ = (s) => document.querySelector(s);
export const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
export const icon = (key, n = 16) =>
  `<svg aria-hidden="true" width="${n}" height="${n}" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[key] || paths.info}"/></svg>`;
export function btn(action, ico, key, cls = "", extra = "", show = true) {
  const label = esc(t(key));
  return `<button type="button" data-action="${action}" class="${cls}" title="${label}" aria-label="${label}" ${extra}>${ico ? icon(ico) : ""}${show ? `<span>${label}</span>` : ""}</button>`;
}
export const ib = (action, ico, key, cls = "", extra = "") =>
  btn(action, ico, key, "icon " + cls, extra, false);
export const opt = (id, name, current) =>
  `<option value="${esc(id)}" ${String(id) === String(current) ? "selected" : ""}>${esc(name)}</option>`;
export const v = (n) => "v" + String(n).padStart(2, "0");
export async function request(path, data, file) {
  const options = {};
  if (data) {
    options.method = "POST";
    options.headers = { "X-KinuRig": "1" };
    if (file) {
      options.body = new FormData();
      options.body.append("data", JSON.stringify(data));
      options.body.append("art", file);
    } else {
      options.body = JSON.stringify(data);
      options.headers["Content-Type"] = "application/json";
    }
  }
  const res = await fetch(path, options);
  const json = await res.json();
  if (!res.ok) throw Error(json.error || "failed");
  return json;
}
