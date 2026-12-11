// Entry point: routing, the application shell and global behaviour.
import { downloadText, engine, onEngine } from "./engine.js";
import { icon } from "./icons.js";
import { changed, completedScans, init, openIssues, state, subscribe } from "./state.js";
import { $, $$, esc } from "./ui.js";
import { ROUTES } from "./views.js";

const NAV = [
  ["overview", "Overview", "#/"],
  ["files", "Files", "#/files"],
  ["scans", "Scans", "#/scans"],
  ["findings", "Findings", "#/findings"],
  ["risk", "Risk", "#/risk"],
  ["reports", "Reports", "#/reports"],
];

function parseRoute() {
  const raw = location.hash.replace(/^#\/?/, "").split("#")[0];
  const [path, qs] = raw.split("?");
  const parts = path.split("/").filter(Boolean).map(decodeURIComponent);
  for (const [pattern, route] of Object.entries(ROUTES)) {
    const segs = pattern.split("/").filter(Boolean);
    if (segs.length !== parts.length) continue;
    const params = [];
    if (segs.every((seg, i) => (seg.startsWith(":") ? params.push(parts[i]) : seg === parts[i]))) {
      return { route, params, query: qs ? new URLSearchParams(qs) : null, key: path };
    }
  }
  return { route: ROUTES[""], params: [], query: null, key: "" };
}

function renderNav(active) {
  const openCount = completedScans().reduce((n, s) => n + openIssues(s).length, 0);
  const link = ([id, label, href]) => `<a href="${href}" class="nav-link${active === id ? " active" : ""}" ${active === id ? 'aria-current="page"' : ""}>${icon(id)}<span>${label}</span>${id === "findings" && openCount ? `<span class="nav-count" aria-label="${openCount} open">${openCount}</span>` : ""}</a>`;
  $("#nav").innerHTML = NAV.map(link).join("");
  $("#nav-secondary").innerHTML = link(["settings", "Settings", "#/settings"]) +
    `<a href="../" class="nav-link" target="_blank" rel="noopener">${icon("docs")}<span>Documentation</span>${icon("external", 12)}</a>`;
}

function renderEngine() {
  const el = $("#engine");
  const status = engine.status;
  el.className = `engine engine-${status}`;
  el.innerHTML = status === "ready"
    ? `<span class="engine-dot"></span><span><b>Engine ready</b><span class="muted">DataSentry ${esc(engine.version)}</span></span>`
    : status === "failed"
      ? `<span class="engine-dot"></span><span><b>Engine unavailable</b><span class="muted">See the notice on the page</span></span>`
      : `<span class="spinner"></span><span><b>${engine.slow ? "Still loading" : "Starting engine"}</b><span class="muted">${esc(engine.text)} · ${downloadText() ? `<span data-download>${downloadText()}</span>` : `step ${engine.step || 1} of 3`}</span></span>`;
}

function applyTheme() {
  const theme = state.settings.theme;
  if (theme === "system") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", theme);
}

let lastKey = null;
function render() {
  const { route, params, query, key } = parseRoute();
  const content = $("#content");

  // Keep keyboard focus and caret position across re-renders of the same screen.
  const active = document.activeElement;
  const focusId = content.contains(active) && (active.id || (active.dataset?.f && `[data-f="${active.dataset.f}"]`));
  const caret = active && "selectionStart" in active ? [active.selectionStart, active.selectionEnd] : null;

  content.innerHTML = route.render(params, query);
  route.bind?.(content, params);
  renderNav(route.nav);
  applyTheme();
  document.title = `${route.title} · DataSentry`;

  if (key !== lastKey) {
    lastKey = key;
    $("#main").scrollTop = 0;
    $("#content h1")?.focus({ preventScroll: true });
  } else if (focusId) {
    const el = focusId.startsWith("[") ? $(focusId, content) : document.getElementById(focusId);
    if (el) {
      el.focus({ preventScroll: true });
      if (caret && "setSelectionRange" in el) { try { el.setSelectionRange(...caret); } catch { /* not a text input */ } }
    }
  }
}

// Clicking anywhere on a table row opens it, unless the click was on a control.
document.addEventListener("click", (e) => {
  const row = e.target.closest("tr[data-href]");
  if (!row || e.target.closest("a, button, input, select, label")) return;
  location.hash = row.dataset.href;
});

$("#close-report").onclick = () => $("#report-dialog").close();
$("#report-dialog").addEventListener("close", () => { $("#report-frame").srcdoc = ""; });

window.addEventListener("hashchange", render);
subscribe(render);
onEngine((_, kind) => {
  // Byte counts arrive several times a second: update the counters, not the page.
  if (kind === "bytes") {
    const text = downloadText();
    if (text && document.querySelector("[data-download]")) $$("[data-download]").forEach((el) => { el.textContent = text; });
    else renderEngine();
    return;
  }
  renderEngine();
  changed();
});
window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", applyTheme);

renderEngine();
render();
init();
