// Screens. Each view returns HTML for the content area and binds its own events.
import { call, downloadText, engine } from "./engine.js";
import { icon } from "./icons.js";
import {
  ACCEPTED, addFiles, allFindings, cancelFile, changed, clearFiles, completedScans, deleteAllScans, deleteScan,
  findScan, fixScan, loadSample, openIssues, removeFile, rescan, retryFile, riskOf, riskReason, scanFiles,
  sensitiveOpen, setIssueStatus, state, updateSettings, visibleScans,
} from "./state.js";
import { scans as dbScans, storageSize } from "./store.js";
import {
  $, $$, CATEGORY, RISK, SENSITIVE, SEVERITY, STATUS, ago, bytes, catLabel, confBadge, confirmDialog, csv, date,
  download, empty, esc, num, pct, rich, riskBadge, sampleBadge, scoreClass, sevBadge, statusBadge, toast,
} from "./ui.js";

// ---- Shared pieces ------------------------------------------------------------------

const sizeLimit = (mb) => (mb >= 1024 ? `${mb / 1024} GB` : `${mb} MB`);

// Live download counter inside the start-up notice (updated in place by app.js).
function progressNote() {
  const text = downloadText();
  return text ? `, <span data-download>${text}</span>` : "";
}

function header(title, subtitle = "", actions = "", crumbs = []) {
  const trail = crumbs.length
    ? `<nav class="crumbs" aria-label="Breadcrumb">${crumbs.map(([label, href]) => (href ? `<a href="${href}">${esc(label)}</a>` : `<span aria-current="page">${esc(label)}</span>`)).join(`<span class="sep">/</span>`)}</nav>`
    : "";
  return `<header class="page-head">${trail}<div class="page-head-row"><div><h1 tabindex="-1">${title}</h1>${subtitle ? `<p class="subtitle">${subtitle}</p>` : ""}</div>${actions ? `<div class="page-actions">${actions}</div>` : ""}</div></header>`;
}

function card(title, body, { actions = "", id = "", flush = false, cls = "" } = {}) {
  return `<section class="card ${cls}" ${id ? `id="${id}"` : ""}>${title ? `<header class="card-head"><h2>${title}</h2>${actions ? `<div class="card-actions">${actions}</div>` : ""}</header>` : ""}<div class="card-body ${flush ? "flush" : ""}">${body}</div></section>`;
}

function kpi(label, value, sub = "", href = "") {
  const inner = `<span class="kpi-label">${label}</span><span class="kpi-value">${value}</span>${sub ? `<span class="kpi-sub">${sub}</span>` : ""}`;
  return href ? `<a class="kpi" href="${href}">${inner}</a>` : `<div class="kpi">${inner}</div>`;
}

const counts = (issues) => ({
  critical: issues.filter((i) => i.severity === "critical").length,
  warning: issues.filter((i) => i.severity === "warning").length,
  info: issues.filter((i) => i.severity === "info").length,
});

function countCells(issues) {
  const c = counts(issues);
  return `<span class="counts"><span class="n sev-critical" title="Critical">${c.critical}</span><span class="n sev-warning" title="Warning">${c.warning}</span><span class="n sev-info" title="Info">${c.info}</span></span>`;
}

const scoreCell = (s) => (s == null ? "—" : `<span class="score score-${scoreClass(s)}">${s}</span>`);
const shape = (scan) => (scan.summary?.kind === "files" && scan.summary.files
  ? `${num(scan.summary.files.count)} files`
  : (scan.summary?.splits || []).map((p) => `${num(p.rows)} × ${p.columns}`).join(" · "));
const isZip = (scan) => (scan.files || []).some((f) => /\.zip$/i.test(f.name));
// "4 files: .bin 2, .json 2"
const fileTypes = (f) => `${num(f.count)} files (${bytes(f.bytes)}): ${Object.entries(f.types).slice(0, 5).map(([k, v]) => `${esc(k)} ${num(v)}`).join(", ")}`;
const sampleNote = (scan) => (scan.sample ? ` ${sampleBadge()}` : "");
const findingHref = (scan, issue) => `#/findings/${scan.id}/${issue.id}`;

function bars(rows, { max = Math.max(1, ...rows.map((r) => r.value)), suffix = "" } = {}) {
  if (!rows.length) return `<p class="muted">Nothing to show yet.</p>`;
  return `<ul class="bars">${rows.map((r) => {
    const label = r.href ? `<a href="${r.href}">${esc(r.label)}</a>` : esc(r.label);
    return `<li><span class="bar-label">${label}</span><span class="bar-track"><span class="bar-fill ${r.cls || ""}" style="width:${Math.max(2, (r.value / max) * 100)}%"></span></span><span class="bar-value">${r.value}${suffix}</span></li>`;
  }).join("")}</ul>`;
}

function loading() {
  return `<div class="loading-block"><span class="spinner"></span> Loading</div>`;
}

function engineNotReady() {
  if (engine.status === "failed") {
    return `<div class="notice notice-error">${icon("findings")}<div><b>The analysis engine could not start in this browser.</b> ${esc(engine.error)}. Use a current version of Chrome, Edge, Firefox or Safari, or the <a href="../getting-started/">command-line tool</a>.</div></div>`;
  }
  if (engine.status !== "ready") {
    if (engine.slow) {
      return `<div class="notice notice-warn">${icon("info")}<div><b>The analysis engine is taking longer than usual to load</b> (${esc(engine.text)}${progressNote()}). The first visit downloads about 25 MB, which each browser keeps for later visits. On a slow connection this can take several minutes; while the number above keeps rising it is still working. If it stops, reload the page or use the <a href="../getting-started/">command-line tool</a>.</div></div>`;
    }
    return `<div class="notice">${icon("info")}<div>The analysis engine is starting (${esc(engine.text)}${progressNote()}). The first visit downloads about 25 MB; later visits load from the browser's cache. Files you add now are scanned as soon as it is ready.</div></div>`;
  }
  return "";
}

// ---- Report viewer (shared by scan detail and reports) ------------------------------

async function reportHtml(scan) {
  const key = `html:${scan.id}`;
  state.busy[key] = true;
  changed();
  try {
    return (await call("html", { report: scan.report })).html;
  } finally {
    delete state.busy[key];
    changed();
  }
}

export async function viewReport(scan) {
  try {
    const html = await reportHtml(scan);
    $("#report-title").textContent = `Report: ${scan.name}`;
    $("#report-frame").srcdoc = html;
    $("#report-dialog").showModal();
  } catch (err) {
    toast(`Could not build the report: ${err.message}`, "error");
  }
}

const baseName = (scan) => scan.name.split(" + ")[0].replace(/\.[^.]+$/, "").replace(/[^\w-]+/g, "_");

export async function exportScan(scan, format) {
  if (format === "html") {
    try {
      download(`${baseName(scan)}-datasentry-report.html`, await reportHtml(scan), "text/html");
    } catch (err) {
      toast(`Could not build the report: ${err.message}`, "error");
    }
  } else if (format === "json") {
    download(`${baseName(scan)}-datasentry-report.json`, scan.report, "application/json");
  } else if (format === "csv") {
    download(`${baseName(scan)}-findings.csv`, csv(findingRows(scan.issues.map((issue) => ({ scan, issue })))), "text/csv");
  }
}

function findingRows(list) {
  return [
    ["dataset", "scanned_at", "sample", "severity", "confidence", "category", "status", "code", "title", "columns", "split", "affected_rows", "description", "remediation"],
    ...list.map(({ scan, issue: i }) => [
      scan.name, scan.createdAt, scan.sample ? "yes" : "no", i.severity, i.confidence, i.category, i.status, i.code,
      i.title, i.columns.join(" "), i.split ?? "", i.rows ?? "", i.description, i.suggestion,
    ]),
  ];
}

// ---- Overview -------------------------------------------------------------------------

function overview() {
  if (!state.loaded) return header("Overview") + loading();
  const scans = completedScans();
  const actions = `<a class="btn" href="#/files#samples">${icon("flask")}Load sample data</a><a class="btn btn-primary" href="#/files">${icon("upload")}Add files</a>`;
  if (!scans.length) {
    return header("Overview", "Inspect datasets for sensitive data, leakage and quality problems.", actions) + engineNotReady() +
      card("", empty("No scans yet",
        "Add a CSV, Excel, JSON or Parquet file to scan it. Files are read in this browser and never uploaded. To see what DataSentry finds first, load one of the sample datasets.",
        `<a class="btn btn-primary" href="#/files">${icon("upload")}Add files</a><a class="btn" href="#/files#samples">Load sample data</a>`));
  }
  const findings = scans.flatMap((s) => openIssues(s).map((issue) => ({ scan: s, issue })));
  const c = counts(findings.map((f) => f.issue));
  const exposed = scans.filter((s) => sensitiveOpen(s).length);
  const sensitive = findings.filter((f) => SENSITIVE.has(f.issue.category)).length;
  const avg = scans.reduce((n, s) => n + s.summary.score, 0) / scans.length;
  const failed = visibleScans().filter((s) => s.status === "failed").length;

  const byCat = Object.keys(CATEGORY)
    .map((k) => ({ label: CATEGORY[k], value: findings.filter((f) => f.issue.category === k).length, href: `#/findings?category=${k}&status=open` }))
    .filter((r) => r.value);
  const risks = Object.keys(RISK).map((r) => ({ label: RISK[r].label, value: scans.filter((s) => riskOf(s) === r).length, cls: `risk-${r}`, href: "#/risk" }));
  const critical = findings.filter((f) => f.issue.severity === "critical").slice(0, 6);

  return header("Overview", "Open findings and risk across the datasets scanned on this device.", actions) + engineNotReady() +
    `<div class="kpis">
      ${kpi("Datasets scanned", num(scans.length), failed ? `${failed} failed` : "All completed", "#/scans")}
      ${kpi("Open findings", num(findings.length), `${c.critical} critical · ${c.warning} warning · ${c.info} info`, "#/findings?status=open")}
      ${kpi("Sensitive data exposure", num(exposed.length), `${sensitive} open finding${sensitive === 1 ? "" : "s"} on personal data or credentials`, "#/findings?category=sensitive&status=open")}
      ${kpi("Average quality score", `${avg.toFixed(1)}`, "Out of 100", "#/scans")}
    </div>
    <div class="grid-2">
      ${card("Open findings by category", bars(byCat))}
      ${card("Risk distribution", bars(risks) + `<p class="hint">Rated by the most severe open finding. <a href="#/risk">How risk is assessed</a></p>`)}
    </div>
    <div class="grid-2-1">
      ${card("Recent scans", recentTable(scans.slice(0, 6)), { flush: true, actions: `<a class="link" href="#/scans">View all</a>` })}
      ${card("Critical findings", critical.length ? `<ul class="list">${critical.map(({ scan, issue }) => `<li><a href="${findingHref(scan, issue)}"><span class="list-title">${rich(issue.title)}</span><span class="list-sub">${esc(scan.name)} · ${catLabel(issue.category)}</span></a></li>`).join("")}</ul>` : `<p class="muted pad">No open critical findings.</p>`, { flush: true })}
    </div>`;
}

function recentTable(scans) {
  return `<table class="table"><thead><tr><th scope="col">Dataset</th><th scope="col">Risk</th><th scope="col" class="num">Score</th><th scope="col">Open findings</th><th scope="col">Scanned</th></tr></thead><tbody>
    ${scans.map((s) => `<tr data-href="#/scans/${s.id}"><td><a href="#/scans/${s.id}">${esc(s.name)}</a>${sampleNote(s)}</td><td>${riskBadge(riskOf(s))}</td><td class="num">${scoreCell(s.summary.score)}</td><td>${countCells(openIssues(s))}</td><td class="muted" title="${date(s.createdAt)}">${ago(s.createdAt)}</td></tr>`).join("")}
  </tbody></table>`;
}

// ---- Files ----------------------------------------------------------------------------

const FILE_STATUS = {
  waiting: ["Waiting", "neutral"], reading: ["Reading", "info"], ready: ["Ready to scan", "neutral"],
  queued: ["Queued", "neutral"], scanning: ["Scanning", "info"], scanned: ["Scanned", "ok"],
  failed: ["Failed", "error"], rejected: ["Rejected", "error"], cancelled: ["Cancelled", "neutral"],
};

function files() {
  const max = state.settings.maxFileMB;
  const selected = state.files.filter((f) => state.selection.has(f.id));
  const readySel = selected.filter((f) => ["ready", "scanned", "failed"].includes(f.status) && f.path);
  const bulk = selected.length ? `<div class="bulk"><span>${selected.length} selected</span>
      <button class="btn btn-sm" data-act="scan-selected" ${readySel.length ? "" : "disabled"}>${icon("play")}Scan separately</button>
      <button class="btn btn-sm" data-act="scan-pair" ${readySel.length === 2 && selected.length === 2 ? "" : "disabled"} title="Select exactly two files: the first as training data, the second as test data">Scan as train/test pair</button>
      <button class="btn btn-sm btn-ghost" data-act="remove-selected">${icon("trash")}Remove</button></div>` : "";

  const rows = state.files.map((f) => {
    const [label, tone] = FILE_STATUS[f.status];
    const progress = f.status === "reading"
      ? `<span class="progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(f.progress * 100)}" aria-label="Reading ${esc(f.name)}"><span style="width:${f.progress * 100}%"></span></span>`
      : f.status === "scanning" ? `<span class="progress indeterminate" aria-hidden="true"><span></span></span>` : "";
    const result = f.scanId && findScan(f.scanId) ? `<a href="#/scans/${f.scanId}">${riskBadge(riskOf(findScan(f.scanId)))}</a>` : "";
    const acts = [];
    if (["reading", "queued"].includes(f.status)) acts.push(`<button class="icon-btn" data-act="cancel" data-id="${f.id}" aria-label="Cancel ${esc(f.name)}" title="Cancel">${icon("x")}</button>`);
    if (f.status === "ready") acts.push(`<button class="icon-btn" data-act="scan" data-id="${f.id}" aria-label="Scan ${esc(f.name)}" title="Scan">${icon("play")}</button>`);
    if (["failed", "cancelled"].includes(f.status)) acts.push(`<button class="icon-btn" data-act="retry" data-id="${f.id}" aria-label="Retry ${esc(f.name)}" title="Retry">${icon("retry")}</button>`);
    if (!["reading"].includes(f.status)) acts.push(`<button class="icon-btn" data-act="remove" data-id="${f.id}" aria-label="Remove ${esc(f.name)}" title="Remove">${icon("trash")}</button>`);
    return `<tr>
      <td class="check-cell"><input type="checkbox" data-select="${f.id}" aria-label="Select ${esc(f.name)}" ${state.selection.has(f.id) ? "checked" : ""}></td>
      <td><span class="file-name">${icon("files")}${esc(f.name)}</span></td>
      <td class="muted">${esc(f.type)}</td>
      <td class="num muted">${bytes(f.size)}</td>
      <td><div class="status-cell"><span class="pill pill-${tone}">${label}</span>${progress}</div>${f.error ? `<div class="error-text">${esc(f.error)}</div>` : ""}</td>
      <td>${result}</td>
      <td class="actions-cell">${acts.join("")}</td>
    </tr>`;
  }).join("");

  const sampleRows = engine.samples.length
    ? `<table class="table"><tbody>${engine.samples.map((s) => `<tr><td><b>${esc(s.name)}</b> ${sampleBadge()}<div class="muted small">${esc(s.description)}</div></td><td class="actions-cell"><button class="btn btn-sm" data-act="sample" data-id="${s.id}" ${state.busy[`sample:${s.id}`] ? "disabled" : ""}>${state.busy[`sample:${s.id}`] ? `<span class="spinner"></span>Scanning` : "Load and scan"}</button></td></tr>`).join("")}</tbody></table>`
    : `<p class="muted pad">${engine.status === "failed" ? "Unavailable because the analysis engine did not start." : `<span class="spinner"></span> Available when the analysis engine is ready.`}</p>`;

  return header("Files", "Add datasets to scan. Files are read in this browser and never uploaded.") + engineNotReady() +
    card("Add files", `
      <label class="drop" id="drop" tabindex="0" aria-describedby="drop-help">
        <input type="file" id="file-input" multiple accept="${ACCEPTED.join(",")}" hidden>
        ${icon("upload", 20)}
        <span><b>Drag and drop files here</b> or <span class="link">browse</span></span>
        <span class="muted small" id="drop-help">${ACCEPTED.map((e) => e.slice(1).toUpperCase()).join(", ")} · up to ${sizeLimit(max)} per file · multiple files allowed</span>
      </label>
      <div class="row-between">
        <label class="checkbox"><input type="checkbox" data-setting="autoScan" ${state.settings.autoScan ? "checked" : ""}> Scan files automatically after adding</label>
        <span class="muted small">${icon("lock", 14)} Files stay in this browser tab's memory and are removed when you close it.</span>
      </div>`) +
    card(`Session files <span class="count-chip">${state.files.length}</span>`,
      (bulk || "") + (state.files.length
        ? `<table class="table"><thead><tr><th class="check-cell"><input type="checkbox" data-select="all" aria-label="Select all files" ${state.files.length && selected.length === state.files.length ? "checked" : ""}></th><th scope="col">Name</th><th scope="col">Type</th><th scope="col" class="num">Size</th><th scope="col">Status</th><th scope="col">Result</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead><tbody>${rows}</tbody></table>`
        : `<p class="muted pad">No files added in this session.</p>`),
      { flush: true, actions: state.files.length ? `<button class="btn btn-sm btn-ghost" data-act="clear-files">Remove all</button>` : "" }) +
    card("Sample datasets", sampleRows, { id: "samples", flush: true, actions: `<span class="muted small">Generated data, labelled Sample wherever it appears</span>` });
}

function bindFiles(root) {
  const input = $("#file-input", root);
  const drop = $("#drop", root);
  input.onchange = () => { addFiles([...input.files]); input.value = ""; };
  drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); addFiles([...e.dataTransfer.files]); });

  const byId = (id) => state.files.find((f) => f.id === Number(id));
  root.onclick = async (e) => {
    const btn = e.target.closest("[data-act]");
    if (!btn) return;
    const f = byId(btn.dataset.id);
    const act = btn.dataset.act;
    if (act === "cancel") cancelFile(f);
    else if (act === "retry") retryFile(f);
    else if (act === "scan") scanFiles([f]);
    else if (act === "remove") removeFile(f);
    else if (act === "sample") {
      const scan = await loadSample(btn.dataset.id);
      if (scan) location.hash = `#/scans/${scan.id}`;
    } else if (act === "scan-selected") {
      state.files.filter((x) => state.selection.has(x.id) && x.path).forEach((x) => scanFiles([x]));
      state.selection.clear();
    } else if (act === "scan-pair") {
      const pair = state.files.filter((x) => state.selection.has(x.id)).sort((a, b) => a.id - b.id);
      scanFiles(pair);
      state.selection.clear();
    } else if (act === "remove-selected") {
      state.files.filter((x) => state.selection.has(x.id)).forEach(removeFile);
    } else if (act === "clear-files") {
      if (await confirmDialog({ title: "Remove all session files?", body: "The files are removed from this tab's memory. Scan results are kept.", confirm: "Remove files" })) clearFiles();
    }
  };
  root.onchange = (e) => {
    const sel = e.target.dataset.select;
    if (sel === "all") {
      state.selection = e.target.checked ? new Set(state.files.map((f) => f.id)) : new Set();
      changed();
    } else if (sel) {
      e.target.checked ? state.selection.add(Number(sel)) : state.selection.delete(Number(sel));
      changed();
    } else if (e.target.dataset.setting) {
      updateSettings({ [e.target.dataset.setting]: e.target.checked });
    }
  };
  if (location.hash.endsWith("#samples")) $("#samples", root)?.scrollIntoView({ block: "start" });
}

// ---- Scans (history) ------------------------------------------------------------------

const scanFilter = { q: "", risk: "", status: "" };

function scansView() {
  if (!state.loaded) return header("Scans") + loading();
  const retention = { "-1": "this session only", 0: "until you delete them", 7: "7 days", 30: "30 days" }[state.settings.retentionDays];
  let list = visibleScans();
  const q = scanFilter.q.toLowerCase();
  if (q) list = list.filter((s) => s.name.toLowerCase().includes(q));
  if (scanFilter.status) list = list.filter((s) => s.status === scanFilter.status);
  if (scanFilter.risk) list = list.filter((s) => s.status === "completed" && riskOf(s) === scanFilter.risk);

  const rows = list.map((s) => s.status === "completed"
    ? `<tr data-href="#/scans/${s.id}"><td><a href="#/scans/${s.id}">${esc(s.name)}</a>${sampleNote(s)}</td><td class="muted">${date(s.createdAt)}</td><td class="muted num">${shape(s)}</td><td class="num">${scoreCell(s.summary.score)}</td><td>${riskBadge(riskOf(s))}</td><td>${countCells(openIssues(s))}</td><td><span class="pill pill-ok">Completed</span></td><td class="actions-cell"><button class="icon-btn" data-act="delete" data-id="${s.id}" aria-label="Delete scan of ${esc(s.name)}" title="Delete">${icon("trash")}</button></td></tr>`
    : `<tr><td>${esc(s.name)}${sampleNote(s)}</td><td class="muted">${date(s.createdAt)}</td><td class="muted num">—</td><td class="num">—</td><td>—</td><td>—</td><td><span class="pill pill-error" title="${esc(s.error)}">Failed</span><div class="error-text">${esc(s.error)}</div></td><td class="actions-cell"><button class="icon-btn" data-act="delete" data-id="${s.id}" aria-label="Delete failed scan of ${esc(s.name)}" title="Delete">${icon("trash")}</button></td></tr>`).join("");

  const toolbar = `<div class="toolbar">
    <label class="search">${icon("search", 14)}<input type="search" id="scan-q" placeholder="Search datasets" value="${esc(scanFilter.q)}" aria-label="Search datasets"></label>
    <select id="scan-risk" aria-label="Filter by risk"><option value="">All risk levels</option>${Object.entries(RISK).map(([k, v]) => `<option value="${k}" ${scanFilter.risk === k ? "selected" : ""}>${v.label} risk</option>`).join("")}</select>
    <select id="scan-status" aria-label="Filter by status"><option value="">All statuses</option><option value="completed" ${scanFilter.status === "completed" ? "selected" : ""}>Completed</option><option value="failed" ${scanFilter.status === "failed" ? "selected" : ""}>Failed</option></select>
    <span class="muted small push">${list.length} of ${visibleScans().length}</span></div>`;

  return header("Scans", `Scan history on this device. Results are kept ${retention}; <a href="#/settings">change</a>.`, `<a class="btn btn-primary" href="#/files">${icon("upload")}New scan</a>`) +
    card("", toolbar + (visibleScans().length
      ? (list.length ? `<table class="table"><thead><tr><th scope="col">Dataset</th><th scope="col">Scanned</th><th scope="col" class="num">Rows × columns</th><th scope="col" class="num">Score</th><th scope="col">Risk</th><th scope="col">Open findings</th><th scope="col">Status</th><th><span class="sr-only">Actions</span></th></tr></thead><tbody>${rows}</tbody></table>` : `<p class="muted pad">No scans match these filters.</p>`)
      : empty("No scans yet", "Scans you run appear here.", `<a class="btn btn-primary" href="#/files">Add files</a>`)), { flush: true });
}

function bindScans(root) {
  const set = (k) => (e) => { scanFilter[k] = e.target.value; changed(); };
  $("#scan-q", root)?.addEventListener("input", set("q"));
  $("#scan-risk", root)?.addEventListener("change", set("risk"));
  $("#scan-status", root)?.addEventListener("change", set("status"));
  root.onclick = async (e) => {
    const btn = e.target.closest("[data-act=delete]");
    if (!btn) return;
    e.stopPropagation();
    const scan = findScan(btn.dataset.id);
    if (await confirmDialog({ title: "Delete this scan?", body: `The results for ${scan.name} are removed from this device. This cannot be undone.` })) {
      await deleteScan(scan);
      toast("Scan deleted");
    }
  };
}

// ---- Scan detail ----------------------------------------------------------------------

const detailFilter = { severity: "", status: "open" };

function scanDetail([id]) {
  if (!state.loaded) return loading();
  const scan = findScan(id);
  const crumbs = [["Scans", "#/scans"], [scan?.name ?? "Not found"]];
  if (!scan) {
    return header("Scan not found", "", "", crumbs) + card("", empty("This scan is not available", "It may have been deleted, or removed by your retention setting.", `<a class="btn" href="#/scans">Back to scans</a>`));
  }
  if (scan.status === "failed") {
    return header(esc(scan.name), `Failed ${date(scan.createdAt)}`, `<button class="btn btn-danger-ghost" data-act="delete">${icon("trash")}Delete</button>`, crumbs) +
      `<div class="notice notice-error">${icon("findings")}<div><b>The scan failed.</b> ${esc(scan.error)}</div></div>`;
  }
  const s = scan.summary;
  const paths = state.paths[scan.id];
  const canFix = paths && paths.length === 1 && !isZip(scan) && (s.kind ?? "tabular") === "tabular";
  const risk = riskOf(scan);
  const open = openIssues(scan);
  const c = counts(open);
  const fix = state.fixes[scan.id];
  const busyHtml = state.busy[`html:${scan.id}`];

  let issues = scan.issues;
  if (detailFilter.severity) issues = issues.filter((i) => i.severity === detailFilter.severity);
  if (detailFilter.status) issues = issues.filter((i) => i.status === detailFilter.status);
  issues = [...issues].sort((a, b) => SEVERITY[a.severity].rank - SEVERITY[b.severity].rank);

  const actions = `
    <button class="btn" data-act="report" ${busyHtml ? "disabled" : ""}>${busyHtml ? `<span class="spinner"></span>` : icon("reports")}View report</button>
    <div class="btn-group" role="group" aria-label="Export">
      <button class="btn" data-act="export" data-format="html">${icon("download")}HTML</button>
      <button class="btn" data-act="export" data-format="json">JSON</button>
      <button class="btn" data-act="export" data-format="csv">CSV</button>
    </div>
    ${canFix ? `<button class="btn btn-primary" data-act="fix" ${state.busy[`fix:${scan.id}`] ? "disabled" : ""}>${state.busy[`fix:${scan.id}`] ? `<span class="spinner"></span>Fixing` : `${icon("wand")}Fix safe issues`}</button>` : ""}
    <button class="icon-btn" data-act="delete" aria-label="Delete scan" title="Delete scan">${icon("trash")}</button>`;

  const issueRows = issues.map((i) => `<tr data-href="${findingHref(scan, i)}"><td>${sevBadge(i.severity)}</td><td><a href="${findingHref(scan, i)}">${rich(i.title)}</a>${i.split ? ` <span class="muted small">· ${esc(i.split)}</span>` : ""}</td><td class="muted">${catLabel(i.category)}</td><td>${confBadge(i.confidence)}</td><td>${statusBadge(i.status)}</td></tr>`).join("");

  const fixPanel = fix ? card("Safe fixes", fix.result.actions.length ? `
      <p class="fix-score">Quality score ${fix.result.before} → <b>${fix.result.after}</b> after ${fix.result.actions.length} fix${fix.result.actions.length > 1 ? "es" : ""}</p>
      <ul class="checklist">${fix.result.actions.map((a) => `<li>${icon("check", 14)}${rich(a.title)}${a.confidence === "suspected" ? ` ${confBadge("suspected")}` : ""}</li>`).join("")}</ul>
      ${fix.result.needs_review.length ? `<p class="muted small"><b>Not changed automatically</b>, because each needs a decision: ${fix.result.needs_review.map(esc).join("; ")}.</p>` : ""}
      <div class="btn-row"><button class="btn btn-primary" data-act="dl-clean">${icon("download")}${esc(fix.result.file_name)}</button><button class="btn" data-act="dl-script">${icon("download")}${esc(fix.result.script_name)}</button></div>
      <p class="hint">The script repeats every change with pandas so it can be reviewed and run again on new data.</p>`
    : `<p class="muted">No issue in this dataset can be fixed safely without a decision. Each finding explains how to fix it.</p>`) : "";

  const catScores = Object.entries(s.category_scores || {})
    .map(([k, v]) => ({ label: catLabel(k), value: v, cls: `score-${scoreClass(v)}` }));

  const targetCtl = !s.columns.length ? "" : paths
    ? `<div class="field"><label for="target">Label column</label><div class="inline"><select id="target"><option value="">None</option>${s.columns.map((col) => `<option ${col === s.target ? "selected" : ""}>${esc(col)}</option>`).join("")}</select><button class="btn btn-sm" data-act="rescan" ${state.busy[`rescan:${scan.id}`] ? "disabled" : ""}>Rescan</button></div><p class="hint">${s.target_inferred ? "Detected from the column name." : ""} Enables label-error and leakage checks.</p></div>`
    : `<dt>Label column</dt><dd>${esc(s.target ?? "None")}</dd>`;

  return header(`${esc(scan.name)}${sampleNote(scan)}`, `Scanned ${date(scan.createdAt)} · ${shape(scan)} · ${s.duration}s · DataSentry ${esc(s.version)}`, actions, crumbs) +
    `<div class="kpis">
      ${kpi("Quality score", `<span class="score-${scoreClass(s.score)}">${s.score}</span>`, `Grade ${esc(s.grade)}`)}
      ${kpi("Risk", riskBadge(risk), esc(riskReason(scan)))}
      ${kpi("Open findings", num(open.length), `${c.critical} critical · ${c.warning} warning · ${c.info} info`)}
      ${kpi("Sensitive data", num(sensitiveOpen(scan).length), "Open findings on personal data or credentials")}
    </div>` + fixPanel +
    `<div class="grid-2-1">
      ${card("Findings", `<div class="toolbar">
          <select id="d-sev" aria-label="Filter by severity"><option value="">All severities</option>${Object.entries(SEVERITY).map(([k, v]) => `<option value="${k}" ${detailFilter.severity === k ? "selected" : ""}>${v.label}</option>`).join("")}</select>
          <select id="d-status" aria-label="Filter by status"><option value="">All statuses</option>${Object.entries(STATUS).map(([k, v]) => `<option value="${k}" ${detailFilter.status === k ? "selected" : ""}>${v}</option>`).join("")}</select>
          <span class="muted small push">${issues.length} of ${scan.issues.length}</span></div>` +
        (issues.length ? `<table class="table"><thead><tr><th scope="col">Severity</th><th scope="col">Finding</th><th scope="col">Category</th><th scope="col">Confidence</th><th scope="col">Status</th></tr></thead><tbody>${issueRows}</tbody></table>` : `<p class="muted pad">${scan.issues.length ? "No findings match these filters." : "No findings. This dataset passed every check."}</p>`), { flush: true })}
      <div class="stack">
        ${card("Category scores", bars(catScores, { max: 100 }))}
        ${card("Dataset", `<dl class="dl">
          <dt>Files</dt><dd>${scan.files.map((f) => `${esc(f.name)}${f.size ? ` <span class="muted">(${bytes(f.size)})</span>` : ""}`).join("<br>")}</dd>
          ${s.files ? `<dt>Contents</dt><dd>${fileTypes(s.files)}</dd>` : ""}
          ${s.splits.map((p) => `<dt>${s.splits.length > 1 ? esc(p.name) : "Size"}</dt><dd>${num(p.rows)} rows × ${p.columns} columns</dd>`).join("")}
          ${paths ? "" : targetCtl}
        </dl>${paths ? targetCtl : `<p class="hint">${isZip(scan) ? "Rescans" : "Fixes and rescans"} need the original file. Add it again on the Files page.</p>`}
        ${s.notes.length ? `<ul class="notes">${s.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : ""}`)}
      </div>
    </div>`;
}

function bindScanDetail(root, [id]) {
  const scan = findScan(id);
  if (!scan) return;
  $("#d-sev", root)?.addEventListener("change", (e) => { detailFilter.severity = e.target.value; changed(); });
  $("#d-status", root)?.addEventListener("change", (e) => { detailFilter.status = e.target.value; changed(); });
  root.onclick = async (e) => {
    const btn = e.target.closest("[data-act]");
    if (!btn) return;
    const act = btn.dataset.act;
    if (act === "report") viewReport(scan);
    else if (act === "export") exportScan(scan, btn.dataset.format);
    else if (act === "fix") fixScan(scan);
    else if (act === "dl-clean") download(state.fixes[scan.id].result.file_name, new Blob([state.fixes[scan.id].bytes]));
    else if (act === "dl-script") download(state.fixes[scan.id].result.script_name, state.fixes[scan.id].result.script, "text/x-python");
    else if (act === "rescan") {
      const next = await rescan(scan, $("#target", root).value);
      if (next) location.hash = `#/scans/${next.id}`;
    } else if (act === "delete") {
      if (await confirmDialog({ title: "Delete this scan?", body: `The results for ${scan.name} are removed from this device. This cannot be undone.` })) {
        await deleteScan(scan);
        toast("Scan deleted");
        location.hash = "#/scans";
      }
    }
  };
}

// ---- Findings -------------------------------------------------------------------------

const ff = { q: "", severity: "", category: "", confidence: "", status: "open", scan: "" };

function filteredFindings() {
  const q = ff.q.toLowerCase();
  return allFindings().filter(({ scan, issue: i }) =>
    (!ff.severity || i.severity === ff.severity) &&
    (!ff.category || (ff.category === "sensitive" ? SENSITIVE.has(i.category) : i.category === ff.category)) &&
    (!ff.confidence || i.confidence === ff.confidence) &&
    (!ff.status || i.status === ff.status) &&
    (!ff.scan || scan.id === ff.scan) &&
    (!q || `${i.title} ${i.description} ${i.columns.join(" ")} ${scan.name} ${i.code}`.toLowerCase().includes(q)),
  ).sort((a, b) => SEVERITY[a.issue.severity].rank - SEVERITY[b.issue.severity].rank || b.scan.createdAt.localeCompare(a.scan.createdAt));
}

const findingSel = new Set();
const fkey = (scan, issue) => `${scan.id}:${issue.id}`;

function findings(_, query) {
  if (!state.loaded) return header("Findings") + loading();
  if (query) {
    Object.assign(ff, { q: "", severity: "", category: "", confidence: "", status: "", scan: "" }, Object.fromEntries(query));
    history.replaceState(null, "", "#/findings");
  }
  const list = filteredFindings();
  const opt = (key, entries, all) => `<select data-f="${key}" aria-label="${all}"><option value="">${all}</option>${entries.map(([k, v]) => `<option value="${k}" ${ff[key] === k ? "selected" : ""}>${v}</option>`).join("")}</select>`;
  const toolbar = `<div class="toolbar wrap">
    <label class="search">${icon("search", 14)}<input type="search" data-f="q" placeholder="Search findings, columns, codes" value="${esc(ff.q)}" aria-label="Search findings"></label>
    ${opt("severity", Object.entries(SEVERITY).map(([k, v]) => [k, v.label]), "All severities")}
    ${opt("category", [["sensitive", "Sensitive data"], ...Object.entries(CATEGORY)], "All categories")}
    ${opt("confidence", [["confirmed", "Confirmed"], ["suspected", "Suspected"]], "Any confidence")}
    ${opt("status", Object.entries(STATUS), "All statuses")}
    ${opt("scan", completedScans().map((s) => [s.id, s.name + (s.sample ? " (sample)" : "")]), "All datasets")}
    <button class="btn btn-sm btn-ghost" data-act="reset">Reset</button>
    <span class="muted small push">${list.length} finding${list.length === 1 ? "" : "s"}</span>
  </div>`;
  const keys = list.map(({ scan, issue }) => fkey(scan, issue));
  [...findingSel].forEach((k) => { if (!keys.includes(k)) findingSel.delete(k); });
  const bulk = findingSel.size ? `<div class="bulk"><span>${findingSel.size} selected</span><span class="muted">Mark as</span>${Object.entries(STATUS).map(([k, v]) => `<button class="btn btn-sm" data-act="status" data-status="${k}">${v}</button>`).join("")}</div>` : "";
  const rows = list.map(({ scan, issue: i }) => {
    const k = fkey(scan, i);
    return `<tr data-href="${findingHref(scan, i)}">
      <td class="check-cell"><input type="checkbox" data-sel="${k}" ${findingSel.has(k) ? "checked" : ""} aria-label="Select finding"></td>
      <td>${sevBadge(i.severity)}</td>
      <td><a href="${findingHref(scan, i)}">${rich(i.title)}</a><div class="muted small">${esc(scan.name)}${scan.sample ? " · sample" : ""}</div></td>
      <td class="muted">${catLabel(i.category)}</td>
      <td>${confBadge(i.confidence)}</td>
      <td class="muted small truncate" title="${esc(i.columns.join(", "))}">${esc(i.columns.join(", ") || "—")}</td>
      <td class="num muted">${i.rows == null ? "—" : num(i.rows)}</td>
      <td>${statusBadge(i.status)}</td></tr>`;
  }).join("");
  return header("Findings", "Every finding across your scans. Sensitive values are masked.", `<button class="btn" data-act="export" ${list.length ? "" : "disabled"}>${icon("download")}Export CSV</button>`) +
    card("", toolbar + bulk + (completedScans().length
      ? (list.length ? `<table class="table"><thead><tr><th class="check-cell"><input type="checkbox" data-sel="all" aria-label="Select all findings" ${list.length && findingSel.size === list.length ? "checked" : ""}></th><th scope="col">Severity</th><th scope="col">Finding</th><th scope="col">Category</th><th scope="col">Confidence</th><th scope="col">Location</th><th scope="col" class="num">Rows</th><th scope="col">Status</th></tr></thead><tbody>${rows}</tbody></table>` : `<p class="muted pad">No findings match these filters.</p>`)
      : empty("No findings yet", "Scan a dataset to see its findings here.", `<a class="btn btn-primary" href="#/files">Add files</a>`)), { flush: true });
}

function bindFindings(root) {
  root.oninput = (e) => { if (e.target.dataset.f === "q") { ff.q = e.target.value; changed(); } };
  root.onchange = async (e) => {
    const t = e.target;
    if (t.dataset.f && t.dataset.f !== "q") { ff[t.dataset.f] = t.value; changed(); return; }
    if (t.dataset.sel === "all") {
      filteredFindings().forEach(({ scan, issue }) => (t.checked ? findingSel.add(fkey(scan, issue)) : findingSel.delete(fkey(scan, issue))));
      changed();
    } else if (t.dataset.sel) {
      t.checked ? findingSel.add(t.dataset.sel) : findingSel.delete(t.dataset.sel);
      changed();
    }
  };
  root.onclick = async (e) => {
    const btn = e.target.closest("[data-act]");
    if (!btn) return;
    if (btn.dataset.act === "reset") { Object.assign(ff, { q: "", severity: "", category: "", confidence: "", status: "", scan: "" }); changed(); }
    if (btn.dataset.act === "export") download(`datasentry-findings-${new Date().toISOString().slice(0, 10)}.csv`, csv(findingRows(filteredFindings())), "text/csv");
    if (btn.dataset.act === "status") {
      const groups = {};
      findingSel.forEach((k) => { const [sid, iid] = k.split(":"); (groups[sid] ||= []).push(Number(iid)); });
      await Promise.all(Object.entries(groups).map(([sid, ids]) => setIssueStatus(findScan(sid), ids, btn.dataset.status)));
      toast(`${findingSel.size} finding${findingSel.size > 1 ? "s" : ""} marked as ${STATUS[btn.dataset.status].toLowerCase()}`);
      findingSel.clear();
      changed();
    }
  };
}

// ---- Finding detail ---------------------------------------------------------------------

function findingDetail([scanId, issueId]) {
  if (!state.loaded) return loading();
  const scan = findScan(scanId);
  const issue = scan?.issues.find((i) => i.id === Number(issueId));
  if (!issue) {
    return header("Finding not found", "", "", [["Findings", "#/findings"]]) + card("", empty("This finding is not available", "The scan it belonged to may have been deleted.", `<a class="btn" href="#/findings">Back to findings</a>`));
  }
  const ordered = [...scan.issues].sort((a, b) => SEVERITY[a.severity].rank - SEVERITY[b.severity].rank);
  const pos = ordered.indexOf(issue);
  const prev = ordered[pos - 1];
  const next = ordered[pos + 1];
  const sensitive = SENSITIVE.has(issue.category);
  const evidence = `
    <dl class="dl">
      <dt>Affected</dt><dd>${issue.rows != null
        ? `${num(issue.rows)} rows${issue.fraction != null ? ` <span class="muted">(${pct(issue.fraction)} of rows)</span>` : ""}`
        : issue.fraction != null ? `${pct(issue.fraction)} of ${esc(issue.unit || "rows")}` : "Not row-specific"}</dd>
      <dt>Columns</dt><dd>${issue.columns.length ? issue.columns.map((c) => `<code>${esc(c)}</code>`).join(" ") : "Whole dataset"}</dd>
      ${issue.split ? `<dt>Split</dt><dd>${esc(issue.split)}</dd>` : ""}
    </dl>
    ${issue.examples.length ? `<p class="label">Examples${sensitive ? " (masked)" : ""}</p><ul class="evidence">${issue.examples.map((x) => `<li><code>${esc(x)}</code></li>`).join("")}</ul>` : ""}
    ${sensitive ? `<p class="hint">${icon("lock", 14)} Sensitive values are masked before they leave the analysis engine. Raw values are never stored or displayed.</p>` : ""}`;
  const remediation = `${issue.suggestion ? `<p>${rich(issue.suggestion)}</p>` : `<p class="muted">No specific remediation for this finding.</p>`}
    ${issue.fix_code ? `<div class="code"><div class="code-head"><span>Python (pandas)</span><button class="btn btn-sm btn-ghost" data-act="copy">${icon("copy", 14)}Copy</button></div><pre><code id="fix-code">${esc(issue.fix_code)}</code></pre></div>` : ""}`;

  return header(rich(issue.title), "", `
      <a class="btn ${prev ? "" : "disabled"}" ${prev ? `href="${findingHref(scan, prev)}"` : 'aria-disabled="true"'}>${icon("back")}Previous</a>
      <a class="btn ${next ? "" : "disabled"}" ${next ? `href="${findingHref(scan, next)}"` : 'aria-disabled="true"'}>Next${icon("chevron")}</a>`,
    [["Findings", "#/findings"], [scan.name, `#/scans/${scan.id}`], [issue.code]]) +
    `<div class="badges">${sevBadge(issue.severity)}${confBadge(issue.confidence)}<span class="badge">${catLabel(issue.category)}</span>${statusBadge(issue.status)}${scan.sample ? sampleBadge() : ""}</div>
    <div class="grid-2-1">
      <div class="stack">
        ${card("Description", `<p>${rich(issue.description)}</p>`)}
        ${card("Evidence and location", evidence)}
        ${issue.why ? card("Why it matters", `<p>${rich(issue.why)}</p>`) : ""}
        ${card("Remediation", remediation)}
      </div>
      <div class="stack">
        ${card("Triage", `<div class="field"><label for="issue-status">Status</label><select id="issue-status">${Object.entries(STATUS).map(([k, v]) => `<option value="${k}" ${issue.status === k ? "selected" : ""}>${v}</option>`).join("")}</select><p class="hint">Accepted-risk and resolved findings no longer count towards the dataset's risk rating.</p></div>`)}
        ${card("Details", `<dl class="dl">
          <dt>Dataset</dt><dd><a href="#/scans/${scan.id}">${esc(scan.name)}</a></dd>
          <dt>Scanned</dt><dd>${date(scan.createdAt)}</dd>
          <dt>Category</dt><dd>${catLabel(issue.category)}</dd>
          <dt>Confidence</dt><dd>${issue.confidence === "confirmed" ? "Confirmed: measured directly from the data." : "Suspected: flagged by a heuristic. Review before acting."}</dd>
          <dt>Detector</dt><dd><code>${esc(issue.detector)}</code></dd>
          <dt>Issue code</dt><dd><code>${esc(issue.code)}</code> · <a href="../detectors/" target="_blank" rel="noopener">reference</a></dd>
        </dl>`)}
      </div>
    </div>`;
}

function bindFindingDetail(root, [scanId, issueId]) {
  const scan = findScan(scanId);
  if (!scan) return;
  $("#issue-status", root)?.addEventListener("change", async (e) => {
    await setIssueStatus(scan, [Number(issueId)], e.target.value);
    toast(`Status changed to ${STATUS[e.target.value].toLowerCase()}`);
  });
  root.onclick = async (e) => {
    if (e.target.closest("[data-act=copy]")) {
      try {
        await navigator.clipboard.writeText($("#fix-code", root).textContent);
        toast("Code copied");
      } catch {
        toast("Copy is not available in this browser. Select the code and copy it manually.", "error");
      }
    }
  };
}

// ---- Risk assessment -----------------------------------------------------------------------

function risk() {
  if (!state.loaded) return header("Risk assessment") + loading();
  const scans = completedScans().sort((a, b) => RISK[riskOf(a)].rank - RISK[riskOf(b)].rank || counts(openIssues(b)).critical - counts(openIssues(a)).critical);
  const by = (r) => scans.filter((s) => riskOf(s) === r).length;
  const rows = scans.map((s) => {
    const open = openIssues(s);
    const c = counts(open);
    return `<tr data-href="#/scans/${s.id}"><td><a href="#/scans/${s.id}">${esc(s.name)}</a>${sampleNote(s)}</td><td>${riskBadge(riskOf(s))}</td><td class="small">${esc(riskReason(s))}</td><td class="num">${c.critical}</td><td class="num">${c.warning}</td><td class="num">${sensitiveOpen(s).length}</td><td class="num">${open.filter((i) => i.category === "leakage").length}</td><td class="num">${scoreCell(s.summary.score)}</td></tr>`;
  }).join("");
  return header("Risk assessment", "Datasets ranked by their most severe open finding.") +
    `<div class="kpis kpis-3">
      ${kpi("High risk", `<span class="risk-text-high">${by("high")}</span>`, "At least one open critical finding")}
      ${kpi("Medium risk", `<span class="risk-text-medium">${by("medium")}</span>`, "Open warnings, no open critical findings")}
      ${kpi("Low risk", `<span class="risk-text-low">${by("low")}</span>`, "Only informational findings, or none")}
    </div>` +
    card("Datasets", scans.length ? `<table class="table"><thead><tr><th scope="col">Dataset</th><th scope="col">Risk</th><th scope="col">Rationale</th><th scope="col" class="num">Critical</th><th scope="col" class="num">Warnings</th><th scope="col" class="num">Sensitive data</th><th scope="col" class="num">Leakage</th><th scope="col" class="num">Score</th></tr></thead><tbody>${rows}</tbody></table>` : empty("Nothing to assess yet", "Scan a dataset to see its risk rating.", `<a class="btn btn-primary" href="#/files">Add files</a>`), { flush: true }) +
    card("How risk is assessed", `<p>Each dataset's risk level comes from its most severe <b>open</b> finding, so the rating is easy to trace:</p>
      <ul class="plain"><li><b>High:</b> at least one open critical finding, such as leaked credentials, payment card numbers, or test rows that also appear in training data.</li>
      <li><b>Medium:</b> open warnings but no open critical findings.</li>
      <li><b>Low:</b> only informational findings, or none.</li></ul>
      <p class="muted">Findings marked as accepted risk or resolved no longer count. The quality score (0 to 100) is separate and covers all findings; see <a href="../scoring/" target="_blank" rel="noopener">scoring</a>.</p>`);
}

// ---- Reports ----------------------------------------------------------------------------

function reports() {
  if (!state.loaded) return header("Reports") + loading();
  const scans = completedScans();
  const rows = scans.map((s) => `<tr><td><a href="#/scans/${s.id}">${esc(s.name)}</a>${sampleNote(s)}</td><td class="muted">${date(s.createdAt)}</td><td class="num">${scoreCell(s.summary.score)}</td><td>${riskBadge(riskOf(s))}</td><td class="num">${s.issues.length}</td><td class="actions-cell">
      <button class="btn btn-sm" data-act="view" data-id="${s.id}" ${state.busy[`html:${s.id}`] ? "disabled" : ""}>View</button>
      <button class="btn btn-sm" data-act="html" data-id="${s.id}">HTML</button>
      <button class="btn btn-sm" data-act="json" data-id="${s.id}">JSON</button>
      <button class="btn btn-sm" data-act="csv" data-id="${s.id}">CSV</button></td></tr>`).join("");
  return header("Reports", "Export results to share or archive. Exports contain masked values only.") +
    card("Summary exports", `<div class="export-row">
        <div><b>All findings</b><p class="muted small">One row per finding across every dataset, with status and remediation.</p></div>
        <button class="btn" data-act="all-findings" ${scans.length ? "" : "disabled"}>${icon("download")}CSV</button></div>
      <div class="export-row">
        <div><b>Dataset summary</b><p class="muted small">One row per dataset with score, risk and open finding counts.</p></div>
        <button class="btn" data-act="summary" ${scans.length ? "" : "disabled"}>${icon("download")}CSV</button></div>`) +
    card("Dataset reports", scans.length ? `<table class="table"><thead><tr><th scope="col">Dataset</th><th scope="col">Scanned</th><th scope="col" class="num">Score</th><th scope="col">Risk</th><th scope="col" class="num">Findings</th><th scope="col">Report</th></tr></thead><tbody>${rows}</tbody></table>`
      : empty("No reports yet", "Each scan produces a full report: an interactive HTML page, a JSON file for automation and a CSV of findings.", `<a class="btn btn-primary" href="#/files">Add files</a>`), { flush: true });
}

function bindReports(root) {
  root.onclick = (e) => {
    const btn = e.target.closest("[data-act]");
    if (!btn) return;
    const act = btn.dataset.act;
    const scan = btn.dataset.id && findScan(btn.dataset.id);
    const today = new Date().toISOString().slice(0, 10);
    if (act === "view") viewReport(scan);
    else if (["html", "json", "csv"].includes(act)) exportScan(scan, act);
    else if (act === "all-findings") download(`datasentry-findings-${today}.csv`, csv(findingRows(allFindings())), "text/csv");
    else if (act === "summary") {
      const rows = [["dataset", "scanned_at", "sample", "rows", "columns", "score", "grade", "risk", "open_critical", "open_warning", "open_info", "sensitive_open"],
        ...completedScans().map((s) => {
          const c = counts(openIssues(s));
          const first = s.summary.splits[0] || {};
          return [s.name, s.createdAt, s.sample ? "yes" : "no", first.rows, first.columns, s.summary.score, s.summary.grade, riskOf(s), c.critical, c.warning, c.info, sensitiveOpen(s).length];
        })];
      download(`datasentry-summary-${today}.csv`, csv(rows), "text/csv");
    }
  };
}

// ---- Settings ---------------------------------------------------------------------------

function settings() {
  const st = state.settings;
  const radio = (name, value, label, hint = "") => `<label class="radio"><input type="radio" name="${name}" value="${value}" ${String(st[name]) === String(value) ? "checked" : ""}><span><b>${label}</b>${hint ? `<span class="muted small">${hint}</span>` : ""}</span></label>`;
  const toggle = (name, label, hint) => `<label class="checkbox"><input type="checkbox" data-setting="${name}" ${st[name] ? "checked" : ""}><span><b>${label}</b><span class="muted small">${hint}</span></span></label>`;
  const stored = state.scans.length;
  return header("Settings", "Preferences and data stored on this device.") +
    `<div class="settings">
    ${card("Appearance", `<div class="segmented" role="radiogroup" aria-label="Theme">${[["system", "System"], ["light", "Light"], ["dark", "Dark"]].map(([v, l]) => `<label><input type="radio" name="theme" value="${v}" ${st.theme === v ? "checked" : ""}><span>${l}</span></label>`).join("")}</div>`)}
    ${card("Data retention", `<p class="muted small">Scan results (findings, scores and redacted reports) are saved in this browser's storage. Raw files are never saved.</p>
      <div class="radios">
        ${radio("retentionDays", -1, "This session only", "Results are discarded when you close the tab.")}
        ${radio("retentionDays", 7, "7 days")}
        ${radio("retentionDays", 30, "30 days")}
        ${radio("retentionDays", 0, "Until I delete them")}
      </div>
      <p class="hint">${icon("database", 14)} ${stored} scan${stored === 1 ? "" : "s"} stored on this device, about ${bytes(storageSize(state.scans))}.</p>`)}
    ${card("Scanning", `
      <div class="field"><label for="max-size">Maximum file size</label><select id="max-size">${[25, 100, 250, 500, 1024].map((n) => `<option value="${n}" ${st.maxFileMB === n ? "selected" : ""}>${sizeLimit(n)}</option>`).join("")}</select>
      <p class="hint">Files are processed in browser memory. For larger files, use the <a href="../cli/" target="_blank" rel="noopener">command-line tool</a>.</p></div>
      ${toggle("autoScan", "Scan files automatically", "Start a scan as soon as a file has been read.")}
      ${toggle("fixSuspected", "Include suspected issues in safe fixes", "Off by default: only confirmed problems are changed automatically.")}
      ${toggle("showSamples", "Show sample data", "Include results from the built-in sample datasets. They are always labelled Sample.")}`)}
    ${card("Access and accounts", `<p>This workspace has no user accounts, sign-in or roles, and that is deliberate: nothing is sent to a server, so there is nothing for anyone else to access. Each browser keeps its own private workspace on its own device.</p>
      <p class="muted">For shared, access-controlled use, run DataSentry inside your own infrastructure with the <a href="../cli/" target="_blank" rel="noopener">command-line tool</a> or <a href="../github-actions/" target="_blank" rel="noopener">GitHub Actions</a>, where your existing access controls apply.</p>`)}
    ${card("Delete data", `<div class="export-row"><div><b>Delete all scan history</b><p class="muted small">Removes every stored scan result and finding status from this device.</p></div><button class="btn btn-danger" data-act="delete-all" ${stored ? "" : "disabled"}>${icon("trash")}Delete all</button></div>
      <div class="export-row"><div><b>Remove session files</b><p class="muted small">Removes ${state.files.length} file${state.files.length === 1 ? "" : "s"} held in this tab's memory.</p></div><button class="btn" data-act="clear-files" ${state.files.length ? "" : "disabled"}>Remove files</button></div>`, { cls: "danger-zone" })}
    ${card("About", `<dl class="dl">
      <dt>DataSentry</dt><dd>${esc(engine.version ?? "loading")}</dd>
      <dt>Engine</dt><dd>Python in the browser (Pyodide ${esc(engine.runtime ?? "loading")})</dd>
      <dt>Licence</dt><dd>MIT, open source</dd>
      <dt>Source</dt><dd><a href="https://github.com/Priyansu0/datasentry" target="_blank" rel="noopener">github.com/Priyansu0/datasentry</a></dd>
      <dt>Privacy</dt><dd><a href="../privacy/" target="_blank" rel="noopener">How DataSentry handles data</a></dd></dl>`)}
    </div>`;
}

function bindSettings(root) {
  root.onchange = async (e) => {
    const t = e.target;
    if (t.name === "theme") updateSettings({ theme: t.value });
    else if (t.name === "retentionDays") {
      const days = Number(t.value);
      updateSettings({ retentionDays: days });
      if (days > 0) state.scans = state.scans.filter((s) => Date.now() - new Date(s.createdAt).getTime() <= days * 86400000);
      try {
        await dbScans.clear();
        if (days !== -1) await Promise.all(state.scans.map((s) => dbScans.put(s)));
        toast(days === -1 ? "Results will be kept for this session only" : "Retention updated");
      } catch (err) {
        toast(`Could not update stored results: ${err.message}`, "error");
      }
      changed();
    } else if (t.id === "max-size") updateSettings({ maxFileMB: Number(t.value) });
    else if (t.dataset.setting) updateSettings({ [t.dataset.setting]: t.checked });
  };
  root.onclick = async (e) => {
    const btn = e.target.closest("[data-act]");
    if (!btn) return;
    if (btn.dataset.act === "delete-all" && await confirmDialog({ title: "Delete all scan history?", body: `All ${state.scans.length} stored scan results and finding statuses are permanently removed from this device.`, confirm: "Delete all" })) {
      await deleteAllScans();
      toast("All scan history deleted");
    }
    if (btn.dataset.act === "clear-files" && await confirmDialog({ title: "Remove all session files?", body: "The files are removed from this tab's memory. Scan results are kept.", confirm: "Remove files" })) {
      clearFiles();
      toast("Session files removed");
    }
  };
}

export const ROUTES = {
  "": { title: "Overview", nav: "overview", render: overview },
  files: { title: "Files", nav: "files", render: files, bind: bindFiles },
  scans: { title: "Scans", nav: "scans", render: scansView, bind: bindScans },
  "scans/:id": { title: "Scan", nav: "scans", render: scanDetail, bind: bindScanDetail },
  findings: { title: "Findings", nav: "findings", render: findings, bind: bindFindings },
  "findings/:scan/:issue": { title: "Finding", nav: "findings", render: findingDetail, bind: bindFindingDetail },
  risk: { title: "Risk assessment", nav: "risk", render: risk },
  reports: { title: "Reports", nav: "reports", render: reports, bind: bindReports },
  settings: { title: "Settings", nav: "settings", render: settings, bind: bindSettings },
};
