// Application state and actions. Views read from `state` and call these actions;
// every change calls `changed()`, which re-renders the current screen.
import { call, engine } from "./engine.js";
import { applyRetention, loadSettings, saveSettings, scans as db } from "./store.js";
import { SENSITIVE, toast } from "./ui.js";

export const ACCEPTED = [".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".jsonl", ".parquet", ".zip"];

export const state = {
  settings: loadSettings(),
  scans: [],        // newest first
  files: [],        // files added in this session
  fixes: {},        // scanId -> { result, bytes }
  paths: {},        // scanId -> engine file paths (this session only)
  busy: {},         // keys of actions in progress, e.g. "fix:<id>"
  selection: new Set(),
  loaded: false,
};

const subscribers = new Set();
let scheduled = false;
export function subscribe(fn) { subscribers.add(fn); }
export function changed() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => { scheduled = false; subscribers.forEach((fn) => fn()); });
}

export async function init() {
  try {
    state.scans = (await applyRetention(state.settings)).sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  } catch (err) {
    toast(`Scan history could not be loaded: ${err.message}`, "error");
  }
  state.loaded = true;
  changed();
}

export function updateSettings(patch) {
  Object.assign(state.settings, patch);
  saveSettings(state.settings);
  changed();
}

// ---- Derived data ---------------------------------------------------------------

export const openIssues = (scan) => (scan.issues || []).filter((i) => i.status === "open");

export function riskOf(scan) {
  const open = openIssues(scan);
  if (open.some((i) => i.severity === "critical")) return "high";
  if (open.some((i) => i.severity === "warning")) return "medium";
  return "low";
}

export function riskReason(scan) {
  const open = openIssues(scan);
  const crit = open.filter((i) => i.severity === "critical");
  if (crit.length) return `${crit.length} open critical finding${crit.length > 1 ? "s" : ""}, e.g. ${crit[0].title}`;
  const warn = open.filter((i) => i.severity === "warning");
  if (warn.length) return `${warn.length} open warning${warn.length > 1 ? "s" : ""}, no open critical findings`;
  return open.length ? "Only informational findings are open" : "No open findings";
}

export const sensitiveOpen = (scan) => openIssues(scan).filter((i) => SENSITIVE.has(i.category));

export function visibleScans() {
  return state.scans.filter((s) => state.settings.showSamples || !s.sample);
}

export function completedScans() {
  return visibleScans().filter((s) => s.status === "completed");
}

export function allFindings() {
  return completedScans().flatMap((scan) => scan.issues.map((issue) => ({ scan, issue })));
}

export const findScan = (id) => state.scans.find((s) => s.id === id);

// ---- Scanning -------------------------------------------------------------------

const queue = [];
let running = false;

function persist(scan) {
  if (state.settings.retentionDays === -1) return Promise.resolve();
  return db.put(scan).catch((err) => toast(`Could not save scan result: ${err.message}`, "error"));
}

async function runScan(job) {
  const createdAt = new Date().toISOString();
  const id = crypto.randomUUID();
  const base = { id, createdAt, sample: !!job.sample, files: job.files, name: job.name };
  try {
    const res = await call("inspect", { main: job.paths[0], test: job.paths[1], target: job.target });
    const { issues, ...summary } = res.summary;
    const scan = {
      ...base,
      name: summary.name,
      status: "completed",
      summary,
      issues: issues.map((issue, index) => ({ ...issue, id: index, status: "open" })),
      report: res.report,
      paths: job.paths,
    };
    state.paths[id] = job.paths;
    state.scans.unshift(scan);
    await persist(scan);
    return scan;
  } catch (err) {
    const scan = { ...base, status: "failed", error: err.message, issues: [] };
    state.scans.unshift(scan);
    await persist(scan);
    throw err;
  }
}

async function pump() {
  if (running) return;
  running = true;
  while (queue.length) {
    const job = queue.shift();
    job.onStart?.();
    changed();
    try {
      const scan = await runScan(job);
      job.onDone?.(scan);
    } catch (err) {
      job.onFail?.(err);
    }
    changed();
  }
  running = false;
}

function enqueue(job) {
  queue.push(job);
  pump();
}

export function loadSample(sampleId) {
  const meta = engine.samples.find((s) => s.id === sampleId);
  state.busy[`sample:${sampleId}`] = true;
  changed();
  return new Promise((resolve) => {
    call("sample", { sample: sampleId })
      .then(({ paths }) => enqueue({
        paths, sample: true, name: meta?.name ?? sampleId,
        files: paths.map((p) => ({ name: p.split("/").pop(), size: null })),
        onDone: (scan) => { delete state.busy[`sample:${sampleId}`]; toast(`Sample scanned: ${meta?.name}`); resolve(scan); },
        onFail: (err) => { delete state.busy[`sample:${sampleId}`]; toast(`Sample scan failed: ${err.message}`, "error"); resolve(null); },
      }))
      .catch((err) => { delete state.busy[`sample:${sampleId}`]; toast(err.message, "error"); changed(); resolve(null); });
  });
}

export function rescan(scan, target) {
  const paths = state.paths[scan.id];
  if (!paths) return Promise.resolve(null);
  state.busy[`rescan:${scan.id}`] = true;
  changed();
  return new Promise((resolve) => enqueue({
    paths, target, sample: scan.sample, name: scan.name, files: scan.files,
    onDone: (s) => { delete state.busy[`rescan:${scan.id}`]; toast("Scan completed with the new label column"); resolve(s); },
    onFail: (err) => { delete state.busy[`rescan:${scan.id}`]; toast(err.message, "error"); resolve(null); },
  }));
}

// ---- Files ----------------------------------------------------------------------

let fileSeq = 0;
const ext = (name) => (name.match(/\.[^.]+$/)?.[0] || "").toLowerCase();

function validate(file) {
  const max = state.settings.maxFileMB * 1024 * 1024;
  if (!ACCEPTED.includes(ext(file.name))) {
    return `Unsupported file type "${ext(file.name) || "none"}". Use ${ACCEPTED.join(", ")}.`;
  }
  if (file.size === 0) return "The file is empty.";
  if (file.size > max) return `The file is larger than the ${state.settings.maxFileMB} MB limit set in Settings.`;
  return null;
}

export function addFiles(list) {
  for (const file of list) {
    const error = validate(file);
    const entry = {
      id: ++fileSeq, file, name: file.name, size: file.size, type: ext(file.name).slice(1).toUpperCase(),
      status: error ? "rejected" : "waiting", progress: 0, error, path: null, scanId: null, reader: null,
      addedAt: new Date().toISOString(),
    };
    state.files.unshift(entry);
    if (!error) read(entry);
  }
  changed();
}

function read(entry) {
  entry.status = "reading";
  entry.progress = 0;
  entry.error = null;
  const reader = new FileReader();
  entry.reader = reader;
  reader.onprogress = (e) => {
    if (e.lengthComputable) { entry.progress = e.loaded / e.total; changed(); }
  };
  reader.onabort = () => { entry.status = "cancelled"; entry.reader = null; changed(); };
  reader.onerror = () => {
    entry.status = "failed";
    entry.error = "The browser could not read this file. Check that it is not open or locked by another program.";
    entry.reader = null;
    changed();
  };
  reader.onload = async () => {
    entry.reader = null;
    entry.progress = 1;
    try {
      const { path } = await call("write", { file: { name: entry.name, buffer: reader.result } }, [reader.result]);
      entry.path = path;
      entry.status = "ready";
      if (state.settings.autoScan) scanFiles([entry]);
    } catch (err) {
      entry.status = "failed";
      entry.error = err.message;
    }
    changed();
  };
  reader.readAsArrayBuffer(entry.file);
  changed();
}

// Scan one file, or two files as a train/test pair.
export function scanFiles(entries) {
  const pair = entries.length === 2;
  entries.forEach((e) => { e.status = "queued"; e.error = null; });
  const job = {
    paths: entries.map((e) => e.path),
    name: entries.map((e) => e.name).join(" + "),
    files: entries.map((e) => ({ name: e.name, size: e.size })),
    entries,
    onStart: () => entries.forEach((e) => { e.status = "scanning"; }),
    onDone: (scan) => {
      entries.forEach((e) => { e.status = "scanned"; e.scanId = scan.id; });
      toast(`Scan completed: ${scan.name}`);
    },
    onFail: (err) => {
      entries.forEach((e) => { e.status = "failed"; e.error = err.message; });
      toast(`Scan failed for ${job.name}: ${err.message}`, "error");
    },
  };
  if (pair) job.name = `${entries[0].name} + ${entries[1].name}`;
  enqueue(job);
  changed();
}

export function cancelFile(entry) {
  if (entry.status === "reading" && entry.reader) {
    entry.reader.abort();
    return;
  }
  if (entry.status === "queued") {
    const i = queue.findIndex((j) => j.entries?.includes(entry));
    if (i >= 0) {
      queue[i].entries.forEach((e) => { e.status = "ready"; });
      queue.splice(i, 1);
    }
  }
  changed();
}

export function retryFile(entry) {
  if (entry.path) scanFiles([entry]);
  else read(entry);
}

export function removeFile(entry) {
  if (entry.reader) entry.reader.abort();
  if (entry.status === "queued") cancelFile(entry);
  if (entry.path) call("remove", { path: entry.path }).catch(() => {});
  state.files = state.files.filter((e) => e !== entry);
  state.selection.delete(entry.id);
  changed();
}

// ---- Fixes, triage and deletion --------------------------------------------------

export async function fixScan(scan) {
  const paths = state.paths[scan.id];
  if (!paths || paths.length !== 1) return;
  state.busy[`fix:${scan.id}`] = true;
  changed();
  try {
    state.fixes[scan.id] = await call("fix", {
      main: paths[0], target: scan.summary.target, includeSuspected: state.settings.fixSuspected,
    });
    const n = state.fixes[scan.id].result.actions.length;
    toast(n ? `${n} safe fix${n > 1 ? "es" : ""} applied. Download the cleaned file below.` : "Nothing could be fixed automatically.");
  } catch (err) {
    toast(`Fixing failed: ${err.message}`, "error");
  } finally {
    delete state.busy[`fix:${scan.id}`];
    changed();
  }
}

export async function setIssueStatus(scan, ids, status) {
  for (const issue of scan.issues) if (ids.includes(issue.id)) issue.status = status;
  await persist(scan);
  changed();
}

export async function deleteScan(scan) {
  await db.remove(scan.id).catch(() => {});
  (state.paths[scan.id] || []).forEach((path) => {
    if (!state.files.some((f) => f.path === path)) call("remove", { path }).catch(() => {});
  });
  delete state.paths[scan.id];
  delete state.fixes[scan.id];
  state.scans = state.scans.filter((s) => s !== scan);
  changed();
}

export async function deleteAllScans() {
  await db.clear();
  state.scans = [];
  state.fixes = {};
  changed();
}

export function clearFiles() {
  [...state.files].forEach(removeFile);
}
