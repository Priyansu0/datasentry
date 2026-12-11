// Small, reusable building blocks: escaping, formatting, badges, toasts and dialogs.
import { icon } from "./icons.js";

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

// Finding text marks column names with `backticks`; show them as code.
export const rich = (text) => esc(text).replace(/`([^`]+)`/g, "<code>$1</code>");

export const SEVERITY = {
  critical: { label: "Critical", rank: 0 },
  warning: { label: "Warning", rank: 1 },
  info: { label: "Info", rank: 2 },
};
export const STATUS = {
  open: "Open",
  accepted: "Accepted risk",
  resolved: "Resolved",
};
export const RISK = {
  high: { label: "High", rank: 0 },
  medium: { label: "Medium", rank: 1 },
  low: { label: "Low", rank: 2 },
};
export const CATEGORY = {
  security: "Credentials",
  privacy: "Personal data",
  leakage: "Leakage",
  validity: "Validity",
  completeness: "Completeness",
  uniqueness: "Uniqueness",
  consistency: "Consistency",
  balance: "Balance",
};
export const SENSITIVE = new Set(["privacy", "security"]);

export const sevBadge = (s) => `<span class="badge sev-${esc(s)}"><span class="dot"></span>${SEVERITY[s]?.label ?? esc(s)}</span>`;
export const riskBadge = (r) => `<span class="badge risk-${esc(r)}">${RISK[r]?.label ?? esc(r)} risk</span>`;
export const confBadge = (c) => `<span class="badge conf-${esc(c)}">${c === "confirmed" ? "Confirmed" : "Suspected"}</span>`;
export const statusBadge = (s) => `<span class="badge st-${esc(s)}">${STATUS[s] ?? esc(s)}</span>`;
export const sampleBadge = () => `<span class="badge sample" title="Generated sample data, not a real scan">Sample</span>`;
export const catLabel = (c) => CATEGORY[c] ?? esc(c);

export function bytes(n) {
  if (n == null) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}
export const num = (n) => (n == null ? "—" : Number(n).toLocaleString("en-US"));
export const pct = (f) => (f == null ? "—" : `${(f * 100).toFixed(f < 0.01 ? 2 : 1)}%`);
export function date(iso, withTime = true) {
  const d = new Date(iso);
  const opts = withTime
    ? { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }
    : { year: "numeric", month: "short", day: "numeric" };
  return d.toLocaleString("en-GB", opts);
}
export function ago(iso) {
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}

export function scoreClass(score) {
  return score >= 80 ? "good" : score >= 60 ? "fair" : "poor";
}

export function empty(title, text, actions = "") {
  return `<div class="empty"><div class="empty-icon">${icon("database", 20)}</div><h3>${esc(title)}</h3><p>${text}</p>${actions ? `<div class="empty-actions">${actions}</div>` : ""}</div>`;
}

// ---- Toasts -----------------------------------------------------------------
export function toast(message, kind = "success") {
  const host = $("#toasts");
  const el = document.createElement("div");
  el.className = `toast toast-${kind}`;
  el.setAttribute("role", kind === "error" ? "alert" : "status");
  el.innerHTML = `${icon(kind === "error" ? "findings" : "check")}<span>${esc(message)}</span>`;
  host.append(el);
  setTimeout(() => el.remove(), kind === "error" ? 8000 : 4000);
}

// ---- Confirmation dialog ------------------------------------------------------
export function confirmDialog({ title, body, confirm = "Delete", danger = true }) {
  const dlg = $("#confirm");
  $("#confirm-title").textContent = title;
  $("#confirm-body").textContent = body;
  const ok = $("#confirm-ok");
  ok.textContent = confirm;
  ok.className = danger ? "btn btn-danger" : "btn btn-primary";
  dlg.showModal();
  return new Promise((resolve) => {
    const done = (value) => () => { dlg.close(); cleanup(); resolve(value); };
    const yes = done(true);
    const no = done(false);
    const cancelEv = (e) => { e.preventDefault(); no(); };
    const cleanup = () => {
      ok.removeEventListener("click", yes);
      $("#confirm-cancel").removeEventListener("click", no);
      dlg.removeEventListener("cancel", cancelEv);
    };
    ok.addEventListener("click", yes);
    $("#confirm-cancel").addEventListener("click", no);
    dlg.addEventListener("cancel", cancelEv);
    $("#confirm-cancel").focus();
  });
}

// ---- Downloads ---------------------------------------------------------------
export function download(name, content, type = "application/octet-stream") {
  const blob = content instanceof Blob ? content : new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function csv(rows) {
  const cell = (v) => {
    const s = String(v ?? "");
    // Neutralise spreadsheet formulas and quote when needed.
    const safe = /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
    return /[",\n]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
  };
  return rows.map((r) => r.map(cell).join(",")).join("\n") + "\n";
}
