// Persistence on this device only: scan results in IndexedDB, settings in localStorage.
// Raw files are never stored; scan results are already redacted by the engine.

const DB_NAME = "datasentry";
const STORE = "scans";
const SETTINGS_KEY = "datasentry.settings";

export const DEFAULT_SETTINGS = {
  theme: "system",          // system | light | dark
  retentionDays: 30,        // 0 = keep until deleted, -1 = this session only
  maxFileMB: 1024,
  autoScan: true,
  fixSuspected: false,
  showSamples: true,
  limitV2: true,
};

export function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
    // The limit was 100 MB by default before files were read in place; move that default up to 1 GB.
    if (!saved.limitV2) {
      if (saved.maxFileMB === 100) saved.maxFileMB = 1024;
      saved.limitV2 = true;
    }
    return { ...DEFAULT_SETTINGS, ...saved };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings) {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
}

let dbPromise = null;
function db() {
  if (!dbPromise) {
    dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: "id" });
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  return dbPromise;
}

async function tx(mode, fn) {
  const d = await db();
  return new Promise((resolve, reject) => {
    const t = d.transaction(STORE, mode);
    const result = fn(t.objectStore(STORE));
    t.oncomplete = () => resolve(result?.result ?? result);
    t.onerror = () => reject(t.error);
    t.onabort = () => reject(t.error);
  });
}

// Fields that only make sense in this session (file paths in the engine's memory).
const SESSION_ONLY = ["paths"];

export const scans = {
  all: () => tx("readonly", (s) => s.getAll()),
  put: (scan) => {
    const copy = { ...scan };
    SESSION_ONLY.forEach((k) => delete copy[k]);
    return tx("readwrite", (s) => s.put(copy));
  },
  remove: (id) => tx("readwrite", (s) => s.delete(id)),
  clear: () => tx("readwrite", (s) => s.clear()),
};

// Apply the retention setting: drop results older than the limit.
export async function applyRetention(settings) {
  const all = await scans.all();
  const now = Date.now();
  const expired = all.filter((s) => {
    if (settings.retentionDays === -1) return true;
    if (!settings.retentionDays) return false;
    return now - new Date(s.createdAt).getTime() > settings.retentionDays * 86400000;
  });
  await Promise.all(expired.map((s) => scans.remove(s.id)));
  return all.filter((s) => !expired.includes(s));
}

export function storageSize(list) {
  return list.reduce((n, s) => n + JSON.stringify(s).length, 0);
}
