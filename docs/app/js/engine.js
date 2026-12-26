// Client for the analysis engine running in worker.js.

const listeners = new Set();
const pending = new Map();
let nextId = 1;

export const engine = {
  status: "loading", // loading | ready | failed
  step: 0,
  text: "Starting the analysis engine",
  version: null,
  runtime: null,
  samples: [],
  error: null,
  slow: false,
  arrow: false, // whether the running engine can read Parquet
  received: 0, // bytes downloaded while starting
  total: 0,
};

const MB = (n) => (n / 1e6).toFixed(1);
// "6.2 of 24.1 MB" while the start-up download is in progress, otherwise "".
export function downloadText() {
  if (!engine.total || engine.status !== "loading" || engine.step > 2) return "";
  return `${MB(Math.min(engine.received, engine.total))} of ${MB(engine.total)} MB`;
}

function emit(kind = "status") {
  listeners.forEach((fn) => fn(engine, kind));
}

function start(withArrow) {
  const w = new Worker(withArrow ? "worker.js?arrow=1" : "worker.js", { type: "module" });
  let resolveBoot, rejectBoot;
  const boot = new Promise((res, rej) => { resolveBoot = res; rejectBoot = rej; });
  boot.catch(() => {});

  w.onmessage = ({ data }) => {
    if (data.type === "progress") {
      Object.assign(engine, { step: data.step, text: data.text });
      emit();
    } else if (data.type === "bytes") {
      engine.received = data.received;
      if (data.total) engine.total = data.total;
      emit("bytes");
    } else if (data.type === "slow") {
      engine.slow = true;
      emit();
    } else if (data.type === "ready") {
      resolveBoot(data);
    } else if (data.type === "fatal") {
      rejectBoot(new Error(data.message));
    } else {
      const job = pending.get(data.id);
      if (!job) return;
      pending.delete(data.id);
      if (data.type === "error") job.reject(new Error(data.message));
      else job.resolve(data.result);
    }
  };
  w.onerror = (ev) => {
    ev.preventDefault();
    rejectBoot(new Error(ev.message || "The analysis engine could not be loaded"));
  };
  return { w, boot };
}

function fail(err) {
  Object.assign(engine, { status: "failed", error: err.message, text: "Engine failed to start" });
  emit();
  pending.forEach(({ reject }) => reject(err));
  pending.clear();
}

function markReady(data) {
  Object.assign(engine, {
    status: "ready", version: data.version, runtime: data.runtime,
    samples: data.samples, arrow: !!data.arrow, slow: false, text: "Ready",
  });
  emit();
}

let { w: worker, boot: booted } = start(false);
booted.then(markReady, fail);
let gate = Promise.resolve(); // calls wait on this while the engine is being replaced

function send(target, action, payload = {}, transfer = []) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    target.postMessage({ id, action, ...payload }, transfer);
  });
}

// pandas only uses pyarrow if it is loaded first, so Parquet support means a
// fresh engine. The files already added in this session are copied across.
function enableArrow() {
  const run = gate.then(async () => {
    if (engine.arrow) return;
    await booted;
    Object.assign(engine, { status: "loading", step: 1, text: "Adding Parquet support" });
    emit();
    const next = start(true);
    try {
      const data = await next.boot;
      const snap = await send(worker, "snapshot");
      await send(next.w, "restore", { files: snap.files, mounts: snap.mounts, counter: snap.counter }, snap.files.map((f) => f.bytes.buffer));
      worker.terminate();
      worker = next.w;
      booted = next.boot;
      markReady(data);
    } catch (err) {
      next.w.terminate();
      Object.assign(engine, { status: "ready", text: "Ready" });
      emit();
      throw new Error(`Parquet support could not be loaded: ${err.message}`);
    }
  });
  gate = run.catch(() => {});
  return run;
}

// The file names in a zip's central directory, read from the end of the file without
// loading or unpacking the rest ([] if it cannot be read).
async function zipNames(file) {
  if (!(file instanceof Blob) || file.size < 22) return [];
  const tailStart = Math.max(0, file.size - 65557);
  const tail = new DataView(await file.slice(tailStart).arrayBuffer());
  for (let i = tail.byteLength - 22; i >= 0; i--) {
    if (tail.getUint32(i, true) !== 0x06054b50) continue;
    const count = tail.getUint16(i + 10, true);
    const size = tail.getUint32(i + 12, true);
    const offset = tail.getUint32(i + 16, true);
    if (offset + size > file.size) return [];
    const dir = await file.slice(offset, offset + size).arrayBuffer();
    const view = new DataView(dir);
    const decoder = new TextDecoder("utf-8");
    const names = [];
    let at = 0;
    for (let n = count; n > 0 && at + 46 <= dir.byteLength; n--) {
      if (view.getUint32(at, true) !== 0x02014b50) break;
      const nameLength = view.getUint16(at + 28, true);
      names.push(decoder.decode(new Uint8Array(dir, at + 46, Math.min(nameLength, dir.byteLength - at - 46))));
      at += 46 + nameLength + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
    }
    return names;
  }
  return [];
}

const ARROW_FILES = /\.(parquet|pq|feather)$/i;
async function needsArrow(payload) {
  const name = payload?.name || payload?.file?.name || "";
  if (ARROW_FILES.test(name)) return true;
  if (!/\.zip$/i.test(name) || !payload?.file) return false;
  try {
    return (await zipNames(payload.file)).some((n) => ARROW_FILES.test(n));
  } catch {
    return false;
  }
}

export function onEngine(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export async function call(action, payload = {}, transfer = []) {
  if (engine.status === "failed") throw new Error(engine.error);
  if (action === "write" && !engine.arrow && await needsArrow(payload.file)) await enableArrow();
  await gate;
  await booted;
  return send(worker, action, payload, transfer);
}
