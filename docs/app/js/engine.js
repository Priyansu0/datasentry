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
};

const worker = new Worker("worker.js" + location.search, { type: "module" });

function emit() {
  listeners.forEach((fn) => fn(engine));
}

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    Object.assign(engine, { step: data.step, text: data.text });
    emit();
  } else if (data.type === "ready") {
    Object.assign(engine, { status: "ready", version: data.version, runtime: data.runtime, samples: data.samples, text: "Ready" });
    emit();
  } else if (data.type === "fatal") {
    Object.assign(engine, { status: "failed", error: data.message, text: "Engine failed to start" });
    emit();
    pending.forEach(({ reject }) => reject(new Error(data.message)));
    pending.clear();
  } else {
    const job = pending.get(data.id);
    if (!job) return;
    pending.delete(data.id);
    if (data.type === "error") job.reject(new Error(data.message));
    else job.resolve(data.result);
  }
};

worker.onerror = (ev) => {
  ev.preventDefault();
  worker.onmessage({ data: { type: "fatal", message: ev.message || "The analysis engine could not be loaded" } });
};

export function onEngine(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function call(action, payload = {}, transfer = []) {
  if (engine.status === "failed") return Promise.reject(new Error(engine.error));
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, action, ...payload }, transfer);
  });
}
