// Runs DataSentry inside Pyodide (Python compiled to WebAssembly) in a background
// thread so the interface stays responsive. Files are written to Pyodide's
// in-memory file system for this session only; nothing is uploaded anywhere.

const PYODIDE_VERSION = "314.0.8";
const params = new URL(self.location.href).searchParams;
// A local copy of Pyodide may be used only when developing on localhost.
const isLocal = ["localhost", "127.0.0.1"].includes(self.location.hostname);
const INDEX_URL = (isLocal && params.get("pyodide")) || `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

const { loadPyodide } = await import(INDEX_URL + "pyodide.mjs");

let py = null;
const post = (msg, transfer = []) => self.postMessage(msg, transfer);
const progress = (step, text) => post({ type: "progress", step, text });

async function boot() {
  progress(1, "Starting the analysis engine");
  py = await loadPyodide({ indexURL: INDEX_URL });
  progress(2, "Loading data libraries");
  await py.loadPackage(["pandas", "numpy", "pydantic", "jinja2", "micropip", "pyarrow", "narwhals", "packaging"]);
  progress(3, "Loading detectors");
  const wheel = await (await fetch("wheel.json", { cache: "no-cache" })).json();
  const engine = await (await fetch("engine.py", { cache: "no-cache" })).text();
  const urls = [...wheel.deps, wheel.file].map((f) => new URL(f, self.location.href).href);
  await py.pyimport("micropip").install(urls, { deps: false });
  py.FS.mkdirTree("/data/out");
  py.FS.writeFile("/engine.py", engine);
  py.runPython("import sys; sys.path.insert(0, '/'); import engine, datasentry");
  post({
    type: "ready",
    version: py.runPython("datasentry.__version__"),
    runtime: PYODIDE_VERSION,
    samples: JSON.parse(py.pyimport("engine").samples()),
  });
}

const ready = boot().catch((err) => {
  post({ type: "fatal", message: String(err && err.message ? err.message : err) });
  throw err;
});

let counter = 0;
function writeFile(file) {
  const safe = file.name.replace(/[^\w.\-]+/g, "_").replace(/^\.+/, "").slice(-100) || "data.csv";
  const dir = `/data/f${++counter}`;
  py.FS.mkdirTree(dir);
  const path = `${dir}/${safe}`;
  py.FS.writeFile(path, new Uint8Array(file.buffer));
  return path;
}

function cleanError(err) {
  const text = String(err && err.message ? err.message : err);
  const lines = text.trim().split("\n").filter(Boolean);
  const last = lines[lines.length - 1] || text;
  return last.replace(/^[\w.]+(Error|Exception): /, "");
}

const handlers = {
  write: ({ file }) => ({ path: writeFile(file) }),
  sample: ({ sample }) => ({ paths: py.pyimport("engine").make_sample(sample).toJs() }),
  inspect: ({ main, test, target }) => JSON.parse(py.pyimport("engine").inspect(main, test ?? undefined, target || undefined)),
  html: ({ report }) => ({ html: py.pyimport("engine").report_html(report) }),
  fix: ({ main, target, includeSuspected }) => {
    const result = JSON.parse(py.pyimport("engine").fix(main, target || undefined, !!includeSuspected));
    const bytes = py.FS.readFile(result.file);
    return { result, bytes, transfer: [bytes.buffer] };
  },
  remove: ({ path }) => { py.pyimport("engine").remove(path); return {}; },
};

self.onmessage = async ({ data }) => {
  const { id, action } = data;
  try {
    await ready;
    const handler = handlers[action];
    if (!handler) throw new Error(`Unknown action ${action}`);
    const { transfer = [], ...result } = handler(data);
    post({ type: "result", id, result }, transfer);
  } catch (err) {
    post({ type: "error", id, message: cleanError(err) });
  }
};
