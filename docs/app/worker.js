// Runs DataSentry inside Pyodide (Python compiled to WebAssembly) in a background
// thread so the interface stays responsive. Files are written to Pyodide's
// in-memory file system for this session only; nothing is uploaded anywhere.
//
// The runtime is served from this site (pyodide/), not a third-party CDN, so
// the app works on any network that can reach the site. Large packages that only
// some actions need load on demand: plotly for full reports, and pyarrow for
// Parquet. pandas only sees pyarrow if it is loaded first, so for Parquet the
// page restarts this worker with ?arrow=1 and carries the session's files over.

const WITH_ARROW = new URL(self.location.href).searchParams.get("arrow") === "1";
const INDEX_URL = new URL("pyodide/", self.location.href).href;
const STARTUP_PACKAGES = ["pandas", "numpy", "pydantic", "jinja2", "micropip", "narwhals", "packaging"];
const SLOW_AFTER_MS = 45000;

let py = null;
let manifest = null;
const post = (msg, transfer = []) => self.postMessage(msg, transfer);
const progress = (step, text) => post({ type: "progress", step, text });
const url = (file) => new URL(file, self.location.href).href;

// Count downloaded bytes so a slow connection shows movement, not a frozen spinner.
let received = 0;
let lastReport = 0;
const realFetch = self.fetch.bind(self);
function countedFetch(...args) {
  return realFetch(...args).then((res) => {
    if (!res.body) return res;
    const reader = res.body.getReader();
    const body = new ReadableStream({
      async pull(controller) {
        const { done, value } = await reader.read();
        if (done) return controller.close();
        received += value.byteLength;
        const now = Date.now();
        if (now - lastReport > 250) {
          lastReport = now;
          post({ type: "bytes", received });
        }
        controller.enqueue(value);
      },
      cancel: (reason) => reader.cancel(reason),
    });
    return new Response(body, { status: res.status, statusText: res.statusText, headers: res.headers });
  });
}

// Files under pyodide/ never change for a given Pyodide version, but GitHub Pages
// lets browsers cache them for only ten minutes and marks them changed on every
// deploy. Keep them in Cache Storage under the version so returning visitors skip
// the download entirely.
let runtimeCache = null;
async function openRuntimeCache(version) {
  if (!self.caches) return;
  try {
    const name = `datasentry-pyodide-${version}`;
    for (const key of await caches.keys()) {
      if (key.startsWith("datasentry-pyodide-") && key !== name) await caches.delete(key);
    }
    runtimeCache = await caches.open(name);
  } catch {
    runtimeCache = null; // private browsing or storage disabled: use the network
  }
}

async function engineFetch(input, init) {
  const target = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
  const href = new URL(target, self.location.href).href;
  if (!runtimeCache || !href.startsWith(INDEX_URL)) return countedFetch(input, init);
  try {
    const hit = await runtimeCache.match(href);
    if (hit) return hit;
    const res = await countedFetch(href);
    if (res.ok) await runtimeCache.put(href, res.clone());
    return res;
  } catch {
    return countedFetch(input, init);
  }
}

async function boot() {
  const slow = setTimeout(() => post({ type: "slow" }), SLOW_AFTER_MS);
  try {
    manifest = await (await realFetch("wheel.json", { cache: "no-cache" })).json();
    post({ type: "bytes", received: 0, total: manifest.startup_bytes || 0 });
    await openRuntimeCache(manifest.pyodide);
    self.fetch = engineFetch;
    progress(1, "Downloading the analysis engine");
    const { loadPyodide } = await import(INDEX_URL + "pyodide.mjs");
    py = await loadPyodide({ indexURL: INDEX_URL });
    progress(2, "Loading data libraries");
    await py.loadPackage(WITH_ARROW ? ["pyarrow", ...STARTUP_PACKAGES] : STARTUP_PACKAGES, { messageCallback: () => {} });
    progress(3, "Loading detectors");
    const engine = await (await fetch("engine.py", { cache: "no-cache" })).text();
    await py.pyimport("micropip").install.callKwargs([...manifest.deps, manifest.file].map(url), { deps: false });
    py.FS.mkdirTree("/data/out");
    py.FS.writeFile("/engine.py", engine);
    py.runPython("import sys; sys.path.insert(0, '/'); import engine, datasentry");
    self.fetch = realFetch;
    post({
      type: "ready",
      version: py.runPython("datasentry.__version__"),
      runtime: manifest.pyodide,
      arrow: WITH_ARROW,
      samples: JSON.parse(py.pyimport("engine").samples()),
    });
  } finally {
    clearTimeout(slow);
  }
}

const ready = boot().catch((err) => {
  post({ type: "fatal", message: String(err && err.message ? err.message : err) });
  throw err;
});

// plotly is pure Python, so it can be installed whenever a report is first opened.
let plotly = null;
const ensurePlotly = () => (plotly ||= py.pyimport("micropip").install.callKwargs(url(manifest.lazy.plotly), { deps: false }));
// A zip may hold images, which need Pillow; it ships with Pyodide and is loaded the first time one is scanned.
let pillow = null;
const ensurePillow = () => (pillow ||= py.loadPackage(["pillow"], { messageCallback: () => {} }));
const isZip = (path) => /\.zip$/i.test(path || "");

function listFiles(dir) {
  return py.FS.readdir(dir).filter((n) => n !== "." && n !== "..").flatMap((name) => {
    const path = `${dir}/${name}`;
    return py.FS.isDir(py.FS.stat(path).mode) ? listFiles(path) : [path];
  });
}

let counter = 0;
function writeFile(file) {
  // Each file gets its own folder, so keep the visitor's name (findings quote it, e.g.
  // "line 602 of my data.csv") and only remove what could leave that folder.
  const safe = file.name.replace(/[\/\\\u0000-\u001f\u007f]+/g, "_").replace(/^\./, "_").slice(-100) || "data.csv";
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

const engine = () => py.pyimport("engine");
const handlers = {
  write: ({ file }) => ({ path: writeFile(file) }),
  sample: ({ sample }) => ({ paths: engine().make_sample(sample).toJs() }),
  inspect: async ({ main, test, target }) => {
    if (isZip(main) || isZip(test)) await ensurePillow();
    return JSON.parse(engine().inspect(main, test ?? undefined, target || undefined));
  },
  html: async ({ report }) => {
    await ensurePlotly();
    return { html: engine().report_html(report) };
  },
  fix: ({ main, target, includeSuspected }) => {
    const result = JSON.parse(engine().fix(main, target || undefined, !!includeSuspected));
    const bytes = py.FS.readFile(result.file);
    return { result, bytes, transfer: [bytes.buffer] };
  },
  remove: ({ path }) => { engine().remove(path); return {}; },
  // Hand the session's files to a replacement worker (see WITH_ARROW above).
  snapshot: () => {
    const files = listFiles("/data").map((path) => ({ path, bytes: py.FS.readFile(path) }));
    return { files, counter, transfer: files.map((f) => f.bytes.buffer) };
  },
  restore: ({ files, counter: last }) => {
    for (const { path, bytes } of files) {
      py.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
      py.FS.writeFile(path, bytes);
    }
    counter = Math.max(counter, last);
    return {};
  },
};

self.onmessage = async ({ data }) => {
  const { id, action } = data;
  try {
    await ready;
    const handler = handlers[action];
    if (!handler) throw new Error(`Unknown action ${action}`);
    const { transfer = [], ...result } = await handler(data);
    post({ type: "result", id, result }, transfer);
  } catch (err) {
    post({ type: "error", id, message: cleanError(err) });
  }
};
