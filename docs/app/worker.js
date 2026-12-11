// Runs DataSentry inside Pyodide (Python compiled to WebAssembly) in a background
// thread, so the page stays responsive. Files are written to Pyodide's in-memory
// file system; nothing is uploaded anywhere. Loaded as a module worker.

const PYODIDE_VERSION = "314.0.8";
const params = new URL(self.location.href).searchParams;
// A local Pyodide copy may be used only when developing on localhost.
const isLocal = ["localhost", "127.0.0.1"].includes(self.location.hostname);
const INDEX_URL = (isLocal && params.get("pyodide")) || `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

const { loadPyodide } = await import(INDEX_URL + "pyodide.mjs");

let py = null;
const post = (msg, transfer = []) => self.postMessage(msg, transfer);
const progress = (step, text) => post({ type: "progress", step, text });

async function boot() {
  progress(1, "Starting Python in your browser");
  py = await loadPyodide({ indexURL: INDEX_URL });

  progress(2, "Loading pandas and numpy");
  await py.loadPackage(["pandas", "numpy", "pydantic", "jinja2", "micropip", "pyarrow", "narwhals", "packaging"]);

  progress(3, "Installing DataSentry");
  const wheel = await (await fetch("wheel.json", { cache: "no-cache" })).json();
  const engine = await (await fetch("engine.py", { cache: "no-cache" })).text();
  const micropip = py.pyimport("micropip");
  const urls = [...wheel.deps, wheel.file].map((f) => new URL(f, self.location.href).href);
  await micropip.install(urls, { deps: false });
  py.FS.mkdirTree("/data/out");
  py.FS.writeFile("/engine.py", engine);
  py.runPython("import sys; sys.path.insert(0, '/'); import engine, datasentry");
  const version = py.runPython("datasentry.__version__");
  post({ type: "ready", version });
}

const ready = boot().catch((err) => {
  post({ type: "fatal", message: String(err && err.message ? err.message : err) });
  throw err;
});

function writeFile(file) {
  const safe = file.name.replace(/[^\w.\-]+/g, "_").slice(-120) || "data.csv";
  const path = `/data/${safe}`;
  py.FS.writeFile(path, new Uint8Array(file.buffer));
  return path;
}

function cleanError(err) {
  const text = String(err && err.message ? err.message : err);
  // Show the last line of a Python traceback, which holds the actual message.
  const lines = text.trim().split("\n").filter(Boolean);
  const last = lines[lines.length - 1] || text;
  return last.replace(/^[\w.]+(Error|Exception): /, "");
}

self.onmessage = async ({ data }) => {
  const { id, action } = data;
  try {
    await ready;
    const engine = py.pyimport("engine");
    if (action === "inspect" || action === "sample") {
      let main, test = null;
      if (action === "sample") {
        const paths = engine.make_sample(data.sample).toJs();
        [main, test = null] = paths;
      } else {
        main = writeFile(data.main);
        test = data.test ? writeFile(data.test) : null;
      }
      const summary = JSON.parse(engine.inspect(main, test ?? undefined, data.target || undefined));
      post({ type: "result", id, summary });
    } else if (action === "html") {
      post({ type: "html", id, html: engine.report_html() });
    } else if (action === "fix") {
      const result = JSON.parse(engine.fix(!!data.includeSuspected));
      const bytes = py.FS.readFile(result.file);
      post({ type: "fixed", id, result, bytes }, [bytes.buffer]);
    }
  } catch (err) {
    post({ type: "error", id, message: cleanError(err) });
  }
};
