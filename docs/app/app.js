// DataSentry in the browser: page logic. All work happens in worker.js.
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const worker = new Worker("worker.js" + location.search, { type: "module" });
  const pending = new Map();
  let nextId = 1;
  let ready = false;
  let current = null; // { summary, main, test, html }
  let filter = "all";

  const SEVERITY = {
    critical: { icon: "●", label: "Critical" },
    warning: { icon: "▲", label: "Warning" },
    info: { icon: "ℹ", label: "Info" },
  };

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }
  // Issue text uses `backticks` for column names; show them as code.
  const rich = (text) => esc(text).replace(/`([^`]+)`/g, "<code>$1</code>");

  function call(action, payload = {}, transfer = []) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, action, ...payload }, transfer);
    });
  }

  worker.onmessage = ({ data }) => {
    if (data.type === "progress") {
      $("engine-text").textContent = `${data.text} (step ${data.step} of 3)`;
      return;
    }
    if (data.type === "ready") {
      ready = true;
      $("engine").classList.add("ready");
      $("engine-text").textContent = "Ready. Everything runs on this computer.";
      $("version").textContent = data.version;
      return;
    }
    if (data.type === "fatal") {
      $("engine").classList.add("ready");
      $("engine-text").textContent = "";
      showError("The checker could not start in this browser: " + data.message +
        ". Try a current version of Chrome, Edge, Firefox or Safari, or use the command-line tool.");
      return;
    }
    const job = pending.get(data.id);
    if (!job) return;
    pending.delete(data.id);
    if (data.type === "error") job.reject(new Error(data.message));
    else job.resolve(data);
  };

  worker.onerror = (ev) => {
    ev.preventDefault();
    worker.onmessage({ data: { type: "fatal", message: ev.message || "the background worker failed to load" } });
  };

  function showError(message) {
    const box = $("error");
    box.textContent = message;
    box.hidden = !message;
  }

  function busy(on, label) {
    document.querySelectorAll("#check button, #check input, #results button, #results select").forEach((el) => {
      el.disabled = on;
    });
    if (on) {
      $("engine").classList.remove("ready");
      $("engine-text").textContent = ready ? label : `${label} (waiting for the checker to finish loading)`;
    } else if (ready) {
      $("engine").classList.add("ready");
      $("engine-text").textContent = "Ready. Everything runs on this computer.";
    }
  }

  async function readFile(file) {
    return { name: file.name, buffer: await file.arrayBuffer() };
  }

  // ---- Running an inspection -------------------------------------------------

  async function run(request, label) {
    showError("");
    busy(true, label);
    try {
      const data = await call(request.action, request.payload, request.transfer || []);
      current = { request, summary: data.summary, html: null };
      render(data.summary);
    } catch (err) {
      showError(err.message);
    } finally {
      busy(false);
    }
  }

  async function inspectFiles() {
    const main = $("file").files[0];
    if (!main) return;
    const wantTest = $("use-test").checked;
    const testFile = wantTest ? $("test-file").files[0] : null;
    if (wantTest && !testFile) {
      $("engine-text").textContent = "Now choose the test file.";
      return;
    }
    const payload = { main: await readFile(main), test: testFile ? await readFile(testFile) : null };
    await run({ action: "inspect", payload }, `Checking ${main.name}`);
  }

  function rerunWithTarget(target) {
    const req = current.request;
    const payload = { ...req.payload, target };
    run({ action: req.action, payload }, "Checking again with the new label column");
  }

  // ---- Rendering --------------------------------------------------------------

  function render(s) {
    $("results").hidden = false;
    $("fix-panel").hidden = true;
    $("name").textContent = s.name;
    $("shape").textContent = s.splits
      .map((p) => `${s.splits.length > 1 ? p.name + ": " : ""}${p.rows.toLocaleString()} rows × ${p.columns} columns`)
      .join(" · ") + ` · checked in ${s.duration}s`;

    const score = Math.max(0, Math.min(100, s.score));
    const color = score >= 80 ? "var(--green)" : score >= 60 ? "var(--amber)" : "var(--red)";
    const circ = 2 * Math.PI * 52;
    $("ring").style.stroke = color;
    $("ring").style.strokeDasharray = `${(circ * score) / 100} ${circ}`;
    $("score").textContent = Number.isInteger(score) ? score : score.toFixed(1);
    $("grade").textContent = "Grade " + s.grade;

    const n = (sev) => s.issues.filter((i) => i.severity === sev).length;
    $("counts").innerHTML = Object.entries(SEVERITY)
      .map(([k, v]) => `<span class="count sev ${k}">${v.icon} ${n(k)} ${v.label.toLowerCase()}</span>`)
      .join("");

    const select = $("target");
    select.innerHTML = `<option value="">Guess automatically</option>` +
      s.columns.map((c) => `<option ${c === s.target ? "selected" : ""}>${esc(c)}</option>`).join("");
    $("target-note").textContent = s.target_inferred
      ? "Guessed from the column name. Change it if it is wrong."
      : s.target ? "" : "None found. Pick one to enable label and leakage checks.";

    $("fix").hidden = !s.can_fix;
    filter = "all";
    renderFilters(s);
    renderIssues(s);
    $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderFilters(s) {
    const options = [["all", `All ${s.issues.length}`]].concat(
      Object.entries(SEVERITY).map(([k, v]) => [k, `${v.label} ${s.issues.filter((i) => i.severity === k).length}`]),
    );
    $("filters").innerHTML = options
      .map(([k, label]) => `<button role="tab" data-filter="${k}" aria-selected="${k === filter}">${label}</button>`)
      .join("");
  }

  function renderIssues(s) {
    const list = s.issues.filter((i) => filter === "all" || i.severity === filter);
    if (!s.issues.length) {
      $("issues").innerHTML = `<li class="empty">No problems found. This dataset looks healthy.</li>`;
      return;
    }
    $("issues").innerHTML = list.map((i) => {
      const sev = SEVERITY[i.severity] || SEVERITY.info;
      const where = [i.split && `split: ${i.split}`, i.columns.length && `columns: ${i.columns.join(", ")}`]
        .filter(Boolean).join(" · ");
      return `<li><details>
        <summary>
          <span class="sev ${esc(i.severity)}">${sev.icon} ${sev.label}</span>
          <span>${rich(i.title)}${i.split ? ` <span class="muted small">· ${esc(i.split)}</span>` : ""}</span>
          <span class="conf ${esc(i.confidence)}">${esc(i.confidence)}</span>
        </summary>
        <div class="issue-body">
          <p>${rich(i.description)}</p>
          ${i.why ? `<b>Why it matters</b><p>${rich(i.why)}</p>` : ""}
          ${i.suggestion ? `<b>How to fix it</b><p>${rich(i.suggestion)}</p>` : ""}
          ${where ? `<p class="muted small">${esc(where)} · <code>${esc(i.code)}</code></p>` : `<p class="muted small"><code>${esc(i.code)}</code></p>`}
        </div>
      </details></li>`;
    }).join("");
  }

  // ---- Report and fixes --------------------------------------------------------

  function download(name, content, type) {
    const blob = content instanceof Blob ? content : new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const a = Object.assign(document.createElement("a"), { href: url, download: name });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }

  async function reportHtml() {
    if (!current.html) {
      busy(true, "Building the full report");
      try {
        current.html = (await call("html")).html;
      } finally {
        busy(false);
      }
    }
    return current.html;
  }

  const reportName = () => `${current.summary.name.split(" + ")[0].replace(/\.[^.]+$/, "")}-datasentry-report.html`;

  $("open-report").onclick = async () => {
    try {
      $("report-frame").srcdoc = await reportHtml();
      $("report-dialog").showModal();
    } catch (err) { showError(err.message); }
  };
  $("download-report").onclick = async () => {
    try { download(reportName(), await reportHtml(), "text/html"); } catch (err) { showError(err.message); }
  };
  $("close-report").onclick = () => $("report-dialog").close();

  $("fix").onclick = async () => {
    showError("");
    busy(true, "Fixing the safe issues");
    try {
      const { result, bytes } = await call("fix");
      const panel = $("fix-panel");
      const gain = result.before != null && result.after != null
        ? `<p class="gain">Score ${result.before} → ${result.after}</p>` : "";
      panel.innerHTML = result.actions.length ? `
        <h3>${result.actions.length} fix${result.actions.length === 1 ? "" : "es"} applied</h3>
        ${gain}
        <ul>${result.actions.map((a) => `<li>${rich(a.title)}${a.confidence === "suspected" ? " <span class=\"conf suspected\">suspected</span>" : ""}</li>`).join("")}</ul>
        ${result.needs_review.length ? `<p class="muted"><b>Left for you to decide</b> (changing these automatically could hide a real problem):</p>
        <ul>${result.needs_review.map((t) => `<li>${rich(t)}</li>`).join("")}</ul>` : ""}
        <div class="downloads">
          <button class="primary" id="dl-clean">Download ${esc(result.file_name)}</button>
          <button id="dl-script">Download ${esc(result.script_name)}</button>
        </div>
        <p class="muted small">The script repeats every change with pandas, so you can review it and run it again on new data.</p>`
        : `<h3>Nothing to fix automatically</h3>
        <p class="muted">The remaining issues need a human decision. Open each one below to see how to fix it.</p>`;
      panel.hidden = false;
      if (result.actions.length) {
        $("dl-clean").onclick = () => download(result.file_name, new Blob([bytes]));
        $("dl-script").onclick = () => download(result.script_name, result.script, "text/x-python");
      }
      panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      showError(err.message);
    } finally {
      busy(false);
    }
  };

  // ---- Inputs --------------------------------------------------------------------

  const drop = $("drop");
  ["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => {
    ev.preventDefault();
    drop.classList.add("over");
  }));
  ["dragleave", "drop"].forEach((e) => drop.addEventListener(e, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (ev) => {
    ev.preventDefault();
    if (!ev.dataTransfer.files.length) return;
    $("file").files = ev.dataTransfer.files;
    inspectFiles();
  });
  drop.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); $("file").click(); }
  });
  $("file").onchange = inspectFiles;
  $("test-file").onchange = inspectFiles;
  $("use-test").onchange = (ev) => {
    $("test-picker").hidden = !ev.target.checked;
    if (!ev.target.checked) $("test-file").value = "";
  };

  document.querySelectorAll("[data-sample]").forEach((btn) => {
    btn.onclick = () => run({ action: "sample", payload: { sample: btn.dataset.sample } }, `Checking the “${btn.textContent}” sample`);
  });

  document.querySelectorAll(".tabs [data-tab]").forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll(".tabs [data-tab]").forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
      document.querySelectorAll("[data-panel]").forEach((p) => { p.hidden = p.dataset.panel !== tab.dataset.tab; });
    };
  });

  $("target").onchange = (ev) => rerunWithTarget(ev.target.value);

  $("filters").onclick = (ev) => {
    const btn = ev.target.closest("button[data-filter]");
    if (!btn) return;
    filter = btn.dataset.filter;
    renderFilters(current.summary);
    renderIssues(current.summary);
  };
})();
