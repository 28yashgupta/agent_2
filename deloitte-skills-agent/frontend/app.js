const API = "";
const $ = (id) => document.getElementById(id);
const el = {};
[
  "functionsInput","zipInput","functionsName","zipName","dzFunctions","dzZip","errMsg",
  "uploadPill","ts1","ts2","ts3",
  "step1","step2","step3","s1state","s2state","s3state",
  "runExtractBtn","runNormalizeBtn","runAggregateBtn",
  "dlExtractBtn","dlNormalizeBtn","dlPrevBtn",
  "p1wrap","p1fill","cTotal","cAligned","cSkipped","cErrors",
  "p2wrap","p2fill","cUnique","cClusters","normCaption",
  "tuningPanel","threshBtns","threshRange","threshVal","reclusterBtn","graphImg",
  "p3wrap","p3fill","p3caption","p3tableWrap","prevBody",
].forEach((id) => (el[id] = $(id)));

let files = { functions: null, zip: null };
let jobId = null;
let uploading = false;
let pollTimer = null;

// null-safe DOM text setter — a missing tile must never break the dashboard
const setNum = (node, v) => { if (node) node.textContent = v; };

// health (only to surface a missing API key — nothing is displayed otherwise)
fetch(`${API}/api/health`, { cache: "no-store" }).then((r) => r.json()).then((d) => {
  if (!d.configured) el.errMsg.textContent = "Server has no OPENAI_API_KEY set — add it to .env.";
}).catch(() => (el.errMsg.textContent = "Server offline — start the backend and refresh."));

// dropzones
function wireDrop(input, dz, nameEl, key) {
  input.addEventListener("change", () => setFile(input.files[0], dz, nameEl, key));
  ["dragover","dragenter"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("dragover"); }));
  ["dragleave","drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("dragover"); }));
  dz.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) setFile(f, dz, nameEl, key); });
}
function setFile(file, dz, nameEl, key) {
  if (!file) return;
  files[key] = file; nameEl.textContent = file.name; dz.classList.add("filled");
  if (files.functions && files.zip) {
    el.uploadPill.textContent = "ready";
    el.runExtractBtn.disabled = false;
    // reset any previous run if files change
    jobId = null;
    el.step2.classList.add("locked"); el.step3.classList.add("locked");
    el.runNormalizeBtn.disabled = true; el.runAggregateBtn.disabled = true;
    el.dlExtractBtn.hidden = el.dlNormalizeBtn.hidden = el.dlPrevBtn.hidden = true;
  }
}
wireDrop(el.functionsInput, el.dzFunctions, el.functionsName, "functions");
wireDrop(el.zipInput, el.dzZip, el.zipName, "zip");

async function ensureJob() {
  if (jobId) return jobId;
  if (uploading) return null;
  uploading = true;
  el.uploadPill.textContent = "uploading…";
  const fd = new FormData();
  fd.append("functions_file", files.functions);
  fd.append("jds_zip", files.zip);
  const res = await fetch(`${API}/api/jobs`, { method: "POST", body: fd });
  uploading = false;
  if (!res.ok) throw new Error((await res.json()).detail || "Upload failed");
  jobId = (await res.json()).job_id;
  el.uploadPill.textContent = "uploaded";
  return jobId;
}

// ---- run each agent ----
el.runExtractBtn.addEventListener("click", () => runPhase("extract", el.runExtractBtn, "Extracting…"));
el.runNormalizeBtn.addEventListener("click", () => runPhase("normalize", el.runNormalizeBtn, "Normalizing…"));
el.runAggregateBtn.addEventListener("click", () => runPhase("aggregate", el.runAggregateBtn, "Aggregating…"));

async function runPhase(phase, btn, busyText) {
  el.errMsg.textContent = "";
  btn.disabled = true; btn.classList.add("busy");
  const span = btn.querySelector("span"); const orig = span.textContent; span.textContent = busyText;
  try {
    await ensureJob();
    const res = await fetch(`${API}/api/jobs/${jobId}/${phase}`, { method: "POST" });
    if (!res.ok) throw new Error((await res.json()).detail || "Could not start");
    startPolling();
  } catch (e) {
    el.errMsg.textContent = e.message;
    btn.disabled = false; btn.classList.remove("busy"); span.textContent = orig;
  }
}

function startPolling() {
  if (pollTimer) return;
  const tick = async () => {
    try {
      const url = `${API}/api/jobs/${jobId}?_=${Date.now()}`;
      const job = await (await fetch(url, { cache: "no-store" })).json();
      render(job);
      const busy = [job.extract_status, job.normalize_status, job.aggregate_status]
        .some((s) => s === "running" || s === "pending");
      if (busy) { pollTimer = setTimeout(tick, 900); }
      else { pollTimer = null; }
    } catch (e) { pollTimer = null; el.errMsg.textContent = "Lost connection to server"; }
  };
  tick();
}

// ---- render ----
function render(job) {
  renderExtract(job);
  renderNormalize(job);
  renderAggregate(job);
  topStep(el.ts1, job.extract_status);
  topStep(el.ts2, job.normalize_status);
  topStep(el.ts3, job.aggregate_status);
}

function topStep(node, status) {
  node.classList.remove("live", "done");
  if (status === "running" || status === "pending") node.classList.add("live");
  else if (status === "done") node.classList.add("done");
}

function stepState(card, stateEl, status) {
  card.classList.remove("active", "done", "locked");
  if (status === "running" || status === "pending") { card.classList.add("active"); stateEl.textContent = "working"; stateEl.className = "agent-state working"; }
  else if (status === "done") { card.classList.add("done"); stateEl.textContent = "done"; stateEl.className = "agent-state done"; }
  else if (status === "error") { stateEl.textContent = "error"; stateEl.className = "agent-state"; }
  else { stateEl.textContent = "idle"; stateEl.className = "agent-state"; }
}

function renderExtract(job) {
  const st = job.extract_status || "idle";
  stepState(el.step1, el.s1state, st);
  if (st === "idle") return;
  el.p1wrap.hidden = false;
  const total = job.total || 0, done = job.processed || 0;
  setNum(el.cTotal, total);
  setNum(el.cAligned, job.aligned || 0);
  setNum(el.cSkipped, job.skipped || 0);
  setNum(el.cErrors, job.errors || 0);
  el.p1fill.style.width = st === "done" ? "100%" : (total ? `${(done / total) * 100}%` : "8%");
  if (job.errors > 0) {
    el.errMsg.textContent =
      `${job.errors} posting(s) failed during extraction` +
      (job.error_sample ? ` — ${job.error_sample}` : "") +
      `. Check the server's LLM key/model settings.`;
  }
  if (st === "error") el.errMsg.textContent = job.extract_error || "Extraction failed";
  if (st === "done") {
    el.runExtractBtn.disabled = false; el.runExtractBtn.classList.remove("busy");
    el.runExtractBtn.querySelector("span").textContent = "Re-run extraction";
    el.dlExtractBtn.hidden = false;
    el.step2.classList.remove("locked"); el.runNormalizeBtn.disabled = false;
    if (el.s2state.textContent === "locked") el.s2state.textContent = "idle";
  }
}

function renderNormalize(job) {
  const st = job.normalize_status || "idle";
  if (st === "idle" && el.step2.classList.contains("locked")) return;
  stepState(el.step2, el.s2state, st === "idle" ? "idle" : st);
  if (st === "running" || st === "pending" || st === "done") {
    el.p2wrap.hidden = false;
    setNum(el.cUnique, job.unique_skills || 0);
    setNum(el.cClusters, job.clusters || 0);
    const pct = st === "done" ? 100 : (job.norm_pct != null ? job.norm_pct : 5);
    el.p2fill.style.width = pct + "%";
    if (el.normCaption) {
      if (st === "done") {
        el.normCaption.hidden = true;
      } else {
        el.normCaption.hidden = false;
        const stage = job.norm_stage || "Working";
        const detail = job.norm_detail ? ` · ${job.norm_detail}` : "";
        el.normCaption.textContent = `${stage}${detail} — ${pct}%`;
      }
    }
  }
  if (st === "error") el.errMsg.textContent = job.normalize_error || "Normalization failed";
  if (st === "done") {
    el.runNormalizeBtn.disabled = false; el.runNormalizeBtn.classList.remove("busy");
    el.runNormalizeBtn.querySelector("span").textContent = "Re-run normalization";
    el.dlNormalizeBtn.hidden = false;
    el.step3.classList.remove("locked"); el.runAggregateBtn.disabled = false;
    if (el.s3state.textContent === "locked") el.s3state.textContent = "idle";
    // threshold tuning panel + graph image (guarded for partial DOMs)
    if (el.tuningPanel) el.tuningPanel.hidden = false;
    if (el.reclusterBtn) { el.reclusterBtn.disabled = false; el.reclusterBtn.classList.remove("busy"); }
    if (job.threshold != null && el.threshRange && document.activeElement !== el.threshRange) {
      el.threshRange.value = job.threshold;
      setNum(el.threshVal, Number(job.threshold).toFixed(2));
    }
    if (job.graph_version && el.graphImg) {
      el.graphImg.src = `${API}/api/jobs/${jobId}/graph.png?v=${job.graph_version}`;
    }
  }
}

function renderAggregate(job) {
  const st = job.aggregate_status || "idle";
  if (st === "idle" && el.step3.classList.contains("locked")) return;
  stepState(el.step3, el.s3state, st === "idle" ? "idle" : st);
  if (st === "running" || st === "pending" || st === "done") {
    el.p3wrap.hidden = false;
    el.p3fill.style.width = st === "done" ? "100%" : "65%";
  }
  if (st === "error") el.errMsg.textContent = job.aggregate_error || "Aggregation failed";
  if (st === "done") {
    el.runAggregateBtn.disabled = false; el.runAggregateBtn.classList.remove("busy");
    el.runAggregateBtn.querySelector("span").textContent = "Re-run aggregation";
    el.dlPrevBtn.hidden = false;
    el.p3caption.textContent =
      `${job.company_count} company sheet(s) + Combined. Two independent trend verdicts per skill — statistical (YoY slope) and LLM (market knowledge):`;
    const rows = job.prevalence_preview || [];
    el.p3tableWrap.hidden = rows.length === 0;
    el.prevBody.innerHTML = "";
    rows.forEach((r) => {
      const catClass = (c) => {
        const k = String(c || "").toLowerCase();
        return (k === "emerging" || k === "stable" || k === "declining") ? k : "na";
      };
      const sTxt = r.stat_category || "—";
      const lTxt = (r.llm_category && r.llm_category !== "—") ? r.llm_category : "—";
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><span class="fn-chip">${esc(r.function)}</span></td>
        <td class="skill-name">${esc(r.skill)}</td>
        <td><div class="bar-wrap"><div class="bar-track"><div class="bar-fill" style="width:${Math.min(r.score, 100)}%"></div></div><span class="bar-val">${r.score}</span></div></td>
        <td><span class="cat ${catClass(sTxt)}">${esc(sTxt)}</span></td>
        <td><span class="cat ${catClass(lTxt)}">${esc(lTxt)}</span></td>`;
      el.prevBody.appendChild(tr);
    });
  }
}

// ---- threshold tuning (re-cluster cached embeddings) ----
if (el.threshRange) el.threshRange.addEventListener("input", () => {
  setNum(el.threshVal, Number(el.threshRange.value).toFixed(2));
});
if (el.threshBtns) el.threshBtns.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-t]");
  if (!btn) return;
  el.threshRange.value = btn.dataset.t;
  setNum(el.threshVal, Number(btn.dataset.t).toFixed(2));
  recluster(btn.dataset.t);
});
if (el.reclusterBtn) el.reclusterBtn.addEventListener("click", () => recluster(el.threshRange.value));

async function recluster(threshold) {
  if (!jobId) return;
  el.errMsg.textContent = "";
  el.reclusterBtn.disabled = true; el.reclusterBtn.classList.add("busy");
  try {
    const res = await fetch(`${API}/api/jobs/${jobId}/recluster?threshold=${threshold}`, { method: "POST" });
    if (!res.ok) throw new Error((await res.json()).detail || "Could not re-cluster");
    startPolling();
  } catch (e) {
    el.errMsg.textContent = e.message;
    el.reclusterBtn.disabled = false; el.reclusterBtn.classList.remove("busy");
  }
}

// ---- downloads ----
el.dlExtractBtn.addEventListener("click", () => dl("extraction"));
el.dlNormalizeBtn.addEventListener("click", () => dl("normalization"));
el.dlPrevBtn.addEventListener("click", () => dl("prevalence"));
function dl(kind) { if (jobId) window.location.href = `${API}/api/jobs/${jobId}/download/${kind}`; }

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
