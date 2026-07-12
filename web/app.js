const state = {
  jobId: null,
  result: null,
  file: null,
  previewUrl: null,
  startedAt: null,
  timer: null,
};

const ui = {
  uploadView: document.querySelector("#upload-view"),
  loadingView: document.querySelector("#loading-view"),
  resultsView: document.querySelector("#results-view"),
  input: document.querySelector("#file-input"),
  drop: document.querySelector("#drop-zone"),
  prompt: document.querySelector("#upload-prompt"),
  preview: document.querySelector("#image-preview"),
  start: document.querySelector("#start-button"),
  newFile: document.querySelector("#new-file-button"),
  elapsedTime: document.querySelector("#elapsed-time"),
  resultsBody: document.querySelector("#results-body"),
  generationBody: document.querySelector("#generation-body"),
  error: document.querySelector("#error-banner"),
  errorMessage: document.querySelector("#error-message"),
};
ui.input.addEventListener("change", () => selectFile(ui.input.files[0]));
ui.start.addEventListener("click", () => state.file && startJob(state.file));
ui.newFile.addEventListener("click", goHome);
["dragenter", "dragover"].forEach((event) => ui.drop.addEventListener(event, (e) => {
  e.preventDefault();
  ui.drop.classList.add("dragging");
}));
["dragleave", "drop"].forEach((event) => ui.drop.addEventListener(event, (e) => {
  e.preventDefault();
  ui.drop.classList.remove("dragging");
}));
ui.drop.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));

function selectFile(file) {
  hideError();
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    showError("Поддерживаются JPEG, PNG и WebP");
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showError("Файл больше 20 МБ");
    return;
  }
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.file = file;
  state.previewUrl = URL.createObjectURL(file);
  ui.preview.src = state.previewUrl;
  ui.prompt.classList.add("hidden");
  ui.preview.classList.remove("hidden");
  ui.start.classList.remove("hidden");
}

async function startJob(file) {
  state.result = null;
  showView("loading");
  startTimer();
  updateSteps("ocr");
  try {
    const form = new FormData();
    form.append("file", file, file.name);
    const response = await fetch("/api/v1/jobs/image", {
      method: "POST",
      body: form,
    });
    const payload = await response.json();
    if (response.status === 401) throw new Error("Серверный API key не настроен");
    if (!response.ok) throw new Error(payload.error || "Не удалось запустить обработку");
    state.jobId = payload.job_id;
    rememberJob(state.jobId);
    await pollJob();
  } catch (error) {
    failJob(error.message);
  } finally {
    ui.input.value = "";
  }
}

async function pollJob() {
  try {
    const response = await fetch(`/api/v1/jobs/${state.jobId}`, { cache: "no-store" });
    const job = await response.json();
    if (!response.ok) throw new Error(job.error || "Не удалось получить статус");
    if (job.created_at) {
      const serverStartedAt = job.created_at * 1000;
      if (!state.startedAt || Math.abs(state.startedAt - serverStartedAt) > 1000) {
        startTimer(serverStartedAt);
      }
    }
    updateSteps(job.stage);
    if (job.status === "failed") throw new Error(job.error || "Ошибка обработки");
    if (job.status === "completed") {
      state.result = job.result;
      stopTimer();
      renderResult();
      showView("results");
      return;
    }
    window.setTimeout(pollJob, 800);
  } catch (error) {
    failJob(error.message);
  }
}

function failJob(message) {
  stopTimer();
  forgetJob();
  showView("upload");
  showError(message);
}

function showView(name) {
  ui.uploadView.classList.toggle("hidden", name !== "upload");
  ui.loadingView.classList.toggle("hidden", name !== "loading");
  ui.resultsView.classList.toggle("hidden", name !== "results");
}

function updateSteps(stage) {
  const order = ["ocr", "embedding", "matcher"];
  const activeIndex = stage === "done" ? order.length : Math.max(0, order.indexOf(stage));
  document.querySelectorAll("[data-step]").forEach((item) => {
    const index = order.indexOf(item.dataset.step);
    const done = index < activeIndex;
    const active = index === activeIndex;
    item.classList.toggle("done", done);
    item.classList.toggle("active", active);
    item.querySelector(".step-state").textContent = done ? "Готово" : active ? "Выполняется" : "Ожидает";
  });
}

function startTimer(startedAt = Date.now()) {
  stopTimer();
  state.startedAt = startedAt;
  updateTimer();
  state.timer = window.setInterval(() => {
    updateTimer();
  }, 1000);
}

function stopTimer() {
  if (state.timer) window.clearInterval(state.timer);
  state.timer = null;
}

function updateTimer() {
  const seconds = Math.max(0, Math.floor((Date.now() - state.startedAt) / 1000));
  ui.elapsedTime.textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function rememberJob(jobId) {
  window.sessionStorage.setItem("labnorm_job_id", jobId);
  window.history.replaceState(null, "", `/?job=${jobId}`);
}

function forgetJob() {
  window.sessionStorage.removeItem("labnorm_job_id");
  window.history.replaceState(null, "", "/");
}

function resumeJob() {
  const queryJob = new URLSearchParams(window.location.search).get("job");
  const savedJob = queryJob || window.sessionStorage.getItem("labnorm_job_id");
  if (!savedJob || !/^[a-f0-9]{12}$/.test(savedJob)) return;
  state.jobId = savedJob;
  showView("loading");
  startTimer();
  pollJob();
}

function renderResult() {
  const { results, stats } = state.result;
  setText("#metric-time", formatDuration(stats.duration_seconds));
  setText("#metric-cost", formatCost(stats.estimated_cost_usd));
  setText("#metric-tokens", formatNumber(stats.total_tokens));
  document.querySelector("#download-link").href = `/api/v1/jobs/${state.jobId}/results.csv`;
  renderRows();
  renderGeneration(stats.stages);
}

function renderRows() {
  if (!state.result) return;
  ui.resultsBody.innerHTML = state.result.results.map((row) => {
    const status = resultStatus(row);
    const normalized = row.normalized_name || row.alternatives || "—";
    return `<tr>
      <td><span class="status-label ${status.review ? "review" : "match"}">${status.label}</span>${status.reason ? `<span class="status-reason">${escapeHtml(status.reason)}</span>` : ""}</td>
      <td><span class="cell-primary">${escapeHtml(row.raw_name)}</span></td>
      <td><span class="value-cell">${escapeHtml(row.raw_value || "—")} ${escapeHtml(row.raw_unit)}</span></td>
      <td><span class="normalized-cell">${escapeHtml(normalized)}</span></td>
    </tr>`;
  }).join("");
}

function goHome() {
  stopTimer();
  forgetJob();
  state.jobId = null;
  state.result = null;
  state.file = null;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  ui.input.value = "";
  ui.preview.src = "";
  ui.preview.classList.add("hidden");
  ui.prompt.classList.remove("hidden");
  ui.start.classList.add("hidden");
  hideError();
  showView("upload");
}

function renderGeneration(stages) {
  ui.generationBody.innerHTML = stages.map((stage) => `<tr>
    <td>${escapeHtml(stage.name)}</td>
    <td><span class="cell-primary">${escapeHtml(stage.model)}</span>${stage.cache_hit ? '<span class="cell-secondary">кеш</span>' : ""}</td>
    <td>${formatNumber(stage.usage.total_tokens)}</td>
    <td>${formatDuration(stage.duration_seconds)}</td>
    <td>${formatCost(stage.estimated_cost_usd)}</td>
  </tr>`).join("");
}

function setText(selector, value) { document.querySelector(selector).textContent = value; }
function resultStatus(row) {
  if (row.status === "ambiguous") return {label: "Неоднозначно", reason: row.rationale || "Подходят несколько записей ФСЛИ", review: true};
  if (row.status === "no_match") return {label: "Не найдено", reason: row.rationale || "Подходящей записи нет среди кандидатов", review: true};
  if (["conversion_required", "unit_unverified"].includes(row.unit_status)) {
    const units = [row.raw_unit, row.standard_unit].filter(Boolean).join(" → ");
    return {label: "Единицы не подтверждены", reason: units || "Не удалось сравнить обозначения", review: true};
  }
  if (row.unit_status === "unit_missing") return {label: "Единица отсутствует", reason: "Нет единицы в бланке или ФСЛИ", review: true};
  return {label: "Сопоставлено", reason: "", review: false};
}
function formatNumber(value) { return new Intl.NumberFormat("ru-RU").format(value || 0); }
function formatDuration(value) { return value < 60 ? `${value.toFixed(1)} с` : `${Math.floor(value / 60)} мин ${Math.round(value % 60)} с`; }
function formatCost(value) { return value == null ? "—" : `$${value < 0.01 ? value.toFixed(6) : value.toFixed(3)}`; }
function escapeHtml(value) { return String(value ?? "").replace(/[&<>'"]/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" }[char])); }
function showError(message) { ui.errorMessage.textContent = message; ui.error.classList.remove("hidden"); }
function hideError() { ui.error.classList.add("hidden"); }
resumeJob();
