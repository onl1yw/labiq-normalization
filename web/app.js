const DB_NAME = "labnorm-demo";
const DB_VERSION = 1;
const STORE_NAME = "sessions";
const ACTIVE_RECORD = "active";
const SESSION_LOCK = "labnorm-active-session";
const MAX_IMAGE_BYTES = 13 * 1024 * 1024;
const MAX_SOURCE_IMAGE_BYTES = 40 * 1024 * 1024;
const MAX_IMAGE_LONG_SIDE = 3072;
const IMAGE_QUALITY_STEPS = [0.92, 0.86, 0.80];
const SERVER_READY_TIMEOUT_MS = 3 * 60 * 1000;
const SERVER_SUBMIT_TIMEOUT_MS = 90 * 1000;
const TRANSIENT_SERVER_STATUSES = new Set([408, 425, 429, 500, 502, 503, 504]);

const state = {
  jobId: null,
  result: null,
  file: null,
  filename: null,
  previewUrl: null,
  startedAt: null,
  timer: null,
  pollToken: 0,
  record: null,
  starting: false,
  sessionReady: false,
  releaseSessionLock: null,
  releaseTimer: null,
};

const ui = {
  uploadForm: document.querySelector("#upload-form"),
  uploadView: document.querySelector("#upload-view"),
  loadingView: document.querySelector("#loading-view"),
  resultsView: document.querySelector("#results-view"),
  apiKey: document.querySelector("#api-key-input"),
  input: document.querySelector("#file-input"),
  drop: document.querySelector("#drop-zone"),
  prompt: document.querySelector("#upload-prompt"),
  preview: document.querySelector("#image-preview"),
  start: document.querySelector("#start-button"),
  discard: document.querySelector("#discard-session-button"),
  optimizationNote: document.querySelector("#image-optimization-note"),
  newFile: document.querySelector("#new-file-button"),
  download: document.querySelector("#download-link"),
  loadingStatus: document.querySelector("#loading-status"),
  elapsedTime: document.querySelector("#elapsed-time"),
  resultsBody: document.querySelector("#results-body"),
  generationBody: document.querySelector("#generation-body"),
  error: document.querySelector("#error-banner"),
  errorMessage: document.querySelector("#error-message"),
};

ui.uploadForm.addEventListener("submit", (event) => event.preventDefault());
ui.apiKey.value = window.sessionStorage.getItem("labnorm_gemini_key") || "";
ui.apiKey.addEventListener("input", () => {
  const value = ui.apiKey.value.trim();
  if (value) window.sessionStorage.setItem("labnorm_gemini_key", value);
  else window.sessionStorage.removeItem("labnorm_gemini_key");
});
ui.input.addEventListener("change", () => selectFile(ui.input.files[0]).catch(reportLocalError));
ui.start.addEventListener("click", () => state.file && startJob().catch(reportLocalError));
ui.discard.addEventListener("click", () => discardUnknownSession().catch(reportLocalError));
ui.newFile.addEventListener("click", () => goHome().catch(reportLocalError));
ui.download.addEventListener("click", downloadCsv);
["dragenter", "dragover"].forEach((event) => ui.drop.addEventListener(event, (e) => {
  e.preventDefault();
  ui.drop.classList.add("dragging");
}));
["dragleave", "drop"].forEach((event) => ui.drop.addEventListener(event, (e) => {
  e.preventDefault();
  ui.drop.classList.remove("dragging");
}));
ui.drop.addEventListener("drop", (event) => {
  selectFile(event.dataTransfer.files[0]).catch(reportLocalError);
});

async function selectFile(file) {
  hideError();
  if (!state.sessionReady) {
    showError("Локальная сессия ещё не готова или открыта в другой вкладке.");
    return;
  }
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    showError("Поддерживаются JPEG, PNG и WebP");
    return;
  }
  if (!file.size || file.size > MAX_SOURCE_IMAGE_BYTES) {
    showError("Размер исходного файла должен быть от 1 байта до 40 МБ");
    return;
  }
  if (!await releasePendingJob()) {
    showError("Не удалось подтвердить удаление предыдущего задания. Повторите попытку.");
    return;
  }
  const optimized = await optimizeImage(file);
  setPreview(optimized.blob);
  state.file = optimized.blob;
  state.filename = file.name;
  state.result = null;
  state.jobId = null;
  await saveRecord({
    jobId: null,
    filename: file.name,
    mimeType: optimized.blob.type,
    image: optimized.blob,
    originalSize: file.size,
    originalWidth: optimized.originalWidth,
    originalHeight: optimized.originalHeight,
    optimized: optimized.optimized,
    result: null,
    submissionId: null,
    status: "selected",
    startedAt: null,
    updatedAt: Date.now(),
  });
  showOptimizationNote(file.size, optimized.blob.size, optimized.optimized);
  showSelectedFile();
}

async function optimizeImage(file) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, {imageOrientation: "from-image"});
  } catch (error) {
    if (file.size <= MAX_IMAGE_BYTES) {
      return {blob: file, originalWidth: null, originalHeight: null, optimized: false};
    }
    throw new Error(`Не удалось декодировать изображение для уменьшения: ${error.message}`);
  }

  const originalWidth = bitmap.width;
  const originalHeight = bitmap.height;
  const originalLongSide = Math.max(originalWidth, originalHeight);
  if (file.size <= MAX_IMAGE_BYTES && originalLongSide <= MAX_IMAGE_LONG_SIDE) {
    bitmap.close();
    return {blob: file, originalWidth, originalHeight, optimized: false};
  }

  let targetLongSide = Math.min(originalLongSide, MAX_IMAGE_LONG_SIDE);
  const minimumLongSide = Math.min(512, originalLongSide);
  let smallest = null;
  try {
    for (let resizeAttempt = 0; resizeAttempt < 4; resizeAttempt += 1) {
      const scale = targetLongSide / originalLongSide;
      const width = Math.max(1, Math.round(originalWidth * scale));
      const height = Math.max(1, Math.round(originalHeight * scale));
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext("2d", {alpha: false});
      if (!context) throw new Error("Canvas 2D недоступен");
      context.fillStyle = "#ffffff";
      context.fillRect(0, 0, width, height);
      context.imageSmoothingEnabled = true;
      context.imageSmoothingQuality = "high";
      context.drawImage(bitmap, 0, 0, width, height);

      for (const quality of IMAGE_QUALITY_STEPS) {
        const blob = await encodeCanvas(canvas, quality);
        if (!smallest || blob.size < smallest.size) smallest = blob;
        if (blob.size <= MAX_IMAGE_BYTES) {
          return {blob, originalWidth, originalHeight, optimized: true};
        }
      }
      targetLongSide = Math.max(minimumLongSide, Math.floor(targetLongSide * 0.8));
    }
  } finally {
    bitmap.close();
  }
  if (smallest && smallest.size <= MAX_IMAGE_BYTES) {
    return {blob: smallest, originalWidth, originalHeight, optimized: true};
  }
  throw new Error("Не удалось уменьшить изображение до 13 МБ без чрезмерной потери качества");
}

async function encodeCanvas(canvas, quality) {
  const webp = await canvasToBlob(canvas, "image/webp", quality);
  if (webp?.type === "image/webp") return webp;
  const jpeg = await canvasToBlob(canvas, "image/jpeg", quality);
  if (!jpeg) throw new Error("Браузер не смог перекодировать изображение");
  return jpeg;
}

function canvasToBlob(canvas, mimeType, quality) {
  return new Promise((resolve) => canvas.toBlob(resolve, mimeType, quality));
}

function showOptimizationNote(originalSize, outputSize, optimized) {
  ui.optimizationNote.classList.toggle("hidden", !optimized);
  ui.optimizationNote.textContent = optimized
    ? `Изображение оптимизировано: ${formatBytes(originalSize)} → ${formatBytes(outputSize)}`
    : "";
}

async function startJob() {
  if (state.starting) return;
  const apiKey = ui.apiKey.value.trim();
  if (apiKey.length < 20 || apiKey.length > 500) {
    showError("Введите корректный Gemini API key");
    ui.apiKey.focus();
    return;
  }
  state.starting = true;
  ui.start.disabled = true;
  let submissionMayExist = false;
  try {
    if (!await releasePendingJob({allowUnknownSubmission: true})) {
      showError("Предыдущее задание ещё обрабатывается или не может быть удалено.");
      return;
    }
    hideError();
    state.result = null;
    state.pollToken += 1;
    const token = state.pollToken;
    const submissionId = state.record?.submissionId || crypto.randomUUID();
    const startedAt = Date.now();
    await saveRecord({status: "starting", submissionId, startedAt, updatedAt: startedAt});
    showView("loading");
    startTimer(startedAt);
    updateSteps("warmup");
    await waitForServer(token);
    submissionMayExist = true;
    updateSteps("ocr");
    setLoadingStatus("Сервер готов. Отправляем изображение…");
    const response = await submitImageWithRetry({apiKey, submissionId, token});
    const payload = await responsePayload(response);
    if (!response.ok) {
      submissionMayExist = response.status >= 500 || response.status === 408;
      throw new Error(payload.error || "Не удалось запустить обработку");
    }
    if (!/^[a-f0-9]{32}$/.test(payload.job_id || "")) {
      throw new Error("Сервер вернул некорректный идентификатор задания");
    }
    state.jobId = payload.job_id;
    submissionMayExist = false;
    try {
      await saveRecord({jobId: state.jobId, status: "processing", startedAt, updatedAt: startedAt});
    } catch (error) {
      state.record = {...(state.record || {}), jobId: state.jobId, status: "processing"};
      showError(`Не удалось обновить локальный статус: ${error.message}. Обработка продолжается.`);
    }
    await pollJob(token);
  } catch (error) {
    await resetForRetry(error.message, {submissionUnknown: submissionMayExist});
  } finally {
    state.starting = false;
    ui.start.disabled = false;
    ui.input.value = "";
  }
}

async function waitForServer(token) {
  const deadline = Date.now() + SERVER_READY_TIMEOUT_MS;
  let attempt = 0;
  while (token === state.pollToken) {
    attempt += 1;
    setLoadingStatus(attempt === 1 ? "Проверяем готовность сервера…" : "Сервер запускается, ожидаем…");
    let response;
    try {
      response = await fetchWithTimeout("/api/ready", {cache: "no-store"}, 15000);
    } catch (error) {
      if (Date.now() >= deadline) {
        throw new Error(`Сервер не запустился за 3 минуты: ${error.message}`);
      }
    }
    if (response?.ok) {
      setLoadingStatus("Сервер готов. Отправляем изображение…");
      return;
    }
    if (response && !TRANSIENT_SERVER_STATUSES.has(response.status)) {
      const payload = await responsePayload(response);
      throw new Error(payload.error || `Проверка сервера завершилась с HTTP ${response.status}`);
    }
    if (Date.now() >= deadline) throw new Error("Сервер не запустился за 3 минуты");
    await sleep(Math.min(3000, 1000 + attempt * 500));
  }
  throw new Error("Отправка отменена");
}

async function submitImageWithRetry({apiKey, submissionId, token}) {
  const deadline = Date.now() + SERVER_SUBMIT_TIMEOUT_MS;
  let attempt = 0;
  let lastError = null;
  while (token === state.pollToken) {
    attempt += 1;
    try {
      const response = await fetchWithTimeout("/api/v1/jobs/image", {
        method: "POST",
        headers: {
          "Content-Type": state.file.type,
          "Idempotency-Key": submissionId,
          "X-Gemini-Api-Key": apiKey,
        },
        body: state.file,
        cache: "no-store",
      }, 45000);
      if (!TRANSIENT_SERVER_STATUSES.has(response.status)) return response;
      lastError = new Error(`Сервер временно недоступен: HTTP ${response.status}`);
      setLoadingStatus(response.status === 429
        ? "Очередь занята, ждём свободное место…"
        : "Сервер ещё запускается, повторяем отправку…");
    } catch (error) {
      lastError = error;
      setLoadingStatus("Связь с сервером восстанавливается, повторяем отправку…");
    }
    if (Date.now() >= deadline) break;
    await sleep(Math.min(5000, 1000 + attempt * 750));
  }
  throw new Error(`Не удалось отправить изображение после ожидания сервера: ${lastError?.message || "таймаут"}`);
}

async function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {...options, signal: controller.signal});
  } finally {
    window.clearTimeout(timeout);
  }
}

function sleep(milliseconds) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

async function pollJob(token) {
  if (token !== state.pollToken || !state.jobId) return;
  try {
    const response = await fetch(`/api/v1/jobs/${state.jobId}`, {
      cache: "no-store",
    });
    const job = await responsePayload(response);
    if (response.status === 404) {
      await resetForRetry("Сервер перезапустился. Исходное изображение сохранено в браузере — запустите обработку снова.");
      return;
    }
    if (!response.ok) throw new Error(job.error || "Не удалось получить статус");
    if (!state.startedAt && job.created_at) {
      const serverStartedAt = job.created_at * 1000;
      startTimer(serverStartedAt);
    }
    updateSteps(job.stage);
    if (job.message) setLoadingStatus(job.message);
    if (job.status === "failed") {
      await handleFailedJob(job);
      return;
    }
    if (job.status === "completed") {
      await handleCompletedJob(job);
      return;
    }
    window.setTimeout(() => pollJob(token), 800);
  } catch (error) {
    showError(`${error.message}. Повторяем запрос статуса…`);
    window.setTimeout(() => pollJob(token), 2000);
  }
}

async function handleCompletedJob(job) {
  stopTimer();
  state.result = job.result;
  const acknowledgedJobId = state.jobId;

  // IndexedDB commit happens before the server is told to release its copy.
  await saveRecord({
    image: null,
    result: job.result,
    status: "completed",
    updatedAt: Date.now(),
  });
  state.file = null;
  clearPreview();
  renderResult();
  showView("results");

  if (await acknowledgeJob(acknowledgedJobId)) {
    state.jobId = null;
    try {
      await saveRecord({jobId: null, submissionId: null, updatedAt: Date.now()});
    } catch (error) {
      showError(`Результат сохранён, но локальный статус очистится позже: ${error.message}`);
      schedulePendingRelease();
    }
  } else {
    schedulePendingRelease();
  }
}

async function handleFailedJob(job) {
  stopTimer();
  const failedJobId = state.jobId;
  await saveRecord({status: "selected", jobId: failedJobId, updatedAt: Date.now()});
  if (await acknowledgeJob(failedJobId)) {
    state.jobId = null;
    try {
      await saveRecord({jobId: null, updatedAt: Date.now()});
    } catch (_error) {
      schedulePendingRelease();
    }
  } else {
    schedulePendingRelease();
  }
  showView("upload");
  showSelectedFile();
  showError(job.error || "Ошибка обработки");
}

async function resetForRetry(message, {submissionUnknown = false} = {}) {
  stopTimer();
  state.pollToken += 1;
  state.jobId = null;
  await saveRecord({
    jobId: null,
    status: submissionUnknown ? "submission_unknown" : "selected",
    submissionId: submissionUnknown ? state.record?.submissionId : null,
    updatedAt: Date.now(),
  });
  showView("upload");
  showSelectedFile();
  showError(submissionUnknown ? `${message}. Нажмите «Начать» для безопасного повтора.` : message);
}

async function acknowledgeJob(jobId) {
  if (!jobId) return true;
  try {
    const response = await fetch(`/api/v1/jobs/${jobId}`, {
      method: "DELETE",
      cache: "no-store",
    });
    return response.ok || response.status === 404;
  } catch (_error) {
    return false;
  }
}

async function releasePendingJob({allowUnknownSubmission = false} = {}) {
  const jobId = state.record?.jobId;
  if (!jobId) {
    if (["starting", "submission_unknown"].includes(state.record?.status)) {
      return allowUnknownSubmission;
    }
    return state.record?.status !== "processing";
  }
  if (["starting", "processing"].includes(state.record.status)) return false;
  if (!await acknowledgeJob(jobId)) return false;
  state.jobId = null;
  await saveRecord({jobId: null, updatedAt: Date.now()});
  return true;
}

function schedulePendingRelease() {
  if (state.releaseTimer) return;
  state.releaseTimer = window.setTimeout(async () => {
    state.releaseTimer = null;
    try {
      if (!await releasePendingJob()) schedulePendingRelease();
    } catch (error) {
      showError(`Не удалось очистить серверное задание: ${error.message}`);
      schedulePendingRelease();
    }
  }, 5000);
}

function showView(name) {
  ui.uploadView.classList.toggle("hidden", name !== "upload");
  ui.loadingView.classList.toggle("hidden", name !== "loading");
  ui.resultsView.classList.toggle("hidden", name !== "results");
}

function showSelectedFile() {
  const selected = Boolean(state.file);
  ui.prompt.classList.toggle("hidden", selected);
  ui.preview.classList.toggle("hidden", !selected);
  ui.start.classList.toggle("hidden", !selected);
  ui.start.disabled = state.starting;
  ui.discard.classList.toggle("hidden", !isUnknownSubmission());
}

function isUnknownSubmission() {
  return ["starting", "submission_unknown"].includes(state.record?.status) && !state.record?.jobId;
}

function setPreview(blob) {
  clearPreview();
  state.previewUrl = URL.createObjectURL(blob);
  ui.preview.src = state.previewUrl;
}

function clearPreview() {
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  ui.preview.src = "";
}

function updateSteps(stage) {
  const order = ["warmup", "ocr", "embedding", "matcher"];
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

function setLoadingStatus(message) {
  ui.loadingStatus.textContent = message;
}

function startTimer(startedAt = Date.now()) {
  stopTimer();
  state.startedAt = startedAt;
  updateTimer();
  state.timer = window.setInterval(updateTimer, 1000);
}

function stopTimer() {
  if (state.timer) window.clearInterval(state.timer);
  state.timer = null;
}

function updateTimer() {
  const seconds = Math.max(0, Math.floor((Date.now() - state.startedAt) / 1000));
  ui.elapsedTime.textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function renderResult() {
  const { stats } = state.result;
  setText("#metric-time", formatDuration(stats.duration_seconds));
  setText("#metric-cost", formatCost(stats.estimated_cost_usd));
  setText("#metric-tokens", formatNumber(stats.total_tokens));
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

async function goHome() {
  stopTimer();
  state.pollToken += 1;
  if (!await releasePendingJob()) {
    showError("Не удалось подтвердить удаление серверного задания. Повторите попытку.");
    return;
  }
  await deleteRecord();
  state.jobId = null;
  state.result = null;
  state.file = null;
  state.filename = null;
  state.record = null;
  clearPreview();
  ui.input.value = "";
  ui.preview.classList.add("hidden");
  ui.prompt.classList.remove("hidden");
  ui.start.classList.add("hidden");
  ui.discard.classList.add("hidden");
  ui.optimizationNote.classList.add("hidden");
  hideError();
  window.history.replaceState(null, "", "/");
  showView("upload");
}

async function discardUnknownSession() {
  if (!isUnknownSubmission()) return;
  const confirmed = window.confirm(
    "Удалить сохранённое изображение и забыть эту отправку? Если сервер успел принять задание, " +
    "оно останется в памяти до автоматического вытеснения.",
  );
  if (!confirmed) return;
  stopTimer();
  state.pollToken += 1;
  await deleteRecord();
  state.jobId = null;
  state.result = null;
  state.file = null;
  state.filename = null;
  state.record = null;
  window.sessionStorage.removeItem("labnorm_gemini_key");
  ui.apiKey.value = "";
  clearPreview();
  ui.input.value = "";
  ui.preview.classList.add("hidden");
  ui.prompt.classList.remove("hidden");
  ui.start.classList.add("hidden");
  ui.discard.classList.add("hidden");
  ui.optimizationNote.classList.add("hidden");
  hideError();
  showView("upload");
}

function downloadCsv() {
  const rows = state.result?.results || [];
  if (!rows.length) return;
  const fields = Object.keys(rows[0]);
  const csv = [fields, ...rows.map((row) => fields.map((field) => row[field]))]
    .map((row) => row.map(csvCell).join(","))
    .join("\n");
  const url = URL.createObjectURL(new Blob(["\ufeff", csv], {type: "text/csv;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = `labnorm-${new Date().toISOString().slice(0, 10)}.csv`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function csvCell(value) {
  let text = value == null ? "" : typeof value === "object" ? JSON.stringify(value) : String(value);
  if (/^\s*[=+\-@]/.test(text)) text = `'${text}`;
  return `"${text.replaceAll('"', '""')}"`;
}

function renderGeneration(stages) {
  ui.generationBody.innerHTML = stages.map((stage) => `<tr>
    <td>${escapeHtml(stage.name)}</td>
    <td><span class="cell-primary">${escapeHtml(stage.model)}</span>${stage.cache_hit ? '<span class="cell-secondary">кеш справочника</span>' : ""}</td>
    <td>${formatNumber(stage.usage.total_tokens)}</td>
    <td>${formatDuration(stage.duration_seconds)}</td>
    <td>${formatCost(stage.estimated_cost_usd)}</td>
  </tr>`).join("");
}

async function restoreSession() {
  state.record = await readRecord();
  const record = state.record;
  if (!record) return;
  state.jobId = record.jobId || null;
  state.filename = record.filename || null;
  state.result = record.result || null;
  if (record.jobId && record.status !== "processing" && !await releasePendingJob()) {
    schedulePendingRelease();
  }
  if (record.image) {
    state.file = record.image;
    setPreview(record.image);
    showOptimizationNote(
      record.originalSize || record.image.size,
      record.image.size,
      Boolean(record.optimized),
    );
  }

  if (record.status === "completed" && record.result) {
    renderResult();
    showView("results");
    return;
  }
  if (record.status === "processing" && record.jobId) {
    showView("loading");
    setLoadingStatus("Восстанавливаем статус обработки…");
    startTimer(record.startedAt || Date.now());
    state.pollToken += 1;
    await pollJob(state.pollToken);
    return;
  }
  showView("upload");
  showSelectedFile();
  if (["starting", "submission_unknown"].includes(record.status)) {
    showError("Предыдущая отправка была прервана. Нажмите «Начать» для безопасного повтора.");
  }
}

async function initialize() {
  ui.apiKey.disabled = true;
  ui.input.disabled = true;
  if (!await acquireSessionLock()) {
    blockConcurrentTab();
    return;
  }
  await restoreSession();
  state.sessionReady = true;
  ui.apiKey.disabled = false;
  ui.input.disabled = false;
}

function acquireSessionLock() {
  if (!navigator.locks) return Promise.resolve(true);
  return new Promise((resolve) => {
    navigator.locks.request(SESSION_LOCK, {ifAvailable: true}, (lock) => {
      resolve(Boolean(lock));
      if (!lock) return undefined;
      return new Promise((release) => {
        state.releaseSessionLock = release;
      });
    }).catch(() => resolve(false));
  });
}

function blockConcurrentTab() {
  ui.apiKey.disabled = true;
  ui.input.disabled = true;
  ui.start.disabled = true;
  ui.discard.disabled = true;
  showError("Приложение уже открыто в другой вкладке. Закройте её и обновите эту страницу.");
}

function openDatabase() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      if (!request.result.objectStoreNames.contains(STORE_NAME)) {
        request.result.createObjectStore(STORE_NAME, {keyPath: "id"});
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function saveRecord(changes) {
  const db = await openDatabase();
  const value = {id: ACTIVE_RECORD, ...(state.record || {}), ...changes};
  await new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, "readwrite");
    transaction.objectStore(STORE_NAME).put(value);
    transaction.oncomplete = resolve;
    transaction.onerror = () => reject(transaction.error);
    transaction.onabort = () => reject(transaction.error);
  });
  db.close();
  state.record = value;
}

async function readRecord() {
  const db = await openDatabase();
  const value = await new Promise((resolve, reject) => {
    const request = db.transaction(STORE_NAME, "readonly").objectStore(STORE_NAME).get(ACTIVE_RECORD);
    request.onsuccess = () => resolve(request.result || null);
    request.onerror = () => reject(request.error);
  });
  db.close();
  return value;
}

async function deleteRecord() {
  const db = await openDatabase();
  await new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, "readwrite");
    transaction.objectStore(STORE_NAME).delete(ACTIVE_RECORD);
    transaction.oncomplete = resolve;
    transaction.onerror = () => reject(transaction.error);
  });
  db.close();
}

async function responsePayload(response) {
  try {
    return await response.json();
  } catch (_error) {
    return {};
  }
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
function formatBytes(value) { return `${(value / 1024 / 1024).toFixed(1)} МБ`; }
function formatDuration(value) { return value < 60 ? `${value.toFixed(1)} с` : `${Math.floor(value / 60)} мин ${Math.round(value % 60)} с`; }
function formatCost(value) { return value == null ? "—" : `$${value < 0.01 ? value.toFixed(6) : value.toFixed(3)}`; }
function escapeHtml(value) { return String(value ?? "").replace(/[&<>'"]/g, (char) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;"}[char])); }
function showError(message) { ui.errorMessage.textContent = message; ui.error.classList.remove("hidden"); }
function hideError() { ui.error.classList.add("hidden"); }
function reportLocalError(error) { showError(`Ошибка локального хранилища: ${error.message}`); }

window.addEventListener("pagehide", (event) => {
  if (!event.persisted && state.releaseSessionLock) state.releaseSessionLock();
});
initialize().catch((error) => showError(`Не удалось восстановить локальную сессию: ${error.message}`));
