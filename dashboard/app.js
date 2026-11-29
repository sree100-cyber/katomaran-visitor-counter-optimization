const PAGE_SIZE = 25;

const elements = {
  uploadButton: document.querySelector("#upload-button"),
  videoInput: document.querySelector("#video-input"),
  uploadHelp: document.querySelector("#upload-help"),
  runPicker: document.querySelector("#run-picker"),
  statusPill: document.querySelector("#status-pill"),
  statusText: document.querySelector("#status-text"),
  runCaption: document.querySelector("#run-caption"),
  errorBanner: document.querySelector("#error-banner"),
  processingBanner: document.querySelector("#processing-banner"),
  processingMessage: document.querySelector("#processing-message"),
  processingElapsed: document.querySelector("#processing-elapsed"),
  sourceVideo: document.querySelector("#source-video"),
  detectionOverlay: document.querySelector("#detection-overlay"),
  videoEmpty: document.querySelector("#video-empty"),
  videoStage: document.querySelector("#video-stage"),
  visitorGallery: document.querySelector("#visitor-gallery"),
  visitorCountLabel: document.querySelector("#visitor-count-label"),
  eventTable: document.querySelector("#event-table"),
  eventCountLabel: document.querySelector("#event-count-label"),
  pageLabel: document.querySelector("#page-label"),
  footerRun: document.querySelector("#footer-run"),
  previousPage: document.querySelector("#previous-page"),
  nextPage: document.querySelector("#next-page"),
  fpsSpark: document.querySelector("#fps-spark"),
};

const state = {
  runId: null,
  results: null,
  offset: 0,
  busy: false,
  uploadPending: false,
  lastSourceUrl: null,
  lastRevision: null,
  clientError: null,
  refreshing: false,
};

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

function formatNumber(value, digits = 0) {
  const number = Number(value);
  return Number.isFinite(number)
    ? new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(number)
    : "—";
}

function formatSeconds(value) {
  const seconds = Number(value);
  if (!Number.isFinite(seconds)) return "—";
  if (seconds < 60) return `${seconds.toFixed(2)} s`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes}m ${(seconds % 60).toFixed(0)}s`;
}

async function requestJson(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status}).`);
  return payload;
}

function setStatus(status, message) {
  elements.statusPill.classList.remove("processing", "error");
  if (status === "processing" || status === "uploading") {
    elements.statusPill.classList.add("processing");
    elements.statusText.textContent = status === "uploading" ? "Uploading" : "Processing";
  } else if (status === "error") {
    elements.statusPill.classList.add("error");
    elements.statusText.textContent = "Error";
  } else if (status === "complete") {
    elements.statusText.textContent = "Complete";
  } else {
    elements.statusText.textContent = "Ready";
  }
  elements.processingBanner.hidden = status !== "processing" && status !== "uploading";
  elements.processingMessage.textContent = message || (status === "uploading" ? "Uploading video…" : "Processing video…");
}

function updateRunPicker(runs, activeRunId) {
  const currentId = state.runId;
  const options = [...runs];
  if (activeRunId && !options.some((run) => run.run_id === activeRunId)) {
    options.unshift({ run_id: activeRunId, label: `${activeRunId} · processing` });
  }
  elements.runPicker.replaceChildren();
  if (!options.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No runs yet";
    elements.runPicker.append(option);
    state.runId = null;
    return;
  }
  for (const run of options) {
    const option = document.createElement("option");
    option.value = run.run_id;
    const date = run.modified ? new Date(run.modified * 1000).toLocaleDateString() : "";
    option.textContent = `${run.label || run.run_id}${date ? ` · ${date}` : ""}`;
    elements.runPicker.append(option);
  }
  const selected = options.some((run) => run.run_id === currentId) ? currentId : (activeRunId || options[0].run_id);
  elements.runPicker.value = selected;
  state.runId = selected;
}

function drawFpsSpark(values) {
  elements.fpsSpark.replaceChildren();
  if (!Array.isArray(values) || !values.length) {
    elements.fpsSpark.setAttribute("aria-label", "Throughput segments are not available for this run");
    return;
  }
  const maximum = Math.max(...values.map(Number).filter(Number.isFinite), 0);
  for (const value of values) {
    const bar = document.createElement("i");
    const amount = Number(value);
    bar.style.height = `${maximum > 0 && Number.isFinite(amount) ? Math.max(8, amount / maximum * 100) : 8}%`;
    bar.title = `${formatNumber(amount, 2)} FPS`;
    elements.fpsSpark.append(bar);
  }
  elements.fpsSpark.setAttribute("aria-label", `Throughput across ${values.length} run segments`);
}

function renderMetrics(metrics = {}) {
  document.querySelector("#metric-fps").textContent = metrics.fps == null ? "—" : formatNumber(metrics.fps, 2);
  document.querySelector("#metric-p50").textContent = metrics.latency_ms_p50 == null ? "—" : `${formatNumber(metrics.latency_ms_p50, 1)} ms`;
  document.querySelector("#metric-p95").textContent = metrics.latency_ms_p95 == null ? "—" : `${formatNumber(metrics.latency_ms_p95, 1)} ms`;
  document.querySelector("#metric-time").textContent = metrics.wall_s == null ? "—" : formatSeconds(metrics.wall_s);
  const ram = metrics.peak_ram_mb ?? metrics.peak_rss_mb;
  document.querySelector("#metric-ram").textContent = ram == null ? "Not recorded" : `${formatNumber(ram, 1)} MB`;
  drawFpsSpark(metrics.fps_by_tenth);
}

function updateVideo(results) {
  const url = results.source_url || null;
  elements.videoEmpty.hidden = Boolean(url);
  elements.sourceVideo.hidden = !url;
  elements.detectionOverlay.hidden = !url;
  if (url && state.lastSourceUrl !== url) {
    state.lastSourceUrl = url;
    elements.sourceVideo.src = url;
    elements.sourceVideo.load();
  } else if (!url && state.lastSourceUrl) {
    state.lastSourceUrl = null;
    elements.sourceVideo.removeAttribute("src");
    elements.sourceVideo.load();
  }
  drawDetections();
}

function drawDetections() {
  const canvas = elements.detectionOverlay;
  const video = elements.sourceVideo;
  const results = state.results;
  if (!canvas || canvas.hidden || !results || !video.videoWidth || !video.videoHeight) return;

  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(rect.width * ratio);
  const height = Math.round(rect.height * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }

  const context = canvas.getContext("2d");
  context.clearRect(0, 0, width, height);
  const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
  const offsetX = (width - video.videoWidth * scale) / 2;
  const offsetY = (height - video.videoHeight * scale) / 2;
  const active = (results.detections || results.events).filter((event) =>
    Math.abs(Number(event.video_time_s) - video.currentTime) <= 0.8 && Array.isArray(event.bbox) && event.bbox.length === 4
  );
  context.font = `${Math.max(11, 12 * ratio)}px ui-sans-serif, sans-serif`;
  context.lineWidth = Math.max(2, 2 * ratio);

  for (const event of active) {
    const [x1, y1, x2, y2] = event.bbox.map(Number);
    const x = offsetX + x1 * scale;
    const y = offsetY + y1 * scale;
    const boxWidth = (x2 - x1) * scale;
    const boxHeight = (y2 - y1) * scale;
    if (![x, y, boxWidth, boxHeight].every(Number.isFinite) || boxWidth <= 0 || boxHeight <= 0) continue;
    const entry = event.event === "entry";
    context.strokeStyle = entry ? "#42e3b4" : "#f2b854";
    context.fillStyle = entry ? "rgba(19, 151, 117, .9)" : "rgba(174, 116, 28, .92)";
    context.strokeRect(x, y, boxWidth, boxHeight);
    const label = `ID ${event.face_id} · ${String(event.event).toUpperCase()}`;
    const labelWidth = context.measureText(label).width + 12 * ratio;
    const labelHeight = 22 * ratio;
    const labelY = Math.max(offsetY, y - labelHeight);
    context.fillRect(x, labelY, labelWidth, labelHeight);
    context.fillStyle = "#fff";
    context.fillText(label, x + 6 * ratio, labelY + 15 * ratio);
  }
}

function cropMarkup(event, label, style) {
  if (!event || !event.crop_url) {
    return `<div class="visitor-crop ${style}"><span class="crop-placeholder">◉</span><span class="crop-label">${label}</span></div>`;
  }
  return `<a class="visitor-crop ${style}" href="${escapeHtml(event.crop_url)}" target="_blank" rel="noopener">
    <img src="${escapeHtml(event.crop_url)}" loading="lazy" alt="${label} crop for visitor ${escapeHtml(event.face_id)}">
    <span class="crop-label">${label}</span>
  </a>`;
}

function renderVisitors(visitors = []) {
  elements.visitorCountLabel.textContent = `${formatNumber(visitors.length)} ${visitors.length === 1 ? "visitor" : "visitors"}`;
  if (!visitors.length) {
    elements.visitorGallery.innerHTML = '<div class="empty-state">No recognized visitor crops are available for this run.</div>';
    return;
  }
  elements.visitorGallery.innerHTML = visitors.map((visitor) => `
    <article class="visitor-card">
      <div class="visitor-crops">
        ${cropMarkup(visitor.entry, "Entry", "entry-crop")}
        ${cropMarkup(visitor.exit, "Exit", "exit-crop")}
        <span class="visitor-id">VISITOR ${escapeHtml(visitor.face_id)}</span>
      </div>
      <div class="visitor-meta">
        <strong>Visitor ${escapeHtml(visitor.face_id)}</strong>
        <div class="visitor-events">
          <span class="visitor-event-link entry-link">${formatNumber(visitor.entry_count)} ${visitor.entry_count === 1 ? "entry" : "entries"}</span>
          <span class="visitor-event-link exit-link">${formatNumber(visitor.exit_count)} ${visitor.exit_count === 1 ? "exit" : "exits"}</span>
        </div>
      </div>
    </article>
  `).join("");
}

function renderEvents(results) {
  const events = results.events || [];
  const total = results.summary?.events || 0;
  elements.eventCountLabel.textContent = `${formatNumber(total)} ${total === 1 ? "event" : "events"}`;
  if (!events.length) {
    elements.eventTable.innerHTML = '<tr><td class="table-empty" colspan="5">No events have been recorded for this run yet.</td></tr>';
  } else {
    elements.eventTable.innerHTML = events.map((event) => {
      const eventType = event.event === "entry" ? "entry" : "exit";
      const bbox = Array.isArray(event.bbox) ? event.bbox.join(", ") : "—";
      const crop = event.crop_url
        ? `<a href="${escapeHtml(event.crop_url)}" target="_blank" rel="noopener"><img class="crop-thumb" src="${escapeHtml(event.crop_url)}" loading="lazy" alt="${eventType} crop for visitor ${escapeHtml(event.face_id)}"></a>`
        : "—";
      return `<tr>
        <td class="visitor-cell">ID ${escapeHtml(event.face_id)}</td>
        <td><span class="event-badge event-${eventType}">${eventType}</span></td>
        <td class="time-cell">${formatSeconds(event.video_time_s)}</td>
        <td class="bbox-cell">[${escapeHtml(bbox)}]</td>
        <td>${crop}</td>
      </tr>`;
    }).join("");
  }
  const start = total ? results.event_offset + 1 : 0;
  const end = Math.min(results.event_offset + events.length, total);
  elements.pageLabel.textContent = total ? `Showing ${formatNumber(start)}–${formatNumber(end)} of ${formatNumber(total)}` : "No events";
  elements.previousPage.disabled = results.event_offset <= 0;
  elements.nextPage.disabled = results.event_offset + events.length >= total;
}

function renderResults(results) {
  state.results = results;
  const summary = results.summary || {};
  document.querySelector("#kpi-visitors").textContent = formatNumber(summary.visitors);
  document.querySelector("#kpi-entries").textContent = formatNumber(summary.entries);
  document.querySelector("#kpi-exits").textContent = formatNumber(summary.exits);
  document.querySelector("#kpi-occupancy").textContent = formatNumber(summary.occupancy);
  renderMetrics(results.metrics);
  renderVisitors(results.visitors);
  renderEvents(results);
  updateVideo({ ...results, source_url: state.busy ? null : results.source_url });
  const videoLabel = results.video_name || results.run_id;
  elements.runCaption.textContent = videoLabel ? `${videoLabel} · ${formatNumber(summary.events)} events` : "No run selected";
  elements.footerRun.textContent = results.output_dir ? `Output · ${results.output_dir}` : "Local processing · no demo data";
}

async function refreshResults() {
  if (!state.runId) {
    state.results = null;
    state.lastRevision = null;
    renderResults({ summary: {}, metrics: {}, visitors: [], events: [], event_offset: 0, run_id: null });
    return true;
  }
  const url = `/api/results/${encodeURIComponent(state.runId)}?offset=${state.offset}&limit=${PAGE_SIZE}`;
  try {
    const results = await requestJson(url);
    renderResults(results);
    return true;
  } catch (error) {
    if (!state.busy && !state.uploadPending) {
      elements.errorBanner.textContent = error.message;
      elements.errorBanner.hidden = false;
    }
    return false;
  }
}

async function refreshStatus() {
  if (state.refreshing) return;
  state.refreshing = true;
  try {
    const status = await requestJson("/api/status");
    state.busy = status.status === "processing" || status.status === "uploading";
    elements.uploadButton.disabled = state.busy || state.uploadPending;
    setStatus(state.clientError ? "error" : status.status, state.clientError || status.message);
    elements.processingElapsed.textContent = status.elapsed_s == null ? "" : `${formatNumber(status.elapsed_s, 1)} s elapsed`;
    if (state.busy && status.peak_ram_mb > 0) {
      document.querySelector("#metric-ram").textContent = `${formatNumber(status.peak_ram_mb, 1)} MB · live`;
    }

    if (status.status === "error") {
      const details = [status.message, status.error, ...(status.log || []).slice(-3)].filter(Boolean);
      elements.errorBanner.textContent = details.join(" ");
      elements.errorBanner.hidden = false;
    } else if (state.clientError) {
      elements.errorBanner.textContent = state.clientError;
      elements.errorBanner.hidden = false;
    } else {
      elements.errorBanner.hidden = true;
    }

    if (status.run_id && state.busy && state.runId !== status.run_id) {
      state.runId = status.run_id;
      state.offset = 0;
    }
    updateRunPicker(status.runs || [], state.busy ? status.run_id : null);
    if (!state.runId && status.runs?.length) {
      state.runId = status.runs[0].run_id;
      elements.runPicker.value = state.runId;
    }
    if (status.status === "complete" && status.run_id === state.runId) {
      elements.uploadHelp.textContent = "Run complete. Upload another video or review the saved results.";
    }
    const selectedRun = (status.runs || []).find((run) => run.run_id === state.runId);
    const revision = state.runId === status.run_id
      ? status.result_revision
      : selectedRun?.revision;
    if (
      !state.results
      || state.results.run_id !== state.runId
      || (revision && revision !== state.lastRevision)
    ) {
      const loaded = await refreshResults();
      if (loaded) state.lastRevision = revision || null;
    }
  } catch (error) {
    elements.errorBanner.textContent = `Dashboard connection error: ${error.message}`;
    elements.errorBanner.hidden = false;
  } finally {
    state.refreshing = false;
  }
}

async function uploadSelectedVideo(file) {
  if (!file) return;
  if (state.busy) {
    elements.errorBanner.textContent = "Wait for the current video to finish before starting another run.";
    elements.errorBanner.hidden = false;
    return;
  }
  state.uploadPending = true;
  state.clientError = null;
  state.lastRevision = null;
  elements.uploadButton.disabled = true;
  elements.errorBanner.hidden = true;
  elements.uploadHelp.textContent = `Uploading ${file.name}…`;
  setStatus("uploading", `Uploading ${file.name}`);
  try {
    const response = await requestJson("/api/process", {
      method: "POST",
      headers: {
        "Content-Type": file.type || "application/octet-stream",
        "X-File-Name": encodeURIComponent(file.name),
      },
      body: file,
    });
    state.runId = response.run_id;
    state.offset = 0;
    state.busy = true;
    elements.uploadHelp.textContent = `Processing ${file.name} with the existing pipeline…`;
  } catch (error) {
    state.clientError = error.message;
    elements.errorBanner.textContent = error.message;
    elements.errorBanner.hidden = false;
    elements.uploadHelp.textContent = "Choose a supported video file to run the existing pipeline locally.";
    setStatus("error", error.message);
  } finally {
    state.uploadPending = false;
    elements.uploadButton.disabled = state.busy;
    elements.videoInput.value = "";
    await refreshStatus();
  }
}

elements.uploadButton.addEventListener("click", () => elements.videoInput.click());
elements.videoInput.addEventListener("change", (event) => uploadSelectedVideo(event.target.files?.[0]));
elements.runPicker.addEventListener("change", () => {
  state.runId = elements.runPicker.value || null;
  state.offset = 0;
  state.lastRevision = null;
  refreshResults();
});
elements.previousPage.addEventListener("click", () => {
  state.offset = Math.max(0, state.offset - PAGE_SIZE);
  refreshResults();
});
elements.nextPage.addEventListener("click", () => {
  state.offset += PAGE_SIZE;
  refreshResults();
});
elements.sourceVideo.addEventListener("timeupdate", drawDetections);
elements.sourceVideo.addEventListener("seeked", drawDetections);
elements.sourceVideo.addEventListener("loadedmetadata", drawDetections);
window.addEventListener("resize", drawDetections);
for (const link of document.querySelectorAll(".nav-link")) {
  link.addEventListener("click", () => {
    document.querySelectorAll(".nav-link").forEach((item) => item.classList.remove("active"));
    link.classList.add("active");
  });
}

refreshStatus();
window.setInterval(refreshStatus, 1500);
