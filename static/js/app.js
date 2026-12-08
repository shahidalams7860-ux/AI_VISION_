'use strict';

const state = {
  currentView: 'home',
  currentMode: 'image',
  authToken: null,
  currentUser: null,
  webcamStream: null,
  animationFrameId: null,
  isAnalyzing: false,
  isAnalyzingFrame: false,
  isFrozenFrame: false,
  settings: {
    confidence_threshold: 0.5,
  },
  library: [],
  faces: [],
  fpsCounter: 0,
  lastResults: null,
  lastFrameTime: 0,
  lastBackendCallTime: 0,
  fpsFrameCount: 0,
  fpsLastTimestamp: 0,
  selectedDeviceId: null,
  pendingFaceName: null,
};

const TARGET_FRAME_INTERVAL_MS = 1000 / 30;
const BACKEND_POLL_INTERVAL_MS = 150;
const LIVE_FRAME_MAX_WIDTH = 640;
const LIVE_FRAME_JPEG_QUALITY = 0.7;
const BUILTIN_CAMERA_REGEX = /Integrated|HD Webcam|FaceTime|Built-in/i;

function $(selector, root = document) {
  return root.querySelector(selector);
}

function $$(selector, root = document) {
  return Array.from(root.querySelectorAll(selector));
}

function getEl(...selectors) {
  for (const selector of selectors) {
    const el = document.querySelector(selector);
    if (el) return el;
  }
  return null;
}

function sanitizeHTML(str) {
  if (str === null || str === undefined) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatTimestamp(ts) {
  if (!ts) return 'Unknown date';
  let date;
  if (typeof ts === 'number') {
    date = new Date(ts < 1e12 ? ts * 1000 : ts);
  } else if (/^\d+(\.\d+)?$/.test(String(ts))) {
    const num = Number(ts);
    date = new Date(num < 1e12 ? num * 1000 : num);
  } else {
    date = new Date(ts);
  }
  if (Number.isNaN(date.getTime())) return String(ts);
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function showNotification(message, type = 'info') {
  let container = getEl('#toastContainer', '.toast-container', '#notifications');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toastContainer';
    container.style.cssText = [
      'position: fixed',
      'top: 20px',
      'right: 20px',
      'z-index: 9999',
      'display: flex',
      'flex-direction: column',
      'gap: 10px',
      'pointer-events: none',
    ].join(';');
    document.body.appendChild(container);
  }

  const accentMap = {
    success: 'rgba(16, 185, 129, 0.85)',
    error: 'rgba(239, 68, 68, 0.85)',
    warning: 'rgba(245, 158, 11, 0.85)',
    info: 'rgba(59, 130, 246, 0.85)',
  };

  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.setAttribute('role', 'status');
  toast.style.cssText = [
    'pointer-events: auto',
    'min-width: 240px',
    'max-width: 380px',
    'padding: 12px 16px',
    'border-radius: 12px',
    'background: rgba(17, 24, 39, 0.78)',
    'backdrop-filter: blur(16px)',
    '-webkit-backdrop-filter: blur(16px)',
    `border: 1px solid ${accentMap[type] || accentMap.info}`,
    'box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35)',
    'color: #f9fafb',
    'font-size: 0.9rem',
    'line-height: 1.4',
    'opacity: 0',
    'transform: translateY(-8px)',
    'transition: opacity 0.25s ease, transform 0.25s ease',
  ].join(';');
  toast.textContent = String(message || '');

  container.appendChild(toast);
  requestAnimationFrame(() => {
    toast.style.opacity = '1';
    toast.style.transform = 'translateY(0)';
  });

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateY(-8px)';
    setTimeout(() => {
      if (toast.parentNode) toast.parentNode.removeChild(toast);
    }, 260);
  }, 3500);
}

async function apiCall(url, options = {}) {
  const headers = new Headers(options.headers || {});

  if (state.authToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${state.authToken}`);
  }

  let body = options.body;
  if (body && !(body instanceof FormData) && typeof body === 'object') {
    if (!headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    body = JSON.stringify(body);
  }

  const fetchOptions = {
    ...options,
    headers,
    body,
  };

  let response;
  try {
    response = await fetch(url, fetchOptions);
  } catch (networkErr) {
    const err = new Error(networkErr.message || 'Network request failed');
    err.cause = networkErr;
    throw err;
  }

  const contentType = response.headers.get('content-type') || '';
  let data = null;
  if (contentType.includes('application/json')) {
    try {
      data = await response.json();
    } catch (_) {
      data = null;
    }
  } else {
    const text = await response.text().catch(() => '');
    try {
      data = text ? JSON.parse(text) : null;
    } catch (_) {
      data = { message: text };
    }
  }

  if (!response.ok) {
    if (response.status === 401 && state.authToken) {
      clearAuthState();
      updateAuthUI();
    }
    const errMsg =
      (data && (data.detail || data.error || data.message)) ||
      `Request failed with status ${response.status}`;
    const err = new Error(errMsg);
    err.status = response.status;
    err.data = data;
    throw err;
  }

  return data || {};
}

function drawBoundingBoxes(canvas, boxes) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!Array.isArray(boxes) || boxes.length === 0) return;

  const threshold = Number(state.settings?.confidence_threshold ?? 0);

  boxes.forEach((item) => {
    if (!item || !Array.isArray(item.box) || item.box.length < 4) return;
    const rawConf = typeof item.confidence === 'number' ? item.confidence : null;
    const normConf = rawConf !== null && rawConf > 1 ? rawConf / 100 : rawConf;
    if (normConf !== null && normConf < threshold) return;

    let [x1, y1, x2, y2] = item.box.map(Number);
    if ([x1, y1, x2, y2].some((v) => Number.isNaN(v))) return;

    if (
      Math.max(x1, y1, x2, y2) <= 1.0 &&
      Math.min(x1, y1, x2, y2) >= 0 &&
      (x2 > 0 || y2 > 0)
    ) {
      x1 *= canvas.width;
      x2 *= canvas.width;
      y1 *= canvas.height;
      y2 *= canvas.height;
    }

    const width = Math.max(1, x2 - x1);
    const height = Math.max(1, y2 - y1);

    ctx.save();
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x1, y1, width, height);

    const confPct =
      rawConf !== null
        ? ` ${rawConf <= 1 ? Math.round(rawConf * 100) : Math.round(rawConf)}%`
        : '';
    const labelText = `${item.label || 'Object'}${confPct}`;

    ctx.font = '600 13px Inter, system-ui, -apple-system, sans-serif';
    const textMetrics = ctx.measureText(labelText);
    const paddingX = 6;
    const boxHeight = 22;
    const boxWidth = textMetrics.width + paddingX * 2;
    const labelY = y1 >= boxHeight + 2 ? y1 - boxHeight - 2 : y1 + 2;
    const labelX = Math.max(0, Math.min(x1, canvas.width - boxWidth));

    ctx.fillStyle = 'rgba(245, 158, 11, 0.92)';
    ctx.fillRect(labelX, labelY, boxWidth, boxHeight);

    ctx.fillStyle = '#111827';
    ctx.textBaseline = 'middle';
    ctx.fillText(labelText, labelX + paddingX, labelY + boxHeight / 2);
    ctx.restore();
  });
}

function normalizeFaceBoxes(faces) {
  if (!Array.isArray(faces)) return [];
  return faces
    .filter((f) => f && Array.isArray(f.box) && f.box.length >= 4)
    .map((f) => {
      const [x, y, w, h] = f.box.map(Number);
      return {
        label: f.name || 'Face',
        confidence: f.confidence,
        box: [x, y, x + w, y + h],
      };
    });
}

function getViewportElements() {
  return {
    video: getEl('#webcamVideo', '#videoElement', 'video'),
    previewImage: getEl('#previewImage', '#uploadedImage', '#imagePreview'),
    overlayCanvas: getEl('#overlayCanvas', '.overlay-canvas'),
    hiddenCanvas: getEl('#captureCanvas', '#hiddenCanvas'),
    cameraSelect: getEl('#cameraSelect', '.camera-select'),
    fpsCounterEl: getEl('#fpsCounter', '#fpsDisplay', '.fps-counter'),
    placeholder: getEl('#viewportPlaceholder', '.viewport-placeholder'),
  };
}

function ensureHiddenCanvas() {
  let { hiddenCanvas } = getViewportElements();
  if (!hiddenCanvas) {
    hiddenCanvas = document.createElement('canvas');
    hiddenCanvas.id = 'captureCanvas';
    hiddenCanvas.style.display = 'none';
    document.body.appendChild(hiddenCanvas);
  }
  return hiddenCanvas;
}

function syncOverlayCanvas(width, height) {
  const { overlayCanvas } = getViewportElements();
  if (!overlayCanvas || !width || !height) return;
  if (overlayCanvas.width !== width || overlayCanvas.height !== height) {
    overlayCanvas.width = width;
    overlayCanvas.height = height;
  }
}

function switchView(viewName) {
  if (!viewName) return;
  state.currentView = viewName;

  const views = $$('.tab-view, .view');
  views.forEach((viewEl) => {
    const targetName =
      viewEl.dataset.view ||
      (viewEl.id ? viewEl.id.replace(/^view-/, '').replace(/View$/, '') : '');
    const isMatch = targetName.toLowerCase() === viewName.toLowerCase();
    viewEl.classList.toggle('active', isMatch);
    viewEl.hidden = !isMatch;
    if (isMatch) {
      viewEl.style.display = '';
    } else {
      viewEl.style.display = 'none';
    }
  });

  const navLinks = $$('.nav-tab, .nav-link');
  navLinks.forEach((link) => {
    const linkView =
      link.dataset.tab ||
      link.dataset.view ||
      (link.getAttribute('href') || '').replace(/^#/, '') ||
      link.textContent.trim().toLowerCase();
    const active = linkView.toLowerCase() === viewName.toLowerCase();
    link.classList.toggle('active', active);
    if (active) {
      link.setAttribute('aria-current', 'page');
    } else {
      link.removeAttribute('aria-current');
    }
  });

  if (viewName === 'home') {
    loadHomeOverview();
  } else if (viewName === 'library') {
    loadLibrary();
    loadFaces();
  } else if (viewName === 'settings') {
    loadSettings();
  } else if (viewName === 'profile') {
    if (state.authToken) {
      loadProfile();
    } else {
      updateAuthUI();
    }
  }
}

function switchMode(modeName) {
  if (!modeName) return;
  state.currentMode = modeName;

  const dockItems = $$('.dock-btn, .dock-item');
  dockItems.forEach((item) => {
    const itemMode = item.dataset.mode || item.textContent.trim().toLowerCase();
    const active = itemMode.toLowerCase() === modeName.toLowerCase();
    item.classList.toggle('active', active);
    item.setAttribute('aria-pressed', active ? 'true' : 'false');
  });

  const modeLabel = getEl('#activeModeLabel');
  if (modeLabel) {
    modeLabel.textContent = `${modeName.charAt(0).toUpperCase() + modeName.slice(1)} Mode`;
  }

  if (modeName === 'webcam') {
    startCamera(state.selectedDeviceId);
  } else {
    stopCamera();
  }
}

async function populateCameraList() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
    return [];
  }
  const devices = await navigator.mediaDevices.enumerateDevices();
  const videoInputs = devices.filter((d) => d.kind === 'videoinput');
  const { cameraSelect } = getViewportElements();

  if (cameraSelect) {
    const previousValue = cameraSelect.value || state.selectedDeviceId;
    cameraSelect.innerHTML = '';

    videoInputs.forEach((device, idx) => {
      const option = document.createElement('option');
      option.value = device.deviceId;
      option.textContent = device.label || `Camera ${idx + 1}`;
      cameraSelect.appendChild(option);
    });

    if (previousValue && videoInputs.some((d) => d.deviceId === previousValue)) {
      cameraSelect.value = previousValue;
    } else {
      const preferred = videoInputs.find((d) => BUILTIN_CAMERA_REGEX.test(d.label || ''));
      if (preferred) {
        cameraSelect.value = preferred.deviceId;
      }
    }
  }

  return videoInputs;
}

async function startCamera(requestedDeviceId = null) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showNotification('Webcam API is not supported in this browser.', 'error');
    return;
  }

  stopCamera();

  const { video, previewImage, placeholder } = getViewportElements();

  try {
    let videoInputs = await populateCameraList();
    let targetDeviceId = requestedDeviceId || state.selectedDeviceId;

    if (!targetDeviceId && videoInputs.length > 0) {
      const preferred = videoInputs.find((d) => BUILTIN_CAMERA_REGEX.test(d.label || ''));
      if (preferred) {
        targetDeviceId = preferred.deviceId;
      }
    }

    const constraints = {
      video: targetDeviceId
        ? {
            deviceId: { exact: targetDeviceId },
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30, max: 30 },
          }
        : {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30, max: 30 },
          },
      audio: false,
    };

    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    state.webcamStream = stream;

    const activeTrack = stream.getVideoTracks()[0];
    const activeSettings = activeTrack && activeTrack.getSettings ? activeTrack.getSettings() : {};
    if (activeSettings.deviceId) {
      state.selectedDeviceId = activeSettings.deviceId;
    }

    videoInputs = await populateCameraList();
    if (!requestedDeviceId && videoInputs.length > 1) {
      const preferred = videoInputs.find((d) => BUILTIN_CAMERA_REGEX.test(d.label || ''));
      if (preferred && preferred.deviceId && preferred.deviceId !== state.selectedDeviceId) {
        state.selectedDeviceId = preferred.deviceId;
        await startCamera(preferred.deviceId);
        return;
      }
    }

    const { cameraSelect } = getViewportElements();
    if (cameraSelect && state.selectedDeviceId) {
      cameraSelect.value = state.selectedDeviceId;
    }

    if (previewImage) {
      previewImage.style.display = 'none';
      previewImage.hidden = true;
    }
    if (placeholder) {
      placeholder.style.display = 'none';
      placeholder.hidden = true;
    }
    if (video) {
      video.srcObject = stream;
      video.style.display = '';
      video.hidden = false;
      await video.play().catch(() => {});
      syncOverlayCanvas(video.videoWidth || 640, video.videoHeight || 480);
    }

    state.lastResults = null;
    state.isFrozenFrame = false;
    state.isAnalyzingFrame = false;
    state.lastFrameTime = 0;
    state.lastBackendCallTime = 0;
    state.fpsFrameCount = 0;
    state.fpsLastTimestamp = performance.now();
    state.animationFrameId = requestAnimationFrame(renderLoop);
  } catch (err) {
    showNotification(`Unable to start camera: ${err.message}`, 'error');
  }
}

function stopCamera() {
  if (state.animationFrameId !== null) {
    cancelAnimationFrame(state.animationFrameId);
    state.animationFrameId = null;
  }

  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach((track) => track.stop());
    state.webcamStream = null;
  }

  const { video, overlayCanvas, fpsCounterEl } = getViewportElements();
  if (video) {
    video.pause();
    video.srcObject = null;
    video.style.display = 'none';
    video.hidden = true;
  }

  if (overlayCanvas) {
    const ctx = overlayCanvas.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  }

  state.fpsCounter = 0;
  if (fpsCounterEl) {
    fpsCounterEl.textContent = '0 FPS';
  }
}

function renderLoop(timestamp) {
  if (!state.webcamStream || state.currentMode !== 'webcam' || state.isFrozenFrame) {
    return;
  }

  state.animationFrameId = requestAnimationFrame(renderLoop);

  if (state.lastFrameTime && timestamp - state.lastFrameTime < TARGET_FRAME_INTERVAL_MS) {
    return;
  }
  state.lastFrameTime = timestamp;

  try {
    const { video, overlayCanvas, fpsCounterEl } = getViewportElements();
    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      return;
    }

    const targetWidth = Math.min(LIVE_FRAME_MAX_WIDTH, video.videoWidth);
    const targetHeight = Math.max(
      1,
      Math.round(video.videoHeight * (targetWidth / video.videoWidth))
    );

    const hiddenCanvas = ensureHiddenCanvas();
    if (hiddenCanvas.width !== targetWidth || hiddenCanvas.height !== targetHeight) {
      hiddenCanvas.width = targetWidth;
      hiddenCanvas.height = targetHeight;
    }
    syncOverlayCanvas(targetWidth, targetHeight);

    const hiddenCtx = hiddenCanvas.getContext('2d');
    if (hiddenCtx) {
      hiddenCtx.drawImage(video, 0, 0, targetWidth, targetHeight);
    }

    if (overlayCanvas) {
      const boxes =
        (state.lastResults &&
          (state.lastResults.boxes && state.lastResults.boxes.length > 0
            ? state.lastResults.boxes
            : normalizeFaceBoxes(state.lastResults.faces))) ||
        [];
      drawBoundingBoxes(overlayCanvas, boxes);
    }

    state.fpsFrameCount += 1;
    if (!state.fpsLastTimestamp) {
      state.fpsLastTimestamp = timestamp;
    }
    const elapsed = timestamp - state.fpsLastTimestamp;
    if (elapsed >= 500) {
      state.fpsCounter = Math.min(30, Math.round((state.fpsFrameCount * 1000) / elapsed));
      state.fpsFrameCount = 0;
      state.fpsLastTimestamp = timestamp;
      if (fpsCounterEl) {
        fpsCounterEl.textContent = `${state.fpsCounter} FPS`;
      }
    }

    if (
      !state.isAnalyzing &&
      !state.isAnalyzingFrame &&
      performance.now() - state.lastBackendCallTime >= BACKEND_POLL_INTERVAL_MS
    ) {
      state.lastBackendCallTime = performance.now();
      const frameDataUrl = hiddenCanvas.toDataURL('image/jpeg', LIVE_FRAME_JPEG_QUALITY);
      const liveMode =
        state.currentMode === 'webcam' || state.currentMode === 'image'
          ? 'object'
          : state.currentMode;

      state.isAnalyzingFrame = true;
      apiCall('/api/analyze/webcam', {
        method: 'POST',
        body: {
          image: frameDataUrl,
          mode: liveMode,
          deep_analyze: false,
        },
      })
        .then((data) => {
          if (!state.webcamStream || state.currentMode !== 'webcam' || state.isFrozenFrame) return;
          state.lastResults = data;
          updateResults(data);
        })
        .catch((err) => {
          console.debug('Transient webcam frame error (continuing loop):', err?.message || err);
        })
        .finally(() => {
          state.isAnalyzingFrame = false;
          state.lastBackendCallTime = performance.now();
        });
    }
  } catch (loopErr) {
    console.debug('Webcam renderLoop frame skipped:', loopErr?.message || loopErr);
  }
}

async function handleImageUpload(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    showNotification('Please select a valid image file.', 'warning');
    return;
  }

  stopCamera();

  const { previewImage, overlayCanvas, placeholder } = getViewportElements();
  const objectUrl = URL.createObjectURL(file);

  if (placeholder) {
    placeholder.style.display = 'none';
    placeholder.hidden = true;
  }

  if (previewImage) {
    previewImage.onload = () => {
      syncOverlayCanvas(
        previewImage.naturalWidth || previewImage.width || 640,
        previewImage.naturalHeight || previewImage.height || 480
      );
      if (state.lastResults) {
        const boxes =
          state.lastResults.boxes && state.lastResults.boxes.length > 0
            ? state.lastResults.boxes
            : normalizeFaceBoxes(state.lastResults.faces);
        drawBoundingBoxes(overlayCanvas, boxes);
      }
      URL.revokeObjectURL(objectUrl);
    };
    previewImage.src = objectUrl;
    previewImage.style.display = '';
    previewImage.hidden = false;
  }

  if (overlayCanvas) {
    const ctx = overlayCanvas.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  }

  const analysisMode = state.currentMode === 'webcam' ? 'image' : state.currentMode;
  const formData = new FormData();
  formData.append('file', file);
  formData.append('mode', analysisMode);

  setAnalyzingState(true);
  try {
    const data = await apiCall('/api/analyze', {
      method: 'POST',
      body: formData,
    });
    state.lastResults = data;
    updateResults(data);
    showNotification('Image analysis complete.', 'success');
  } catch (err) {
    showNotification(`Analysis failed: ${err.message}`, 'error');
  } finally {
    setAnalyzingState(false);
  }
}

async function captureAndDeepAnalyze(freezeFrame = false) {
  const { video, previewImage } = getViewportElements();
  const hiddenCanvas = ensureHiddenCanvas();
  const ctx = hiddenCanvas.getContext('2d');
  if (!ctx) return;

  if (state.webcamStream && video && video.readyState >= 2 && video.videoWidth) {
    const targetWidth = Math.min(1024, video.videoWidth);
    const targetHeight = Math.max(1, Math.round(video.videoHeight * (targetWidth / video.videoWidth)));
    hiddenCanvas.width = targetWidth;
    hiddenCanvas.height = targetHeight;
    ctx.drawImage(video, 0, 0, targetWidth, targetHeight);
    syncOverlayCanvas(targetWidth, targetHeight);

    if (freezeFrame) {
      state.isFrozenFrame = true;
      const frozenUrl = hiddenCanvas.toDataURL('image/jpeg', 0.9);
      if (previewImage) {
        previewImage.src = frozenUrl;
        previewImage.style.display = '';
        previewImage.hidden = false;
      }
      video.style.display = 'none';
      video.hidden = true;
    }
  } else if (previewImage && previewImage.src && !previewImage.hidden && previewImage.naturalWidth) {
    const targetWidth = Math.min(1024, previewImage.naturalWidth);
    const targetHeight = Math.max(1, Math.round(previewImage.naturalHeight * (targetWidth / previewImage.naturalWidth)));
    hiddenCanvas.width = targetWidth;
    hiddenCanvas.height = targetHeight;
    ctx.drawImage(previewImage, 0, 0, targetWidth, targetHeight);
    syncOverlayCanvas(targetWidth, targetHeight);
  } else {
    showNotification('Start the webcam or upload an image first.', 'warning');
    return;
  }

  const frameDataUrl = hiddenCanvas.toDataURL('image/jpeg', 0.85);

  setAnalyzingState(true);
  try {
    const data = await apiCall('/api/analyze/webcam', {
      method: 'POST',
      body: {
        image: frameDataUrl,
        mode: 'image',
        deep_analyze: true,
      },
    });
    state.lastResults = data;
    updateResults(data);
    const autoVoiceToggle = getEl('#autoVoiceToggle');
    if (autoVoiceToggle && autoVoiceToggle.checked && freezeFrame) {
      speakResults();
    }
    showNotification('AI description complete.', 'success');
  } catch (err) {
    showNotification(`Deep analysis failed: ${err.message}`, 'error');
  } finally {
    setAnalyzingState(false);
  }
}

function setAnalyzingState(active) {
  state.isAnalyzing = active;
  const captureBtn = getEl('#captureAnalyzeBtn', '#captureBtn', '#deepAnalyzeBtn', '.capture-btn');
  const aiDescribeBtn = getEl('#captureAiDescribeBtn');
  const uploadBtn = getEl('#uploadPhotoBtn', '#uploadBtn', '.upload-btn');
  const loader = getEl('#analyzeLoader', '#analysisLoader', '.analysis-loader');

  if (captureBtn) captureBtn.disabled = active;
  if (aiDescribeBtn) aiDescribeBtn.disabled = active;
  if (uploadBtn) uploadBtn.disabled = active;
  if (loader) {
    loader.hidden = !active;
    loader.style.display = active ? '' : 'none';
  }
}

function updateResults(data) {
  if (!data || typeof data !== 'object') return;

  const rawConfidence = typeof data.confidence === 'number' ? data.confidence : 0;
  const confidencePct = Math.max(
    0,
    Math.min(100, rawConfidence <= 1 ? Math.round(rawConfidence * 100) : Math.round(rawConfidence))
  );

  const ringCircle = getEl(
    '#confidenceRingCircle',
    '#confidenceRing circle',
    '#confidenceCircle',
    '.confidence-ring-progress',
    '.confidence-ring circle'
  );
  if (ringCircle) {
    const radius = parseFloat(ringCircle.getAttribute('r')) || 50;
    const circumference = 2 * Math.PI * radius;
    ringCircle.style.strokeDasharray = `${circumference}`;
    ringCircle.style.strokeDashoffset = `${circumference * (1 - confidencePct / 100)}`;
  }

  const confidenceValueEl = getEl('#confidenceValue', '#confidencePercent', '.confidence-value');
  if (confidenceValueEl) {
    confidenceValueEl.textContent = `${confidencePct}%`;
  }

  const labelEl = getEl('#objectLabel', '#resultLabel', '.result-label');
  if (labelEl) {
    labelEl.textContent = data.label || 'No detection';
  }

  const descEl = getEl('#sceneDescriptionText', '#resultDescription', '.result-description');
  if (descEl) {
    descEl.textContent = data.description || '';
  }

  const colorsContainer = getEl('#colorPillsList', '#resultColors', '#colorsList', '.colors-list');
  const colorsSection = getEl('#colorsSection', '.colors-section');
  if (colorsContainer) {
    colorsContainer.innerHTML = '';
    const colors = Array.isArray(data.colors) ? data.colors : [];
    if (colorsSection) {
      colorsSection.hidden = colors.length === 0;
      colorsSection.style.display = colors.length === 0 ? 'none' : '';
    }
    colors.forEach((color) => {
      if (!color) return;
      const pill = document.createElement('div');
      pill.className = 'color-pill';

      const dot = document.createElement('span');
      dot.className = 'color-dot';
      dot.style.backgroundColor = color.hex || '#888888';

      const nameSpan = document.createElement('span');
      nameSpan.className = 'color-name';
      nameSpan.textContent = color.name || color.hex || '';

      const hexSpan = document.createElement('span');
      hexSpan.className = 'color-hex';
      hexSpan.textContent = color.hex || '';

      pill.appendChild(dot);
      pill.appendChild(nameSpan);
      if (color.hex) pill.appendChild(hexSpan);
      colorsContainer.appendChild(pill);
    });
  }

  const textSection = getEl('#extractedTextSection', '#textSection', '.text-section');
  const textEl = getEl('#extractedTextContent', '#extractedText', '#resultText', '.extracted-text');
  const extractedText = typeof data.text === 'string' ? data.text.trim() : '';
  if (textSection) {
    textSection.hidden = !extractedText;
    textSection.style.display = extractedText ? '' : 'none';
  }
  if (textEl) {
    textEl.textContent = extractedText;
  }

  const facesSection = getEl('#faceMatchSection', '#facesSection', '.faces-section');
  const facesContainer = getEl('#faceMatchList', '#resultFaces', '#facesMatchList', '.faces-match-list');
  const detectedFaces = Array.isArray(data.faces) ? data.faces : [];
  if (facesSection) {
    facesSection.hidden = detectedFaces.length === 0;
    facesSection.style.display = detectedFaces.length === 0 ? 'none' : '';
  }
  if (facesContainer) {
    facesContainer.innerHTML = '';
    detectedFaces.forEach((face) => {
      if (!face) return;
      const card = document.createElement('div');
      card.className = 'face-match-card';
      const faceConf =
        typeof face.confidence === 'number'
          ? `${face.confidence <= 1 ? Math.round(face.confidence * 100) : Math.round(face.confidence)}%`
          : '—';

      const nameEl = document.createElement('span');
      nameEl.className = 'face-match-name';
      nameEl.textContent = face.name || 'Unknown Person';

      const confEl = document.createElement('span');
      confEl.className = 'face-match-confidence glass-pill';
      confEl.textContent = faceConf;

      card.appendChild(nameEl);
      card.appendChild(confEl);
      facesContainer.appendChild(card);
    });
  }

  const tagsContainer = getEl('#tagsList', '#resultTags', '.tags-list');
  const tagsSection = getEl('#tagsSection', '.tags-section');
  if (tagsContainer) {
    tagsContainer.innerHTML = '';
    const tags = Array.isArray(data.tags) ? data.tags : [];
    if (tagsSection) {
      tagsSection.hidden = tags.length === 0;
      tagsSection.style.display = tags.length === 0 ? 'none' : '';
    }
    tags.forEach((tag) => {
      if (!tag) return;
      const pill = document.createElement('span');
      pill.className = 'tag-pill';
      pill.textContent = String(tag);
      tagsContainer.appendChild(pill);
    });
  }

  const { overlayCanvas } = getViewportElements();
  const liveOverlayToggle = getEl('#liveOverlayToggle');
  const showOverlay = !liveOverlayToggle || liveOverlayToggle.checked;
  if (overlayCanvas) {
    if (showOverlay) {
      const boxes =
        Array.isArray(data.boxes) && data.boxes.length > 0
          ? data.boxes
          : normalizeFaceBoxes(detectedFaces);
      drawBoundingBoxes(overlayCanvas, boxes);
    } else {
      const ctx = overlayCanvas.getContext('2d');
      if (ctx) ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }
  }

  const autoVoiceToggle = getEl('#autoVoiceToggle');
  if (autoVoiceToggle && autoVoiceToggle.checked && !state.webcamStream) {
    speakResults();
  }
}

function speakResults() {
  if (!('speechSynthesis' in window)) {
    showNotification('Text-to-speech is not supported in this browser.', 'warning');
    return;
  }

  const voiceBtn = getEl('#voiceReadoutBtn', '#voiceBtn', '.voice-btn');

  if (window.speechSynthesis.speaking) {
    window.speechSynthesis.cancel();
    if (voiceBtn) voiceBtn.classList.remove('speaking');
    return;
  }

  const labelEl = getEl('#objectLabel', '#resultLabel', '.result-label');
  const descEl = getEl('#sceneDescriptionText', '#resultDescription', '.result-description');

  const label = (state.lastResults && state.lastResults.label) || (labelEl && labelEl.textContent) || '';
  const description =
    (state.lastResults && state.lastResults.description) || (descEl && descEl.textContent) || '';

  const speechText = [label, description].filter((part) => part && part.trim()).join('. ');
  if (!speechText) {
    showNotification('No analysis result available to read aloud.', 'info');
    return;
  }

  const utterance = new SpeechSynthesisUtterance(speechText);
  utterance.rate = 0.9;
  utterance.pitch = 1.0;

  utterance.onstart = () => {
    if (voiceBtn) voiceBtn.classList.add('speaking');
  };
  utterance.onend = () => {
    if (voiceBtn) voiceBtn.classList.remove('speaking');
  };
  utterance.onerror = () => {
    if (voiceBtn) voiceBtn.classList.remove('speaking');
  };

  window.speechSynthesis.speak(utterance);
}

function openAddFaceModal() {
  const modal = getEl('#addFaceModal');
  if (!modal) return;
  modal.hidden = false;
  modal.style.display = 'flex';
  const nameInput = getEl('#faceNameInput');
  if (nameInput) nameInput.focus();
}

function closeAddFaceModal() {
  const modal = getEl('#addFaceModal');
  if (!modal) return;
  modal.hidden = true;
  modal.style.display = 'none';
}

async function handleAddFaceClick() {
  if (getEl('#addFaceModal')) {
    openAddFaceModal();
    return;
  }
  const nameInput = getEl('#faceNameInput');
  const rawName = nameInput && nameInput.value.trim()
    ? nameInput.value.trim()
    : window.prompt('Enter the person\'s name for face recognition:');

  if (!rawName || !rawName.trim()) {
    return;
  }

  state.pendingFaceName = rawName.trim();
  const faceFileInput = getEl('#faceFileInput');
  if (faceFileInput) {
    faceFileInput.value = '';
    faceFileInput.click();
  }
}

async function handleAddFaceSubmit(event) {
  event.preventDefault();
  const nameInput = getEl('#faceNameInput');
  const fileInput = getEl('#faceFileInput');
  const name = nameInput ? nameInput.value.trim() : '';
  if (!name) {
    showNotification('Please enter a person name.', 'warning');
    return;
  }

  let file = fileInput && fileInput.files && fileInput.files[0];
  if (!file) {
    const { video, previewImage } = getViewportElements();
    const hiddenCanvas = ensureHiddenCanvas();
    const ctx = hiddenCanvas.getContext('2d');
    if (ctx && state.webcamStream && video && video.readyState >= 2 && video.videoWidth) {
      hiddenCanvas.width = video.videoWidth;
      hiddenCanvas.height = video.videoHeight;
      ctx.drawImage(video, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
      file = await new Promise((resolve) => hiddenCanvas.toBlob((b) => resolve(b ? new File([b], 'face.jpg', { type: 'image/jpeg' }) : null), 'image/jpeg', 0.92));
    } else if (ctx && previewImage && previewImage.src && !previewImage.hidden && previewImage.naturalWidth) {
      hiddenCanvas.width = previewImage.naturalWidth;
      hiddenCanvas.height = previewImage.naturalHeight;
      ctx.drawImage(previewImage, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
      file = await new Promise((resolve) => hiddenCanvas.toBlob((b) => resolve(b ? new File([b], 'face.jpg', { type: 'image/jpeg' }) : null), 'image/jpeg', 0.92));
    }
  }

  if (!file) {
    showNotification('Select a face photo or start the webcam/upload an image first.', 'warning');
    return;
  }

  await uploadKnownFace(file, name);
  if (fileInput) fileInput.value = '';
  closeAddFaceModal();
}

async function uploadKnownFace(file, name) {
  if (!file || !name) return;

  const formData = new FormData();
  formData.append('file', file);
  formData.append('name', name);

  try {
    const res = await apiCall('/api/faces/add', {
      method: 'POST',
      body: formData,
    });
    const nameInput = getEl('#faceNameInput');
    if (nameInput) nameInput.value = '';
    showNotification(`Added face: ${res.name || name}`, 'success');
    await loadFaces();
  } catch (err) {
    showNotification(`Failed to add face: ${err.message}`, 'error');
  }
}

async function loadFaces() {
  const container = getEl('#managedFacesGrid', '#facesGrid', '#knownFacesList', '#facesList', '.faces-grid');
  try {
    const data = await apiCall('/api/faces');
    state.faces = Array.isArray(data.faces) ? data.faces : [];

    const statFaces = getEl('#statKnownFaces');
    if (statFaces) statFaces.textContent = String(state.faces.length);

    if (!container) return;
    container.innerHTML = '';

    if (state.faces.length === 0) {
      container.innerHTML = '<div class="empty-state"><p>No enrolled faces found in known_faces/.</p></div>';
      return;
    }

    state.faces.forEach((faceName) => {
      const card = document.createElement('div');
      card.className = 'face-card';
      card.innerHTML = `
        <div class="face-avatar">${sanitizeHTML(String(faceName).charAt(0).toUpperCase())}</div>
        <span class="face-name">${sanitizeHTML(faceName)}</span>
        <button type="button" class="delete-btn btn-delete-face" data-face-name="${sanitizeHTML(faceName)}" title="Delete face">Delete</button>
      `;

      const delBtn = card.querySelector('.btn-delete-face');
      if (delBtn) {
        delBtn.addEventListener('click', () => deleteFace(faceName));
      }
      container.appendChild(card);
    });
  } catch (err) {
    if (container) {
      container.innerHTML = `<div class="empty-state"><p>Failed to load faces.</p></div>`;
    }
    showNotification(`Failed to load faces: ${err.message}`, 'error');
  }
}

async function deleteFace(name) {
  if (!name) return;
  try {
    await apiCall(`/api/faces/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    });
    showNotification(`Removed face: ${name}`, 'success');
    await loadFaces();
  } catch (err) {
    showNotification(`Failed to remove face: ${err.message}`, 'error');
  }
}

function renderScanCards(container, scans, emptyMsg) {
  if (!container) return;
  container.innerHTML = '';

  if (!scans || scans.length === 0) {
    container.innerHTML = `<div class="empty-state"><p>${sanitizeHTML(emptyMsg)}</p></div>`;
    return;
  }

  scans.forEach((scan) => {
    const rawConf = typeof scan.confidence === 'number' ? scan.confidence : 0;
    const confPct = rawConf <= 1 ? Math.round(rawConf * 100) : Math.round(rawConf);

    const card = document.createElement('div');
    card.className = 'scan-card';
    card.innerHTML = `
      <img class="scan-thumbnail" src="${sanitizeHTML(scan.file_path || '')}" alt="${sanitizeHTML(scan.label || 'Scan')}" loading="lazy" />
      <div class="scan-info">
        <div class="scan-details">
          <h4 class="scan-title">${sanitizeHTML(scan.label || 'Unknown')}</h4>
          <span class="scan-meta">${confPct}% &middot; ${sanitizeHTML(scan.mode || 'image')} &middot; ${sanitizeHTML(formatTimestamp(scan.timestamp))}</span>
        </div>
        <button type="button" class="delete-btn btn-delete-scan" data-scan-id="${sanitizeHTML(scan.id)}">Delete</button>
      </div>
    `;

    const delBtn = card.querySelector('.btn-delete-scan');
    if (delBtn) {
      delBtn.addEventListener('click', () => deleteScan(scan.id));
    }
    container.appendChild(card);
  });
}

async function loadLibrary(searchQuery = '') {
  const container = getEl('#libraryScansGrid', '#libraryGrid', '#scansGrid', '#libraryList', '.library-grid');
  try {
    const data = await apiCall('/api/library');
    state.library = Array.isArray(data.scans) ? data.scans : [];

    const q = (searchQuery || (getEl('#librarySearchInput') && getEl('#librarySearchInput').value) || '').trim().toLowerCase();
    const filtered = q
      ? state.library.filter((s) =>
          String(s.label || '').toLowerCase().includes(q) ||
          String(s.description || '').toLowerCase().includes(q) ||
          String(s.mode || '').toLowerCase().includes(q)
        )
      : state.library;

    renderScanCards(container, filtered, q ? 'No matching scans found.' : 'Your scan library is empty.');
    updateHomeStats();
  } catch (err) {
    if (container) {
      container.innerHTML = `<div class="empty-state"><p>Failed to load library.</p></div>`;
    }
    showNotification(`Failed to load library: ${err.message}`, 'error');
  }
}

function updateHomeStats() {
  const totalEl = getEl('#statTotalScans');
  const avgEl = getEl('#statAvgConfidence');
  const profileScansEl = getEl('#profileScanCount');
  const scans = state.library || [];

  if (totalEl) totalEl.textContent = String(scans.length);
  if (profileScansEl) profileScansEl.textContent = String(scans.length);

  if (avgEl) {
    if (scans.length === 0) {
      avgEl.textContent = '0%';
    } else {
      const sum = scans.reduce((acc, s) => {
        const c = typeof s.confidence === 'number' ? s.confidence : 0;
        return acc + (c <= 1 ? c * 100 : c);
      }, 0);
      avgEl.textContent = `${Math.round(sum / scans.length)}%`;
    }
  }

  const recentGrid = getEl('#recentScansGrid');
  if (recentGrid) {
    renderScanCards(
      recentGrid,
      scans.slice(0, 6),
      'No recent scans yet. Capture a frame or upload an image in the Analyze tab.'
    );
  }
}

async function loadHomeOverview() {
  await Promise.allSettled([loadLibrary(), loadFaces()]);
}

async function deleteScan(id) {
  if (id === undefined || id === null) return;
  try {
    await apiCall(`/api/library/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
    showNotification('Scan deleted.', 'success');
    await loadLibrary();
  } catch (err) {
    showNotification(`Failed to delete scan: ${err.message}`, 'error');
  }
}

function clearAuthState() {
  state.authToken = null;
  state.currentUser = null;
  try {
    localStorage.removeItem('authToken');
  } catch (_) {}
}

function saveAuthState(token, user) {
  state.authToken = token || null;
  state.currentUser = user || null;
  try {
    if (token) {
      localStorage.setItem('authToken', token);
    } else {
      localStorage.removeItem('authToken');
    }
  } catch (_) {}
}

function updateAuthUI() {
  const authForms = getEl('#authContainer', '#authForms', '#authSection', '.auth-forms');
  const profileDetails = getEl('#profileContainer', '#profileDetails', '#userProfileSection', '.profile-details');
  const navAuthLabel = getEl('#navAuthLabel', '#profileNavName', '.nav-user-name');
  const logoutBtn = getEl('#logoutBtn', '.logout-btn');

  const isAuthenticated = Boolean(state.authToken && state.currentUser);

  if (authForms) {
    authForms.hidden = isAuthenticated;
    authForms.style.display = isAuthenticated ? 'none' : '';
  }
  if (profileDetails) {
    profileDetails.hidden = !isAuthenticated;
    profileDetails.style.display = isAuthenticated ? '' : 'none';
  }
  if (logoutBtn) {
    logoutBtn.hidden = !isAuthenticated;
    logoutBtn.style.display = isAuthenticated ? '' : 'none';
  }

  const user = state.currentUser || {};
  const usernameEl = getEl('#profileUsername', '.profile-username');
  const emailEl = getEl('#profileEmail', '.profile-email');
  const joinedEl = getEl('#profileJoinedDate');
  const usernameInput = getEl('#profileUsernameInput');
  const emailInput = getEl('#profileEmailInput');

  if (navAuthLabel) {
    navAuthLabel.textContent = isAuthenticated ? user.username || user.email || 'Profile' : 'Profile';
  }
  if (usernameEl) usernameEl.textContent = user.username || '';
  if (emailEl) emailEl.textContent = user.email || '';
  if (joinedEl) joinedEl.textContent = user.created_at ? formatTimestamp(user.created_at) : '—';
  if (usernameInput && user.username !== undefined) usernameInput.value = user.username;
  if (emailInput && user.email !== undefined) emailInput.value = user.email;
}

async function checkAuthOnLoad() {
  let token = null;
  try {
    token = localStorage.getItem('authToken');
  } catch (_) {}

  if (!token) {
    updateAuthUI();
    return;
  }

  state.authToken = token;
  await loadProfile();
}

async function loadProfile() {
  try {
    const data = await apiCall('/api/auth/profile');
    state.currentUser = data.user || data;
    updateAuthUI();
  } catch (_) {
    clearAuthState();
    updateAuthUI();
  }
}

async function handleLoginSubmit(event) {
  event.preventDefault();
  const form = event.target;
  const formData = new FormData(form);
  const username = (
    formData.get('username') ||
    formData.get('identifier') ||
    (getEl('#loginIdentifier') && getEl('#loginIdentifier').value) ||
    (getEl('#loginUsername') && getEl('#loginUsername').value) ||
    ''
  ).trim();
  const password =
    formData.get('password') ||
    (getEl('#loginPassword') && getEl('#loginPassword').value) ||
    '';

  if (!username || !password) {
    showNotification('Please enter username and password.', 'warning');
    return;
  }

  try {
    const data = await apiCall('/api/auth/login', {
      method: 'POST',
      body: { username, password },
    });
    saveAuthState(data.token, data.user);
    updateAuthUI();
    form.reset();
    showNotification('Logged in successfully.', 'success');
    if (state.currentView === 'library') {
      loadLibrary();
    }
  } catch (err) {
    showNotification(`Login failed: ${err.message}`, 'error');
  }
}

async function handleSignupSubmit(event) {
  event.preventDefault();
  const form = event.target;
  const formData = new FormData(form);
  const username = (
    formData.get('username') ||
    (getEl('#signupUsername') && getEl('#signupUsername').value) ||
    ''
  ).trim();
  const email = (
    formData.get('email') ||
    (getEl('#signupEmail') && getEl('#signupEmail').value) ||
    ''
  ).trim();
  const password =
    formData.get('password') ||
    (getEl('#signupPassword') && getEl('#signupPassword').value) ||
    '';

  if (!username || !email || !password) {
    showNotification('Please fill in username, email, and password.', 'warning');
    return;
  }

  try {
    const data = await apiCall('/api/auth/signup', {
      method: 'POST',
      body: { username, email, password },
    });
    saveAuthState(data.token, data.user);
    updateAuthUI();
    form.reset();
    showNotification('Account created successfully.', 'success');
  } catch (err) {
    showNotification(`Signup failed: ${err.message}`, 'error');
  }
}

async function handleProfileUpdate(event) {
  event.preventDefault();
  if (!state.authToken) return;

  const form = event.target;
  const formData = new FormData(form);
  const payload = {};
  for (const [key, value] of formData.entries()) {
    if (value !== '') payload[key] = value;
  }

  try {
    const data = await apiCall('/api/auth/profile', {
      method: 'PUT',
      body: payload,
    });
    state.currentUser = data.user || state.currentUser;
    updateAuthUI();
    showNotification('Profile updated.', 'success');
  } catch (err) {
    showNotification(`Profile update failed: ${err.message}`, 'error');
  }
}

function handleLogout() {
  clearAuthState();
  updateAuthUI();
  showNotification('Logged out.', 'info');
  if (state.currentView === 'library') {
    loadLibrary();
  }
}

async function loadSettings() {
  try {
    const data = await apiCall('/api/settings');
    if (typeof data.confidence_threshold === 'number') {
      state.settings.confidence_threshold = data.confidence_threshold;
    }
    const slider = getEl('#confidenceThreshold', '#confidenceSlider', '.confidence-slider');
    const valueDisplay = getEl('#confidenceThresholdValue', '#thresholdValue', '.threshold-value');
    if (slider) {
      slider.value = String(state.settings.confidence_threshold);
    }
    if (valueDisplay) {
      valueDisplay.textContent = `${Math.round(state.settings.confidence_threshold * 100)}%`;
    }
  } catch (err) {
    showNotification(`Failed to load settings: ${err.message}`, 'error');
  }
}

async function saveConfidenceThreshold(threshold) {
  const numVal = Number(threshold);
  if (Number.isNaN(numVal)) return;
  state.settings.confidence_threshold = numVal;

  try {
    await apiCall('/api/settings', {
      method: 'PUT',
      body: { confidence_threshold: numVal },
    });
    showNotification('Settings saved.', 'success');
  } catch (err) {
    showNotification(`Failed to save settings: ${err.message}`, 'error');
  }
}

async function loadGpuStatus() {
  const badgeText = getEl('#gpuStatusText', '#gpuStatus', '#gpuBadge', '.gpu-badge', '.hardware-badge');
  const badgeWrap = getEl('#gpuStatusBadge');
  const aboutHardware = getEl('#aboutHardwareInfo');
  const statGpuMode = getEl('#statGpuMode');
  const statGpuDetail = getEl('#statGpuDetail');
  try {
    const data = await apiCall('/api/gpu-status');
    const displayText = data.display || data.primary_gpu || 'CPU';
    if (badgeText) {
      badgeText.textContent = displayText;
    }
    if (badgeWrap && data.secondary_gpu) {
      badgeWrap.title = `Primary: ${data.primary_gpu || ''} | Secondary: ${data.secondary_gpu}`;
    }
    if (aboutHardware) {
      aboutHardware.textContent = displayText;
    }
    if (statGpuMode) {
      statGpuMode.textContent = /CUDA/i.test(displayText) ? 'CUDA' : (/MPS/i.test(displayText) ? 'MPS' : 'CPU');
    }
    if (statGpuDetail) {
      statGpuDetail.textContent = `${data.primary_gpu || 'CPU'}${data.secondary_gpu && data.secondary_gpu !== 'None' ? ` + ${data.secondary_gpu}` : ''}`;
    }
  } catch (_) {
    if (badgeText) {
      badgeText.textContent = 'Hardware Unavailable';
    }
  }
}

function registerServiceWorker() {
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('/sw.js').catch(() => {});
  }
}

function setupEventListeners() {
  $$('.nav-tab, .nav-link, .nav-brand').forEach((link) => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      const targetView =
        link.dataset.tab ||
        link.dataset.navTarget ||
        link.dataset.view ||
        (link.getAttribute('href') || '').replace(/^#/, '') ||
        link.textContent.trim().toLowerCase();
      switchView(targetView);
    });
  });

  $$('.dock-btn, .dock-item').forEach((item) => {
    item.addEventListener('click', (e) => {
      e.preventDefault();
      const targetMode = item.dataset.mode || item.textContent.trim().toLowerCase();
      switchMode(targetMode);
      if (state.currentView !== 'analyze') {
        switchView('analyze');
      }
    });
  });

  const { cameraSelect } = getViewportElements();
  if (cameraSelect) {
    cameraSelect.addEventListener('change', (e) => {
      const nextDeviceId = e.target.value;
      state.selectedDeviceId = nextDeviceId;
      if (state.currentMode === 'webcam') {
        startCamera(nextDeviceId);
      }
    });
  }

  let fileInput = getEl('#photoUploadInput', '#fileInput', '#imageUploadInput', 'input[type="file"][accept*="image"]');
  if (!fileInput) {
    fileInput = document.createElement('input');
    fileInput.type = 'file';
    fileInput.id = 'photoUploadInput';
    fileInput.accept = 'image/*';
    fileInput.hidden = true;
    document.body.appendChild(fileInput);
  }
  fileInput.addEventListener('change', (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) {
      switchView('analyze');
      handleImageUpload(file);
    }
    e.target.value = '';
  });

  const uploadBtn = getEl('#uploadPhotoBtn', '#uploadBtn', '.upload-btn');
  if (uploadBtn) {
    uploadBtn.addEventListener('click', () => {
      fileInput.click();
    });
  }

  const captureBtn = getEl('#captureAnalyzeBtn', '#captureBtn', '#deepAnalyzeBtn', '.capture-btn');
  if (captureBtn) {
    captureBtn.addEventListener('click', () => {
      captureAndDeepAnalyze(false);
    });
  }

  const aiDescribeBtn = getEl('#captureAiDescribeBtn');
  if (aiDescribeBtn) {
    aiDescribeBtn.addEventListener('click', () => {
      captureAndDeepAnalyze(true);
    });
  }

  const voiceBtn = getEl('#voiceReadoutBtn', '#voiceBtn', '.voice-btn');
  if (voiceBtn) {
    voiceBtn.addEventListener('click', () => {
      speakResults();
    });
  }

  const copyTextBtn = getEl('#copyExtractedTextBtn');
  if (copyTextBtn) {
    copyTextBtn.addEventListener('click', async () => {
      const textEl = getEl('#extractedTextContent', '#extractedText');
      const txt = textEl ? textEl.textContent : '';
      if (txt && navigator.clipboard) {
        await navigator.clipboard.writeText(txt).catch(() => {});
        showNotification('Extracted text copied.', 'success');
      }
    });
  }

  const addFaceBtn = getEl('#addFaceBtn', '.add-face-btn');
  if (addFaceBtn) {
    addFaceBtn.addEventListener('click', () => {
      handleAddFaceClick();
    });
  }

  const libraryAddFaceBtn = getEl('#libraryAddFaceBtn');
  if (libraryAddFaceBtn) {
    libraryAddFaceBtn.addEventListener('click', () => {
      openAddFaceModal();
    });
  }

  const closeAddFaceModalBtn = getEl('#closeAddFaceModalBtn');
  const cancelAddFaceBtn = getEl('#cancelAddFaceBtn');
  const addFaceModal = getEl('#addFaceModal');
  const addFaceForm = getEl('#addFaceForm');
  if (closeAddFaceModalBtn) closeAddFaceModalBtn.addEventListener('click', closeAddFaceModal);
  if (cancelAddFaceBtn) cancelAddFaceBtn.addEventListener('click', closeAddFaceModal);
  if (addFaceModal) {
    addFaceModal.addEventListener('click', (e) => {
      if (e.target === addFaceModal) closeAddFaceModal();
    });
  }
  if (addFaceForm) {
    addFaceForm.addEventListener('submit', handleAddFaceSubmit);
  }

  const quickStartBtn = getEl('#quickStartAnalyzeBtn');
  if (quickStartBtn) {
    quickStartBtn.addEventListener('click', () => {
      switchView('analyze');
      switchMode('webcam');
    });
  }
  const quickUploadHomeBtn = getEl('#quickUploadHomeBtn');
  if (quickUploadHomeBtn) {
    quickUploadHomeBtn.addEventListener('click', () => fileInput.click());
  }
  const quickOpenLibraryBtn = getEl('#quickOpenLibraryBtn');
  if (quickOpenLibraryBtn) {
    quickOpenLibraryBtn.addEventListener('click', () => switchView('library'));
  }
  const viewAllScansBtn = getEl('#viewAllScansBtn');
  if (viewAllScansBtn) {
    viewAllScansBtn.addEventListener('click', () => switchView('library'));
  }

  const refreshLibraryBtn = getEl('#refreshLibraryBtn');
  if (refreshLibraryBtn) {
    refreshLibraryBtn.addEventListener('click', () => {
      loadLibrary();
      loadFaces();
    });
  }
  const librarySearchInput = getEl('#librarySearchInput');
  if (librarySearchInput) {
    librarySearchInput.addEventListener('input', (e) => loadLibrary(e.target.value));
  }

  const showLoginTabBtn = getEl('#showLoginTabBtn');
  const showSignupTabBtn = getEl('#showSignupTabBtn');
  const loginForm = getEl('#loginForm');
  const signupForm = getEl('#signupForm');
  if (showLoginTabBtn && showSignupTabBtn && loginForm && signupForm) {
    showLoginTabBtn.addEventListener('click', () => {
      showLoginTabBtn.classList.add('active');
      showSignupTabBtn.classList.remove('active');
      showLoginTabBtn.setAttribute('aria-selected', 'true');
      showSignupTabBtn.setAttribute('aria-selected', 'false');
      loginForm.hidden = false;
      signupForm.hidden = true;
    });
    showSignupTabBtn.addEventListener('click', () => {
      showSignupTabBtn.classList.add('active');
      showLoginTabBtn.classList.remove('active');
      showSignupTabBtn.setAttribute('aria-selected', 'true');
      showLoginTabBtn.setAttribute('aria-selected', 'false');
      signupForm.hidden = false;
      loginForm.hidden = true;
    });
  }

  if (loginForm) {
    loginForm.addEventListener('submit', handleLoginSubmit);
  }
  if (signupForm) {
    signupForm.addEventListener('submit', handleSignupSubmit);
  }

  const profileForm = getEl('#profileForm');
  if (profileForm) {
    profileForm.addEventListener('submit', handleProfileUpdate);
  }

  const logoutBtn = getEl('#logoutBtn', '.logout-btn');
  if (logoutBtn) {
    logoutBtn.addEventListener('click', handleLogout);
  }

  const slider = getEl('#confidenceThreshold', '#confidenceSlider', '.confidence-slider');
  const valueDisplay = getEl('#confidenceThresholdValue', '#thresholdValue', '.threshold-value');
  if (slider) {
    slider.addEventListener('input', (e) => {
      const val = Number(e.target.value);
      state.settings.confidence_threshold = val;
      if (valueDisplay) {
        valueDisplay.textContent = val.toFixed(2);
      }
    });
    slider.addEventListener('change', (e) => {
      saveConfidenceThreshold(e.target.value);
    });
  }
}

document.addEventListener('DOMContentLoaded', () => {
  registerServiceWorker();
  setupEventListeners();
  loadGpuStatus();
  checkAuthOnLoad();
  loadSettings();
  switchView('analyze');
  switchMode('object');
});
