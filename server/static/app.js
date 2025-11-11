// Entry point: ensure onnxruntime-web was loaded from the CDN before doing anything else.
const ort = globalThis.ort;
if (!ort) {
  throw new Error("onnxruntime-web failed to load from CDN.");
}

// Cache references to dashboard elements for quick updates.
const statusEl = document.getElementById("status");
const jobsTotalEl = document.getElementById("jobsTotal");
const lastJobEl = document.getElementById("lastJob");
const lastTimeEl = document.getElementById("lastTime");
const lastDetectionsEl = document.getElementById("lastDetections");
const lastErrorEl = document.getElementById("lastError");
const backendInfoEl = document.getElementById("backendInfo");
const webgpuStatusEl = document.getElementById("webgpuStatus");

function setStatus(t) { statusEl.textContent = t; }
function setText(el, value, fallback = "—") {
  if (!el) return;
  const text = value ?? fallback;
  el.textContent = typeof text === 'string' ? text : String(text);
}
function setJobsTotal(n) { setText(jobsTotalEl, n); }
function setLastJob(text) { setText(lastJobEl, text); }
function setLastTime(text) { setText(lastTimeEl, text); }
function setLastDetections(text) { setText(lastDetectionsEl, text); }
function setLastError(text) { setText(lastErrorEl, text ?? "None", "None"); }
function setBackendInfo(text) { setText(backendInfoEl, text); }
function setWebgpuStatus(text) { setText(webgpuStatusEl, text, "Unknown"); }

function describeCurrentBackend() {
  if (currentEP === 'webgpu') return 'onnxruntime-web • WebGPU (GPU)';
  if (currentEP === 'wasm') return 'onnxruntime-web • WASM (CPU)';
  return 'onnxruntime-web • initializing';
}

async function fetchGpuAdapter() {
  if (!('gpu' in navigator)) {
    setWebgpuStatus('WebGPU unavailable in this browser');
    return null;
  }
  setWebgpuStatus('Requesting GPU adapter…');
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      setWebgpuStatus('No GPU adapter available');
      return null;
    }
    setWebgpuStatus('GPU adapter ready');
    return adapter;
  } catch (err) {
    console.warn('Failed to request GPU adapter', err);
    setWebgpuStatus('Error requesting GPU adapter');
    return null;
  }
}

// Use the same scheme as the page: HTTPS -> WSS, HTTP -> WS.
const wsProto = location.protocol === 'https:' ? 'wss' : 'ws';
const ws = new WebSocket(`${wsProto}://${location.host}/ws`);

let session = null;
let jobsProcessed = 0;
let currentEP = null;
const MODEL_URL = "/models/yolo11n_nms.onnx";
const INPUT_NAME = null;
const IMG_SIZE = 640;

// Convert the data URL coming from FastAPI into an ImageBitmap for canvas ops.
async function dataUrlToImageBitmap(dataUrl) {
  const res = await fetch(dataUrl);
  const blob = await res.blob();
  return await createImageBitmap(blob);
}

// Reproduce YOLO letterboxing so aspect ratio is preserved before inference.
function letterbox(imageBitmap, size) {
  const { width: iw, height: ih } = imageBitmap;
  const scale = Math.min(size / iw, size / ih);
  const nw = Math.round(iw * scale);
  const nh = Math.round(ih * scale);

  const canvas = new OffscreenCanvas(size, size);
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, size, size);
  const dx = Math.floor((size - nw) / 2);
  const dy = Math.floor((size - nh) / 2);
  ctx.drawImage(imageBitmap, 0, 0, iw, ih, dx, dy, nw, nh);
  return { canvas, dx, dy, scale };
}

// Convert the canvas pixels into float32 NCHW tensors expected by ORT.
function toNCHWFloat32(canvas) {
  const size = canvas.width;
  const ctx = canvas.getContext('2d');
  const imgData = ctx.getImageData(0, 0, size, size);
  const data = imgData.data;
  const floatData = new Float32Array(3 * size * size);
  let p = 0;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i] / 255;
    const g = data[i + 1] / 255;
    const b = data[i + 2] / 255;
    floatData[p] = r;
    floatData[p + size * size] = g;
    floatData[p + 2 * size * size] = b;
    p++;
  }
  return floatData;
}

// Take model-space boxes and map them back to the original image coordinates.
function remapBoxesToOriginal(boxes, iw, ih, size, dx, dy, scale) {
  const out = boxes.map(b => {
    const [x1, y1, x2, y2, score, cls] = b;
    const x1u = (x1 - dx) / scale;
    const y1u = (y1 - dy) / scale;
    const x2u = (x2 - dx) / scale;
    const y2u = (y2 - dy) / scale;
    const x1c = Math.max(0, Math.min(iw, x1u));
    const y1c = Math.max(0, Math.min(ih, y1u));
    const x2c = Math.max(0, Math.min(iw, x2u));
    const y2c = Math.max(0, Math.min(ih, y2u));
    return [x1c, y1c, x2c, y2c, score, cls];
  });
  return out;
}

// Initialize a WASM-only session when WebGPU is missing or fails.
async function initWasmFallback(reason) {
  setWebgpuStatus(reason || 'Using WASM fallback');
  setStatus('Initializing WASM backend…');
  session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ['wasm'] });
  currentEP = 'wasm';
  setBackendInfo(describeCurrentBackend());
  setStatus('Model loaded (WASM). Waiting for jobs…');
}

// Lazily bootstrap the ORT session, preferring WebGPU if possible.
async function initSession() {
  if (session) return;

  if (!('gpu' in navigator)) {
    console.warn('WebGPU not available; using WASM fallback');
    await initWasmFallback('WebGPU not available; using WASM (CPU)');
    return;
  }

  const adapter = await fetchGpuAdapter();
  if (!adapter) {
    console.warn('GPU adapter unavailable; falling back to WASM');
    await initWasmFallback('No GPU adapter; using WASM (CPU)');
    return;
  }

  if (ort.env && ort.env.webgpu && typeof ort.env.webgpu.init === 'function') {
    await ort.env.webgpu.init();
  }

  try {
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ['webgpu']
    });
    currentEP = 'webgpu';
    setWebgpuStatus('Running on WebGPU (GPU)');
    setBackendInfo(describeCurrentBackend());
    setStatus('Model loaded (WebGPU). Waiting for jobs…');
  } catch (err) {
    console.warn('WebGPU session creation failed, using WASM fallback', err);
    await initWasmFallback('WebGPU session failed; using WASM (CPU)');
  }
}

// Flatten ORT's output tensors into easier-to-read [x1,y1,x2,y2,score,cls] rows.
function parseOutputs(outputs) {
  const first = outputs[Object.keys(outputs)[0]];
  const data = first.data;
  const dims = first.dims;
  let n = 0;
  if (dims.length === 3) n = dims[1];
  else if (dims.length === 2) n = dims[0];
  const arr = [];
  for (let i = 0; i < n; i++) {
    const base = i * 6;
    const x1 = data[base + 0];
    const y1 = data[base + 1];
    const x2 = data[base + 2];
    const y2 = data[base + 3];
    const score = data[base + 4];
    const cls = data[base + 5];
    arr.push([x1, y1, x2, y2, score, cls]);
  }
  return arr;
}

ws.addEventListener('open', () => {
  ws.send(JSON.stringify({ type: 'hello', client: 'webgpu-worker' }));
});

// React to jobs pushed by the broker.
ws.addEventListener('message', async (event) => {
  const payload = JSON.parse(event.data);
  if (payload.type === 'hello') return;
  if (payload.type === 'infer') {
    try {
      if (!session) await initSession();
      setStatus(`Processing job ${payload.job_id || ''}…`);
      setLastJob(payload.job_id || '—');

      const img = await dataUrlToImageBitmap(payload.image);
      const { canvas, dx, dy, scale } = letterbox(img, IMG_SIZE); // Keep aspect ratio.
      const inputData = toNCHWFloat32(canvas);

      const feeds = {};
      const inputName = (session && session.inputNames && session.inputNames[0]) || 'images';
      feeds[inputName] = new ort.Tensor('float32', inputData, [1, 3, IMG_SIZE, IMG_SIZE]);

      const t0 = performance.now();
      const results = await session.run(feeds); // Main inference call.
      const t1 = performance.now();

      const boxes = parseOutputs(results);
      const remapped = remapBoxesToOriginal(boxes, img.width, img.height, IMG_SIZE, dx, dy, scale);
      const filtered = remapped.filter(([_x1,_y1,_x2,_y2,score]) => score !== undefined && score >= 0.25);
      jobsProcessed += 1;
      setJobsTotal(jobsProcessed);
      setLastTime(`${Math.round(t1 - t0)} ms`);
      setLastDetections(filtered.length);
      setLastError('None');
      setBackendInfo(describeCurrentBackend());
      if (currentEP === 'webgpu') {
        setWebgpuStatus('Running on WebGPU (GPU)');
      } else {
        setWebgpuStatus('Using WASM (CPU)');
      }
      setStatus(`Job completed (${currentEP === 'webgpu' ? 'WebGPU' : 'WASM'}) • Waiting for jobs…`);

      ws.send(JSON.stringify({
        type: 'result',
        job_id: payload.job_id,
        detections: filtered.map(([x1,y1,x2,y2,score,cls]) => ({ box: {x1, y1, x2, y2}, score, class_id: cls })),
        time_ms: Math.round(t1 - t0),
        model_info: { backend: 'onnxruntime-web', ep: currentEP || 'unknown', input: inputName, img_size: IMG_SIZE, raw: remapped.length }
      }));
    } catch (err) {
      console.error(err);
      setLastError(String(err));
      setStatus('Error during inference, see console.');
      ws.send(JSON.stringify({ type: 'result', job_id: payload.job_id, detections: [], error: String(err) }));
    }
  }
});

initSession().catch((e) => console.error(e));
