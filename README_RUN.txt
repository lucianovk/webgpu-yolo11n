# WebGPU YOLOv11n — Runbook

Two-part pipeline:

* **FastAPI backend (Python)** exposes `/detect`, serves static assets, and manages a WebSocket pool of workers.
* **WebGPU worker (browser tab)** loads the ONNX model with `onnxruntime-web`, performs inference, and sends results back to the backend.

> The REST API only responds when at least one WebGPU worker tab is connected and has finished loading the model.

---

## 1. Prepare the backend

1.1. Create a virtual environment and install dependencies:

```bash
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1.2. Copy the ONNX model (`yolo11n_nms.onnx`, already including NMS) into `server/static/models/`.

```bash
cp /path/to/yolo11n_nms.onnx server/static/models/
```

1.3. (Optional) Regenerate the self-signed certificate for local HTTPS:

```bash
cd /dados/sandbox/webgpu-yolo11n  # repo root
openssl req -x509 -nodes -newkey rsa:4096 \
  -keyout server/key.pem \
  -out server/cert.pem \
  -days 365 \
  -subj "/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"
```

1.4. Start FastAPI/uvicorn **always via HTTPS** (bind to `0.0.0.0` so remote workers can connect):

```bash
uvicorn server.main:app \
  --reload \
  --host 0.0.0.0 \
  --port 8443 \
  --ssl-certfile server/cert.pem \
  --ssl-keyfile server/key.pem
```

Expected log: `INFO:     Uvicorn running on https://0.0.0.0:8443 (Press CTRL+C to quit)`.

---

## 2. Connect the WebGPU worker

2.1. On a GPU-capable machine with a recent browser (Chrome/Edge 125+, Firefox Nightly, etc.), enable WebGPU if needed:

* Chrome/Edge: `chrome://flags/#enable-webgpu-developer-features` → Enabled.
* Firefox Nightly: `about:config` → set `dom.webgpu.enabled` to true.

2.2. Open `https://<SERVER_IP>:8443/` (accept the self-signed certificate warning).  
The page should display:

```
Model loaded (WebGPU). Waiting for jobs…
```

If WebGPU is unavailable, the worker falls back to WASM (CPU) and reports that status.

---

## 3. Use the `/detect` API

3.1. Direct `curl` request:

```bash
curl -F "image=@/path/to/image.jpg" \
     --cacert server/cert.pem \
     https://<SERVER_IP>:8443/detect
```

Typical response:

```json
{
  "job_id": "5e8c5d24-...",
  "detections": [[x1, y1, x2, y2, score, class_id], ...],
  "time_ms": 37.4,
  "model_info": {"backend": "webgpu", "img_size": 640}
}
```

3.2. Python client (`client/detect.py`) with overlay rendering:

```bash
cd client
pip install requests pillow
python detect.py /path/to/image.jpg --url https://<SERVER_IP>:8443/detect --ca-cert ../server/cert.pem
```

Common parameters:

* `image` (positional): path to the source image (JPG/PNG/etc.).
* `--url`: `/detect` endpoint (default `https://localhost:8443/detect`). Replace `localhost` with the HTTPS host/IP you exposed.
* `--out`: custom output path (default `<image_stem>_det.jpg` in the same folder).
* `--ca-cert <file.pem>`: custom CA bundle (e.g., `--ca-cert ../server/cert.pem` for the local self-signed cert).
* `--insecure`: skip TLS verification (debug only).

Output:

* Saves an annotated image (e.g., `2_dogs_det.jpg`) with boxes/labels.
* Prints a small JSON summary: `{"saved": "..._det.jpg", "num_detections": 3}` (useful for scripting).

3.3. Built-in sample images (`client/dog.jpg`, `client/2_dogs.jpg`):

```bash
# From the repo root, call the API with curl
curl -F "image=@client/dog.jpg" \
     --cacert server/cert.pem \
     https://localhost:8443/detect

# Use the Python client to annotate dog.jpg (produces client/dog_det.jpg)
python client/detect.py client/dog.jpg \
  --url https://localhost:8443/detect \
  --ca-cert server/cert.pem

# Same idea for the two-dog photo (produces client/2_dogs_det.jpg)
python client/detect.py client/2_dogs.jpg \
  --url https://localhost:8443/detect \
  --ca-cert server/cert.pem
```

The `client/dog_det.jpg` and `client/2_dogs_det.jpg` files in the repo show the expected annotations.

---

## 4. Operational tips

* Tail `server/*.log` or inspect the browser console to troubleshoot disconnected workers.
* The backend times out jobs after 30 s; reloading the worker tab re-joins it to the pool.
* To scale out, open the worker page in multiple tabs or machines—the backend dispatches jobs round-robin across all active workers.
