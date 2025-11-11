# WebGPU YOLOv11n — Distributed Inference Overview

This repository turns any low-power machine (Raspberry Pi, mini PC, VM, etc.) into a YOLOv11n inference broker. The broker exposes an HTTPS REST API, but **never runs the model locally**. Instead, GPU-capable browsers (laptops, desktops, tablets, phones) connect to it as WebGPU workers. Each worker keeps a YOLOv11n ONNX model in memory and receives inference jobs over WebSocket. This design lets you park the server in a constrained environment with no GPU while borrowing compute from WebGPU-capable devices on-demand.

---

## Architecture at a Glance

```mermaid
flowchart LR
    subgraph Clients
        curl[curl / scripts]
        pycli[client/detect.py]
    end

    subgraph Broker["Low-power broker (FastAPI + uvicorn)"]
        rest[/HTTPS REST /detect/]
        queue[(Job queue)]
        ws[/WebSocket broker /ws/]
    end

    subgraph Workers["WebGPU workers (browsers on GPUs / phones)"]
        worker1[Worker tab #1]
        worker2[Worker tab #2]
        workerN[Worker tab #N]
    end

    Clients -->|image upload| rest
    rest -->|enqueue| queue
    queue -->|dispatch| ws
    ws -->|round-robin jobs| worker1
    ws --> worker2
    ws --> workerN
    worker1 -->|JSON results| ws
    worker2 --> ws
    workerN --> ws
    ws -->|responds| rest
```

| Component | Location | Responsibilities |
|-----------|----------|------------------|
| `server/main.py` (FastAPI + uvicorn) | Low-power host | Accepts `/detect` uploads, manages a persistent job queue, broadcasts jobs to workers, streams static assets + ONNX model, enforces HTTPS. |
| `server/static/` (browser worker app) | Served by FastAPI | Loads `onnxruntime-web`, initializes WebGPU (or WASM fallback), connects to `/ws`, runs YOLO, returns detection payloads. |
| `client/detect.py` (optional helper) | Any Python environment | CLI to hit the REST endpoint and draw output boxes locally. |

Flow:
1. Any device POSTs an image to `https://<broker>:8443/detect`.
2. The broker enqueues the request. When a worker is idle, it dequeues a job (round-robin).
3. The worker runs inference via WebGPU and sends results back over WebSocket.
4. The broker responds to the original REST caller with bounding boxes, timing, and metadata.

Jobs are accepted even when no workers are connected; they remain queued until the first worker comes online or the 30 s timeout elapses.

---

## Why This Fits Low-Power Hosts

- **Zero GPU requirement on the broker** — it only handles HTTP, queueing, and minor JSON work.
- **Elastic GPU “fleet”** — any browser with WebGPU (recent Chrome/Edge, Firefox Nightly) becomes a compute node by opening the worker page. Phones with modern mobile GPUs also work.
- **Stateless clients** — workers can join/leave at any time. The broker reassigns jobs automatically if a worker disappears mid-run.

Use it to centralize a detection API in a lab/home/edge setup without investing in a permanent GPU server.

---

## 1. Prepare the Broker (low-power device)

### 1.1. Install dependencies

```bash
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1.2. Drop the ONNX model in place

Copy a YOLOv11n ONNX file that already includes NMS to `server/static/models/yolo11n_nms.onnx`.

```bash
cp /path/to/yolo11n_nms.onnx server/static/models/
```

### 1.3. Generate TLS assets (required for WebGPU on remote devices)

```bash
cd /dados/sandbox/webgpu-yolo11n
openssl req -x509 -nodes -newkey rsa:4096 \
  -keyout server/key.pem \
  -out server/cert.pem \
  -days 365 \
  -subj "/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"
```

For public deployments use a real certificate issued to the broker’s hostname/IP.

### 1.4. Start the HTTPS REST/WebSocket broker

```bash
uvicorn server.main:app \
  --host 0.0.0.0 \
  --port 8443 \
  --reload \
  --ssl-certfile server/cert.pem \
  --ssl-keyfile server/key.pem
```

Logs show job creation, queue depth, idle worker count, and worker connections in real time. Leave uvicorn running.

---

## 2. Bring WebGPU Workers Online

1. On each GPU-capable device (desktop, laptop, phone):
   - Use Chrome/Edge 125+ or Firefox Nightly.
   - Enable WebGPU if needed (`chrome://flags/#enable-webgpu-developer-features` or `about:config` → `dom.webgpu.enabled=true`).
2. Browse to the broker: `https://<broker-ip-or-host>:8443/`.
3. Accept the self-signed certificate warning if using the generated cert.
4. Wait for the status banner to show `Model loaded (WebGPU). Waiting for jobs…`.

Every connected tab acts as a worker. Leave the tab open (foreground or background). Workers can run on:
- Low-end laptops/tablets to supplement the broker intermittently.
- Smartphones (recent Android/Chrome) for opportunistic GPU bursts.
- High-end desktops for sustained throughput.

Workers receive jobs in round-robin order. When one finishes, it re-enters the idle pool and immediately pulls another job if queued.

---

## 3. Sending Detection Jobs

### 3.1. Using `curl`

```bash
curl -F "image=@/path/to/frame.jpg" \
     --cacert server/cert.pem \
     https://<broker>:8443/detect
```

This works directly from the low-power host or any machine that can reach the broker over HTTPS.

### 3.2. Using the helper CLI

```bash
cd client
pip install requests pillow
python detect.py /path/to/frame.jpg \
  --url https://<broker>:8443/detect \
  --ca-cert ../server/cert.pem
```

The script uploads an image, waits for detections, draws bounding boxes, and saves `<image>_det.jpg`. Extra flags:

| Flag | Description |
|------|-------------|
| `--out path.jpg` | Override the annotated output path. |
| `--ca-cert file.pem` | Trust store for HTTPS (useful when hitting the broker’s self-signed cert from other machines). |
| `--insecure` | Skip TLS verification (debug only). |

### 3.3. Sample assets shipped in `/client`

```bash
# From repo root
curl -F "image=@client/dog.jpg" --cacert server/cert.pem https://localhost:8443/detect
python client/detect.py client/dog.jpg  --url https://localhost:8443/detect --ca-cert server/cert.pem
python client/detect.py client/2_dogs.jpg --url https://localhost:8443/detect --ca-cert server/cert.pem
```

`client/dog_det.jpg` and `client/2_dogs_det.jpg` show expected outputs.

---

## 4. How Job Queueing Works

1. `/detect` accepts every POST immediately, even with zero workers online.
2. Each job is placed into `waiting_jobs` with a unique UUID and stored payload.
3. When a worker is idle, the broker pops the next job (round-robin across workers) and sends it via WebSocket.
4. The worker processes the job, returns detections, and only then becomes eligible for more work.
5. If a worker disconnects mid-job, the broker retires it, clears assignments, and redispatches outstanding jobs to the remaining pool.

This means:
- You can batch many uploads on the headless broker at once.
- Workers can join late and still receive earlier jobs.
- Multiple workers naturally balance the queue without configuration.

---

## 5. Operating Tips

- **Monitoring**: watch `uvicorn` logs (`tail -f server.log`) to see `workers=<n>` / `waiting_jobs=<n>` stats.
- **Scaling workers**: open the worker page on any number of devices. Each new tab adds one worker.
- **Security**: run behind a reverse proxy or use real TLS certs when exposing the broker beyond a trusted LAN/Wi-Fi. Authentication can be layered via FastAPI middleware if needed.
- **Network constraints**: images are base64-encoded inside WebSocket messages; keep uploads under a few MB for best responsiveness on mobile connections.
- **Timeouts**: jobs abort after 30 s. If a device is slow, open more workers or ensure it has a stable connection.

---

## 6. Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|--------------|-----|
| `/detect` hangs until timeout | No workers connected, or all are busy and unable to finish within 30 s | Open a worker tab or reduce job size. |
| Worker shows “WebGPU unavailable” | Browser/OS lacks WebGPU or HTTPS | Update browser, enable WebGPU flags, ensure HTTPS. |
| Adapter name displays “Unknown (API unavailable)” | Browser build doesn’t expose `requestAdapterInfo` | Use a newer browser; functionality unaffected. |
| Certificate warning on workers | Self-signed cert | Install the cert on each device or use a trusted CA. |

---

## 7. Folder Guide

- `server/` — FastAPI app, deps (`requirements.txt`), TLS cert/key, static assets served to workers.
- `server/static/` — Worker UI (`index.html`) and logic (`app.js`) plus ONNX model directory.
- `client/` — Example images, `detect.py` helper, class labels (`yolo_classes.json`).
- `README_RUN.txt` — concise runbook (kept for reference). `README.md` (this file) provides the full distributed scenario overview.

With this setup, you can keep a tiny broker humming on your network while high-performance GPUs and mobile devices lend their WebGPU horsepower whenever they open a browser tab. Happy experimenting!
