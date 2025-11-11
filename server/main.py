import asyncio
import base64
import json
import logging
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional, Set, Tuple

from fastapi import File, FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger("webgpu_yolo11n")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.DEBUG)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

INFER_TIMEOUT_SEC = 30


class WorkerPool:
    """Tracks connected WebSocket workers and which ones are idle."""

    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()
        self._idle: Deque[WebSocket] = deque()

    def register(self, ws: WebSocket) -> None:
        """Add a new worker and mark it idle."""
        self._clients.add(ws)
        self._drop_idle(ws)
        self._idle.append(ws)

    def remove(self, ws: WebSocket) -> None:
        """Remove a worker entirely (e.g., disconnect)."""
        if ws in self._clients:
            self._clients.discard(ws)
        self._drop_idle(ws)

    def mark_idle(self, ws: WebSocket) -> None:
        """Return a worker to the idle queue once it finishes a job."""
        if ws not in self._clients:
            return
        self._drop_idle(ws)
        self._idle.append(ws)

    def acquire(self) -> Optional[WebSocket]:
        """Pop the next idle worker. Returns None if none are available."""
        while self._idle:
            ws = self._idle.popleft()
            if ws in self._clients:
                return ws
        return None

    def total(self) -> int:
        return len(self._clients)

    def idle_count(self) -> int:
        return len(self._idle)

    def contains(self, ws: WebSocket) -> bool:
        return ws in self._clients

    def _drop_idle(self, ws: WebSocket) -> None:
        """Remove any stale references of ws from the idle deque."""
        if not self._idle:
            return
        self._idle = deque(existing for existing in self._idle if existing is not ws)


@dataclass
class JobRecord:
    future: asyncio.Future
    payload: str


class JobQueue:
    """Holds pending jobs, payloads, and worker assignments."""

    def __init__(self) -> None:
        self._records: Dict[str, JobRecord] = {}
        self._assignments: Dict[str, WebSocket] = {}
        self._waiting: Deque[str] = deque()

    def enqueue(self, job_id: str, payload: str, future: asyncio.Future) -> None:
        self._records[job_id] = JobRecord(future=future, payload=payload)
        self._waiting.append(job_id)

    def next_waiting(self) -> Optional[Tuple[str, JobRecord]]:
        while self._waiting:
            job_id = self._waiting.popleft()
            record = self._records.get(job_id)
            if record:
                return job_id, record
        return None

    def requeue(self, job_id: str) -> None:
        if job_id in self._records:
            self._waiting.appendleft(job_id)

    def drop_waiting(self, job_id: str) -> None:
        self._waiting = deque(entry for entry in self._waiting if entry != job_id)

    def assign(self, job_id: str, ws: WebSocket) -> None:
        self._assignments[job_id] = ws

    def pop_assignment(self, job_id: str) -> Optional[WebSocket]:
        return self._assignments.pop(job_id, None)

    def jobs_for_worker(self, ws: WebSocket) -> Tuple[str, ...]:
        return tuple(job_id for job_id, target in self._assignments.items() if target is ws)

    def record(self, job_id: str) -> Optional[JobRecord]:
        return self._records.get(job_id)

    def remove(self, job_id: str) -> Optional[JobRecord]:
        self.drop_waiting(job_id)
        self._assignments.pop(job_id, None)
        return self._records.pop(job_id, None)

    @property
    def pending_count(self) -> int:
        return len(self._records)

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)


# Global orchestrators shared across request handlers.
# - `workers` tracks which WebSockets are connected and available.
# - `jobs` keeps every pending job plus the assignment bookkeeping.
workers = WorkerPool()
jobs = JobQueue()


async def retire_worker(ws: WebSocket, reason: str = "Worker disconnected") -> None:
    """Remove a worker, fail any of its in-flight jobs, and trigger redispatch."""
    if not workers.contains(ws):
        return
    workers.remove(ws)

    affected_jobs = jobs.jobs_for_worker(ws)
    for job_id in affected_jobs:
        record = jobs.remove(job_id)
        if record and not record.future.done():
            record.future.set_result({
                "job_id": job_id,
                "detections": [],
                "time_ms": None,
                "model_info": None,
                "error": reason,
            })

    try:
        await ws.close()
    except Exception:
        pass

    try:
        asyncio.create_task(dispatch_pending_jobs())
    except RuntimeError:
        # Event loop may be shutting down; ignore in that case.
        pass


async def dispatch_job(job_id: str, payload: str) -> Optional[WebSocket]:
    """Send a single job to the next idle worker."""
    while True:
        ws = workers.acquire()
        if not ws:
            return None
        try:
            await ws.send_text(payload)
            jobs.assign(job_id, ws)
            return ws
        except Exception:
            logger.exception(
                "Failed to send job %s to worker %s; retiring worker",
                job_id,
                getattr(ws, "client", "unknown"),
            )
            await retire_worker(ws, "Worker send failed")


async def dispatch_pending_jobs() -> None:
    """Drain the waiting job queue while there are idle workers."""
    dispatched = 0
    while workers.idle_count() and jobs.waiting_count:
        next_job = jobs.next_waiting()
        if not next_job:
            break
        job_id, record = next_job
        assigned_ws = await dispatch_job(job_id, record.payload)
        if not assigned_ws:
            jobs.requeue(job_id)
            break
        dispatched += 1
        logger.debug(
            "Dispatched job %s to %s (idle_workers=%d waiting_jobs=%d)",
            job_id,
            getattr(assigned_ws, "client", "unknown"),
            workers.idle_count(),
            jobs.waiting_count,
        )
    if dispatched:
        logger.debug(
            "Finished dispatch cycle (sent=%d waiting_jobs=%d)",
            dispatched,
            jobs.waiting_count,
        )

@app.post("/detect")
async def detect(image: UploadFile = File(...)):
    """REST endpoint that enqueues an image for inference and waits for the result."""
    image_bytes = await image.read()
    logger.debug("Received /detect request (%s, %d bytes)", image.content_type, len(image_bytes))
    data_url = "data:" + (image.content_type or "image/jpeg") + ";base64," + base64.b64encode(image_bytes).decode("ascii")

    job_id = str(uuid.uuid4())
    fut: asyncio.Future = asyncio.get_event_loop().create_future()
    message = json.dumps({
        "type": "infer",
        "job_id": job_id,
        "image": data_url,
        "params": {"conf": 0.25, "iou": 0.50}
    })
    jobs.enqueue(job_id, message, fut)
    logger.debug(
        "Queued inference job %s; workers=%d pending_jobs=%d waiting_jobs=%d idle_workers=%d",
        job_id,
        workers.total(),
        jobs.pending_count,
        jobs.waiting_count,
        workers.idle_count(),
    )

    await dispatch_pending_jobs()  # Triggers immediate dispatch if any worker is idle.

    try:
        result: Dict[str, Any] = await asyncio.wait_for(fut, timeout=INFER_TIMEOUT_SEC)
        jobs.remove(job_id)
        return JSONResponse(result)
    except asyncio.TimeoutError:
        assigned_ws = jobs.pop_assignment(job_id)
        record = jobs.remove(job_id)
        if assigned_ws:
            await retire_worker(assigned_ws, "Inference timeout from GPU client.")
        if record and not record.future.done():
            record.future.set_exception(asyncio.TimeoutError())
        raise HTTPException(status_code=504, detail="Inference timeout from GPU client.")

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    """WebSocket endpoint used by browser workers (one tab == one worker)."""
    await ws.accept()
    workers.register(ws)
    logger.debug(
        "WebSocket connected: %s (total workers: %d)",
        getattr(ws, "client", "unknown"),
        workers.total(),
    )
    await dispatch_pending_jobs()
    try:
        await ws.send_text(json.dumps({"type": "hello", "msg": "Connected to Python broker."}))
        while True:
            msg = await ws.receive_text()
            try:
                payload = json.loads(msg)
            except json.JSONDecodeError:
                continue

            mtype = payload.get("type")
            if mtype == "hello":
                pass
            elif mtype == "result":
                job_id = payload.get("job_id")
                assigned_ws = jobs.pop_assignment(job_id) if job_id else None
                record = jobs.record(job_id) if job_id else None
                if job_id and record:
                    fut = record.future
                    if not fut.done():
                        detections = payload.get("detections", [])
                        logger.debug(
                            "Received result for job %s (%d detections, %s ms) pending_jobs=%d waiting_jobs=%d",
                            job_id,
                            len(detections),
                            payload.get("time_ms"),
                            jobs.pending_count,
                            jobs.waiting_count,
                        )
                        fut.set_result({
                            "job_id": job_id,
                            "detections": detections,
                            "time_ms": payload.get("time_ms"),
                            "model_info": payload.get("model_info"),
                        })
                        jobs.remove(job_id)
                if assigned_ws and workers.contains(assigned_ws):
                    workers.mark_idle(assigned_ws)
                    await dispatch_pending_jobs()
    except WebSocketDisconnect:
        await retire_worker(ws, "Worker disconnected")
        logger.debug(
            "WebSocket disconnected: %s (total workers: %d)",
            getattr(ws, "client", "unknown"),
            workers.total(),
        )
    except Exception:
        logger.exception("WebSocket error for client %s", getattr(ws, "client", "unknown"))
        await retire_worker(ws, "Worker error")

app.mount("/", StaticFiles(directory="server/static", html=True), name="static")

# Run with: uvicorn server.main:app --reload --port 8000
