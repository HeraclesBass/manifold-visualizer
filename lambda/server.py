"""
server.py — FastAPI full-stack server for Manifold Visualizer v9.0.

Serves static files, manifold API, presets CRUD, and GPU rendering.
Runs on the GPU server (YOUR_GPU_SERVER_IP:8124).

Usage:
    python3 lambda/server.py --host 0.0.0.0 --port 8124
"""

import argparse
import asyncio
import io
import json
import logging
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import uvicorn

from gpu_renderer import GPURenderer, FRACTAL_TYPES
from manifolds import GENERATORS, MANIFOLD_INFO, MANIFOLD_PARAMS
from presets import PresetStore
from render_jobs import RenderJobManager, QUALITY_PRESETS, JobStatus

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("server")

# ---------------------------------------------------------------------------
# Protocol Constants (must match remote-gpu.js)
# ---------------------------------------------------------------------------

PROTOCOL_VERSION = 1
FRAME_MSG_SIZE = 560
HEADER_SIZE = 8
PRIMARY_UBO_SIZE = 256
LIGHT_UBO_SIZE = 256
FEATURE_UBO_SIZE = 32
RESP_HEADER_SIZE = 12

MAX_RESOLUTION = (3840, 2160)
WEBP_QUALITY = 90

# ---------------------------------------------------------------------------
# GPU Info Detection
# ---------------------------------------------------------------------------

def detect_gpu_info() -> dict:
    """Query nvidia-smi for GPU information."""
    info = {"name": "unknown", "vram_gb": 0, "driver": "unknown"}
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(", ")
            if len(parts) >= 3:
                info["name"] = parts[0].strip()
                info["vram_gb"] = round(int(parts[1].strip()) / 1024)
                info["driver"] = parts[2].strip()
    except Exception as e:
        log.warning("nvidia-smi failed: %s", e)
    return info


# ---------------------------------------------------------------------------
# Server Application
# ---------------------------------------------------------------------------

# Read version from VERSION file
VERSION_FILE = Path(__file__).parent / "VERSION"
SERVER_VERSION = VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else "9.0.0"

# Paths
REPO_ROOT = Path(__file__).parent.parent
WGSL_JS_PATH = REPO_ROOT / "static" / "js" / "fractals-wgsl.js"
STATIC_DIR = REPO_ROOT / "static"
TEMPLATES_DIR = REPO_ROOT / "templates"
INDEX_HTML = TEMPLATES_DIR / "index.html"

# Preset data directory (persistent, survives redeployment)
DATA_DIR = Path(os.environ.get("MANIFOLD_DATA_DIR", REPO_ROOT))
PRESETS_PATH = DATA_DIR / "presets.json"

app = FastAPI(title="Manifold Visualizer", version=SERVER_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Global state
renderer: GPURenderer | None = None
gpu_info: dict = {}
start_time: float = 0
frames_rendered: int = 0
preset_store: PresetStore | None = None
render_manager: RenderJobManager | None = None
active_ws: WebSocket | None = None  # current WS client for progress messages


@app.on_event("startup")
async def startup():
    global renderer, gpu_info, start_time, preset_store, render_manager
    start_time = time.time()
    gpu_info = detect_gpu_info()
    log.info("GPU: %s (%dGB VRAM, driver %s)", gpu_info["name"], gpu_info["vram_gb"], gpu_info["driver"])

    # Init preset store
    preset_store = PresetStore(str(PRESETS_PATH))
    log.info("Presets: %s", PRESETS_PATH)

    if not WGSL_JS_PATH.exists():
        log.error("WGSL source not found: %s", WGSL_JS_PATH)
        sys.exit(1)

    renderer = GPURenderer(str(WGSL_JS_PATH))
    log.info("GPU renderer ready: %d shaders compiled", renderer.shader_count)
    log.info("Static files: %s", STATIC_DIR)
    log.info("Index: %s", INDEX_HTML)

    # v10.0: Init render job manager
    render_manager = RenderJobManager(renderer)
    asyncio.create_task(render_manager.start_cleanup_loop())
    log.info("Render job manager ready (output: %s)", render_manager.output_dir)


# ---------------------------------------------------------------------------
# Index Route (GET /)
# ---------------------------------------------------------------------------

@app.get("/")
async def index():
    if INDEX_HTML.exists():
        return FileResponse(str(INDEX_HTML), media_type="text/html")
    return JSONResponse({"error": "index.html not found"}, status_code=404)


# ---------------------------------------------------------------------------
# Health + GPU Info
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    uptime = time.time() - start_time
    return JSONResponse({
        "status": "ok",
        "version": SERVER_VERSION,
        "gpu": gpu_info["name"],
        "vram_gb": gpu_info["vram_gb"],
        "driver": gpu_info["driver"],
        "shaders": renderer.shader_count if renderer else 0,
        "uptime_s": round(uptime),
        "frames_rendered": frames_rendered,
    })


@app.get("/api/gpu/info")
async def gpu_info_endpoint():
    """GPU info — replaces the old probe endpoint. Always available since app IS on the GPU."""
    uptime = time.time() - start_time
    return JSONResponse({
        "ok": True,
        "gpu": gpu_info["name"],
        "vram_gb": gpu_info["vram_gb"],
        "driver": gpu_info["driver"],
        "shaders": renderer.shader_count if renderer else 0,
        "uptime_s": round(uptime),
        "frames_rendered": frames_rendered,
    })


# ---------------------------------------------------------------------------
# Manifold API
# ---------------------------------------------------------------------------

@app.get("/api/manifolds")
async def list_manifolds():
    manifolds = {}
    for name in GENERATORS:
        info = MANIFOLD_INFO.get(name, {})
        manifolds[name] = {
            "category": info.get("category", "classic"),
            "has_params": bool(MANIFOLD_PARAMS.get(name)),
        }
    return JSONResponse({"manifolds": manifolds})


@app.get("/api/manifold/{manifold_type}")
async def get_manifold(manifold_type: str, request: Request):
    if manifold_type not in GENERATORS:
        return JSONResponse(
            {"error": f"Unknown manifold type: {manifold_type}", "available": list(GENERATORS.keys())},
            status_code=404,
        )

    resolution = int(request.query_params.get("resolution", 30))
    resolution = max(4, min(resolution, 120))

    # Collect per-manifold params from query string
    kwargs = {}
    param_defs = MANIFOLD_PARAMS.get(manifold_type, {})
    for pname in param_defs:
        val = request.query_params.get(pname)
        if val is not None:
            try:
                kwargs[pname] = float(val)
            except (TypeError, ValueError):
                pass

    # Mesh generators are CPU-bound — run in thread pool
    result = await asyncio.to_thread(GENERATORS[manifold_type], resolution, **kwargs)

    # GPU fractals return a config dict instead of mesh data
    if isinstance(result, dict) and result.get("gpu_fractal"):
        result["params"] = {**result.get("params", {}), **kwargs}
        result["info"] = MANIFOLD_INFO.get(manifold_type, {})
        return JSONResponse(result)

    verts, faces, normals, curvature = result

    info = MANIFOLD_INFO.get(manifold_type, {})
    return JSONResponse({
        "type": manifold_type,
        "vertices": verts,
        "faces": faces,
        "normals": normals,
        "curvature": curvature,
        "params": {"resolution": resolution, **kwargs},
        "info": info,
    })


@app.get("/api/manifold/{manifold_type}/params")
async def manifold_params(manifold_type: str):
    if manifold_type not in GENERATORS:
        return JSONResponse({"error": f"Unknown manifold type: {manifold_type}"}, status_code=404)
    params = MANIFOLD_PARAMS.get(manifold_type, {})
    info = MANIFOLD_INFO.get(manifold_type, {})
    return JSONResponse({"type": manifold_type, "params": params, "info": info})


# ---------------------------------------------------------------------------
# Presets CRUD
# ---------------------------------------------------------------------------

@app.get("/api/presets")
async def list_presets():
    return JSONResponse(preset_store.list_all())


@app.get("/api/presets/{name:path}")
async def get_preset(name: str):
    preset = preset_store.get(name)
    if preset is None:
        return JSONResponse({"error": f"Preset not found: {name}"}, status_code=404)
    return JSONResponse(preset)


@app.post("/api/presets")
async def save_preset(request: Request):
    body = await request.json()
    if not body or "name" not in body:
        return JSONResponse({"error": "Preset must have a 'name' field"}, status_code=400)
    result, status = preset_store.save(body)
    return JSONResponse(result, status_code=status)


@app.delete("/api/presets/{name:path}")
async def delete_preset(name: str):
    result, status = preset_store.delete(name)
    return JSONResponse(result, status_code=status)


# ---------------------------------------------------------------------------
# HQ Render API (v10.0)
# ---------------------------------------------------------------------------

@app.get("/api/render/presets")
async def render_presets():
    """Return available quality presets."""
    return JSONResponse({k: {"label": v["label"], "resolution_scale": v["resolution_scale"],
                             "steps": v["steps"], "pt_passes": v["pt_passes"]}
                         for k, v in QUALITY_PRESETS.items()})


@app.post("/api/render/snapshot")
async def submit_snapshot(request: Request):
    """Submit a snapshot render job.

    Body JSON: { fractal_type, uniforms (base64), lights (base64), features (base64),
                 width, height, quality, format }
    """
    import base64

    if not render_manager:
        return JSONResponse({"error": "Render manager not initialized"}, status_code=503)
    if render_manager.is_busy:
        return JSONResponse({"error": "A render job is already active"}, status_code=409)

    body = await request.json()
    fractal_type = body.get("fractal_type", "mandelbulb")
    if fractal_type not in FRACTAL_TYPES:
        return JSONResponse({"error": f"Unknown fractal type: {fractal_type}"}, status_code=400)

    try:
        uniforms = base64.b64decode(body["uniforms"])
        lights = base64.b64decode(body["lights"])
        features = base64.b64decode(body["features"])
    except (KeyError, Exception) as e:
        return JSONResponse({"error": f"Missing or invalid UBO data: {e}"}, status_code=400)

    width = int(body.get("width", 1920))
    height = int(body.get("height", 1080))
    quality = body.get("quality", "standard")
    fmt = body.get("format", "png")

    if quality not in QUALITY_PRESETS:
        return JSONResponse({"error": f"Unknown quality preset: {quality}"}, status_code=400)
    if fmt not in ("png", "exr"):
        return JSONResponse({"error": f"Invalid format: {fmt}. Use png or exr"}, status_code=400)

    # Wire WS progress callback
    async def ws_progress(msg):
        if active_ws:
            try:
                await active_ws.send_json(msg)
            except Exception:
                pass
    render_manager.set_ws_callback(ws_progress)

    job = render_manager.submit_snapshot(
        fractal_type, uniforms, lights, features, width, height, quality, fmt
    )
    return JSONResponse(job.to_dict(), status_code=202)


@app.post("/api/render/video")
async def submit_video(request: Request):
    """Submit a video render job.

    Body JSON: { fractal_type, keyframes (base64), keyframe_count,
                 lights (base64), features (base64), width, height, quality, fps,
                 audio (base64, optional) }
    """
    import base64

    if not render_manager:
        return JSONResponse({"error": "Render manager not initialized"}, status_code=503)
    if render_manager.is_busy:
        return JSONResponse({"error": "A render job is already active"}, status_code=409)

    body = await request.json()
    fractal_type = body.get("fractal_type", "mandelbulb")
    if fractal_type not in FRACTAL_TYPES:
        return JSONResponse({"error": f"Unknown fractal type: {fractal_type}"}, status_code=400)

    try:
        keyframes = base64.b64decode(body["keyframes"])
        lights = base64.b64decode(body["lights"])
        features = base64.b64decode(body["features"])
    except (KeyError, Exception) as e:
        return JSONResponse({"error": f"Missing or invalid data: {e}"}, status_code=400)

    keyframe_count = int(body.get("keyframe_count", 0))
    if keyframe_count < 1:
        return JSONResponse({"error": "No keyframes provided"}, status_code=400)

    width = int(body.get("width", 1920))
    height = int(body.get("height", 1080))
    quality = body.get("quality", "standard")
    fps = int(body.get("fps", 30))

    if quality not in QUALITY_PRESETS:
        return JSONResponse({"error": f"Unknown quality preset: {quality}"}, status_code=400)

    # Decode optional audio track (WebM/Opus from browser MediaRecorder)
    audio_data = b""
    if body.get("audio"):
        try:
            audio_data = base64.b64decode(body["audio"])
            log.info("Audio track received: %d bytes", len(audio_data))
        except Exception as e:
            log.warning("Audio decode failed (continuing without audio): %s", e)
            audio_data = b""

    async def ws_progress(msg):
        if active_ws:
            try:
                await active_ws.send_json(msg)
            except Exception:
                pass
    render_manager.set_ws_callback(ws_progress)

    job = render_manager.submit_video(
        fractal_type, keyframes, keyframe_count, lights, features,
        width, height, quality, fps, audio_data=audio_data,
    )
    return JSONResponse(job.to_dict(), status_code=202)


@app.get("/api/render/jobs")
async def list_render_jobs():
    if not render_manager:
        return JSONResponse([])
    return JSONResponse(render_manager.list_jobs())


@app.get("/api/render/{job_id}")
async def get_render_job(job_id: str):
    if not render_manager:
        return JSONResponse({"error": "Not initialized"}, status_code=503)
    job = render_manager.get_job(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return JSONResponse(job.to_dict())


@app.get("/api/render/{job_id}/download")
async def download_render(job_id: str):
    if not render_manager:
        return JSONResponse({"error": "Not initialized"}, status_code=503)
    job = render_manager.get_job(job_id)
    if not job or not job.output_path or not os.path.exists(job.output_path):
        return JSONResponse({"error": "File not found"}, status_code=404)

    media_types = {
        "png": "image/png",
        "exr": "image/x-exr",
        "mp4": "video/mp4",
    }
    media_type = media_types.get(job.format, "application/octet-stream")
    filename = f"manifold-{job.job_id}.{job.format}"
    return FileResponse(job.output_path, media_type=media_type, filename=filename)


@app.get("/api/render/{job_id}/thumbnail")
async def render_thumbnail(job_id: str):
    if not render_manager:
        return JSONResponse({"error": "Not initialized"}, status_code=503)
    job = render_manager.get_job(job_id)
    if not job or not job.thumbnail_path or not os.path.exists(job.thumbnail_path):
        return JSONResponse({"error": "Thumbnail not found"}, status_code=404)
    return FileResponse(job.thumbnail_path, media_type="image/jpeg")


@app.delete("/api/render/{job_id}")
async def delete_render_job(job_id: str):
    if not render_manager:
        return JSONResponse({"error": "Not initialized"}, status_code=503)
    if render_manager.delete_job(job_id):
        return JSONResponse({"ok": True})
    return JSONResponse({"error": "Job not found"}, status_code=404)


# ---------------------------------------------------------------------------
# WebSocket Render Endpoint
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    global frames_rendered, active_ws
    await ws.accept()
    active_ws = ws
    log.info("Client connected from %s", ws.client.host if ws.client else "unknown")

    # Send handshake
    handshake = {
        "type": "handshake",
        "version": SERVER_VERSION,
        "gpu": gpu_info["name"],
        "vram_gb": gpu_info["vram_gb"],
        "driver": gpu_info["driver"],
        "shaders": renderer.shader_count if renderer else 0,
        "max_resolution": list(MAX_RESOLUTION),
        "supported_formats": ["webp", "raw"],
        "capabilities": ["realtime", "snapshot", "video"],
    }
    await ws.send_json(handshake)

    # Wait for ready confirmation
    try:
        ready_msg = await asyncio.wait_for(ws.receive_text(), timeout=10.0)
        ready = json.loads(ready_msg)
        if ready.get("type") != "ready":
            log.warning("Unexpected ready message: %s", ready)
    except asyncio.TimeoutError:
        log.warning("Client handshake timeout")
        await ws.close(1000, "Handshake timeout")
        return
    except Exception as e:
        log.warning("Handshake error: %s", e)
        await ws.close(1000, "Handshake error")
        return

    log.info("Client ready (v%s)", ready.get("version", "?"))

    # v10.0: Message loop — handles keepalive pings and text commands.
    # Real-time frame streaming removed; A100 used for offline HQ renders only.
    try:
        while True:
            msg = await ws.receive()
            msg_type = msg.get("type", "")

            if msg_type == "websocket.disconnect":
                break

            # Text messages: keepalive pings + JSON control messages
            if "text" in msg:
                text = msg["text"]
                if text == "ping":
                    await ws.send_text("pong")
                    continue
                # Parse JSON control messages (future: render cancel, etc.)
                try:
                    ctrl = json.loads(text)
                    log.debug("Control message: %s", ctrl.get("type", "unknown"))
                except (json.JSONDecodeError, ValueError):
                    pass
                continue

            # Binary messages: ignored in v10.0 (no real-time frame streaming)
            if "bytes" in msg:
                data = msg["bytes"]
                if data and len(data) >= FRAME_MSG_SIZE:
                    log.debug("Binary frame received (%d bytes) — ignored in v10.0", len(data))
                continue

    except WebSocketDisconnect:
        log.info("Client disconnected")
    except Exception as e:
        log.error("WebSocket error: %s", e)
    finally:
        if active_ws is ws:
            active_ws = None


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Manifold Visualizer Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8124)
    args = parser.parse_args()

    log.info("Starting Manifold Visualizer v%s on %s:%d", SERVER_VERSION, args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
