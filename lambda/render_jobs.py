"""
render_jobs.py — HQ render job manager for Manifold Visualizer v10.0.

Manages snapshot (single frame at max quality) and video (keyframe sequence → MP4)
render jobs on the A100 GPU server. Jobs run as background asyncio.Tasks with
progress reporting via WebSocket.
"""

import asyncio
import io
import logging
import os
import shutil
import struct
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

log = logging.getLogger("render_jobs")

# ---------------------------------------------------------------------------
# Quality Presets
# ---------------------------------------------------------------------------

QUALITY_PRESETS = {
    "draft": {
        "label": "Draft",
        "resolution_scale": 1,
        "max_resolution": (1920, 1080),
        "steps": 256,
        "epsilon_mult": 1.0,
        "ao_samples": 2,
        "pt_passes": 0,
    },
    "standard": {
        "label": "Standard",
        "resolution_scale": 2,
        "max_resolution": (3840, 2160),
        "steps": 512,
        "epsilon_mult": 0.5,
        "ao_samples": 5,
        "pt_passes": 0,
    },
    "ultra": {
        "label": "Ultra",
        "resolution_scale": 4,
        "max_resolution": (3840, 2160),
        "steps": 1024,
        "epsilon_mult": 0.25,
        "ao_samples": 5,
        "pt_passes": 8,
    },
    "extreme": {
        "label": "Extreme",
        "resolution_scale": 4,
        "max_resolution": (7680, 4320),
        "steps": 2048,
        "epsilon_mult": 0.1,
        "ao_samples": 5,
        "pt_passes": 32,
    },
}

# UBO slot offsets (float32 indices within 256-byte primary UBO)
SLOT_QUALITY_STEPS = 15
SLOT_QUALITY_EPSILON = 19
SLOT_AO_SAMPLES = 49
SLOT_SHADOW_JITTER = 59

# Feature UBO slot offsets (float32 indices within 32-byte feature UBO)
FEAT_PATH_TRACE_MODE = 3
FEAT_PATH_TRACE_DEPTH = 4


class JobType(str, Enum):
    SNAPSHOT = "snapshot"
    VIDEO = "video"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RENDERING = "rendering"
    ENCODING = "encoding"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class RenderJob:
    job_id: str
    job_type: JobType
    status: JobStatus = JobStatus.QUEUED
    quality: str = "standard"
    format: str = "png"  # png, exr (snapshot) or mp4 (video)
    width: int = 1920
    height: int = 1080
    progress: float = 0.0
    progress_text: str = ""
    output_path: Optional[str] = None
    thumbnail_path: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    error: Optional[str] = None
    # Snapshot-specific
    fractal_type: str = ""
    uniforms: bytes = b""
    lights: bytes = b""
    features: bytes = b""
    pt_passes: int = 0
    # Video-specific
    keyframes: bytes = b""
    keyframe_count: int = 0
    fps: int = 30
    audio_data: bytes = b""  # WebM/Opus audio from browser MediaRecorder
    # Internal
    task: Optional[asyncio.Task] = field(default=None, repr=False)

    def to_dict(self):
        return {
            "job_id": self.job_id,
            "type": self.job_type.value,
            "status": self.status.value,
            "quality": self.quality,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "progress": round(self.progress, 2),
            "progress_text": self.progress_text,
            "output_path": f"/api/render/{self.job_id}/download" if self.output_path else None,
            "thumbnail_path": f"/api/render/{self.job_id}/thumbnail" if self.thumbnail_path else None,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "error": self.error,
        }


def apply_quality_overrides(uniforms: bytes, features: bytes, preset_name: str) -> tuple[bytes, bytes]:
    """Modify packed UBO bytes in-place with quality preset overrides."""
    preset = QUALITY_PRESETS.get(preset_name, QUALITY_PRESETS["standard"])
    u = bytearray(uniforms)
    f = bytearray(features)

    # Override primary UBO slots
    struct.pack_into("<f", u, SLOT_QUALITY_STEPS * 4, float(preset["steps"]))
    # Scale epsilon relative to current value
    current_eps = struct.unpack_from("<f", u, SLOT_QUALITY_EPSILON * 4)[0]
    new_eps = current_eps * preset["epsilon_mult"]
    struct.pack_into("<f", u, SLOT_QUALITY_EPSILON * 4, new_eps)
    struct.pack_into("<i", u, SLOT_AO_SAMPLES * 4, preset["ao_samples"])

    # Enable path tracing if preset requires it
    if preset["pt_passes"] > 0:
        struct.pack_into("<f", f, FEAT_PATH_TRACE_MODE * 4, 1.0)
        struct.pack_into("<f", f, FEAT_PATH_TRACE_DEPTH * 4, 1.0)

    return bytes(u), bytes(f)


def _golden_ratio_jitter(pass_idx: int) -> float:
    """Golden ratio quasi-random sequence for shadow jitter per PT pass."""
    phi = (1 + 5 ** 0.5) / 2
    return (pass_idx * phi) % 1.0


# ---------------------------------------------------------------------------
# Render Job Manager
# ---------------------------------------------------------------------------

# Use MANIFOLD_DATA_DIR for render output (systemd ReadWritePaths allows it)
RENDER_DIR = Path(os.environ.get("MANIFOLD_DATA_DIR", "/tmp")) / "renders"
MAX_JOBS = 10
JOB_TTL = 3600  # 1 hour


class RenderJobManager:
    def __init__(self, renderer, output_dir: str = str(RENDER_DIR)):
        self.renderer = renderer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, RenderJob] = {}
        self._active_job: Optional[str] = None
        self._ws_callback = None  # set by server.py to send progress
        self._cleanup_task: Optional[asyncio.Task] = None

    def set_ws_callback(self, cb):
        """Set callback for sending progress messages via WebSocket."""
        self._ws_callback = cb

    @property
    def is_busy(self) -> bool:
        return self._active_job is not None

    async def _send_progress(self, job: RenderJob):
        """Send job progress via WS callback."""
        if self._ws_callback:
            try:
                await self._ws_callback({
                    "type": "render_progress",
                    "job_id": job.job_id,
                    "status": job.status.value,
                    "progress": round(job.progress, 2),
                    "progress_text": job.progress_text,
                })
            except Exception:
                pass

    def submit_snapshot(
        self,
        fractal_type: str,
        uniforms: bytes,
        lights: bytes,
        features: bytes,
        width: int,
        height: int,
        quality: str = "standard",
        fmt: str = "png",
    ) -> RenderJob:
        if self._active_job:
            raise RuntimeError("A render job is already active")

        preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["standard"])
        pt_passes = preset["pt_passes"]

        # Apply resolution scale
        scale = preset["resolution_scale"]
        max_w, max_h = preset["max_resolution"]
        w = min(width * scale, max_w)
        h = min(height * scale, max_h)

        job = RenderJob(
            job_id=str(uuid.uuid4())[:8],
            job_type=JobType.SNAPSHOT,
            quality=quality,
            format=fmt,
            width=w,
            height=h,
            fractal_type=fractal_type,
            uniforms=uniforms,
            lights=lights,
            features=features,
            pt_passes=pt_passes,
        )
        self.jobs[job.job_id] = job
        self._active_job = job.job_id
        self._trim_old_jobs()

        job.task = asyncio.create_task(self._run_snapshot(job))
        return job

    def submit_video(
        self,
        fractal_type: str,
        keyframes: bytes,
        keyframe_count: int,
        lights: bytes,
        features: bytes,
        width: int,
        height: int,
        quality: str = "standard",
        fps: int = 30,
        audio_data: bytes = b"",
    ) -> RenderJob:
        if self._active_job:
            raise RuntimeError("A render job is already active")

        preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["standard"])
        scale = preset["resolution_scale"]
        max_w, max_h = preset["max_resolution"]
        w = min(width * scale, max_w)
        h = min(height * scale, max_h)

        job = RenderJob(
            job_id=str(uuid.uuid4())[:8],
            job_type=JobType.VIDEO,
            quality=quality,
            format="mp4",
            width=w,
            height=h,
            fractal_type=fractal_type,
            lights=lights,
            features=features,
            keyframes=keyframes,
            keyframe_count=keyframe_count,
            fps=fps,
            audio_data=audio_data,
        )
        self.jobs[job.job_id] = job
        self._active_job = job.job_id
        self._trim_old_jobs()

        job.task = asyncio.create_task(self._run_video(job))
        return job

    def get_job(self, job_id: str) -> Optional[RenderJob]:
        return self.jobs.get(job_id)

    def list_jobs(self) -> list[dict]:
        return [j.to_dict() for j in sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)]

    def cancel_job(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False
        if job.task and not job.task.done():
            job.task.cancel()
        job.status = JobStatus.CANCELLED
        if self._active_job == job_id:
            self._active_job = None
        return True

    def delete_job(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False
        self.cancel_job(job_id)
        # Clean up files
        if job.output_path and os.path.exists(job.output_path):
            os.remove(job.output_path)
        if job.thumbnail_path and os.path.exists(job.thumbnail_path):
            os.remove(job.thumbnail_path)
        del self.jobs[job_id]
        return True

    def cleanup_expired(self):
        """Remove jobs older than TTL."""
        now = time.time()
        expired = [jid for jid, j in self.jobs.items()
                   if now - j.created_at > JOB_TTL and j.status in (JobStatus.COMPLETE, JobStatus.FAILED, JobStatus.CANCELLED)]
        for jid in expired:
            self.delete_job(jid)
        if expired:
            log.info("Cleaned up %d expired render jobs", len(expired))

    def _trim_old_jobs(self):
        """Keep at most MAX_JOBS, removing oldest completed first."""
        completed = sorted(
            [(jid, j) for jid, j in self.jobs.items() if j.status in (JobStatus.COMPLETE, JobStatus.FAILED, JobStatus.CANCELLED)],
            key=lambda x: x[1].created_at
        )
        while len(self.jobs) > MAX_JOBS and completed:
            jid, _ = completed.pop(0)
            self.delete_job(jid)

    async def _run_snapshot(self, job: RenderJob):
        """Execute a snapshot render job."""
        try:
            job.status = JobStatus.RENDERING
            job.progress_text = "Rendering..."
            await self._send_progress(job)

            u_bytes, f_bytes = apply_quality_overrides(job.uniforms, job.features, job.quality)
            pt_passes = job.pt_passes

            if pt_passes > 0:
                # Multi-pass path trace accumulation
                job.progress_text = f"Path tracing (0/{pt_passes})"
                await self._send_progress(job)

                accumulated = await asyncio.to_thread(
                    self.renderer.render_frame_accumulated,
                    job.fractal_type, u_bytes, job.lights, f_bytes,
                    job.width, job.height, pt_passes,
                )

                job.progress = 0.8
                job.progress_text = "Encoding..."
                await self._send_progress(job)
            else:
                # Single pass HQ render
                accumulated = await asyncio.to_thread(
                    self.renderer.render_frame_hq,
                    job.fractal_type, u_bytes, job.lights, f_bytes,
                    job.width, job.height,
                )
                job.progress = 0.8
                job.progress_text = "Encoding..."
                await self._send_progress(job)

            # Encode output
            out_path = self.output_dir / f"{job.job_id}.{job.format}"
            thumb_path = self.output_dir / f"{job.job_id}_thumb.jpg"

            if job.format == "exr":
                await asyncio.to_thread(self._save_exr, accumulated, str(out_path), job.width, job.height)
            else:
                await asyncio.to_thread(self._save_png, accumulated, str(out_path))

            # Generate thumbnail
            await asyncio.to_thread(self._save_thumbnail, accumulated, str(thumb_path))

            job.output_path = str(out_path)
            job.thumbnail_path = str(thumb_path)
            job.status = JobStatus.COMPLETE
            job.progress = 1.0
            job.progress_text = "Complete"
            job.completed_at = time.time()
            await self._send_progress(job)
            log.info("Snapshot complete: %s (%dx%d, %s)", job.job_id, job.width, job.height, job.quality)

        except asyncio.CancelledError:
            job.status = JobStatus.CANCELLED
            job.progress_text = "Cancelled"
            await self._send_progress(job)
        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = str(e)
            job.progress_text = f"Failed: {e}"
            await self._send_progress(job)
            log.error("Snapshot failed: %s — %s", job.job_id, e)
        finally:
            if self._active_job == job.job_id:
                self._active_job = None

    async def _run_video(self, job: RenderJob):
        """Execute a video render job: render keyframes → pipe to ffmpeg → MP4."""
        ffmpeg_proc = None
        audio_path = None
        try:
            job.status = JobStatus.RENDERING
            await self._send_progress(job)

            preset = QUALITY_PRESETS.get(job.quality, QUALITY_PRESETS["standard"])
            u_template, f_bytes = apply_quality_overrides(
                job.keyframes[:256], job.features, job.quality
            )

            out_path = self.output_dir / f"{job.job_id}.mp4"
            thumb_path = self.output_dir / f"{job.job_id}_thumb.jpg"

            # Save audio to temp file if provided
            has_audio = len(job.audio_data) > 0
            if has_audio:
                audio_path = self.output_dir / f"{job.job_id}_audio.webm"
                audio_path.write_bytes(job.audio_data)
                log.info("Audio track saved: %s (%d bytes)", audio_path, len(job.audio_data))

            # Start ffmpeg process: reads raw RGB24 from stdin, outputs MP4
            # If audio is available, add it as a second input and mux together
            ffmpeg_cmd = [
                "ffmpeg", "-y",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{job.width}x{job.height}",
                "-r", str(job.fps),
                "-i", "pipe:0",
            ]
            if has_audio:
                ffmpeg_cmd += ["-i", str(audio_path)]
            ffmpeg_cmd += [
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
            ]
            if has_audio:
                ffmpeg_cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
            else:
                ffmpeg_cmd += ["-an"]  # no audio stream
            ffmpeg_cmd += [
                "-movflags", "+faststart",
                str(out_path),
            ]

            ffmpeg_proc = await asyncio.create_subprocess_exec(
                *ffmpeg_cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )

            # Each keyframe is 256 bytes of primary UBO data
            # (lights and features are shared across all frames)
            KEYFRAME_SIZE = 256
            first_frame_pixels = None

            for i in range(job.keyframe_count):
                if job.task and job.task.cancelled():
                    break

                offset = i * KEYFRAME_SIZE
                frame_uniforms = job.keyframes[offset:offset + KEYFRAME_SIZE]
                if len(frame_uniforms) < KEYFRAME_SIZE:
                    break

                # Apply quality overrides to this frame
                frame_u, _ = apply_quality_overrides(frame_uniforms, job.features, job.quality)

                # Vary shadow jitter per frame for temporal diversity
                frame_u_mut = bytearray(frame_u)
                struct.pack_into("<f", frame_u_mut, SLOT_SHADOW_JITTER * 4, _golden_ratio_jitter(i))
                frame_u = bytes(frame_u_mut)

                # Render frame
                pixels = await asyncio.to_thread(
                    self.renderer.render_frame_hq,
                    job.fractal_type, frame_u, job.lights, f_bytes,
                    job.width, job.height,
                )

                if first_frame_pixels is None:
                    first_frame_pixels = pixels.copy()

                # Convert float32 RGBA to uint8 RGB for ffmpeg
                rgb_f = np.nan_to_num(pixels[:, :, :3], nan=0.0, posinf=1.0, neginf=0.0)
                rgb = np.clip(rgb_f * 255, 0, 255).astype(np.uint8)

                # Pipe to ffmpeg
                ffmpeg_proc.stdin.write(rgb.tobytes())
                await ffmpeg_proc.stdin.drain()

                # Update progress
                job.progress = (i + 1) / job.keyframe_count * 0.9  # Reserve 10% for encoding
                job.progress_text = f"Rendering frame {i + 1}/{job.keyframe_count}"
                if i % 5 == 0:
                    await self._send_progress(job)

            # Close stdin and wait for ffmpeg to finish
            ffmpeg_proc.stdin.close()
            job.status = JobStatus.ENCODING
            job.progress = 0.9
            job.progress_text = "Encoding MP4..."
            await self._send_progress(job)

            _, stderr = await asyncio.wait_for(ffmpeg_proc.communicate(), timeout=120)
            if ffmpeg_proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {stderr.decode()[-500:]}")

            # Generate thumbnail from first frame
            if first_frame_pixels is not None:
                await asyncio.to_thread(self._save_thumbnail, first_frame_pixels, str(thumb_path))

            job.output_path = str(out_path)
            job.thumbnail_path = str(thumb_path) if first_frame_pixels is not None else None
            job.status = JobStatus.COMPLETE
            job.progress = 1.0
            job.progress_text = "Complete"
            job.completed_at = time.time()
            await self._send_progress(job)
            log.info("Video complete: %s (%dx%d, %d frames, %s)",
                     job.job_id, job.width, job.height, job.keyframe_count, job.quality)

        except asyncio.CancelledError:
            job.status = JobStatus.CANCELLED
            job.progress_text = "Cancelled"
            await self._send_progress(job)
        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = str(e)
            job.progress_text = f"Failed: {e}"
            await self._send_progress(job)
            log.error("Video failed: %s — %s", job.job_id, e)
        finally:
            if ffmpeg_proc and ffmpeg_proc.returncode is None:
                try:
                    ffmpeg_proc.kill()
                except ProcessLookupError:
                    pass
            # Clean up temp audio file
            if audio_path and audio_path.exists():
                try:
                    audio_path.unlink()
                except OSError:
                    pass
            if self._active_job == job.job_id:
                self._active_job = None

    @staticmethod
    def _save_png(pixels: np.ndarray, path: str):
        """Save float32 RGBA array as PNG."""
        rgb_f = np.nan_to_num(pixels[:, :, :3], nan=0.0, posinf=1.0, neginf=0.0)
        rgb = np.clip(rgb_f * 255, 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb, "RGB")
        img.save(path, format="PNG", optimize=True)

    @staticmethod
    def _save_exr(pixels: np.ndarray, path: str, width: int, height: int):
        """Save float32 RGBA array as EXR (requires OpenEXR or fallback to 16-bit PNG)."""
        try:
            import OpenEXR
            import Imath
            header = OpenEXR.Header(width, height)
            half_chan = Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
            header["channels"] = {"R": half_chan, "G": half_chan, "B": half_chan, "A": half_chan}
            exr = OpenEXR.OutputFile(path, header)
            r = pixels[:, :, 0].astype(np.float32).tobytes()
            g = pixels[:, :, 1].astype(np.float32).tobytes()
            b = pixels[:, :, 2].astype(np.float32).tobytes()
            a = pixels[:, :, 3].astype(np.float32).tobytes()
            exr.writePixels({"R": r, "G": g, "B": b, "A": a})
            exr.close()
        except ImportError:
            # Fallback: save as 16-bit PNG if OpenEXR not available
            rgb_16 = np.clip(pixels[:, :, :3] * 65535, 0, 65535).astype(np.uint16)
            img = Image.fromarray(rgb_16, "RGB")
            fallback_path = path.rsplit(".", 1)[0] + ".png"
            img.save(fallback_path, format="PNG")
            # Rename so the job path is correct
            if fallback_path != path:
                os.rename(fallback_path, path)
            log.warning("OpenEXR not available, saved as 16-bit PNG: %s", path)

    @staticmethod
    def _save_thumbnail(pixels: np.ndarray, path: str, size: tuple = (192, 108)):
        """Generate a small JPEG thumbnail from float32 pixels."""
        rgb_f = np.nan_to_num(pixels[:, :, :3], nan=0.0, posinf=1.0, neginf=0.0)
        rgb = np.clip(rgb_f * 255, 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb, "RGB")
        img.thumbnail(size, Image.LANCZOS)
        img.save(path, format="JPEG", quality=85)

    async def start_cleanup_loop(self):
        """Background loop: clean expired jobs every 5 minutes."""
        while True:
            await asyncio.sleep(300)
            self.cleanup_expired()
