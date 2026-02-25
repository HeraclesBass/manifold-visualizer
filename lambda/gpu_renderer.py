"""
gpu_renderer.py — wgpu-py compute dispatch for all 11 fractal types.

Extracts WGSL shader source from fractals-wgsl.js, pre-compiles all 11 pipelines
at startup, and renders frames on demand. Same shaders as the browser WebGPU path.
"""

import re
import os
import math
import struct
import logging
import numpy as np

log = logging.getLogger("gpu_renderer")

# ---------------------------------------------------------------------------
# WGSL Shader Extraction from fractals-wgsl.js
# ---------------------------------------------------------------------------

# Fractal types in order (matches browser GPU_FRACTALS)
FRACTAL_TYPES = [
    "mandelbulb", "julia3d", "mandelbox", "sierpinski", "kalibox",
    "pseudokleinian", "amazingsurf", "mengermbox", "bristorbrot",
    "amazingbox", "quatmandelbrot",
]

# Maps JS export name prefix to fractal type
_FRACTAL_NAME_MAP = {
    "MANDELBULB": "mandelbulb",
    "JULIA3D": "julia3d",
    "MANDELBOX": "mandelbox",
    "SIERPINSKI": "sierpinski",
    "KALI": "kalibox",
    "PSEUDOKLEINIAN": "pseudokleinian",
    "AMAZINGSURF": "amazingsurf",
    "MENGERMBOX": "mengermbox",
    "BRISTORBROT": "bristorbrot",
    "AMAZINGBOX": "amazingbox",
    "QUATMANDELBROT": "quatmandelbrot",
}


def _extract_tagged_wgsl(js_source: str, const_name: str) -> str:
    """Extract a /* wgsl */ tagged template literal by its export const name."""
    # Pattern: export const NAME = /* wgsl */ `...`
    pattern = rf"(?:export\s+)?const\s+{re.escape(const_name)}\s*=\s*/\*\s*wgsl\s*\*/\s*`((?:[^`\\]|\\[`\\])*)`"
    m = re.search(pattern, js_source, re.DOTALL)
    if not m:
        raise ValueError(f"Could not extract WGSL constant: {const_name}")
    return m.group(1)


def _extract_main_body_template(js_source: str) -> str:
    """Extract the WGSL_MAIN_BODY function template (contains ${iterMult} markers)."""
    pattern = r"(?:export\s+)?const\s+WGSL_MAIN_BODY\s*=\s*\(\s*iterMult\s*\)\s*=>\s*/\*\s*wgsl\s*\*/\s*`((?:[^`\\]|\\[`\\])*)`"
    m = re.search(pattern, js_source, re.DOTALL)
    if not m:
        raise ValueError("Could not extract WGSL_MAIN_BODY template")
    return m.group(1)


def _extract_iter_mult(js_source: str, prefix: str) -> str:
    """Extract the ITER_MULT constant value for a fractal prefix."""
    pattern = rf"(?:export\s+)?const\s+{re.escape(prefix)}_ITER_MULT\s*=\s*'([^']+)'"
    m = re.search(pattern, js_source)
    if not m:
        raise ValueError(f"Could not extract {prefix}_ITER_MULT")
    return m.group(1)


def extract_shaders(js_path: str) -> dict[str, str]:
    """
    Parse fractals-wgsl.js and return a dict mapping fractal type -> complete WGSL source.

    Replicates the JavaScript template literal assembly:
        WGSL_UNIFORM_STRUCT (with LIGHT_STRUCT + FEATURE_STRUCT inlined)
        + WGSL_UTILS
        + {FRACTAL}_DE
        + WGSL_MAIN_BODY(ITER_MULT)
    """
    with open(js_path, "r") as f:
        js = f.read()

    # Extract shared components
    light_struct = _extract_tagged_wgsl(js, "WGSL_LIGHT_STRUCT")
    feature_struct = _extract_tagged_wgsl(js, "WGSL_FEATURE_STRUCT")
    uniform_struct_raw = _extract_tagged_wgsl(js, "WGSL_UNIFORM_STRUCT")

    # Resolve interpolations in WGSL_UNIFORM_STRUCT
    uniform_struct = uniform_struct_raw.replace(
        "${WGSL_LIGHT_STRUCT}", light_struct
    ).replace(
        "${WGSL_FEATURE_STRUCT}", feature_struct
    )

    utils = _extract_tagged_wgsl(js, "WGSL_UTILS")
    main_body_template = _extract_main_body_template(js)

    shaders = {}
    for prefix, fractal_type in _FRACTAL_NAME_MAP.items():
        de_name = f"{prefix}_DE"
        try:
            de_code = _extract_tagged_wgsl(js, de_name)
        except ValueError:
            log.warning("Could not extract DE for %s, skipping", fractal_type)
            continue

        iter_mult = _extract_iter_mult(js, prefix)
        main_body = main_body_template.replace("${iterMult}", iter_mult)

        shader = uniform_struct + "\n" + utils + "\n" + de_code + "\n" + main_body
        shaders[fractal_type] = shader
        log.info("Extracted shader for %s (iter_mult=%s)", fractal_type, iter_mult)

    return shaders


# ---------------------------------------------------------------------------
# wgpu-py GPU Renderer
# ---------------------------------------------------------------------------

class GPURenderer:
    """
    Pre-compiles all 11 fractal compute pipelines and renders frames on demand.

    Usage:
        renderer = GPURenderer("/path/to/static/js/fractals-wgsl.js")
        rgba16f = renderer.render_frame("mandelbulb", uniforms_bytes, lights_bytes, features_bytes, 1920, 1080)
    """

    def __init__(self, wgsl_js_path: str):
        import wgpu

        # Request high-performance adapter (auto-selects Vulkan on NVIDIA)
        self._adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if not self._adapter:
            raise RuntimeError("No GPU adapter found")

        info = self._adapter.info
        desc = info.get("description", info.get("device", "unknown"))
        log.info("GPU adapter: %s", desc)

        # Reject software renderers (llvmpipe, swiftshader)
        desc_lower = desc.lower() if isinstance(desc, str) else ""
        if "llvmpipe" in desc_lower or "swiftshader" in desc_lower:
            raise RuntimeError(
                f"Only got software adapter ({desc}). "
                "Install NVIDIA Vulkan ICD: sudo apt-get install libnvidia-gl-$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | cut -d. -f1)"
            )

        # wgpu-py uses kebab-case limit keys
        def _limit(name):
            """Look up adapter limit by name (try kebab-case then snake_case)."""
            kebab = name.replace("_", "-")
            if kebab in self._adapter.limits:
                return self._adapter.limits[kebab]
            if name in self._adapter.limits:
                return self._adapter.limits[name]
            raise KeyError(f"Limit '{name}' not found. Available: {list(self._adapter.limits.keys())[:5]}...")

        self._device = self._adapter.request_device_sync(
            required_limits={
                "max-storage-buffer-binding-size": _limit("max_storage_buffer_binding_size"),
            }
        )
        log.info("GPU device created")

        # Extract and compile shaders
        self._shaders = extract_shaders(wgsl_js_path)
        self._pipelines = {}
        self._bind_group_layouts = {}
        self._compile_all()

        # Reusable buffers (created per-resolution)
        self._uniform_buf = None
        self._light_buf = None
        self._feature_buf = None
        self._output_tex = None
        self._readback_buf = None
        self._current_width = 0
        self._current_height = 0
        self._bytes_per_row = 0        # 256-byte aligned row stride
        self._bytes_per_row_raw = 0    # actual pixel data per row (width * 8)

    def _compile_all(self):
        """Pre-compile compute pipelines for all extracted shaders."""
        import wgpu

        for fractal_type, shader_code in self._shaders.items():
            try:
                shader_module = self._device.create_shader_module(code=shader_code)

                bind_group_layout = self._device.create_bind_group_layout(
                    entries=[
                        {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE,
                         "buffer": {"type": wgpu.BufferBindingType.uniform}},
                        {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE,
                         "storage_texture": {"access": wgpu.StorageTextureAccess.write_only,
                                             "format": wgpu.TextureFormat.rgba16float,
                                             "view_dimension": wgpu.TextureViewDimension.d2}},
                        {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE,
                         "buffer": {"type": wgpu.BufferBindingType.uniform}},
                        {"binding": 3, "visibility": wgpu.ShaderStage.COMPUTE,
                         "buffer": {"type": wgpu.BufferBindingType.uniform}},
                    ]
                )

                pipeline_layout = self._device.create_pipeline_layout(
                    bind_group_layouts=[bind_group_layout]
                )

                pipeline = self._device.create_compute_pipeline(
                    layout=pipeline_layout,
                    compute={"module": shader_module, "entry_point": "main"},
                )

                self._pipelines[fractal_type] = pipeline
                self._bind_group_layouts[fractal_type] = bind_group_layout
                log.info("Compiled pipeline: %s", fractal_type)

            except Exception as e:
                log.error("Failed to compile %s: %s", fractal_type, e)

        log.info("Compiled %d/%d fractal pipelines", len(self._pipelines), len(self._shaders))

    def _ensure_resources(self, width: int, height: int):
        """Allocate or reallocate GPU resources for the given resolution."""
        import wgpu

        if width == self._current_width and height == self._current_height:
            return

        # Uniform buffers (fixed size, reusable across resolutions)
        if self._uniform_buf is None:
            self._uniform_buf = self._device.create_buffer(
                size=256, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
            )
            self._light_buf = self._device.create_buffer(
                size=256, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
            )
            self._feature_buf = self._device.create_buffer(
                size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
            )

        # Output storage texture (resolution-dependent)
        if self._output_tex is not None:
            self._output_tex.destroy()
        self._output_tex = self._device.create_texture(
            size=(width, height, 1),
            format=wgpu.TextureFormat.rgba16float,
            usage=wgpu.TextureUsage.STORAGE_BINDING | wgpu.TextureUsage.COPY_SRC,
        )

        # wgpu requires bytes_per_row to be a multiple of 256 in copy_texture_to_buffer
        bytes_per_pixel = 8  # RGBA16F = 4 × f16
        self._bytes_per_row_raw = width * bytes_per_pixel
        self._bytes_per_row = (self._bytes_per_row_raw + 255) & ~255  # ceil to 256

        # Readback buffer uses padded row stride
        readback_size = self._bytes_per_row * height
        if self._readback_buf is not None:
            self._readback_buf.destroy()
        self._readback_buf = self._device.create_buffer(
            size=readback_size,
            usage=wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST,
        )

        self._current_width = width
        self._current_height = height
        log.debug("GPU resources allocated for %dx%d (bpr=%d, aligned=%d)", width, height, self._bytes_per_row_raw, self._bytes_per_row)

    @property
    def shader_count(self) -> int:
        return len(self._pipelines)

    @property
    def gpu_name(self) -> str:
        info = self._adapter.info
        return info.get("device", "unknown")

    def get_available_types(self) -> list[str]:
        return list(self._pipelines.keys())

    # Maximum resolution for render jobs (snapshot/video)
    MAX_RENDER_RESOLUTION = (7680, 4320)

    def render_frame(
        self,
        fractal_type: str,
        uniforms_bytes: bytes,
        lights_bytes: bytes,
        features_bytes: bytes,
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Render a single fractal frame.

        Args:
            fractal_type: One of FRACTAL_TYPES (e.g. 'mandelbulb')
            uniforms_bytes: 256 bytes of primary UBO data
            lights_bytes: 256 bytes of light UBO data
            features_bytes: 32 bytes of feature UBO data
            width: Render width in pixels
            height: Render height in pixels

        Returns:
            numpy array of shape (height, width, 4) with float16 RGBA values
        """
        import wgpu

        if fractal_type not in self._pipelines:
            raise ValueError(f"Unknown fractal type: {fractal_type}")

        self._ensure_resources(width, height)

        # Write uniform data to GPU buffers
        self._device.queue.write_buffer(self._uniform_buf, 0, uniforms_bytes)
        self._device.queue.write_buffer(self._light_buf, 0, lights_bytes)
        self._device.queue.write_buffer(self._feature_buf, 0, features_bytes)

        # Create bind group
        pipeline = self._pipelines[fractal_type]
        layout = self._bind_group_layouts[fractal_type]

        bind_group = self._device.create_bind_group(
            layout=layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self._uniform_buf}},
                {"binding": 1, "resource": self._output_tex.create_view()},
                {"binding": 2, "resource": {"buffer": self._light_buf}},
                {"binding": 3, "resource": {"buffer": self._feature_buf}},
            ],
        )

        # Dispatch compute
        encoder = self._device.create_command_encoder()
        compute_pass = encoder.begin_compute_pass()
        compute_pass.set_pipeline(pipeline)
        compute_pass.set_bind_group(0, bind_group)
        compute_pass.dispatch_workgroups(
            math.ceil(width / 8),
            math.ceil(height / 8),
        )
        compute_pass.end()

        # Copy texture to readback buffer (256-byte aligned row stride)
        encoder.copy_texture_to_buffer(
            {"texture": self._output_tex},
            {"buffer": self._readback_buf, "bytes_per_row": self._bytes_per_row},
            (width, height, 1),
        )

        self._device.queue.submit([encoder.finish()])

        # Map and read back, stripping row padding if needed
        data = self._device.queue.read_buffer(self._readback_buf)
        if self._bytes_per_row != self._bytes_per_row_raw:
            # Strip per-row padding from the 256-byte aligned readback
            padded = np.frombuffer(data, dtype=np.uint8).reshape(height, self._bytes_per_row)
            pixels = np.frombuffer(
                padded[:, :self._bytes_per_row_raw].tobytes(),
                dtype=np.float16,
            ).reshape(height, width, 4)
        else:
            pixels = np.frombuffer(data, dtype=np.float16).reshape(height, width, 4)

        return pixels

    def render_frame_hq(
        self,
        fractal_type: str,
        uniforms_bytes: bytes,
        lights_bytes: bytes,
        features_bytes: bytes,
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Render a single frame at high quality, returning float32 RGBA.

        Same as render_frame() but returns float32 instead of float16
        for maximum precision in offline renders.
        """
        pixels_f16 = self.render_frame(fractal_type, uniforms_bytes, lights_bytes, features_bytes, width, height)
        return pixels_f16.astype(np.float32)

    def render_frame_accumulated(
        self,
        fractal_type: str,
        uniforms_bytes: bytes,
        lights_bytes: bytes,
        features_bytes: bytes,
        width: int,
        height: int,
        passes: int = 8,
    ) -> np.ndarray:
        """
        Render N path-trace passes with varying shadow jitter, returning
        the accumulated average as float32 RGBA.

        Each pass uses a different jitter seed (golden ratio sequence)
        and has path tracing enabled in the feature UBO.
        """
        # Enable path tracing in feature UBO
        f_mut = bytearray(features_bytes)
        struct.pack_into("<f", f_mut, 3 * 4, 1.0)  # pathTraceMode
        struct.pack_into("<f", f_mut, 4 * 4, 1.0)  # pathTraceDepth
        features_pt = bytes(f_mut)

        phi = (1 + 5 ** 0.5) / 2  # golden ratio
        accumulated = np.zeros((height, width, 4), dtype=np.float64)

        for i in range(passes):
            # Vary shadow jitter per pass for temporal diversity
            u_mut = bytearray(uniforms_bytes)
            jitter = (i * phi) % 1.0
            struct.pack_into("<f", u_mut, 59 * 4, jitter)  # slot 59 = uShadowJitter
            u_pass = bytes(u_mut)

            pixels_f16 = self.render_frame(fractal_type, u_pass, lights_bytes, features_pt, width, height)
            accumulated += pixels_f16.astype(np.float64)

        result = (accumulated / passes).astype(np.float32)
        return np.nan_to_num(result, nan=0.0, posinf=1.0, neginf=0.0)

    def destroy(self):
        """Release GPU resources."""
        if self._uniform_buf:
            self._uniform_buf.destroy()
        if self._light_buf:
            self._light_buf.destroy()
        if self._feature_buf:
            self._feature_buf.destroy()
        if self._output_tex:
            self._output_tex.destroy()
        if self._readback_buf:
            self._readback_buf.destroy()
        self._device.destroy()
