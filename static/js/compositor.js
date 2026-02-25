/**
 * compositor.js — 2-layer fractal compositing with blend modes and feedback.
 *
 * Renders 2 fractal layers to separate render targets, composites them
 * with VJ-style blend modes, and optionally feeds the previous frame
 * back with scale/rotation transform for tunnel/echo effects.
 *
 * Architecture:
 *   Layer 0 render → FBO 0 (RGBA16F) ─┐
 *                                       ├─→ CompositeShader → Output RT (RGBA16F)
 *   Layer 1 render → FBO 1 (RGBA16F) ─┘          ↑
 *                                           Feedback RT (previous frame, transformed)
 *
 * Usage:
 *   import * as Compositor from './compositor.js';
 *   Compositor.init(renderer);
 *   Compositor.enable(true);
 *   Compositor.setLayerFractal(0, 'mandelbulb', material0);
 *   Compositor.setLayerFractal(1, 'julia3d', material1);
 *   Compositor.setBlendMode(2); // screen
 *   Compositor.setFeedbackStrength(0.3);
 *   const texture = Compositor.render(camera); // returns output texture
 *
 * Wave 5 — Depends on: Wave 0A + Wave 0B/1
 * Default: OFF (enabled = false)
 * Memory budget: ~80MB at 1080p RGBA16F × 5 FBOs (2 layers + composite + 2 feedback ping-pong)
 */

import * as THREE from 'three';

// ---------------------------------------------------------------------------
// Module state
// ---------------------------------------------------------------------------

let renderer = null;
let enabled = false;

const MAX_LAYERS = 2;
const layers = [];

// Composite output render target
let compositeRT = null;

// Composite fullscreen pass (created once in init)
let compositeScene = null;
let compositeCamera = null;
let compositeQuad = null;
let compositeMaterial = null;

// Feedback ping-pong render targets
const feedbackRT = [null, null];
let feedbackIdx = 0;

// Feedback state
let feedbackStrength = 0.0;
let feedbackScale = 1.01;      // subtle zoom-in per frame
let feedbackRotation = 0.5;    // degrees per frame

// Blend state (0=additive, 1=multiply, 2=screen, 3=difference, 4=overlay)
let blendMode = 0;

// Reusable temp for Matrix3 construction (avoids per-frame array alloc in set())
const _m3elements = new Float32Array(9);

// ---------------------------------------------------------------------------
// Blend mode constants (exported for UI)
// ---------------------------------------------------------------------------

export const BLEND_MODES = [
    { id: 0, name: 'Additive',    description: 'Energy stacking — classic VJ' },
    { id: 1, name: 'Multiply',    description: 'Dark masking — shadow overlay' },
    { id: 2, name: 'Screen',      description: 'Bright stacking — highlights' },
    { id: 3, name: 'Difference',  description: 'Psychedelic inversion' },
    { id: 4, name: 'Overlay',     description: 'Contrast enhancement' },
];

// ---------------------------------------------------------------------------
// Composite shader
// ---------------------------------------------------------------------------

const CompositeShader = {
    uniforms: {
        tLayer0:             { value: null },
        tLayer1:             { value: null },
        tFeedback:           { value: null },
        uOpacity0:           { value: 1.0 },
        uOpacity1:           { value: 1.0 },
        uBlendMode:          { value: 0 },
        uFeedbackStrength:   { value: 0.0 },
        uFeedbackTransform:  { value: new THREE.Matrix3() },
        uLayer0Active:       { value: 0 },
        uLayer1Active:       { value: 0 },
    },

    vertexShader: /* glsl */`
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,

    fragmentShader: /* glsl */`
        uniform sampler2D tLayer0;
        uniform sampler2D tLayer1;
        uniform sampler2D tFeedback;
        uniform float uOpacity0;
        uniform float uOpacity1;
        uniform int uBlendMode;
        uniform float uFeedbackStrength;
        uniform mat3 uFeedbackTransform;
        uniform int uLayer0Active;
        uniform int uLayer1Active;

        varying vec2 vUv;

        // --- Blend functions ---

        vec3 blendAdditive(vec3 a, vec3 b) {
            return a + b;
        }

        vec3 blendMultiply(vec3 a, vec3 b) {
            return a * b;
        }

        vec3 blendScreen(vec3 a, vec3 b) {
            return 1.0 - (1.0 - a) * (1.0 - b);
        }

        vec3 blendDifference(vec3 a, vec3 b) {
            return abs(a - b);
        }

        vec3 blendOverlay(vec3 a, vec3 b) {
            // Component-wise: darks multiply, lights screen
            vec3 result;
            result.r = (a.r < 0.5) ? (2.0 * a.r * b.r) : (1.0 - 2.0 * (1.0 - a.r) * (1.0 - b.r));
            result.g = (a.g < 0.5) ? (2.0 * a.g * b.g) : (1.0 - 2.0 * (1.0 - a.g) * (1.0 - b.g));
            result.b = (a.b < 0.5) ? (2.0 * a.b * b.b) : (1.0 - 2.0 * (1.0 - a.b) * (1.0 - b.b));
            return result;
        }

        void main() {
            // Sample layers (black when inactive)
            vec3 layer0 = (uLayer0Active != 0) ? texture2D(tLayer0, vUv).rgb * uOpacity0 : vec3(0.0);
            vec3 layer1 = (uLayer1Active != 0) ? texture2D(tLayer1, vUv).rgb * uOpacity1 : vec3(0.0);

            // Blend the two layers
            vec3 blended;
            if (uBlendMode == 0)      blended = blendAdditive(layer0, layer1);
            else if (uBlendMode == 1) blended = blendMultiply(layer0, layer1);
            else if (uBlendMode == 2) blended = blendScreen(layer0, layer1);
            else if (uBlendMode == 3) blended = blendDifference(layer0, layer1);
            else                       blended = blendOverlay(layer0, layer1);

            // Mix in feedback (previous frame with transform)
            if (uFeedbackStrength > 0.001) {
                vec2 centered = vUv - 0.5;
                // Apply 2D transform (scale + rotation around center)
                vec3 transformed = uFeedbackTransform * vec3(centered, 1.0);
                vec2 fbUv = transformed.xy + 0.5;
                // Clamp to prevent edge wrap artifacts
                fbUv = clamp(fbUv, 0.0, 1.0);
                vec3 fb = texture2D(tFeedback, fbUv).rgb;
                blended = mix(blended, fb, uFeedbackStrength);
            }

            gl_FragColor = vec4(blended, 1.0);
        }
    `,
};

// ---------------------------------------------------------------------------
// Feedback copy shader — blits compositeRT to feedbackRT without re-running
// the full composite logic. Uses a simple texture copy.
// ---------------------------------------------------------------------------

const CopyShader = {
    uniforms: {
        tDiffuse: { value: null },
    },
    vertexShader: /* glsl */`
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: /* glsl */`
        uniform sampler2D tDiffuse;
        varying vec2 vUv;
        void main() {
            gl_FragColor = texture2D(tDiffuse, vUv);
        }
    `,
};

// ---------------------------------------------------------------------------
// CompositorLayer class
// ---------------------------------------------------------------------------

class CompositorLayer {
    constructor(index) {
        this.index = index;
        this.fractalType = null;
        this.params = {};
        this.opacity = 1.0;
        this.renderTarget = null;
        this.material = null;   // ShaderMaterial from fractals.js
        this.quad = null;       // fullscreen quad mesh
        this.scene = null;      // dedicated Three.js scene for this layer
        this.camera = null;     // orthographic camera for fullscreen pass
        this.active = false;
    }

    /**
     * Allocate GPU resources at the given resolution.
     * @param {number} width
     * @param {number} height
     */
    init(width, height) {
        this.renderTarget = new THREE.WebGLRenderTarget(width, height, {
            type: THREE.HalfFloatType,
            format: THREE.RGBAFormat,
            colorSpace: THREE.LinearSRGBColorSpace,
            depthBuffer: false,
            stencilBuffer: false,
        });

        this.scene = new THREE.Scene();
        // Orthographic camera covering the [-1, 1] NDC plane used by fullscreen quads
        this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    }

    /**
     * Assign a fractal material to this layer.
     * The material is expected to be a Three.js ShaderMaterial built by fractals.js.
     * The caller retains ownership — we do NOT dispose it when replacing.
     *
     * @param {string|null} type  - Fractal identifier string (e.g. 'mandelbulb')
     * @param {THREE.ShaderMaterial|null} material
     */
    setFractal(type, material) {
        // Remove and clean up previous quad (geometry only; caller owns material)
        if (this.quad) {
            this.scene.remove(this.quad);
            this.quad.geometry.dispose();
            this.quad = null;
        }

        this.fractalType = type;
        this.material = material;
        this.active = !!(material);

        if (material) {
            material.toneMapped = false;
            material.transparent = true;
            material.depthWrite = false;

            const geom = new THREE.PlaneGeometry(2, 2);
            this.quad = new THREE.Mesh(geom, material);
            this.quad.frustumCulled = false;
            this.quad.renderOrder = 999;
            this.scene.add(this.quad);
        }
    }

    /**
     * Resize the render target without re-allocating GPU objects.
     */
    resize(width, height) {
        if (this.renderTarget) {
            this.renderTarget.setSize(width, height);
        }
    }

    /**
     * Free all GPU resources owned by this layer.
     * Does NOT dispose the material (caller's responsibility).
     */
    dispose() {
        if (this.quad) {
            this.scene.remove(this.quad);
            this.quad.geometry.dispose();
            this.quad = null;
        }
        if (this.renderTarget) {
            this.renderTarget.dispose();
            this.renderTarget = null;
        }
        this.material = null;
        this.active = false;
    }
}

// ---------------------------------------------------------------------------
// Feedback copy pass (module-level to avoid per-frame allocation)
// ---------------------------------------------------------------------------

let copyScene = null;
let copyCamera = null;
let copyQuad = null;
let copyMaterial = null;

function _initCopyPass(width, height) {
    copyMaterial = new THREE.ShaderMaterial({
        uniforms: THREE.UniformsUtils.clone(CopyShader.uniforms),
        vertexShader: CopyShader.vertexShader,
        fragmentShader: CopyShader.fragmentShader,
        depthWrite: false,
        depthTest: false,
    });
    const geom = new THREE.PlaneGeometry(2, 2);
    copyQuad = new THREE.Mesh(geom, copyMaterial);
    copyQuad.frustumCulled = false;
    copyScene = new THREE.Scene();
    copyScene.add(copyQuad);
    copyCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
}

// ---------------------------------------------------------------------------
// Public API — init
// ---------------------------------------------------------------------------

/**
 * Initialize the compositor.
 * Must be called once before render().
 *
 * @param {THREE.WebGLRenderer} rendererRef
 */
export function init(rendererRef) {
    renderer = rendererRef;

    const size = renderer.getSize(new THREE.Vector2());
    const w = size.x;
    const h = size.y;

    // Build layers
    for (let i = 0; i < MAX_LAYERS; i++) {
        const layer = new CompositorLayer(i);
        layer.init(w, h);
        layers.push(layer);
    }

    // Composite output render target (RGBA16F for HDR pipeline compatibility)
    compositeRT = new THREE.WebGLRenderTarget(w, h, {
        type: THREE.HalfFloatType,
        format: THREE.RGBAFormat,
        colorSpace: THREE.LinearSRGBColorSpace,
        depthBuffer: false,
        stencilBuffer: false,
    });

    // Feedback ping-pong render targets
    for (let i = 0; i < 2; i++) {
        feedbackRT[i] = new THREE.WebGLRenderTarget(w, h, {
            type: THREE.HalfFloatType,
            format: THREE.RGBAFormat,
            colorSpace: THREE.LinearSRGBColorSpace,
            depthBuffer: false,
            stencilBuffer: false,
        });
    }

    // Composite material (clone uniforms to get independent value objects)
    compositeMaterial = new THREE.ShaderMaterial({
        uniforms: THREE.UniformsUtils.clone(CompositeShader.uniforms),
        vertexShader: CompositeShader.vertexShader,
        fragmentShader: CompositeShader.fragmentShader,
        depthWrite: false,
        depthTest: false,
    });

    // Composite fullscreen scene (reused every frame — no per-frame allocation)
    compositeScene = new THREE.Scene();
    compositeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    const geom = new THREE.PlaneGeometry(2, 2);
    compositeQuad = new THREE.Mesh(geom, compositeMaterial);
    compositeQuad.frustumCulled = false;
    compositeScene.add(compositeQuad);

    // Feedback copy pass
    _initCopyPass(w, h);
}

// ---------------------------------------------------------------------------
// Public API — enable / query
// ---------------------------------------------------------------------------

/** Enable or disable the compositor. When disabled, render() returns null. */
export function enable(on) {
    enabled = !!on;
}

/** Returns true if the compositor is enabled. */
export function isEnabled() {
    return enabled;
}

// ---------------------------------------------------------------------------
// Public API — render
// ---------------------------------------------------------------------------

/**
 * Render all active layers, composite them, apply feedback, and return the
 * output texture. Returns null when disabled or not initialized.
 *
 * Call this once per frame, before postprocessing.
 *
 * @param {THREE.Camera} camera  - The scene camera (used when rendering fractal materials
 *                                 that sample camera uniforms — most GPU fractals are
 *                                 fullscreen passes so the layer's own ortho camera is used).
 * @returns {THREE.Texture|null}
 */
export function render(camera) {
    if (!enabled || !renderer || !compositeRT) return null;

    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = true;

    // --- 1. Render each active layer to its dedicated FBO ---
    for (const layer of layers) {
        if (!layer.active) continue;
        renderer.setRenderTarget(layer.renderTarget);
        renderer.clear();
        // GPU fractal materials are fullscreen passes — use layer's ortho camera.
        // Pass the main camera in case any material reads camera position uniforms.
        renderer.render(layer.scene, layer.camera);
    }

    // --- 2. Build feedback transform (scale + rotation about center) ---
    const u = compositeMaterial.uniforms;

    if (feedbackStrength > 0.001) {
        const angleRad = feedbackRotation * (Math.PI / 180);
        const cos = Math.cos(angleRad);
        const sin = Math.sin(angleRad);
        const s = feedbackScale;

        // Column-major Matrix3 for GLSL mat3:
        // [ cos*s, sin*s, 0,   -sin*s, cos*s, 0,   0, 0, 1 ]
        // THREE.Matrix3.set() takes row-major arguments but stores column-major.
        u.uFeedbackTransform.value.set(
            cos * s, -sin * s, 0,
            sin * s,  cos * s, 0,
            0,        0,       1
        );
        u.tFeedback.value = feedbackRT[feedbackIdx].texture;
    }

    // --- 3. Set composite uniforms ---
    const l0 = layers[0];
    const l1 = layers[1];

    u.tLayer0.value        = (l0.active && l0.renderTarget) ? l0.renderTarget.texture : null;
    u.tLayer1.value        = (l1.active && l1.renderTarget) ? l1.renderTarget.texture : null;
    u.uOpacity0.value      = l0.opacity;
    u.uOpacity1.value      = l1.opacity;
    u.uBlendMode.value     = blendMode;
    u.uFeedbackStrength.value = feedbackStrength;
    u.uLayer0Active.value  = l0.active ? 1 : 0;
    u.uLayer1Active.value  = l1.active ? 1 : 0;

    // --- 4. Render composite to output RT ---
    renderer.setRenderTarget(compositeRT);
    renderer.clear();
    renderer.render(compositeScene, compositeCamera);

    // --- 5. Copy composite output to the next feedback buffer (ping-pong) ---
    if (feedbackStrength > 0.001) {
        const nextFb = 1 - feedbackIdx;
        copyMaterial.uniforms.tDiffuse.value = compositeRT.texture;
        renderer.setRenderTarget(feedbackRT[nextFb]);
        renderer.clear();
        renderer.render(copyScene, copyCamera);
        feedbackIdx = nextFb;
    }

    // --- 6. Restore renderer state ---
    renderer.setRenderTarget(null);
    renderer.autoClear = prevAutoClear;

    return compositeRT.texture;
}

/**
 * Returns the composite output texture from the last render() call.
 * Useful when a downstream pass needs the texture without triggering a re-render.
 *
 * @returns {THREE.Texture|null}
 */
export function getOutputTexture() {
    return compositeRT ? compositeRT.texture : null;
}

// ---------------------------------------------------------------------------
// Public API — layer control
// ---------------------------------------------------------------------------

/**
 * Assign a fractal material to a compositor layer.
 * The material is owned by fractals.js — compositor does NOT dispose it.
 *
 * @param {number} index          - Layer index (0 or 1)
 * @param {string|null} type      - Fractal type identifier (e.g. 'mandelbulb')
 * @param {THREE.ShaderMaterial|null} material
 */
export function setLayerFractal(index, type, material) {
    if (index < 0 || index >= MAX_LAYERS) return;
    layers[index].setFractal(type, material);
}

/**
 * Set the opacity of a compositor layer (0.0 – 1.0).
 *
 * @param {number} index
 * @param {number} value
 */
export function setLayerOpacity(index, value) {
    if (index < 0 || index >= MAX_LAYERS) return;
    layers[index].opacity = Math.max(0.0, Math.min(1.0, value));
}

// ---------------------------------------------------------------------------
// Public API — blend mode
// ---------------------------------------------------------------------------

/**
 * Set the blend mode used when compositing Layer 0 and Layer 1.
 * 0=Additive, 1=Multiply, 2=Screen, 3=Difference, 4=Overlay
 *
 * @param {number} mode
 */
export function setBlendMode(mode) {
    blendMode = Math.max(0, Math.min(BLEND_MODES.length - 1, Math.round(mode)));
}

/** Returns the current blend mode index. */
export function getBlendMode() {
    return blendMode;
}

/** Returns the blend mode descriptor object. */
export function getBlendModeInfo(mode) {
    const idx = (mode === undefined) ? blendMode : mode;
    return BLEND_MODES[Math.max(0, Math.min(BLEND_MODES.length - 1, idx))];
}

// ---------------------------------------------------------------------------
// Public API — feedback
// ---------------------------------------------------------------------------

/**
 * Set feedback loop strength (0.0 = no feedback, 1.0 = full previous frame).
 * Values above ~0.92 will cause infinite build-up; recommended range is 0.2–0.7.
 *
 * @param {number} value  0.0 – 1.0
 */
export function setFeedbackStrength(value) {
    feedbackStrength = Math.max(0.0, Math.min(1.0, value));
}

/**
 * Set the scale factor applied to the feedback frame per frame.
 * 1.0 = no zoom, 1.01 = 1% zoom in per frame (tunnel effect).
 * Clamped to 0.9 – 1.1 to avoid runaway accumulation.
 *
 * @param {number} value
 */
export function setFeedbackScale(value) {
    feedbackScale = Math.max(0.9, Math.min(1.1, value));
}

/**
 * Set the rotation applied to the feedback frame per frame (degrees).
 * Small values (0.1–2.0) create a spin tunnel; negative values spin in reverse.
 *
 * @param {number} degrees
 */
export function setFeedbackRotation(degrees) {
    feedbackRotation = degrees;
}

/** Returns the current feedback strength. */
export function getFeedbackStrength() {
    return feedbackStrength;
}

/** Returns the current feedback scale. */
export function getFeedbackScale() {
    return feedbackScale;
}

/** Returns the current feedback rotation in degrees per frame. */
export function getFeedbackRotation() {
    return feedbackRotation;
}

// ---------------------------------------------------------------------------
// Public API — query layer state
// ---------------------------------------------------------------------------

/** Returns the maximum number of compositor layers. */
export function getLayerCount() {
    return MAX_LAYERS;
}

/**
 * Returns true if the layer at the given index has an active fractal material.
 * @param {number} index
 */
export function isLayerActive(index) {
    return layers[index]?.active ?? false;
}

/**
 * Returns the fractal type identifier for the given layer, or null.
 * @param {number} index
 */
export function getLayerFractalType(index) {
    return layers[index]?.fractalType ?? null;
}

/**
 * Returns the opacity of the given layer (0.0 – 1.0).
 * @param {number} index
 */
export function getLayerOpacity(index) {
    return layers[index]?.opacity ?? 1.0;
}

// ---------------------------------------------------------------------------
// Public API — resize
// ---------------------------------------------------------------------------

/**
 * Resize all render targets. Call this whenever the canvas changes size.
 *
 * @param {number} w
 * @param {number} h
 */
export function onResize(w, h) {
    for (const layer of layers) {
        layer.resize(w, h);
    }
    if (compositeRT) compositeRT.setSize(w, h);
    for (const rt of feedbackRT) {
        if (rt) rt.setSize(w, h);
    }
}

// ---------------------------------------------------------------------------
// Public API — preset state
// ---------------------------------------------------------------------------

/**
 * Capture the full compositor state for preset serialization.
 * Note: layer materials are NOT captured here — engine.js re-assigns them
 * via setLayerFractal() when applying a preset.
 *
 * @returns {object}
 */
export function getState() {
    return {
        enabled,
        blendMode,
        feedbackStrength,
        feedbackScale,
        feedbackRotation,
        layers: layers.map(l => ({
            fractalType: l.fractalType,
            opacity:     l.opacity,
            active:      l.active,
        })),
    };
}

/**
 * Restore compositor state from a preset snapshot.
 * Layer fractal materials must be re-assigned separately by engine.js
 * (since ShaderMaterial references cannot be serialized).
 *
 * @param {object} state
 */
export function setState(state) {
    if (!state) return;

    if (state.enabled !== undefined)          enabled          = !!state.enabled;
    if (state.blendMode !== undefined)        setBlendMode(state.blendMode);
    if (state.feedbackStrength !== undefined) setFeedbackStrength(state.feedbackStrength);
    if (state.feedbackScale !== undefined)    setFeedbackScale(state.feedbackScale);
    if (state.feedbackRotation !== undefined) feedbackRotation = state.feedbackRotation;

    // Restore per-layer non-material state
    if (Array.isArray(state.layers)) {
        state.layers.forEach((ls, i) => {
            if (i >= MAX_LAYERS) return;
            if (ls.opacity !== undefined) setLayerOpacity(i, ls.opacity);
            // fractalType and active are set indirectly when engine.js calls setLayerFractal()
        });
    }
}

// ---------------------------------------------------------------------------
// Public API — dispose
// ---------------------------------------------------------------------------

/**
 * Free all GPU resources owned by the compositor.
 * After calling this, init() must be called again before render().
 */
export function dispose() {
    // Dispose layers
    for (const layer of layers) {
        layer.dispose();
    }
    layers.length = 0;

    // Composite RT
    if (compositeRT) {
        compositeRT.dispose();
        compositeRT = null;
    }

    // Feedback RTs
    for (let i = 0; i < 2; i++) {
        if (feedbackRT[i]) {
            feedbackRT[i].dispose();
            feedbackRT[i] = null;
        }
    }

    // Composite quad + material
    if (compositeQuad) {
        compositeScene.remove(compositeQuad);
        compositeQuad.geometry.dispose();
        compositeQuad = null;
    }
    if (compositeMaterial) {
        compositeMaterial.dispose();
        compositeMaterial = null;
    }
    compositeScene = null;
    compositeCamera = null;

    // Copy pass
    if (copyQuad) {
        copyScene.remove(copyQuad);
        copyQuad.geometry.dispose();
        copyQuad = null;
    }
    if (copyMaterial) {
        copyMaterial.dispose();
        copyMaterial = null;
    }
    copyScene = null;
    copyCamera = null;

    renderer = null;
    feedbackIdx = 0;
}

// ---------------------------------------------------------------------------
// Internal helpers (not exported)
// ---------------------------------------------------------------------------

/**
 * Returns a safe pixel-format options object for HalfFloat render targets.
 * Falls back to UnsignedByteType if EXT_color_buffer_float is unavailable.
 * Intended for future mobile fallback path.
 *
 * @param {THREE.WebGLRenderer} r
 * @returns {object} THREE.WebGLRenderTarget options
 */
function _rtOptions(r) {
    // Check for EXT_color_buffer_float (required for HalfFloat FBO)
    const gl = r.getContext();
    const ext = gl.getExtension('EXT_color_buffer_float') ||
                gl.getExtension('EXT_color_buffer_half_float');
    if (ext) {
        return {
            type: THREE.HalfFloatType,
            format: THREE.RGBAFormat,
            colorSpace: THREE.LinearSRGBColorSpace,
            depthBuffer: false,
            stencilBuffer: false,
        };
    }
    // Fallback: standard 8-bit
    return {
        type: THREE.UnsignedByteType,
        format: THREE.RGBAFormat,
        depthBuffer: false,
        stencilBuffer: false,
    };
}
