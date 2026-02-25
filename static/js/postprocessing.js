/**
 * postprocessing.js — Bloom, chromatic aberration, film grain, DOF.
 * Uses Three.js EffectComposer with custom ShaderPasses.
 */
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { Pass, FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { TexturePass } from 'three/addons/postprocessing/TexturePass.js';

let composer = null;
let renderPass = null;
let bloomPass = null;
let chromaticPass = null;
let grainPass = null;
let dofPass = null;
let temporalPass = null;
let colorGradingPass = null;
let vignettePass = null;
let toneMappingPass = null;
let compositorTexturePass = null; // v7.0: routes compositor output into post chain

let enabled = false;
let bloomEnabled = false;
let chromaticEnabled = false;
let grainEnabled = false;
let dofEnabled = false;
let temporalEnabled = false;
let colorGradingEnabled = false;
let vignetteEnabled = false;
let toneMappingMode = 0; // 0=Linear, 1=Reinhard, 2=ACES
let maxBlend = 0.8;

let rendererRef = null;
let sceneRef = null;
let cameraRef = null;

// v7.0: HDR render target flag — set by init(), queried by isHDREnabled()
let hdrCapable = true;

// Temporal reprojection stats
let temporalHitRate = 0;  // 0-1, how much of previous frame is being used

// --- Temporal Accumulation Pass ---
// Blends current frame with previous frame based on camera velocity.
// When camera is stationary: 80% previous + 20% current (quality accumulation)
// When camera is moving fast: 100% current (no ghosting)

const TemporalBlendShader = {
    uniforms: {
        tDiffuse:       { value: null },
        tHistory:       { value: null },
        uBlendFactor:   { value: 0.0 },
        uPathTraceMode: { value: 0 },  // v7.0: 0=standard clamped, 1=raw accumulation
    },
    vertexShader: `
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: `
        uniform sampler2D tDiffuse;
        uniform sampler2D tHistory;
        uniform float uBlendFactor;
        uniform int uPathTraceMode;
        varying vec2 vUv;

        void main() {
            vec4 current = texture2D(tDiffuse, vUv);
            vec4 history = texture2D(tHistory, vUv);

            vec3 blended;
            if (uPathTraceMode == 1) {
                // v7.0 Path trace mode: raw accumulation (no neighborhood clamp)
                // High blend factor (0.95-0.99) for stochastic convergence
                blended = mix(current.rgb, history.rgb, uBlendFactor);
            } else {
                // Standard mode: neighborhood clamp prevents ghosting
                // v7.0: Widened for HDR — values >1.0 legitimately differ by more than 0.15
                vec3 clamped = clamp(history.rgb, current.rgb - 1.5, current.rgb + 1.5);
                blended = mix(current.rgb, clamped, uBlendFactor);
            }

            gl_FragColor = vec4(blended, 1.0);
        }
    `
};

class TemporalAccumulationPass extends Pass {
    constructor(width, height) {
        super();
        this.needsSwap = true;

        const rtOpts = {
            minFilter: THREE.LinearFilter,
            magFilter: THREE.LinearFilter,
            format: THREE.RGBAFormat,
            type: THREE.HalfFloatType
        };
        // Ping-pong render targets to avoid feedback loop
        this.historyRT = [
            new THREE.WebGLRenderTarget(width, height, rtOpts),
            new THREE.WebGLRenderTarget(width, height, rtOpts),
        ];
        this.historyIdx = 0;

        this.blendMaterial = new THREE.ShaderMaterial({
            uniforms: THREE.UniformsUtils.clone(TemporalBlendShader.uniforms),
            vertexShader: TemporalBlendShader.vertexShader,
            fragmentShader: TemporalBlendShader.fragmentShader,
        });

        this.fsQuad = new FullScreenQuad(this.blendMaterial);
        this.firstFrame = true;
    }

    render(renderer, writeBuffer, readBuffer) {
        const readRT = this.historyRT[this.historyIdx];
        const writeRT = this.historyRT[1 - this.historyIdx];

        // Blend current frame (readBuffer) with previous history (readRT)
        this.blendMaterial.uniforms.tDiffuse.value = readBuffer.texture;
        this.blendMaterial.uniforms.tHistory.value = readRT.texture;

        if (this.firstFrame) {
            this.blendMaterial.uniforms.uBlendFactor.value = 0.0;
            this.firstFrame = false;
        }

        // 1. Render blended result to writeRT (no feedback — reading readRT, writing writeRT)
        renderer.setRenderTarget(writeRT);
        this.fsQuad.render(renderer);

        // 2. Copy writeRT to output (writeBuffer or screen)
        this.blendMaterial.uniforms.tDiffuse.value = writeRT.texture;
        this.blendMaterial.uniforms.uBlendFactor.value = 0.0;
        if (this.renderToScreen) {
            renderer.setRenderTarget(null);
        } else {
            renderer.setRenderTarget(writeBuffer);
        }
        this.fsQuad.render(renderer);

        // Restore blend factor and swap ping-pong index
        this.blendMaterial.uniforms.uBlendFactor.value = this._savedBlend ?? 0;
        this.historyIdx = 1 - this.historyIdx;
        renderer.setRenderTarget(null);
    }

    setSize(width, height) {
        this.historyRT[0].setSize(width, height);
        this.historyRT[1].setSize(width, height);
    }

    setBlendFactor(factor) {
        this._savedBlend = factor;
        this.blendMaterial.uniforms.uBlendFactor.value = factor;
    }

    dispose() {
        this.historyRT[0].dispose();
        this.historyRT[1].dispose();
        this.blendMaterial.dispose();
        this.fsQuad.dispose();
    }
}

// --- Chromatic Aberration Shader ---
const ChromaticAberrationShader = {
    uniforms: {
        tDiffuse: { value: null },
        uAmount: { value: 0.005 },
        uTime: { value: 0 },
    },
    vertexShader: `
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: `
        uniform sampler2D tDiffuse;
        uniform float uAmount;
        uniform float uTime;
        varying vec2 vUv;

        void main() {
            vec2 center = vec2(0.5);
            vec2 dir = vUv - center;
            float dist = length(dir);

            // Subtle pulsing animation
            float amount = uAmount * (1.0 + 0.2 * sin(uTime * 1.5));

            // Offset each channel
            vec2 rOffset = dir * amount * dist;
            vec2 gOffset = vec2(0.0);
            vec2 bOffset = -dir * amount * dist;

            float r = texture2D(tDiffuse, vUv + rOffset).r;
            float g = texture2D(tDiffuse, vUv + gOffset).g;
            float b = texture2D(tDiffuse, vUv + bOffset).b;

            gl_FragColor = vec4(r, g, b, 1.0);
        }
    `
};

// --- Film Grain Shader ---
const FilmGrainShader = {
    uniforms: {
        tDiffuse: { value: null },
        uIntensity: { value: 0.15 },
        uTime: { value: 0 },
    },
    vertexShader: `
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: `
        uniform sampler2D tDiffuse;
        uniform float uIntensity;
        uniform float uTime;
        varying vec2 vUv;

        // Pseudo-random noise
        float rand(vec2 co) {
            return fract(sin(dot(co, vec2(12.9898, 78.233))) * 43758.5453);
        }

        void main() {
            vec4 color = texture2D(tDiffuse, vUv);

            // Animated grain
            float noise = rand(vUv * vec2(1024.0) + vec2(uTime * 100.0)) * 2.0 - 1.0;
            color.rgb += noise * uIntensity;

            gl_FragColor = color;
        }
    `
};

// --- Depth of Field Shader (simple bokeh approximation) ---
const SimpleDOFShader = {
    uniforms: {
        tDiffuse: { value: null },
        uFocalLength: { value: 5.0 },
        uAperture: { value: 0.025 },
        uResolution: { value: new THREE.Vector2(1, 1) },
    },
    vertexShader: `
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: `
        uniform sampler2D tDiffuse;
        uniform float uFocalLength;
        uniform float uAperture;
        uniform vec2 uResolution;
        varying vec2 vUv;

        void main() {
            vec2 texelSize = 1.0 / uResolution;

            // Distance from center as proxy for depth
            float dist = length(vUv - vec2(0.5));
            float blur = smoothstep(0.0, 0.5, dist) * uAperture * 20.0;

            vec4 color = vec4(0.0);
            float total = 0.0;

            // Disc blur kernel
            for (float x = -3.0; x <= 3.0; x += 1.0) {
                for (float y = -3.0; y <= 3.0; y += 1.0) {
                    float d = length(vec2(x, y));
                    if (d > 3.5) continue;
                    float weight = 1.0 - d / 4.0;
                    vec2 offset = vec2(x, y) * texelSize * blur;
                    color += texture2D(tDiffuse, vUv + offset) * weight;
                    total += weight;
                }
            }

            gl_FragColor = color / total;
        }
    `
};

// --- Color Grading Shader (exposure + contrast + saturation) ---
const ColorGradingShader = {
    uniforms: {
        tDiffuse:    { value: null },
        uExposure:   { value: 1.0 },
        uContrast:   { value: 1.0 },
        uSaturation: { value: 1.0 },
    },
    vertexShader: `
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: `
        uniform sampler2D tDiffuse;
        uniform float uExposure;
        uniform float uContrast;
        uniform float uSaturation;
        varying vec2 vUv;

        void main() {
            vec3 col = texture2D(tDiffuse, vUv).rgb;
            // Exposure
            col *= uExposure;
            // Contrast (midpoint at 0.5 in linear space)
            col = mix(vec3(0.18), col, uContrast);
            // Saturation (luminance-based)
            float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
            col = mix(vec3(lum), col, uSaturation);
            gl_FragColor = vec4(max(col, 0.0), 1.0);
        }
    `
};

// --- Vignette Shader ---
const VignetteShader = {
    uniforms: {
        tDiffuse:    { value: null },
        uStrength:   { value: 0.5 },
        uSoftness:   { value: 0.5 },
    },
    vertexShader: `
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: `
        uniform sampler2D tDiffuse;
        uniform float uStrength;
        uniform float uSoftness;
        varying vec2 vUv;

        void main() {
            vec4 col = texture2D(tDiffuse, vUv);
            vec2 center = vUv - 0.5;
            float dist = length(center) * 1.414; // normalize so corners = 1
            float vig = smoothstep(1.0, 1.0 - uSoftness, dist) * (1.0 - uStrength) + uStrength * smoothstep(1.0, 0.3, dist);
            vig = mix(1.0, vig, uStrength);
            col.rgb *= vig;
            gl_FragColor = col;
        }
    `
};

// --- Tone Mapping Shader (always on — carries gamma) ---
const ToneMappingShader = {
    uniforms: {
        tDiffuse:       { value: null },
        uMode:          { value: 0 },     // 0=Linear, 1=Reinhard, 2=ACES
        uExposure:      { value: 1.0 },
    },
    vertexShader: `
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: `
        uniform sampler2D tDiffuse;
        uniform int uMode;
        uniform float uExposure;
        varying vec2 vUv;

        vec3 reinhard(vec3 x) {
            return x / (1.0 + x);
        }

        vec3 acesFilmic(vec3 x) {
            // ACES filmic tone mapping (Narkowicz 2015)
            float a = 2.51;
            float b = 0.03;
            float c = 2.43;
            float d = 0.59;
            float e = 0.14;
            return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
        }

        void main() {
            vec3 col = texture2D(tDiffuse, vUv).rgb;
            col *= uExposure;

            if (uMode == 1) {
                col = reinhard(col);
            } else if (uMode == 2) {
                col = acesFilmic(col);
            }

            // Gamma correction (always applied)
            col = pow(col, vec3(0.4545));
            gl_FragColor = vec4(col, 1.0);
        }
    `
};

// --- Initialization ---
// isHDR: pass engine.isHDRSupported() from the caller (index.html).
// When true, uses RGBA16F render target so HDR values >1.0 (specular, step glow,
// fresnel) survive through the bloom and temporal passes before tone mapping clamps them.
// When false (mobile without EXT_color_buffer_float), falls back to RGBA8 — same as v6.1.
export function init(renderer, scene, camera, isHDR = true) {
    hdrCapable = isHDR;
    rendererRef = renderer;
    sceneRef = scene;
    cameraRef = camera;

    const size = renderer.getSize(new THREE.Vector2());

    // v7.0: HDR render target — preserves values >1.0 through the post chain.
    // Specular, step glow, fresnel can blow past 1.0 and survive to bloom/temporal.
    const hdrRT = new THREE.WebGLRenderTarget(size.x, size.y, {
        type: hdrCapable ? THREE.HalfFloatType : THREE.UnsignedByteType,
        format: THREE.RGBAFormat,
        colorSpace: THREE.LinearSRGBColorSpace,
    });
    composer = new EffectComposer(renderer, hdrRT);

    // Render pass (always first)
    renderPass = new RenderPass(scene, camera);
    composer.addPass(renderPass);

    // v7.0: Compositor texture input — overrides renderPass output when compositor is active.
    // Disabled by default; engine.js calls enableCompositorInput(true) when compositor renders.
    // Must sit between renderPass and temporalPass so the post chain processes the composited image.
    compositorTexturePass = new TexturePass(null); // texture assigned per-frame via setCompositorTexture()
    compositorTexturePass.enabled = false;
    composer.addPass(compositorTexturePass);

    // Temporal accumulation pass (before bloom — operates on raw shaded data)
    temporalPass = new TemporalAccumulationPass(size.x, size.y);
    temporalPass.enabled = false;
    composer.addPass(temporalPass);

    // Bloom pass
    bloomPass = new UnrealBloomPass(
        new THREE.Vector2(size.x, size.y),
        0.32, // strength (was 0.4 — reduced for HDR input; unclamped values bloom harder)
        0.4,  // radius
        0.6   // threshold — higher = only bright pixels bloom
    );
    bloomPass.enabled = false;
    composer.addPass(bloomPass);

    // DOF pass
    dofPass = new ShaderPass(SimpleDOFShader);
    dofPass.uniforms.uResolution.value.set(size.x, size.y);
    dofPass.enabled = false;
    composer.addPass(dofPass);

    // Color grading pass (exposure + contrast + saturation)
    colorGradingPass = new ShaderPass(ColorGradingShader);
    colorGradingPass.enabled = false;
    composer.addPass(colorGradingPass);

    // Chromatic aberration pass
    chromaticPass = new ShaderPass(ChromaticAberrationShader);
    chromaticPass.enabled = false;
    composer.addPass(chromaticPass);

    // Vignette pass
    vignettePass = new ShaderPass(VignetteShader);
    vignettePass.enabled = false;
    composer.addPass(vignettePass);

    // Film grain pass
    grainPass = new ShaderPass(FilmGrainShader);
    grainPass.enabled = false;
    composer.addPass(grainPass);

    // Tone mapping pass (always on — carries gamma correction)
    toneMappingPass = new ShaderPass(ToneMappingShader);
    toneMappingPass.enabled = true;
    composer.addPass(toneMappingPass);

    // Tone mapping is always enabled so composer needs to be on
    enabled = true;
}

// --- Render ---
export function render() {
    if (composer) {
        // Update time uniforms
        const time = performance.now() * 0.001;
        if (chromaticPass) chromaticPass.uniforms.uTime.value = time;
        if (grainPass) grainPass.uniforms.uTime.value = time;

        composer.render();
    }
}

// --- Is Enabled ---
export function isEnabled() {
    return enabled && composer !== null;
}

// --- HDR Mode Query ---
// v7.0: Returns true when the composer uses a HalfFloat render target (RGBA16F).
// index.html passes engine.isHDRSupported() into init(); this reflects that value.
export function isHDREnabled() {
    return hdrCapable;
}

// --- Resize ---
export function onResize(w, h) {
    if (composer) composer.setSize(w, h);
    if (bloomPass) bloomPass.resolution.set(w, h);
    if (dofPass) dofPass.uniforms.uResolution.value.set(w, h);
    if (temporalPass) temporalPass.setSize(w, h);
    // Note: TexturePass reads texture as-is — no resize needed for compositorTexturePass.
}

// --- Compositor Integration (v7.0) ---

/**
 * Enable or disable the compositor texture input.
 * When on: compositorTexturePass feeds the post chain and renderPass is bypassed.
 * When off: renderPass is active and the standard single-fractal path runs.
 *
 * @param {boolean} on
 */
export function enableCompositorInput(on) {
    if (compositorTexturePass) compositorTexturePass.enabled = on;
    if (renderPass) renderPass.enabled = !on; // bypass normal scene render when compositor provides input
}

/**
 * Set the texture that compositorTexturePass will read this frame.
 * Called by engine.js after compositor.render() returns the blended output texture.
 *
 * @param {THREE.Texture|null} texture
 */
export function setCompositorTexture(texture) {
    if (compositorTexturePass) compositorTexturePass.map = texture;
}

// --- Bloom Controls ---
export function enableBloom(on) {
    bloomEnabled = on;
    if (bloomPass) bloomPass.enabled = on;
    updateEnabled();
}

export function setBloomParams({ strength, threshold, radius } = {}) {
    if (!bloomPass) return;
    if (strength !== undefined) bloomPass.strength = strength;
    if (threshold !== undefined) bloomPass.threshold = threshold;
    if (radius !== undefined) bloomPass.radius = radius;
}

// --- Chromatic Aberration Controls ---
export function enableChromatic(on) {
    chromaticEnabled = on;
    if (chromaticPass) chromaticPass.enabled = on;
    updateEnabled();
}

export function setChromaticAberration(amount) {
    if (chromaticPass) chromaticPass.uniforms.uAmount.value = amount;
}

// --- Film Grain Controls ---
export function enableGrain(on) {
    grainEnabled = on;
    if (grainPass) grainPass.enabled = on;
    updateEnabled();
}

export function setFilmGrain(intensity) {
    if (grainPass) grainPass.uniforms.uIntensity.value = intensity;
}

// --- DOF Controls ---
export function enableDOF(on) {
    dofEnabled = on;
    if (dofPass) dofPass.enabled = on;
    updateEnabled();
}

export function setDOFParams({ focalLength, aperture } = {}) {
    if (!dofPass) return;
    if (focalLength !== undefined) dofPass.uniforms.uFocalLength.value = focalLength;
    if (aperture !== undefined) dofPass.uniforms.uAperture.value = aperture;
}

// --- Temporal Accumulation Controls ---
export function enableTemporal(on) {
    temporalEnabled = on;
    if (temporalPass) {
        temporalPass.enabled = on;
        if (on) temporalPass.firstFrame = true; // reset history on re-enable
    }
    updateEnabled();
}

export function isTemporalEnabled() {
    return temporalEnabled;
}

// Called every frame from engine.js with camera velocity info
export function updateTemporalBlend(cameraVelocity) {
    if (!temporalPass || !temporalEnabled) return;
    // Map camera velocity to blend factor:
    // velocity 0 → blend maxBlend (accumulate quality)
    // velocity > threshold → blend 0.0 (no ghosting)
    const threshold = 0.15; // camera units per frame
    const blend = Math.max(0, maxBlend * (1.0 - Math.min(1.0, cameraVelocity / threshold)));
    temporalPass.setBlendFactor(blend);
    temporalHitRate = maxBlend > 0 ? blend / maxBlend : 0; // normalize to 0-1
}

export function setTemporalStrength(v) {
    maxBlend = Math.max(0, Math.min(1, v));
}

export function getTemporalHitRate() {
    return temporalHitRate;
}

// v7.0: Dual-mode temporal — switch between standard (clamped) and path trace (raw accumulation) modes.
// In path trace mode the blend factor should be set high (0.95-0.99) by the caller for convergence.
export function setPathTraceMode(mode) {
    if (temporalPass && temporalPass.blendMaterial) {
        temporalPass.blendMaterial.uniforms.uPathTraceMode.value = mode ? 1 : 0;
    }
}

// --- Color Grading Controls ---
export function enableColorGrading(on) {
    colorGradingEnabled = on;
    if (colorGradingPass) colorGradingPass.enabled = on;
    updateEnabled();
}

export function setColorGradingParams({ exposure, contrast, saturation } = {}) {
    if (!colorGradingPass) return;
    if (exposure !== undefined) colorGradingPass.uniforms.uExposure.value = exposure;
    if (contrast !== undefined) colorGradingPass.uniforms.uContrast.value = contrast;
    if (saturation !== undefined) colorGradingPass.uniforms.uSaturation.value = saturation;
}

// --- Vignette Controls ---
export function enableVignette(on) {
    vignetteEnabled = on;
    if (vignettePass) vignettePass.enabled = on;
    updateEnabled();
}

export function setVignetteParams({ strength, softness } = {}) {
    if (!vignettePass) return;
    if (strength !== undefined) vignettePass.uniforms.uStrength.value = strength;
    if (softness !== undefined) vignettePass.uniforms.uSoftness.value = softness;
}

// --- Tone Mapping Controls ---
export function setToneMappingMode(mode) {
    toneMappingMode = mode;
    if (toneMappingPass) toneMappingPass.uniforms.uMode.value = mode;
}

export function setToneMappingExposure(v) {
    if (toneMappingPass) toneMappingPass.uniforms.uExposure.value = v;
}

// --- Internal ---
function updateEnabled() {
    // Tone mapping is always on (carries gamma), so composer is always enabled
    enabled = true;
}

// --- Get current state (for presets) ---
export function getState() {
    return {
        bloom: bloomEnabled,
        bloomStrength: bloomPass ? bloomPass.strength : 0.4,
        chromatic: chromaticEnabled,
        chromaticAmount: chromaticPass ? chromaticPass.uniforms.uAmount.value : 0.005,
        grain: grainEnabled,
        grainIntensity: grainPass ? grainPass.uniforms.uIntensity.value : 0.15,
        dof: dofEnabled,
        temporal: temporalEnabled,
        colorGrading: colorGradingEnabled,
        vignette: vignetteEnabled,
        toneMappingMode: toneMappingMode,
    };
}

export function setState(state) {
    if (state.bloom !== undefined) enableBloom(state.bloom);
    if (state.bloomStrength !== undefined) setBloomParams({ strength: state.bloomStrength });
    if (state.chromatic !== undefined) enableChromatic(state.chromatic);
    if (state.chromaticAmount !== undefined) setChromaticAberration(state.chromaticAmount);
    if (state.grain !== undefined) enableGrain(state.grain);
    if (state.grainIntensity !== undefined) setFilmGrain(state.grainIntensity);
    if (state.dof !== undefined) enableDOF(state.dof);
    if (state.temporal !== undefined) enableTemporal(state.temporal);
    if (state.colorGrading !== undefined) enableColorGrading(state.colorGrading);
    if (state.vignette !== undefined) enableVignette(state.vignette);
    if (state.toneMappingMode !== undefined) setToneMappingMode(state.toneMappingMode);
}
