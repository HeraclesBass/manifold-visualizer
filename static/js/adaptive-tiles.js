/**
 * adaptive-tiles.js — Adaptive per-tile raymarching via WebGPU compute.
 *
 * Divides the screen into 16x16 pixel tiles. A classification pre-pass traces
 * one coarse ray per tile center to estimate distance-to-surface, then assigns
 * each tile a quality tier:
 *
 *   - Near-surface  (min dist < 0.5)   → 384 steps  (full detail)
 *   - Medium        (min dist < 2.0)   → 128 steps  (good detail)
 *   - Far           (min dist < 10.0)  →  64 steps  (basic)
 *   - Background    (min dist >= 10.0) →  16 steps  (skip)
 *
 * The main fractal shader reads per-tile quality from a storage buffer instead
 * of using the global u.qualitySteps, eliminating wasted computation on empty
 * space. Estimated 40-60% step reduction for same visual quality.
 *
 * This is impossible with WebGL's fixed fragment shader model — the true
 * payoff of the WebGPU migration.
 */

import {
    WGSL_UNIFORM_STRUCT, WGSL_UTILS, WGSL_MAIN_BODY, UNIFORM_BUFFER_SIZE,
    WGSL_LIGHT_STRUCT, WGSL_FEATURE_STRUCT,
    MANDELBULB_DE, JULIA3D_DE, MANDELBOX_DE, SIERPINSKI_DE, KALI_DE,
    PSEUDOKLEINIAN_DE, AMAZINGSURF_DE, MENGERMBOX_DE,
    BRISTORBROT_DE, AMAZINGBOX_DE, QUATMANDELBROT_DE,
    MANDELBULB_ITER_MULT, JULIA3D_ITER_MULT, MANDELBOX_ITER_MULT,
    SIERPINSKI_ITER_MULT, KALI_ITER_MULT,
    PSEUDOKLEINIAN_ITER_MULT, AMAZINGSURF_ITER_MULT, MENGERMBOX_ITER_MULT,
    BRISTORBROT_ITER_MULT, AMAZINGBOX_ITER_MULT, QUATMANDELBROT_ITER_MULT,
    packUniforms,
} from './fractals-wgsl.js';

const TILE_SIZE = 16;

// Quality tiers (step counts)
const STEPS_NEAR = 384;
const STEPS_MEDIUM = 128;
const STEPS_FAR = 64;
const STEPS_BACKGROUND = 16;

// ---------------------------------------------------------------------------
// DE code lookup
// ---------------------------------------------------------------------------

const DE_CODE = {
    mandelbulb:     MANDELBULB_DE,
    julia3d:        JULIA3D_DE,
    mandelbox:      MANDELBOX_DE,
    sierpinski:     SIERPINSKI_DE,
    kalibox:        KALI_DE,
    pseudokleinian: PSEUDOKLEINIAN_DE,
    amazingsurf:    AMAZINGSURF_DE,
    mengermbox:     MENGERMBOX_DE,
    bristorbrot:    BRISTORBROT_DE,
    amazingbox:     AMAZINGBOX_DE,
    quatmandelbrot: QUATMANDELBROT_DE,
};

const ITER_MULT = {
    mandelbulb:     MANDELBULB_ITER_MULT,
    julia3d:        JULIA3D_ITER_MULT,
    mandelbox:      MANDELBOX_ITER_MULT,
    sierpinski:     SIERPINSKI_ITER_MULT,
    kalibox:        KALI_ITER_MULT,
    pseudokleinian: PSEUDOKLEINIAN_ITER_MULT,
    amazingsurf:    AMAZINGSURF_ITER_MULT,
    mengermbox:     MENGERMBOX_ITER_MULT,
    bristorbrot:    BRISTORBROT_ITER_MULT,
    amazingbox:     AMAZINGBOX_ITER_MULT,
    quatmandelbrot: QUATMANDELBROT_ITER_MULT,
};

// ---------------------------------------------------------------------------
// Tile classification pre-pass shader
// ---------------------------------------------------------------------------

// Classify-only uniform declaration (no outputTex at binding 1)
const CLASSIFY_UNIFORM_STRUCT = /* wgsl */ `
struct Uniforms {
    time: f32,
    colorOffset: f32,
    resolution: vec2f,
    cameraPos: vec3f,
    focalLength: f32,
    cameraTarget: vec3f,
    volumetricIntensity: f32,
    paletteA: vec3f,
    qualitySteps: i32,
    paletteB: vec3f,
    qualityEpsilon: f32,
    paletteC: vec3f,
    audioBass: f32,
    paletteD: vec3f,
    audioMid: f32,
    audioTreble: f32,
    audioMod1: f32,
    audioMod2: f32,
    audioMod3: f32,
    audioMod4: f32,
    power: f32,
    maxIter: i32,
    bailout: f32,
    scale: f32,
    minRadius: f32,
    fixedRadius: f32,
    _pad0: f32,
    juliaC: vec4f,
    // Visual quality (v4.0) — vec3f first for alignment
    orbitTrapPoint: vec3f,
    orbitTrapMode: i32,
    softShadowEnable: f32,
    aoSamples: i32,
    fogTintEnable: f32,
    morphFactor: f32,
    morphTargetType: i32,
    csgMode: i32,
    csgSecondType: i32,
    csgSmoothK: f32,
    _pad1: f32,
    specularStrength: f32,
    fresnelStrength: f32,
    shadowJitter: f32,
    stepGlow: f32,
    toneMappingMode: i32,
    toneMappingExposure: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
`;

function buildClassifyShader(fractalType) {
    const de = DE_CODE[fractalType];
    if (!de) return null;

    return /* wgsl */ `
${CLASSIFY_UNIFORM_STRUCT}

// Minimal utilities needed for classification (getRayDir only)
fn getRayDir(uv: vec2f, ro: vec3f, lookAt: vec3f) -> vec3f {
    let forward = normalize(lookAt - ro);
    let right = normalize(cross(forward, vec3f(0.0, 1.0, 0.0)));
    let up = cross(right, forward);
    return normalize(forward * u.focalLength + right * uv.x + up * uv.y);
}

${de}

@group(0) @binding(2) var<storage, read_write> tileQuality: array<u32>;

@compute @workgroup_size(8, 8)
fn classifyTiles(@builtin(global_invocation_id) gid: vec3u) {
    let tilesX = u32(ceil(u.resolution.x / ${TILE_SIZE}.0));
    let tilesY = u32(ceil(u.resolution.y / ${TILE_SIZE}.0));
    if (gid.x >= tilesX || gid.y >= tilesY) { return; }

    // Compute UV for tile center pixel (flip Y to match rendering)
    let centerX = f32(gid.x * ${TILE_SIZE}u) + ${TILE_SIZE / 2}.0;
    let centerY = f32(u32(u.resolution.y) - gid.y * ${TILE_SIZE}u - ${TILE_SIZE / 2}u);
    let res = u.resolution;
    let uv = (vec2f(centerX, centerY) - 0.5 * res) / res.y;

    let ro = u.cameraPos;
    let rd = getRayDir(uv, ro, u.cameraTarget);

    // Coarse trace: 32 steps to estimate distance
    var t: f32 = 0.0;
    var minD: f32 = 1e10;
    for (var i: i32 = 0; i < 32; i++) {
        let p = ro + rd * t;
        let d = DE(p);
        minD = min(minD, d);
        if (d < 0.001 || t > 200.0) { break; }
        t += d;
    }

    // Classify tile based on minimum distance to surface
    var quality: u32;
    if (minD > 10.0) {
        quality = ${STEPS_BACKGROUND}u;
    } else if (minD > 2.0) {
        quality = ${STEPS_FAR}u;
    } else if (minD > 0.5) {
        quality = ${STEPS_MEDIUM}u;
    } else {
        quality = ${STEPS_NEAR}u;
    }

    let tileIdx = gid.y * tilesX + gid.x;
    tileQuality[tileIdx] = quality;
}
`;
}

// ---------------------------------------------------------------------------
// Adaptive main body (reads per-tile quality instead of u.qualitySteps)
// ---------------------------------------------------------------------------

const WGSL_ADAPTIVE_MAIN_BODY = (iterMult) => /* wgsl */ `
@group(0) @binding(2) var<storage, read> tileQuality: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let dims = textureDimensions(outputTex);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }

    // Look up per-tile quality
    let tilesPerRow = (dims.x + ${TILE_SIZE - 1}u) / ${TILE_SIZE}u;
    let tileX = gid.x / ${TILE_SIZE}u;
    let tileY = gid.y / ${TILE_SIZE}u;
    let tileIdx = tileY * tilesPerRow + tileX;
    let adaptiveSteps = i32(tileQuality[tileIdx]);

    let fragCoord = vec2f(f32(gid.x) + 0.5, f32(dims.y - gid.y) - 0.5);
    let res = vec2f(f32(dims.x), f32(dims.y));
    let uv = (fragCoord - 0.5 * res) / res.y;
    let vUvY = f32(gid.y) / res.y;

    let ro = u.cameraPos;
    let rd = getRayDir(uv, ro, u.cameraTarget);

    // Sphere-trace with per-tile adaptive step count
    var t: f32 = 0.0;
    var d: f32 = 0.0;
    var steps: i32 = 0;
    for (var i: i32 = 0; i < 512; i++) {
        if (i >= adaptiveSteps) { break; }
        let p = ro + rd * t;
        d = DE(p);
        if (d < u.qualityEpsilon || t > MAX_DIST) { break; }
        t += d;
        steps = i;
    }

    var col: vec3f;
    if (t < MAX_DIST && d < u.qualityEpsilon) {
        let p = ro + rd * t;
        let n = calcNormal(p);
        let iter = iterationCount(p);
        let baseColor = palette(
            iter * ${iterMult} + u.colorOffset + u.audioMid * 0.3,
            u.paletteA, u.paletteB, u.paletteC, u.paletteD
        );
        col = getLighting(p, n, rd, baseColor, fragCoord);

        // Audio-reactive glow
        let glowColor = palette(
            iter * ${iterMult} + u.colorOffset + 0.5,
            u.paletteA, u.paletteB, u.paletteC, u.paletteD
        );
        col += glowColor * u.audioMod4 * 0.15;

        let fog = 1.0 - exp(-0.0005 * t * t);
        col = mix(col, vec3f(0.02, 0.02, 0.06), fog);

        // See-through (only for near-surface tiles with enough step budget)
        if (t < SEE_THRU_DIST && adaptiveSteps >= ${STEPS_MEDIUM}) {
            let alpha = mix(0.15, 1.0, smoothstep(0.0, SEE_THRU_DIST, t));
            let t2 = secondLayerMarch(ro, rd, t);
            var inner: vec3f;
            if (t2 > 0.0) {
                let p2 = ro + rd * t2;
                let n2 = calcNormal(p2);
                let iter2 = iterationCount(p2);
                let bc2 = palette(
                    iter2 * ${iterMult} + u.colorOffset + u.audioMid * 0.3,
                    u.paletteA, u.paletteB, u.paletteC, u.paletteD
                );
                inner = getLighting(p2, n2, rd, bc2, fragCoord);
                inner += glowColor * u.audioMod4 * 0.1;
                let fog2 = 1.0 - exp(-0.0005 * t2 * t2);
                inner = mix(inner, vec3f(0.02, 0.02, 0.06), fog2);
            } else {
                inner = mix(vec3f(0.02, 0.02, 0.06), vec3f(0.05, 0.05, 0.15), vUvY);
            }
            col = mix(inner, col, alpha);
        }
    } else {
        // Encase reflection only for tiles with enough budget
        if (adaptiveSteps >= ${STEPS_FAR}) {
            col = encaseReflection(ro, rd, steps, ${iterMult}, fragCoord);
        } else {
            // Background tiles: simple gradient
            col = mix(vec3f(0.02, 0.02, 0.06), vec3f(0.05, 0.05, 0.15), vUvY);
        }
    }

    // Volumetric atmosphere (skip for background tiles)
    if (u.volumetricIntensity > 0.001 && adaptiveSteps >= ${STEPS_FAR}) {
        var volAccum: f32 = 0.0;
        var vt: f32 = 0.2;
        // Fewer vol samples for medium/far tiles
        let volSteps = select(32, select(16, 8, adaptiveSteps <= ${STEPS_FAR}), adaptiveSteps <= ${STEPS_MEDIUM});
        for (var i: i32 = 0; i < 32; i++) {
            if (i >= volSteps) { break; }
            let vp = ro + rd * vt;
            let vd = DE(vp);
            volAccum += exp(-vd * 8.0) * 0.03;
            vt += max(vd, 0.05);
            if (vt > min(t, MAX_DIST) || volAccum > 1.0) { break; }
        }
        volAccum = min(volAccum, 1.0);
        let volColor = palette(
            u.colorOffset + 0.25,
            u.paletteA, u.paletteB, u.paletteC, u.paletteD
        );
        let volMod = u.volumetricIntensity * (1.0 + u.audioMod4 * 2.0);
        col += volColor * volAccum * volMod * 0.4;
    }

    col = pow(col, vec3f(0.4545));
    textureStore(outputTex, vec2i(gid.xy), vec4f(col, 1.0));
}
`;

// ---------------------------------------------------------------------------
// Build full adaptive shader for a fractal type
// ---------------------------------------------------------------------------

function buildAdaptiveShader(fractalType) {
    const de = DE_CODE[fractalType];
    const iterMult = ITER_MULT[fractalType];
    if (!de || !iterMult) return null;

    // WGSL_UNIFORM_STRUCT embeds rgba8unorm for binding 1; replace with rgba16float
    // for the HDR storage texture path (v7.0 Wave 0B/1).
    const uniformStructHDR = WGSL_UNIFORM_STRUCT.replace('rgba8unorm', 'rgba16float');

    return /* wgsl */ `
${uniformStructHDR}
// v7.0 Wave 0A — Light and Feature uniform structs
${WGSL_LIGHT_STRUCT}
${WGSL_FEATURE_STRUCT}
@group(0) @binding(3) var<uniform> lights: LightUniforms;
@group(0) @binding(4) var<uniform> features: FeatureUniforms;
${WGSL_UTILS}
${de}
${WGSL_ADAPTIVE_MAIN_BODY(iterMult)}
`;
}

// ---------------------------------------------------------------------------
// Pipeline management
// ---------------------------------------------------------------------------

let device = null;
let tileQualityBuffer = null;
let tileQualityStagingBuffer = null; // for CPU readback of stats
let lastTilesX = 0;
let lastTilesY = 0;
let initialized = false;

// Per-fractal pipeline caches
const classifyPipelines = new Map();
const adaptivePipelines = new Map();

// Tile distribution stats (updated on readback)
let tileStats = { near: 0, medium: 0, far: 0, background: 0, total: 0 };
let statsReadbackPending = false;
let statsFrameCounter = 0;

/**
 * Initialize the adaptive tile system.
 * @param {GPUDevice} gpuDevice
 * @param {number} width — viewport width
 * @param {number} height — viewport height
 */
export function init(gpuDevice, width, height) {
    device = gpuDevice;
    ensureTileBuffer(width, height);
    initialized = true;
    console.log('adaptive-tiles.js: Initialized —', lastTilesX, 'x', lastTilesY, 'tiles');
}

/**
 * Ensure tile quality buffer is large enough for current viewport.
 */
function ensureTileBuffer(width, height) {
    const tilesX = Math.ceil(width / TILE_SIZE);
    const tilesY = Math.ceil(height / TILE_SIZE);

    if (tilesX === lastTilesX && tilesY === lastTilesY && tileQualityBuffer) return;

    lastTilesX = tilesX;
    lastTilesY = tilesY;
    const numTiles = tilesX * tilesY;

    // Destroy old buffers
    if (tileQualityBuffer) tileQualityBuffer.destroy();
    if (tileQualityStagingBuffer) tileQualityStagingBuffer.destroy();

    tileQualityBuffer = device.createBuffer({
        size: numTiles * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    tileQualityStagingBuffer = device.createBuffer({
        size: numTiles * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
}

/**
 * Get or create the tile classification pipeline for a fractal type.
 */
function getClassifyPipeline(fractalType) {
    if (classifyPipelines.has(fractalType)) return classifyPipelines.get(fractalType);

    const code = buildClassifyShader(fractalType);
    if (!code) return null;

    const shaderModule = device.createShaderModule({ code });

    const bindGroupLayout = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            // binding 1 is outputTex in the uniform struct but not used by classify
            // We still need it declared for the struct to match... actually no.
            // The classify shader uses the same WGSL_UNIFORM_STRUCT but doesn't
            // declare @binding(1). So we just need binding 0 and binding 2.
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ]
    });

    const pipeline = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
        compute: { module: shaderModule, entryPoint: 'classifyTiles' }
    });

    const result = { pipeline, bindGroupLayout };
    classifyPipelines.set(fractalType, result);
    return result;
}

/**
 * Get or create the adaptive raymarching pipeline for a fractal type.
 */
function getAdaptivePipeline(fractalType) {
    if (adaptivePipelines.has(fractalType)) return adaptivePipelines.get(fractalType);

    const code = buildAdaptiveShader(fractalType);
    if (!code) return null;

    const shaderModule = device.createShaderModule({ code });

    const bindGroupLayout = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: {
                access: 'write-only', format: 'rgba16float', viewDimension: '2d'
            }},
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            // v7.0 Wave 0A — Light + Feature uniform buffers
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, // LightUniforms
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, // FeatureUniforms
        ]
    });

    const pipeline = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
        compute: { module: shaderModule, entryPoint: 'main' }
    });

    const result = { pipeline, bindGroupLayout };
    adaptivePipelines.set(fractalType, result);
    return result;
}

// Module-level dummy buffers for optional light+feature params (created on first use)
let _dummyLightBuffer = null;
let _dummyFeatureBuffer = null;

function getDummyLightBuffer() {
    if (!_dummyLightBuffer) {
        _dummyLightBuffer = device.createBuffer({
            size: 256,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            label: 'adaptive-tiles dummy LightUniforms',
        });
    }
    return _dummyLightBuffer;
}

function getDummyFeatureBuffer() {
    if (!_dummyFeatureBuffer) {
        _dummyFeatureBuffer = device.createBuffer({
            size: 32,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            label: 'adaptive-tiles dummy FeatureUniforms',
        });
    }
    return _dummyFeatureBuffer;
}

/**
 * Dispatch the full adaptive pipeline:
 *   1. Tile classification pre-pass
 *   2. Adaptive raymarching main pass
 *
 * @param {string} fractalType — 'mandelbulb' | 'julia3d' | 'mandelbox'
 * @param {GPUTexture} outputTexture — rgba16float storage texture
 * @param {GPUBuffer} uniformBuffer — 256-byte uniform buffer (already written)
 * @param {GPUBuffer|null} lightBuffer — v7.0 LightUniforms (256 bytes), optional
 * @param {GPUBuffer|null} featureBuffer — v7.0 FeatureUniforms (32 bytes), optional
 * @returns {GPUCommandBuffer|null}
 */
export function dispatchAdaptive(fractalType, outputTexture, uniformBuffer, lightBuffer = null, featureBuffer = null) {
    if (!initialized || !device) return null;

    const classify = getClassifyPipeline(fractalType);
    const adaptive = getAdaptivePipeline(fractalType);
    if (!classify || !adaptive) return null;

    const width = outputTexture.width;
    const height = outputTexture.height;
    ensureTileBuffer(width, height);

    // Use provided buffers or fall back to zeroed dummy buffers
    const resolvedLightBuffer = lightBuffer || getDummyLightBuffer();
    const resolvedFeatureBuffer = featureBuffer || getDummyFeatureBuffer();

    const encoder = device.createCommandEncoder();

    // Pass 1: Tile classification
    const classifyBindGroup = device.createBindGroup({
        layout: classify.bindGroupLayout,
        entries: [
            { binding: 0, resource: { buffer: uniformBuffer } },
            { binding: 2, resource: { buffer: tileQualityBuffer } },
        ]
    });

    const pass1 = encoder.beginComputePass();
    pass1.setPipeline(classify.pipeline);
    pass1.setBindGroup(0, classifyBindGroup);
    pass1.dispatchWorkgroups(
        Math.ceil(lastTilesX / 8),
        Math.ceil(lastTilesY / 8)
    );
    pass1.end();

    // Pass 2: Adaptive raymarching (reads tile quality)
    const adaptiveBindGroup = device.createBindGroup({
        layout: adaptive.bindGroupLayout,
        entries: [
            { binding: 0, resource: { buffer: uniformBuffer } },
            { binding: 1, resource: outputTexture.createView() },
            { binding: 2, resource: { buffer: tileQualityBuffer } },
            // v7.0 Wave 0A — Light + Feature uniform buffers
            { binding: 3, resource: { buffer: resolvedLightBuffer } },
            { binding: 4, resource: { buffer: resolvedFeatureBuffer } },
        ]
    });

    const pass2 = encoder.beginComputePass();
    pass2.setPipeline(adaptive.pipeline);
    pass2.setBindGroup(0, adaptiveBindGroup);
    pass2.dispatchWorkgroups(
        Math.ceil(width / 8),
        Math.ceil(height / 8)
    );
    pass2.end();

    // Periodic stats readback (~every 60 frames = ~1Hz)
    statsFrameCounter++;
    let doReadback = false;
    if (statsFrameCounter >= 60 && !statsReadbackPending) {
        encoder.copyBufferToBuffer(
            tileQualityBuffer, 0,
            tileQualityStagingBuffer, 0,
            lastTilesX * lastTilesY * 4
        );
        statsFrameCounter = 0;
        doReadback = true;
    }

    const commandBuffer = encoder.finish();

    // Schedule async readback after caller submits this buffer
    if (doReadback) {
        statsReadbackPending = true;
        // Use queueMicrotask so readback starts after the caller's submit()
        queueMicrotask(() => readbackStats());
    }

    return commandBuffer;
}

/**
 * Async readback of tile quality buffer for stats.
 */
async function readbackStats() {
    try {
        await tileQualityStagingBuffer.mapAsync(GPUMapMode.READ);
        const data = new Uint32Array(tileQualityStagingBuffer.getMappedRange().slice(0));
        tileQualityStagingBuffer.unmap();

        let near = 0, medium = 0, far = 0, background = 0;
        for (let i = 0; i < data.length; i++) {
            switch (data[i]) {
                case STEPS_NEAR:       near++; break;
                case STEPS_MEDIUM:     medium++; break;
                case STEPS_FAR:        far++; break;
                case STEPS_BACKGROUND: background++; break;
            }
        }
        tileStats = {
            near, medium, far, background,
            total: data.length,
        };
    } catch (e) {
        // readback failed — keep old stats
    }
    statsReadbackPending = false;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

export function isInitialized() { return initialized; }

export function getTileStats() { return tileStats; }

/**
 * Estimated step reduction vs. uniform quality.
 * Returns a ratio (0-1) where 0.4 means "60% fewer steps than uniform".
 */
export function getStepReduction() {
    const s = tileStats;
    if (s.total === 0) return 0;
    const uniformSteps = s.total * STEPS_NEAR; // if all tiles were max quality
    const adaptiveSteps = s.near * STEPS_NEAR + s.medium * STEPS_MEDIUM
                        + s.far * STEPS_FAR + s.background * STEPS_BACKGROUND;
    return 1 - (adaptiveSteps / uniformSteps);
}

export function getTileSize() { return TILE_SIZE; }
export function getTilesX() { return lastTilesX; }
export function getTilesY() { return lastTilesY; }

export function destroy() {
    initialized = false;
    device = null;
    // Clean up dummy buffers (created lazily by dispatchAdaptive)
    if (_dummyLightBuffer) { _dummyLightBuffer.destroy(); _dummyLightBuffer = null; }
    if (_dummyFeatureBuffer) { _dummyFeatureBuffer.destroy(); _dummyFeatureBuffer = null; }
}
