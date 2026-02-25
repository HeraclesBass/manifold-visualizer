/**
 * audio-compute.js — WebGPU compute shader FFT audio analysis.
 *
 * When WebGPU is available, this module performs FFT analysis entirely on the GPU:
 *   1. Audio samples written to a GPU storage buffer
 *   2. Compute shader: Hann window → bit-reversal → butterfly FFT → magnitude
 *   3. Compute shader: 7-band extraction, beat detection, spectral features
 *   4. Results read back to CPU via a mapped staging buffer
 *
 * Falls back to AudioWorklet when WebGPU is unavailable.
 */

const FFT_SIZE = 2048;
const HALF_N = FFT_SIZE >> 1;
const NUM_BANDS = 7;

// Band edges in Hz (same as AudioWorklet)
const BAND_EDGES = [20, 60, 250, 500, 2000, 4000, 6000, 20000];
const BAND_MULTS = [1.5, 1.3, 1.5, 2.0, 2.5, 3.0, 4.0];

// ---------------------------------------------------------------------------
// WGSL Compute Shaders
// ---------------------------------------------------------------------------

// Pass 1: Apply Hann window + bit-reversal permutation + butterfly FFT
const FFT_SHADER = /* wgsl */ `
struct Params {
    fftSize: u32,
    halfN: u32,
    sensitivity: f32,
    sampleRate: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> inputSamples: array<f32>;
@group(0) @binding(2) var<storage, read_write> fftReal: array<f32>;
@group(0) @binding(3) var<storage, read_write> fftImag: array<f32>;

// Pre-computed Hann window coefficient
fn hannWindow(i: u32, N: u32) -> f32 {
    return 0.5 * (1.0 - cos(6.28318530718 * f32(i) / f32(N - 1u)));
}

// Bit-reversal for N = 2048 (11 bits)
fn bitReverse(x: u32) -> u32 {
    var v = x;
    v = ((v >> 1u) & 0x55555555u) | ((v & 0x55555555u) << 1u);
    v = ((v >> 2u) & 0x33333333u) | ((v & 0x33333333u) << 2u);
    v = ((v >> 4u) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4u);
    v = ((v >> 8u) & 0x00FF00FFu) | ((v & 0x00FF00FFu) << 8u);
    v = (v >> 16u) | (v << 16u);
    return v >> (32u - 11u); // 11 bits for N=2048
}

// Pass 1: Window + bit-reversal copy
@compute @workgroup_size(256)
fn windowAndReorder(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= params.fftSize) { return; }
    let rev = bitReverse(i);
    fftReal[rev] = inputSamples[i] * hannWindow(i, params.fftSize);
    fftImag[rev] = 0.0;
}
`;

// Pass 2: Butterfly stages (dispatched log2(N) times with different stage params)
const BUTTERFLY_SHADER = /* wgsl */ `
struct ButterflyParams {
    stageSize: u32,
    halfSize: u32,
    fftSize: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> bp: ButterflyParams;
@group(0) @binding(1) var<storage, read_write> fftReal: array<f32>;
@group(0) @binding(2) var<storage, read_write> fftImag: array<f32>;

@compute @workgroup_size(256)
fn butterflyStage(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= bp.fftSize / 2u) { return; }

    // Which butterfly group and which element within the group
    let group = idx / bp.halfSize;
    let j = idx % bp.halfSize;
    let i = group * bp.stageSize;

    let e = i + j;
    let o = e + bp.halfSize;

    // Twiddle factor
    let angle = -6.28318530718 * f32(j) / f32(bp.stageSize);
    let twR = cos(angle);
    let twI = sin(angle);

    // Butterfly
    let tR = twR * fftReal[o] - twI * fftImag[o];
    let tI = twR * fftImag[o] + twI * fftReal[o];

    let eR = fftReal[e];
    let eI = fftImag[e];

    fftReal[o] = eR - tR;
    fftImag[o] = eI - tI;
    fftReal[e] = eR + tR;
    fftImag[e] = eI + tI;
}
`;

// Pass 3: Magnitude computation + band extraction + features
const ANALYSIS_SHADER = /* wgsl */ `
struct Params {
    fftSize: u32,
    halfN: u32,
    sensitivity: f32,
    sampleRate: f32,
};

struct BandConfig {
    binStart: array<u32, 8>,
    bandMult: array<f32, 7>,
    _pad: f32,
};

// Output: 7 bands + beat + flux + energy + centroid + onset + BPM stuff
struct AnalysisResult {
    bands: array<f32, 7>,
    beatEvent: f32,
    rawFlux: f32,
    rawEnergy: f32,
    rawCentroid: f32,
    rawOnset: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> fftReal: array<f32>;
@group(0) @binding(2) var<storage, read> fftImag: array<f32>;
@group(0) @binding(3) var<storage, read_write> magnitudes: array<f32>;
@group(0) @binding(4) var<storage, read_write> prevMagnitudes: array<f32>;
@group(0) @binding(5) var<storage, read_write> result: AnalysisResult;
@group(0) @binding(6) var<uniform> bandCfg: BandConfig;
@group(0) @binding(7) var<storage, read_write> beatHistory: array<f32>;
@group(0) @binding(8) var<storage, read_write> beatState: array<f32>; // [histIdx, cooldown, prevEnergy]

// Compute magnitudes (one thread per bin)
@compute @workgroup_size(256)
fn computeMagnitudes(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= params.halfN) { return; }

    let re = fftReal[i];
    let im = fftImag[i];
    let linear = sqrt(re * re + im * im) / f32(params.halfN);
    let db = 20.0 * log(max(linear, 1e-10)) / log(10.0);
    let normalized = clamp((db + 100.0) / 70.0, 0.0, 1.0);
    magnitudes[i] = normalized;
}

// Band extraction + features (single workgroup)
@compute @workgroup_size(1)
fn extractFeatures() {
    let halfN = params.halfN;
    let sens = params.sensitivity;

    // 7-band extraction
    for (var b: u32 = 0u; b < 7u; b++) {
        let lo = bandCfg.binStart[b];
        let hi = bandCfg.binStart[b + 1u];
        var sum: f32 = 0.0;
        let count = max(hi - lo, 1u);
        for (var i: u32 = lo; i < hi && i < halfN; i++) {
            sum += magnitudes[i];
        }
        result.bands[b] = min(1.0, (sum / f32(count)) * sens * bandCfg.bandMult[b]);
    }

    // Energy
    var totalEnergy: f32 = 0.0;
    for (var i: u32 = 0u; i < halfN; i++) {
        totalEnergy += magnitudes[i];
    }
    result.rawEnergy = min(1.0, (totalEnergy / f32(halfN)) * sens);

    // Spectral flux
    var flux: f32 = 0.0;
    for (var i: u32 = 0u; i < halfN; i++) {
        let diff = magnitudes[i] - prevMagnitudes[i];
        if (diff > 0.0) { flux += diff; }
    }
    result.rawFlux = min(1.0, flux / f32(halfN) * sens * 30.0);

    // Spectral centroid
    var centNum: f32 = 0.0;
    var centDen: f32 = 0.0;
    for (var i: u32 = 0u; i < halfN; i++) {
        centNum += f32(i) * magnitudes[i];
        centDen += magnitudes[i];
    }
    result.rawCentroid = select(0.0, min(1.0, (centNum / centDen) / f32(halfN) * sens), centDen > 0.0);

    // Onset
    let prevE = beatState[2];
    result.rawOnset = min(1.0, max(0.0, result.rawEnergy - prevE) * 8.0);
    beatState[2] = result.rawEnergy;

    // Beat detection
    let beatEnergy = (result.bands[0] + result.bands[1]) * 0.5;
    let histIdx = u32(beatState[0]);
    beatHistory[histIdx % 43u] = beatEnergy;
    beatState[0] = f32((histIdx + 1u) % 43u);

    var avgBeatE: f32 = 0.0;
    for (var i: u32 = 0u; i < 43u; i++) { avgBeatE += beatHistory[i]; }
    avgBeatE /= 43.0;

    var cooldown = beatState[1];
    if (cooldown > 0.0) { cooldown -= 1.0; }
    result.beatEvent = 0.0;
    if (beatEnergy > avgBeatE * 1.3 && cooldown <= 0.0) {
        result.beatEvent = 1.0;
        cooldown = 6.0;
    }
    beatState[1] = cooldown;

    // Copy magnitudes to prev for next frame's flux
    for (var i: u32 = 0u; i < halfN; i++) {
        prevMagnitudes[i] = magnitudes[i];
    }
}
`;

// ---------------------------------------------------------------------------
// GPU Audio Pipeline
// ---------------------------------------------------------------------------

let device = null;
let fftPipeline = null;
let butterflyPipeline = null;
let magnitudePipeline = null;
let featurePipeline = null;

// GPU buffers
let inputBuffer = null;
let fftRealBuffer = null;
let fftImagBuffer = null;
let magnitudeBuffer = null;
let prevMagnitudeBuffer = null;
let resultBuffer = null;
let resultStagingBuffer = null;
let paramsBuffer = null;
let bandConfigBuffer = null;
let beatHistoryBuffer = null;
let beatStateBuffer = null;
let butterflyParamsBuffers = []; // one per stage (11 for N=2048)

// Bind groups
let fftBindGroup = null;
let magnitudeBindGroup = null;
let featureBindGroup = null;
let butterflyBindGroups = []; // one per stage (11 for N=2048)

let initialized = false;
let sampleRate = 48000;

// Ring buffer for accumulating samples (same as worklet)
let sampleRing = new Float32Array(FFT_SIZE);
let sampleRingIdx = 0;
let pendingAnalysis = false;

// Result readback
let lastResult = null;
let readbackPending = false;
let readbackStartTime = 0;

/**
 * Initialize the GPU audio compute pipeline.
 * @param {GPUDevice} gpuDevice
 * @param {number} audioSampleRate
 * @returns {boolean} success
 */
export async function init(gpuDevice, audioSampleRate = 48000) {
    device = gpuDevice;
    sampleRate = audioSampleRate;

    try {
        // Create shader modules
        const fftModule = device.createShaderModule({ code: FFT_SHADER });
        const butterflyModule = device.createShaderModule({ code: BUTTERFLY_SHADER });
        const analysisModule = device.createShaderModule({ code: ANALYSIS_SHADER });

        // Create buffers
        const bufferSize = FFT_SIZE * 4; // Float32
        inputBuffer = device.createBuffer({
            size: bufferSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
        fftRealBuffer = device.createBuffer({
            size: bufferSize, usage: GPUBufferUsage.STORAGE
        });
        fftImagBuffer = device.createBuffer({
            size: bufferSize, usage: GPUBufferUsage.STORAGE
        });
        magnitudeBuffer = device.createBuffer({
            size: HALF_N * 4, usage: GPUBufferUsage.STORAGE
        });
        prevMagnitudeBuffer = device.createBuffer({
            size: HALF_N * 4, usage: GPUBufferUsage.STORAGE
        });

        // Result buffer (12 floats: 7 bands + beat + flux + energy + centroid + onset)
        const resultSize = 12 * 4;
        resultBuffer = device.createBuffer({
            size: resultSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
        });
        resultStagingBuffer = device.createBuffer({
            size: resultSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });

        // Params buffer
        paramsBuffer = device.createBuffer({
            size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
        });

        // Band config buffer
        const binWidth = sampleRate / FFT_SIZE;
        const bandBins = new Uint32Array(8);
        for (let i = 0; i < 8; i++) {
            bandBins[i] = Math.min(HALF_N - 1, Math.floor(BAND_EDGES[i] / binWidth));
        }
        const bandConfigData = new ArrayBuffer(64);
        new Uint32Array(bandConfigData, 0, 8).set(bandBins);
        new Float32Array(bandConfigData, 32, 7).set(BAND_MULTS);
        bandConfigBuffer = device.createBuffer({
            size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
        });
        device.queue.writeBuffer(bandConfigBuffer, 0, bandConfigData);

        // Beat history + state
        beatHistoryBuffer = device.createBuffer({
            size: 44 * 4, usage: GPUBufferUsage.STORAGE
        });
        beatStateBuffer = device.createBuffer({
            size: 3 * 4, usage: GPUBufferUsage.STORAGE
        });

        // Create pipelines
        // Pass 1: Window + reorder
        const fftLayout = device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ]
        });
        fftPipeline = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [fftLayout] }),
            compute: { module: fftModule, entryPoint: 'windowAndReorder' }
        });
        fftBindGroup = device.createBindGroup({
            layout: fftLayout,
            entries: [
                { binding: 0, resource: { buffer: paramsBuffer } },
                { binding: 1, resource: { buffer: inputBuffer } },
                { binding: 2, resource: { buffer: fftRealBuffer } },
                { binding: 3, resource: { buffer: fftImagBuffer } },
            ]
        });

        // Pass 2: Butterfly stages
        const butterflyLayout = device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ]
        });
        butterflyPipeline = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [butterflyLayout] }),
            compute: { module: butterflyModule, entryPoint: 'butterflyStage' }
        });
        // Per-stage uniform buffers + bind groups (11 stages for N=2048)
        // Must be separate because writeBuffer is a queue op that executes
        // before command buffer submission — all stages would get last stage's params
        butterflyParamsBuffers = [];
        butterflyBindGroups = [];
        const numStages = Math.log2(FFT_SIZE); // 11 for 2048
        for (let s = 0; s < numStages; s++) {
            const size = 2 << s; // 2, 4, 8, ..., 2048
            const half = size >> 1;
            const buf = device.createBuffer({
                size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
            });
            // Write stage params once (they never change)
            device.queue.writeBuffer(buf, 0, new Uint32Array([size, half, FFT_SIZE, 0]));
            butterflyParamsBuffers.push(buf);
            butterflyBindGroups.push(device.createBindGroup({
                layout: butterflyLayout,
                entries: [
                    { binding: 0, resource: { buffer: buf } },
                    { binding: 1, resource: { buffer: fftRealBuffer } },
                    { binding: 2, resource: { buffer: fftImagBuffer } },
                ]
            }));
        }

        // Pass 3a: Magnitude computation
        const magLayout = device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ]
        });
        magnitudePipeline = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [magLayout] }),
            compute: { module: analysisModule, entryPoint: 'computeMagnitudes' }
        });
        magnitudeBindGroup = device.createBindGroup({
            layout: magLayout,
            entries: [
                { binding: 0, resource: { buffer: paramsBuffer } },
                { binding: 1, resource: { buffer: fftRealBuffer } },
                { binding: 2, resource: { buffer: fftImagBuffer } },
                { binding: 3, resource: { buffer: magnitudeBuffer } },
            ]
        });

        // Pass 3b: Feature extraction
        const featureLayout = device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ]
        });
        featurePipeline = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [featureLayout] }),
            compute: { module: analysisModule, entryPoint: 'extractFeatures' }
        });
        featureBindGroup = device.createBindGroup({
            layout: featureLayout,
            entries: [
                { binding: 0, resource: { buffer: paramsBuffer } },
                { binding: 1, resource: { buffer: fftRealBuffer } },
                { binding: 2, resource: { buffer: fftImagBuffer } },
                { binding: 3, resource: { buffer: magnitudeBuffer } },
                { binding: 4, resource: { buffer: prevMagnitudeBuffer } },
                { binding: 5, resource: { buffer: resultBuffer } },
                { binding: 6, resource: { buffer: bandConfigBuffer } },
                { binding: 7, resource: { buffer: beatHistoryBuffer } },
                { binding: 8, resource: { buffer: beatStateBuffer } },
            ]
        });

        initialized = true;
        console.log('audio-compute.js: GPU FFT pipeline initialized');
        return true;
    } catch (err) {
        console.warn('audio-compute.js: Failed to init GPU FFT:', err.message);
        initialized = false;
        return false;
    }
}

/**
 * Feed audio samples into the ring buffer.
 * Called from the AudioWorklet or ScriptProcessor with each render quantum.
 * @param {Float32Array} samples
 */
export function feedSamples(samples) {
    if (!initialized) return;
    for (let i = 0; i < samples.length; i++) {
        sampleRing[sampleRingIdx++] = samples[i];
        if (sampleRingIdx >= FFT_SIZE) {
            sampleRingIdx = 0;
            pendingAnalysis = true;
        }
    }
}

/**
 * Run the GPU FFT analysis pipeline if new data is ready.
 * Call this once per frame from the main update loop.
 * @param {number} sensitivity
 * @returns {Object|null} analysis results, or null if no new data
 */
export async function analyze(sensitivity = 0.5) {
    if (!initialized || !pendingAnalysis) return lastResult;
    // Unstick readbackPending after 500ms (device stall / tab hidden / browser bug)
    if (readbackPending) {
        if (performance.now() - readbackStartTime > 500) {
            readbackPending = false;
        } else {
            return lastResult;
        }
    }
    pendingAnalysis = false;

    // Upload samples to GPU
    device.queue.writeBuffer(inputBuffer, 0, sampleRing);

    // Upload params
    const paramsData = new ArrayBuffer(16);
    new Uint32Array(paramsData, 0, 2).set([FFT_SIZE, HALF_N]);
    new Float32Array(paramsData, 8, 2).set([sensitivity, sampleRate]);
    device.queue.writeBuffer(paramsBuffer, 0, paramsData);

    const encoder = device.createCommandEncoder();

    // Pass 1: Window + reorder
    const pass1 = encoder.beginComputePass();
    pass1.setPipeline(fftPipeline);
    pass1.setBindGroup(0, fftBindGroup);
    pass1.dispatchWorkgroups(Math.ceil(FFT_SIZE / 256));
    pass1.end();

    // Pass 2: Butterfly stages (log2(2048) = 11 stages, each with own bind group)
    for (let s = 0; s < butterflyBindGroups.length; s++) {
        const pass2 = encoder.beginComputePass();
        pass2.setPipeline(butterflyPipeline);
        pass2.setBindGroup(0, butterflyBindGroups[s]);
        pass2.dispatchWorkgroups(Math.ceil(FFT_SIZE / 2 / 256));
        pass2.end();
    }

    // Pass 3a: Magnitude
    const pass3a = encoder.beginComputePass();
    pass3a.setPipeline(magnitudePipeline);
    pass3a.setBindGroup(0, magnitudeBindGroup);
    pass3a.dispatchWorkgroups(Math.ceil(HALF_N / 256));
    pass3a.end();

    // Pass 3b: Feature extraction
    const pass3b = encoder.beginComputePass();
    pass3b.setPipeline(featurePipeline);
    pass3b.setBindGroup(0, featureBindGroup);
    pass3b.dispatchWorkgroups(1);
    pass3b.end();

    // Copy results to staging buffer for CPU readback
    encoder.copyBufferToBuffer(resultBuffer, 0, resultStagingBuffer, 0, 12 * 4);

    device.queue.submit([encoder.finish()]);

    // Async readback
    readbackPending = true;
    readbackStartTime = performance.now();
    try {
        await resultStagingBuffer.mapAsync(GPUMapMode.READ);
        const data = new Float32Array(resultStagingBuffer.getMappedRange().slice(0));
        resultStagingBuffer.unmap();

        lastResult = {
            bands: data.slice(0, 7),
            beatEvent: data[7] > 0.5,
            rawFlux: data[8],
            rawEnergy: data[9],
            rawCentroid: data[10],
            rawOnset: data[11],
        };
    } catch (err) {
        // Readback failed — use last result
    }
    readbackPending = false;

    return lastResult;
}

export function isInitialized() {
    return initialized;
}

export function getLastResult() {
    return lastResult;
}

export function destroy() {
    initialized = false;
    device = null;
    lastResult = null;
}
