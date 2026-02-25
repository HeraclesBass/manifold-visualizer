/**
 * hq-render.js — HQ Render Engine client module (v10.0).
 *
 * Two modes:
 *   Snapshot: capture current frame → POST to A100 → get PNG/EXR back
 *   Video:    record keyframes while interacting → POST buffer → get MP4 back
 *
 * v10.1: Audio capture via MediaRecorder during video recording.
 *        Per-frame light + feature UBO capture for full visual fidelity.
 */

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const PRIMARY_UBO_SIZE = 256;
const LIGHT_UBO_SIZE = 256;   // 8 lights × 8 floats (positions interleaved with colors)
const FEATURE_UBO_SIZE = 32;  // 8 floats
const KEYFRAME_SIZE = PRIMARY_UBO_SIZE; // per-keyframe: primary only (lights/features shared)
const MAX_KEYFRAME_DURATION = 120; // seconds
const MAX_KEYFRAMES = 3600; // 120s × 30fps

// ---------------------------------------------------------------------------
// Module State
// ---------------------------------------------------------------------------

let engineRef = null;
let remoteGPURef = null;
let audioRef = null;

// Keyframe capture state
let capturing = false;
let keyframeBuffer = [];        // Array of Float32Array(64) — primary UBO per frame
let captureStartTime = 0;
let captureFPS = 30;
let captureFrameInterval = 0;
let lastCaptureTime = 0;

// Audio recording state
let audioRecorder = null;
let audioChunks = [];
let audioBlob = null;
let audioReadyPromise = null;

// Current render state (for snapshot)
let lastFractalType = '';
let lastPrimaryUniforms = null;  // Float32Array(64)
let lastLightPosData = null;     // Float32Array(32) — positions + intensity
let lastLightColorData = null;   // Float32Array(32) — colors + phase
let lastFeatureData = null;      // Float32Array(8)

// Gallery
let completedRenders = [];
const GALLERY_STORAGE_KEY = 'manifold-hq-renders';

// Callbacks
const progressCallbacks = [];
const completeCallbacks = [];

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

export function init(engine, remoteGPU) {
    engineRef = engine;
    remoteGPURef = remoteGPU;
    // Grab audio module ref for recording stream
    if (engine.getAudioModule) audioRef = engine.getAudioModule();
    loadGalleryFromStorage();
}

// ---------------------------------------------------------------------------
// Uniform Snapshot (called from engine.animate)
// ---------------------------------------------------------------------------

/**
 * Update cached uniform state. Called every frame from engine.animate()
 * so we always have the latest state for snapshot requests.
 */
export function updateUniforms(fractalType, primaryUniforms, lightPosData, lightColorData, featureData) {
    lastFractalType = fractalType;
    lastPrimaryUniforms = primaryUniforms;
    lastLightPosData = lightPosData;
    lastLightColorData = lightColorData;
    lastFeatureData = featureData;
}

// ---------------------------------------------------------------------------
// Light UBO Builder
// ---------------------------------------------------------------------------

/**
 * Build the 256-byte interleaved light UBO from separate position and color arrays.
 * WGSL struct: per-light [pos.xyz(3) + intensity(1) + color.rgb(3) + phase(1)] × 8 = 64 floats
 */
function buildLightUBO(posData, colorData) {
    const ubo = new Float32Array(64);
    for (let i = 0; i < 8; i++) {
        const src = i * 4;  // index into 32-float arrays
        const dst = i * 8;  // index into 64-float interleaved UBO
        // pos.xyz + intensity
        ubo[dst]     = posData[src];
        ubo[dst + 1] = posData[src + 1];
        ubo[dst + 2] = posData[src + 2];
        ubo[dst + 3] = posData[src + 3];
        // color.rgb + phase
        ubo[dst + 4] = colorData[src];
        ubo[dst + 5] = colorData[src + 1];
        ubo[dst + 6] = colorData[src + 2];
        ubo[dst + 7] = colorData[src + 3];
    }
    return ubo;
}

// ---------------------------------------------------------------------------
// Keyframe Capture (for video recording)
// ---------------------------------------------------------------------------

export function isCapturing() { return capturing; }
export function getKeyframeCount() { return keyframeBuffer.length; }
export function getCaptureDuration() {
    return capturing ? (performance.now() - captureStartTime) / 1000 : 0;
}

export function startCapture(fps = 30) {
    if (capturing) return;
    capturing = true;
    keyframeBuffer = [];
    captureFPS = fps;
    captureFrameInterval = 1000 / fps;
    captureStartTime = performance.now();
    lastCaptureTime = 0;

    // Start audio recording
    audioChunks = [];
    audioBlob = null;
    audioReadyPromise = null;
    if (audioRef && audioRef.isActive && audioRef.isActive()) {
        try {
            const stream = audioRef.createRecordingStream();
            if (stream) {
                // Try opus in webm, fall back to default
                const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
                    ? 'audio/webm;codecs=opus' : 'audio/webm';
                audioRecorder = new MediaRecorder(stream, { mimeType });
                audioRecorder.ondataavailable = (e) => {
                    if (e.data.size > 0) audioChunks.push(e.data);
                };
                audioRecorder.start(100); // collect chunks every 100ms
                console.log('hq-render: audio recording started');
            }
        } catch (e) {
            console.warn('hq-render: audio capture not available:', e.message);
            audioRecorder = null;
        }
    }

    console.log(`hq-render: started keyframe capture at ${fps}fps`);
}

export function stopCapture() {
    if (!capturing) return;
    capturing = false;
    const duration = (performance.now() - captureStartTime) / 1000;

    // Stop audio recording (async — blob ready after onstop fires)
    if (audioRecorder && audioRecorder.state !== 'inactive') {
        audioReadyPromise = new Promise(resolve => {
            audioRecorder.onstop = () => {
                audioBlob = new Blob(audioChunks, { type: audioRecorder.mimeType || 'audio/webm' });
                audioChunks = [];
                console.log(`hq-render: audio captured (${(audioBlob.size / 1024).toFixed(1)} KB)`);
                resolve();
            };
            audioRecorder.stop();
        });
    }
    // Disconnect recording stream tap
    if (audioRef && audioRef.stopRecordingStream) {
        audioRef.stopRecordingStream();
    }
    audioRecorder = null;

    console.log(`hq-render: stopped capture — ${keyframeBuffer.length} keyframes (${duration.toFixed(1)}s)`);
    return {
        count: keyframeBuffer.length,
        duration,
        fps: captureFPS,
        hasAudio: !!(audioBlob || audioReadyPromise),
    };
}

/**
 * Called from engine.animate() every frame while capturing.
 * Captures the primary UBO at the configured FPS rate.
 */
export function captureKeyframe(primaryUniforms) {
    if (!capturing) return;

    const now = performance.now();
    const elapsed = now - captureStartTime;

    if (elapsed - lastCaptureTime < captureFrameInterval) return;
    if (keyframeBuffer.length >= MAX_KEYFRAMES) {
        stopCapture();
        return;
    }

    lastCaptureTime = elapsed;

    // Copy the 64 floats (256 bytes) of primary UBO
    const copy = new Float32Array(64);
    copy.set(primaryUniforms);
    keyframeBuffer.push(copy);
}

// ---------------------------------------------------------------------------
// Snapshot Request
// ---------------------------------------------------------------------------

export async function requestSnapshot(quality = 'standard', format = 'png') {
    if (!lastPrimaryUniforms || !lastFractalType) {
        console.warn('hq-render: no uniform state captured yet');
        return null;
    }

    // Build interleaved light UBO for server
    const lightUBO = buildLightUBO(lastLightPosData, lastLightColorData);

    const body = {
        fractal_type: lastFractalType,
        uniforms: arrayBufferToBase64(lastPrimaryUniforms.buffer),
        lights: arrayBufferToBase64(lightUBO.buffer),
        features: arrayBufferToBase64(lastFeatureData.buffer),
        width: window.innerWidth,
        height: window.innerHeight,
        quality,
        format,
    };

    try {
        const resp = await fetch('/api/render/snapshot', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        const data = await resp.json();
        if (!resp.ok) {
            console.error('hq-render: snapshot submit failed:', data.error);
            return null;
        }
        console.log('hq-render: snapshot job submitted:', data.job_id);
        return data;
    } catch (e) {
        console.error('hq-render: snapshot request failed:', e.message);
        return null;
    }
}

// ---------------------------------------------------------------------------
// Video Submit
// ---------------------------------------------------------------------------

export async function submitVideoJob(quality = 'standard', fps = 30) {
    if (keyframeBuffer.length < 2) {
        console.warn('hq-render: not enough keyframes for video');
        return null;
    }
    if (!lastFractalType) {
        console.warn('hq-render: no fractal type captured');
        return null;
    }

    // Wait for audio recording blob to be ready
    if (audioReadyPromise) {
        await audioReadyPromise;
        audioReadyPromise = null;
    }

    // Concatenate all keyframes into a single buffer (256B per keyframe)
    const totalBytes = keyframeBuffer.length * PRIMARY_UBO_SIZE;
    const combined = new Uint8Array(totalBytes);
    for (let i = 0; i < keyframeBuffer.length; i++) {
        combined.set(new Uint8Array(keyframeBuffer[i].buffer), i * PRIMARY_UBO_SIZE);
    }

    // Build interleaved light UBO for server
    const lightUBO = buildLightUBO(lastLightPosData, lastLightColorData);

    const body = {
        fractal_type: lastFractalType,
        keyframes: arrayBufferToBase64(combined.buffer),
        keyframe_count: keyframeBuffer.length,
        lights: arrayBufferToBase64(lightUBO.buffer),
        features: arrayBufferToBase64(lastFeatureData.buffer),
        width: window.innerWidth,
        height: window.innerHeight,
        quality,
        fps,
    };

    // Include audio if available
    if (audioBlob && audioBlob.size > 0) {
        const ab = await audioBlob.arrayBuffer();
        body.audio = arrayBufferToBase64(ab);
        console.log(`hq-render: including audio track (${(audioBlob.size / 1024).toFixed(1)} KB)`);
    }

    try {
        const resp = await fetch('/api/render/video', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        const data = await resp.json();
        if (!resp.ok) {
            console.error('hq-render: video submit failed:', data.error);
            return null;
        }
        console.log('hq-render: video job submitted:', data.job_id, `(${keyframeBuffer.length} frames)`);
        return data;
    } catch (e) {
        console.error('hq-render: video request failed:', e.message);
        return null;
    }
}

// ---------------------------------------------------------------------------
// WebSocket Message Handler
// ---------------------------------------------------------------------------

/**
 * Handle render progress/complete/error messages from the server.
 * Called by remote-gpu.js onServerMessage routing.
 */
export function handleRenderMessage(msg) {
    if (msg.type === 'render_progress') {
        for (const cb of progressCallbacks) cb(msg);

        // Job complete — add to gallery
        if (msg.status === 'complete') {
            addToGallery(msg);
            for (const cb of completeCallbacks) cb(msg);
        }
    }
}

export function onProgress(callback) {
    progressCallbacks.push(callback);
    return () => {
        const idx = progressCallbacks.indexOf(callback);
        if (idx >= 0) progressCallbacks.splice(idx, 1);
    };
}

export function onComplete(callback) {
    completeCallbacks.push(callback);
    return () => {
        const idx = completeCallbacks.indexOf(callback);
        if (idx >= 0) completeCallbacks.splice(idx, 1);
    };
}

// ---------------------------------------------------------------------------
// Gallery
// ---------------------------------------------------------------------------

export function getGallery() { return completedRenders; }

function addToGallery(jobData) {
    completedRenders.unshift({
        job_id: jobData.job_id,
        status: jobData.status,
        timestamp: Date.now(),
    });
    // Keep last 20
    if (completedRenders.length > 20) completedRenders.length = 20;
    saveGalleryToStorage();
}

export async function refreshGallery() {
    try {
        const resp = await fetch('/api/render/jobs');
        if (resp.ok) {
            const jobs = await resp.json();
            // Merge completed jobs into gallery
            for (const job of jobs) {
                if (job.status === 'complete' && !completedRenders.find(r => r.job_id === job.job_id)) {
                    completedRenders.push({
                        job_id: job.job_id,
                        status: job.status,
                        timestamp: job.completed_at ? job.completed_at * 1000 : Date.now(),
                    });
                }
            }
            completedRenders.sort((a, b) => b.timestamp - a.timestamp);
            if (completedRenders.length > 20) completedRenders.length = 20;
            saveGalleryToStorage();
        }
    } catch (e) {
        console.warn('hq-render: gallery refresh failed:', e.message);
    }
}

export async function deleteRender(jobId) {
    try {
        await fetch(`/api/render/${jobId}`, { method: 'DELETE' });
        completedRenders = completedRenders.filter(r => r.job_id !== jobId);
        saveGalleryToStorage();
    } catch (e) {
        console.warn('hq-render: delete failed:', e.message);
    }
}

function loadGalleryFromStorage() {
    try {
        const stored = localStorage.getItem(GALLERY_STORAGE_KEY);
        if (stored) completedRenders = JSON.parse(stored);
    } catch (e) { /* ignore */ }
}

function saveGalleryToStorage() {
    try {
        localStorage.setItem(GALLERY_STORAGE_KEY, JSON.stringify(completedRenders));
    } catch (e) { /* ignore */ }
}

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

function arrayBufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let binary = '';
    for (let i = 0; i < bytes.byteLength; i++) {
        binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
}
