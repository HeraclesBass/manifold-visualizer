/**
 * remote-gpu.js — WebSocket client for remote GPU rendering on Lambda Labs instances.
 *
 * Manages connection lifecycle, binary frame protocol, and texture delivery.
 * Browser sends packed uniforms (560B) per frame, receives WebP-compressed
 * fractal frames (~50KB) rendered by wgpu-py on A100/H100/GH200.
 *
 * Post-processing stays local; only raymarching moves to remote GPU.
 */
import * as THREE from 'three';

// ---------------------------------------------------------------------------
// Task 0.1: Protocol Constants
// ---------------------------------------------------------------------------

export const PROTOCOL_VERSION = 1; // u16, incremented on breaking wire format changes
export const CLIENT_VERSION = '9.0.0';

// Frame header layout (browser -> server): 560 bytes total
export const HEADER_SIZE = 8;           // version(2) + frame_id(4) + fractal_type(1) + flags(1)
export const PRIMARY_UBO_SIZE = 256;    // packUniforms output, slots 0-63
export const LIGHT_UBO_SIZE = 256;      // 8 lights x 8 floats
export const FEATURE_UBO_SIZE = 32;     // 8 floats: projection/stereo/PT/legacy
export const RESOLUTION_SIZE = 4;       // width(u16) + height(u16)
export const PADDING_SIZE = 4;          // pad to 16-byte alignment
export const FRAME_MSG_SIZE = HEADER_SIZE + PRIMARY_UBO_SIZE + LIGHT_UBO_SIZE + FEATURE_UBO_SIZE + RESOLUTION_SIZE + PADDING_SIZE; // 560

// Server -> browser response header: 12 bytes
export const RESP_HEADER_SIZE = 12;     // frame_id(4) + width(2) + height(2) + format(1) + gpu_time_us(3)

// Fractal type enum (matches GPU_FRACTALS order in engine.js)
export const FRACTAL_TYPES = {
    mandelbulb: 0, julia3d: 1, mandelbox: 2, sierpinski: 3,
    kalibox: 4, pseudokleinian: 5, amazingsurf: 6, mengermbox: 7,
    bristorbrot: 8, amazingbox: 9, quatmandelbrot: 10,
};

// Frame format enum (server response)
export const FRAME_FORMAT = { WEBP: 0, PNG: 1, RAW_RGBA16F: 2 };

// Flag bits (browser -> server)
export const FLAG_PT_MODE = 0x01;       // bit 0: path tracing enabled
export const FLAG_RAW_RGBA16F = 0x02;   // bit 1: request raw RGBA16F output
// bits 2-7: reserved

// ---------------------------------------------------------------------------
// Task 0.2: WebSocket Connection State Machine
// ---------------------------------------------------------------------------

const STATE = {
    DISCONNECTED: 'disconnected',
    CONNECTING: 'connecting',
    HANDSHAKE: 'handshake',
    CONNECTED: 'connected',
    ERROR: 'error',
};

let ws = null;
let state = STATE.DISCONNECTED;
let serverInfo = null;
let reconnectTimer = null;
let reconnectAttempt = 0;
let keepaliveTimer = null;
let autoReconnect = true;

// Callbacks
const stateChangeCallbacks = [];
const frameCallbacks = [];
const serverMessageCallbacks = [];

function setState(newState) {
    if (state === newState) return;
    const prev = state;
    state = newState;
    console.log(`remote-gpu: ${prev} -> ${newState}`);
    for (const cb of stateChangeCallbacks) cb(newState, prev);
}

/**
 * Build same-origin WebSocket URL for /ws endpoint.
 */
function getWsUrl() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${location.host}/ws`;
}

/**
 * Auto-connect to the GPU server on page load.
 * Called by engine.registerModules() after wiring callbacks.
 */
export function autoConnect() {
    if (state !== STATE.DISCONNECTED) return;
    connect();
}

export function connect() {
    if (state === STATE.CONNECTED || state === STATE.CONNECTING || state === STATE.HANDSHAKE) {
        disconnect();
    }

    const url = getWsUrl();
    autoReconnect = true;
    reconnectAttempt = 0;
    clearTimeout(reconnectTimer);
    setState(STATE.CONNECTING);

    try {
        ws = new WebSocket(url);
        ws.binaryType = 'arraybuffer';
    } catch (e) {
        console.error('remote-gpu: WebSocket creation failed:', e.message);
        setState(STATE.ERROR);
        scheduleReconnect();
        return;
    }

    ws.onopen = () => {
        setState(STATE.HANDSHAKE);
        reconnectAttempt = 0;
        // Server sends handshake JSON as first text frame
    };

    ws.onmessage = (evt) => {
        if (state === STATE.HANDSHAKE && typeof evt.data === 'string') {
            handleHandshake(evt.data);
        } else if (state === STATE.CONNECTED && evt.data instanceof ArrayBuffer) {
            handleFrame(evt.data);
        } else if (state === STATE.CONNECTED && typeof evt.data === 'string') {
            // Route text messages (JSON) to registered listeners
            if (evt.data === 'pong') return; // keepalive response
            try {
                const msg = JSON.parse(evt.data);
                for (const cb of serverMessageCallbacks) cb(msg);
            } catch (e) {
                // Not JSON — ignore
            }
        }
    };

    ws.onclose = (evt) => {
        stopKeepalive();
        const wasConnected = state === STATE.CONNECTED;
        setState(STATE.DISCONNECTED);
        if (wasConnected && autoReconnect) scheduleReconnect();
    };

    ws.onerror = (evt) => {
        console.warn('remote-gpu: WebSocket error');
        // onclose will fire after onerror
    };
}

export function disconnect() {
    autoReconnect = false;
    clearTimeout(reconnectTimer);
    stopKeepalive();
    if (ws) {
        ws.onclose = null; // prevent reconnect
        ws.close(1000, 'Client disconnect');
        ws = null;
    }
    serverInfo = null;
    setState(STATE.DISCONNECTED);
}

function scheduleReconnect() {
    if (!autoReconnect) return;
    const delay = Math.min(30000, 1000 * Math.pow(2, reconnectAttempt));
    reconnectAttempt++;
    console.log(`remote-gpu: reconnecting in ${(delay / 1000).toFixed(1)}s (attempt ${reconnectAttempt})`);
    reconnectTimer = setTimeout(() => connect(), delay);
}

function startKeepalive() {
    stopKeepalive();
    keepaliveTimer = setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send('ping');
        }
    }, 5000);
}

function stopKeepalive() {
    if (keepaliveTimer) {
        clearInterval(keepaliveTimer);
        keepaliveTimer = null;
    }
}

function handleHandshake(data) {
    try {
        const info = JSON.parse(data);
        if (info.type !== 'handshake') {
            console.warn('remote-gpu: unexpected handshake message type:', info.type);
            return;
        }

        // Version validation
        const serverMajor = parseInt(info.version?.split('.')[0] || '0');
        const clientMajor = parseInt(CLIENT_VERSION.split('.')[0]);
        if (serverMajor !== clientMajor) {
            console.error(`remote-gpu: major version mismatch — client ${CLIENT_VERSION}, server ${info.version}`);
            disconnect();
            setState(STATE.ERROR);
            return;
        }

        const serverMinor = parseInt(info.version?.split('.')[1] || '0');
        const clientMinor = parseInt(CLIENT_VERSION.split('.')[1]);
        if (serverMinor !== clientMinor) {
            console.warn(`remote-gpu: minor version mismatch — client ${CLIENT_VERSION}, server ${info.version}`);
        }

        if (info.shaders !== 11) {
            console.warn(`remote-gpu: server has ${info.shaders} shaders (expected 11) — some fractals may not render`);
        }

        serverInfo = {
            version: info.version,
            gpu: info.gpu || 'unknown',
            vramGB: info.vram_gb || 0,
            driver: info.driver || 'unknown',
            shaderCount: info.shaders || 0,
            maxResolution: info.max_resolution || [3840, 2160],
            supportedFormats: info.supported_formats || ['webp'],
            capabilities: info.capabilities || ['realtime'],
        };

        // Send confirmation
        ws.send(JSON.stringify({ type: 'ready', version: CLIENT_VERSION }));
        startKeepalive();
        setState(STATE.CONNECTED);
        console.log(`remote-gpu: connected to ${serverInfo.gpu} (${serverInfo.vramGB}GB VRAM, v${serverInfo.version})`);
    } catch (e) {
        console.error('remote-gpu: handshake parse error:', e.message);
        disconnect();
        setState(STATE.ERROR);
    }
}

// ---------------------------------------------------------------------------
// Task 0.3: Uniform Serializer
// ---------------------------------------------------------------------------

let frameIdCounter = 0;

/**
 * Pack a complete frame message for the server.
 * @param {string} fractalType - e.g. 'mandelbulb'
 * @param {Float32Array} primaryUniforms - 64 floats (256 bytes) from packUniforms()
 * @param {Float32Array} lightData - 64 floats (256 bytes) from lightPositionsData
 * @param {Float32Array} featureData - 8 floats (32 bytes) from featureUniforms
 * @param {number} width - render width
 * @param {number} height - render height
 * @param {number} flags - bit field (FLAG_PT_MODE, FLAG_RAW_RGBA16F)
 * @returns {ArrayBuffer} 560-byte message
 */
export function packFrameMessage(fractalType, primaryUniforms, lightData, featureData, width, height, flags = 0) {
    const buf = new ArrayBuffer(FRAME_MSG_SIZE);
    const view = new DataView(buf);

    // Header (8 bytes)
    const frameId = ++frameIdCounter;
    view.setUint16(0, PROTOCOL_VERSION, true);      // protocol version
    view.setUint32(2, frameId, true);                // frame ID
    view.setUint8(6, FRACTAL_TYPES[fractalType] ?? 0); // fractal type
    view.setUint8(7, flags);                         // flags

    // Primary UBO (256 bytes at offset 8)
    new Float32Array(buf, HEADER_SIZE, 64).set(primaryUniforms);

    // Light UBO (256 bytes at offset 264)
    new Float32Array(buf, HEADER_SIZE + PRIMARY_UBO_SIZE, 64).set(lightData);

    // Feature UBO (32 bytes at offset 520)
    new Float32Array(buf, HEADER_SIZE + PRIMARY_UBO_SIZE + LIGHT_UBO_SIZE, 8).set(featureData);

    // Resolution (4 bytes at offset 552)
    view.setUint16(552, width, true);
    view.setUint16(554, height, true);

    // Padding (4 bytes at offset 556) — zeroed by ArrayBuffer constructor

    // Record send time for RTT measurement
    frameSendTimes.set(frameId, performance.now());

    return buf;
}

// ---------------------------------------------------------------------------
// Task 0.4: Frame Decoder + Double Buffer
// ---------------------------------------------------------------------------

let displayTexture = null;   // currently displayed (N-1)
let decodeTexture = null;    // being decoded into (N)
let lastFrameId = 0;
let lastGPUTimeUs = 0;
let frameStallTimer = null;

// Frame throttle: only allow sending when not waiting for a response
let _awaitingFrame = false;
let _throttleTimer = null;

function handleFrame(data) {
    if (data.byteLength < RESP_HEADER_SIZE) return;

    // Ungate throttle — allow next frame to be sent
    _awaitingFrame = false;
    if (_throttleTimer) { clearTimeout(_throttleTimer); _throttleTimer = null; }

    const view = new DataView(data);

    // Parse 12-byte response header
    const frameId = view.getUint32(0, true);
    const width = view.getUint16(4, true);
    const height = view.getUint16(6, true);
    const format = view.getUint8(8);
    // gpu_time_us: 3 bytes (u24) at offset 9
    const gpuTimeUs = view.getUint8(9) | (view.getUint8(10) << 8) | (view.getUint8(11) << 16);
    lastGPUTimeUs = gpuTimeUs;

    // RTT measurement
    recordRTT(frameId);

    // Reset stall timer — frame arrived
    resetStallTimer();

    const frameData = data.slice(RESP_HEADER_SIZE);

    if (format === FRAME_FORMAT.RAW_RGBA16F) {
        // Raw RGBA16F: direct to DataTexture
        decodeRawFrame(frameData, width, height);
    } else {
        // WebP/PNG: decode via Blob -> ImageBitmap -> CanvasTexture
        decodeCompressedFrame(frameData, format, width, height);
    }
}

function decodeRawFrame(data, width, height) {
    const pixels = new Uint16Array(data);
    if (!decodeTexture || decodeTexture.image.width !== width || decodeTexture.image.height !== height) {
        if (decodeTexture) decodeTexture.dispose();
        decodeTexture = new THREE.DataTexture(
            pixels, width, height,
            THREE.RGBAFormat, THREE.HalfFloatType
        );
        decodeTexture.minFilter = THREE.LinearFilter;
        decodeTexture.magFilter = THREE.LinearFilter;
    } else {
        decodeTexture.image.data.set(pixels);
    }
    decodeTexture.needsUpdate = true;
    swapBuffers();
}

async function decodeCompressedFrame(data, format, width, height) {
    try {
        const mimeType = format === FRAME_FORMAT.PNG ? 'image/png' : 'image/webp';
        const blob = new Blob([data], { type: mimeType });
        const bitmap = await createImageBitmap(blob);

        if (!decodeTexture || decodeTexture._isCanvasTexture) {
            // Create or recreate as CanvasTexture
            if (decodeTexture) decodeTexture.dispose();
            const canvas = document.createElement('canvas');
            canvas.width = width;
            canvas.height = height;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(bitmap, 0, 0);
            decodeTexture = new THREE.CanvasTexture(canvas);
            decodeTexture._isCanvasTexture = true;
        } else {
            // Reuse existing canvas
            const canvas = decodeTexture.image;
            if (canvas.width !== width || canvas.height !== height) {
                canvas.width = width;
                canvas.height = height;
            }
            const ctx = canvas.getContext('2d');
            ctx.drawImage(bitmap, 0, 0);
        }
        decodeTexture.minFilter = THREE.LinearFilter;
        decodeTexture.magFilter = THREE.LinearFilter;
        decodeTexture.needsUpdate = true;
        bitmap.close();

        swapBuffers();
    } catch (e) {
        console.warn('remote-gpu: frame decode failed:', e.message);
    }
}

function swapBuffers() {
    // Double buffer swap: decoded frame becomes the display texture
    const tmp = displayTexture;
    displayTexture = decodeTexture;
    decodeTexture = tmp;

    // Notify frame listeners
    for (const cb of frameCallbacks) cb(displayTexture);
}

function resetStallTimer() {
    // v10.0: stall timer disabled — no real-time frame streaming.
    // Connection kept alive via keepalive pings for HQ render progress.
}

// ---------------------------------------------------------------------------
// Task 0.5: Latency Tracker + Module Exports
// ---------------------------------------------------------------------------

const RTT_WINDOW = 30;
const frameSendTimes = new Map();
const rttHistory = [];
let avgRTT = 0;

function recordRTT(frameId) {
    const sendTime = frameSendTimes.get(frameId);
    if (sendTime !== undefined) {
        const rtt = performance.now() - sendTime;
        rttHistory.push(rtt);
        if (rttHistory.length > RTT_WINDOW) rttHistory.shift();
        avgRTT = rttHistory.reduce((a, b) => a + b, 0) / rttHistory.length;
        frameSendTimes.delete(frameId);
    }
    // Prune old entries (shouldn't accumulate, but safety net)
    if (frameSendTimes.size > 100) {
        const cutoff = frameIdCounter - 100;
        for (const [id] of frameSendTimes) {
            if (id < cutoff) frameSendTimes.delete(id);
        }
    }
}

// --- Public API ---

export function isConnected() { return state === STATE.CONNECTED; }
export function getState() { return state; }
export function getLatency() { return avgRTT; }
export function getServerInfo() { return serverInfo; }
export function getReceivedTexture() { return displayTexture; }
export function getLastGPUTimeUs() { return lastGPUTimeUs; }
export function getFrameId() { return frameIdCounter; }

/**
 * Send a frame of uniforms to the remote GPU.
 * Returns true if sent, false if not connected.
 */
export function sendFrame(fractalType, primaryUniforms, lightData, featureData, width, height, flags = 0) {
    if (state !== STATE.CONNECTED || !ws || ws.readyState !== WebSocket.OPEN) return false;
    // Throttle: wait for previous frame response before sending next
    if (_awaitingFrame) return false;
    // Clamp resolution to u16 max and server-safe limits
    width = Math.min(Math.max(1, width | 0), 3840);
    height = Math.min(Math.max(1, height | 0), 2160);
    try {
        const msg = packFrameMessage(fractalType, primaryUniforms, lightData, featureData, width, height, flags);
        ws.send(msg);
        _awaitingFrame = true;
        // Safety: ungate after 3s even if no response (server may have skipped frame)
        _throttleTimer = setTimeout(() => { _awaitingFrame = false; _throttleTimer = null; }, 3000);
        return true;
    } catch (e) {
        console.warn('remote-gpu: sendFrame failed:', e.message);
        return false;
    }
}

export function onFrame(callback) {
    frameCallbacks.push(callback);
    return () => {
        const idx = frameCallbacks.indexOf(callback);
        if (idx >= 0) frameCallbacks.splice(idx, 1);
    };
}

export function onStateChange(callback) {
    stateChangeCallbacks.push(callback);
    return () => {
        const idx = stateChangeCallbacks.indexOf(callback);
        if (idx >= 0) stateChangeCallbacks.splice(idx, 1);
    };
}

/**
 * Register a callback for server JSON text messages (render progress, etc).
 */
export function onServerMessage(callback) {
    serverMessageCallbacks.push(callback);
    return () => {
        const idx = serverMessageCallbacks.indexOf(callback);
        if (idx >= 0) serverMessageCallbacks.splice(idx, 1);
    };
}

export function destroy() {
    disconnect();
    stateChangeCallbacks.length = 0;
    frameCallbacks.length = 0;
    if (displayTexture) { displayTexture.dispose(); displayTexture = null; }
    if (decodeTexture) { decodeTexture.dispose(); decodeTexture = null; }
}
