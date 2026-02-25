/**
 * projection.js — Camera projection modes for v7.0.
 *
 * Supports: perspective (default), equirectangular (360), fisheye (dome),
 * stereo left/right (VR). Shader functions generate the appropriate ray
 * direction for each mode.
 *
 * Projection mode constants are consumed by:
 *   - fractals.js  — GLSL uniform uProjectionMode
 *   - fractals-wgsl.js — WGSL FeatureUniforms.projectionMode
 *
 * engine.js reads getState() and pushes uniforms each frame.
 * presets.js uses getState() / setState() for save/restore.
 */

// ---------------------------------------------------------------------------
// Projection mode constants (match GLSL/WGSL uProjectionMode values)
// ---------------------------------------------------------------------------

export const PERSPECTIVE      = 0;
export const EQUIRECTANGULAR  = 1;
export const FISHEYE          = 2;
export const STEREO_LEFT      = 3;
export const STEREO_RIGHT     = 4;

export const MODE_NAMES = [
    'Perspective',
    'Equirectangular (360)',
    'Fisheye (Dome)',
    'Stereo Left',
    'Stereo Right',
];

// ---------------------------------------------------------------------------
// Module state
// ---------------------------------------------------------------------------

let currentMode   = PERSPECTIVE;
let eyeSeparation = 0.065;    // meters (typical IPD ~65mm)
let domeAngle     = Math.PI;  // full hemisphere (radians)

// ---------------------------------------------------------------------------
// Mode
// ---------------------------------------------------------------------------

export function setMode(mode) {
    currentMode = Math.max(0, Math.min(4, Math.round(mode)));
}

export function getMode() { return currentMode; }

export function getModeName() {
    return MODE_NAMES[currentMode] || 'Unknown';
}

// ---------------------------------------------------------------------------
// Stereo eye separation
// ---------------------------------------------------------------------------

export function setEyeSeparation(v) {
    eyeSeparation = Math.max(0, Math.min(0.2, v));
}

export function getEyeSeparation() { return eyeSeparation; }

// ---------------------------------------------------------------------------
// Fisheye dome angle
// ---------------------------------------------------------------------------

export function setDomeAngle(v) {
    domeAngle = Math.max(0.1, Math.min(Math.PI, v));
}

export function getDomeAngle() { return domeAngle; }

// ---------------------------------------------------------------------------
// Preset serialisation
// ---------------------------------------------------------------------------

export function getState() {
    return {
        mode: currentMode,
        eyeSeparation,
        domeAngle,
    };
}

export function setState(state) {
    if (state.mode          !== undefined) setMode(state.mode);
    if (state.eyeSeparation !== undefined) setEyeSeparation(state.eyeSeparation);
    if (state.domeAngle     !== undefined) setDomeAngle(state.domeAngle);
}

// ---------------------------------------------------------------------------
// Uniform helper — returns a plain object engine.js can push to uniforms.
// Call this once per frame (or on change) to get the current values.
// ---------------------------------------------------------------------------

export function getUniforms() {
    return {
        uProjectionMode: currentMode,
        uEyeSeparation:  eyeSeparation,
        uDomeAngle:      domeAngle,
    };
}

// ---------------------------------------------------------------------------
// WebXR scaffold (stub for future VR integration)
// Provides the standard requestSession / end flow so callers can feature-gate
// without knowing whether XR is fully wired yet.
// ---------------------------------------------------------------------------

let xrSession = null;

/**
 * Request an immersive-vr XR session.
 * Returns the session on success, null on failure (no WebXR, denied, etc.).
 */
export async function requestXRSession() {
    if (!navigator.xr) {
        console.warn('projection.js: WebXR not available in this browser');
        return null;
    }
    try {
        const supported = await navigator.xr.isSessionSupported('immersive-vr');
        if (!supported) {
            console.warn('projection.js: immersive-vr not supported on this device');
            return null;
        }
        xrSession = await navigator.xr.requestSession('immersive-vr');
        xrSession.addEventListener('end', () => { xrSession = null; });
        console.log('projection.js: XR session started');
        return xrSession;
    } catch (err) {
        console.warn('projection.js: XR session failed:', err.message);
        return null;
    }
}

/**
 * End the active XR session if one is running.
 */
export function endXRSession() {
    if (xrSession) {
        xrSession.end();
        xrSession = null;
    }
}

/**
 * Returns true while a WebXR session is active.
 */
export function isXRActive() { return xrSession !== null; }
