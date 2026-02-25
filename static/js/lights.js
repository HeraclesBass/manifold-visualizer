/**
 * lights.js — 8 audio-reactive point lights for v7.0 multi-light system.
 *
 * Each light has: position, intensity, color, phase, orbit behavior, audio band binding.
 * Lights orbit the fractal at different speeds/radii and pulse with their bound audio band.
 * engine.js calls update() each frame and reads the packed Float32Arrays for GPU upload.
 *
 * API:
 *   init()                          — initialize, set default positions
 *   setModules(modules)             — receive audioModule reference
 *   setBuffers(positions, colors)   — receive shared Float32Arrays from engine.js
 *   enable(on)                      — toggle system on/off
 *   isEnabled()                     — query enabled state
 *   update(dt, elapsed)             — called every frame from animate()
 *   setLightParam(index, key, val)  — set individual light param
 *   getLightParam(index, key)       — get individual light param
 *   getLightCount()                 — always 8
 *   getLightName(index)             — display name
 *   getLightBand(index)             — audio band string
 *   getState()                      — snapshot for presets
 *   setState(state)                 — restore from preset snapshot
 */

// ---------------------------------------------------------------------------
// Default light definitions
// ---------------------------------------------------------------------------

const LIGHT_DEFAULTS = [
    {
        name: 'Core Pulse',
        band: 'subBass',
        color: [0.4, 0.1, 0.8],    // deep purple
        orbitRadius: 0.5,
        orbitSpeed: 0.0,
        baseIntensity: 1.2,
        attenuation: 1.0,
        phaseOffset: 0.0,
    },
    {
        name: 'Treble Orbit',
        band: 'treble',
        color: [1.0, 1.0, 1.0],    // white
        orbitRadius: 3.5,
        orbitSpeed: 1.2,
        baseIntensity: 1.5,
        attenuation: 0.8,
        phaseOffset: Math.PI * 0.25,
    },
    {
        name: 'Bass Sweep',
        band: 'bass',
        color: [1.0, 0.4, 0.1],    // red-orange
        orbitRadius: 4.0,
        orbitSpeed: 0.3,
        baseIntensity: 1.0,
        attenuation: 1.5,
        phaseOffset: Math.PI * 0.5,
    },
    {
        name: 'Vocal Beam',
        band: 'mid',
        color: [0.0, 0.8, 1.0],    // cyan
        orbitRadius: 2.5,
        orbitSpeed: 0.5,
        baseIntensity: 0.8,
        attenuation: 1.0,
        phaseOffset: Math.PI * 0.75,
    },
    {
        name: 'Warm Fill',
        band: 'lowMid',
        color: [1.0, 0.7, 0.2],    // amber
        orbitRadius: 5.0,
        orbitSpeed: 0.15,
        baseIntensity: 0.5,
        attenuation: 0.6,
        phaseOffset: Math.PI * 1.0,
    },
    {
        name: 'Rim Accent',
        band: 'upperMid',
        color: [0.2, 0.9, 0.3],    // green
        orbitRadius: 3.0,
        orbitSpeed: -0.7,
        baseIntensity: 0.6,
        attenuation: 1.0,
        phaseOffset: Math.PI * 1.25,
    },
    {
        name: 'Glint',
        band: 'presence',
        color: [1.0, 0.85, 0.3],   // gold
        orbitRadius: 2.0,
        orbitSpeed: 0.9,
        baseIntensity: 0.7,
        attenuation: 0.9,
        phaseOffset: Math.PI * 1.5,
    },
    {
        name: 'Beat Strobe',
        band: 'beat',
        color: [1.0, 0.0, 1.0],    // magenta
        orbitRadius: 1.5,
        orbitSpeed: 0.0,
        baseIntensity: 0.0,         // zero base — fires only on beat transients
        attenuation: 1.2,
        phaseOffset: Math.PI * 1.75,
    },
];

// ---------------------------------------------------------------------------
// Runtime light state
// ---------------------------------------------------------------------------

const lights = LIGHT_DEFAULTS.map((def, i) => ({
    // Static identity
    name: def.name,
    band: def.band,
    index: i,

    // Mutable parameters (editable via setLightParam / setState)
    color: [...def.color],
    orbitRadius: def.orbitRadius,
    orbitSpeed: def.orbitSpeed,
    baseIntensity: def.baseIntensity,
    attenuation: def.attenuation,
    enabled: true,

    // Runtime state (updated each frame)
    intensity: def.baseIntensity,
    position: [0.0, 0.0, 0.0],
    phase: def.phaseOffset !== undefined ? def.phaseOffset : (i * Math.PI / 4),
    audioMult: 1.0,
}));

// ---------------------------------------------------------------------------
// Module references
// ---------------------------------------------------------------------------

let audioModule = null;
let enabled = false;

// Shared Float32Arrays provided by engine.js
let positionsArray = null;  // Float32Array(32): 8 lights × 4 floats (xyz + intensity)
let colorsArray = null;     // Float32Array(32): 8 lights × 4 floats (rgb + phase)

// ---------------------------------------------------------------------------
// Public API — lifecycle
// ---------------------------------------------------------------------------

/**
 * Initialize the lights module. Computes default positions at t=0.
 */
export function init() {
    updatePositions(0);
    packLightData();
}

/**
 * Receive cross-module references from engine.registerModules().
 * @param {Object} modules — { audio, reactivity, lfo, ... }
 */
export function setModules(modules) {
    if (modules.audio) audioModule = modules.audio;
}

/**
 * Receive shared Float32Arrays from engine.js so GPU upload reads them directly.
 * @param {Float32Array} positions — Float32Array(32), xyz+intensity per light
 * @param {Float32Array} colors    — Float32Array(32), rgb+phase per light
 */
export function setBuffers(positions, colors) {
    positionsArray = positions;
    colorsArray = colors;
}

/**
 * Enable or disable the multi-light system.
 * When disabled, update() is a no-op and packed arrays contain zeros.
 * @param {boolean} on
 */
export function enable(on) {
    enabled = !!on;
    if (!enabled) {
        _zeroBuffers();
    }
}

/** @returns {boolean} */
export function isEnabled() {
    return enabled;
}

// ---------------------------------------------------------------------------
// Public API — per-frame update
// ---------------------------------------------------------------------------

/**
 * Called every frame from engine.js animate() before GPU uniform upload.
 * @param {number} dt      — frame delta time in seconds
 * @param {number} elapsed — total elapsed time in seconds
 */
export function update(dt, elapsed) {
    if (!enabled) return;

    updatePositions(elapsed);
    updateAudioBindings();
    packLightData();
}

// ---------------------------------------------------------------------------
// Orbital motion
// ---------------------------------------------------------------------------

/**
 * Compute XYZ positions for all lights based on elapsed time.
 * Stationary lights (orbitRadius < 0.01) stay at the origin.
 * Orbiting lights trace a circular path in XZ with gentle Y sinusoidal variation.
 * @param {number} elapsed — seconds since start
 */
function updatePositions(elapsed) {
    for (const light of lights) {
        if (!light.enabled) continue;

        if (light.orbitRadius < 0.01) {
            // Stationary — sits at fractal core
            light.position[0] = 0.0;
            light.position[1] = 0.0;
            light.position[2] = 0.0;
            continue;
        }

        // Circular orbit in XZ plane; Y oscillates slowly (0.3× angle, 0.3× radius)
        const angle = elapsed * light.orbitSpeed + light.phase;
        light.position[0] = Math.cos(angle) * light.orbitRadius;
        light.position[1] = Math.sin(angle * 0.3) * light.orbitRadius * 0.3;
        light.position[2] = Math.sin(angle) * light.orbitRadius;
    }
}

// ---------------------------------------------------------------------------
// Audio-reactive intensities
// ---------------------------------------------------------------------------

/**
 * Band getter map — each key maps to a function that reads the corresponding
 * audio band value (0–1) from the audio module, with safe fallbacks via
 * optional chaining so partial implementations never throw.
 */
function buildBandGetters() {
    if (!audioModule) return {};
    return {
        subBass:  () => audioModule.getSubBass?.()   ?? 0,
        bass:     () => audioModule.getBass?.()      ?? 0,
        lowMid:   () => audioModule.getLowMid?.()    ?? 0,
        mid:      () => audioModule.getMid?.()       ?? 0,
        upperMid: () => audioModule.getUpperMid?.()  ?? 0,
        presence: () => audioModule.getPresence?.()  ?? 0,
        treble:   () => audioModule.getTreble?.()    ?? 0,
        beat:     () => audioModule.getBeat?.()      ?? 0,
    };
}

/**
 * Update each light's current intensity from its bound audio band.
 * Beat Strobe (index 7): binary strobe — zero or 2.0 based on beat threshold.
 * All others: base intensity + audio-scaled additive boost (up to 2.5× base).
 */
function updateAudioBindings() {
    if (!audioModule) return;

    // isActive is optional — some audio module stubs may not export it
    if (typeof audioModule.isActive === 'function' && !audioModule.isActive()) {
        // Audio not active; revert each light to its base intensity
        for (const light of lights) {
            light.intensity = light.baseIntensity;
        }
        return;
    }

    const bandGetters = buildBandGetters();

    for (const light of lights) {
        if (!light.enabled) continue;
        if (!light.band) {
            light.intensity = light.baseIntensity;
            continue;
        }

        const getter = bandGetters[light.band];
        if (!getter) {
            light.intensity = light.baseIntensity;
            continue;
        }

        const audioLevel = getter();  // 0–1 smoothed band value

        if (light.band === 'beat') {
            // Beat Strobe: binary — fires at full intensity on transients
            light.intensity = audioLevel > 0.5 ? 2.0 : 0.0;
        } else {
            // Continuous bands: base + additive boost proportional to audio level
            // At audioLevel=1.0 the boost adds 1.5× the base on top of the base.
            light.intensity = light.baseIntensity + audioLevel * light.baseIntensity * 1.5;
        }
    }
}

// ---------------------------------------------------------------------------
// Buffer packing
// ---------------------------------------------------------------------------

/**
 * Pack all light data into the shared Float32Arrays that engine.js reads
 * for GPU texture upload.
 *
 * positionsArray layout per light (stride 4):
 *   [i*4+0] = position.x
 *   [i*4+1] = position.y
 *   [i*4+2] = position.z
 *   [i*4+3] = intensity   (0 when disabled)
 *
 * colorsArray layout per light (stride 4):
 *   [i*4+0] = color.r
 *   [i*4+1] = color.g
 *   [i*4+2] = color.b
 *   [i*4+3] = phase        (always written; useful for shader-side effects)
 */
function packLightData() {
    if (!positionsArray || !colorsArray) return;

    for (let i = 0; i < 8; i++) {
        const light = lights[i];
        const offset = i * 4;

        if (light.enabled) {
            positionsArray[offset]     = light.position[0];
            positionsArray[offset + 1] = light.position[1];
            positionsArray[offset + 2] = light.position[2];
            positionsArray[offset + 3] = light.intensity;

            colorsArray[offset]     = light.color[0];
            colorsArray[offset + 1] = light.color[1];
            colorsArray[offset + 2] = light.color[2];
            colorsArray[offset + 3] = light.phase;
        } else {
            // Disabled lights contribute zero — shader skips them
            positionsArray[offset]     = 0;
            positionsArray[offset + 1] = 0;
            positionsArray[offset + 2] = 0;
            positionsArray[offset + 3] = 0;

            colorsArray[offset]     = 0;
            colorsArray[offset + 1] = 0;
            colorsArray[offset + 2] = 0;
            colorsArray[offset + 3] = light.phase;  // phase preserved even when off
        }
    }
}

/**
 * Zero out both shared buffers (called when system is disabled).
 */
function _zeroBuffers() {
    if (positionsArray) positionsArray.fill(0);
    if (colorsArray) colorsArray.fill(0);
}

// ---------------------------------------------------------------------------
// Parameter setters / getters (for reactivity engine and UI)
// ---------------------------------------------------------------------------

/**
 * Set a named parameter on a specific light.
 * @param {number} index  — 0–7
 * @param {string} key    — 'intensity' | 'color_r' | 'color_g' | 'color_b' |
 *                          'orbitRadius' | 'orbitSpeed' | 'enabled'
 * @param {number} value
 */
export function setLightParam(index, key, value) {
    if (index < 0 || index >= 8) return;
    const light = lights[index];
    switch (key) {
        case 'intensity':    light.baseIntensity = value; break;
        case 'color_r':      light.color[0] = value; break;
        case 'color_g':      light.color[1] = value; break;
        case 'color_b':      light.color[2] = value; break;
        case 'orbitRadius':  light.orbitRadius = value; break;
        case 'orbitSpeed':   light.orbitSpeed = value; break;
        case 'enabled':      light.enabled = !!value; break;
        default:             break;
    }
}

/**
 * Get a named parameter from a specific light.
 * @param {number} index
 * @param {string} key
 * @returns {number}
 */
export function getLightParam(index, key) {
    if (index < 0 || index >= 8) return 0;
    const light = lights[index];
    switch (key) {
        case 'intensity':    return light.baseIntensity;
        case 'color_r':      return light.color[0];
        case 'color_g':      return light.color[1];
        case 'color_b':      return light.color[2];
        case 'orbitRadius':  return light.orbitRadius;
        case 'orbitSpeed':   return light.orbitSpeed;
        case 'enabled':      return light.enabled ? 1 : 0;
        default:             return 0;
    }
}

// ---------------------------------------------------------------------------
// Light metadata accessors
// ---------------------------------------------------------------------------

/** @returns {number} always 8 */
export function getLightCount() { return 8; }

/**
 * @param {number} index
 * @returns {string} human-readable display name
 */
export function getLightName(index) {
    return lights[index]?.name ?? '';
}

/**
 * @param {number} index
 * @returns {string} audio band key (e.g. 'bass', 'beat', 'treble')
 */
export function getLightBand(index) {
    return lights[index]?.band ?? '';
}

// ---------------------------------------------------------------------------
// Preset state — getState / setState
// ---------------------------------------------------------------------------

/**
 * Capture current light system state for preset storage.
 * Stored in the presets.js snapshot under key 'lights'.
 * @returns {Object}
 */
export function getState() {
    return {
        enabled,
        lights: lights.map(l => ({
            baseIntensity: l.baseIntensity,
            color: [...l.color],
            orbitRadius: l.orbitRadius,
            orbitSpeed: l.orbitSpeed,
            enabled: l.enabled,
        })),
    };
}

/**
 * Restore light system state from a preset snapshot.
 * Partial snapshots are safe — missing keys are silently ignored.
 * @param {Object} state
 */
export function setState(state) {
    if (!state) return;

    if (state.enabled !== undefined) {
        enabled = !!state.enabled;
    }

    if (state.lights && Array.isArray(state.lights)) {
        state.lights.forEach((s, i) => {
            if (i >= 8) return;
            const l = lights[i];
            if (s.baseIntensity !== undefined) l.baseIntensity = s.baseIntensity;
            if (s.color && Array.isArray(s.color)) l.color = [...s.color];
            if (s.orbitRadius !== undefined) l.orbitRadius = s.orbitRadius;
            if (s.orbitSpeed !== undefined) l.orbitSpeed = s.orbitSpeed;
            if (s.enabled !== undefined) l.enabled = !!s.enabled;
        });
    }
}
