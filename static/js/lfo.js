/**
 * lfo.js -- Low-Frequency Oscillator system for slow visual evolution.
 *
 * Sits between reactivity (per-frame 60Hz) and journey (event-driven ~4Hz):
 *   - LFOs oscillate at 10s-5min periods, producing smooth base offsets
 *   - Audio-modulated period: beat energy speeds up / slows down oscillation
 *   - Output is additive offset applied to reactive targets via the engine
 *
 * Composition: final = journey_base + lfo_offset + reactive_output (clamped)
 */

let audioModule = null;
let reactivityModule = null;
let engineRef = null;

let lfos = [];
let enabled = false;

// Slow tick accumulator (process at ~10Hz for efficiency)
const TICK_INTERVAL = 0.1;
let tickAccum = 0;

// --- Waveform Generators ---
// All return values in [-1, 1]

function waveSine(phase) {
    return Math.sin(phase * Math.PI * 2);
}

function waveTriangle(phase) {
    const p = ((phase % 1) + 1) % 1;
    return p < 0.5 ? (p * 4 - 1) : (3 - p * 4);
}

function waveSaw(phase) {
    const p = ((phase % 1) + 1) % 1;
    return p * 2 - 1;
}

function waveSquare(phase) {
    const p = ((phase % 1) + 1) % 1;
    return p < 0.5 ? 1 : -1;
}

// Smooth random walk: Perlin-like drift using accumulated noise
const randomWalkState = new Map();

function waveRandomWalk(phase, id) {
    let state = randomWalkState.get(id);
    if (!state) {
        state = { value: 0, target: (Math.random() - 0.5) * 2, changeAt: 0 };
        randomWalkState.set(id, state);
    }
    // Generate new target every ~0.25 cycle
    if (phase - state.changeAt > 0.25) {
        state.target = (Math.random() - 0.5) * 2;
        state.changeAt = phase;
    }
    // Smooth drift toward target
    state.value += (state.target - state.value) * 0.02;
    return Math.max(-1, Math.min(1, state.value));
}

const WAVEFORMS = {
    sine: waveSine,
    triangle: waveTriangle,
    saw: waveSaw,
    square: waveSquare,
    randomWalk: waveRandomWalk,
};

// --- LFO Factory ---

function createLFO(config = {}) {
    return {
        target: config.target || 'bloom.strength',
        waveform: config.waveform || 'sine',
        period: config.period || 30,          // seconds per cycle
        amplitude: config.amplitude || 0.3,    // fraction of target range
        phase: config.phase || 0,              // initial phase offset [0-1]
        audioModPeriod: config.audioModPeriod ?? 0, // 0 = no audio mod, 0-1 = amount
        _elapsed: config._elapsed || 0,
        _id: Math.random().toString(36).slice(2, 8),
    };
}

// --- Per-target output accumulator ---
// Each tick, we sum all LFO contributions per target
let targetOffsets = {};

function computeOffsets() {
    targetOffsets = {};

    // Get audio energy for period modulation
    let audioEnergy = 0;
    if (audioModule && audioModule.isActive && audioModule.isActive()) {
        audioEnergy = audioModule.getEnergy?.() ?? 0;
    }

    for (const lfo of lfos) {
        // Audio-modulated period: higher energy = faster oscillation
        let effectivePeriod = lfo.period;
        if (lfo.audioModPeriod > 0 && audioEnergy > 0) {
            // Speed multiplier: 1x at zero energy, up to 3x at full energy
            const speedMul = 1 + audioEnergy * lfo.audioModPeriod * 2;
            effectivePeriod = lfo.period / speedMul;
        }

        // Advance phase
        const phaseIncrement = TICK_INTERVAL / Math.max(effectivePeriod, 0.1);
        lfo._elapsed += phaseIncrement;

        // Compute waveform value
        const totalPhase = lfo._elapsed + lfo.phase;
        const waveFn = WAVEFORMS[lfo.waveform] || WAVEFORMS.sine;
        let value;
        if (lfo.waveform === 'randomWalk') {
            value = waveFn(totalPhase, lfo._id);
        } else {
            value = waveFn(totalPhase);
        }

        // Scale to amplitude (value is [-1,1], amplitude is fraction of range)
        // The actual range mapping happens when applying to targets
        const offset = value * lfo.amplitude;

        if (!targetOffsets[lfo.target]) targetOffsets[lfo.target] = 0;
        targetOffsets[lfo.target] += offset;
    }
}

// --- Templates ---

const TEMPLATES = {
    'Gentle Breathing': [
        { target: 'bloom.strength',    waveform: 'sine', period: 20, amplitude: 0.1, phase: 0 },
        { target: 'color.cycleSpeed',  waveform: 'sine', period: 35, amplitude: 0.2,  phase: 0.25 },
        { target: 'chromatic.amount',  waveform: 'sine', period: 45, amplitude: 0.1,  phase: 0.5 },
    ],
    'Deep Pulse': [
        { target: 'fractal.power',     waveform: 'sine',     period: 60, amplitude: 0.25, phase: 0 },
        { target: 'bloom.strength',    waveform: 'sine',     period: 15, amplitude: 0.12, phase: 0.3 },
        { target: 'engine.rotateSpeed', waveform: 'triangle', period: 40, amplitude: 0.15, phase: 0 },
    ],
    'Chaos Drift': [
        { target: 'fractal.scale',     waveform: 'randomWalk', period: 30, amplitude: 0.3, phase: 0 },
        { target: 'fractal.juliaC_x',  waveform: 'randomWalk', period: 40, amplitude: 0.25, phase: 0 },
        { target: 'fractal.juliaC_y',  waveform: 'randomWalk', period: 50, amplitude: 0.25, phase: 0 },
        { target: 'fractal.minRadius', waveform: 'randomWalk', period: 35, amplitude: 0.2, phase: 0 },
    ],
    'Rhythmic Morph': [
        { target: 'fractal.power', waveform: 'saw', period: 25, amplitude: 0.3, phase: 0, audioModPeriod: 0.8 },
        { target: 'bloom.strength', waveform: 'sine', period: 15, amplitude: 0.12, phase: 0, audioModPeriod: 0.5 },
        { target: 'color.cycleSpeed', waveform: 'triangle', period: 20, amplitude: 0.25, phase: 0, audioModPeriod: 0.6 },
    ],
};

// --- Public API ---

export function setModules({ audio, reactivity, engine }) {
    audioModule = audio;
    reactivityModule = reactivity;
    engineRef = engine;
}

export function isEnabled() { return enabled; }
export function setEnabled(on) { enabled = on; }

export function getLFOs() { return lfos; }
export function getTargetOffsets() { return targetOffsets; }

export function addLFO(config = {}) {
    const lfo = createLFO(config);
    lfos.push(lfo);
    return lfo;
}

export function removeLFO(index) {
    if (index >= 0 && index < lfos.length) {
        const removed = lfos.splice(index, 1)[0];
        randomWalkState.delete(removed._id);
    }
}

export function clearLFOs() {
    lfos = [];
    randomWalkState.clear();
    targetOffsets = {};
}

export function updateLFO(index, props) {
    if (index >= 0 && index < lfos.length) {
        Object.assign(lfos[index], props);
    }
}

export function loadTemplate(name) {
    const template = TEMPLATES[name];
    if (!template) return false;
    clearLFOs();
    lfos = template.map(t => createLFO(t));
    return true;
}

export function getTemplateNames() { return Object.keys(TEMPLATES); }
export function getWaveforms() { return Object.keys(WAVEFORMS); }

// --- Per-frame Update ---
// Called every frame from engine.animate(), but only processes at 10Hz

export function update(dt) {
    if (!enabled || lfos.length === 0) {
        targetOffsets = {};
        return;
    }

    tickAccum += dt;
    if (tickAccum < TICK_INTERVAL) return;
    tickAccum -= TICK_INTERVAL;

    computeOffsets();

    // Apply offsets to targets via reactivity's TARGET_REGISTRY
    if (reactivityModule) {
        const targets = reactivityModule.getTargets();
        for (const [targetKey, offset] of Object.entries(targetOffsets)) {
            const tgt = targets[targetKey];
            if (!tgt) continue;

            // Map offset from [-amplitude, +amplitude] to target range
            const range = tgt.max - tgt.min;
            const center = tgt.default;
            const mapped = center + offset * range;
            const clamped = Math.max(tgt.min, Math.min(tgt.max, mapped));
            tgt.apply(clamped);
        }
    }
}

// --- State (for presets) ---

export function getState() {
    return {
        enabled,
        lfos: lfos.map(l => ({
            target: l.target,
            waveform: l.waveform,
            period: l.period,
            amplitude: l.amplitude,
            phase: l.phase,
            audioModPeriod: l.audioModPeriod,
        })),
    };
}

export function setState(state) {
    if (!state) return;
    if (state.enabled !== undefined) enabled = state.enabled;
    if (state.lfos) {
        clearLFOs();
        lfos = state.lfos.map(l => createLFO(l));
    }
}

// --- Initialization ---

export function init() {
    // No default LFOs -- journey mode or user activates them
}
