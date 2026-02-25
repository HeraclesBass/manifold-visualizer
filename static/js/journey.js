/**
 * journey.js -- Creative Flow Journey system for long-arc visual evolution.
 *
 * Three capabilities:
 *   1. Mood Detection: rolling energy windows classify musical moment
 *   2. Scene Engine: crossfade between curated visual states
 *   3. Journey Presets: 8 multi-scene journeys with mood-triggered transitions
 *
 * Sits atop reactivity (60Hz) and LFO (10Hz), operating at ~4Hz event rate.
 * Scenes change palette, reactivity template, LFOs, post-processing, speeds --
 * but NEVER switch fractal type (avoids shader recompile).
 */

let audioModule = null;
let reactivityModule = null;
let lfoModule = null;
let colorsModule = null;
let postprocessingModule = null;
let engineRef = null;

let enabled = false;
let activeJourney = null;      // current journey preset name
let activeSceneIndex = 0;
let currentMood = 'sustain';
let moodLocked = false;        // debounce
let moodLockTimer = 0;
const MOOD_DEBOUNCE = 2.0;     // seconds before mood can change again
const MANUAL_PAUSE = 30.0;     // seconds to pause auto-transition after manual change
let manualPauseTimer = 0;

// Energy tracking for mood detection
const ENERGY_WINDOW_SHORT = 10;   // seconds
const ENERGY_WINDOW_MED = 30;
const ENERGY_WINDOW_LONG = 120;
// Ring buffer for energy history (zero-allocation mood detection)
const HISTORY_SIZE = 1024;
const histBufEnergy = new Float32Array(HISTORY_SIZE);
const histBufBeat = new Float32Array(HISTORY_SIZE);
const histBufTime = new Float64Array(HISTORY_SIZE);
let histHead = 0;
let histCount = 0;
let historyTime = 0;

// Crossfade state
let crossfading = false;
let crossfadeProgress = 0;
let crossfadeDuration = 3.0;
let crossfadeFrom = {};          // captured numeric state
let crossfadeTo = {};            // target numeric state

// Slow tick
const TICK_INTERVAL = 0.25;     // ~4Hz
let tickAccum = 0;

// Energy canvas data (exposed for UI) — ring buffer to avoid shift() allocation
const ENERGY_CANVAS_SECONDS = 30;
const ENERGY_CANVAS_SAMPLES = 120; // 4 samples/sec * 30sec
const energyCanvasBuf = new Float32Array(ENERGY_CANVAS_SAMPLES);
let energyCanvasIdx = 0;
let energyCanvasCount = 0;
// Ordered view rebuilt on demand for UI consumers
let energyCanvasData = [];

// Mood change callback (for UI)
let onMoodChange = null;
let onSceneChange = null;

// --- Mood Detection ---

function classifyMood() {
    const now = historyTime;

    // Walk backward through ring buffer, accumulating stats per window
    let sumShort = 0, cntShort = 0, beatCntShort = 0;
    let sumMed = 0, cntMed = 0;

    for (let i = 0; i < histCount; i++) {
        const idx = (histHead - 1 - i + HISTORY_SIZE) % HISTORY_SIZE;
        const age = now - histBufTime[idx];
        if (age >= ENERGY_WINDOW_MED) break;

        const e = histBufEnergy[idx];
        sumMed += e;
        cntMed++;

        if (age < ENERGY_WINDOW_SHORT) {
            sumShort += e;
            cntShort++;
            if (histBufBeat[idx] > 0.5) beatCntShort++;
        }
    }

    if (cntShort < 4 || cntMed < 8) return 'sustain';

    const avgShort = sumShort / cntShort;
    const avgMed = sumMed / cntMed;
    const beatDensity = beatCntShort / cntShort;

    // Trend detection: split short window into older/newer halves
    const halfCount = Math.floor(cntShort / 2);
    let sumFirst = 0, cntFirst = 0, sumSecond = 0, cntSecond = 0;
    let shortIdx = 0;
    for (let i = 0; i < histCount; i++) {
        const idx = (histHead - 1 - i + HISTORY_SIZE) % HISTORY_SIZE;
        const age = now - histBufTime[idx];
        if (age >= ENERGY_WINDOW_SHORT) break;
        if (shortIdx < halfCount) {
            sumSecond += histBufEnergy[idx];
            cntSecond++;
        } else {
            sumFirst += histBufEnergy[idx];
            cntFirst++;
        }
        shortIdx++;
    }

    const avgFirst = cntFirst > 0 ? sumFirst / cntFirst : 0;
    const avgSecond = cntSecond > 0 ? sumSecond / cntSecond : 0;
    const rising = avgSecond > avgFirst * 1.15;

    // Classification
    if (avgShort > avgMed * 1.5 && beatDensity > 0.3) return 'drop';
    if (avgShort > avgMed * 1.1 && rising) return 'buildup';
    if (avgShort < avgMed * 0.5) return 'breakdown';
    return 'sustain';
}

// --- Scene Format ---
// {
//   name, mood, palette, reactivityTemplate, lfos[],
//   postprocessing{}, colorCycleSpeed, autoRotateSpeed, transitionDuration
// }

// --- Scene Crossfade ---

function smoothstep(t) {
    const c = Math.max(0, Math.min(1, t));
    return c * c * (3 - 2 * c);
}

function captureCurrentState() {
    const state = {};
    // Capture numeric params we'll crossfade
    if (postprocessingModule && postprocessingModule.getState) {
        const ps = postprocessingModule.getState();
        state.bloomStrength = ps.bloomStrength ?? 0.4;
        state.chromaticAmount = ps.chromaticAmount ?? 0.005;
        state.grainIntensity = ps.grainIntensity ?? 0;
    }
    state.autoRotateSpeed = 1.0; // we'll read from controls if available
    return state;
}

function buildTargetState(scene) {
    return {
        bloomStrength: scene.postprocessing?.bloomStrength ?? 0.4,
        chromaticAmount: scene.postprocessing?.chromaticAmount ?? 0.005,
        grainIntensity: scene.postprocessing?.grainIntensity ?? 0,
        autoRotateSpeed: scene.autoRotateSpeed ?? 1.0,
    };
}

function applyInterpolatedState(from, to, t) {
    const s = smoothstep(t);
    const lerp = (a, b) => a + (b - a) * s;

    if (postprocessingModule) {
        postprocessingModule.setBloomParams({ strength: lerp(from.bloomStrength, to.bloomStrength) });
        postprocessingModule.setChromaticAberration(lerp(from.chromaticAmount, to.chromaticAmount));
        postprocessingModule.setFilmGrain(lerp(from.grainIntensity, to.grainIntensity));
    }
    if (engineRef) {
        engineRef.setAutoRotateSpeed?.(lerp(from.autoRotateSpeed, to.autoRotateSpeed));
    }
}

function startSceneTransition(scene) {
    // Capture current state
    crossfadeFrom = captureCurrentState();
    crossfadeTo = buildTargetState(scene);
    crossfadeDuration = scene.transitionDuration || 3.0;
    crossfadeProgress = 0;
    crossfading = true;

    // Immediate (non-crossfaded) changes
    // Note: palette changes removed — journeys respect user's chosen palette
    if (scene.reactivityTemplate && reactivityModule) {
        reactivityModule.loadTemplate(scene.reactivityTemplate);
    }
    if (scene.lfos && lfoModule) {
        lfoModule.clearLFOs();
        for (const lfoConfig of scene.lfos) {
            lfoModule.addLFO(lfoConfig);
        }
        lfoModule.setEnabled(true);
    }
    if (scene.postprocessing) {
        if (scene.postprocessing.bloom !== undefined && postprocessingModule) {
            postprocessingModule.enableBloom(scene.postprocessing.bloom);
        }
        if (scene.postprocessing.chromatic !== undefined && postprocessingModule) {
            postprocessingModule.enableChromatic(scene.postprocessing.chromatic);
        }
        if (scene.postprocessing.grain !== undefined && postprocessingModule) {
            postprocessingModule.enableGrain(scene.postprocessing.grain);
        }
        if (scene.postprocessing.dof !== undefined && postprocessingModule) {
            postprocessingModule.enableDOF(scene.postprocessing.dof);
        }
    }

    if (onSceneChange) onSceneChange(scene.name, activeSceneIndex);
}

// --- Journey Presets ---

const JOURNEYS = {
    'Deep Space Drift': {
        description: 'Slow expansion from void into gentle nebula glow',
        scenes: [
            {
                name: 'Void Whisper', mood: 'sustain',
                palette: 'Void Walker', reactivityTemplate: 'Ambient Flow',
                lfos: [{ target: 'bloom.strength', waveform: 'sine', period: 45, amplitude: 0.08 }],
                postprocessing: { bloom: true, bloomStrength: 0.3, chromatic: false, grain: true, grainIntensity: 0.04, dof: true },
                colorCycleSpeed: 0.15, autoRotateSpeed: 0.2, transitionDuration: 6,
            },
            {
                name: 'Nebula Expand', mood: 'buildup',
                palette: 'Deep Ocean', reactivityTemplate: 'Crystalline',
                lfos: [
                    { target: 'bloom.strength', waveform: 'sine', period: 30, amplitude: 0.08 },
                    { target: 'fractal.minRadius', waveform: 'sine', period: 50, amplitude: 0.1 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.4, chromatic: true, chromaticAmount: 0.003, grain: false, dof: true },
                colorCycleSpeed: 0.3, autoRotateSpeed: 0.3, transitionDuration: 5,
            },
            {
                name: 'Star Birth', mood: 'drop',
                palette: 'Cosmic Dust', reactivityTemplate: 'GPU Fractal Focus',
                lfos: [
                    { target: 'fractal.power', waveform: 'sine', period: 40, amplitude: 0.15 },
                    { target: 'bloom.strength', waveform: 'sine', period: 25, amplitude: 0.1 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.5, chromatic: true, chromaticAmount: 0.004, grain: false, dof: false },
                colorCycleSpeed: 0.6, autoRotateSpeed: 0.5, transitionDuration: 4,
            },
            {
                name: 'Cosmic Settle', mood: 'breakdown',
                palette: 'Aurora Borealis', reactivityTemplate: 'Ambient Flow',
                lfos: [{ target: 'chromatic.amount', waveform: 'sine', period: 60, amplitude: 0.03 }],
                postprocessing: { bloom: true, bloomStrength: 0.35, chromatic: true, chromaticAmount: 0.002, grain: true, grainIntensity: 0.03, dof: true },
                colorCycleSpeed: 0.2, autoRotateSpeed: 0.25, transitionDuration: 6,
            },
        ],
    },

    'Acid Geometry': {
        description: 'Fractal parameter exploration with geometric morphing',
        scenes: [
            {
                name: 'Lattice', mood: 'sustain',
                palette: 'Acid Rain', reactivityTemplate: 'GPU Fractal Focus',
                lfos: [{ target: 'fractal.power', waveform: 'triangle', period: 35, amplitude: 0.2, audioModPeriod: 0.3 }],
                postprocessing: { bloom: true, bloomStrength: 0.4, chromatic: true, chromaticAmount: 0.004, grain: false, dof: false },
                colorCycleSpeed: 0.5, autoRotateSpeed: 0.5, transitionDuration: 4,
            },
            {
                name: 'Melt Phase', mood: 'buildup',
                palette: 'Electric Dream', reactivityTemplate: 'Fractal Breathing',
                lfos: [
                    { target: 'fractal.scale', waveform: 'sine', period: 30, amplitude: 0.2, audioModPeriod: 0.4 },
                    { target: 'fractal.minRadius', waveform: 'triangle', period: 40, amplitude: 0.15 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.5, chromatic: true, chromaticAmount: 0.005, grain: false, dof: false },
                colorCycleSpeed: 0.7, autoRotateSpeed: 0.7, transitionDuration: 3,
            },
            {
                name: 'Acid Peak', mood: 'drop',
                palette: 'Acid Rain', reactivityTemplate: 'Bass Destroyer',
                lfos: [
                    { target: 'fractal.power', waveform: 'saw', period: 20, amplitude: 0.2, audioModPeriod: 0.5 },
                    { target: 'bloom.strength', waveform: 'sine', period: 15, amplitude: 0.1 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.6, chromatic: true, chromaticAmount: 0.006, grain: false, dof: false },
                colorCycleSpeed: 1.0, autoRotateSpeed: 0.8, transitionDuration: 2,
            },
        ],
    },

    'Meditation Flow': {
        description: 'Contemplative stillness with gentle breathing',
        scenes: [
            {
                name: 'Still Water', mood: 'sustain',
                palette: 'Deep Ocean', reactivityTemplate: 'Crystalline',
                lfos: [
                    { target: 'bloom.strength', waveform: 'sine', period: 60, amplitude: 0.06 },
                    { target: 'fractal.minRadius', waveform: 'sine', period: 80, amplitude: 0.08 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.3, chromatic: false, grain: false, dof: true },
                colorCycleSpeed: 0.1, autoRotateSpeed: 0.15, transitionDuration: 8,
            },
            {
                name: 'Breath Rise', mood: 'buildup',
                palette: 'Aurora Borealis', reactivityTemplate: 'Fractal Breathing',
                lfos: [
                    { target: 'fractal.power', waveform: 'sine', period: 50, amplitude: 0.1 },
                    { target: 'bloom.strength', waveform: 'sine', period: 40, amplitude: 0.08 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.35, chromatic: true, chromaticAmount: 0.002, grain: false, dof: true },
                colorCycleSpeed: 0.2, autoRotateSpeed: 0.2, transitionDuration: 7,
            },
            {
                name: 'Inner Light', mood: 'drop',
                palette: 'Cosmic Dust', reactivityTemplate: 'Subtle',
                lfos: [{ target: 'bloom.strength', waveform: 'sine', period: 25, amplitude: 0.08 }],
                postprocessing: { bloom: true, bloomStrength: 0.45, chromatic: true, chromaticAmount: 0.003, grain: false, dof: true },
                colorCycleSpeed: 0.35, autoRotateSpeed: 0.3, transitionDuration: 6,
            },
            {
                name: 'Return', mood: 'breakdown',
                palette: 'Void Walker', reactivityTemplate: 'Ambient Flow',
                lfos: [{ target: 'fractal.scale', waveform: 'sine', period: 70, amplitude: 0.08 }],
                postprocessing: { bloom: true, bloomStrength: 0.25, chromatic: false, grain: true, grainIntensity: 0.03, dof: true },
                colorCycleSpeed: 0.08, autoRotateSpeed: 0.1, transitionDuration: 8,
            },
        ],
    },

    'Dance Machine': {
        description: 'Beat-synced energy with controlled intensity',
        scenes: [
            {
                name: 'Warmup', mood: 'sustain',
                palette: 'Electric Dream', reactivityTemplate: 'Beat Machine',
                lfos: [{ target: 'bloom.strength', waveform: 'sine', period: 15, amplitude: 0.08, audioModPeriod: 0.3 }],
                postprocessing: { bloom: true, bloomStrength: 0.4, chromatic: true, chromaticAmount: 0.004, grain: false, dof: false },
                colorCycleSpeed: 0.6, autoRotateSpeed: 0.6, transitionDuration: 3,
            },
            {
                name: 'Build', mood: 'buildup',
                palette: 'Neon Plasma', reactivityTemplate: 'Hyperspace',
                lfos: [
                    { target: 'bloom.strength', waveform: 'triangle', period: 12, amplitude: 0.1, audioModPeriod: 0.5 },
                    { target: 'fractal.audioBass', waveform: 'sine', period: 20, amplitude: 0.15 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.5, chromatic: true, chromaticAmount: 0.005, grain: false, dof: false },
                colorCycleSpeed: 0.8, autoRotateSpeed: 0.8, transitionDuration: 2,
            },
            {
                name: 'Peak', mood: 'drop',
                palette: 'Solar Flare', reactivityTemplate: 'Bass Destroyer',
                lfos: [
                    { target: 'fractal.power', waveform: 'sine', period: 12, amplitude: 0.15, audioModPeriod: 0.6 },
                    { target: 'bloom.strength', waveform: 'triangle', period: 8, amplitude: 0.12 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.6, chromatic: true, chromaticAmount: 0.006, grain: true, grainIntensity: 0.03, dof: false },
                colorCycleSpeed: 1.2, autoRotateSpeed: 1.0, transitionDuration: 2,
            },
            {
                name: 'Cooldown', mood: 'breakdown',
                palette: 'Deep Ocean', reactivityTemplate: 'Subtle',
                lfos: [{ target: 'bloom.strength', waveform: 'sine', period: 25, amplitude: 0.06 }],
                postprocessing: { bloom: true, bloomStrength: 0.35, chromatic: false, grain: false, dof: false },
                colorCycleSpeed: 0.4, autoRotateSpeed: 0.4, transitionDuration: 4,
            },
        ],
    },

    'Cosmic Cathedral': {
        description: 'Grand sweeping arcs with orchestral pacing',
        scenes: [
            {
                name: 'Nave', mood: 'sustain',
                palette: 'Cosmic Dust', reactivityTemplate: 'Spectral Cathedral',
                lfos: [
                    { target: 'bloom.strength', waveform: 'sine', period: 45, amplitude: 0.08 },
                    { target: 'engine.rotateSpeed', waveform: 'sine', period: 60, amplitude: 0.08 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.4, chromatic: true, chromaticAmount: 0.003, grain: false, dof: true },
                colorCycleSpeed: 0.3, autoRotateSpeed: 0.3, transitionDuration: 6,
            },
            {
                name: 'Crescendo', mood: 'buildup',
                palette: 'Aurora Borealis', reactivityTemplate: 'Spectral Cathedral',
                lfos: [
                    { target: 'fractal.power', waveform: 'sine', period: 35, amplitude: 0.15 },
                    { target: 'bloom.strength', waveform: 'triangle', period: 25, amplitude: 0.1 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.5, chromatic: true, chromaticAmount: 0.004, grain: false, dof: false },
                colorCycleSpeed: 0.5, autoRotateSpeed: 0.5, transitionDuration: 5,
            },
            {
                name: 'Fortissimo', mood: 'drop',
                palette: 'Solar Flare', reactivityTemplate: 'GPU Fractal Focus',
                lfos: [
                    { target: 'bloom.strength', waveform: 'sine', period: 18, amplitude: 0.1 },
                    { target: 'fractal.power', waveform: 'triangle', period: 30, amplitude: 0.18 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.6, chromatic: true, chromaticAmount: 0.005, grain: true, grainIntensity: 0.03, dof: false },
                colorCycleSpeed: 0.8, autoRotateSpeed: 0.7, transitionDuration: 3,
            },
            {
                name: 'Diminuendo', mood: 'breakdown',
                palette: 'Deep Ocean', reactivityTemplate: 'Crystalline',
                lfos: [{ target: 'chromatic.amount', waveform: 'sine', period: 55, amplitude: 0.03 }],
                postprocessing: { bloom: true, bloomStrength: 0.3, chromatic: true, chromaticAmount: 0.002, grain: false, dof: true },
                colorCycleSpeed: 0.2, autoRotateSpeed: 0.25, transitionDuration: 6,
            },
        ],
    },

    'Digital Organism': {
        description: 'Organic fractal morphing with living geometry',
        scenes: [
            {
                name: 'Cell Division', mood: 'sustain',
                palette: 'Acid Rain', reactivityTemplate: 'Fractal Breathing',
                lfos: [
                    { target: 'fractal.minRadius', waveform: 'sine', period: 30, amplitude: 0.15 },
                    { target: 'fractal.scale', waveform: 'sine', period: 45, amplitude: 0.1, phase: 0.25 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.35, chromatic: true, chromaticAmount: 0.003, grain: false, dof: false },
                colorCycleSpeed: 0.4, autoRotateSpeed: 0.4, transitionDuration: 5,
            },
            {
                name: 'Growth Spurt', mood: 'buildup',
                palette: 'Aurora Borealis', reactivityTemplate: 'GPU Fractal Focus',
                lfos: [
                    { target: 'fractal.power', waveform: 'triangle', period: 25, amplitude: 0.18 },
                    { target: 'fractal.juliaC_x', waveform: 'sine', period: 40, amplitude: 0.15 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.45, chromatic: true, chromaticAmount: 0.004, grain: false, dof: false },
                colorCycleSpeed: 0.6, autoRotateSpeed: 0.5, transitionDuration: 4,
            },
            {
                name: 'Full Bloom', mood: 'drop',
                palette: 'Electric Dream', reactivityTemplate: 'Spectral Cathedral',
                lfos: [
                    { target: 'bloom.strength', waveform: 'sine', period: 15, amplitude: 0.1, audioModPeriod: 0.3 },
                    { target: 'fractal.power', waveform: 'triangle', period: 20, amplitude: 0.15 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.55, chromatic: true, chromaticAmount: 0.005, grain: false, dof: false },
                colorCycleSpeed: 0.8, autoRotateSpeed: 0.6, transitionDuration: 3,
            },
            {
                name: 'Dormancy', mood: 'breakdown',
                palette: 'Deep Ocean', reactivityTemplate: 'Ambient Flow',
                lfos: [{ target: 'fractal.minRadius', waveform: 'sine', period: 50, amplitude: 0.08 }],
                postprocessing: { bloom: true, bloomStrength: 0.3, chromatic: false, grain: true, grainIntensity: 0.03, dof: true },
                colorCycleSpeed: 0.2, autoRotateSpeed: 0.25, transitionDuration: 6,
            },
        ],
    },

    'Neon Hyperdrive': {
        description: 'Energetic builds with controlled dramatic peaks',
        scenes: [
            {
                name: 'Ignition', mood: 'sustain',
                palette: 'Electric Dream', reactivityTemplate: 'Beat Machine',
                lfos: [{ target: 'bloom.strength', waveform: 'sine', period: 18, amplitude: 0.08, audioModPeriod: 0.3 }],
                postprocessing: { bloom: true, bloomStrength: 0.45, chromatic: true, chromaticAmount: 0.004, grain: false, dof: false },
                colorCycleSpeed: 0.6, autoRotateSpeed: 0.6, transitionDuration: 3,
            },
            {
                name: 'Warp Tunnel', mood: 'buildup',
                palette: 'Neon Plasma', reactivityTemplate: 'Hyperspace',
                lfos: [
                    { target: 'bloom.strength', waveform: 'triangle', period: 12, amplitude: 0.1, audioModPeriod: 0.4 },
                    { target: 'fractal.power', waveform: 'sine', period: 20, amplitude: 0.15 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.55, chromatic: true, chromaticAmount: 0.006, grain: false, dof: false },
                colorCycleSpeed: 0.9, autoRotateSpeed: 0.8, transitionDuration: 2,
            },
            {
                name: 'Hyperdrive', mood: 'drop',
                palette: 'Solar Flare', reactivityTemplate: 'Bass Destroyer',
                lfos: [
                    { target: 'fractal.power', waveform: 'sine', period: 10, amplitude: 0.2, audioModPeriod: 0.5 },
                    { target: 'bloom.strength', waveform: 'triangle', period: 8, amplitude: 0.12 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.65, chromatic: true, chromaticAmount: 0.007, grain: true, grainIntensity: 0.03, dof: false },
                colorCycleSpeed: 1.3, autoRotateSpeed: 1.0, transitionDuration: 2,
            },
            {
                name: 'Decelerate', mood: 'breakdown',
                palette: 'Cosmic Dust', reactivityTemplate: 'Subtle',
                lfos: [{ target: 'bloom.strength', waveform: 'sine', period: 30, amplitude: 0.06 }],
                postprocessing: { bloom: true, bloomStrength: 0.35, chromatic: true, chromaticAmount: 0.003, grain: false, dof: false },
                colorCycleSpeed: 0.3, autoRotateSpeed: 0.4, transitionDuration: 5,
            },
        ],
    },

    'Void Explorer': {
        description: 'Descent from surface light into deep stillness',
        scenes: [
            {
                name: 'Surface', mood: 'sustain',
                palette: 'Aurora Borealis', reactivityTemplate: 'Subtle',
                lfos: [{ target: 'bloom.strength', waveform: 'sine', period: 25, amplitude: 0.06 }],
                postprocessing: { bloom: true, bloomStrength: 0.4, chromatic: true, chromaticAmount: 0.003, grain: false, dof: false },
                colorCycleSpeed: 0.4, autoRotateSpeed: 0.5, transitionDuration: 4,
            },
            {
                name: 'Descent', mood: 'buildup',
                palette: 'Deep Ocean', reactivityTemplate: 'Crystalline',
                lfos: [
                    { target: 'bloom.strength', waveform: 'sine', period: 35, amplitude: 0.08 },
                    { target: 'fractal.juliaC_y', waveform: 'randomWalk', period: 50, amplitude: 0.12 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.35, chromatic: true, chromaticAmount: 0.003, grain: true, grainIntensity: 0.03, dof: false },
                colorCycleSpeed: 0.3, autoRotateSpeed: 0.35, transitionDuration: 5,
            },
            {
                name: 'Abyss', mood: 'breakdown',
                palette: 'Void Walker', reactivityTemplate: 'Ambient Flow',
                lfos: [
                    { target: 'fractal.minRadius', waveform: 'randomWalk', period: 60, amplitude: 0.1 },
                    { target: 'bloom.strength', waveform: 'sine', period: 50, amplitude: 0.05 },
                ],
                postprocessing: { bloom: true, bloomStrength: 0.25, chromatic: false, grain: true, grainIntensity: 0.05, dof: true },
                colorCycleSpeed: 0.1, autoRotateSpeed: 0.15, transitionDuration: 8,
            },
            {
                name: 'Deep Light', mood: 'drop',
                palette: 'Cosmic Dust', reactivityTemplate: 'Fractal Breathing',
                lfos: [{ target: 'bloom.strength', waveform: 'sine', period: 25, amplitude: 0.08 }],
                postprocessing: { bloom: true, bloomStrength: 0.4, chromatic: true, chromaticAmount: 0.003, grain: false, dof: true },
                colorCycleSpeed: 0.3, autoRotateSpeed: 0.3, transitionDuration: 6,
            },
        ],
    },
};

// --- Transition Logic ---

function findBestScene(journey, mood) {
    const scenes = journey.scenes;
    // Prefer mood match; fallback to next sequential
    const moodMatch = scenes.findIndex(s => s.mood === mood);
    if (moodMatch >= 0 && moodMatch !== activeSceneIndex) return moodMatch;

    // Sequential fallback: advance to next scene
    const next = (activeSceneIndex + 1) % scenes.length;
    return next;
}

function tryTransition() {
    if (!activeJourney || !JOURNEYS[activeJourney]) return;
    if (manualPauseTimer > 0) return;
    if (crossfading) return;

    const journey = JOURNEYS[activeJourney];
    const targetIdx = findBestScene(journey, currentMood);

    if (targetIdx !== activeSceneIndex) {
        activeSceneIndex = targetIdx;
        startSceneTransition(journey.scenes[activeSceneIndex]);
    }
}

// --- Public API ---

export function setModules({ audio, reactivity, lfo, colors, postprocessing, engine }) {
    audioModule = audio;
    reactivityModule = reactivity;
    lfoModule = lfo;
    colorsModule = colors;
    postprocessingModule = postprocessing;
    engineRef = engine;
}

export function isEnabled() { return enabled; }

export function setEnabled(on) {
    enabled = on;
    if (!on) {
        crossfading = false;
    }
}

export function getJourneyNames() { return Object.keys(JOURNEYS); }

export function getJourneyDescription(name) {
    return JOURNEYS[name]?.description || '';
}

export function getActiveJourney() { return activeJourney; }
export function getActiveSceneIndex() { return activeSceneIndex; }
export function getCurrentMood() { return currentMood; }
export function getEnergyCanvasData() {
    // Rebuild ordered view from ring buffer (only at UI refresh rate ~4Hz, cheap)
    const len = energyCanvasCount;
    if (energyCanvasData.length !== len) energyCanvasData = new Array(len);
    const start = (energyCanvasIdx - len + ENERGY_CANVAS_SAMPLES) % ENERGY_CANVAS_SAMPLES;
    for (let i = 0; i < len; i++) {
        energyCanvasData[i] = energyCanvasBuf[(start + i) % ENERGY_CANVAS_SAMPLES];
    }
    return energyCanvasData;
}

export function getScenes() {
    if (!activeJourney || !JOURNEYS[activeJourney]) return [];
    return JOURNEYS[activeJourney].scenes;
}

export function startJourney(name) {
    if (!JOURNEYS[name]) return false;
    activeJourney = name;
    activeSceneIndex = 0;
    enabled = true;
    manualPauseTimer = 0;
    histHead = 0; histCount = 0;

    // Start first scene
    startSceneTransition(JOURNEYS[name].scenes[0]);
    return true;
}

export function stopJourney() {
    activeJourney = null;
    enabled = false;
    crossfading = false;
}

export function jumpToScene(index) {
    if (!activeJourney || !JOURNEYS[activeJourney]) return;
    const journey = JOURNEYS[activeJourney];
    if (index < 0 || index >= journey.scenes.length) return;
    activeSceneIndex = index;
    startSceneTransition(journey.scenes[index]);
    manualPauseTimer = MANUAL_PAUSE;
}

// Notify that user manually changed a visual param -- pause auto-transition
export function notifyManualChange() {
    manualPauseTimer = MANUAL_PAUSE;
}

export function setOnMoodChange(fn) { onMoodChange = fn; }
export function setOnSceneChange(fn) { onSceneChange = fn; }

// --- Per-frame Update ---

export function update(dt) {
    if (!enabled) return;

    // Update crossfade
    if (crossfading) {
        crossfadeProgress += dt / crossfadeDuration;
        if (crossfadeProgress >= 1.0) {
            crossfadeProgress = 1.0;
            crossfading = false;
            applyInterpolatedState(crossfadeFrom, crossfadeTo, 1.0);
        } else {
            applyInterpolatedState(crossfadeFrom, crossfadeTo, crossfadeProgress);
        }
    }

    // Decrement timers
    if (manualPauseTimer > 0) manualPauseTimer -= dt;
    if (moodLocked) {
        moodLockTimer -= dt;
        if (moodLockTimer <= 0) moodLocked = false;
    }

    // Slow tick for mood detection
    tickAccum += dt;
    if (tickAccum < TICK_INTERVAL) return;
    tickAccum -= TICK_INTERVAL;

    historyTime += TICK_INTERVAL;

    // Record energy sample into ring buffer (zero allocation)
    if (audioModule && audioModule.isActive && audioModule.isActive()) {
        const energy = audioModule.getEnergy?.() ?? 0;
        const beat = audioModule.getBeat?.() ?? 0;
        histBufEnergy[histHead] = energy;
        histBufBeat[histHead] = beat;
        histBufTime[histHead] = historyTime;
        histHead = (histHead + 1) % HISTORY_SIZE;
        if (histCount < HISTORY_SIZE) histCount++;

        // Update canvas data (small array, shift is fine at 4Hz)
        energyCanvasBuf[energyCanvasIdx] = energy;
        energyCanvasIdx = (energyCanvasIdx + 1) % ENERGY_CANVAS_SAMPLES;
        if (energyCanvasCount < ENERGY_CANVAS_SAMPLES) energyCanvasCount++;
    }

    // Classify mood
    const newMood = classifyMood();
    if (newMood !== currentMood && !moodLocked) {
        currentMood = newMood;
        moodLocked = true;
        moodLockTimer = MOOD_DEBOUNCE;
        if (onMoodChange) onMoodChange(currentMood);

        // Trigger scene evaluation
        tryTransition();
    }
}

// --- State (for presets) ---

export function getState() {
    return {
        enabled,
        activeJourney,
        activeSceneIndex,
    };
}

export function setState(state) {
    if (!state) return;
    if (state.activeJourney && JOURNEYS[state.activeJourney]) {
        activeJourney = state.activeJourney;
        activeSceneIndex = state.activeSceneIndex || 0;
        enabled = state.enabled ?? false;
        if (enabled) {
            const journey = JOURNEYS[activeJourney];
            if (journey && journey.scenes[activeSceneIndex]) {
                startSceneTransition(journey.scenes[activeSceneIndex]);
            }
        }
    } else {
        enabled = state.enabled ?? false;
    }
}

// --- Initialization ---

export function init() {
    // Journey starts inactive -- user enables via UI
}
