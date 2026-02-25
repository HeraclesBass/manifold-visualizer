/**
 * presets.js — State serialization, URL hash sharing, preset save/load.
 * Aggregates state from all modules and provides preset management.
 */

let colorsModule = null;
let postprocessingModule = null;
let animationModule = null;
let audioModule = null;
let reactivityModule = null;
let lfoModule = null;
let journeyModule = null;
let engineRef = null;

// v7.0 modules
let lightsModule = null;
let projectionModule = null;
let compositorModule = null;

let presets = [];

// --- Module Registration (called by engine after registerModules) ---

export function setModules({ colors, postprocessing, animation, audio, reactivity, lfo, journey, engine, lights, projection, compositor }) {
    colorsModule = colors;
    postprocessingModule = postprocessing;
    animationModule = animation;
    audioModule = audio;
    reactivityModule = reactivity;
    lfoModule = lfo;
    journeyModule = journey;
    engineRef = engine;

    // v7.0 modules (optional — gracefully absent in v6.x deployments)
    lightsModule = lights ?? null;
    projectionModule = projection ?? null;
    compositorModule = compositor ?? null;
}

// --- Serialize Current State ---

export function captureState() {
    const state = {
        manifold: engineRef ? engineRef.getCurrentManifoldType() : 'torus',
        params: engineRef ? { ...engineRef.getCurrentParams() } : {},
        colors: colorsModule && colorsModule.getState ? colorsModule.getState() : {},
        postprocessing: postprocessingModule && postprocessingModule.getState ? postprocessingModule.getState() : {},
        animation: animationModule && animationModule.getState ? animationModule.getState() : {},
        audio: audioModule && audioModule.getState ? audioModule.getState() : {},
        reactivity: reactivityModule && reactivityModule.getState ? reactivityModule.getState() : {},
        lfo: lfoModule && lfoModule.getState ? lfoModule.getState() : {},
        journey: journeyModule && journeyModule.getState ? journeyModule.getState() : {},
        ui: captureUIState(),

        // v7.0 Multi-Light System
        lights: lightsModule ? lightsModule.getState() : { enabled: false },

        // v7.0 Projection
        projection: projectionModule ? projectionModule.getState() : { mode: 0 },

        // v7.0 Path Tracing
        pathTracing: {
            enabled: engineRef?.isPathTracingActive?.() ?? false,
        },

        // v7.0 Compositor
        compositor: compositorModule ? compositorModule.getState() : { enabled: false },

        // v7.0 Performance Tier
        performanceTier: {
            locked: false,
            tier: engineRef?.getPerformanceTier?.() ?? 'high',
        },

        // v8.0 Remote GPU
        remoteGPU: captureRemoteGPUState(),
    };
    return state;
}

function captureRemoteGPUState() {
    const ip = document.getElementById('gpu-ip')?.value?.trim() || '';
    const port = parseInt(document.getElementById('gpu-port')?.value) || 8124;
    const rgpu = engineRef?.getRemoteGPUModule?.();
    return {
        ip,
        port,
        wasConnected: rgpu?.isConnected?.() ?? false,
    };
}

function captureUIState() {
    return {
        grid: document.getElementById('grid-toggle')?.checked ?? true,
        autoRotate: document.getElementById('autorotate-toggle')?.checked ?? false,
        rotateSpeed: parseFloat(document.getElementById('rotate-speed-slider')?.value ?? 1),
        curvature: document.getElementById('curvature-toggle')?.checked ?? false,
        displayMode: document.querySelector('input[name="display-mode"]:checked')?.value ?? 'solid',
        background: engineRef?.getBackgroundType?.() ?? 'off',
        flySpeed: parseFloat(document.getElementById('fly-speed-slider')?.value ?? 2),
    };
}

// --- Restore State ---

export function applyState(state) {
    if (!state) return;

    // Manifold type + params
    if (state.manifold && engineRef) {
        const select = document.getElementById('manifold-select');
        if (select) select.value = state.manifold;
        if (state.params) engineRef.setCurrentParams(state.params);
        engineRef.loadManifold(state.manifold);
    }

    // Module states
    if (state.colors && colorsModule && colorsModule.setState) colorsModule.setState(state.colors);
    if (state.postprocessing && postprocessingModule && postprocessingModule.setState) postprocessingModule.setState(state.postprocessing);
    if (state.animation && animationModule && animationModule.setState) animationModule.setState(state.animation);
    if (state.audio && audioModule && audioModule.setState) audioModule.setState(state.audio);
    if (state.reactivity && reactivityModule && reactivityModule.setState) reactivityModule.setState(state.reactivity);
    if (state.lfo && lfoModule && lfoModule.setState) lfoModule.setState(state.lfo);
    if (state.journey && journeyModule && journeyModule.setState) journeyModule.setState(state.journey);

    // UI state
    if (state.ui) applyUIState(state.ui);

    // v7.0 Multi-Light System (optional — missing = legacy mode)
    if (state.lights !== undefined && lightsModule) {
        lightsModule.setState(state.lights);
    } else if (lightsModule) {
        // Old preset: disable multi-light, ensure legacy mode
        lightsModule.enable(false);
    }

    // v7.0 Projection (optional — missing = perspective)
    if (state.projection !== undefined && projectionModule) {
        projectionModule.setState(state.projection);
    } else if (projectionModule) {
        projectionModule.setMode(0); // perspective default
    }

    // v7.0 Path Tracing (optional — missing = off)
    if (state.pathTracing !== undefined && engineRef?.enablePathTracing) {
        engineRef.enablePathTracing(state.pathTracing.enabled ?? false);
    } else if (engineRef?.enablePathTracing) {
        engineRef.enablePathTracing(false);
    }

    // v7.0 Compositor (optional — missing = off)
    if (state.compositor !== undefined && compositorModule) {
        compositorModule.setState(state.compositor);
    } else if (compositorModule) {
        compositorModule.enable(false);
    }

    // v7.0 Performance Tier (optional — missing = auto)
    if (state.performanceTier !== undefined && engineRef?.setPerformanceTierLock) {
        if (state.performanceTier.locked) {
            engineRef.setPerformanceTierLock(state.performanceTier.tier);
        } else {
            engineRef.setPerformanceTierLock(null);
        }
    }

    // v8.0 Remote GPU (optional — restore IP/port, auto-reconnect if was connected)
    if (state.remoteGPU) {
        const ipInput = document.getElementById('gpu-ip');
        const portInput = document.getElementById('gpu-port');
        if (ipInput && state.remoteGPU.ip) ipInput.value = state.remoteGPU.ip;
        if (portInput && state.remoteGPU.port) portInput.value = state.remoteGPU.port;
        // Auto-reconnect if the preset was saved while connected
        if (state.remoteGPU.wasConnected && state.remoteGPU.ip) {
            const rgpu = engineRef?.getRemoteGPUModule?.();
            if (rgpu && !rgpu.isConnected()) {
                rgpu.connect(`ws://${state.remoteGPU.ip}:${state.remoteGPU.port}/ws`);
            }
        }
    }

    // Sync UI controls with loaded module state
    syncAudioUI(state.audio);

    // Sync post-processing UI sliders
    syncPostUI(state.postprocessing);

    // Sync color UI
    syncColorUI(state.colors);
}

function applyUIState(ui) {
    const gridToggle = document.getElementById('grid-toggle');
    const autorotateToggle = document.getElementById('autorotate-toggle');
    const rotateSpeedSlider = document.getElementById('rotate-speed-slider');
    const curvatureToggle = document.getElementById('curvature-toggle');

    if (gridToggle && ui.grid !== undefined) {
        gridToggle.checked = ui.grid;
        gridToggle.dispatchEvent(new Event('change'));
    }
    if (autorotateToggle && ui.autoRotate !== undefined) {
        autorotateToggle.checked = ui.autoRotate;
        autorotateToggle.dispatchEvent(new Event('change'));
    }
    if (rotateSpeedSlider && ui.rotateSpeed !== undefined) {
        rotateSpeedSlider.value = ui.rotateSpeed;
    }
    if (curvatureToggle && ui.curvature !== undefined) {
        curvatureToggle.checked = ui.curvature;
        curvatureToggle.dispatchEvent(new Event('change'));
    }
    if (ui.displayMode) {
        const radio = document.querySelector(`input[name="display-mode"][value="${ui.displayMode}"]`);
        if (radio) { radio.checked = true; radio.dispatchEvent(new Event('change')); }
    }
    // Background type (with backward compat for old nebula: true/false presets)
    if (ui.background !== undefined) {
        if (engineRef && engineRef.setBackground) engineRef.setBackground(ui.background);
        // Sync UI grid selection
        const grid = document.getElementById('background-grid');
        if (grid) {
            grid.querySelectorAll('.bg-swatch').forEach(s => {
                s.classList.toggle('active', s.dataset.bg === ui.background);
            });
        }
    } else if (ui.nebula !== undefined) {
        // Old preset format: nebula: true → 'nebula', false → 'off'
        const bgType = ui.nebula ? 'nebula' : 'off';
        if (engineRef && engineRef.setBackground) engineRef.setBackground(bgType);
        const grid = document.getElementById('background-grid');
        if (grid) {
            grid.querySelectorAll('.bg-swatch').forEach(s => {
                s.classList.toggle('active', s.dataset.bg === bgType);
            });
        }
    }
    // Fly speed
    const flySlider = document.getElementById('fly-speed-slider');
    const flyValue = document.getElementById('fly-speed-value');
    if (flySlider && ui.flySpeed !== undefined) {
        flySlider.value = ui.flySpeed;
        if (flyValue) flyValue.textContent = parseFloat(ui.flySpeed).toFixed(1);
        flySlider.dispatchEvent(new Event('input'));
    }
}

// --- Sync audio UI sliders when preset is loaded ---
function syncAudioUI(audioState) {
    if (!audioState) return;
    const sensSlider = document.getElementById('audio-sensitivity-slider');
    const sensValue = document.getElementById('audio-sensitivity-value');
    if (sensSlider && audioState.sensitivity !== undefined) {
        sensSlider.value = audioState.sensitivity;
        if (sensValue) sensValue.textContent = parseFloat(audioState.sensitivity).toFixed(1);
    }
    const bpmSlider = document.getElementById('bpm-slider');
    const bpmValue = document.getElementById('bpm-value');
    if (bpmSlider && audioState.bpm !== undefined) {
        bpmSlider.value = audioState.bpm;
        if (bpmValue) bpmValue.textContent = audioState.bpm;
    }
    const reactiveToggle = document.getElementById('audio-reactive-toggle');
    if (reactiveToggle && audioState.reactive !== undefined) {
        reactiveToggle.checked = audioState.reactive;
    }
    // Reactivity enabled toggle
    const reactEnabledToggle = document.getElementById('react-enabled-toggle');
    if (reactEnabledToggle && reactivityModule) {
        reactEnabledToggle.checked = reactivityModule.isEnabled();
    }
    // LFO enabled toggle
    const lfoToggle = document.getElementById('lfo-enabled-toggle');
    if (lfoToggle && lfoModule) {
        lfoToggle.checked = lfoModule.isEnabled();
    }
    // Journey enabled toggle
    const journeyToggle = document.getElementById('journey-enabled-toggle');
    if (journeyToggle && journeyModule) {
        journeyToggle.checked = journeyModule.isEnabled();
    }
    // Journey preset selector
    const journeySelect = document.getElementById('journey-preset-select');
    if (journeySelect && journeyModule) {
        journeySelect.value = journeyModule.getActiveJourney() || '';
    }
}

function syncPostUI(postState) {
    if (!postState) return;
    const bloomToggle = document.getElementById('bloom-toggle');
    const bloomControls = document.getElementById('bloom-controls');
    const bloomSlider = document.getElementById('bloom-strength-slider');
    const bloomValue = document.getElementById('bloom-strength-value');
    if (bloomToggle && postState.bloom !== undefined) {
        bloomToggle.checked = postState.bloom;
        if (bloomControls) bloomControls.style.display = postState.bloom ? 'block' : 'none';
    }
    if (bloomSlider && postState.bloomStrength !== undefined) {
        bloomSlider.value = postState.bloomStrength;
        if (bloomValue) bloomValue.textContent = parseFloat(postState.bloomStrength).toFixed(1);
    }
    const chromaticToggle = document.getElementById('chromatic-toggle');
    const chromaticControls = document.getElementById('chromatic-controls');
    const chromaticSlider = document.getElementById('chromatic-amount-slider');
    const chromaticValue = document.getElementById('chromatic-amount-value');
    if (chromaticToggle && postState.chromatic !== undefined) {
        chromaticToggle.checked = postState.chromatic;
        if (chromaticControls) chromaticControls.style.display = postState.chromatic ? 'block' : 'none';
    }
    if (chromaticSlider && postState.chromaticAmount !== undefined) {
        chromaticSlider.value = postState.chromaticAmount;
        if (chromaticValue) chromaticValue.textContent = parseFloat(postState.chromaticAmount).toFixed(3);
    }
    const grainToggle = document.getElementById('grain-toggle');
    const grainControls = document.getElementById('grain-controls');
    const grainSlider = document.getElementById('grain-intensity-slider');
    const grainValue = document.getElementById('grain-intensity-value');
    if (grainToggle && postState.grain !== undefined) {
        grainToggle.checked = postState.grain;
        if (grainControls) grainControls.style.display = postState.grain ? 'block' : 'none';
    }
    if (grainSlider && postState.grainIntensity !== undefined) {
        grainSlider.value = postState.grainIntensity;
        if (grainValue) grainValue.textContent = parseFloat(postState.grainIntensity).toFixed(2);
    }
    const dofToggle = document.getElementById('dof-toggle');
    if (dofToggle && postState.dof !== undefined) dofToggle.checked = postState.dof;
}

function syncColorUI(colorState) {
    if (!colorState) return;
    const cycleSlider = document.getElementById('cycle-speed-slider');
    const cycleValue = document.getElementById('cycle-speed-value');
    if (cycleSlider && colorState.cycleSpeed !== undefined) {
        cycleSlider.value = colorState.cycleSpeed;
        if (cycleValue) cycleValue.textContent = parseFloat(colorState.cycleSpeed).toFixed(1);
    }
    // Sync palette swatch active state
    if (colorState.palette) {
        const swatches = document.querySelectorAll('.palette-swatch');
        swatches.forEach(s => {
            s.classList.toggle('active', s.textContent === colorState.palette);
        });
    }
}

// --- URL Hash Sharing ---

export function shareToHash() {
    const state = captureState();
    const json = JSON.stringify(state);
    const encoded = btoa(unescape(encodeURIComponent(json)));
    window.location.hash = 'preset=' + encoded;
    return window.location.href;
}

export function loadFromHash() {
    const hash = window.location.hash;
    if (!hash.startsWith('#preset=')) return false;

    try {
        const encoded = hash.substring(8);
        const json = decodeURIComponent(escape(atob(encoded)));
        const state = JSON.parse(json);
        applyState(state);
        return true;
    } catch (e) {
        console.warn('presets.js: Failed to load preset from URL hash:', e.message);
        return false;
    }
}

// --- Preset API ---

export async function fetchPresets() {
    try {
        const resp = await fetch('/api/presets');
        const data = await resp.json();
        presets = data.presets || [];
        return presets;
    } catch (e) {
        console.warn('presets.js: Failed to fetch presets:', e.message);
        return [];
    }
}

export async function savePreset(name) {
    const state = captureState();
    state.name = name;

    try {
        const resp = await fetch('/api/presets', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(state),
        });
        const result = await resp.json();
        if (resp.ok) {
            await fetchPresets();
        }
        return result;
    } catch (e) {
        console.warn('presets.js: Failed to save preset:', e.message);
        return { error: e.message };
    }
}

export async function loadPreset(name) {
    try {
        const resp = await fetch(`/api/presets/${encodeURIComponent(name)}`);
        if (!resp.ok) return false;
        const state = await resp.json();
        applyState(state);
        return true;
    } catch (e) {
        console.warn('presets.js: Failed to load preset:', e.message);
        return false;
    }
}

export async function deletePreset(name) {
    try {
        const resp = await fetch(`/api/presets/${encodeURIComponent(name)}`, { method: 'DELETE' });
        if (resp.ok) await fetchPresets();
        return resp.ok;
    } catch (e) {
        return false;
    }
}

// --- Load Preset by Index (for keyboard shortcuts 1-9) ---

export function loadPresetByIndex(index) {
    if (index >= 0 && index < presets.length) {
        applyState(presets[index]);
    }
}

// --- 12 Curated Built-in Presets ---

const BUILTIN_PRESETS = [
    {
        name: 'Cosmic Mandelbulb',
        builtin: true,
        manifold: 'mandelbulb',
        params: { power: 8 },
        colors: { palette: 'Neon Plasma', cycleSpeed: 1.5 },
        postprocessing: { bloom: true, bloomStrength: 0.7, chromatic: true, chromaticAmount: 0.008, grain: false, dof: false },
        audio: { sensitivity: 1.2, reactive: true, bpm: 140 },
        lfo: { enabled: true, lfos: [
            { target: 'fractal.power', waveform: 'sine', period: 45, amplitude: 0.15, phase: 0, audioModPeriod: 0 },
            { target: 'bloom.strength', waveform: 'sine', period: 20, amplitude: 0.08, phase: 0.3, audioModPeriod: 0 },
        ]},
        ui: { grid: false, autoRotate: true, rotateSpeed: 0.8, background: 'off', flySpeed: 2.0 },
    },
    {
        name: 'Deep Sea Julia',
        builtin: true,
        manifold: 'julia3d',
        params: { juliaC_x: -0.4, juliaC_y: 0.6, juliaC_z: 0.2, juliaC_w: -0.3 },
        colors: { palette: 'Deep Ocean', cycleSpeed: 0.8 },
        postprocessing: { bloom: true, bloomStrength: 0.6, chromatic: false, grain: false, dof: true },
        audio: { sensitivity: 0.8, reactive: true, bpm: 120 },
        lfo: { enabled: true, lfos: [
            { target: 'fractal.juliaC_x', waveform: 'sine', period: 30, amplitude: 0.12, phase: 0, audioModPeriod: 0 },
            { target: 'fractal.juliaC_y', waveform: 'sine', period: 40, amplitude: 0.1, phase: 0.5, audioModPeriod: 0 },
            { target: 'bloom.strength', waveform: 'sine', period: 25, amplitude: 0.08, phase: 0.25, audioModPeriod: 0 },
        ]},
        ui: { grid: false, autoRotate: true, rotateSpeed: 0.5, background: 'off', flySpeed: 1.5 },
    },
    {
        name: 'Solar Mandelbox',
        builtin: true,
        manifold: 'mandelbox',
        params: { scale: 2.0, minRadius: 0.5, fixedRadius: 1.0 },
        colors: { palette: 'Solar Flare', cycleSpeed: 2.0 },
        postprocessing: { bloom: true, bloomStrength: 0.9, chromatic: true, chromaticAmount: 0.012, grain: true, grainIntensity: 0.08, dof: false },
        audio: { sensitivity: 1.5, reactive: true, bpm: 140 },
        lfo: { enabled: true, lfos: [
            { target: 'fractal.scale', waveform: 'sine', period: 50, amplitude: 0.15, phase: 0, audioModPeriod: 0 },
            { target: 'fractal.minRadius', waveform: 'sine', period: 35, amplitude: 0.1, phase: 0.3, audioModPeriod: 0 },
        ]},
        ui: { grid: false, autoRotate: true, rotateSpeed: 1.2, background: 'off', flySpeed: 2.0 },
    },
    {
        name: 'Acid Klein Bottle',
        builtin: true,
        manifold: 'klein_bottle',
        params: {},
        colors: { palette: 'Acid Rain', cycleSpeed: 3.0 },
        postprocessing: { bloom: true, bloomStrength: 1.0, chromatic: true, chromaticAmount: 0.015, grain: false, dof: false },
        audio: { sensitivity: 1.3, reactive: true, bpm: 150 },
        lfo: { enabled: true, lfos: [
            { target: 'bloom.strength', waveform: 'sine', period: 15, amplitude: 0.1, phase: 0, audioModPeriod: 0 },
            { target: 'chromatic.amount', waveform: 'sine', period: 25, amplitude: 0.08, phase: 0.5, audioModPeriod: 0 },
        ]},
        ui: { grid: false, autoRotate: true, rotateSpeed: 1.5, displayMode: 'parametric', background: 'off', flySpeed: 2.0 },
    },
    {
        name: 'Void Torus',
        builtin: true,
        manifold: 'torus',
        params: {},
        colors: { palette: 'Void Walker', cycleSpeed: 0.3 },
        postprocessing: { bloom: true, bloomStrength: 0.3, chromatic: false, grain: true, grainIntensity: 0.20, dof: true },
        audio: { sensitivity: 0.6, reactive: true, bpm: 100 },
        lfo: { enabled: true, lfos: [
            { target: 'bloom.strength', waveform: 'sine', period: 30, amplitude: 0.08, phase: 0, audioModPeriod: 0 },
            { target: 'grain.intensity', waveform: 'sine', period: 45, amplitude: 0.06, phase: 0.3, audioModPeriod: 0 },
        ]},
        ui: { grid: false, autoRotate: true, rotateSpeed: 0.3, background: 'nebula', flySpeed: 1.5 },
    },
    {
        name: 'Electric Mobius',
        builtin: true,
        manifold: 'mobius_strip',
        params: {},
        colors: { palette: 'Electric Dream', cycleSpeed: 2.5 },
        postprocessing: { bloom: true, bloomStrength: 0.8, chromatic: true, chromaticAmount: 0.010, grain: false, dof: false },
        audio: { sensitivity: 1.0, reactive: true, bpm: 140 },
        lfo: { enabled: true, lfos: [
            { target: 'chromatic.amount', waveform: 'sine', period: 18, amplitude: 0.1, phase: 0, audioModPeriod: 0 },
        ]},
        ui: { grid: true, autoRotate: true, rotateSpeed: 2.0, displayMode: 'wireframe', background: 'off', flySpeed: 2.0 },
    },
    {
        name: 'Aurora Sphere',
        builtin: true,
        manifold: 'sphere',
        params: {},
        colors: { palette: 'Aurora Borealis', cycleSpeed: 1.0 },
        postprocessing: { bloom: true, bloomStrength: 0.5, chromatic: false, grain: false, dof: false },
        audio: { sensitivity: 1.0, reactive: true, bpm: 120 },
        lfo: { enabled: true, lfos: [
            { target: 'bloom.strength', waveform: 'sine', period: 20, amplitude: 0.1, phase: 0, audioModPeriod: 0 },
            { target: 'color.cycleSpeed', waveform: 'sine', period: 35, amplitude: 0.1, phase: 0.25, audioModPeriod: 0 },
        ]},
        ui: { grid: false, autoRotate: true, rotateSpeed: 0.6, curvature: true, background: 'off', flySpeed: 2.0 },
    },
    {
        name: 'Cosmic Dust Menger',
        builtin: true,
        manifold: 'menger_sponge',
        params: {},
        colors: { palette: 'Cosmic Dust', cycleSpeed: 1.8 },
        postprocessing: { bloom: true, bloomStrength: 0.6, chromatic: true, chromaticAmount: 0.006, grain: true, grainIntensity: 0.10, dof: false },
        audio: { sensitivity: 1.0, reactive: true, bpm: 130 },
        lfo: { enabled: true, lfos: [
            { target: 'bloom.strength', waveform: 'sine', period: 22, amplitude: 0.12, phase: 0, audioModPeriod: 0 },
        ]},
        ui: { grid: false, autoRotate: true, rotateSpeed: 0.7, displayMode: 'parametric', background: 'off', flySpeed: 2.0 },
    },
    {
        name: 'Neon Sierpinski',
        builtin: true,
        manifold: 'sierpinski_tetrahedron',
        params: {},
        colors: { palette: 'Neon Plasma', cycleSpeed: 4.0 },
        postprocessing: { bloom: true, bloomStrength: 1.2, chromatic: true, chromaticAmount: 0.020, grain: false, dof: false },
        audio: { sensitivity: 1.5, reactive: true, bpm: 150 },
        lfo: { enabled: true, lfos: [
            { target: 'bloom.strength', waveform: 'saw', period: 12, amplitude: 0.12, phase: 0, audioModPeriod: 0.4 },
            { target: 'chromatic.amount', waveform: 'sine', period: 18, amplitude: 0.1, phase: 0.5, audioModPeriod: 0 },
        ]},
        ui: { grid: false, autoRotate: true, rotateSpeed: 3.0, background: 'off', flySpeed: 3.0 },
    },
    {
        name: 'Hyperbolic Dream',
        builtin: true,
        manifold: 'hyperbolic_paraboloid',
        params: {},
        colors: { palette: 'Electric Dream', cycleSpeed: 1.2 },
        postprocessing: { bloom: true, bloomStrength: 0.5, chromatic: false, grain: false, dof: true },
        audio: { sensitivity: 0.8, reactive: true, bpm: 110 },
        lfo: { enabled: true, lfos: [
            { target: 'bloom.strength', waveform: 'sine', period: 30, amplitude: 0.08, phase: 0, audioModPeriod: 0 },
        ]},
        ui: { grid: true, autoRotate: true, rotateSpeed: 0.4, displayMode: 'parametric', background: 'off', flySpeed: 2.0 },
    },
    {
        name: 'Fractal Torus Pulse',
        builtin: true,
        manifold: 'fractal_torus',
        params: {},
        colors: { palette: 'Solar Flare', cycleSpeed: 3.5 },
        postprocessing: { bloom: true, bloomStrength: 0.8, chromatic: true, chromaticAmount: 0.018, grain: true, grainIntensity: 0.05, dof: false },
        audio: { sensitivity: 1.4, reactive: true, bpm: 140 },
        lfo: { enabled: true, lfos: [
            { target: 'bloom.strength', waveform: 'saw', period: 10, amplitude: 0.12, phase: 0, audioModPeriod: 0.5 },
            { target: 'color.cycleSpeed', waveform: 'triangle', period: 15, amplitude: 0.15, phase: 0.3, audioModPeriod: 0 },
        ]},
        ui: { grid: false, autoRotate: true, rotateSpeed: 2.5, background: 'off', flySpeed: 2.5 },
    },
    {
        name: 'Minimal Catenoid',
        builtin: true,
        manifold: 'catenoid',
        params: {},
        colors: { palette: 'Aurora Borealis', cycleSpeed: 0.5 },
        postprocessing: { bloom: false, chromatic: false, grain: false, dof: false },
        audio: { sensitivity: 0.5, reactive: false, bpm: 120 },
        ui: { grid: true, autoRotate: true, rotateSpeed: 0.3, curvature: true, background: 'off', flySpeed: 2.0 },
    },
];

// --- State (for meta-serialization) ---

export function getState() {
    return { currentPreset: null };
}

export function setState(state) {
    // No-op — presets don't have persistent state beyond the preset list
}

// --- Initialization ---

export async function init() {
    // Load presets from API and merge with builtins
    const apiPresets = await fetchPresets();
    const apiNames = new Set(apiPresets.map(p => p.name));

    // Add builtins that aren't already in the API list
    for (const bp of BUILTIN_PRESETS) {
        if (!apiNames.has(bp.name)) {
            presets.unshift(bp);
        }
    }

    // Check URL hash for shared preset
    loadFromHash();

    // Listen for hash changes (shared links)
    window.addEventListener('hashchange', () => loadFromHash());

    // Wire global preset loader for keyboard shortcuts
    window._loadPresetByIndex = loadPresetByIndex;
}
