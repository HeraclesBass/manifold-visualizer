/**
 * live.js — Live performance module for SuperCollider integration.
 *
 * Turns the visualizer into a music performance instrument:
 * - Trigger SuperCollider synths via Flask proxy → OSC
 * - Control drum pattern sequencer
 * - Keyboard instrument mapping
 * - Auto-trigger system for reactivity binding targets
 */

// --- Synth Trigger API ---

const SYNTH_MAP = {
    kick:    { synth: 'dubKick',       params: { amp: 0.6 } },
    snare:   { synth: 'dubSnare',      params: { amp: 0.5 } },
    hat:     { synth: 'dubHat',        params: { amp: 0.3 } },
    drop:    { synth: 'dubKick',       params: { amp: 0.9 } },
    impact:  { synth: 'impact',        params: { amp: 0.4 } },
    riser:   { synth: 'riser',         params: { dur: 4, amp: 0.4 } },
    sweep:   { synth: 'fxSweep',       params: { amp: 0.4 } },
};

const BASS_SYNTH_MAP = {
    classic: 'wobbleClassic',
    growl:   'wobbleGrowl',
    fm:      'fmBassClassic',
    neuro:   'neuroReese',
    riddim:  'riddimBass',
};

// SuperCollider connection state
let scConnected = false;

async function triggerSynth(name, params = {}) {
    try {
        await fetch('/api/live/trigger', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ synth: name, params }),
        });
    } catch (e) {
        // Silent — SC may not be running
    }
}

// --- Instrument shortcuts ---

export async function kick()  { await triggerSynth(SYNTH_MAP.kick.synth, SYNTH_MAP.kick.params); }
export async function snare() { await triggerSynth(SYNTH_MAP.snare.synth, SYNTH_MAP.snare.params); }
export async function hat()   { await triggerSynth(SYNTH_MAP.hat.synth, SYNTH_MAP.hat.params); }
export async function drop()  { await triggerSynth(SYNTH_MAP.drop.synth, SYNTH_MAP.drop.params); }

export async function bass(type = 'classic') {
    const synthName = BASS_SYNTH_MAP[type] || BASS_SYNTH_MAP.classic;
    await triggerSynth(synthName, { freq: 55, amp: 0.5 });
}

export async function riser(duration = 4) {
    await triggerSynth('riser', { dur: duration, amp: 0.4 });
}

export async function fx(type = 'impact') {
    const def = SYNTH_MAP[type] || SYNTH_MAP.impact;
    await triggerSynth(def.synth, def.params);
}

// --- Pattern Sequencer Control ---

let currentPattern = null;

export async function startPattern(name = 'dubstep_classic') {
    try {
        await fetch('/api/live/pattern', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'start', pattern: name }),
        });
        currentPattern = name;
    } catch (e) { /* silent */ }
}

export async function stopPattern() {
    try {
        await fetch('/api/live/pattern', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'stop' }),
        });
        currentPattern = null;
    } catch (e) { /* silent */ }
}

export async function setPatternBPM(bpm) {
    try {
        await fetch('/api/live/pattern', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'bpm', value: bpm }),
        });
    } catch (e) { /* silent */ }
}

export function getCurrentPattern() { return currentPattern; }

// --- Keyboard Instrument Mapping ---

const KEY_MAP = {
    'k': kick,
    's': snare,
    'h': hat,
    'd': drop,
    'x': () => fx('impact'),
    'z': () => bass('classic'),
    'c': () => bass('growl'),
    'v': () => bass('fm'),
    'n': () => bass('neuro'),
};

let liveKeyboardActive = false;

export function setKeyboardActive(on) { liveKeyboardActive = on; }
export function isKeyboardActive() { return liveKeyboardActive; }

export function handleKeyDown(key) {
    if (!liveKeyboardActive) return false;
    const fn = KEY_MAP[key.toLowerCase()];
    if (fn) {
        fn();
        return true; // consumed
    }
    return false;
}

// --- Auto-Trigger (for reactivity binding targets) ---

const autoTriggerState = {};
const AUTO_TRIGGER_COOLDOWN = 200; // ms

export function setAutoTrigger(instrument, value) {
    if (!autoTriggerState[instrument]) {
        autoTriggerState[instrument] = { lastFired: 0 };
    }
    const state = autoTriggerState[instrument];
    const now = performance.now();

    // When value crosses threshold, fire the instrument
    if (value > 0.7 && now - state.lastFired > AUTO_TRIGGER_COOLDOWN) {
        state.lastFired = now;
        if (instrument === 'kick') kick();
        else if (instrument === 'snare') snare();
        else if (instrument === 'hat') hat();
    }
}

// --- SC Health Check ---

export async function checkSCConnection() {
    try {
        const resp = await fetch('/api/live/status');
        const data = await resp.json();
        scConnected = data.connected || false;
        return scConnected;
    } catch (e) {
        scConnected = false;
        return false;
    }
}

export function isSCConnected() { return scConnected; }

// --- State ---

export function getState() {
    return {
        currentPattern,
        liveKeyboardActive,
    };
}

export function setState(state) {
    if (!state) return;
    if (state.liveKeyboardActive !== undefined) liveKeyboardActive = state.liveKeyboardActive;
}

// --- Initialization ---

export function init() {
    // Check SC connection on load (non-blocking)
    checkSCConnection();
}
