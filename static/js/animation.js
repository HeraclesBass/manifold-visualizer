/**
 * animation.js — Keyframe animation timeline with interpolation.
 * Supports linear and cubic bezier easing, play/pause/seek/loop.
 * Drives manifold parameters, camera, and effects over time.
 */

// --- Easing Functions ---

function linear(t) { return t; }

function easeInCubic(t) { return t * t * t; }

function easeOutCubic(t) { const u = 1 - t; return 1 - u * u * u; }

function easeInOutCubic(t) {
    return t < 0.5
        ? 4 * t * t * t
        : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

const EASINGS = {
    'linear': linear,
    'ease-in': easeInCubic,
    'ease-out': easeOutCubic,
    'ease-in-out': easeInOutCubic,
};

// --- Timeline State ---

let playing = false;
let currentTime = 0;
let duration = 30;
let looping = true;

/** @type {Array<{time: number, paramName: string, value: number, easing: string}>} */
let keyframes = [];

/** @type {Map<string, function>} */
const paramHandlers = new Map();

// UI element refs
let timelineSlider = null;
let timeValueEl = null;

// --- Keyframe Management ---

/**
 * Add a keyframe to the timeline.
 * @param {number} time — time in seconds
 * @param {string} paramName — parameter to animate
 * @param {number} value — target value at this time
 * @param {string} [easing='linear'] — easing function name
 */
export function addKeyframe(time, paramName, value, easing = 'linear') {
    keyframes.push({ time, paramName, value, easing });
    keyframes.sort((a, b) => a.time - b.time || a.paramName.localeCompare(b.paramName));
}

/**
 * Remove all keyframes.
 */
export function clearKeyframes() {
    keyframes = [];
}

/**
 * Register a handler for a parameter name.
 * Called with (value) whenever interpolation produces a new value.
 */
export function registerParam(name, handler) {
    paramHandlers.set(name, handler);
}

// --- Interpolation ---

/**
 * Get the interpolated value for a parameter at the given time.
 * Finds the two surrounding keyframes and interpolates between them.
 */
function interpolateParam(paramName, time) {
    // Get all keyframes for this param, sorted by time
    const paramKfs = keyframes.filter(k => k.paramName === paramName);
    if (paramKfs.length === 0) return null;
    if (paramKfs.length === 1) return paramKfs[0].value;

    // Before first keyframe
    if (time <= paramKfs[0].time) return paramKfs[0].value;
    // After last keyframe
    if (time >= paramKfs[paramKfs.length - 1].time) return paramKfs[paramKfs.length - 1].value;

    // Find surrounding keyframes
    let kfA = paramKfs[0], kfB = paramKfs[1];
    for (let i = 0; i < paramKfs.length - 1; i++) {
        if (paramKfs[i].time <= time && paramKfs[i + 1].time >= time) {
            kfA = paramKfs[i];
            kfB = paramKfs[i + 1];
            break;
        }
    }

    // Normalized time between keyframes
    const span = kfB.time - kfA.time;
    if (span <= 0) return kfA.value;
    const t = (time - kfA.time) / span;

    // Apply easing
    const easingFn = EASINGS[kfB.easing] || linear;
    const easedT = easingFn(t);

    // Linear interpolation of values
    return kfA.value + (kfB.value - kfA.value) * easedT;
}

// --- Playback Controls ---

export function play() {
    playing = true;
    const playBtn = document.getElementById('anim-play-btn');
    const pauseBtn = document.getElementById('anim-pause-btn');
    if (playBtn) playBtn.classList.add('active');
    if (pauseBtn) pauseBtn.classList.remove('active');
}

export function pause() {
    playing = false;
    const playBtn = document.getElementById('anim-play-btn');
    const pauseBtn = document.getElementById('anim-pause-btn');
    if (playBtn) playBtn.classList.remove('active');
    if (pauseBtn) pauseBtn.classList.add('active');
}

export function reset() {
    currentTime = 0;
    updateSlider();
}

export function seek(time) {
    currentTime = Math.max(0, Math.min(duration, time));
    applyKeyframes();
    updateSlider();
}

export function setDuration(dur) {
    duration = Math.max(1, dur);
    if (timelineSlider) timelineSlider.max = duration;
    if (currentTime > duration) currentTime = duration;
}

export function setLooping(on) { looping = on; }

export function isPlaying() { return playing; }
export function getCurrentTime() { return currentTime; }
export function getDuration() { return duration; }

// --- Apply all keyframes at current time ---

function applyKeyframes() {
    // Collect unique param names
    const params = new Set(keyframes.map(k => k.paramName));
    for (const paramName of params) {
        const value = interpolateParam(paramName, currentTime);
        if (value !== null) {
            const handler = paramHandlers.get(paramName);
            if (handler) handler(value);
        }
    }
}

// --- Update Slider UI ---

function updateSlider() {
    if (timelineSlider) timelineSlider.value = currentTime;
    if (timeValueEl) timeValueEl.textContent = currentTime.toFixed(1);
}

// --- Per-Frame Update ---

export function update(dt) {
    if (!playing) return;

    currentTime += dt;

    if (currentTime >= duration) {
        if (looping) {
            currentTime = currentTime % duration;
        } else {
            currentTime = duration;
            pause();
        }
    }

    applyKeyframes();
    updateSlider();
}

// --- State (for presets) ---

export function getState() {
    return {
        playing,
        currentTime,
        duration,
        looping,
        keyframes: keyframes.map(k => ({ ...k })),
    };
}

export function setState(state) {
    if (state.duration !== undefined) setDuration(state.duration);
    if (state.looping !== undefined) setLooping(state.looping);
    if (state.keyframes) {
        keyframes = state.keyframes.map(k => ({ ...k }));
        keyframes.sort((a, b) => a.time - b.time);
    }
    if (state.currentTime !== undefined) seek(state.currentTime);
    if (state.playing) play(); else pause();
}

// --- Initialization ---

export function init() {
    // Wire UI elements
    timelineSlider = document.getElementById('anim-timeline-slider');
    timeValueEl = document.getElementById('anim-time-value');
    const durationSlider = document.getElementById('anim-duration-slider');
    const durationValue = document.getElementById('anim-duration-value');
    const loopToggle = document.getElementById('anim-loop-toggle');

    const playBtn = document.getElementById('anim-play-btn');
    const pauseBtn = document.getElementById('anim-pause-btn');
    const resetBtn = document.getElementById('anim-reset-btn');

    if (playBtn) playBtn.addEventListener('click', play);
    if (pauseBtn) pauseBtn.addEventListener('click', pause);
    if (resetBtn) resetBtn.addEventListener('click', reset);

    if (timelineSlider) {
        timelineSlider.max = duration;
        timelineSlider.addEventListener('input', () => {
            const t = parseFloat(timelineSlider.value);
            if (timeValueEl) timeValueEl.textContent = t.toFixed(1);
            seek(t);
        });
    }

    if (durationSlider) {
        durationSlider.addEventListener('input', () => {
            const d = parseInt(durationSlider.value);
            if (durationValue) durationValue.textContent = d;
        });
        durationSlider.addEventListener('change', () => {
            setDuration(parseInt(durationSlider.value));
        });
    }

    if (loopToggle) {
        loopToggle.addEventListener('change', () => setLooping(loopToggle.checked));
    }

    // Load default animation sequence
    loadDefaultKeyframes();
}

// --- Built-in Animation Paths ---

const ANIMATION_PATHS = {
    'Default': () => {
        setDuration(30);
        addKeyframe(0,  'colorCycleSpeed', 0.5, 'linear');
        addKeyframe(10, 'colorCycleSpeed', 3.0, 'ease-in-out');
        addKeyframe(20, 'colorCycleSpeed', 1.0, 'ease-out');
        addKeyframe(30, 'colorCycleSpeed', 0.5, 'ease-in-out');
        addKeyframe(0,  'bloomStrength', 0.5, 'linear');
        addKeyframe(8,  'bloomStrength', 2.0, 'ease-in');
        addKeyframe(15, 'bloomStrength', 0.3, 'ease-out');
        addKeyframe(22, 'bloomStrength', 1.5, 'ease-in-out');
        addKeyframe(30, 'bloomStrength', 0.5, 'ease-out');
        addKeyframe(0,  'rotationSpeed', 1.0, 'linear');
        addKeyframe(15, 'rotationSpeed', 3.0, 'ease-in-out');
        addKeyframe(30, 'rotationSpeed', 1.0, 'ease-in-out');
        addKeyframe(0,  'chromaticAmount', 0.002, 'linear');
        addKeyframe(12, 'chromaticAmount', 0.015, 'ease-in');
        addKeyframe(18, 'chromaticAmount', 0.003, 'ease-out');
        addKeyframe(25, 'chromaticAmount', 0.020, 'ease-in');
        addKeyframe(30, 'chromaticAmount', 0.002, 'ease-out');
    },
    'Mandelbulb Descent': () => {
        setDuration(40);
        // Slow power morph from 8 → 3 → 12, blooming crescendo
        addKeyframe(0,  'fractalPower', 8.0, 'linear');
        addKeyframe(15, 'fractalPower', 3.0, 'ease-in-out');
        addKeyframe(30, 'fractalPower', 12.0, 'ease-in-out');
        addKeyframe(40, 'fractalPower', 8.0, 'ease-out');
        addKeyframe(0,  'bloomStrength', 0.3, 'linear');
        addKeyframe(10, 'bloomStrength', 1.2, 'ease-in');
        addKeyframe(25, 'bloomStrength', 0.4, 'ease-out');
        addKeyframe(35, 'bloomStrength', 1.5, 'ease-in');
        addKeyframe(40, 'bloomStrength', 0.3, 'ease-out');
        addKeyframe(0,  'rotationSpeed', 0.5, 'linear');
        addKeyframe(20, 'rotationSpeed', 2.5, 'ease-in-out');
        addKeyframe(40, 'rotationSpeed', 0.5, 'ease-in-out');
        addKeyframe(0,  'colorCycleSpeed', 0.3, 'linear');
        addKeyframe(20, 'colorCycleSpeed', 2.0, 'ease-in-out');
        addKeyframe(40, 'colorCycleSpeed', 0.3, 'ease-in-out');
    },
    'Mandelbox Cathedral': () => {
        setDuration(45);
        // Scale oscillation between architectural modes
        addKeyframe(0,  'fractalScale', -2.0, 'linear');
        addKeyframe(15, 'fractalScale', 2.5, 'ease-in-out');
        addKeyframe(30, 'fractalScale', -1.5, 'ease-in-out');
        addKeyframe(45, 'fractalScale', -2.0, 'ease-out');
        addKeyframe(0,  'bloomStrength', 0.4, 'linear');
        addKeyframe(12, 'bloomStrength', 1.5, 'ease-in');
        addKeyframe(22, 'bloomStrength', 0.2, 'ease-out');
        addKeyframe(35, 'bloomStrength', 1.2, 'ease-in');
        addKeyframe(45, 'bloomStrength', 0.4, 'ease-out');
        addKeyframe(0,  'rotationSpeed', 0.8, 'linear');
        addKeyframe(22, 'rotationSpeed', 2.0, 'ease-in-out');
        addKeyframe(45, 'rotationSpeed', 0.8, 'ease-in-out');
        addKeyframe(0,  'chromaticAmount', 0.003, 'linear');
        addKeyframe(15, 'chromaticAmount', 0.020, 'ease-in');
        addKeyframe(30, 'chromaticAmount', 0.003, 'ease-out');
        addKeyframe(45, 'chromaticAmount', 0.003, 'ease-out');
    },
    'Julia Metamorphosis': () => {
        setDuration(50);
        // Julia C-constant exploration
        addKeyframe(0,  'juliaC_x', -0.4, 'linear');
        addKeyframe(12, 'juliaC_x', 0.3, 'ease-in-out');
        addKeyframe(25, 'juliaC_x', -0.8, 'ease-in-out');
        addKeyframe(38, 'juliaC_x', 0.1, 'ease-in-out');
        addKeyframe(50, 'juliaC_x', -0.4, 'ease-out');
        addKeyframe(0,  'juliaC_y', 0.6, 'linear');
        addKeyframe(15, 'juliaC_y', -0.3, 'ease-in-out');
        addKeyframe(30, 'juliaC_y', 0.8, 'ease-in-out');
        addKeyframe(50, 'juliaC_y', 0.6, 'ease-out');
        addKeyframe(0,  'bloomStrength', 0.5, 'linear');
        addKeyframe(18, 'bloomStrength', 1.3, 'ease-in');
        addKeyframe(35, 'bloomStrength', 0.4, 'ease-out');
        addKeyframe(50, 'bloomStrength', 0.5, 'ease-out');
        addKeyframe(0,  'colorCycleSpeed', 0.5, 'linear');
        addKeyframe(25, 'colorCycleSpeed', 3.0, 'ease-in-out');
        addKeyframe(50, 'colorCycleSpeed', 0.5, 'ease-in-out');
    },
    'Fractal Zoom': () => {
        setDuration(35);
        // Dramatic zoom effect via focal length + bloom + chromatic
        addKeyframe(0,  'focalLength', 1.5, 'linear');
        addKeyframe(10, 'focalLength', 3.0, 'ease-in');
        addKeyframe(20, 'focalLength', 0.8, 'ease-out');
        addKeyframe(30, 'focalLength', 2.5, 'ease-in');
        addKeyframe(35, 'focalLength', 1.5, 'ease-out');
        addKeyframe(0,  'bloomStrength', 0.3, 'linear');
        addKeyframe(8,  'bloomStrength', 1.8, 'ease-in');
        addKeyframe(18, 'bloomStrength', 0.2, 'ease-out');
        addKeyframe(28, 'bloomStrength', 1.5, 'ease-in');
        addKeyframe(35, 'bloomStrength', 0.3, 'ease-out');
        addKeyframe(0,  'chromaticAmount', 0.002, 'linear');
        addKeyframe(10, 'chromaticAmount', 0.025, 'ease-in');
        addKeyframe(20, 'chromaticAmount', 0.002, 'ease-out');
        addKeyframe(35, 'chromaticAmount', 0.002, 'linear');
        addKeyframe(0,  'rotationSpeed', 1.0, 'linear');
        addKeyframe(17, 'rotationSpeed', 3.5, 'ease-in-out');
        addKeyframe(35, 'rotationSpeed', 1.0, 'ease-in-out');
    },
};

export function getPathNames() { return Object.keys(ANIMATION_PATHS); }

export function loadPath(name) {
    const path = ANIMATION_PATHS[name];
    if (!path) return false;
    clearKeyframes();
    path();
    return true;
}

// --- Default Animation Sequence ---

function loadDefaultKeyframes() {
    loadPath('Default');
}
