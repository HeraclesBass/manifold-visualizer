/**
 * colors.js — Psychedelic palette system with 8 palettes + animation.
 * Uses cosine gradient formula: a + b * cos(2pi * (c*t + d))
 */

// Each palette: { a, b, c, d } as [r, g, b] arrays
const PALETTE_DEFS = {
    'Neon Plasma': {
        a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5],
        c: [1.0, 1.0, 1.0], d: [0.00, 0.33, 0.67],
        preview: ['#ff00ff', '#00ffff', '#ffff00']
    },
    'Aurora Borealis': {
        a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5],
        c: [1.0, 1.0, 0.5], d: [0.80, 0.90, 0.30],
        preview: ['#00ff88', '#0088ff', '#8800ff']
    },
    'Deep Ocean': {
        a: [0.0, 0.2, 0.4], b: [0.3, 0.3, 0.3],
        c: [1.0, 1.0, 1.0], d: [0.00, 0.15, 0.20],
        preview: ['#001a33', '#003366', '#0066aa']
    },
    'Solar Flare': {
        a: [0.5, 0.3, 0.0], b: [0.5, 0.4, 0.3],
        c: [1.0, 0.7, 0.4], d: [0.00, 0.15, 0.20],
        preview: ['#ff4400', '#ff8800', '#ffcc00']
    },
    'Acid Rain': {
        a: [0.2, 0.5, 0.1], b: [0.4, 0.5, 0.3],
        c: [1.5, 1.0, 1.0], d: [0.00, 0.25, 0.50],
        preview: ['#00ff44', '#88ff00', '#44ff88']
    },
    'Cosmic Dust': {
        a: [0.3, 0.2, 0.4], b: [0.4, 0.3, 0.4],
        c: [0.8, 0.8, 0.8], d: [0.20, 0.50, 0.80],
        preview: ['#6633aa', '#aa33cc', '#cc66ff']
    },
    'Electric Dream': {
        a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5],
        c: [2.0, 1.0, 0.0], d: [0.50, 0.20, 0.25],
        preview: ['#ff0066', '#6600ff', '#00ffcc']
    },
    'Void Walker': {
        a: [0.1, 0.1, 0.1], b: [0.3, 0.2, 0.3],
        c: [1.0, 1.0, 1.0], d: [0.00, 0.10, 0.20],
        preview: ['#1a0033', '#330066', '#000033']
    },
};

let currentPalette = 'Neon Plasma';
let cycleSpeed = 1.0;
let cycleOffset = 0.0;
let targetPalette = null;
let transitionProgress = 1.0;
let transitionFrom = null;

// --- GLSL Palette Function ---
export const GLSL_PALETTE = `
vec3 cosinePalette(float t, vec3 a, vec3 b, vec3 c, vec3 d) {
    return a + b * cos(6.28318 * (c * t + d));
}
`;

// --- Get palette list with preview colors ---
export function getPaletteList() {
    return Object.entries(PALETTE_DEFS).map(([name, def]) => ({
        name,
        preview: def.preview
    }));
}

// --- Get palette uniforms for GLSL injection ---
export function getPaletteUniforms(name) {
    const p = PALETTE_DEFS[name] || PALETTE_DEFS['Neon Plasma'];
    return {
        uPaletteA: { value: p.a.slice() },
        uPaletteB: { value: p.b.slice() },
        uPaletteC: { value: p.c.slice() },
        uPaletteD: { value: p.d.slice() },
        uColorOffset: { value: cycleOffset },
    };
}

// --- Get current palette coefficients (with transition interpolation) ---
export function getCurrentCoefficients() {
    const current = PALETTE_DEFS[currentPalette] || PALETTE_DEFS['Neon Plasma'];

    if (transitionProgress < 1.0 && transitionFrom) {
        const from = PALETTE_DEFS[transitionFrom] || current;
        const t = smoothstep(transitionProgress);
        return {
            a: lerp3(from.a, current.a, t),
            b: lerp3(from.b, current.b, t),
            c: lerp3(from.c, current.c, t),
            d: lerp3(from.d, current.d, t),
        };
    }

    return { a: current.a.slice(), b: current.b.slice(), c: current.c.slice(), d: current.d.slice() };
}

// --- Set palette ---
export function setPalette(name) {
    if (!PALETTE_DEFS[name]) return;
    if (name === currentPalette) return;
    transitionFrom = currentPalette;
    currentPalette = name;
    transitionProgress = 0;
}

export function getCurrentPalette() { return currentPalette; }

// --- Cycle speed & offset ---
export function setColorCycleSpeed(speed) { cycleSpeed = speed; }
export function getColorCycleSpeed() { return cycleSpeed; }
export function getCycleOffset() { return cycleOffset; }

// --- Update (called from animation loop) ---
export function update(dt, elapsed) {
    // Update cycle offset
    cycleOffset += dt * cycleSpeed * 0.1;
    if (cycleOffset > 100) cycleOffset -= 100;

    // Update palette transition
    if (transitionProgress < 1.0) {
        transitionProgress = Math.min(1.0, transitionProgress + dt);
    }
}

// --- Initialize ---
export function init() {
    // Hook up UI elements if they exist
    const cycleSlider = document.getElementById('cycle-speed-slider');
    const cycleValue = document.getElementById('cycle-speed-value');
    if (cycleSlider) {
        cycleSlider.addEventListener('input', () => {
            const v = parseFloat(cycleSlider.value);
            if (cycleValue) cycleValue.textContent = v.toFixed(1);
            setColorCycleSpeed(v);
        });
    }
}

// --- Evaluate palette at parameter t (JS side, for vertex coloring) ---
export function evaluate(t, paletteName) {
    const p = PALETTE_DEFS[paletteName || currentPalette] || PALETTE_DEFS['Neon Plasma'];
    const TAU = 6.28318;
    return [
        p.a[0] + p.b[0] * Math.cos(TAU * (p.c[0] * (t + cycleOffset) + p.d[0])),
        p.a[1] + p.b[1] * Math.cos(TAU * (p.c[1] * (t + cycleOffset) + p.d[1])),
        p.a[2] + p.b[2] * Math.cos(TAU * (p.c[2] * (t + cycleOffset) + p.d[2])),
    ];
}

// --- State (for presets) ---
export function getState() {
    return { palette: currentPalette, cycleSpeed };
}

export function setState(state) {
    if (state.palette) setPalette(state.palette);
    if (state.cycleSpeed !== undefined) setColorCycleSpeed(state.cycleSpeed);
}

// --- Helpers ---
function lerp3(a, b, t) {
    return [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ];
}

function smoothstep(t) {
    return t * t * (3 - 2 * t);
}
