/**
 * reactivity.js — Configurable audio→visual binding engine.
 *
 * Replaces hard-coded audio bindings with user-configurable mappings:
 *   Source (audio band/beat/flux) → Curve → Invert → Smooth → Strength → Offset → Target
 *
 * Each binding maps one audio source to one visual target with customizable parameters.
 * Preset templates provide curated starting points.
 */

let audioModule = null;
let postprocessingModule = null;
let colorsModule = null;
let engineRef = null;
let liveModule = null;
let lightsModule = null;
let compositorRef = null; // v7.0: Wave 5 compositor reference

let bindings = [];
let enabled = true;

// Pre-allocated buffer for multi-source combine (avoids per-frame allocations)
const _combineBuffer = new Float64Array(8);

// --- Source Registry ---
// Each source returns a value in [0, 1]

const SOURCE_REGISTRY = {
    subBass:      { label: 'Sub-Bass (20-60Hz)',    getter: () => audioModule?.getSubBass() ?? 0 },
    bass:         { label: 'Bass (60-250Hz)',        getter: () => audioModule?.getBass() ?? 0 },
    lowMid:       { label: 'Low-Mid (250-500Hz)',    getter: () => audioModule?.getLowMid() ?? 0 },
    mid:          { label: 'Mid (500-2kHz)',         getter: () => audioModule?.getMid() ?? 0 },
    upperMid:     { label: 'Upper-Mid (2-4kHz)',     getter: () => audioModule?.getUpperMid() ?? 0 },
    presence:     { label: 'Presence (4-6kHz)',      getter: () => audioModule?.getPresence() ?? 0 },
    treble:       { label: 'Treble (6-20kHz)',       getter: () => audioModule?.getTreble() ?? 0 },
    beat:         { label: 'Beat Detect',            getter: () => audioModule?.getBeat() ?? 0 },
    spectralFlux: { label: 'Spectral Flux',          getter: () => audioModule?.getSpectralFlux() ?? 0 },
    energy:       { label: 'Total Energy',           getter: () => audioModule?.getEnergy() ?? 0 },
    bpmBeat:      { label: 'BPM Beat Clock',         getter: () => audioModule?.getBPMBeat() ?? 0 },
    centroid:     { label: 'Spectral Centroid',      getter: () => audioModule?.getSpectralCentroid() ?? 0 },
    onset:        { label: 'Onset (Attack)',          getter: () => audioModule?.getOnset() ?? 0 },
};

// --- Target Registry ---
// Each target has a label, group, min/max/default, and apply function

const TARGET_REGISTRY = {
    // Bloom
    'bloom.strength':      { label: 'Bloom Strength',     group: 'Post', min: 0, max: 1.5,  default: 0.4,
        apply: (v) => postprocessingModule?.setBloomParams({ strength: v }) },

    // Chromatic Aberration
    'chromatic.amount':    { label: 'Chromatic Amount',    group: 'Post', min: 0, max: 0.03, default: 0.001,
        apply: (v) => postprocessingModule?.setChromaticAberration(v) },

    // Film Grain
    'grain.intensity':     { label: 'Grain Intensity',     group: 'Post', min: 0, max: 0.5,  default: 0,
        apply: (v) => postprocessingModule?.setFilmGrain(v) },

    // Color
    'color.cycleSpeed':    { label: 'Color Cycle Speed',   group: 'Color', min: 0, max: 5,   default: 0.5,
        apply: (v) => colorsModule?.setColorCycleSpeed(v) },

    // Engine
    'engine.meshScale':    { label: 'Mesh Scale',          group: 'Engine', min: 0.5, max: 2, default: 1.0,
        apply: (v) => engineRef?.setMeshScale?.(v) },
    'engine.rotateSpeed':  { label: 'Rotation Speed',      group: 'Engine', min: 0, max: 5,   default: 1.0,
        apply: (v) => engineRef?.setAutoRotateSpeed?.(v) },

    // GPU Fractal uniforms
    'fractal.audioBass':   { label: 'Fractal Bass Mod',    group: 'Fractal', min: 0, max: 2, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uAudioBass', v) },
    'fractal.audioMid':    { label: 'Fractal Mid Mod',     group: 'Fractal', min: 0, max: 2, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uAudioMid', v) },
    'fractal.audioTreble': { label: 'Fractal Treble Mod',  group: 'Fractal', min: 0, max: 2, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uAudioTreble', v) },
    'fractal.audioMod1':   { label: 'Fractal Mod 1',       group: 'Fractal', min: 0, max: 2, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uAudioMod1', v) },
    'fractal.audioMod2':   { label: 'Fractal Mod 2',       group: 'Fractal', min: 0, max: 2, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uAudioMod2', v) },
    'fractal.audioMod3':   { label: 'Fractal Mod 3',       group: 'Fractal', min: 0, max: 2, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uAudioMod3', v) },
    'fractal.audioMod4':   { label: 'Fractal Mod 4',       group: 'Fractal', min: 0, max: 2, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uAudioMod4', v) },
    'fractal.volumetric':  { label: 'Volumetric Intensity', group: 'Fractal', min: 0, max: 1, default: 0.3,
        apply: (v) => engineRef?.setFractalUniform?.('uVolumetricIntensity', v) },

    // Fractal Parameters
    'fractal.power':       { label: 'Fractal Power',        group: 'Fractal', min: 2, max: 16, default: 8,
        apply: (v) => engineRef?.setFractalUniform?.('uPower', v) },
    'fractal.juliaC_x':   { label: 'Julia C.x',            group: 'Fractal', min: -2.0, max: 2.0, default: 0,
        apply: (v) => engineRef?.setFractalJuliaC?.('x', v) },
    'fractal.juliaC_y':   { label: 'Julia C.y',            group: 'Fractal', min: -2.0, max: 2.0, default: 0,
        apply: (v) => engineRef?.setFractalJuliaC?.('y', v) },
    'fractal.juliaC_z':   { label: 'Julia C.z',            group: 'Fractal', min: -2.0, max: 2.0, default: 0,
        apply: (v) => engineRef?.setFractalJuliaC?.('z', v) },
    'fractal.juliaC_w':   { label: 'Julia C.w',            group: 'Fractal', min: -2.0, max: 2.0, default: 0,
        apply: (v) => engineRef?.setFractalJuliaC?.('w', v) },
    'fractal.scale':       { label: 'Mandelbox Scale',      group: 'Fractal', min: -5, max: 5, default: -2,
        apply: (v) => engineRef?.setFractalUniform?.('uScale', v) },
    'fractal.minRadius':   { label: 'Min Radius',           group: 'Fractal', min: 0.1, max: 1.2, default: 0.5,
        apply: (v) => engineRef?.setFractalUniform?.('uMinRadius', v) },
    'fractal.fixedRadius': { label: 'Fixed Radius',         group: 'Fractal', min: 0.001, max: 3, default: 1.0,
        apply: (v) => engineRef?.setFractalUniform?.('uFixedRadius', v) },
    'fractal.bailout':     { label: 'Bailout',              group: 'Fractal', min: 1, max: 10, default: 2.0,
        apply: (v) => engineRef?.setFractalUniform?.('uBailout', v) },

    // Visual quality (v4.0)
    'fractal.orbitTrapPoint_x': { label: 'Orbit Trap X',    group: 'Fractal', min: -2, max: 2, default: 0,
        apply: (v) => engineRef?.setOrbitTrapComponent?.('x', v) },
    'fractal.stepGlow':    { label: 'Step Glow',             group: 'Fractal', min: 0, max: 1, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uStepGlow', v) },
    'fractal.specular':    { label: 'Specular Strength',    group: 'Fractal', min: 0, max: 1, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uSpecularStrength', v) },
    'fractal.fresnel':     { label: 'Fresnel Rim',          group: 'Fractal', min: 0, max: 1, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uFresnelStrength', v) },
    'fractal.softShadow':  { label: 'Soft Shadow',          group: 'Fractal', min: 0, max: 1, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uSoftShadowEnable', v) },
    'fractal.fogTint':     { label: 'Palette Fog',          group: 'Fractal', min: 0, max: 1, default: 0,
        apply: (v) => engineRef?.setFractalUniform?.('uFogTintEnable', v) },

    // Camera
    'camera.focalLength':  { label: 'Focal Length',          group: 'Camera', min: 0.5, max: 5, default: 1.5,
        apply: (v) => engineRef?.setGPUFractalFocalLength?.(v) },

    // Post-processing (extended)
    'post.bloomThreshold': { label: 'Bloom Threshold',       group: 'Post', min: 0, max: 1, default: 0.3,
        apply: (v) => postprocessingModule?.setBloomParams({ threshold: v }) },
    'post.bloomRadius':    { label: 'Bloom Radius',          group: 'Post', min: 0, max: 2, default: 0.5,
        apply: (v) => postprocessingModule?.setBloomParams({ radius: v }) },
    'post.dofFocus':       { label: 'DOF Focus',             group: 'Post', min: 0.5, max: 20, default: 5.0,
        apply: (v) => postprocessingModule?.setDOFParams({ focalLength: v }) },
    'post.dofAperture':    { label: 'DOF Aperture',          group: 'Post', min: 0, max: 0.1, default: 0.025,
        apply: (v) => postprocessingModule?.setDOFParams({ aperture: v }) },

    // Color grading (v5.0)
    'post.cgExposure':     { label: 'CG Exposure',            group: 'Post', min: 0.2, max: 3, default: 1.0,
        apply: (v) => postprocessingModule?.setColorGradingParams({ exposure: v }) },
    'post.cgContrast':     { label: 'CG Contrast',            group: 'Post', min: 0.5, max: 2, default: 1.0,
        apply: (v) => postprocessingModule?.setColorGradingParams({ contrast: v }) },
    'post.cgSaturation':   { label: 'CG Saturation',          group: 'Post', min: 0, max: 2, default: 1.0,
        apply: (v) => postprocessingModule?.setColorGradingParams({ saturation: v }) },

    // Vignette (v5.0)
    'post.vignetteStrength': { label: 'Vignette Strength',    group: 'Post', min: 0, max: 1, default: 0.5,
        apply: (v) => postprocessingModule?.setVignetteParams({ strength: v }) },

    // Live Performance (auto-trigger)
    'live.kickVolume':     { label: 'Auto-Kick Trigger',   group: 'Live', min: 0, max: 1, default: 0,
        apply: (v) => liveModule?.setAutoTrigger?.('kick', v) },
    'live.snareVolume':    { label: 'Auto-Snare Trigger',  group: 'Live', min: 0, max: 1, default: 0,
        apply: (v) => liveModule?.setAutoTrigger?.('snare', v) },

    // v7.0 Multi-light system (8 lights) — intensity targets
    'light.0.intensity': { label: 'Core Pulse Intensity',    group: 'Light', min: 0, max: 3, default: 1.2,
        apply: (v) => lightsModule?.setLightParam?.(0, 'intensity', v) },
    'light.1.intensity': { label: 'Treble Orbit Intensity',  group: 'Light', min: 0, max: 3, default: 1.5,
        apply: (v) => lightsModule?.setLightParam?.(1, 'intensity', v) },
    'light.2.intensity': { label: 'Bass Sweep Intensity',    group: 'Light', min: 0, max: 3, default: 1.0,
        apply: (v) => lightsModule?.setLightParam?.(2, 'intensity', v) },
    'light.3.intensity': { label: 'Vocal Beam Intensity',    group: 'Light', min: 0, max: 3, default: 0.8,
        apply: (v) => lightsModule?.setLightParam?.(3, 'intensity', v) },
    'light.4.intensity': { label: 'Warm Fill Intensity',     group: 'Light', min: 0, max: 3, default: 0.5,
        apply: (v) => lightsModule?.setLightParam?.(4, 'intensity', v) },
    'light.5.intensity': { label: 'Rim Accent Intensity',    group: 'Light', min: 0, max: 3, default: 0.6,
        apply: (v) => lightsModule?.setLightParam?.(5, 'intensity', v) },
    'light.6.intensity': { label: 'Glint Intensity',         group: 'Light', min: 0, max: 3, default: 0.7,
        apply: (v) => lightsModule?.setLightParam?.(6, 'intensity', v) },
    'light.7.intensity': { label: 'Beat Strobe Intensity',   group: 'Light', min: 0, max: 3, default: 0.0,
        apply: (v) => lightsModule?.setLightParam?.(7, 'intensity', v) },

    // v7.0 Multi-light system (8 lights) — color_r targets
    'light.0.color_r': { label: 'Core Pulse Red',    group: 'Light', min: 0, max: 1, default: 0.4,
        apply: (v) => lightsModule?.setLightParam?.(0, 'color_r', v) },
    'light.1.color_r': { label: 'Treble Orbit Red',  group: 'Light', min: 0, max: 1, default: 1.0,
        apply: (v) => lightsModule?.setLightParam?.(1, 'color_r', v) },
    'light.2.color_r': { label: 'Bass Sweep Red',    group: 'Light', min: 0, max: 1, default: 1.0,
        apply: (v) => lightsModule?.setLightParam?.(2, 'color_r', v) },
    'light.3.color_r': { label: 'Vocal Beam Red',    group: 'Light', min: 0, max: 1, default: 0.0,
        apply: (v) => lightsModule?.setLightParam?.(3, 'color_r', v) },
    'light.4.color_r': { label: 'Warm Fill Red',     group: 'Light', min: 0, max: 1, default: 1.0,
        apply: (v) => lightsModule?.setLightParam?.(4, 'color_r', v) },
    'light.5.color_r': { label: 'Rim Accent Red',    group: 'Light', min: 0, max: 1, default: 0.2,
        apply: (v) => lightsModule?.setLightParam?.(5, 'color_r', v) },
    'light.6.color_r': { label: 'Glint Red',         group: 'Light', min: 0, max: 1, default: 1.0,
        apply: (v) => lightsModule?.setLightParam?.(6, 'color_r', v) },
    'light.7.color_r': { label: 'Beat Strobe Red',   group: 'Light', min: 0, max: 1, default: 1.0,
        apply: (v) => lightsModule?.setLightParam?.(7, 'color_r', v) },

    // v7.0 Compositor targets (Wave 5)
    'compositor.layer0.opacity': { label: 'Layer 0 Opacity', group: 'Compositor', min: 0, max: 1, default: 1,
        apply: (v) => compositorRef?.setLayerOpacity?.(0, v) },
    'compositor.layer1.opacity': { label: 'Layer 1 Opacity', group: 'Compositor', min: 0, max: 1, default: 1,
        apply: (v) => compositorRef?.setLayerOpacity?.(1, v) },
    'compositor.blendMode': { label: 'Blend Mode', group: 'Compositor', min: 0, max: 4, default: 0,
        apply: (v) => compositorRef?.setBlendMode?.(Math.round(v)) },
    'compositor.feedback': { label: 'Feedback Strength', group: 'Compositor', min: 0, max: 1, default: 0,
        apply: (v) => compositorRef?.setFeedbackStrength?.(v) },
};

// --- Curve functions ---

const CURVES = {
    linear:   (x) => x,
    square:   (x) => x * x,
    sqrt:     (x) => Math.sqrt(x),
    log:      (x) => Math.log(1 + x * 9) / Math.log(10),
    exp:      (x) => (Math.exp(x * 3) - 1) / (Math.exp(3) - 1),
    step:     (x) => x > 0.5 ? 1 : 0,
    pulse:    (x) => Math.exp(-x * 8),
    gate:     (x) => { const t = Math.max(0, Math.min(1, (x - 0.3) / 0.2)); return t * t * (3 - 2 * t); },
};

// --- Binding object factory ---

function createBinding(source, target, options = {}) {
    const b = {
        source,
        target,
        strength: options.strength ?? 1.0,
        offset: options.offset ?? 0,
        smoothing: options.smoothing ?? 0.3,
        invert: options.invert ?? false,
        curve: options.curve ?? 'linear',
        _smoothed: 0,
    };
    // Multi-source support
    if (options.sources && options.sources.length > 0) {
        b.sources = options.sources;
        b.combine = options.combine || 'multiply';
        b.source = options.sources[0]; // fallback compat
    }
    return b;
}

// --- Preset Templates ---

const TEMPLATES = {
    'Subtle': [
        // Gentle enhancement — audio adds atmosphere without overwhelming. Works with any manifold.
        // Best with: acoustic, jazz, lo-fi, ambient
        { source: 'bass',         target: 'bloom.strength',      strength: 0.35, offset: 0.15, smoothing: 0.45 },
        { source: 'lowMid',       target: 'fractal.audioBass',   strength: 0.6, smoothing: 0.45, curve: 'sqrt' },
        { source: 'mid',          target: 'color.cycleSpeed',    strength: 1.2, offset: 0.3, smoothing: 0.4 },
        { source: 'upperMid',     target: 'fractal.audioMid',    strength: 0.5, smoothing: 0.4 },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.3, smoothing: 0.45, curve: 'sqrt' },
        { source: 'treble',       target: 'chromatic.amount',    strength: 0.008, offset: 0.001, smoothing: 0.35 },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.25, smoothing: 0.5, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.fresnel',     strength: 0.2, smoothing: 0.5, curve: 'log' },
        { source: 'spectralFlux', target: 'engine.rotateSpeed',  strength: 0.8, offset: 0.3, smoothing: 0.5, curve: 'log' },
        { source: 'energy',       target: 'post.vignetteStrength', strength: 0.3, offset: 0.1, smoothing: 0.5, invert: true },
    ],
    'Intense': [
        // Everything reacts. Full spectrum drives fractal geometry, post-processing, and camera.
        // Best with: electronic, rock, pop, anything with strong dynamics
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 1.0, smoothing: 0.25 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.8, smoothing: 0.2, curve: 'square' },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.8, smoothing: 0.3 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 1.2, smoothing: 0.25 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.7, smoothing: 0.3 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.0, smoothing: 0.2 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.5, smoothing: 0.1, curve: 'pulse' },
        { source: 'beat',         target: 'bloom.strength',      strength: 0.8, offset: 0.15, smoothing: 0.12 },
        { source: 'beat',         target: 'engine.meshScale',    strength: 0.2, offset: 1.0, smoothing: 0.1 },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.025, offset: 0.002, smoothing: 0.1, curve: 'pulse' },
        { source: 'spectralFlux', target: 'grain.intensity',     strength: 0.25, smoothing: 0.15 },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 3.0, offset: 0.5, smoothing: 0.3 },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 3.0, offset: 0.3, smoothing: 0.3 },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.5, smoothing: 0.3, curve: 'sqrt' },
        { source: 'onset',        target: 'fractal.fresnel',     strength: 0.6, smoothing: 0.12, curve: 'pulse' },
        { source: 'centroid',     target: 'fractal.specular',    strength: 0.5, smoothing: 0.35 },
        { source: 'energy',       target: 'post.cgContrast',     strength: 0.5, offset: 0.9, smoothing: 0.3 },
        { source: 'beat',         target: 'post.vignetteStrength', strength: 0.4, smoothing: 0.12, curve: 'pulse' },
    ],
    'GPU Fractal Focus': [
        // Full spectrum visualizer — every source mapped to a unique target. The reference preset.
        // Best with: any genre, designed for maximum visual information from audio
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 1.0, smoothing: 0.35 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.6, smoothing: 0.25 },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.8, smoothing: 0.3 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 1.2, smoothing: 0.28 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.7, smoothing: 0.3 },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.5, smoothing: 0.35, curve: 'sqrt' },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.0, smoothing: 0.22 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.3, smoothing: 0.1, curve: 'pulse' },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.7, offset: 0.15, smoothing: 0.1, curve: 'pulse' },
        { source: 'beat',         target: 'bloom.strength',      strength: 0.8, offset: 0.2, smoothing: 0.12 },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.025, smoothing: 0.1, curve: 'pulse' },
        { source: 'onset',        target: 'fractal.fresnel',     strength: 0.5, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.45, smoothing: 0.35, curve: 'sqrt' },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.5, offset: 0.3, smoothing: 0.4 },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.5, offset: 0.5, smoothing: 0.4 },
        { source: 'spectralFlux', target: 'post.cgSaturation',   strength: 0.6, offset: 0.8, smoothing: 0.3 },
        { source: 'bpmBeat',      target: 'post.vignetteStrength', strength: 0.25, smoothing: 0.15, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.5, smoothing: 0.4, curve: 'sqrt' },
    ],
    'Radio Visualizer': [
        // BPM-synced for continuous streams. Smooth transitions, full frequency separation.
        // Best with: radio, DJ mixes, long-form streams
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 0.8, smoothing: 0.4 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.2, smoothing: 0.3 },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.6, smoothing: 0.35 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.9, smoothing: 0.3 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.5, smoothing: 0.35 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 0.7, smoothing: 0.3 },
        { source: 'bpmBeat',      target: 'bloom.strength',      strength: 0.6, offset: 0.15, smoothing: 0.12, curve: 'sqrt' },
        { source: 'bpmBeat',      target: 'engine.meshScale',    strength: 0.12, offset: 1.0, smoothing: 0.12 },
        { source: 'bpmBeat',      target: 'fractal.fresnel',     strength: 0.35, smoothing: 0.12, curve: 'pulse' },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.0, offset: 0.5, smoothing: 0.35 },
        { source: 'spectralFlux', target: 'chromatic.amount',    strength: 0.012, offset: 0.002, smoothing: 0.25 },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.0, offset: 0.5, smoothing: 0.35 },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.3, smoothing: 0.4, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.specular',    strength: 0.35, smoothing: 0.4, curve: 'log' },
        { source: 'energy',       target: 'post.cgExposure',     strength: 0.4, offset: 0.9, smoothing: 0.4, curve: 'sqrt' },
        { source: 'onset',        target: 'post.vignetteStrength', strength: 0.2, smoothing: 0.15, curve: 'pulse' },
    ],
    'Beat Machine': [
        // Transient-focused — beat, onset, and spectralFlux drive everything. Visual drum machine.
        // Best with: hip-hop, trap, breakbeat, drum-heavy music
        { source: 'beat',         target: 'bloom.strength',      strength: 1.0, offset: 0.1, smoothing: 0.08, curve: 'step' },
        { source: 'beat',         target: 'engine.meshScale',    strength: 0.3, offset: 1.0, smoothing: 0.08 },
        { source: 'beat',         target: 'fractal.fresnel',     strength: 0.7, smoothing: 0.08, curve: 'pulse' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.025, offset: 0.001, smoothing: 0.08, curve: 'pulse' },
        { source: 'onset',        target: 'grain.intensity',     strength: 0.35, smoothing: 0.08, curve: 'pulse' },
        { source: 'onset',        target: 'fractal.specular',    strength: 0.6, smoothing: 0.08, curve: 'pulse' },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.8, smoothing: 0.2, curve: 'square' },
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 1.2, smoothing: 0.25 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.8, smoothing: 0.25 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 0.9, smoothing: 0.2 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.5, smoothing: 0.08, curve: 'pulse' },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.8, offset: 0.05, smoothing: 0.08, curve: 'pulse' },
        { source: 'spectralFlux', target: 'fractal.stepGlow',    strength: 0.6, smoothing: 0.15, curve: 'sqrt' },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.5, offset: 0.5, smoothing: 0.3 },
        { source: 'beat',         target: 'post.vignetteStrength', strength: 0.5, smoothing: 0.08, curve: 'pulse' },
        { source: 'beat',         target: 'post.cgContrast',     strength: 0.5, offset: 0.9, smoothing: 0.1, curve: 'pulse' },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.0, offset: 0.3, smoothing: 0.3 },
    ],
    'Ambient Flow': [
        // Ultra-smooth, meditative. High smoothing, logarithmic curves. Slow breathing.
        // Best with: ambient, new age, drone, Brian Eno
        { source: 'subBass',      target: 'fractal.audioBass',   strength: 0.7, smoothing: 0.6, curve: 'sqrt' },
        { source: 'bass',         target: 'fractal.audioMod1',   strength: 0.5, smoothing: 0.55, curve: 'sqrt' },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.4, smoothing: 0.55 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.5, smoothing: 0.5 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.3, smoothing: 0.5 },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.25, smoothing: 0.55, curve: 'log' },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 0.4, smoothing: 0.5, curve: 'sqrt' },
        { source: 'energy',       target: 'bloom.strength',      strength: 0.3, offset: 0.15, smoothing: 0.55, curve: 'sqrt' },
        { source: 'energy',       target: 'fractal.volumetric',  strength: 0.3, offset: 0.1, smoothing: 0.55, curve: 'sqrt' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.3, smoothing: 0.55, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.fresnel',     strength: 0.2, smoothing: 0.55, curve: 'log' },
        { source: 'lowMid',       target: 'color.cycleSpeed',    strength: 0.8, offset: 0.2, smoothing: 0.6 },
        { source: 'spectralFlux', target: 'engine.rotateSpeed',  strength: 1.0, offset: 0.3, smoothing: 0.55, curve: 'log' },
        { source: 'presence',     target: 'chromatic.amount',    strength: 0.006, offset: 0.001, smoothing: 0.55 },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.4, smoothing: 0.55, curve: 'sqrt' },
        { source: 'centroid',     target: 'post.dofFocus',       strength: 6.0, offset: 4.0, smoothing: 0.55 },
        { source: 'energy',       target: 'post.cgSaturation',   strength: 0.4, offset: 0.8, smoothing: 0.55, curve: 'sqrt' },
    ],

    // --- GPU Fractal Creative Presets ---

    'Fractal Breathing': [
        // Organic, meditative. All 7 bands create layered body breathing. DOF tracks pitch.
        // Specular sparkle on high frequencies, fresnel rim from centroid, step glow from energy.
        // Best with: ambient, downtempo, classical, jazz
        { source: 'subBass',      target: 'fractal.audioBass',   strength: 1.2, smoothing: 0.5, curve: 'sqrt' },
        { source: 'bass',         target: 'fractal.audioMod1',   strength: 0.6, smoothing: 0.5, curve: 'sqrt' },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.5, smoothing: 0.45 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.6, smoothing: 0.45 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.4, smoothing: 0.45 },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.4, smoothing: 0.5, curve: 'sqrt' },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 0.5, smoothing: 0.4 },
        { source: 'energy',       target: 'fractal.volumetric',  strength: 0.45, offset: 0.15, smoothing: 0.5, curve: 'sqrt' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.35, smoothing: 0.5, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.fresnel',     strength: 0.3, smoothing: 0.5, curve: 'log' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.4, smoothing: 0.5, curve: 'sqrt' },
        { source: 'spectralFlux', target: 'color.cycleSpeed',    strength: 1.5, offset: 0.2, smoothing: 0.45, curve: 'log' },
        { source: 'energy',       target: 'bloom.strength',      strength: 0.5, offset: 0.2, smoothing: 0.45 },
        { source: 'centroid',     target: 'post.dofFocus',       strength: 8.0, offset: 3.0, smoothing: 0.5 },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 1.2, offset: 0.3, smoothing: 0.5, curve: 'sqrt' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.006, smoothing: 0.2, curve: 'pulse' },
        { source: 'energy',       target: 'post.cgExposure',     strength: 0.3, offset: 0.9, smoothing: 0.5, curve: 'sqrt' },
        { source: 'centroid',     target: 'post.cgSaturation',   strength: 0.4, offset: 0.8, smoothing: 0.5, curve: 'log' },
    ],

    'Bass Destroyer': [
        // Hard-hitting geometry slams. Beat = visual punctuation. Fresnel flash, vignette punch.
        // stepGlow surges on bass, specular flashes on onset, fog breathes with energy.
        // Best with: dubstep, DnB, trap, heavy bass music
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 1.2, smoothing: 0.18 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 2.0, smoothing: 0.12, curve: 'square' },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.9, smoothing: 0.22 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.8, smoothing: 0.25 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.7, smoothing: 0.25 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.4, smoothing: 0.18 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.6, smoothing: 0.08, curve: 'pulse' },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.85, offset: 0.1, smoothing: 0.08, curve: 'pulse' },
        { source: 'bass',         target: 'fractal.stepGlow',    strength: 0.6, smoothing: 0.2, curve: 'square' },
        { source: 'onset',        target: 'fractal.specular',    strength: 0.7, smoothing: 0.08, curve: 'pulse' },
        { source: 'beat',         target: 'fractal.fresnel',     strength: 0.7, smoothing: 0.08, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.5, smoothing: 0.3 },
        { source: 'beat',         target: 'bloom.strength',      strength: 1.3, offset: 0.1, smoothing: 0.08, curve: 'step' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.028, smoothing: 0.08, curve: 'pulse' },
        { source: 'onset',        target: 'grain.intensity',     strength: 0.35, smoothing: 0.08, curve: 'pulse' },
        { source: 'beat',         target: 'camera.focalLength',  strength: -0.8, offset: 1.8, smoothing: 0.1, curve: 'pulse' },
        { source: 'beat',         target: 'post.vignetteStrength', strength: 0.5, smoothing: 0.08, curve: 'pulse' },
        { source: 'beat',         target: 'post.cgContrast',     strength: 0.6, offset: 0.85, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 3.0, offset: 0.5, smoothing: 0.3 },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.0, offset: 0.3, smoothing: 0.3 },
    ],

    'Spectral Cathedral': [
        // Full synesthesia — every frequency band gets its own visual layer. Orbit trap wanders.
        // Rich layered response: low = structure, mid = surface, high = light, analysis = atmosphere.
        // Best with: orchestral, progressive rock, complex electronic, jazz fusion
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 1.0, smoothing: 0.4 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.5, smoothing: 0.3 },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.8, smoothing: 0.35 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 1.2, smoothing: 0.3 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.7, smoothing: 0.3 },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.6, smoothing: 0.35, curve: 'sqrt' },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.0, smoothing: 0.25 },
        { source: 'subBass',      target: 'fractal.volumetric',  strength: 0.5, offset: 0.2, smoothing: 0.4, curve: 'sqrt' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.5, smoothing: 0.35, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.fresnel',     strength: 0.4, smoothing: 0.4, curve: 'log' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.5, smoothing: 0.4, curve: 'sqrt' },
        { source: 'bass',         target: 'fractal.orbitTrapPoint_x', strength: 1.0, offset: -0.5, smoothing: 0.4 },
        { source: 'energy',       target: 'bloom.strength',      strength: 0.7, offset: 0.2, smoothing: 0.3 },
        { source: 'energy',       target: 'post.bloomRadius',    strength: 1.0, offset: 0.3, smoothing: 0.4 },
        { source: 'spectralFlux', target: 'chromatic.amount',    strength: 0.018, offset: 0.001, smoothing: 0.2 },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.5, offset: 0.3, smoothing: 0.4 },
        { source: 'spectralFlux', target: 'engine.rotateSpeed',  strength: 2.0, offset: 0.5, smoothing: 0.4, curve: 'sqrt' },
        { source: 'energy',       target: 'post.cgSaturation',   strength: 0.5, offset: 0.8, smoothing: 0.35, curve: 'sqrt' },
        { source: 'onset',        target: 'post.vignetteStrength', strength: 0.25, smoothing: 0.12, curve: 'pulse' },
        { source: 'bpmBeat',      target: 'post.cgContrast',     strength: 0.3, offset: 0.9, smoothing: 0.15, curve: 'pulse' },
    ],

    'Hyperspace': [
        // Psychedelic strobing. BPM-synced everything. Tunnel vision. Warp speed.
        // stepGlow strobes, fresnel flashes, color grading saturation pumps.
        // Best with: trance, techno, psytrance, rave, hardstyle
        { source: 'subBass',      target: 'fractal.audioMod2',   strength: 0.9, smoothing: 0.22 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.8, smoothing: 0.18 },
        { source: 'lowMid',       target: 'fractal.audioMod3',   strength: 0.6, smoothing: 0.25 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 1.0, smoothing: 0.22 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.2, smoothing: 0.18 },
        { source: 'beat',         target: 'fractal.audioMod1',   strength: 1.0, smoothing: 0.08, curve: 'step' },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.5, smoothing: 0.08, curve: 'pulse' },
        { source: 'onset',        target: 'fractal.volumetric',  strength: 0.7, offset: 0.1, smoothing: 0.08, curve: 'pulse' },
        { source: 'bpmBeat',      target: 'fractal.stepGlow',    strength: 0.6, smoothing: 0.08, curve: 'pulse' },
        { source: 'beat',         target: 'fractal.fresnel',     strength: 0.6, smoothing: 0.08, curve: 'pulse' },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.5, smoothing: 0.25, curve: 'sqrt' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.4, smoothing: 0.3 },
        { source: 'bpmBeat',      target: 'bloom.strength',      strength: 1.2, offset: 0.15, smoothing: 0.08, curve: 'sqrt' },
        { source: 'beat',         target: 'post.dofAperture',    strength: 0.06, offset: 0.01, smoothing: 0.1, curve: 'pulse' },
        { source: 'mid',          target: 'color.cycleSpeed',    strength: 4.0, offset: 0.5, smoothing: 0.22 },
        { source: 'energy',       target: 'chromatic.amount',    strength: 0.025, offset: 0.002, smoothing: 0.18 },
        { source: 'spectralFlux', target: 'grain.intensity',     strength: 0.3, smoothing: 0.18 },
        { source: 'bass',         target: 'camera.focalLength',  strength: -0.6, offset: 1.8, smoothing: 0.18, curve: 'sqrt' },
        { source: 'bpmBeat',      target: 'post.cgSaturation',   strength: 0.5, offset: 0.8, smoothing: 0.1, curve: 'pulse' },
        { source: 'beat',         target: 'post.vignetteStrength', strength: 0.4, smoothing: 0.08, curve: 'pulse' },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 3.5, offset: 0.3, smoothing: 0.3 },
    ],

    'Crystalline': [
        // Clean, precise, glass-like. Specular is the star — bright highlights track tonal content.
        // Onset creates micro-glitch texture, DOF focus follows pitch, fresnel rim on centroid.
        // Best with: acoustic, minimal, IDM, glitch, classical piano
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 0.4, smoothing: 0.45, curve: 'sqrt' },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 0.9, smoothing: 0.4, curve: 'sqrt' },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.5, smoothing: 0.4 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.8, smoothing: 0.35 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.5, smoothing: 0.4 },
        { source: 'presence',     target: 'fractal.audioTreble', strength: 0.9, smoothing: 0.3, curve: 'sqrt' },
        { source: 'treble',       target: 'fractal.specular',    strength: 0.7, smoothing: 0.3, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.fresnel',     strength: 0.35, smoothing: 0.4, curve: 'log' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.25, smoothing: 0.45, curve: 'sqrt' },
        { source: 'energy',       target: 'fractal.volumetric',  strength: 0.3, offset: 0.1, smoothing: 0.45, curve: 'sqrt' },
        { source: 'onset',        target: 'grain.intensity',     strength: 0.35, smoothing: 0.1, curve: 'pulse' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.015, smoothing: 0.1, curve: 'pulse' },
        { source: 'centroid',     target: 'post.dofFocus',       strength: 10.0, offset: 2.0, smoothing: 0.45 },
        { source: 'energy',       target: 'bloom.strength',      strength: 0.45, offset: 0.3, smoothing: 0.4, curve: 'log' },
        { source: 'spectralFlux', target: 'color.cycleSpeed',    strength: 1.5, offset: 0.2, smoothing: 0.4, curve: 'log' },
        { source: 'energy',       target: 'post.cgExposure',     strength: 0.3, offset: 0.9, smoothing: 0.45, curve: 'sqrt' },
        { source: 'spectralFlux', target: 'post.vignetteStrength', strength: 0.15, offset: 0.05, smoothing: 0.3, curve: 'sqrt', invert: true },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 1.5, offset: 0.3, smoothing: 0.45, curve: 'sqrt' },
    ],

    // --- Fractal-Specific Presets (use multi-source + mod2-4 + v5.0 quality) ---

    'Mandelbox Architect': [
        // Geometry warps to the music. Box fold slams on beat, sphere fold breathes, scale drifts.
        // stepGlow on energy reveals architectural corridors, specular catches light edges.
        // Best with: industrial, techno, heavy electronic
        { source: 'subBass',      target: 'fractal.scale',       strength: 0.8, offset: -2.0, smoothing: 0.5 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.8, smoothing: 0.18 },
        { source: 'lowMid',       target: 'fractal.audioMod1',   strength: 0.7, smoothing: 0.35 },
        { source: 'mid',          target: 'fractal.audioMod3',   strength: 0.8, smoothing: 0.3 },
        { source: 'upperMid',     target: 'fractal.audioMid',    strength: 0.6, smoothing: 0.3 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.2, smoothing: 0.2 },
        { source: 'mid',          target: 'fractal.minRadius',   strength: 0.4, offset: 0.3, smoothing: 0.45 },
        { source: 'energy',       target: 'fractal.fixedRadius', strength: 0.8, offset: 0.6, smoothing: 0.45 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod2', strength: 1.8, smoothing: 0.1, curve: 'pulse' },
        { source: 'spectralFlux', target: 'fractal.audioMod4',   strength: 1.0, smoothing: 0.2 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.8, offset: 0.1, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.5, smoothing: 0.35, curve: 'sqrt' },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.5, smoothing: 0.35, curve: 'sqrt' },
        { source: 'onset',        target: 'fractal.fresnel',     strength: 0.5, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.5, smoothing: 0.4 },
        { source: 'beat',         target: 'bloom.strength',      strength: 1.0, offset: 0.15, smoothing: 0.1, curve: 'sqrt' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.025, smoothing: 0.08, curve: 'pulse' },
        { source: 'onset',        target: 'grain.intensity',     strength: 0.25, smoothing: 0.08, curve: 'pulse' },
        { source: 'beat',         target: 'camera.focalLength',  strength: -0.7, offset: 1.7, smoothing: 0.12, curve: 'pulse' },
        { source: 'beat',         target: 'post.vignetteStrength', strength: 0.35, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.5, offset: 0.5, smoothing: 0.4 },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.0, offset: 0.3, smoothing: 0.4 },
    ],

    'Mandelbulb Sculptor': [
        // Power morphing — bass×energy gates shape evolution. Lobe count grows with intensity.
        // Fresnel rim flash on beat, stepGlow halos on energy, specular sparkle tracks centroid.
        // Best with: bass music, soundtracks, post-rock, anything with dynamics
        { sources: ['bass', 'energy'], combine: 'multiply', target: 'fractal.power', strength: 4.0, offset: 6.0, smoothing: 0.55 },
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 0.7, smoothing: 0.4 },
        { sources: ['bass', 'energy'], combine: 'multiply', target: 'fractal.audioBass', strength: 1.8, smoothing: 0.3 },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.6, smoothing: 0.35 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.8, smoothing: 0.35 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.6, smoothing: 0.35 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.0, smoothing: 0.28 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.4, smoothing: 0.12, curve: 'pulse' },
        { source: 'onset',        target: 'fractal.volumetric',  strength: 0.6, offset: 0.15, smoothing: 0.12, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.5, smoothing: 0.4, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.specular',    strength: 0.5, smoothing: 0.4, curve: 'sqrt' },
        { source: 'beat',         target: 'fractal.fresnel',     strength: 0.5, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.4, smoothing: 0.45, curve: 'sqrt' },
        { source: 'bass',         target: 'fractal.orbitTrapPoint_x', strength: 1.2, offset: -0.5, smoothing: 0.45 },
        { source: 'energy',       target: 'bloom.strength',      strength: 0.7, offset: 0.2, smoothing: 0.35 },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.02, smoothing: 0.1, curve: 'pulse' },
        { source: 'centroid',     target: 'post.dofFocus',       strength: 8.0, offset: 3.0, smoothing: 0.45 },
        { source: 'spectralFlux', target: 'color.cycleSpeed',    strength: 2.5, offset: 0.3, smoothing: 0.4 },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.5, offset: 0.5, smoothing: 0.45 },
        { source: 'energy',       target: 'post.cgSaturation',   strength: 0.4, offset: 0.85, smoothing: 0.4, curve: 'sqrt' },
    ],

    'Julia Navigator': [
        // C-constant exploration through 4D quaternion space. The shape itself morphs to the music.
        // Smooth juliaC params (high smoothing prevents flicker). Fresnel traces edge evolution.
        // Best with: ambient, soundtrack, experimental, morphing music
        { source: 'bass',         target: 'fractal.juliaC_x',    strength: 0.8, offset: -0.5, smoothing: 0.55 },
        { source: 'mid',          target: 'fractal.juliaC_y',    strength: 0.6, offset: 0.6, smoothing: 0.55 },
        { source: 'treble',       target: 'fractal.juliaC_z',    strength: 0.5, offset: 0.2, smoothing: 0.5 },
        { source: 'energy',       target: 'fractal.juliaC_w',    strength: 0.4, offset: -0.3, smoothing: 0.55 },
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 0.6, smoothing: 0.45 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.4, smoothing: 0.25 },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.5, smoothing: 0.4 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.7, smoothing: 0.35 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.5, smoothing: 0.35 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.0, smoothing: 0.25 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.3, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.volumetric',  strength: 0.5, offset: 0.15, smoothing: 0.4, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.fresnel',     strength: 0.4, smoothing: 0.45, curve: 'log' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.35, smoothing: 0.45, curve: 'sqrt' },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.4, smoothing: 0.4, curve: 'sqrt' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.35, smoothing: 0.45 },
        { source: 'onset',        target: 'bloom.strength',      strength: 0.8, offset: 0.15, smoothing: 0.1, curve: 'pulse' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.018, smoothing: 0.1, curve: 'pulse' },
        { source: 'spectralFlux', target: 'color.cycleSpeed',    strength: 2.5, offset: 0.3, smoothing: 0.35 },
        { source: 'centroid',     target: 'post.dofFocus',       strength: 8.0, offset: 3.0, smoothing: 0.45 },
        { source: 'energy',       target: 'camera.focalLength',  strength: -0.5, offset: 1.8, smoothing: 0.4, curve: 'sqrt' },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.0, offset: 0.5, smoothing: 0.4 },
        { source: 'energy',       target: 'post.cgSaturation',   strength: 0.3, offset: 0.85, smoothing: 0.45, curve: 'sqrt' },
    ],

    'Sierpinski Architect': [
        // Vertex spread on beat, symmetry break on mid, scale breathing on sub-bass.
        // Specular catches the hard geometric edges, stepGlow fills voids between tetrahedra.
        // Best with: glitch, breakcore, IDM, complex rhythms
        { source: 'subBass',      target: 'fractal.audioBass',   strength: 1.5, smoothing: 0.38 },
        { source: 'bass',         target: 'fractal.audioMod1',   strength: 0.9, smoothing: 0.3 },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.6, smoothing: 0.35 },
        { source: 'mid',          target: 'fractal.audioMod3',   strength: 0.9, smoothing: 0.28 },
        { source: 'upperMid',     target: 'fractal.audioMid',    strength: 0.6, smoothing: 0.3 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.0, smoothing: 0.22 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.5, smoothing: 0.1, curve: 'pulse' },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.8, offset: 0.1, smoothing: 0.1, curve: 'pulse' },
        { source: 'spectralFlux', target: 'fractal.stepGlow',    strength: 0.5, smoothing: 0.25, curve: 'sqrt' },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.5, smoothing: 0.3, curve: 'sqrt' },
        { source: 'beat',         target: 'fractal.fresnel',     strength: 0.5, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.4, smoothing: 0.4 },
        { source: 'beat',         target: 'bloom.strength',      strength: 1.0, offset: 0.15, smoothing: 0.1, curve: 'sqrt' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.025, smoothing: 0.08, curve: 'pulse' },
        { source: 'onset',        target: 'grain.intensity',     strength: 0.25, smoothing: 0.08, curve: 'pulse' },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.5, offset: 0.3, smoothing: 0.4 },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.5, offset: 0.5, smoothing: 0.4 },
        { source: 'beat',         target: 'post.vignetteStrength', strength: 0.3, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'post.cgContrast',     strength: 0.3, offset: 0.9, smoothing: 0.35 },
    ],

    'Kleinian Explorer': [
        // CSize breathing on sub-bass, translation drift, sphere threshold on presence.
        // Infinite corridors glow with stepGlow, specular highlights reflect labyrinth walls.
        // Best with: ambient, dark electronic, soundtrack, field recordings
        { source: 'subBass',      target: 'fractal.audioBass',   strength: 1.2, smoothing: 0.42 },
        { source: 'bass',         target: 'fractal.audioMod1',   strength: 0.8, smoothing: 0.38 },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.7, smoothing: 0.35 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.8, smoothing: 0.32 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.6, smoothing: 0.35 },
        { source: 'presence',     target: 'fractal.audioTreble', strength: 0.7, smoothing: 0.3, curve: 'sqrt' },
        { source: 'treble',       target: 'fractal.specular',    strength: 0.5, smoothing: 0.35, curve: 'sqrt' },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.2, smoothing: 0.1, curve: 'pulse' },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.7, offset: 0.15, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.45, smoothing: 0.4, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.fresnel',     strength: 0.3, smoothing: 0.4, curve: 'log' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.5, smoothing: 0.42, curve: 'sqrt' },
        { source: 'beat',         target: 'bloom.strength',      strength: 0.9, offset: 0.15, smoothing: 0.1, curve: 'sqrt' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.02, smoothing: 0.08, curve: 'pulse' },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.0, offset: 0.3, smoothing: 0.4 },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.0, offset: 0.5, smoothing: 0.4 },
        { source: 'centroid',     target: 'post.dofFocus',       strength: 7.0, offset: 3.0, smoothing: 0.45 },
        { source: 'spectralFlux', target: 'post.cgExposure',     strength: 0.3, offset: 0.9, smoothing: 0.35, curve: 'sqrt' },
        { source: 'energy',       target: 'post.cgSaturation',   strength: 0.3, offset: 0.85, smoothing: 0.42, curve: 'sqrt' },
    ],

    'ABox Organic': [
        // Living fold breathing. AmazingSurf fold width on mid, scale drift on sub-bass, sphere fold on energy.
        // Fresnel creates bioluminescent rim, stepGlow fills organic cavities.
        // Best with: organic electronic, Boards of Canada, nature soundscapes
        { source: 'subBass',      target: 'fractal.audioBass',   strength: 1.5, smoothing: 0.38 },
        { source: 'bass',         target: 'fractal.audioMod1',   strength: 0.8, smoothing: 0.35 },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.6, smoothing: 0.35 },
        { source: 'mid',          target: 'fractal.audioMod3',   strength: 0.8, smoothing: 0.3 },
        { source: 'upperMid',     target: 'fractal.audioMid',    strength: 0.5, smoothing: 0.35 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.0, smoothing: 0.25 },
        { source: 'spectralFlux', target: 'fractal.audioMod4',   strength: 1.0, smoothing: 0.2 },
        { source: 'energy',       target: 'fractal.minRadius',   strength: 0.4, offset: 0.3, smoothing: 0.45 },
        { source: 'energy',       target: 'fractal.fixedRadius', strength: 0.8, offset: 0.6, smoothing: 0.45 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.7, offset: 0.1, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.4, smoothing: 0.4, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.fresnel',     strength: 0.35, smoothing: 0.4, curve: 'log' },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.35, smoothing: 0.4, curve: 'sqrt' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.45, smoothing: 0.4, curve: 'sqrt' },
        { source: 'beat',         target: 'bloom.strength',      strength: 0.9, offset: 0.15, smoothing: 0.1, curve: 'sqrt' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.02, smoothing: 0.08, curve: 'pulse' },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.0, offset: 0.4, smoothing: 0.4 },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 1.8, offset: 0.3, smoothing: 0.4 },
        { source: 'energy',       target: 'post.cgSaturation',   strength: 0.4, offset: 0.8, smoothing: 0.4, curve: 'sqrt' },
        { source: 'centroid',     target: 'post.dofFocus',       strength: 6.0, offset: 3.0, smoothing: 0.45 },
    ],

    'Menger Architect': [
        // Architectural precision. Z fold width slams on beat, sphere fold breathes with energy.
        // Specular catches hard Menger cube edges, stepGlow reveals internal corridors.
        // Best with: techno, industrial, minimal, architecture soundscapes
        { source: 'subBass',      target: 'fractal.audioBass',   strength: 1.5, smoothing: 0.38 },
        { source: 'bass',         target: 'fractal.audioMod1',   strength: 0.8, smoothing: 0.3 },
        { source: 'lowMid',       target: 'fractal.audioMod3',   strength: 0.6, smoothing: 0.35 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.8, smoothing: 0.28 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.5, smoothing: 0.32 },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.2, smoothing: 0.2 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod2', strength: 1.6, smoothing: 0.1, curve: 'pulse' },
        { source: 'spectralFlux', target: 'fractal.audioMod4',   strength: 1.0, smoothing: 0.2 },
        { source: 'energy',       target: 'fractal.minRadius',   strength: 0.4, offset: 0.3, smoothing: 0.45 },
        { source: 'energy',       target: 'fractal.fixedRadius', strength: 0.8, offset: 0.6, smoothing: 0.45 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.8, offset: 0.1, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.5, smoothing: 0.35, curve: 'sqrt' },
        { source: 'treble',       target: 'fractal.specular',    strength: 0.6, smoothing: 0.28, curve: 'sqrt' },
        { source: 'onset',        target: 'fractal.fresnel',     strength: 0.5, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.45, smoothing: 0.38 },
        { source: 'beat',         target: 'bloom.strength',      strength: 1.1, offset: 0.15, smoothing: 0.1, curve: 'sqrt' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.025, smoothing: 0.08, curve: 'pulse' },
        { source: 'onset',        target: 'grain.intensity',     strength: 0.25, smoothing: 0.08, curve: 'pulse' },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.5, offset: 0.5, smoothing: 0.4 },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.5, offset: 0.3, smoothing: 0.4 },
        { source: 'beat',         target: 'post.vignetteStrength', strength: 0.3, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'post.cgContrast',     strength: 0.3, offset: 0.9, smoothing: 0.35 },
    ],

    'Bristorbrot Coral': [
        // Organic filament response. Squaring biases drift, bailout wobbles, tendrils pulse.
        // Fresnel rim glow traces filament edges, specular adds bioluminescent sheen.
        // Best with: underwater, ambient, deep house, organic textures
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 0.7, smoothing: 0.4 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.4, smoothing: 0.3 },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.7, smoothing: 0.35 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.7, smoothing: 0.35 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.5, smoothing: 0.38 },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.5, smoothing: 0.38, curve: 'sqrt' },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.0, smoothing: 0.25 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.2, smoothing: 0.1, curve: 'pulse' },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.65, offset: 0.15, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.4, smoothing: 0.4, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.fresnel',     strength: 0.4, smoothing: 0.4, curve: 'log' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.5, smoothing: 0.42, curve: 'sqrt' },
        { source: 'energy',       target: 'fractal.bailout',     strength: 2.0, offset: 2.0, smoothing: 0.5, curve: 'sqrt' },
        { source: 'beat',         target: 'bloom.strength',      strength: 0.8, offset: 0.15, smoothing: 0.1, curve: 'sqrt' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.018, smoothing: 0.1, curve: 'pulse' },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.0, offset: 0.3, smoothing: 0.4 },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 1.8, offset: 0.5, smoothing: 0.4 },
        { source: 'centroid',     target: 'post.dofFocus',       strength: 7.0, offset: 3.0, smoothing: 0.45 },
        { source: 'energy',       target: 'post.cgSaturation',   strength: 0.4, offset: 0.8, smoothing: 0.42, curve: 'sqrt' },
        { source: 'spectralFlux', target: 'post.vignetteStrength', strength: 0.15, offset: 0.05, smoothing: 0.3, invert: true },
    ],

    'Amazingbox Spiral': [
        // Rotation angle shifts on beat, fold width on mid, sphere fold breathing on energy.
        // Spiral corridors illuminate with stepGlow, specular catches fold edges, zoom on drops.
        // Best with: progressive, psytrance, spiraling compositions
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 1.0, smoothing: 0.35 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.8, smoothing: 0.18 },
        { source: 'lowMid',       target: 'fractal.audioMod3',   strength: 0.6, smoothing: 0.32 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.8, smoothing: 0.28 },
        { source: 'upperMid',     target: 'fractal.audioTreble', strength: 0.6, smoothing: 0.3 },
        { source: 'treble',       target: 'fractal.specular',    strength: 0.5, smoothing: 0.3, curve: 'sqrt' },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod2', strength: 1.6, smoothing: 0.1, curve: 'pulse' },
        { source: 'spectralFlux', target: 'fractal.audioMod4',   strength: 1.0, smoothing: 0.2 },
        { source: 'energy',       target: 'fractal.minRadius',   strength: 0.4, offset: 0.3, smoothing: 0.45 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.8, offset: 0.1, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.5, smoothing: 0.35, curve: 'sqrt' },
        { source: 'onset',        target: 'fractal.fresnel',     strength: 0.5, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.4, smoothing: 0.38 },
        { source: 'beat',         target: 'bloom.strength',      strength: 1.2, offset: 0.15, smoothing: 0.1, curve: 'sqrt' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.025, smoothing: 0.08, curve: 'pulse' },
        { source: 'beat',         target: 'camera.focalLength',  strength: -0.7, offset: 1.7, smoothing: 0.12, curve: 'pulse' },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.5, offset: 0.5, smoothing: 0.4 },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.5, offset: 0.3, smoothing: 0.35 },
        { source: 'beat',         target: 'post.vignetteStrength', strength: 0.35, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'post.cgContrast',     strength: 0.3, offset: 0.9, smoothing: 0.35 },
    ],

    'Quat Mandelbrot Flow': [
        // 4D slice exploration. W-component drifts with bass, 4D rotations on mid/energy.
        // Smooth, organic, flowing. stepGlow reveals 4D cross-section boundaries.
        // Best with: ambient, minimal techno, Japanese jazz, flowing compositions
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 0.6, smoothing: 0.5 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.2, smoothing: 0.42, curve: 'sqrt' },
        { source: 'lowMid',       target: 'fractal.audioMod2',   strength: 0.6, smoothing: 0.45 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.7, smoothing: 0.4 },
        { source: 'upperMid',     target: 'fractal.audioMod3',   strength: 0.5, smoothing: 0.42 },
        { source: 'presence',     target: 'fractal.specular',    strength: 0.35, smoothing: 0.45, curve: 'sqrt' },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 0.8, smoothing: 0.35 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod4', strength: 1.3, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.volumetric',  strength: 0.45, offset: 0.15, smoothing: 0.5, curve: 'sqrt' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.35, smoothing: 0.45, curve: 'sqrt' },
        { source: 'centroid',     target: 'fractal.fresnel',     strength: 0.25, smoothing: 0.45, curve: 'log' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.35, smoothing: 0.48, curve: 'sqrt' },
        { source: 'energy',       target: 'bloom.strength',      strength: 0.5, offset: 0.2, smoothing: 0.42 },
        { source: 'centroid',     target: 'post.dofFocus',       strength: 8.0, offset: 3.0, smoothing: 0.5 },
        { source: 'spectralFlux', target: 'color.cycleSpeed',    strength: 1.8, offset: 0.2, smoothing: 0.4, curve: 'log' },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 1.5, offset: 0.3, smoothing: 0.5, curve: 'sqrt' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.01, smoothing: 0.15, curve: 'pulse' },
        { source: 'energy',       target: 'post.cgSaturation',   strength: 0.3, offset: 0.85, smoothing: 0.45, curve: 'sqrt' },
        { source: 'energy',       target: 'post.cgExposure',     strength: 0.25, offset: 0.9, smoothing: 0.45, curve: 'sqrt' },
    ],

    'Kali Cathedral': [
        // Kaleidoscope symmetry rotation on beat — dramatic. Fold depth breathes, scale drifts.
        // stepGlow fills the kaleidoscopic void, specular catches mirror edges, zoom on drops.
        // Best with: psytrance, progressive trance, world music, kaleidoscopic compositions
        { source: 'subBass',      target: 'fractal.audioMod1',   strength: 1.0, smoothing: 0.35 },
        { source: 'bass',         target: 'fractal.audioBass',   strength: 1.8, smoothing: 0.18 },
        { source: 'lowMid',       target: 'fractal.audioMod3',   strength: 0.6, smoothing: 0.32 },
        { source: 'mid',          target: 'fractal.audioMid',    strength: 0.8, smoothing: 0.28 },
        { source: 'upperMid',     target: 'fractal.specular',    strength: 0.5, smoothing: 0.3, curve: 'sqrt' },
        { source: 'treble',       target: 'fractal.audioTreble', strength: 1.2, smoothing: 0.2 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.audioMod2', strength: 1.8, smoothing: 0.1, curve: 'pulse' },
        { source: 'spectralFlux', target: 'fractal.audioMod4',   strength: 1.0, smoothing: 0.2 },
        { source: 'energy',       target: 'fractal.minRadius',   strength: 0.4, offset: 0.3, smoothing: 0.45 },
        { source: 'energy',       target: 'fractal.fixedRadius', strength: 0.8, offset: 0.6, smoothing: 0.45 },
        { sources: ['beat', 'bass'], combine: 'multiply', target: 'fractal.volumetric', strength: 0.8, offset: 0.1, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.stepGlow',    strength: 0.5, smoothing: 0.35, curve: 'sqrt' },
        { source: 'onset',        target: 'fractal.fresnel',     strength: 0.5, smoothing: 0.1, curve: 'pulse' },
        { source: 'energy',       target: 'fractal.fogTint',     strength: 0.45, smoothing: 0.38 },
        { source: 'beat',         target: 'bloom.strength',      strength: 1.2, offset: 0.15, smoothing: 0.1, curve: 'sqrt' },
        { source: 'onset',        target: 'chromatic.amount',    strength: 0.025, smoothing: 0.08, curve: 'pulse' },
        { source: 'onset',        target: 'grain.intensity',     strength: 0.25, smoothing: 0.08, curve: 'pulse' },
        { source: 'beat',         target: 'camera.focalLength',  strength: -0.7, offset: 1.7, smoothing: 0.12, curve: 'pulse' },
        { source: 'energy',       target: 'engine.rotateSpeed',  strength: 2.5, offset: 0.5, smoothing: 0.4 },
        { source: 'centroid',     target: 'color.cycleSpeed',    strength: 2.5, offset: 0.3, smoothing: 0.35 },
        { source: 'beat',         target: 'post.vignetteStrength', strength: 0.35, smoothing: 0.1, curve: 'pulse' },
        { source: 'bpmBeat',      target: 'post.cgContrast',     strength: 0.35, offset: 0.9, smoothing: 0.12, curve: 'pulse' },
    ],

    'Hyperspace Rave': [
        // All 8 lights driven by frequency bands — full spectrum light show.
        // Each light pulses with its named audio band for immersive multi-light reactivity.
        // Best with: rave, techno, drum & bass, any high-energy electronic music
        // Light intensities driven by their named bands
        { source: 'subBass',   target: 'light.0.intensity', strength: 1.0, curve: 'sqrt' },
        { source: 'treble',    target: 'light.1.intensity', strength: 0.8, curve: 'linear' },
        { source: 'bass',      target: 'light.2.intensity', strength: 1.0, curve: 'square' },
        { source: 'mid',       target: 'light.3.intensity', strength: 0.8, curve: 'linear' },
        { source: 'lowMid',    target: 'light.4.intensity', strength: 0.6, curve: 'sqrt' },
        { source: 'upperMid',  target: 'light.5.intensity', strength: 0.7, curve: 'linear' },
        { source: 'presence',  target: 'light.6.intensity', strength: 0.8, curve: 'exp' },
        { source: 'beat',      target: 'light.7.intensity', strength: 1.0, curve: 'step' },
        // Post-processing
        { source: 'beat',      target: 'bloom.strength',         strength: 0.3, curve: 'pulse' },
        { source: 'energy',    target: 'post.vignetteStrength',  strength: 0.4, curve: 'sqrt', invert: true },
        { source: 'beat',      target: 'post.cgContrast',        strength: 0.2, curve: 'pulse' },
        { source: 'energy',    target: 'post.cgSaturation',      strength: 0.3, curve: 'linear' },
        // Fractal quality
        { source: 'energy',    target: 'fractal.stepGlow',   strength: 0.5, curve: 'sqrt' },
        { source: 'presence',  target: 'fractal.specular',   strength: 0.4, curve: 'linear' },
        { source: 'onset',     target: 'fractal.fresnel',    strength: 0.6, curve: 'pulse' },
    ],
};

// --- Per-Fractal Semantic Labels ---
const FRACTAL_MOD_LABELS = {
    mandelbox: {
        'fractal.audioBass':   'Box Scale Mod (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'Scale Detail (Treble)',
        'fractal.audioMod1':   'Position Drift',
        'fractal.audioMod2':   'Box Fold Width',
        'fractal.audioMod3':   'Sphere Fold Depth',
        'fractal.audioMod4':   'Glow Emission',
    },
    mandelbulb: {
        'fractal.audioBass':   'Power Morph (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'Power Detail (Treble)',
        'fractal.audioMod1':   'Position X Drift',
        'fractal.audioMod2':   'Position Y Drift',
        'fractal.audioMod3':   'Power Wobble',
        'fractal.audioMod4':   'Glow Emission',
    },
    julia3d: {
        'fractal.audioBass':   'C-Shift Real (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'C-Shift Imag (Treble)',
        'fractal.audioMod1':   'C.x Drift',
        'fractal.audioMod2':   'C.y Drift',
        'fractal.audioMod3':   'C.w Drift',
        'fractal.audioMod4':   'Glow Emission',
    },
    sierpinski: {
        'fractal.audioBass':   'Scale Breathing (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'Scale Detail (Treble)',
        'fractal.audioMod1':   'Position Drift',
        'fractal.audioMod2':   'Vertex Spread',
        'fractal.audioMod3':   'Symmetry Break',
        'fractal.audioMod4':   'Glow Emission',
    },
    kalibox: {
        'fractal.audioBass':   'Scale Mod (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'Scale Detail (Treble)',
        'fractal.audioMod1':   'Scale Drift + Position',
        'fractal.audioMod2':   'Kaleidoscope Angle',
        'fractal.audioMod3':   'Fold Depth + Sphere',
        'fractal.audioMod4':   'Glow Emission',
    },
    pseudokleinian: {
        'fractal.audioBass':   'CSize Breathing (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'CSize Z Mod (Treble)',
        'fractal.audioMod1':   'Translation X Drift',
        'fractal.audioMod2':   'Translation Z Drift',
        'fractal.audioMod3':   'Sphere Inversion Threshold',
        'fractal.audioMod4':   'Glow Emission',
    },
    amazingsurf: {
        'fractal.audioBass':   'Scale Mod (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'Scale Detail (Treble)',
        'fractal.audioMod1':   'Position Drift + Scale',
        'fractal.audioMod2':   'Fold Width',
        'fractal.audioMod3':   'Sphere Fold Depth',
        'fractal.audioMod4':   'Glow Emission',
    },
    mengermbox: {
        'fractal.audioBass':   'Scale Mod (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'Scale Detail (Treble)',
        'fractal.audioMod1':   'Position Drift + Scale',
        'fractal.audioMod2':   'Z Fold Width',
        'fractal.audioMod3':   'Sphere Fold Depth',
        'fractal.audioMod4':   'Glow Emission',
    },
    bristorbrot: {
        'fractal.audioBass':   'Y Squaring Bias (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'Z Squaring Bias (Treble)',
        'fractal.audioMod1':   'Position X Drift',
        'fractal.audioMod2':   'Position Y Drift',
        'fractal.audioMod3':   'Bailout Wobble',
        'fractal.audioMod4':   'Glow Emission',
    },
    amazingbox: {
        'fractal.audioBass':   'Scale Mod (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'Scale Detail (Treble)',
        'fractal.audioMod1':   'Position Drift + Scale',
        'fractal.audioMod2':   'Fold Width + Rotation',
        'fractal.audioMod3':   'Sphere Fold Depth',
        'fractal.audioMod4':   'Glow Emission',
    },
    quatmandelbrot: {
        'fractal.audioBass':   '4D Slice W Drift (Bass)',
        'fractal.audioMid':    'Color Shift (Mid)',
        'fractal.audioTreble': 'Detail (Treble)',
        'fractal.audioMod1':   '4D Rotate XW Wobble',
        'fractal.audioMod2':   '4D Rotate YW Wobble',
        'fractal.audioMod3':   'Bailout Wobble',
        'fractal.audioMod4':   'Glow Emission',
    },
};

// Default labels for fractal targets (when no fractal-specific labels are set)
const DEFAULT_FRACTAL_LABELS = {
    'fractal.audioBass':   'Fractal Bass Mod',
    'fractal.audioMid':    'Fractal Mid Mod',
    'fractal.audioTreble': 'Fractal Treble Mod',
    'fractal.audioMod1':   'Fractal Mod 1',
    'fractal.audioMod2':   'Fractal Mod 2',
    'fractal.audioMod3':   'Fractal Mod 3',
    'fractal.audioMod4':   'Fractal Mod 4',
};

// --- Public API ---

export function setModules({ audio, postprocessing, colors, engine, live, lights, compositor }) {
    audioModule = audio;
    postprocessingModule = postprocessing;
    colorsModule = colors;
    engineRef = engine;
    liveModule = live;
    if (lights) lightsModule = lights;
    if (compositor) compositorRef = compositor; // v7.0: Wire compositor for blend/opacity/feedback targets
}

export function isEnabled() { return enabled; }
export function setEnabled(on) { enabled = on; }
export function getBindings() { return bindings; }
export function getSources() { return SOURCE_REGISTRY; }
export function getTargets() { return TARGET_REGISTRY; }
export function getCurves() { return Object.keys(CURVES); }
export function getTemplates() { return TEMPLATES; }
export function getTemplateNames() { return Object.keys(TEMPLATES); }

export function addBinding(source, target, options = {}) {
    const b = createBinding(source, target, options);
    bindings.push(b);
    return b;
}

export function getCombineOperators() {
    return ['multiply', 'add', 'max', 'min', 'diff'];
}

export function setFractalModLabels(fractalType) {
    const labels = FRACTAL_MOD_LABELS[fractalType];
    if (labels) {
        for (const [key, label] of Object.entries(labels)) {
            if (TARGET_REGISTRY[key]) TARGET_REGISTRY[key].label = label;
        }
    } else {
        // Reset to defaults when no fractal-specific labels exist
        for (const [key, label] of Object.entries(DEFAULT_FRACTAL_LABELS)) {
            if (TARGET_REGISTRY[key]) TARGET_REGISTRY[key].label = label;
        }
    }
}

export function removeBinding(index) {
    if (index >= 0 && index < bindings.length) {
        bindings.splice(index, 1);
    }
}

export function clearBindings() {
    bindings = [];
}

export function loadTemplate(name) {
    const template = TEMPLATES[name];
    if (!template) return false;
    bindings = template.map(t => createBinding(t.sources?.[0] || t.source, t.target, t));
    return true;
}

export function updateBinding(index, props) {
    if (index >= 0 && index < bindings.length) {
        Object.assign(bindings[index], props);
    }
}

// --- Per-frame update ---
// Call this from engine.js animate() loop instead of hard-coded bindings

export function update(dt) {
    if (!enabled || !audioModule || !audioModule.isActive() || !audioModule.isReactive()) return;
    if (bindings.length === 0) return;

    for (const b of bindings) {
        const tgtDef = TARGET_REGISTRY[b.target];
        if (!tgtDef) continue;

        // Get combined source value (multi-source or single)
        let val;
        if (b.sources && b.sources.length > 1) {
            const n = b.sources.length;
            for (let i = 0; i < n; i++) _combineBuffer[i] = SOURCE_REGISTRY[b.sources[i]]?.getter() ?? 0;
            switch (b.combine) {
                case 'multiply': val = 1; for (let i = 0; i < n; i++) val *= _combineBuffer[i]; break;
                case 'add':      val = 0; for (let i = 0; i < n; i++) val += _combineBuffer[i]; val /= n; break;
                case 'max':      val = _combineBuffer[0]; for (let i = 1; i < n; i++) if (_combineBuffer[i] > val) val = _combineBuffer[i]; break;
                case 'min':      val = _combineBuffer[0]; for (let i = 1; i < n; i++) if (_combineBuffer[i] < val) val = _combineBuffer[i]; break;
                case 'diff':     val = Math.abs(_combineBuffer[0] - (_combineBuffer[1] || 0)); break;
                default:         val = _combineBuffer[0];
            }
        } else {
            const srcKey = b.sources?.[0] || b.source;
            const srcDef = SOURCE_REGISTRY[srcKey];
            if (!srcDef) continue;
            val = srcDef.getter();
        }

        // Apply curve
        const curveFn = CURVES[b.curve] || CURVES.linear;
        val = curveFn(val);

        // Invert
        if (b.invert) val = 1.0 - val;

        // Apply smoothing
        const s = b.smoothing ?? 0.3;
        b._smoothed = b._smoothed * s + val * (1 - s);

        // Map: offset + smoothed * strength
        const mapped = b.offset + b._smoothed * b.strength;

        // Clamp to target range
        const clamped = Math.max(tgtDef.min, Math.min(tgtDef.max, mapped));

        // Apply to target
        tgtDef.apply(clamped);
    }
}

// --- State (for presets) ---

export function getState() {
    return {
        enabled,
        bindings: bindings.map(b => {
            const s = {
                source: b.source,
                target: b.target,
                strength: b.strength,
                offset: b.offset,
                smoothing: b.smoothing,
                invert: b.invert,
                curve: b.curve,
            };
            if (b.sources && b.sources.length > 1) {
                s.sources = b.sources;
                s.combine = b.combine;
            }
            return s;
        }),
    };
}

export function setState(state) {
    if (!state) return;
    if (state.enabled !== undefined) enabled = state.enabled;
    if (state.bindings) {
        bindings = state.bindings.map(b => createBinding(b.sources?.[0] || b.source, b.target, b));
    }
}

// --- Initialization ---

export function init() {
    // Load default template
    loadTemplate('Subtle');
}
