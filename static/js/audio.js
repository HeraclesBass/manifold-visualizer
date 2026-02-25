/**
 * audio.js — Enhanced Web Audio API integration with 7-band perceptual analysis,
 * beat detection, spectral flux, radio stream source, BPM clock, and now-playing metadata.
 *
 * Sources: microphone, audio file, Icecast radio stream.
 * Exports smoothed per-band values (0-1) plus beat/flux/energy/bpmBeat signals.
 */

import * as audioCompute from './audio-compute.js';

// --- Audio State ---

let audioCtx = null;
let analyser = null;
let source = null;
let frequencyData = null;
let audioElement = null;
let radioElement = null;

// AudioWorklet state
let workletNode = null;
let workletAvailable = false;
let workletLastSendTime = 0;   // performance.now() when last postMessage sent from worklet
let workletLastReceiveTime = 0; // performance.now() when last message received on main thread
let workletSpectrum = null;    // Uint8Array from worklet for spectrum viz

// Raw values from worklet (un-smoothed, applied per message)
let workletRaw = {
    bands: null, beatEvent: false,
    rawFlux: 0, rawEnergy: 0, rawCentroid: 0, rawOnset: 0
};

// GPU compute FFT state
let gpuComputeAvailable = false;
let gpuTimeDomainData = null;

let active = false;
let reactive = false;
let sensitivity = 0.5;
let sourceType = 'none'; // 'mic' | 'file' | 'radio' | 'none'

// 7 perceptual frequency bands (0-1, EMA smoothed)
let subBass = 0;   // 20-60 Hz
let bass = 0;      // 60-250 Hz
let lowMid = 0;    // 250-500 Hz
let mid = 0;       // 500-2k Hz
let upperMid = 0;  // 2k-4k Hz
let presence = 0;  // 4k-6k Hz
let treble = 0;    // 6k-20k Hz

// Legacy 3-band aliases (combined from 7 bands for backward compat)
let legacyBass = 0;
let legacyMid = 0;
let legacyTreble = 0;

// Beat detection state
let beat = 0;
let beatThreshold = 1.3;
let beatDecay = 0.98;
let beatEnergy = 0;
let beatEnergyHistory = new Float32Array(43); // ~43 frames = ~0.7s at 60fps
let beatHistoryIdx = 0;
let beatCooldown = 0;

// Spectral flux
let spectralFlux = 0;
let prevSpectrum = null;

// Energy
let energy = 0;

// Spectral centroid (weighted average frequency — measures "brightness")
let spectralCentroid = 0;

// Onset (attack slope — rate of energy increase, high for drum hits)
let onset = 0;
let prevEnergy = 0;

// BPM clock
let bpmClock = { bpm: 0, phase: 0, beatSignal: 0 };
let bpmManual = false;       // true when user or radio metadata set BPM
let detectedBPM = 0;         // from worklet autocorrelation
let bpmConfidence = 0;

// Now playing metadata
let nowPlaying = { playing: false, track: '', bpm: 0, key: '', mode: '' };
let nowPlayingPollTimer = null;

// EMA smoothing factor (0 = no smoothing, 1 = frozen)
const SMOOTH = 0.75;

// --- Getters ---

// 7 bands
export function getSubBass() { return subBass; }
export function getBass() { return bass; }
export function getLowMid() { return lowMid; }
export function getMid() { return mid; }
export function getUpperMid() { return upperMid; }
export function getPresence() { return presence; }
export function getTreble() { return treble; }

// Legacy 3-band (backward compat)
export function getLegacyBass() { return legacyBass; }
export function getLegacyMid() { return legacyMid; }
export function getLegacyTreble() { return legacyTreble; }

// Signals
export function getBeat() { return beat; }
export function getSpectralFlux() { return spectralFlux; }
export function getEnergy() { return energy; }
export function getBPMBeat() { return bpmClock.beatSignal; }
export function getSpectralCentroid() { return spectralCentroid; }
export function getOnset() { return onset; }

// State
export function isActive() { return active; }
export function isReactive() { return reactive; }
export function getSensitivity() { return sensitivity; }
export function getSourceType() { return sourceType; }
export function getNowPlaying() { return nowPlaying; }
export function getBPM() { return bpmClock.bpm; }
export function getDetectedBPM() { return detectedBPM; }
export function getBPMConfidence() { return bpmConfidence; }
export function isBPMManual() { return bpmManual; }
export function isWorkletActive() { return workletAvailable && workletNode !== null; }
export function getWorkletLatency() {
    if (!workletAvailable || !workletNode) return -1;
    if (workletLastReceiveTime <= 0 || workletLastSendTime <= 0) return -1;
    return (workletLastReceiveTime - workletLastSendTime) / 1000; // seconds
}
export function isGPUComputeActive() { return gpuComputeAvailable && audioCompute.isInitialized(); }
export function destroyGPUCompute() {
    gpuComputeAvailable = false;
    gpuTimeDomainData = null;
    audioCompute.destroy();
}

/**
 * Initialize GPU compute FFT pipeline. Call after WebGPU device is available.
 * @param {GPUDevice} gpuDevice
 * @returns {boolean} success
 */
export async function initGPUCompute(gpuDevice) {
    if (!audioCtx) {
        // AudioContext not ready yet — will be called again after first audio connect
        const ok = await audioCompute.init(gpuDevice, 48000);
        if (ok) {
            gpuComputeAvailable = true;
            gpuTimeDomainData = new Float32Array(2048);
            console.log('audio.js: GPU compute FFT enabled (pre-context, assumed 48kHz)');
        }
        return ok;
    }
    const ok = await audioCompute.init(gpuDevice, audioCtx.sampleRate);
    if (ok) {
        gpuComputeAvailable = true;
        gpuTimeDomainData = new Float32Array(analyser ? analyser.fftSize : 2048);
        console.log('audio.js: GPU compute FFT enabled at', audioCtx.sampleRate, 'Hz');
    }
    return ok;
}

// --- Setup Audio Context + Analyser ---

async function ensureContext() {
    if (!audioCtx) {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();

        // Try to load AudioWorklet processor for off-thread analysis
        if (audioCtx.audioWorklet) {
            try {
                await audioCtx.audioWorklet.addModule('/static/js/audio-worklet-processor.js');
                workletAvailable = true;
                console.log('audio.js: AudioWorklet loaded — off-thread FFT enabled');
            } catch (err) {
                console.warn('audio.js: AudioWorklet failed, using AnalyserNode fallback:', err.message);
                workletAvailable = false;
            }
        }

        // Always create AnalyserNode (fallback path + spectrum visualization backup)
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 2048;
        analyser.smoothingTimeConstant = 0.6;
        frequencyData = new Uint8Array(analyser.frequencyBinCount);
    }
    if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
    }
}

// --- Create AudioWorklet node and wire message handler ---

function createWorkletNode() {
    if (!workletAvailable || !audioCtx) return null;

    const node = new AudioWorkletNode(audioCtx, 'audio-analysis-processor', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2]
    });

    node.port.onmessage = (e) => {
        const d = e.data;
        workletLastSendTime = d.timestamp;       // performance.now() from worklet thread
        workletLastReceiveTime = performance.now(); // performance.now() on main thread

        // Store raw values — smoothing applied in update() at frame rate
        workletRaw.bands = d.bands;
        workletRaw.beatEvent = d.beatEvent;
        workletRaw.rawFlux = d.rawFlux;
        workletRaw.rawEnergy = d.rawEnergy;
        workletRaw.rawCentroid = d.rawCentroid;
        workletRaw.rawOnset = d.rawOnset;

        // Store spectrum for visualization
        workletSpectrum = d.spectrum;

        // Auto-detected BPM from worklet (only use when no manual BPM set)
        if (d.detectedBPM > 0 && d.bpmConfidence > 0.3 && !bpmManual) {
            detectedBPM = d.detectedBPM;
            bpmConfidence = d.bpmConfidence;
            bpmClock.bpm = detectedBPM;
        }
    };

    // Send current sensitivity
    node.port.postMessage({ sensitivity });

    return node;
}

// --- Disconnect current source ---

function disconnectSource() {
    if (source) {
        try { source.disconnect(); } catch (e) { /* ignore */ }
        source = null;
    }
    if (workletNode) {
        try { workletNode.disconnect(); } catch (e) { /* ignore */ }
        workletNode = null;
    }
    if (audioElement) {
        audioElement.pause();
        audioElement = null;
    }
    if (radioElement) {
        radioElement.pause();
        radioElement = null;
    }
    if (nowPlayingPollTimer) {
        clearInterval(nowPlayingPollTimer);
        nowPlayingPollTimer = null;
    }
}

// --- Stop Audio ---

export function stop() {
    disconnectSource();
    active = false;
    sourceType = 'none';
    subBass = bass = lowMid = mid = upperMid = presence = treble = 0;
    legacyBass = legacyMid = legacyTreble = 0;
    beat = spectralFlux = energy = spectralCentroid = onset = 0;
    prevEnergy = 0;
    bpmClock.beatSignal = 0;
    nowPlaying = { playing: false, track: '', bpm: 0, key: '', mode: '' };
    workletRaw.bands = null;
    workletRaw.beatEvent = false;
    workletSpectrum = null;
}

// --- Microphone Input ---

export async function startMicrophone() {
    await ensureContext();
    disconnectSource();

    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        source = audioCtx.createMediaStreamSource(stream);

        // Always connect analyser (needed for GPU compute time-domain capture)
        source.connect(analyser);

        if (workletAvailable && !gpuComputeAvailable) {
            // Worklet path: source → worklet (analysis only, no output for mic)
            workletNode = createWorkletNode();
            source.connect(workletNode);
            // Don't connect worklet output to destination — mic shouldn't play through speakers
        }
        // When GPU compute active: analyser provides time-domain data, no worklet needed
        // When neither: analyser provides fallback analysis

        active = true;
        sourceType = 'mic';
        return true;
    } catch (err) {
        console.warn('audio.js: Microphone access denied:', err.message);
        active = false;
        sourceType = 'none';
        return false;
    }
}

// --- Audio File Input ---

export async function loadAudioFile(file) {
    await ensureContext();
    disconnectSource();

    audioElement = new Audio();
    audioElement.src = URL.createObjectURL(file);
    audioElement.loop = true;

    await new Promise((resolve, reject) => {
        audioElement.addEventListener('canplaythrough', resolve, { once: true });
        audioElement.addEventListener('error', reject, { once: true });
        audioElement.load();
    });

    source = audioCtx.createMediaElementSource(audioElement);

    // Always connect analyser (needed for GPU compute time-domain capture)
    source.connect(analyser);

    if (workletAvailable && !gpuComputeAvailable) {
        // Worklet path: source → worklet → destination (passthrough for playback)
        workletNode = createWorkletNode();
        source.connect(workletNode);
        workletNode.connect(audioCtx.destination);
    } else {
        // GPU compute or fallback: analyser → destination for playback
        analyser.connect(audioCtx.destination);
    }

    try {
        await audioElement.play();
        active = true;
        reactive = true;
        sourceType = 'file';
    } catch (err) {
        console.error('audio.js: Failed to play audio file:', err);
        active = false;
        sourceType = 'none';
    }
}

// --- Radio Stream Source ---

export async function connectRadioStream(url = '/api/radio/stream') {
    await ensureContext();
    disconnectSource();

    const audio = new Audio();
    audio.crossOrigin = 'anonymous';
    audio.src = url;

    source = audioCtx.createMediaElementSource(audio);

    // Always connect analyser (needed for GPU compute time-domain capture)
    source.connect(analyser);

    if (workletAvailable && !gpuComputeAvailable) {
        workletNode = createWorkletNode();
        source.connect(workletNode);
        workletNode.connect(audioCtx.destination);
    } else {
        // GPU compute or fallback: analyser → destination for playback
        analyser.connect(audioCtx.destination);
    }

    try {
        await audio.play();
        radioElement = audio;
        active = true;
        reactive = true;
        sourceType = 'radio';

        // Start polling now-playing metadata
        fetchNowPlaying();
        nowPlayingPollTimer = setInterval(fetchNowPlaying, 10000);
    } catch (err) {
        console.warn('audio.js: Failed to connect radio stream:', err.message);
        active = false;
        sourceType = 'none';
    }
}

// --- Now Playing Metadata ---

export async function fetchNowPlaying() {
    try {
        const resp = await fetch('/api/radio/now-playing');
        const data = await resp.json();
        nowPlaying = data;
        if (data.bpm && data.bpm > 0) setBPM(data.bpm);
    } catch (e) { /* silent */ }
}

// --- BPM Clock ---

export function setBPM(bpm) {
    bpmClock.bpm = Math.max(0, Math.min(300, bpm));
    // If user sets BPM to 0, re-enable auto-detection
    bpmManual = bpm > 0;
}

function updateBPMClock(dt) {
    if (bpmClock.bpm <= 0) {
        bpmClock.beatSignal = 0;
        return;
    }
    const beatsPerSec = bpmClock.bpm / 60;
    bpmClock.phase += dt * beatsPerSec;
    // Sharp beat pulse that decays exponentially
    const beatFrac = bpmClock.phase % 1.0;
    bpmClock.beatSignal = Math.exp(-beatFrac * 8);
}

// --- Set Sensitivity ---

export function setSensitivity(val) {
    sensitivity = Math.max(0.1, Math.min(1.0, val));
    // Forward to worklet if active
    if (workletNode) {
        workletNode.port.postMessage({ sensitivity });
    }
}

// --- Set Reactive Mode ---

export function setReactive(on) {
    reactive = on;
}

// --- Frequency bin → Hz mapping ---
// With fftSize=2048, sampleRate=44100 (or 48000): binWidth = sampleRate / fftSize
// bin i covers [i*binWidth, (i+1)*binWidth]

function getBinForFreq(freq) {
    if (!audioCtx) return 0;
    const binWidth = audioCtx.sampleRate / analyser.fftSize;
    return Math.floor(freq / binWidth);
}

// --- Analyze Frequency Data (7 perceptual bands + beat + flux + energy) ---

function analyze(dt) {
    if (!analyser || !active) return;

    analyser.getByteFrequencyData(frequencyData);
    const bins = frequencyData.length; // 1024 bins

    // Perceptual band boundaries (Hz)
    const bandEdges = [20, 60, 250, 500, 2000, 4000, 6000, 20000];
    const bandBins = bandEdges.map(f => Math.min(bins - 1, getBinForFreq(f)));

    // Sum each band
    function bandAvg(startBin, endBin) {
        let sum = 0;
        const count = Math.max(1, endBin - startBin);
        for (let i = startBin; i < endBin && i < bins; i++) sum += frequencyData[i];
        return sum / (count * 255);
    }

    const rawSubBass  = Math.min(1, bandAvg(bandBins[0], bandBins[1]) * sensitivity * 1.5);
    const rawBass     = Math.min(1, bandAvg(bandBins[1], bandBins[2]) * sensitivity * 1.3);
    const rawLowMid   = Math.min(1, bandAvg(bandBins[2], bandBins[3]) * sensitivity * 1.5);
    const rawMid      = Math.min(1, bandAvg(bandBins[3], bandBins[4]) * sensitivity * 2.0);
    const rawUpperMid = Math.min(1, bandAvg(bandBins[4], bandBins[5]) * sensitivity * 2.5);
    const rawPresence = Math.min(1, bandAvg(bandBins[5], bandBins[6]) * sensitivity * 3.0);
    const rawTreble   = Math.min(1, bandAvg(bandBins[6], bandBins[7]) * sensitivity * 4.0);

    // EMA smoothing
    subBass  = subBass  * SMOOTH + rawSubBass  * (1 - SMOOTH);
    bass     = bass     * SMOOTH + rawBass     * (1 - SMOOTH);
    lowMid   = lowMid   * SMOOTH + rawLowMid   * (1 - SMOOTH);
    mid      = mid      * SMOOTH + rawMid      * (1 - SMOOTH);
    upperMid = upperMid * SMOOTH + rawUpperMid * (1 - SMOOTH);
    presence = presence * SMOOTH + rawPresence * (1 - SMOOTH);
    treble   = treble   * SMOOTH + rawTreble   * (1 - SMOOTH);

    // Legacy 3-band (backward compat for engine.js fallback)
    legacyBass   = (subBass + bass) / 2;
    legacyMid    = (lowMid + mid + upperMid) / 3;
    legacyTreble = (presence + treble) / 2;

    // --- Energy (total spectral energy) ---
    let totalEnergy = 0;
    for (let i = 0; i < bins; i++) totalEnergy += frequencyData[i];
    energy = energy * SMOOTH + (totalEnergy / (bins * 255)) * sensitivity * (1 - SMOOTH);

    // --- Beat Detection (onset detection via energy spike) ---
    const currentBeatEnergy = (rawSubBass + rawBass) * 0.5; // focus on low end
    beatEnergyHistory[beatHistoryIdx] = currentBeatEnergy;
    beatHistoryIdx = (beatHistoryIdx + 1) % beatEnergyHistory.length;

    // Average energy over history
    let avgEnergy = 0;
    for (let i = 0; i < beatEnergyHistory.length; i++) avgEnergy += beatEnergyHistory[i];
    avgEnergy /= beatEnergyHistory.length;

    // Beat triggers when current > threshold * average
    if (beatCooldown > 0) beatCooldown--;
    if (currentBeatEnergy > avgEnergy * beatThreshold && beatCooldown <= 0) {
        beat = 1.0;
        beatCooldown = 8; // ~133ms at 60fps
    } else {
        beat *= beatDecay;
    }

    // --- Spectral Flux (sum of positive spectral differences) ---
    if (prevSpectrum) {
        let flux = 0;
        for (let i = 0; i < bins; i++) {
            const diff = frequencyData[i] - prevSpectrum[i];
            if (diff > 0) flux += diff;
        }
        const rawFlux = Math.min(1, flux / (bins * 30) * sensitivity);
        spectralFlux = spectralFlux * SMOOTH + rawFlux * (1 - SMOOTH);
    }

    // Copy current spectrum for next frame
    if (!prevSpectrum) prevSpectrum = new Uint8Array(bins);
    prevSpectrum.set(frequencyData);

    // --- Spectral Centroid (weighted average frequency — measures "brightness") ---
    let centroidNum = 0, centroidDen = 0;
    for (let i = 0; i < bins; i++) {
        centroidNum += i * frequencyData[i];
        centroidDen += frequencyData[i];
    }
    const rawCentroid = centroidDen > 0 ? (centroidNum / centroidDen) / bins : 0;
    spectralCentroid = spectralCentroid * SMOOTH + rawCentroid * sensitivity * (1 - SMOOTH);

    // --- Onset (attack slope — rate of energy increase) ---
    const rawOnset = Math.max(0, energy - prevEnergy) * 8.0;
    onset = onset * 0.5 + Math.min(1, rawOnset) * 0.5;
    prevEnergy = energy;

    // BPM clock
    updateBPMClock(dt);
}

// --- Update UI Levels ---

function updateLevelDisplays() {
    const bassEl = document.getElementById('audio-bass');
    const midEl = document.getElementById('audio-mid');
    const trebleEl = document.getElementById('audio-treble');
    const beatEl = document.getElementById('audio-beat');

    if (bassEl) bassEl.textContent = active ? legacyBass.toFixed(2) : '-';
    if (midEl) midEl.textContent = active ? legacyMid.toFixed(2) : '-';
    if (trebleEl) trebleEl.textContent = active ? legacyTreble.toFixed(2) : '-';
    if (beatEl) beatEl.textContent = active ? beat.toFixed(2) : '-';
}

// --- Apply worklet data with EMA smoothing at frame rate ---

function applyWorkletData(dt) {
    const raw = workletRaw;
    if (!raw.bands) return;

    // 7-band EMA smoothing (same SMOOTH factor as AnalyserNode path)
    subBass  = subBass  * SMOOTH + raw.bands[0] * (1 - SMOOTH);
    bass     = bass     * SMOOTH + raw.bands[1] * (1 - SMOOTH);
    lowMid   = lowMid   * SMOOTH + raw.bands[2] * (1 - SMOOTH);
    mid      = mid      * SMOOTH + raw.bands[3] * (1 - SMOOTH);
    upperMid = upperMid * SMOOTH + raw.bands[4] * (1 - SMOOTH);
    presence = presence * SMOOTH + raw.bands[5] * (1 - SMOOTH);
    treble   = treble   * SMOOTH + raw.bands[6] * (1 - SMOOTH);

    // Legacy 3-band
    legacyBass   = (subBass + bass) / 2;
    legacyMid    = (lowMid + mid + upperMid) / 3;
    legacyTreble = (presence + treble) / 2;

    // Energy
    energy = energy * SMOOTH + raw.rawEnergy * (1 - SMOOTH);

    // Spectral flux
    spectralFlux = spectralFlux * SMOOTH + raw.rawFlux * (1 - SMOOTH);

    // Spectral centroid
    spectralCentroid = spectralCentroid * SMOOTH + raw.rawCentroid * (1 - SMOOTH);

    // Onset (faster decay for transient response)
    onset = onset * 0.5 + raw.rawOnset * 0.5;

    // Beat: worklet sends events, main thread handles visual decay
    if (raw.beatEvent) {
        beat = 1.0;
        raw.beatEvent = false; // consume the event
    } else {
        beat *= beatDecay;
    }

    // BPM clock (frame-rate dependent)
    updateBPMClock(dt);

    // Store spectrum data for getFrequencyData() compat
    if (workletSpectrum) {
        if (!frequencyData || frequencyData.length !== workletSpectrum.length) {
            frequencyData = new Uint8Array(workletSpectrum.length);
        }
        frequencyData.set(workletSpectrum);
    }
}

// --- Apply GPU compute data with EMA smoothing at frame rate ---

function applyGPUComputeData(result, dt) {
    // 7-band EMA smoothing from GPU compute result
    subBass  = subBass  * SMOOTH + result.bands[0] * (1 - SMOOTH);
    bass     = bass     * SMOOTH + result.bands[1] * (1 - SMOOTH);
    lowMid   = lowMid   * SMOOTH + result.bands[2] * (1 - SMOOTH);
    mid      = mid      * SMOOTH + result.bands[3] * (1 - SMOOTH);
    upperMid = upperMid * SMOOTH + result.bands[4] * (1 - SMOOTH);
    presence = presence * SMOOTH + result.bands[5] * (1 - SMOOTH);
    treble   = treble   * SMOOTH + result.bands[6] * (1 - SMOOTH);

    // Legacy 3-band
    legacyBass   = (subBass + bass) / 2;
    legacyMid    = (lowMid + mid + upperMid) / 3;
    legacyTreble = (presence + treble) / 2;

    // Energy + flux + centroid
    energy = energy * SMOOTH + result.rawEnergy * (1 - SMOOTH);
    spectralFlux = spectralFlux * SMOOTH + result.rawFlux * (1 - SMOOTH);
    spectralCentroid = spectralCentroid * SMOOTH + result.rawCentroid * (1 - SMOOTH);

    // Onset (faster decay for transient response)
    onset = onset * 0.5 + result.rawOnset * 0.5;

    // Beat: GPU compute sends events as 1.0/0.0
    if (result.beatEvent) {
        beat = 1.0;
    } else {
        beat *= beatDecay;
    }

    // BPM clock
    updateBPMClock(dt);
}

// --- Per-Frame Update ---

export function update(dt) {
    if (!active) return;

    if (gpuComputeAvailable && analyser) {
        // GPU compute path: feed time-domain samples from AnalyserNode
        if (!gpuTimeDomainData || gpuTimeDomainData.length !== analyser.fftSize) {
            gpuTimeDomainData = new Float32Array(analyser.fftSize);
        }
        analyser.getFloatTimeDomainData(gpuTimeDomainData);
        audioCompute.feedSamples(gpuTimeDomainData);
        audioCompute.analyze(sensitivity).catch(() => {}); // async, non-blocking

        const result = audioCompute.getLastResult();
        if (result) {
            applyGPUComputeData(result, dt);
        } else if (workletAvailable && workletNode) {
            // GPU compute hasn't produced a result yet — use worklet as interim
            applyWorkletData(dt);
        } else {
            analyze(dt);
        }
    } else if (workletAvailable && workletNode) {
        // Worklet path: apply smoothed data at frame rate
        applyWorkletData(dt);
    } else {
        // Fallback: AnalyserNode FFT on main thread
        analyze(dt);
    }

    updateLevelDisplays();
}

// --- Raw frequency data access (for spectrum visualization) ---

export function getFrequencyData() {
    return frequencyData;
}

export function getFrequencyBinCount() {
    if (workletAvailable && workletNode && workletSpectrum) {
        return workletSpectrum.length;
    }
    return analyser ? analyser.frequencyBinCount : 0;
}

// --- Recording Stream (for HQ video capture) ---

let recordingDest = null;

/**
 * Create a MediaStream tapping the audio output for recording.
 * Connects the output node to a MediaStreamDestination in parallel with speakers.
 */
export function createRecordingStream() {
    if (!audioCtx || !active) return null;
    stopRecordingStream(); // clean up any previous
    recordingDest = audioCtx.createMediaStreamDestination();
    try {
        if (workletNode) {
            workletNode.connect(recordingDest);
        } else if (analyser) {
            analyser.connect(recordingDest);
        } else {
            return null;
        }
    } catch (e) {
        console.warn('audio: createRecordingStream connect failed:', e.message);
        recordingDest = null;
        return null;
    }
    return recordingDest.stream;
}

/**
 * Disconnect and clean up the recording stream tap.
 */
export function stopRecordingStream() {
    if (!recordingDest) return;
    try {
        if (workletNode) workletNode.disconnect(recordingDest);
        else if (analyser) analyser.disconnect(recordingDest);
    } catch (e) { /* already disconnected */ }
    recordingDest = null;
}

// --- State (for presets) ---

export function getState() {
    return { sensitivity, reactive, bpm: bpmClock.bpm };
}

export function setState(state) {
    if (state.sensitivity !== undefined) setSensitivity(state.sensitivity);
    if (state.reactive !== undefined) setReactive(state.reactive);
    if (state.bpm !== undefined) setBPM(state.bpm);
}

// --- Initialization ---

export function init() {
    // Microphone button
    const micBtn = document.getElementById('audio-mic-btn');
    if (micBtn) {
        micBtn.addEventListener('click', async () => {
            if (active && sourceType === 'mic') {
                stop();
                micBtn.classList.remove('active');
            } else {
                const ok = await startMicrophone();
                if (ok) {
                    micBtn.classList.add('active');
                    document.getElementById('audio-file-btn')?.classList.remove('active');
                    document.getElementById('audio-radio-btn')?.classList.remove('active');
                    const np = document.getElementById('now-playing-panel');
                    if (np) np.style.display = 'none';
                }
            }
        });
    }

    // File input button + hidden input
    const fileBtn = document.getElementById('audio-file-btn');
    const fileInput = document.getElementById('audio-file-input');
    if (fileBtn && fileInput) {
        fileBtn.addEventListener('click', () => fileInput.click());
        fileInput.addEventListener('change', async () => {
            if (fileInput.files.length > 0) {
                fileBtn.textContent = 'Loading...';
                try {
                    await loadAudioFile(fileInput.files[0]);
                    if (active) {
                        fileBtn.classList.add('active');
                        fileBtn.textContent = 'Playing';
                        document.getElementById('audio-mic-btn')?.classList.remove('active');
                        document.getElementById('audio-radio-btn')?.classList.remove('active');
                        const np = document.getElementById('now-playing-panel');
                        if (np) np.style.display = 'none';
                        // Auto-enable reactive mode
                        const reactiveToggle = document.getElementById('audio-reactive-toggle');
                        if (reactiveToggle && !reactiveToggle.checked) {
                            reactiveToggle.checked = true;
                            reactiveToggle.dispatchEvent(new Event('change'));
                        }
                    } else {
                        fileBtn.textContent = 'Failed';
                        setTimeout(() => { fileBtn.textContent = 'File'; }, 2000);
                    }
                } catch (err) {
                    console.error('audio.js: File load error:', err);
                    fileBtn.textContent = 'Error';
                    setTimeout(() => { fileBtn.textContent = 'File'; }, 2000);
                }
            }
        });
    }

    // Radio stream button
    const radioBtn = document.getElementById('audio-radio-btn');
    if (radioBtn) {
        radioBtn.addEventListener('click', async () => {
            if (active && sourceType === 'radio') {
                stop();
                radioBtn.classList.remove('active');
                const np = document.getElementById('now-playing-panel');
                if (np) np.style.display = 'none';
            } else {
                radioBtn.textContent = 'Connecting...';
                try {
                    await connectRadioStream();
                    if (active) {
                        radioBtn.classList.add('active');
                        radioBtn.textContent = 'Radio';
                        document.getElementById('audio-mic-btn')?.classList.remove('active');
                        const fb = document.getElementById('audio-file-btn');
                        if (fb) { fb.classList.remove('active'); fb.textContent = 'File'; }
                        const np = document.getElementById('now-playing-panel');
                        if (np) np.style.display = 'block';
                        // Auto-enable reactive mode
                        const reactiveToggle = document.getElementById('audio-reactive-toggle');
                        if (reactiveToggle && !reactiveToggle.checked) {
                            reactiveToggle.checked = true;
                            reactiveToggle.dispatchEvent(new Event('change'));
                        }
                    } else {
                        radioBtn.textContent = 'Failed';
                        setTimeout(() => { radioBtn.textContent = 'Radio'; }, 2000);
                    }
                } catch (err) {
                    console.warn('audio.js: Radio connect error:', err);
                    radioBtn.textContent = 'Offline';
                    setTimeout(() => { radioBtn.textContent = 'Radio'; }, 2000);
                }
            }
        });
    }

    // Reactive toggle
    const reactiveToggle = document.getElementById('audio-reactive-toggle');
    if (reactiveToggle) {
        reactiveToggle.addEventListener('change', () => setReactive(reactiveToggle.checked));
    }

    // Sensitivity slider
    const sensSlider = document.getElementById('audio-sensitivity-slider');
    const sensValue = document.getElementById('audio-sensitivity-value');
    if (sensSlider) {
        sensSlider.addEventListener('input', () => {
            const v = parseFloat(sensSlider.value);
            if (sensValue) sensValue.textContent = v.toFixed(1);
            setSensitivity(v);
        });
    }

    // BPM slider
    const bpmSlider = document.getElementById('bpm-slider');
    const bpmValue = document.getElementById('bpm-value');
    if (bpmSlider) {
        bpmSlider.addEventListener('input', () => {
            const v = parseInt(bpmSlider.value);
            if (bpmValue) bpmValue.textContent = v;
            setBPM(v);
        });
    }
}
