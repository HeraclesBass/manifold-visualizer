/**
 * audio-worklet-processor.js — Off-thread FFT audio analysis.
 *
 * Runs in the AudioWorklet thread. Performs:
 *   - 2048-point FFT with Hann window
 *   - 7-band perceptual frequency extraction
 *   - Beat detection (onset spike in low end)
 *   - Spectral flux, energy, centroid, onset
 *
 * Sends raw (un-smoothed) results to the main thread via port.postMessage().
 * Main thread handles EMA smoothing at display frame rate.
 */

class AudioAnalysisProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        const N = 2048;
        this.fftSize = N;
        this.halfN = N >> 1;

        // --- Ring buffer for accumulating input samples ---
        this.inputBuffer = new Float32Array(N);
        this.bufferIdx = 0;

        // --- Hann window (pre-computed) ---
        this.hannWindow = new Float32Array(N);
        for (let i = 0; i < N; i++) {
            this.hannWindow[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (N - 1)));
        }

        // --- Bit-reversal lookup table ---
        const bits = Math.round(Math.log2(N));
        this.bitRev = new Uint32Array(N);
        for (let i = 0; i < N; i++) {
            let rev = 0, x = i;
            for (let j = 0; j < bits; j++) {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            this.bitRev[i] = rev;
        }

        // --- Twiddle factors (cos/sin per butterfly stage) ---
        this.twRe = [];
        this.twIm = [];
        for (let size = 2; size <= N; size *= 2) {
            const half = size >> 1;
            const re = new Float32Array(half);
            const im = new Float32Array(half);
            for (let j = 0; j < half; j++) {
                const a = -2 * Math.PI * j / size;
                re[j] = Math.cos(a);
                im[j] = Math.sin(a);
            }
            this.twRe.push(re);
            this.twIm.push(im);
        }

        // --- FFT work buffers (reused each analysis) ---
        this.fftRe = new Float32Array(N);
        this.fftIm = new Float32Array(N);

        // --- Magnitude buffer (dB-normalized 0-1) ---
        this.magnitudes = new Float32Array(this.halfN);
        this.prevMagnitudes = new Float32Array(this.halfN);

        // --- Band bin indices (frequency edges → FFT bin) ---
        const binWidth = sampleRate / N;
        const edges = [20, 60, 250, 500, 2000, 4000, 6000, 20000];
        this.bandBins = new Uint32Array(edges.length);
        for (let i = 0; i < edges.length; i++) {
            this.bandBins[i] = Math.min(this.halfN - 1, Math.floor(edges[i] / binWidth));
        }
        // Per-band gain multipliers (match original audio.js scaling)
        this.bandMult = new Float32Array([1.5, 1.3, 1.5, 2.0, 2.5, 3.0, 4.0]);

        // --- Beat detection state ---
        this.beatHistory = new Float32Array(43);
        this.beatHistIdx = 0;
        this.beatThreshold = 1.3;
        this.beatCooldown = 0;
        // Min interval between beats (~133ms), scaled to analysis frames
        this.beatCooldownMax = Math.max(1, Math.ceil(0.133 * sampleRate / N));

        // --- Onset state ---
        this.prevEnergy = 0;

        // --- BPM auto-detection state ---
        this.beatTimestamps = new Float64Array(64);  // circular buffer of beat onset times
        this.beatTsIdx = 0;
        this.beatTsCount = 0;
        this.bpmAnalysisInterval = Math.ceil(2.0 * sampleRate / N);  // run every ~2s
        this.bpmAnalysisCounter = 0;
        this.detectedBPM = 0;
        this.bpmConfidence = 0;
        // Autocorrelation lag range: 60-200 BPM → intervals in seconds
        // At 60 BPM: 1.0s between beats. At 200 BPM: 0.3s between beats.
        this.bpmMinInterval = 0.3;   // 200 BPM
        this.bpmMaxInterval = 1.0;   // 60 BPM

        // --- Pre-allocated output buffers (avoid per-analysis allocations) ---
        this.bands = new Float32Array(7);
        const specLen = Math.min(128, this.halfN);
        this.specLen = specLen;
        this.spectrum = new Uint8Array(specLen);

        // --- Configuration from main thread ---
        this.sensitivity = 0.5;
        this.port.onmessage = (e) => {
            if (e.data.sensitivity !== undefined) this.sensitivity = e.data.sensitivity;
        };
    }

    process(inputs, outputs) {
        const input = inputs[0];
        const output = outputs[0];
        if (!input || !input.length) return true;

        // Pass through all channels (needed for file/radio playback)
        for (let ch = 0; ch < output.length; ch++) {
            const src = input[Math.min(ch, input.length - 1)];
            if (src && output[ch]) output[ch].set(src);
        }

        // Accumulate first channel into ring buffer
        const mono = input[0];
        for (let i = 0; i < mono.length; i++) {
            this.inputBuffer[this.bufferIdx++] = mono[i];
            if (this.bufferIdx >= this.fftSize) {
                this.bufferIdx = 0;
                this.runAnalysis();
            }
        }

        return true;
    }

    detectBPM() {
        if (this.beatTsCount < 8) return; // need enough beats

        // Collect recent inter-onset intervals from circular timestamp buffer
        const intervals = [];
        const len = this.beatTimestamps.length;
        const count = this.beatTsCount;
        for (let i = 0; i < count - 1; i++) {
            // Walk backward from most recent beat
            const newer = (this.beatTsIdx - 1 - i + len) % len;
            const older = (this.beatTsIdx - 2 - i + len) % len;
            const dt = this.beatTimestamps[newer] - this.beatTimestamps[older];
            if (dt > this.bpmMinInterval && dt < this.bpmMaxInterval) {
                intervals.push(dt);
            }
        }

        if (intervals.length < 4) return;

        // Autocorrelation on interval series to find dominant period
        // Test candidate BPMs from 60 to 200 in 1 BPM steps
        let bestBPM = 0, bestScore = 0;
        for (let bpm = 60; bpm <= 200; bpm++) {
            const targetInterval = 60.0 / bpm;
            let score = 0;
            for (let i = 0; i < intervals.length; i++) {
                // How close is this interval to a multiple/sub-multiple of target?
                const ratio = intervals[i] / targetInterval;
                const nearestInt = Math.round(ratio);
                if (nearestInt >= 1 && nearestInt <= 4) {
                    const error = Math.abs(ratio - nearestInt) / nearestInt;
                    score += Math.exp(-error * 10); // gaussian-like weighting
                }
            }
            score /= intervals.length;
            if (score > bestScore) {
                bestScore = score;
                bestBPM = bpm;
            }
        }

        this.bpmConfidence = bestScore;
        // Only update if confidence is high enough
        if (bestScore > 0.3 && bestBPM > 0) {
            // Smooth BPM changes (don't jump on single detection)
            if (this.detectedBPM === 0) {
                this.detectedBPM = bestBPM;
            } else {
                // Only update if new BPM is within 20% or confidence is very high
                const diff = Math.abs(bestBPM - this.detectedBPM) / this.detectedBPM;
                if (diff < 0.2 || bestScore > 0.6) {
                    this.detectedBPM = Math.round(this.detectedBPM * 0.7 + bestBPM * 0.3);
                }
            }
        }
    }

    runAnalysis() {
        const N = this.fftSize;
        const halfN = this.halfN;
        const re = this.fftRe;
        const im = this.fftIm;
        const sens = this.sensitivity;

        // --- Apply Hann window + bit-reverse copy ---
        for (let i = 0; i < N; i++) {
            re[this.bitRev[i]] = this.inputBuffer[i] * this.hannWindow[i];
        }
        im.fill(0);

        // --- In-place radix-2 Cooley-Tukey FFT ---
        let stage = 0;
        for (let size = 2; size <= N; size <<= 1) {
            const half = size >> 1;
            const twR = this.twRe[stage];
            const twI = this.twIm[stage];
            for (let i = 0; i < N; i += size) {
                for (let j = 0; j < half; j++) {
                    const e = i + j;
                    const o = e + half;
                    const tR = twR[j] * re[o] - twI[j] * im[o];
                    const tI = twR[j] * im[o] + twI[j] * re[o];
                    re[o] = re[e] - tR;
                    im[o] = im[e] - tI;
                    re[e] += tR;
                    im[e] += tI;
                }
            }
            stage++;
        }

        // --- Magnitudes: convert to dB-normalized 0-1 (matching AnalyserNode byte range) ---
        const mag = this.magnitudes;
        const minDb = -100, dbRange = 70; // maxDb=-30, range=70
        for (let i = 0; i < halfN; i++) {
            const linear = Math.sqrt(re[i] * re[i] + im[i] * im[i]) / halfN;
            const db = 20 * Math.log10(linear > 1e-10 ? linear : 1e-10);
            mag[i] = (db - minDb) / dbRange;
            if (mag[i] < 0) mag[i] = 0;
            else if (mag[i] > 1) mag[i] = 1;
        }

        // --- 7-band extraction (raw, un-smoothed) ---
        const bands = this.bands;
        bands.fill(0);
        for (let b = 0; b < 7; b++) {
            const lo = this.bandBins[b];
            const hi = this.bandBins[b + 1];
            let sum = 0;
            const count = Math.max(1, hi - lo);
            for (let i = lo; i < hi && i < halfN; i++) sum += mag[i];
            bands[b] = Math.min(1, (sum / count) * sens * this.bandMult[b]);
        }

        // --- Energy (total spectral level) ---
        let totalEnergy = 0;
        for (let i = 0; i < halfN; i++) totalEnergy += mag[i];
        const rawEnergy = Math.min(1, (totalEnergy / halfN) * sens);

        // --- Beat detection ---
        const beatEnergy = (bands[0] + bands[1]) * 0.5;
        this.beatHistory[this.beatHistIdx] = beatEnergy;
        this.beatHistIdx = (this.beatHistIdx + 1) % this.beatHistory.length;

        let avgBeatEnergy = 0;
        for (let i = 0; i < this.beatHistory.length; i++) avgBeatEnergy += this.beatHistory[i];
        avgBeatEnergy /= this.beatHistory.length;

        let beatEvent = false;
        if (this.beatCooldown > 0) this.beatCooldown--;
        if (beatEnergy > avgBeatEnergy * this.beatThreshold && this.beatCooldown <= 0) {
            beatEvent = true;
            this.beatCooldown = this.beatCooldownMax;

            // Record beat timestamp for BPM detection
            this.beatTimestamps[this.beatTsIdx] = currentTime;
            this.beatTsIdx = (this.beatTsIdx + 1) % this.beatTimestamps.length;
            if (this.beatTsCount < this.beatTimestamps.length) this.beatTsCount++;
        }

        // --- BPM auto-detection via autocorrelation (every ~2s) ---
        this.bpmAnalysisCounter++;
        if (this.bpmAnalysisCounter >= this.bpmAnalysisInterval) {
            this.bpmAnalysisCounter = 0;
            this.detectBPM();
        }

        // --- Spectral flux (sum of positive magnitude differences) ---
        let flux = 0;
        for (let i = 0; i < halfN; i++) {
            const diff = mag[i] - this.prevMagnitudes[i];
            if (diff > 0) flux += diff;
        }
        const rawFlux = Math.min(1, flux / halfN * sens * 30);

        // --- Spectral centroid (weighted average frequency) ---
        let centNum = 0, centDen = 0;
        for (let i = 0; i < halfN; i++) {
            centNum += i * mag[i];
            centDen += mag[i];
        }
        const rawCentroid = centDen > 0 ? Math.min(1, (centNum / centDen) / halfN * sens) : 0;

        // --- Onset (positive energy slope) ---
        const rawOnset = Math.min(1, Math.max(0, rawEnergy - this.prevEnergy) * 8);
        this.prevEnergy = rawEnergy;

        // Save magnitudes for next frame's flux
        this.prevMagnitudes.set(mag);

        // --- Spectrum visualization (first 128 bins, scaled to 0-255) ---
        const specLen = this.specLen;
        const spectrum = this.spectrum;
        for (let i = 0; i < specLen; i++) {
            spectrum[i] = Math.min(255, Math.round(mag[i] * 255));
        }

        // --- Send to main thread ---
        this.port.postMessage({
            bands, beatEvent, rawFlux, rawEnergy, rawCentroid, rawOnset,
            spectrum, timestamp: performance.now(),
            detectedBPM: this.detectedBPM, bpmConfidence: this.bpmConfidence
        });
    }
}

registerProcessor('audio-analysis-processor', AudioAnalysisProcessor);
