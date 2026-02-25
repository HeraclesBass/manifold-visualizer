/**
 * ui.js — UI controller, tabs, keyboard shortcuts, event binding.
 * Includes wiring for React (reactivity bindings) and Live (performance) tabs.
 */
import * as engine from './engine.js';

let shortcutOverlayVisible = false;
const shortcuts = {};
let spectrumAnimFrame = null;

// --- Initialize UI ---
export function init() {
    const manifoldSelect = document.getElementById('manifold-select');
    const resolutionSlider = document.getElementById('resolution-slider');
    const resolutionValue = document.getElementById('resolution-value');
    const curvatureToggle = document.getElementById('curvature-toggle');
    const autorotateToggle = document.getElementById('autorotate-toggle');
    const rotateSpeedSlider = document.getElementById('rotate-speed-slider');
    const rotateSpeedValue = document.getElementById('rotate-speed-value');
    const rotateSpeedGroup = document.getElementById('rotate-speed-group');

    // Manifold selector — await param build before loading manifold
    manifoldSelect.addEventListener('change', async () => {
        await engine.fetchAndBuildParams(manifoldSelect.value);
        engine.loadManifold();
        updateMeshOnlyControls(manifoldSelect.value);
    });

    // Hide mesh-only controls on init for default GPU fractal
    updateMeshOnlyControls(manifoldSelect.value);

    // Resolution
    resolutionSlider.addEventListener('input', () => {
        resolutionValue.textContent = resolutionSlider.value;
    });
    resolutionSlider.addEventListener('change', () => engine.loadManifold());

    // Display mode
    document.querySelectorAll('input[name="display-mode"]').forEach(r => {
        r.addEventListener('change', () => engine.updateMesh(false));
    });

    // Curvature toggle
    curvatureToggle.addEventListener('change', () => engine.updateMesh(false));

    // Auto-rotate
    autorotateToggle.addEventListener('change', () => {
        const enabled = autorotateToggle.checked;
        const speed = parseFloat(rotateSpeedSlider.value);
        engine.setAutoRotate(enabled, speed);
        rotateSpeedGroup.style.display = enabled ? 'block' : 'none';
    });

    rotateSpeedSlider.addEventListener('input', () => {
        const v = parseFloat(rotateSpeedSlider.value);
        rotateSpeedValue.textContent = v.toFixed(1);
        engine.setAutoRotate(true, v);
    });

    // Hide cursor
    const hideCursorToggle = document.getElementById('hide-cursor-toggle');
    if (hideCursorToggle) {
        hideCursorToggle.addEventListener('change', () => {
            document.body.classList.toggle('cursor-hidden', hideCursorToggle.checked);
        });
    }

    // Auto-play speed
    const autoplaySpeedSlider = document.getElementById('autoplay-speed-slider');
    const autoplaySpeedValue = document.getElementById('autoplay-speed-value');
    if (autoplaySpeedSlider) {
        autoplaySpeedSlider.addEventListener('input', () => {
            const v = parseFloat(autoplaySpeedSlider.value);
            if (autoplaySpeedValue) autoplaySpeedValue.textContent = v.toFixed(1);
            engine.setAutoPlaySpeed(v);
        });
    }

    // Fly speed
    const flySpeedSlider = document.getElementById('fly-speed-slider');
    const flySpeedValue = document.getElementById('fly-speed-value');
    if (flySpeedSlider) {
        flySpeedSlider.addEventListener('input', () => {
            const v = parseFloat(flySpeedSlider.value);
            if (flySpeedValue) flySpeedValue.textContent = v.toFixed(1);
            engine.setFlySpeed(v);
        });
    }

    // GPU Fractal focal length
    const gpuFocalSlider = document.getElementById('gpu-focal-length-slider');
    const gpuFocalValue = document.getElementById('gpu-focal-length-value');
    if (gpuFocalSlider) {
        gpuFocalSlider.addEventListener('input', () => {
            const v = parseFloat(gpuFocalSlider.value);
            if (gpuFocalValue) gpuFocalValue.textContent = v.toFixed(1);
            engine.setGPUFractalFocalLength(v);
        });
    }

    // CSG controls
    const csgModeSelect = document.getElementById('csg-mode-select');
    if (csgModeSelect) {
        csgModeSelect.addEventListener('change', () => {
            const mode = parseInt(csgModeSelect.value);
            engine.setFractalUniform('uCsgMode', mode);
            const csgCtrl = document.getElementById('csg-controls');
            if (csgCtrl) csgCtrl.style.display = mode > 0 ? 'block' : 'none';
            const smoothCtrl = document.getElementById('csg-smooth-controls');
            if (smoothCtrl) smoothCtrl.style.display = mode === 4 ? 'block' : 'none';
        });
    }
    const csgSecondSelect = document.getElementById('csg-second-type-select');
    if (csgSecondSelect) {
        const typeMap = { mandelbulb: 0, julia3d: 1, mandelbox: 2, sierpinski: 3, kalibox: 4,
                          pseudokleinian: 5, amazingsurf: 6, mengermbox: 7,
                          bristorbrot: 8, amazingbox: 9, quatmandelbrot: 10 };
        csgSecondSelect.addEventListener('change', () => {
            engine.setFractalUniform('uCsgSecondType', typeMap[csgSecondSelect.value] ?? 0);
        });
    }
    wireEffectSlider('csg-smooth-slider', (v) => {
        engine.setFractalUniform('uCsgSmoothK', v);
        const val = document.getElementById('csg-smooth-value');
        if (val) val.textContent = v.toFixed(2);
    });

    // Screenshot
    document.getElementById('screenshot-btn').addEventListener('click', () => engine.takeScreenshot());

    // Reset camera
    document.getElementById('reset-camera-btn').addEventListener('click', () => engine.resetCamera());

    // Recording buttons
    const recStartBtn = document.getElementById('record-start-btn');
    const recStopBtn = document.getElementById('record-stop-btn');
    if (recStartBtn) {
        recStartBtn.addEventListener('click', () => {
            engine.startRecording();
            recStartBtn.classList.add('active');
        });
    }
    if (recStopBtn) {
        recStopBtn.addEventListener('click', () => {
            engine.stopRecording();
            if (recStartBtn) recStartBtn.classList.remove('active');
        });
    }

    // Morph controls
    const morphSlider = document.getElementById('morph-factor-slider');
    const morphValue = document.getElementById('morph-factor-value');
    if (morphSlider) {
        morphSlider.addEventListener('input', () => {
            const v = parseFloat(morphSlider.value);
            if (morphValue) morphValue.textContent = v.toFixed(2);
            engine.setMorphFactor(v);
            engine.enableMorph(v > 0);
        });
    }
    const morphAutoBtn = document.getElementById('morph-auto-btn');
    if (morphAutoBtn) {
        morphAutoBtn.addEventListener('click', () => {
            const isActive = morphAutoBtn.classList.toggle('active');
            engine.enableMorph(isActive);
            engine.setMorphAutoPlay(isActive);
        });
    }

    // Animation path selector — uses dynamic import to avoid hard dependency
    const animPathSelect = document.getElementById('anim-path-select');
    if (animPathSelect) {
        animPathSelect.addEventListener('change', async () => {
            try {
                const animMod = await import('./animation.js');
                if (animMod.loadPath) animMod.loadPath(animPathSelect.value);
            } catch (e) { /* animation module not available */ }
        });
    }

    // Effect toggles & sliders
    initEffectsPanel();

    // Tab system (icon rail)
    initTabs();

    // Sidebar resize + collapse
    initSidebarResize();
    initSidebarCollapse();

    // Reactivity panel
    initReactPanel();

    // Live performance panel
    initLivePanel();

    // Journey panel
    initJourneyPanel();

    // Keyboard shortcuts
    initKeyboardShortcuts();

    // Fullscreen controls
    initFullscreenControls();

    // v9.0: GPU status indicator (auto-connect, no modal)
    initGPUStatus();
    initHQRender();
}

// --- Mesh-Only Controls Visibility ---
function updateMeshOnlyControls(type) {
    const isGPU = engine.getGPUFractals().includes(type);
    const meshControls1 = document.getElementById('mesh-only-controls');
    const meshControls2 = document.getElementById('mesh-only-controls-2');
    if (meshControls1) meshControls1.classList.toggle('hidden', isGPU);
    if (meshControls2) meshControls2.classList.toggle('hidden', isGPU);

    // Show/hide GPU-fractal-only controls
    document.querySelectorAll('.gpu-fractal-only').forEach(el => {
        el.style.display = isGPU ? 'block' : 'none';
    });

    // Update semantic labels for fractal mod targets
    const reactivityMod = engine.getReactivityModule?.();
    if (isGPU && reactivityMod && reactivityMod.setFractalModLabels) {
        reactivityMod.setFractalModLabels(type);
    }

    // Auto-switch reactivity template to GPU Fractal Focus when selecting a GPU fractal
    if (isGPU) {
        const templateSelect = document.getElementById('react-template-select');
        if (templateSelect && reactivityMod) {
            const current = templateSelect.value;
            const generalTemplates = ['', 'Subtle', 'Intense', 'Ambient Flow'];
            if (generalTemplates.includes(current)) {
                templateSelect.value = 'GPU Fractal Focus';
                reactivityMod.loadTemplate('GPU Fractal Focus');
            }
        }
    }

    // Re-render bindings to show updated labels
    renderBindingsList();
}

// --- Effects Panel ---
function initEffectsPanel() {
    // Bloom
    wireEffectToggle('bloom-toggle', (on) => {
        engine.enableBloom(on);
        const ctrl = document.getElementById('bloom-controls');
        if (ctrl) ctrl.style.display = on ? 'block' : 'none';
    });
    wireEffectSlider('bloom-strength-slider', (v) => {
        engine.setBloomParams({ strength: v });
        const val = document.getElementById('bloom-strength-value');
        if (val) val.textContent = v.toFixed(1);
    });
    wireEffectSlider('bloom-threshold-slider', (v) => {
        engine.setBloomParams({ threshold: v });
        const val = document.getElementById('bloom-threshold-value');
        if (val) val.textContent = v.toFixed(2);
    });
    wireEffectSlider('bloom-radius-slider', (v) => {
        engine.setBloomParams({ radius: v });
        const val = document.getElementById('bloom-radius-value');
        if (val) val.textContent = v.toFixed(1);
    });

    // Chromatic aberration
    wireEffectToggle('chromatic-toggle', (on) => {
        engine.enableChromatic(on);
        const ctrl = document.getElementById('chromatic-controls');
        if (ctrl) ctrl.style.display = on ? 'block' : 'none';
    });
    wireEffectSlider('chromatic-amount-slider', (v) => {
        engine.setChromaticAberration(v);
        const val = document.getElementById('chromatic-amount-value');
        if (val) val.textContent = v.toFixed(3);
    });

    // Film grain
    wireEffectToggle('grain-toggle', (on) => {
        engine.enableGrain(on);
        const ctrl = document.getElementById('grain-controls');
        if (ctrl) ctrl.style.display = on ? 'block' : 'none';
    });
    wireEffectSlider('grain-intensity-slider', (v) => {
        engine.setFilmGrain(v);
        const val = document.getElementById('grain-intensity-value');
        if (val) val.textContent = v.toFixed(2);
    });

    // Depth of field
    wireEffectToggle('dof-toggle', (on) => {
        engine.enableDOF(on);
        const ctrl = document.getElementById('dof-controls');
        if (ctrl) ctrl.style.display = on ? 'block' : 'none';
    });
    wireEffectSlider('dof-focal-slider', (v) => {
        engine.setDOFParams({ focalLength: v });
        const val = document.getElementById('dof-focal-value');
        if (val) val.textContent = v.toFixed(1);
    });
    wireEffectSlider('dof-aperture-slider', (v) => {
        engine.setDOFParams({ aperture: v });
        const val = document.getElementById('dof-aperture-value');
        if (val) val.textContent = v.toFixed(3);
    });

    // Temporal accumulation
    wireEffectToggle('temporal-toggle', (on) => {
        engine.enableTemporal(on);
        const ctrl = document.getElementById('temporal-controls');
        if (ctrl) ctrl.style.display = on ? 'block' : 'none';
    });
    wireEffectSlider('temporal-strength-slider', (v) => {
        engine.setTemporalStrength(v);
        const val = document.getElementById('temporal-strength-value');
        if (val) val.textContent = v.toFixed(2);
    });

    // Tone mapping
    const toneMappingSelect = document.getElementById('tone-mapping-select');
    if (toneMappingSelect) {
        toneMappingSelect.addEventListener('change', () => {
            engine.setToneMappingMode(parseInt(toneMappingSelect.value));
        });
    }

    // Color grading
    wireEffectToggle('color-grading-toggle', (on) => {
        engine.enableColorGrading(on);
        const ctrl = document.getElementById('color-grading-controls');
        if (ctrl) ctrl.style.display = on ? 'block' : 'none';
    });
    wireEffectSlider('cg-exposure-slider', (v) => {
        engine.setColorGradingParams({ exposure: v });
        const val = document.getElementById('cg-exposure-value');
        if (val) val.textContent = v.toFixed(2);
    });
    wireEffectSlider('cg-contrast-slider', (v) => {
        engine.setColorGradingParams({ contrast: v });
        const val = document.getElementById('cg-contrast-value');
        if (val) val.textContent = v.toFixed(2);
    });
    wireEffectSlider('cg-saturation-slider', (v) => {
        engine.setColorGradingParams({ saturation: v });
        const val = document.getElementById('cg-saturation-value');
        if (val) val.textContent = v.toFixed(2);
    });

    // Vignette
    wireEffectToggle('vignette-toggle', (on) => {
        engine.enableVignette(on);
        const ctrl = document.getElementById('vignette-controls');
        if (ctrl) ctrl.style.display = on ? 'block' : 'none';
    });
    wireEffectSlider('vignette-strength-slider', (v) => {
        engine.setVignetteParams({ strength: v });
        const val = document.getElementById('vignette-strength-value');
        if (val) val.textContent = v.toFixed(2);
    });
    wireEffectSlider('vignette-softness-slider', (v) => {
        engine.setVignetteParams({ softness: v });
        const val = document.getElementById('vignette-softness-value');
        if (val) val.textContent = v.toFixed(2);
    });

    // Background grid
    initBackgroundGrid();

    // Volumetric intensity (GPU fractal only — visibility managed by updateMeshOnlyControls)
    wireEffectSlider('volumetric-intensity-slider', (v) => {
        engine.setFractalUniform('uVolumetricIntensity', v);
        const val = document.getElementById('volumetric-intensity-value');
        if (val) val.textContent = v.toFixed(2);
    });

    // --- Step Glow (v5.0) ---
    wireEffectSlider('step-glow-slider', (v) => {
        engine.setFractalUniform('uStepGlow', v);
        const val = document.getElementById('step-glow-value');
        if (val) val.textContent = v.toFixed(2);
    });

    // --- Specular + Fresnel (v5.0) ---
    wireEffectSlider('specular-strength-slider', (v) => {
        engine.setFractalUniform('uSpecularStrength', v);
        const val = document.getElementById('specular-strength-value');
        if (val) val.textContent = v.toFixed(2);
    });
    wireEffectSlider('fresnel-strength-slider', (v) => {
        engine.setFractalUniform('uFresnelStrength', v);
        const val = document.getElementById('fresnel-strength-value');
        if (val) val.textContent = v.toFixed(2);
    });

    // --- Visual Quality Controls (v4.0) ---

    // Orbit Trap mode
    const orbitTrapSelect = document.getElementById('orbit-trap-select');
    if (orbitTrapSelect) {
        orbitTrapSelect.addEventListener('change', () => {
            const mode = parseInt(orbitTrapSelect.value);
            engine.setFractalUniform('uOrbitTrapMode', mode);
            const pointControls = document.getElementById('orbit-trap-point-controls');
            if (pointControls) pointControls.style.display = mode > 0 ? 'block' : 'none';
        });
    }

    // Orbit Trap point sliders
    ['x', 'y', 'z'].forEach(axis => {
        wireEffectSlider(`orbit-trap-${axis}-slider`, (v) => {
            const val = document.getElementById(`orbit-trap-${axis}-value`);
            if (val) val.textContent = v.toFixed(2);
            // Update the trap point vec3 component
            const mat = engine.getGPUFractalMaterial();
            if (mat && mat.uniforms.uOrbitTrapPoint) {
                const idx = { x: 'x', y: 'y', z: 'z' }[axis];
                mat.uniforms.uOrbitTrapPoint.value[idx] = v;
            }
        });
    });

    // Soft Shadows
    wireEffectToggle('soft-shadow-toggle', (on) => {
        const ctrl = document.getElementById('shadow-controls');
        if (ctrl) ctrl.style.display = on ? 'block' : 'none';
        engine.setFractalUniform('uSoftShadowEnable', on ? 0.5 : 0.0);
    });
    wireEffectSlider('shadow-softness-slider', (v) => {
        engine.setFractalUniform('uSoftShadowEnable', v);
        const val = document.getElementById('shadow-softness-value');
        if (val) val.textContent = v.toFixed(2);
    });

    // AO quality
    const aoSelect = document.getElementById('ao-quality-select');
    if (aoSelect) {
        aoSelect.addEventListener('change', () => {
            engine.setFractalUniform('uAoSamples', parseInt(aoSelect.value));
        });
    }

    // Palette Fog
    wireEffectToggle('fog-tint-toggle', (on) => {
        const ctrl = document.getElementById('fog-tint-controls');
        if (ctrl) ctrl.style.display = on ? 'block' : 'none';
        engine.setFractalUniform('uFogTintEnable', on ? 0.5 : 0.0);
    });
    wireEffectSlider('fog-tint-slider', (v) => {
        engine.setFractalUniform('uFogTintEnable', v);
        const val = document.getElementById('fog-tint-value');
        if (val) val.textContent = v.toFixed(2);
    });

}

// --- Background Grid ---
function initBackgroundGrid() {
    const grid = document.getElementById('background-grid');
    if (!grid) return;

    grid.querySelectorAll('.bg-swatch').forEach(swatch => {
        swatch.addEventListener('click', () => {
            grid.querySelectorAll('.bg-swatch').forEach(s => s.classList.remove('active'));
            swatch.classList.add('active');
            engine.setBackground(swatch.dataset.bg);
        });
    });
}

export function setBackgroundGridSelection(type) {
    const grid = document.getElementById('background-grid');
    if (!grid) return;
    grid.querySelectorAll('.bg-swatch').forEach(s => {
        s.classList.toggle('active', s.dataset.bg === type);
    });
}

// --- Reactivity Panel ---
function initReactPanel() {
    const reactivityMod = engine.getReactivityModule?.();
    if (!reactivityMod) return;

    // Template selector
    const templateSelect = document.getElementById('react-template-select');
    if (templateSelect) {
        templateSelect.addEventListener('change', () => {
            const name = templateSelect.value;
            if (name) {
                reactivityMod.loadTemplate(name);
            }
            renderBindingsList();
            buildNodeGraph();
        });
    }

    // Enabled toggle
    const enabledToggle = document.getElementById('react-enabled-toggle');
    if (enabledToggle) {
        enabledToggle.addEventListener('change', () => {
            reactivityMod.setEnabled(enabledToggle.checked);
        });
    }

    // Add binding button
    const addBtn = document.getElementById('react-add-btn');
    if (addBtn) {
        addBtn.addEventListener('click', () => {
            reactivityMod.addBinding('bass', 'bloom.strength', { strength: 0.5, offset: 0.3 });
            renderBindingsList();
            buildNodeGraph();
            // Switch to custom
            if (templateSelect) templateSelect.value = '';
        });
    }

    // Initial render
    renderBindingsList();

    // Build node graph visualization
    buildNodeGraph();
    startCableAnimation();

    // Start spectrum animation
    startSpectrumCanvas();
}

function renderBindingsList() {
    const reactivityMod = engine.getReactivityModule?.();
    if (!reactivityMod) return;

    const container = document.getElementById('react-bindings-list');
    if (!container) return;

    const bindings = reactivityMod.getBindings();
    const sources = reactivityMod.getSources();
    const targets = reactivityMod.getTargets();
    const curves = reactivityMod.getCurves();
    const operators = reactivityMod.getCombineOperators?.() || ['multiply', 'add', 'max', 'min', 'diff'];

    container.innerHTML = '';

    bindings.forEach((b, idx) => {
        const card = document.createElement('div');
        card.className = 'binding-card';

        const isMulti = b.sources && b.sources.length > 1;
        const src1Key = isMulti ? b.sources[0] : b.source;
        const src2Key = isMulti ? b.sources[1] : '';
        const combineOp = b.combine || 'multiply';

        // Build source options for primary source
        const srcOpts1 = Object.entries(sources).map(([k, v]) =>
            `<option value="${k}" ${k === src1Key ? 'selected' : ''}>${v.label}</option>`
        ).join('');

        // Build source options for secondary source (with "None" option)
        const srcOpts2 = `<option value="">Single</option>` +
            Object.entries(sources).map(([k, v]) =>
                `<option value="${k}" ${k === src2Key ? 'selected' : ''}>${v.label}</option>`
            ).join('');

        // Build operator options
        const opOpts = operators.map(op =>
            `<option value="${op}" ${op === combineOp ? 'selected' : ''}>${op}</option>`
        ).join('');

        // Build target options grouped
        const groups = {};
        for (const [k, v] of Object.entries(targets)) {
            if (!groups[v.group]) groups[v.group] = [];
            groups[v.group].push({ key: k, label: v.label });
        }
        let tgtOpts = '';
        for (const [group, items] of Object.entries(groups)) {
            tgtOpts += `<optgroup label="${group}">`;
            tgtOpts += items.map(i =>
                `<option value="${i.key}" ${i.key === b.target ? 'selected' : ''}>${i.label}</option>`
            ).join('');
            tgtOpts += '</optgroup>';
        }

        const curveOpts = curves.map(c =>
            `<option value="${c}" ${c === b.curve ? 'selected' : ''}>${c}</option>`
        ).join('');

        card.innerHTML = `
            <div class="binding-header">
                <span>#${idx + 1}</span>
                <button class="binding-remove" data-idx="${idx}">&times;</button>
            </div>
            <div class="binding-row">
                <select class="bind-source1" data-idx="${idx}">${srcOpts1}</select>
                <select class="bind-combine" data-idx="${idx}" style="width:auto;font-size:0.7em;${isMulti ? '' : 'display:none;'}">${opOpts}</select>
                <select class="bind-source2" data-idx="${idx}" style="width:auto;font-size:0.7em;">${srcOpts2}</select>
            </div>
            <div class="binding-row" style="margin-top:2px;">
                <span style="color:#666;font-size:0.7em;">&rarr;</span>
                <select class="bind-target" data-idx="${idx}">${tgtOpts}</select>
            </div>
            <label>Strength <span class="range-value">${b.strength.toFixed(2)}</span></label>
            <input type="range" class="bind-strength" data-idx="${idx}" min="0" max="3" value="${b.strength}" step="0.05">
            <label>Offset <span class="range-value">${b.offset.toFixed(2)}</span></label>
            <input type="range" class="bind-offset" data-idx="${idx}" min="-2" max="2" value="${b.offset}" step="0.01">
            <label>Smoothing <span class="range-value">${(b.smoothing ?? 0.3).toFixed(2)}</span></label>
            <input type="range" class="bind-smoothing" data-idx="${idx}" min="0" max="0.95" value="${b.smoothing ?? 0.3}" step="0.05">
            <div style="display:flex;gap:8px;margin-top:4px;align-items:center;">
                <label style="margin:0;flex:1;">Curve <select class="bind-curve" data-idx="${idx}" style="width:auto;margin-left:4px;">${curveOpts}</select></label>
                <label style="margin:0;"><input type="checkbox" class="bind-invert" data-idx="${idx}" ${b.invert ? 'checked' : ''}> Invert</label>
            </div>
        `;

        container.appendChild(card);
    });

    // Wire events
    container.querySelectorAll('.binding-remove').forEach(btn => {
        btn.addEventListener('click', () => {
            reactivityMod.removeBinding(parseInt(btn.dataset.idx));
            renderBindingsList();
            buildNodeGraph();
        });
    });

    // Primary source change
    container.querySelectorAll('.bind-source1').forEach(sel => {
        sel.addEventListener('change', () => {
            const idx = parseInt(sel.dataset.idx);
            const b = bindings[idx];
            const src2Sel = container.querySelector(`.bind-source2[data-idx="${idx}"]`);
            const src2 = src2Sel?.value;
            if (src2) {
                reactivityMod.updateBinding(idx, { source: sel.value, sources: [sel.value, src2] });
            } else {
                reactivityMod.updateBinding(idx, { source: sel.value, sources: undefined });
            }
        });
    });

    // Secondary source change (enables/disables multi-source)
    container.querySelectorAll('.bind-source2').forEach(sel => {
        sel.addEventListener('change', () => {
            const idx = parseInt(sel.dataset.idx);
            const src1Sel = container.querySelector(`.bind-source1[data-idx="${idx}"]`);
            const combineSel = container.querySelector(`.bind-combine[data-idx="${idx}"]`);
            if (sel.value) {
                // Enable multi-source
                if (combineSel) combineSel.style.display = '';
                reactivityMod.updateBinding(idx, {
                    sources: [src1Sel.value, sel.value],
                    combine: combineSel?.value || 'multiply',
                });
            } else {
                // Disable multi-source
                if (combineSel) combineSel.style.display = 'none';
                reactivityMod.updateBinding(idx, {
                    source: src1Sel.value,
                    sources: undefined,
                    combine: undefined,
                });
            }
        });
    });

    // Combine operator change
    container.querySelectorAll('.bind-combine').forEach(sel => {
        sel.addEventListener('change', () => {
            reactivityMod.updateBinding(parseInt(sel.dataset.idx), { combine: sel.value });
        });
    });

    container.querySelectorAll('.bind-target').forEach(sel => {
        sel.addEventListener('change', () => {
            reactivityMod.updateBinding(parseInt(sel.dataset.idx), { target: sel.value });
        });
    });

    container.querySelectorAll('.bind-strength').forEach(slider => {
        slider.addEventListener('input', () => {
            const v = parseFloat(slider.value);
            slider.previousElementSibling.querySelector('.range-value').textContent = v.toFixed(2);
            reactivityMod.updateBinding(parseInt(slider.dataset.idx), { strength: v });
        });
    });

    container.querySelectorAll('.bind-offset').forEach(slider => {
        slider.addEventListener('input', () => {
            const v = parseFloat(slider.value);
            slider.previousElementSibling.querySelector('.range-value').textContent = v.toFixed(2);
            reactivityMod.updateBinding(parseInt(slider.dataset.idx), { offset: v });
        });
    });

    container.querySelectorAll('.bind-smoothing').forEach(slider => {
        slider.addEventListener('input', () => {
            const v = parseFloat(slider.value);
            slider.previousElementSibling.querySelector('.range-value').textContent = v.toFixed(2);
            reactivityMod.updateBinding(parseInt(slider.dataset.idx), { smoothing: v });
        });
    });

    container.querySelectorAll('.bind-curve').forEach(sel => {
        sel.addEventListener('change', () => {
            reactivityMod.updateBinding(parseInt(sel.dataset.idx), { curve: sel.value });
        });
    });

    container.querySelectorAll('.bind-invert').forEach(cb => {
        cb.addEventListener('change', () => {
            reactivityMod.updateBinding(parseInt(cb.dataset.idx), { invert: cb.checked });
        });
    });

    // Refresh node graph to reflect binding changes
    requestAnimationFrame(updateNodeGraphCables);
}

// --- Node Graph Cable Visualization ---
// Source color map for consistent cable coloring
const SOURCE_COLORS = {
    bass: '#ff3366', mid: '#ffaa00', treble: '#00ffaa',
    beat: '#ff00ff', spectralFlux: '#ff6600', energy: '#00d4ff',
    bpmBeat: '#aa44ff', centroid: '#44ffaa', onset: '#ff4488',
    subBass: '#ff2244', lowMid: '#ff8800', highMid: '#33ddaa',
    presence: '#6688ff'
};

function buildNodeGraph() {
    const reactivityMod = engine.getReactivityModule?.();
    if (!reactivityMod) return;

    const sources = reactivityMod.getSources();
    const targets = reactivityMod.getTargets();
    const bindings = reactivityMod.getBindings();

    const srcContainer = document.getElementById('react-sources');
    const tgtContainer = document.getElementById('react-targets');
    if (!srcContainer || !tgtContainer) return;

    // Find which sources and targets are actively connected
    const connectedSources = new Set();
    const connectedTargets = new Set();
    bindings.forEach(b => {
        const src = b.sources ? b.sources[0] : b.source;
        connectedSources.add(src);
        if (b.sources && b.sources[1]) connectedSources.add(b.sources[1]);
        connectedTargets.add(b.target);
    });

    // Build source nodes
    srcContainer.innerHTML = '';
    for (const [key, src] of Object.entries(sources)) {
        const port = document.createElement('div');
        port.className = 'node-port' + (connectedSources.has(key) ? ' connected' : '');
        port.dataset.source = key;
        const color = SOURCE_COLORS[key] || '#00d4ff';
        port.innerHTML = `<span class="node-dot" style="background:${connectedSources.has(key) ? color : ''}"></span>${src.label}`;
        srcContainer.appendChild(port);
    }

    // Build target nodes (grouped, only show connected + a few popular)
    tgtContainer.innerHTML = '';
    // Show connected targets first, then a compact set
    const shown = new Set();
    const popularTargets = ['bloom.strength', 'scale', 'rotateX', 'chromatic', 'grain.intensity'];

    // Connected targets
    for (const [key, tgt] of Object.entries(targets)) {
        if (connectedTargets.has(key)) {
            const port = document.createElement('div');
            port.className = 'node-port connected';
            port.dataset.target = key;
            port.innerHTML = `${tgt.label}<span class="node-dot"></span>`;
            tgtContainer.appendChild(port);
            shown.add(key);
        }
    }
    // Popular unconnected targets (up to 5 more)
    let extra = 0;
    for (const key of popularTargets) {
        if (shown.has(key) || extra >= 5) continue;
        const tgt = targets[key];
        if (!tgt) continue;
        const port = document.createElement('div');
        port.className = 'node-port';
        port.dataset.target = key;
        port.innerHTML = `${tgt.label}<span class="node-dot"></span>`;
        tgtContainer.appendChild(port);
        shown.add(key);
        extra++;
    }

    // Draw cables
    requestAnimationFrame(updateNodeGraphCables);
}

function updateNodeGraphCables() {
    const reactivityMod = engine.getReactivityModule?.();
    if (!reactivityMod) return;

    const svg = document.getElementById('react-cables-svg');
    const graphEl = document.getElementById('react-node-graph');
    if (!svg || !graphEl) return;

    const bindings = reactivityMod.getBindings();
    const graphRect = graphEl.getBoundingClientRect();

    // Set SVG size to match container
    svg.setAttribute('width', graphEl.offsetWidth);
    svg.setAttribute('height', graphEl.offsetHeight);
    svg.innerHTML = '';

    const audioMod = engine.getAudioModule?.();
    const audioActive = audioMod?.isActive?.();

    bindings.forEach((b, idx) => {
        const srcKey = b.sources ? b.sources[0] : b.source;
        const srcPort = graphEl.querySelector(`.node-port[data-source="${srcKey}"]`);
        const tgtPort = graphEl.querySelector(`.node-port[data-target="${b.target}"]`);
        if (!srcPort || !tgtPort) return;

        const srcRect = srcPort.getBoundingClientRect();
        const tgtRect = tgtPort.getBoundingClientRect();

        // Calculate connection points relative to SVG
        const x1 = srcRect.right - graphRect.left;
        const y1 = srcRect.top + srcRect.height / 2 - graphRect.top;
        const x2 = tgtRect.left - graphRect.left;
        const y2 = tgtRect.top + tgtRect.height / 2 - graphRect.top;

        // Cubic bezier cable
        const cx = (x1 + x2) / 2;
        const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
        path.setAttribute('d', `M${x1},${y1} C${cx},${y1} ${cx},${y2} ${x2},${y2}`);

        const color = SOURCE_COLORS[srcKey] || '#00d4ff';
        path.setAttribute('stroke', color);
        path.setAttribute('stroke-width', '1.5');
        path.setAttribute('fill', 'none');
        path.setAttribute('opacity', '0.5');

        // Animate active cables
        if (audioActive) {
            path.classList.add('cable-path', 'active');
            path.style.stroke = color;
            path.style.filter = `drop-shadow(0 0 3px ${color})`;
        } else {
            path.classList.add('cable-path');
        }

        svg.appendChild(path);
    });
}

// Animate cables periodically when audio is active
let _cableAnimFrame = null;
function startCableAnimation() {
    function tick() {
        _cableAnimFrame = requestAnimationFrame(tick);
        const audioMod = engine.getAudioModule?.();
        if (!audioMod?.isActive?.()) return;

        const svg = document.getElementById('react-cables-svg');
        if (!svg) return;

        const levels = audioMod.getBands?.() || [];
        const paths = svg.querySelectorAll('.cable-path');
        paths.forEach((path, i) => {
            const level = levels[i % levels.length] || 0;
            const opacity = 0.3 + level * 0.7;
            const width = 1 + level * 2;
            path.setAttribute('opacity', opacity.toFixed(2));
            path.setAttribute('stroke-width', width.toFixed(1));
        });
    }
    tick();
}

function startSpectrumCanvas() {
    const canvas = document.getElementById('spectrum-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const audioMod = engine.getAudioModule?.();

    function drawSpectrum() {
        spectrumAnimFrame = requestAnimationFrame(drawSpectrum);

        const w = canvas.width;
        const h = canvas.height;
        ctx.clearRect(0, 0, w, h);

        if (!audioMod || !audioMod.isActive || !audioMod.isActive()) {
            ctx.fillStyle = '#333';
            ctx.font = '11px sans-serif';
            ctx.fillText('No audio source connected', 20, h / 2 + 4);
            return;
        }

        const freqData = audioMod.getFrequencyData?.();
        if (!freqData) return;

        const barCount = Math.min(128, freqData.length);
        const barWidth = w / barCount;

        for (let i = 0; i < barCount; i++) {
            const val = freqData[i] / 255;
            const barHeight = val * h;

            // Color gradient: cyan → magenta based on frequency
            const hue = 180 + (i / barCount) * 120;
            ctx.fillStyle = `hsl(${hue}, 80%, ${30 + val * 40}%)`;
            ctx.fillRect(i * barWidth, h - barHeight, barWidth - 1, barHeight);
        }
    }

    drawSpectrum();
}

// --- Journey Panel ---
let energyAnimFrame = null;

function initJourneyPanel() {
    const journeyMod = engine.getJourneyModule?.();
    const lfoMod = engine.getLFOModule?.();

    // Journey enabled toggle
    const journeyToggle = document.getElementById('journey-enabled-toggle');
    if (journeyToggle && journeyMod) {
        journeyToggle.addEventListener('change', () => {
            if (journeyToggle.checked) {
                const select = document.getElementById('journey-preset-select');
                if (select && select.value) {
                    journeyMod.startJourney(select.value);
                }
            } else {
                journeyMod.stopJourney();
            }
        });
    }

    // Journey preset selector
    const journeySelect = document.getElementById('journey-preset-select');
    if (journeySelect && journeyMod) {
        journeySelect.addEventListener('change', () => {
            const name = journeySelect.value;
            const descEl = document.getElementById('journey-description');
            if (descEl) descEl.textContent = name ? journeyMod.getJourneyDescription(name) : '';
            if (name && journeyToggle && journeyToggle.checked) {
                journeyMod.startJourney(name);
                renderSceneDots();
            }
        });
    }

    // LFO enabled toggle
    const lfoToggle = document.getElementById('lfo-enabled-toggle');
    if (lfoToggle && lfoMod) {
        lfoToggle.addEventListener('change', () => {
            lfoMod.setEnabled(lfoToggle.checked);
        });
    }

    // LFO template selector
    const lfoTemplateSelect = document.getElementById('lfo-template-select');
    if (lfoTemplateSelect && lfoMod) {
        lfoTemplateSelect.addEventListener('change', () => {
            const name = lfoTemplateSelect.value;
            if (name) {
                lfoMod.loadTemplate(name);
                lfoMod.setEnabled(true);
                if (lfoToggle) lfoToggle.checked = true;
            }
            renderLFOCards();
        });
    }

    // Add LFO button
    const addLFOBtn = document.getElementById('lfo-add-btn');
    if (addLFOBtn && lfoMod) {
        addLFOBtn.addEventListener('click', () => {
            lfoMod.addLFO({ target: 'bloom.strength', waveform: 'sine', period: 20, amplitude: 0.2 });
            lfoMod.setEnabled(true);
            if (lfoToggle) lfoToggle.checked = true;
            renderLFOCards();
            if (lfoTemplateSelect) lfoTemplateSelect.value = '';
        });
    }

    // Mood/scene callbacks
    if (journeyMod) {
        journeyMod.setOnMoodChange((mood) => {
            const dot = document.querySelector('#journey-mood-indicator .mood-dot');
            const text = document.getElementById('journey-mood-text');
            if (dot) dot.dataset.mood = mood;
            if (text) text.textContent = mood;
        });
        journeyMod.setOnSceneChange((name, index) => {
            const nameEl = document.getElementById('journey-scene-name');
            if (nameEl) nameEl.textContent = name;
            renderSceneDots();
        });
    }

    renderLFOCards();
    startEnergyCanvas();
}

function renderSceneDots() {
    const journeyMod = engine.getJourneyModule?.();
    if (!journeyMod) return;
    const container = document.getElementById('journey-scene-dots');
    if (!container) return;

    const scenes = journeyMod.getScenes();
    const activeIdx = journeyMod.getActiveSceneIndex();
    container.innerHTML = '';

    scenes.forEach((s, idx) => {
        const dot = document.createElement('span');
        dot.className = 'scene-dot' + (idx === activeIdx ? ' active' : '');
        dot.title = s.name;
        dot.addEventListener('click', () => journeyMod.jumpToScene(idx));
        container.appendChild(dot);
    });
}

function renderLFOCards() {
    const lfoMod = engine.getLFOModule?.();
    if (!lfoMod) return;
    const container = document.getElementById('lfo-cards-list');
    if (!container) return;

    const reactivityMod = engine.getReactivityModule?.();
    const targets = reactivityMod ? reactivityMod.getTargets() : {};
    const waveforms = lfoMod.getWaveforms();
    const lfos = lfoMod.getLFOs();

    container.innerHTML = '';

    lfos.forEach((lfo, idx) => {
        const card = document.createElement('div');
        card.className = 'lfo-card';

        // Build target options grouped
        const groups = {};
        for (const [k, v] of Object.entries(targets)) {
            if (!groups[v.group]) groups[v.group] = [];
            groups[v.group].push({ key: k, label: v.label });
        }
        let tgtOpts = '';
        for (const [group, items] of Object.entries(groups)) {
            tgtOpts += `<optgroup label="${group}">`;
            tgtOpts += items.map(i =>
                `<option value="${i.key}" ${i.key === lfo.target ? 'selected' : ''}>${i.label}</option>`
            ).join('');
            tgtOpts += '</optgroup>';
        }

        const waveOpts = waveforms.map(w =>
            `<option value="${w}" ${w === lfo.waveform ? 'selected' : ''}>${w}</option>`
        ).join('');

        card.innerHTML = `
            <div class="binding-header">
                <span>LFO #${idx + 1}</span>
                <button class="binding-remove lfo-remove" data-idx="${idx}">&times;</button>
            </div>
            <select class="lfo-target" data-idx="${idx}">${tgtOpts}</select>
            <div style="display:flex; gap:6px; margin-top:4px;">
                <select class="lfo-wave" data-idx="${idx}" style="flex:1;">${waveOpts}</select>
            </div>
            <label>Period (s) <span class="range-value">${lfo.period.toFixed(0)}</span></label>
            <input type="range" class="lfo-period" data-idx="${idx}" min="3" max="120" value="${lfo.period}" step="1">
            <label>Amplitude <span class="range-value">${lfo.amplitude.toFixed(2)}</span></label>
            <input type="range" class="lfo-amplitude" data-idx="${idx}" min="0" max="1" value="${lfo.amplitude}" step="0.01">
            <label>Audio Mod <span class="range-value">${(lfo.audioModPeriod || 0).toFixed(1)}</span></label>
            <input type="range" class="lfo-audiomod" data-idx="${idx}" min="0" max="1" value="${lfo.audioModPeriod || 0}" step="0.1">
        `;

        container.appendChild(card);
    });

    // Wire events
    container.querySelectorAll('.lfo-remove').forEach(btn => {
        btn.addEventListener('click', () => {
            lfoMod.removeLFO(parseInt(btn.dataset.idx));
            renderLFOCards();
        });
    });
    container.querySelectorAll('.lfo-target').forEach(sel => {
        sel.addEventListener('change', () => lfoMod.updateLFO(parseInt(sel.dataset.idx), { target: sel.value }));
    });
    container.querySelectorAll('.lfo-wave').forEach(sel => {
        sel.addEventListener('change', () => lfoMod.updateLFO(parseInt(sel.dataset.idx), { waveform: sel.value }));
    });
    container.querySelectorAll('.lfo-period').forEach(slider => {
        slider.addEventListener('input', () => {
            const v = parseFloat(slider.value);
            slider.previousElementSibling.querySelector('.range-value').textContent = v.toFixed(0);
            lfoMod.updateLFO(parseInt(slider.dataset.idx), { period: v });
        });
    });
    container.querySelectorAll('.lfo-amplitude').forEach(slider => {
        slider.addEventListener('input', () => {
            const v = parseFloat(slider.value);
            slider.previousElementSibling.querySelector('.range-value').textContent = v.toFixed(2);
            lfoMod.updateLFO(parseInt(slider.dataset.idx), { amplitude: v });
        });
    });
    container.querySelectorAll('.lfo-audiomod').forEach(slider => {
        slider.addEventListener('input', () => {
            const v = parseFloat(slider.value);
            slider.previousElementSibling.querySelector('.range-value').textContent = v.toFixed(1);
            lfoMod.updateLFO(parseInt(slider.dataset.idx), { audioModPeriod: v });
        });
    });
}

function startEnergyCanvas() {
    const canvas = document.getElementById('energy-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const journeyMod = engine.getJourneyModule?.();

    function drawEnergy() {
        energyAnimFrame = requestAnimationFrame(drawEnergy);
        const w = canvas.width;
        const h = canvas.height;
        ctx.clearRect(0, 0, w, h);

        if (!journeyMod) {
            ctx.fillStyle = '#333';
            ctx.font = '11px sans-serif';
            ctx.fillText('Journey module not loaded', 10, h / 2 + 4);
            return;
        }

        const data = journeyMod.getEnergyCanvasData();
        if (data.length < 2) {
            ctx.fillStyle = '#333';
            ctx.font = '11px sans-serif';
            ctx.fillText('Waiting for audio data...', 10, h / 2 + 4);
            return;
        }

        // Draw energy graph
        const step = w / 120;
        ctx.beginPath();
        ctx.strokeStyle = '#00d4ff';
        ctx.lineWidth = 1.5;

        for (let i = 0; i < data.length; i++) {
            const x = i * step;
            const y = h - data[i] * h;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.stroke();

        // Fill under the curve
        ctx.lineTo((data.length - 1) * step, h);
        ctx.lineTo(0, h);
        ctx.closePath();
        ctx.fillStyle = 'rgba(0, 212, 255, 0.1)';
        ctx.fill();

        // Mood indicator line color based on mood
        const mood = journeyMod.getCurrentMood();
        const moodColors = { drop: '#ff4444', buildup: '#ffaa00', breakdown: '#4488ff', sustain: '#44ff88' };
        ctx.fillStyle = moodColors[mood] || '#666';
        ctx.fillRect(w - 4, 0, 4, h);
    }

    drawEnergy();
}

// --- Live Performance Panel ---
function initLivePanel() {
    const liveMod = engine.getLiveModule?.();

    // Instrument trigger buttons
    document.querySelectorAll('.live-trigger').forEach(btn => {
        btn.addEventListener('click', () => {
            const instrument = btn.dataset.instrument;
            if (liveMod) {
                if (instrument === 'kick') liveMod.kick();
                else if (instrument === 'snare') liveMod.snare();
                else if (instrument === 'hat') liveMod.hat();
                else if (instrument === 'drop') liveMod.drop();
            }
            // Visual feedback
            btn.classList.add('flash');
            setTimeout(() => btn.classList.remove('flash'), 100);
        });
    });

    // Bass type buttons
    document.querySelectorAll('.live-bass').forEach(btn => {
        btn.addEventListener('click', () => {
            if (liveMod) liveMod.bass(btn.dataset.type);
            btn.classList.add('flash');
            setTimeout(() => btn.classList.remove('flash'), 100);
        });
    });

    // FX buttons
    document.querySelectorAll('.live-fx').forEach(btn => {
        btn.addEventListener('click', () => {
            const type = btn.dataset.type;
            if (liveMod) {
                if (type === 'riser') liveMod.riser();
                else liveMod.fx(type);
            }
            btn.classList.add('flash');
            setTimeout(() => btn.classList.remove('flash'), 100);
        });
    });

    // Pattern controls
    const patternSelect = document.getElementById('pattern-select');
    const patternStartBtn = document.getElementById('pattern-start-btn');
    const patternStopBtn = document.getElementById('pattern-stop-btn');

    if (patternStartBtn && liveMod) {
        patternStartBtn.addEventListener('click', () => {
            const pattern = patternSelect?.value || 'dubstep_classic';
            liveMod.startPattern(pattern);
            patternStartBtn.classList.add('active');
        });
    }
    if (patternStopBtn && liveMod) {
        patternStopBtn.addEventListener('click', () => {
            liveMod.stopPattern();
            if (patternStartBtn) patternStartBtn.classList.remove('active');
        });
    }

    // Now Playing metadata + audio status update loop
    setInterval(() => {
        const audioMod = engine.getAudioModule?.();
        if (!audioMod) return;

        // Now playing
        const np = audioMod.getNowPlaying?.();
        if (np && np.playing !== false) {
            const trackEl = document.getElementById('np-track');
            const bpmEl = document.getElementById('np-bpm');
            const keyEl = document.getElementById('np-key');
            if (trackEl) trackEl.textContent = np.track || '-';
            if (bpmEl) bpmEl.textContent = np.bpm || '-';
            if (keyEl) keyEl.textContent = np.key ? `${np.key} ${np.mode || ''}`.trim() : '-';
        }

        // Audio status line
        const statusEl = document.getElementById('audio-status-text');
        if (statusEl) {
            if (!audioMod.isActive || !audioMod.isActive()) {
                statusEl.textContent = 'Audio: inactive';
            } else {
                const parts = ['Audio:'];
                if (audioMod.isGPUComputeActive?.()) parts.push('GPU Compute FFT');
                else if (audioMod.isWorkletActive?.()) parts.push('AudioWorklet');
                else parts.push('AnalyserNode');

                const latency = audioMod.getWorkletLatency?.();
                if (latency !== undefined && latency > 0) parts.push(`| ${latency.toFixed(1)}ms`);

                const bpm = audioMod.getDetectedBPM?.();
                const conf = audioMod.getBPMConfidence?.();
                const bpmSlider = document.getElementById('bpm-slider');
                const isAuto = bpmSlider && parseInt(bpmSlider.value) === 0;
                if (bpm && bpm > 0) {
                    const confPct = conf ? `${(conf * 100).toFixed(0)}%` : '';
                    parts.push(`| BPM: ${bpm}${isAuto ? ' (auto' + (confPct ? ', ' + confPct : '') + ')' : ''}`);
                }
                statusEl.textContent = parts.join(' ');
            }
        }
    }, 500);
}

// --- Tab System (Icon Rail) ---
const TAB_LABELS = {
    shapes: 'Shapes', effects: 'Effects', anim: 'Animation',
    react: 'Reactivity', live: 'Live Performance', journey: 'Journey'
};

function initTabs() {
    const tabBtns = document.querySelectorAll('.icon-btn[data-tab]');
    const tabPanels = document.querySelectorAll('.tab-panel');
    const tabLabel = document.getElementById('sidebar-tab-label');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const target = btn.dataset.tab;
            tabBtns.forEach(b => b.classList.remove('active'));
            tabPanels.forEach(p => p.classList.remove('active'));
            btn.classList.add('active');
            const panel = document.getElementById(`tab-${target}`);
            if (panel) panel.classList.add('active');

            // Update header tab label
            if (tabLabel) tabLabel.textContent = TAB_LABELS[target] || target;

            // If collapsed, expand on tab click
            const sidebar = document.getElementById('sidebar');
            if (sidebar && sidebar.classList.contains('collapsed')) {
                sidebar.classList.remove('collapsed');
            }

            // Enable live keyboard when Live tab is active
            const liveMod = engine.getLiveModule?.();
            if (liveMod) liveMod.setKeyboardActive(target === 'live');

            // Refresh node graph cables when switching to react tab
            if (target === 'react') {
                requestAnimationFrame(updateNodeGraphCables);
            }
        });
    });
}

// --- Sidebar Resize ---
function initSidebarResize() {
    const sidebar = document.getElementById('sidebar');
    const handle = document.querySelector('.sidebar-resize-handle');
    const root = document.documentElement;
    if (!sidebar || !handle) return;

    let dragging = false;

    handle.addEventListener('mousedown', e => {
        if (sidebar.classList.contains('collapsed')) return;
        dragging = true;
        handle.classList.add('dragging');
        document.body.classList.add('sidebar-resizing');
        e.preventDefault();
    });

    document.addEventListener('mousemove', e => {
        if (!dragging) return;
        const w = Math.max(200, Math.min(500, e.clientX));
        root.style.setProperty('--sidebar-width', w + 'px');
    });

    document.addEventListener('mouseup', () => {
        if (!dragging) return;
        dragging = false;
        handle.classList.remove('dragging');
        document.body.classList.remove('sidebar-resizing');
    });

    // Double-click to toggle collapse
    handle.addEventListener('dblclick', () => {
        sidebar.classList.toggle('collapsed');
    });
}

// --- Sidebar Collapse ---
function initSidebarCollapse() {
    const sidebar = document.getElementById('sidebar');
    const collapseBtn = document.querySelector('.sidebar-collapse-btn');
    if (!sidebar || !collapseBtn) return;

    collapseBtn.addEventListener('click', () => {
        sidebar.classList.toggle('collapsed');
    });
}

// --- Keyboard Shortcuts ---
function initKeyboardShortcuts() {
    registerShortcut(' ', 'Toggle auto-rotate', () => {
        const toggle = document.getElementById('autorotate-toggle');
        toggle.checked = !toggle.checked;
        toggle.dispatchEvent(new Event('change'));
    });

    registerShortcut('f', 'Toggle fullscreen', () => {
        if (engine.isFullscreen()) engine.exitFullscreen();
        else engine.enterFullscreen();
    });

    registerShortcut('b', 'Toggle bloom', () => {
        const bloom = document.getElementById('bloom-toggle');
        if (bloom) { bloom.checked = !bloom.checked; bloom.dispatchEvent(new Event('change')); }
    });

    registerShortcut('r', 'Reset camera', () => engine.resetCamera());

    // Arrow keys are now used for look — Shift+Arrow for manifold/resolution
    registerShortcut('Shift+ArrowLeft', 'Previous manifold', () => {
        const sel = document.getElementById('manifold-select');
        if (sel.selectedIndex > 0) {
            sel.selectedIndex--;
            sel.dispatchEvent(new Event('change'));
        }
    });

    registerShortcut('Shift+ArrowRight', 'Next manifold', () => {
        const sel = document.getElementById('manifold-select');
        if (sel.selectedIndex < sel.options.length - 1) {
            sel.selectedIndex++;
            sel.dispatchEvent(new Event('change'));
        }
    });

    registerShortcut('Shift+ArrowUp', 'Increase resolution', () => {
        const slider = document.getElementById('resolution-slider');
        slider.value = Math.min(200, parseInt(slider.value) + 2);
        document.getElementById('resolution-value').textContent = slider.value;
        engine.loadManifold();
    });

    registerShortcut('Shift+ArrowDown', 'Decrease resolution', () => {
        const slider = document.getElementById('resolution-slider');
        slider.value = Math.max(10, parseInt(slider.value) - 2);
        document.getElementById('resolution-value').textContent = slider.value;
        engine.loadManifold();
    });

    registerShortcut('p', 'Toggle performance overlay', () => engine.togglePerfOverlay());
    registerShortcut('?', 'Show shortcuts', () => toggleShortcutHelp());

    registerShortcut('Escape', 'Exit fullscreen / close overlay', () => {
        if (shortcutOverlayVisible) toggleShortcutHelp();
        else if (engine.isFullscreen()) engine.exitFullscreen();
    });

    // Number keys 1-9 for presets
    for (let i = 1; i <= 9; i++) {
        registerShortcut(String(i), `Load preset ${i}`, () => {
            // Will be wired when presets module loads
            if (window._loadPresetByIndex) window._loadPresetByIndex(i - 1);
        });
    }

    document.addEventListener('keydown', (e) => {
        // Don't trigger shortcuts when typing in inputs
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;

        const key = e.key;

        // Route to live module first when Live tab is active
        const liveTab = document.getElementById('tab-live');
        if (liveTab && liveTab.classList.contains('active')) {
            const liveMod = engine.getLiveModule?.();
            if (liveMod && liveMod.handleKeyDown(key)) {
                e.preventDefault();
                // Visual feedback on trigger buttons
                const btns = document.querySelectorAll('.live-trigger, .live-bass');
                const keyMap = { k: 'kick', s: 'snare', h: 'hat', d: 'drop', z: 'classic', c: 'growl', v: 'fm', n: 'neuro' };
                const instrument = keyMap[key.toLowerCase()];
                if (instrument) {
                    const btn = document.querySelector(`.live-trigger[data-instrument="${instrument}"], .live-bass[data-type="${instrument}"]`);
                    if (btn) { btn.classList.add('flash'); setTimeout(() => btn.classList.remove('flash'), 100); }
                }
                return;
            }
        }

        // Build shortcut key with modifiers (e.g. "Shift+ArrowLeft")
        const modKey = (e.shiftKey ? 'Shift+' : '') + key;
        if (shortcuts[modKey]) {
            e.preventDefault();
            shortcuts[modKey].fn();
        } else if (shortcuts[key]) {
            e.preventDefault();
            shortcuts[key].fn();
        }
    });
}

export function registerShortcut(key, description, fn) {
    shortcuts[key] = { description, fn };
}

export function toggleShortcutHelp() {
    const overlay = document.getElementById('shortcuts-overlay');
    if (!overlay) return;
    shortcutOverlayVisible = !shortcutOverlayVisible;
    overlay.classList.toggle('visible', shortcutOverlayVisible);
}

export function showShortcutHelp() {
    const overlay = document.getElementById('shortcuts-overlay');
    if (overlay) { shortcutOverlayVisible = true; overlay.classList.add('visible'); }
}

// --- Fullscreen Controls ---
function initFullscreenControls() {
    const exitBtn = document.getElementById('exit-fullscreen-btn');
    if (exitBtn) {
        exitBtn.addEventListener('click', () => engine.exitFullscreen());
    }

    // Handle browser fullscreen exit via Escape
    document.addEventListener('fullscreenchange', () => {
        if (!document.fullscreenElement && engine.isFullscreen()) {
            engine.exitFullscreen();
        }
    });
}

// --- Effects Panel Wiring ---
export function wireEffectToggle(id, onChange) {
    const el = document.getElementById(id);
    if (el) {
        el.addEventListener('change', () => onChange(el.checked));
    }
}

export function wireEffectSlider(id, onChange) {
    const el = document.getElementById(id);
    if (el) {
        el.addEventListener('input', () => onChange(parseFloat(el.value)));
    }
}

// --- v9.0: GPU Status Indicator (auto-connect, no modal) ---

function initGPUStatus() {
    const gpuBtn = document.querySelector('.gpu-connect-btn');
    const panel = document.getElementById('gpu-status-panel');
    const reconnectBtn = document.getElementById('gpu-reconnect-btn');
    if (!gpuBtn) return;

    // Toggle status panel
    gpuBtn.addEventListener('click', () => {
        if (panel) panel.style.display = panel.style.display === 'none' ? 'block' : 'none';
    });

    // Reconnect button
    if (reconnectBtn) {
        reconnectBtn.addEventListener('click', () => {
            const rgpu = engine.getRemoteGPUModule();
            if (!rgpu) return;
            if (rgpu.isConnected()) {
                rgpu.disconnect();
            } else {
                rgpu.connect();
            }
        });
    }

    // Wire state changes from remote-gpu module
    const rgpu = engine.getRemoteGPUModule();
    if (rgpu && rgpu.onStateChange) {
        rgpu.onStateChange((newState) => {
            updateGPUStatusUI(newState, rgpu);
        });
    }
}

function updateGPUStatusUI(newState, rgpu) {
    const gpuBtn = document.querySelector('.gpu-connect-btn');
    const statusDot = document.getElementById('gpu-status-dot');
    const statusText = document.getElementById('gpu-status-text');
    const serverInfo = document.getElementById('gpu-server-info');
    const reconnectBtn = document.getElementById('gpu-reconnect-btn');

    const dotClass = { disconnected: 'disconnected', connecting: 'connecting', handshake: 'connecting',
                       connected: 'connected', error: 'error' };
    const labels = { disconnected: 'Disconnected', connecting: 'Connecting...', handshake: 'Handshake...',
                     connected: 'Connected', error: 'Connection failed' };

    if (statusDot) statusDot.className = 'gpu-status-dot ' + (dotClass[newState] || 'disconnected');
    if (statusText) statusText.textContent = labels[newState] || newState;
    if (reconnectBtn) reconnectBtn.textContent = newState === 'connected' ? 'Disconnect' : 'Reconnect';

    if (gpuBtn) {
        gpuBtn.classList.toggle('connected', newState === 'connected');
        gpuBtn.classList.toggle('connecting', newState === 'connecting' || newState === 'handshake');
    }

    if (newState === 'connected' && serverInfo) {
        const info = rgpu.getServerInfo();
        if (info) {
            document.getElementById('gpu-info-model').textContent = info.gpu || '—';
            document.getElementById('gpu-info-vram').textContent = info.vramGB ? `${info.vramGB} GB` : '—';
            document.getElementById('gpu-info-driver').textContent = info.driver || '—';
            document.getElementById('gpu-info-version').textContent = `v${info.version}` || '—';
            document.getElementById('gpu-info-shaders').textContent = info.shaderCount ? `${info.shaderCount} compiled` : '—';
        }
        serverInfo.style.display = 'block';
    } else if (serverInfo) {
        serverInfo.style.display = 'none';
    }
}

// Update latency display periodically when connected
setInterval(() => {
    const rgpu = engine.getRemoteGPUModule?.();
    if (rgpu && rgpu.isConnected()) {
        const latencyEl = document.getElementById('gpu-info-latency');
        if (latencyEl) {
            latencyEl.textContent = `${rgpu.getLatency().toFixed(1)} ms`;
        }
    }
}, 500);

// --- HQ Render Controls (v10.0) ---

function initHQRender() {
    const hq = engine.getHQRenderModule?.();
    if (!hq) return;

    const snapshotBtn = document.getElementById('hq-snapshot-btn');
    const recordBtn = document.getElementById('hq-record-btn');
    const stopRenderBtn = document.getElementById('hq-stop-render-btn');
    const qualitySelect = document.getElementById('hq-quality-select');
    const formatSelect = document.getElementById('hq-format-select');
    const progressEl = document.getElementById('hq-progress');
    const progressFill = document.getElementById('hq-progress-fill');
    const progressText = document.getElementById('hq-progress-text');
    const captureInfo = document.getElementById('hq-capture-info');
    const captureCount = document.getElementById('hq-capture-count');
    const captureDuration = document.getElementById('hq-capture-duration');
    const gallery = document.getElementById('hq-gallery');

    if (!snapshotBtn) return;

    // Snapshot button
    snapshotBtn.addEventListener('click', async () => {
        const quality = qualitySelect?.value || 'standard';
        const format = formatSelect?.value || 'png';
        snapshotBtn.disabled = true;
        snapshotBtn.textContent = 'Submitting...';

        const result = await hq.requestSnapshot(quality, format);
        if (result) {
            showProgress(true);
        }
        snapshotBtn.disabled = false;
        snapshotBtn.textContent = 'Render Snapshot';
    });

    // HQ Record button
    recordBtn.addEventListener('click', () => {
        hq.startCapture(30);
        recordBtn.style.display = 'none';
        stopRenderBtn.style.display = '';
        captureInfo.style.display = 'block';
    });

    // Stop & Render button
    stopRenderBtn.addEventListener('click', async () => {
        hq.stopCapture();
        stopRenderBtn.disabled = true;
        stopRenderBtn.textContent = 'Submitting...';

        const quality = qualitySelect?.value || 'standard';
        const result = await hq.submitVideoJob(quality, 30);
        if (result) {
            showProgress(true);
        }

        stopRenderBtn.disabled = false;
        stopRenderBtn.textContent = 'Stop & Render';
        stopRenderBtn.style.display = 'none';
        recordBtn.style.display = '';
        captureInfo.style.display = 'none';
    });

    // Progress updates
    hq.onProgress((msg) => {
        if (progressFill) progressFill.style.width = (msg.progress * 100) + '%';
        if (progressText) progressText.textContent = msg.progress_text || '';
        if (msg.status === 'complete' || msg.status === 'failed' || msg.status === 'cancelled') {
            setTimeout(() => showProgress(false), 2000);
            renderGallery();
        }
    });

    // Update capture info during recording
    setInterval(() => {
        if (hq.isCapturing()) {
            if (captureCount) captureCount.textContent = hq.getKeyframeCount();
            if (captureDuration) captureDuration.textContent = hq.getCaptureDuration().toFixed(1);
        }
    }, 200);

    // Enable/disable based on GPU connection
    const rgpu = engine.getRemoteGPUModule?.();
    if (rgpu && rgpu.onStateChange) {
        rgpu.onStateChange((newState) => {
            const hqSection = document.getElementById('hq-render-section');
            if (!hqSection) return;
            // HQ render section visibility is controlled by both GPU connection
            // and gpu-fractal-only class (handled by updateMeshOnlyControls)
            const connected = newState === 'connected';
            snapshotBtn.disabled = !connected;
            recordBtn.disabled = !connected;
        });
    }

    // Initial gallery render
    hq.refreshGallery().then(() => renderGallery());

    function showProgress(show) {
        if (progressEl) progressEl.style.display = show ? 'block' : 'none';
        if (!show && progressFill) progressFill.style.width = '0%';
    }

    function renderGallery() {
        if (!gallery) return;
        const renders = hq.getGallery();
        if (renders.length === 0) {
            gallery.innerHTML = '';
            return;
        }

        gallery.innerHTML = renders.map(r => `
            <div class="hq-gallery-item" data-job-id="${r.job_id}">
                <img class="hq-gallery-thumb" src="/api/render/${r.job_id}/thumbnail" alt="render" onerror="this.style.display='none'">
                <div class="hq-gallery-info">
                    <span style="font-size:0.72em; color:var(--text-secondary);">${r.job_id}</span>
                </div>
                <a class="hq-gallery-download" href="/api/render/${r.job_id}/download" download title="Download">
                    <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3"/>
                    </svg>
                </a>
            </div>
        `).join('');
    }
}

// --- Palette Selector ---
export function initPaletteSelector(palettes, onSelect) {
    const grid = document.getElementById('palette-grid');
    if (!grid) return;
    grid.innerHTML = '';

    palettes.forEach((p, idx) => {
        const swatch = document.createElement('div');
        swatch.className = 'palette-swatch' + (idx === 0 ? ' active' : '');
        swatch.textContent = p.name;
        swatch.style.background = `linear-gradient(135deg, ${p.preview[0]}, ${p.preview[1]}, ${p.preview[2]})`;
        swatch.addEventListener('click', () => {
            grid.querySelectorAll('.palette-swatch').forEach(s => s.classList.remove('active'));
            swatch.classList.add('active');
            onSelect(p.name);
        });
        grid.appendChild(swatch);
    });
}
