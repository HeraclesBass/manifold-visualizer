/**
 * engine.js — Core Three.js scene, renderer, camera, controls, main loop.
 * Entry point that imports and orchestrates all other modules.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// --- Module State ---
let scene, camera, renderer, controls, container;
let currentMesh = null;
let currentLOD = null;
let lodEnabled = true;
let manifoldData = null;
let currentManifoldType = 'mandelbox';
let previousManifoldType = null;  // tracks type changes for camera reset decisions
let currentParams = {};
let targetCameraPos = null;
let cameraLerping = false;
let clock = new THREE.Clock();
let gridHelper, axesHelper;
let isFullscreenMode = false;

// GPU fractal state
let gpuFractalQuad = null;
let gpuFractalActive = false;
let gpuFractalFocalLength = 1.5;
let gpuFractalTargetDist = 4.3;  // smooth zoom target distance

// Morph state
let morphEnabled = false;
let morphFactor = 0;
let morphAutoPlay = false;
let morphAutoDirection = 1;
let morphTargetType = null;
let morphDuration = 10; // seconds for full sweep

// WASD fly state
const flyKeys = { w: false, a: false, s: false, d: false, q: false, e: false };
const flyVelocity = new THREE.Vector3();
let flySpeed = 2.0;  // units per second (scales with camera distance)

// Arrow key look state
const lookKeys = { up: false, down: false, left: false, right: false };
const lookVelocity = { yaw: 0, pitch: 0 };
const lookSpeed = 0.6;  // radians per second

// Background state
let backgroundMesh = null;
let backgroundType = 'off';  // 'off', 'void', 'nebula', 'starfield', 'plasma', 'echo'

// Reusable temp vectors (avoid per-frame allocations in animate loop)
const _yAxis = new THREE.Vector3(0, 1, 0);
const _forward = new THREE.Vector3();
const _right = new THREE.Vector3();
const _up = new THREE.Vector3();
const _desired = new THREE.Vector3();
const _delta = new THREE.Vector3();
const _offset = new THREE.Vector3();
const _dir = new THREE.Vector3();

// Progressive rendering state
let prevCamPos = new THREE.Vector3();
let prevCamTarget = new THREE.Vector3();
let progressiveSteps = 32;
let progressiveEpsilon = 0.005;
let framesSinceMove = 0;
const PROGRESSIVE_RAMP = [
    { frames: 0,  steps: 96,  epsilon: 0.002 },
    { frames: 5,  steps: 128, epsilon: 0.001 },
    { frames: 15, steps: 192, epsilon: 0.0005 },
    { frames: 45, steps: 256, epsilon: 0.00025 },
    { frames: 90, steps: 384, epsilon: 0.0001 },
];

// Recording state
let mediaRecorder = null;
let recordedChunks = [];
let recordingActive = false;
let recordingStartTime = 0;

// Performance overlay state
let perfOverlayVisible = false;
let perfFrameCount = 0;
let perfLastTime = 0;
let perfFPS = 0;

// WebGPU state
let gpuDevice = null;
let gpuAdapter = null;
let gpuAvailable = false;

// v7.0 Light + Feature uniform buffers (WebGPU path)
let gpuLightBuffer = null;    // 256 bytes — 8 lights
let gpuFeatureBuffer = null;  // 32 bytes — feature flags

// v7.0 Light DataTextures (GLSL/Three.js path)
let lightPositionsTex = null;  // 8x1 RGBA Float32
let lightColorsTex = null;     // 8x1 RGBA Float32
const lightPositionsData = new Float32Array(32); // 8 lights × 4 (xyz + intensity)
const lightColorsData = new Float32Array(32);    // 8 lights × 4 (rgb + phase)

// v7.0 Feature uniform data (hoisted to avoid per-frame allocation)
const featureUniforms = new Float32Array(8);

// v7.0: HDR support cache (null = not yet checked)
let hdrSupported = null;
let gpuCanvas = null;    // offscreen canvas for WebGPU render output
let gpuContext = null;
let adaptiveTilesModule = null;  // loaded dynamically when WebGPU available
let adaptiveTilesActive = false;

// Module references (set by init)
let postprocessingModule = null;
let colorsModule = null;
let audioModule = null;
let animationModule = null;
let fractalsModule = null;
let shadersModule = null;
let uiModule = null;
let presetsModule = null;
let reactivityModule = null;
let liveModule = null;
let lfoModule = null;
let journeyModule = null;
let lightsModule = null;
let compositorModule = null; // v7.0: Wave 5 — 2-layer fractal compositing
let compositorLayer1Material = null; // v7.0: tracks Layer 1 material for per-frame uniform sync
let projectionModule = null; // v7.0: Wave 3 — 360/VR projection modes
let remoteGPUModule = null;  // v8.0: Lambda GPU remote rendering
let hqRenderModule = null;   // v10.0: HQ offline render engine

// v7.0: Path tracing state (Task #12)
let pathTracingEnabled = false;

// v7.0: Performance tier auto-detection (Task #16)
const PERF_TIERS = { LOW: 'low', MEDIUM: 'medium', HIGH: 'high' };
let currentPerfTier = PERF_TIERS.HIGH;
let perfTierLocked = false;
let perfTierLastCheck = 0;
const PERF_CHECK_INTERVAL = 2000; // ms
const PERF_UPGRADE_THRESHOLD = 5;  // consecutive good windows to upgrade
const PERF_DOWNGRADE_THRESHOLD = 3; // consecutive bad windows to downgrade
let perfUpgradeCount = 0;
let perfDowngradeCount = 0;

const DISPLAY_NAMES = {
    torus: 'Torus',
    klein_bottle: 'Klein Bottle',
    mobius_strip: 'Mobius Strip',
    sphere: 'Sphere',
    projective_plane: 'Projective Plane',
    menger_sponge: 'Menger Sponge',
    sierpinski_tetrahedron: 'Sierpinski Tetrahedron',
    fractal_torus: 'Fractal Torus',
    apollonian_gasket: 'Apollonian Gasket',
    hyperbolic_paraboloid: 'Hyperbolic Paraboloid',
    catenoid: 'Catenoid',
    helicoid: 'Helicoid',
    enneper_surface: 'Enneper Surface',
    mandelbulb: 'Mandelbulb',
    julia3d: 'Julia 3D',
    mandelbox: 'Mandelbox',
    sierpinski: 'Sierpinski IFS',
    kalibox: 'KaliBox IFS',
    pseudokleinian: 'Pseudo-Kleinian',
    amazingsurf: 'AmazingSurf',
    mengermbox: 'Menger-Mandelbox',
    bristorbrot: 'Bristorbrot',
    amazingbox: 'Amazingbox',
    quatmandelbrot: 'Quat Mandelbrot',
};

const GPU_FRACTALS = ['mandelbulb', 'julia3d', 'mandelbox', 'sierpinski', 'kalibox', 'pseudokleinian', 'amazingsurf', 'mengermbox', 'bristorbrot', 'amazingbox', 'quatmandelbrot'];

// --- WebGPU Initialization ---
async function initWebGPU() {
    if (!navigator.gpu) {
        console.log('engine.js: WebGPU not available — using WebGL only');
        return;
    }
    try {
        gpuAdapter = await navigator.gpu.requestAdapter({
            powerPreference: 'high-performance'
        });
        if (!gpuAdapter) {
            console.warn('engine.js: WebGPU adapter not found');
            return;
        }

        // Request device with compute shader support
        gpuDevice = await gpuAdapter.requestDevice({
            requiredFeatures: [],
            requiredLimits: {
                maxStorageBufferBindingSize: gpuAdapter.limits.maxStorageBufferBindingSize,
                maxComputeWorkgroupSizeX: 256,
                maxComputeWorkgroupSizeY: 1,
                maxComputeWorkgroupSizeZ: 1,
            }
        });

        gpuDevice.lost.then((info) => {
            console.warn('engine.js: WebGPU device lost:', info.message);
            gpuDevice = null;
            gpuAvailable = false;
            // Cascade cleanup to GPU-dependent modules
            if (audioModule && audioModule.destroyGPUCompute) {
                audioModule.destroyGPUCompute();
            }
            if (adaptiveTilesModule && adaptiveTilesModule.destroy) {
                adaptiveTilesModule.destroy();
            }
            adaptiveTilesActive = false;
        });

        gpuAvailable = true;
        console.log('engine.js: WebGPU device initialized —',
            gpuAdapter.info?.vendor || 'unknown GPU',
            `(max buffer: ${(gpuAdapter.limits.maxStorageBufferBindingSize / 1024 / 1024).toFixed(0)} MB)`);

        // Try to init GPU audio compute if audio module is already registered
        if (audioModule && audioModule.initGPUCompute) {
            audioModule.initGPUCompute(gpuDevice).catch(() => {});
        }

        // Load adaptive tile system
        try {
            adaptiveTilesModule = await import('/static/js/adaptive-tiles.js');
            adaptiveTilesModule.init(gpuDevice, window.innerWidth, window.innerHeight);
            adaptiveTilesActive = true;
            console.log('engine.js: Adaptive tile raymarching enabled');
        } catch (err2) {
            console.warn('engine.js: Adaptive tiles failed:', err2.message);
            adaptiveTilesActive = false;
        }

        // v7.0: Allocate second UBO + micro-UBO for Wave 0A
        initV7Buffers();
    } catch (err) {
        console.warn('engine.js: WebGPU init failed:', err.message);
        gpuAvailable = false;
    }
}

// --- v7.0: Allocate GPU buffers for light and feature data ---
function initV7Buffers() {
    if (!gpuDevice) return;
    gpuLightBuffer = gpuDevice.createBuffer({
        size: 256,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        label: 'v7.0 LightUniforms',
    });
    gpuFeatureBuffer = gpuDevice.createBuffer({
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        label: 'v7.0 FeatureUniforms',
    });
    console.log('engine.js: v7.0 LightUniforms + FeatureUniforms buffers allocated');
}

// --- v7.0: HDR render target support detection ---
// WebGL2 always has RGBA16F (core). WebGL1 needs EXT_color_buffer_float.
// Called lazily so renderer is guaranteed to exist before the check runs.
function checkHDRSupport() {
    if (!renderer) return true; // assume capable before renderer is created
    const gl = renderer.getContext();
    if (gl instanceof WebGL2RenderingContext) return true;
    return !!gl.getExtension('EXT_color_buffer_float');
}

// Returns true when the WebGL context supports RGBA16F render targets.
// index.html should pass this to postprocessing.init() as the isHDR argument:
//   postMod.init(engine.getRenderer(), engine.getScene(), engine.getCamera(), engine.isHDRSupported())
// NOTE: index.html is not owned by this task — the call there is unchanged; the default
// isHDR=true in postprocessing.init() ensures HDR is enabled where supported.
export function isHDRSupported() {
    if (hdrSupported === null) {
        hdrSupported = checkHDRSupport();
    }
    return hdrSupported;
}

// Returns a string label for the current HDR mode: 'half-float' or 'byte'.
export function getHDRMode() {
    return isHDRSupported() ? 'half-float' : 'byte';
}

// --- Initialization ---
export function init(containerEl) {
    container = containerEl;

    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1a1a2e);

    camera = new THREE.PerspectiveCamera(
        60, container.clientWidth / container.clientHeight, 0.01, 1000
    );
    camera.position.set(3, 2, 4);

    renderer = new THREE.WebGLRenderer({
        antialias: true,
        preserveDrawingBuffer: true,
        alpha: true
    });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.0;
    container.appendChild(renderer.domElement);

    // Initialize WebGPU device (non-blocking, for compute + future WGSL rendering)
    initWebGPU();

    // Lights
    scene.add(new THREE.AmbientLight(0x404060, 0.6));
    const dirLight = new THREE.DirectionalLight(0xffffff, 0.9);
    dirLight.position.set(5, 5, 5);
    scene.add(dirLight);
    const backLight = new THREE.DirectionalLight(0x4444ff, 0.3);
    backLight.position.set(-3, -2, -4);
    scene.add(backLight);

    // Grid & Axes (hidden — no UI toggle)
    gridHelper = new THREE.GridHelper(10, 20, 0x222244, 0x1a1a3e);
    gridHelper.position.y = -2;
    gridHelper.visible = false;
    scene.add(gridHelper);
    axesHelper = new THREE.AxesHelper(3);
    axesHelper.position.y = -2;
    axesHelper.visible = false;
    scene.add(axesHelper);

    // Controls
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.018;
    controls.rotateSpeed = 0.35;

    // Cancel camera lerp when user starts interacting (scroll/drag/pinch)
    // so the lerp doesn't fight OrbitControls zoom input every frame
    controls.addEventListener('start', () => { cameraLerping = false; });

    // Smooth GPU fractal zoom: accumulate scroll into a target distance,
    // then the animate loop lerps the camera there smoothly.
    // OrbitControls zoom is disabled for GPU fractals so this doesn't fight it.
    renderer.domElement.addEventListener('wheel', (e) => {
        if (!gpuFractalActive) return;
        e.preventDefault();
        const factor = 1 - e.deltaY * 0.0007;
        gpuFractalTargetDist = Math.max(0.0001, Math.min(100, gpuFractalTargetDist * factor));
    }, { passive: false });

    // WASD fly + Arrow look keys (track held state, applied in animate loop)
    const arrowMap = { arrowup: 'up', arrowdown: 'down', arrowleft: 'left', arrowright: 'right' };
    window.addEventListener('keydown', (e) => {
        // Don't capture when typing in inputs
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;
        // Don't capture s/d when Live tab is active (snare/drop shortcuts)
        const liveTab = document.getElementById('tab-live');
        if (liveTab && liveTab.classList.contains('active')) {
            if (e.key.toLowerCase() === 's' || e.key.toLowerCase() === 'd') return;
        }
        const k = e.key.toLowerCase();
        if (k in flyKeys) flyKeys[k] = true;
        if (!e.shiftKey && k in arrowMap) { lookKeys[arrowMap[k]] = true; e.preventDefault(); }
    });
    window.addEventListener('keyup', (e) => {
        const k = e.key.toLowerCase();
        if (k in flyKeys) flyKeys[k] = false;
        if (k in arrowMap) lookKeys[arrowMap[k]] = false;
    });
    // Clear keys on blur so held keys don't stick when window loses focus
    window.addEventListener('blur', () => {
        for (const k in flyKeys) flyKeys[k] = false;
        for (const k in lookKeys) lookKeys[k] = false;
        lookVelocity.yaw = 0; lookVelocity.pitch = 0;
    });

    // Resize handler
    window.addEventListener('resize', onResize);

    // Start animation loop
    animate();

    return { scene, camera, renderer, controls };
}


// --- Curvature Color Mapping ---
function curvatureToColor(k, minK, maxK) {
    const range = Math.max(Math.abs(minK), Math.abs(maxK), 0.001);
    const t = Math.max(-1, Math.min(1, k / range));
    if (t < 0) return new THREE.Color(1 + t, 1 + t, 1);
    return new THREE.Color(1, 1 - t, 1 - t);
}

function parametricColor(index, total) {
    const hue = (index / total) * 0.8;
    return new THREE.Color().setHSL(hue, 0.7, 0.55);
}

// --- Build Geometry ---
function buildGeometry(data) {
    const geometry = new THREE.BufferGeometry();
    const verts = data.vertices, faces = data.faces;
    const norms = data.normals, curv = data.curvature;

    const positions = [], normalAttrs = [], colors = [];
    const displayMode = document.querySelector('input[name="display-mode"]:checked')?.value || 'solid';
    const showCurv = document.getElementById('curvature-toggle')?.checked;

    let minK = Infinity, maxK = -Infinity;
    if (curv) for (const k of curv) { if (k < minK) minK = k; if (k > maxK) maxK = k; }

    for (const face of faces) {
        for (let j = 0; j < 3; j++) {
            const vi = face[j];
            const v = verts[vi];
            positions.push(v[0], v[1], v[2]);

            if (norms && norms[vi]) {
                const n = norms[vi];
                normalAttrs.push(n[0], n[1], n[2]);
            } else {
                normalAttrs.push(0, 1, 0);
            }

            if (showCurv && curv) {
                const c = curvatureToColor(curv[vi], minK, maxK);
                colors.push(c.r, c.g, c.b);
            } else if (displayMode === 'parametric') {
                const c = parametricColor(vi, verts.length);
                colors.push(c.r, c.g, c.b);
            } else {
                colors.push(0.4, 0.6, 0.9);
            }
        }
    }

    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normalAttrs, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    if (!norms || norms.length === 0) geometry.computeVertexNormals();
    return geometry;
}

// --- Create Material ---
function createMaterial() {
    const mode = document.querySelector('input[name="display-mode"]:checked')?.value || 'solid';
    const showCurv = document.getElementById('curvature-toggle')?.checked;
    if (mode === 'wireframe') {
        return new THREE.MeshBasicMaterial({ color: 0x00d4ff, wireframe: true });
    }
    if (showCurv || mode === 'parametric') {
        return new THREE.MeshPhongMaterial({ vertexColors: true, side: THREE.DoubleSide, shininess: 40 });
    }
    return new THREE.MeshPhongMaterial({ color: 0x4488cc, side: THREE.DoubleSide, shininess: 60, specular: 0x222244 });
}

// --- Remove current scene objects ---
function clearCurrentObjects() {
    if (gpuFractalQuad) {
        scene.remove(gpuFractalQuad);
        gpuFractalQuad.geometry.dispose();
        gpuFractalQuad.material.dispose();
        gpuFractalQuad = null;
        gpuFractalActive = false;
        // Reset OrbitControls to defaults for mesh-based manifolds
        if (controls) {
            controls.enableZoom = true;
            controls.zoomSpeed = 0.5;
            controls.minDistance = 0;
            controls.maxDistance = Infinity;
            controls.enablePan = true;
            controls.minPolarAngle = 0;
            controls.maxPolarAngle = Math.PI;
            controls.panSpeed = 0.5;
        }
    }
    if (currentLOD) {
        currentLOD.traverse((child) => {
            if (child.isMesh) { child.geometry.dispose(); child.material.dispose(); }
        });
        scene.remove(currentLOD);
        currentLOD = null;
    }
    if (currentMesh) {
        scene.remove(currentMesh);
        currentMesh.geometry.dispose();
        currentMesh.material.dispose();
        currentMesh = null;
    }
}

// --- Update Mesh ---
export function updateMesh(resetCamera = true) {
    // Don't rebuild mesh if a GPU fractal is active — display modes don't apply
    if (gpuFractalActive) return;
    if (!manifoldData) return;

    clearCurrentObjects();

    const geometry = buildGeometry(manifoldData);
    const material = createMaterial();
    currentMesh = new THREE.Mesh(geometry, material);
    scene.add(currentMesh);

    geometry.computeBoundingSphere();
    const center = geometry.boundingSphere.center;
    const radius = geometry.boundingSphere.radius;
    currentMesh.position.set(-center.x, -center.y, -center.z);

    if (resetCamera) {
        const dist = radius * 3;
        targetCameraPos = new THREE.Vector3(dist * 0.7, dist * 0.5, dist * 0.9);
        cameraLerping = true;
        controls.target.set(0, 0, 0);
    }
}

// --- Update Mesh with LOD (3 resolution levels) ---
function updateMeshWithLOD(dataHigh, dataMid, dataLow, resetCamera = true) {
    clearCurrentObjects();

    const material = createMaterial();
    const lod = new THREE.LOD();

    // High detail: 0 to 5 units
    const geoHigh = buildGeometry(dataHigh);
    lod.addLevel(new THREE.Mesh(geoHigh, material), 0);

    // Medium detail: 5 to 15 units
    const geoMid = buildGeometry(dataMid);
    lod.addLevel(new THREE.Mesh(geoMid, material.clone()), 5);

    // Low detail: 15+ units
    const geoLow = buildGeometry(dataLow);
    lod.addLevel(new THREE.Mesh(geoLow, material.clone()), 15);

    // Position LOD at geometry center
    geoHigh.computeBoundingSphere();
    const center = geoHigh.boundingSphere.center;
    const radius = geoHigh.boundingSphere.radius;
    lod.position.set(-center.x, -center.y, -center.z);

    scene.add(lod);
    currentLOD = lod;

    if (resetCamera) {
        const dist = radius * 3;
        targetCameraPos = new THREE.Vector3(dist * 0.7, dist * 0.5, dist * 0.9);
        cameraLerping = true;
        controls.target.set(0, 0, 0);
    }
}

export function setLODEnabled(on) { lodEnabled = on; }

// --- GPU Fractal Rendering ---
export function setGPUFractal(material, resetCamera = true) {
    clearCurrentObjects();

    // Disable Three.js tone mapping injection — fractal shaders do own gamma correction
    material.toneMapped = false;
    // Enable alpha blending so background meshes show through missed rays
    material.transparent = true;
    material.depthWrite = false;

    const geom = new THREE.PlaneGeometry(2, 2);
    gpuFractalQuad = new THREE.Mesh(geom, material);
    gpuFractalQuad.frustumCulled = false;
    gpuFractalQuad.renderOrder = 999;
    scene.add(gpuFractalQuad);
    gpuFractalActive = true;

    // Re-assign to compositor Layer 0 if active (shares live material reference)
    if (compositorModule?.isEnabled?.()) {
        compositorModule.setLayerFractal(0, currentManifoldType, material);
    }

    // Sync background-active flag with fractal shader
    if (material.uniforms.uBgActive) {
        material.uniforms.uBgActive.value = backgroundType === 'off' ? 0.0 : 1.0;
    }

    // Auto-enable temporal accumulation for GPU fractals
    if (postprocessingModule && postprocessingModule.enableTemporal) {
        postprocessingModule.enableTemporal(true);
    }

    // Fixed focal length (camera FOV for raymarcher, NOT a zoom mechanism)
    gpuFractalFocalLength = 1.5;

    // Disable OrbitControls zoom — our smooth wheel handler moves the camera instead.
    controls.enableZoom = false;

    // Enable panning so the user can re-center the orbit target on any surface feature.
    controls.enablePan = true;
    controls.panSpeed = 0.3;

    // Mild polar constraint to prevent pole-flip disorientation
    controls.minPolarAngle = 0.1;
    controls.maxPolarAngle = Math.PI - 0.1;

    if (resetCamera) {
        // Cinematic reveal: start further out, smooth zoom to ideal framing
        const idealPos = new THREE.Vector3(0.0, 0.8, 4.2);
        const revealPos = idealPos.clone().multiplyScalar(1.8);  // start 1.8x further

        // Jump camera to reveal position, then smooth-zoom to ideal
        camera.position.copy(revealPos);
        controls.target.set(0, 0, 0);
        gpuFractalTargetDist = idealPos.length();  // zoom target is the ideal distance
        cameraLerping = false;  // no position lerp — the zoom lerp handles the approach
    } else {
        // Keep current camera but update zoom target to match
        gpuFractalTargetDist = camera.position.distanceTo(controls.target);
    }
}

export function isGPUFractalActive() { return gpuFractalActive; }

export function getGPUFractalMaterial() {
    return gpuFractalQuad ? gpuFractalQuad.material : null;
}

// --- Param Slider Auto-Play ---
const paramAutoPlayers = {};
const paramBounds = {}; // { key: { lo, hi, loSpan, hiSpan } }
let autoPlaySpeed = 1.0; // global speed multiplier

export function setAutoPlaySpeed(v) { autoPlaySpeed = v; }

function stopAllAutoPlay() {
    for (const key in paramAutoPlayers) {
        const btn = paramAutoPlayers[key].btn;
        if (btn) btn.textContent = '\u25B6';
        delete paramAutoPlayers[key];
    }
}

function toggleAutoPlay(key, slider, valSpan, step, btn) {
    if (paramAutoPlayers[key]) {
        btn.textContent = '\u25B6';
        delete paramAutoPlayers[key];
        return;
    }
    const fullRange = parseFloat(slider.max) - parseFloat(slider.min);
    // Sweep full range in ~60s using a float accumulator (avoids step rounding)
    const speed = fullRange / 60 / 60;
    btn.textContent = '\u23F8';
    paramAutoPlayers[key] = {
        dir: 1,
        accum: parseFloat(slider.value),
        slider, valSpan, step, btn, speed,
        lastDelta: 0,
    };
}

// Called from animate() BEFORE uniform push — advances all active auto-players
function updateAutoPlayers() {
    let anyChanged = false;
    for (const key in paramAutoPlayers) {
        const p = paramAutoPlayers[key];
        const b = paramBounds[key];
        const curLo = b ? b.lo : parseFloat(p.slider.min);
        const curHi = b ? b.hi : parseFloat(p.slider.max);
        const delta = p.speed * p.dir * autoPlaySpeed;
        p.accum += delta;
        if (p.accum >= curHi) { p.accum = curHi; p.dir = -1; }
        if (p.accum <= curLo) { p.accum = curLo; p.dir = 1; }
        const stepped = Math.round(p.accum / p.step) * p.step;
        p.slider.value = stepped;
        p.valSpan.textContent = stepped.toFixed(2);
        currentParams[key] = p.accum;
        p.lastDelta = delta;
        anyChanged = true;
    }
    if (anyChanged) loadManifold();
}

// --- Fetch Param Definitions & Build Sliders ---
export async function fetchAndBuildParams(type) {
    stopAllAutoPlay();
    const paramSlidersDiv = document.getElementById('param-sliders');
    try {
        const resp = await fetch(`/api/manifold/${type}/params`);
        const data = await resp.json();
        currentParams = {};
        if (paramSlidersDiv) paramSlidersDiv.innerHTML = '';

        const params = data.params || {};
        const keys = Object.keys(params);
        if (keys.length === 0) return;

        for (const key of keys) {
            const p = params[key];
            currentParams[key] = p.default;

            const group = document.createElement('div');
            group.className = 'control-group';

            const label = document.createElement('label');
            const valSpan = document.createElement('span');
            valSpan.className = 'range-value';
            valSpan.textContent = p.default;
            valSpan.id = `param-val-${key}`;
            label.textContent = p.label + ' ';
            label.appendChild(valSpan);

            const slider = document.createElement('input');
            slider.type = 'range';
            slider.min = p.min;
            slider.max = p.max;
            slider.value = p.default;
            slider.step = p.step;
            slider.dataset.paramKey = key;

            slider.addEventListener('input', () => {
                valSpan.textContent = slider.value;
            });
            slider.addEventListener('change', () => {
                currentParams[key] = parseFloat(slider.value);
                loadManifold();
            });

            // Bounds display
            const boundsSpan = document.createElement('span');
            boundsSpan.className = 'param-bounds';
            const loSpan = document.createElement('span');
            loSpan.className = 'param-bound-val';
            loSpan.textContent = '';
            const hiSpan = document.createElement('span');
            hiSpan.className = 'param-bound-val';
            hiSpan.textContent = '';
            paramBounds[key] = { lo: p.min, hi: p.max, loSpan, hiSpan, sliderMin: p.min, sliderMax: p.max };

            const setLoBtn = document.createElement('button');
            setLoBtn.className = 'param-bound-btn';
            setLoBtn.textContent = '[';
            setLoBtn.title = 'Set low reversal point';
            setLoBtn.addEventListener('click', () => {
                const v = parseFloat(slider.value);
                const b = paramBounds[key];
                b.lo = v;
                if (b.hi < v) b.hi = v;
                loSpan.textContent = v.toFixed(1);
                hiSpan.textContent = b.hi.toFixed(1);
                boundsSpan.style.display = 'inline';
            });

            const setHiBtn = document.createElement('button');
            setHiBtn.className = 'param-bound-btn';
            setHiBtn.textContent = ']';
            setHiBtn.title = 'Set high reversal point';
            setHiBtn.addEventListener('click', () => {
                const v = parseFloat(slider.value);
                const b = paramBounds[key];
                b.hi = v;
                if (b.lo > v) b.lo = v;
                hiSpan.textContent = v.toFixed(1);
                loSpan.textContent = b.lo.toFixed(1);
                boundsSpan.style.display = 'inline';
            });

            const resetBoundsBtn = document.createElement('button');
            resetBoundsBtn.className = 'param-bound-btn param-bound-reset';
            resetBoundsBtn.textContent = '\u00D7';
            resetBoundsBtn.title = 'Reset bounds to full range';
            resetBoundsBtn.addEventListener('click', () => {
                const b = paramBounds[key];
                b.lo = b.sliderMin;
                b.hi = b.sliderMax;
                loSpan.textContent = '';
                hiSpan.textContent = '';
                boundsSpan.style.display = 'none';
            });

            boundsSpan.appendChild(loSpan);
            boundsSpan.appendChild(document.createTextNode(' \u2194 '));
            boundsSpan.appendChild(hiSpan);
            boundsSpan.appendChild(resetBoundsBtn);
            boundsSpan.style.display = 'none';

            const playBtn = document.createElement('button');
            playBtn.className = 'param-play-btn';
            playBtn.textContent = '\u25B6';
            playBtn.title = 'Auto-sweep';
            playBtn.addEventListener('click', () => {
                toggleAutoPlay(key, slider, valSpan, parseFloat(p.step), playBtn);
            });

            const sliderRow = document.createElement('div');
            sliderRow.className = 'param-slider-row';
            sliderRow.appendChild(setLoBtn);
            sliderRow.appendChild(slider);
            sliderRow.appendChild(setHiBtn);
            sliderRow.appendChild(playBtn);

            group.appendChild(label);
            group.appendChild(sliderRow);
            group.appendChild(boundsSpan);
            paramSlidersDiv.appendChild(group);
        }
    } catch (e) {
        // Params are optional
    }
}

// --- Fetch Manifold Data ---
export async function loadManifold(typeOverride) {
    const manifoldSelect = document.getElementById('manifold-select');
    const resolutionSlider = document.getElementById('resolution-slider');
    const loadingIndicator = document.getElementById('loading-indicator');
    const errorMessage = document.getElementById('error-message');

    const type = typeOverride || manifoldSelect.value;
    const typeChanged = type !== previousManifoldType;
    previousManifoldType = type;
    currentManifoldType = type;
    const resolution = resolutionSlider?.value || 30;
    if (loadingIndicator) loadingIndicator.style.display = 'block';
    if (errorMessage) errorMessage.style.display = 'none';

    // Check if this is a GPU fractal
    if (GPU_FRACTALS.includes(type)) {
        if (loadingIndicator) loadingIndicator.style.display = 'none';
        if (fractalsModule) {
            // Update semantic labels for fractal mod targets
            if (reactivityModule && reactivityModule.setFractalModLabels) {
                reactivityModule.setFractalModLabels(type);
            }

            // If same fractal type, update uniforms in-place (no flicker)
            if (!typeChanged && gpuFractalActive && gpuFractalQuad) {
                const u = gpuFractalQuad.material.uniforms;
                if (u.uPower)       u.uPower.value       = currentParams.power      ?? u.uPower.value;
                if (u.uMaxIter)     u.uMaxIter.value      = currentParams.maxIter    ?? u.uMaxIter.value;
                if (u.uBailout)     u.uBailout.value      = currentParams.bailout    ?? currentParams.foldAngle ?? currentParams.rotAngle ?? u.uBailout.value;
                if (u.uScale)       u.uScale.value        = currentParams.scale      ?? currentParams.csize_x ?? currentParams.sliceW ?? u.uScale.value;
                if (u.uMinRadius)   u.uMinRadius.value    = currentParams.minRadius  ?? currentParams.offset ?? currentParams.rotXW ?? u.uMinRadius.value;
                if (u.uFixedRadius) u.uFixedRadius.value  = currentParams.fixedRadius ?? currentParams.csize_z ?? currentParams.rotYW ?? u.uFixedRadius.value;
                if (u.uJuliaC) {
                    u.uJuliaC.value.set(
                        currentParams.juliaC_x ?? u.uJuliaC.value.x,
                        currentParams.juliaC_y ?? u.uJuliaC.value.y,
                        currentParams.juliaC_z ?? u.uJuliaC.value.z,
                        currentParams.juliaC_w ?? u.uJuliaC.value.w,
                    );
                }
                updateInfoPanel(type, { gpu: true });
            } else {
                const material = fractalsModule.createFractalMaterial(type, currentParams);
                if (material) {
                    setGPUFractal(material, typeChanged);
                    updateInfoPanel(type, { gpu: true });
                }
            }
        }
        return;
    }

    try {
        const paramStr = Object.entries(currentParams).map(([k, v]) => `&${k}=${v}`).join('');

        if (lodEnabled && resolution >= 20) {
            // LOD: fetch 3 resolutions in parallel
            const resHigh = resolution;
            const resMid = Math.max(10, Math.round(resolution * 0.6));
            const resLow = Math.max(5, Math.round(resolution * 0.3));

            const [respH, respM, respL] = await Promise.all([
                fetch(`/api/manifold/${type}?resolution=${resHigh}${paramStr}`),
                fetch(`/api/manifold/${type}?resolution=${resMid}${paramStr}`),
                fetch(`/api/manifold/${type}?resolution=${resLow}${paramStr}`),
            ]);

            if (!respH.ok) throw new Error(`${respH.status} ${respH.statusText}`);

            const dataHigh = await respH.json();
            const dataMid = respM.ok ? await respM.json() : dataHigh;
            const dataLow = respL.ok ? await respL.json() : dataMid;

            manifoldData = dataHigh;
            updateMeshWithLOD(dataHigh, dataMid, dataLow, typeChanged);
            updateInfoPanel(type, dataHigh);
        } else {
            // Single resolution (low res or LOD disabled)
            const response = await fetch(`/api/manifold/${type}?resolution=${resolution}${paramStr}`);
            if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);

            const data = await response.json();
            manifoldData = data;
            updateMesh(typeChanged);
            updateInfoPanel(type, data);
        }
    } catch (err) {
        if (errorMessage) {
            errorMessage.textContent = `Failed to load: ${err.message}`;
            errorMessage.style.display = 'block';
        }
    } finally {
        if (loadingIndicator) loadingIndicator.style.display = 'none';
    }
}

function updateInfoPanel(type, data) {
    const infoName = document.getElementById('info-name');
    const infoVertices = document.getElementById('info-vertices');
    const infoFaces = document.getElementById('info-faces');
    const infoOrientable = document.getElementById('info-orientable');
    const infoEuler = document.getElementById('info-euler');
    const infoGenus = document.getElementById('info-genus');

    if (infoName) infoName.textContent = DISPLAY_NAMES[type] || type;

    if (data.gpu) {
        if (infoVertices) infoVertices.textContent = 'GPU';
        if (infoFaces) infoFaces.textContent = 'Raymarched';
        if (infoOrientable) infoOrientable.innerHTML = '<span class="tag tag-na">N/A</span>';
        if (infoEuler) infoEuler.textContent = '-';
        if (infoGenus) infoGenus.textContent = '-';
        return;
    }

    if (infoVertices) infoVertices.textContent = data.vertices?.length?.toLocaleString() || '-';
    if (infoFaces) infoFaces.textContent = data.faces?.length?.toLocaleString() || '-';

    const info = data.info || {};
    if (infoOrientable) {
        if (info.orientable === true) {
            infoOrientable.innerHTML = '<span class="tag tag-yes">Yes</span>';
        } else if (info.orientable === false) {
            infoOrientable.innerHTML = '<span class="tag tag-no">No</span>';
        } else {
            infoOrientable.innerHTML = '<span class="tag tag-na">N/A</span>';
        }
    }
    if (infoEuler) infoEuler.textContent = info.euler_characteristic != null ? info.euler_characteristic : '-';
    if (infoGenus) infoGenus.textContent = info.genus != null ? info.genus : '-';
}

// --- Grid & Axes ---
export function toggleGrid(visible) {
    if (gridHelper) gridHelper.visible = visible;
    if (axesHelper) axesHelper.visible = visible;
}

// --- Auto-Rotate (custom: always orbits around origin, not controls.target) ---
let customAutoRotate = false;
let customAutoRotateSpeed = 2.0;

export function setAutoRotate(enabled, speed = 1.0) {
    customAutoRotate = enabled;
    customAutoRotateSpeed = speed * 2;
    // Keep OrbitControls auto-rotate OFF — we handle it ourselves
    controls.autoRotate = false;
}

// --- Camera ---
export function resetCamera() {
    if (gpuFractalActive) {
        targetCameraPos = new THREE.Vector3(0.0, 0.8, 4.2);
        gpuFractalFocalLength = 1.5;
        gpuFractalTargetDist = targetCameraPos.length();
    } else {
        targetCameraPos = new THREE.Vector3(3, 2, 4);
    }
    cameraLerping = true;
    controls.target.set(0, 0, 0);
}

// --- Screenshot ---
export function takeScreenshot() {
    renderer.render(scene, camera);
    const link = document.createElement('a');
    link.download = `manifold-${currentManifoldType}.png`;
    link.href = renderer.domElement.toDataURL('image/png');
    link.click();
}

// --- Recording ---
export function startRecording() {
    if (recordingActive) return;
    const stream = renderer.domElement.captureStream(30);
    mediaRecorder = new MediaRecorder(stream, { mimeType: 'video/webm; codecs=vp9' });
    recordedChunks = [];
    mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunks.push(e.data); };
    mediaRecorder.onstop = () => {
        const blob = new Blob(recordedChunks, { type: 'video/webm' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.download = `manifold-${currentManifoldType}-${Date.now()}.webm`;
        link.href = url;
        link.click();
        URL.revokeObjectURL(url);
    };
    mediaRecorder.start();
    recordingActive = true;
    recordingStartTime = performance.now();
    const indicator = document.getElementById('recording-indicator');
    if (indicator) indicator.style.display = 'block';
}

export function stopRecording() {
    if (!recordingActive || !mediaRecorder) return;
    mediaRecorder.stop();
    recordingActive = false;
    const indicator = document.getElementById('recording-indicator');
    if (indicator) indicator.style.display = 'none';
}

export function isRecording() { return recordingActive; }

// --- Fullscreen ---
export function enterFullscreen() {
    document.body.classList.add('fullscreen');
    isFullscreenMode = true;
    if (document.documentElement.requestFullscreen) {
        document.documentElement.requestFullscreen().catch(() => {});
    }
    onResize();
}

export function exitFullscreen() {
    document.body.classList.remove('fullscreen');
    isFullscreenMode = false;
    if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
    }
    onResize();
}

export function isFullscreen() { return isFullscreenMode; }

// --- Module Registration ---
export function registerModules(modules) {
    if (modules.postprocessing) postprocessingModule = modules.postprocessing;
    if (modules.colors) colorsModule = modules.colors;
    if (modules.audio) {
        audioModule = modules.audio;
        // Init GPU audio compute if WebGPU device is already available
        if (gpuAvailable && gpuDevice && audioModule.initGPUCompute) {
            audioModule.initGPUCompute(gpuDevice).catch(() => {});
        }
    }
    if (modules.animation) animationModule = modules.animation;
    if (modules.fractals) fractalsModule = modules.fractals;
    if (modules.shaders) shadersModule = modules.shaders;
    if (modules.ui) uiModule = modules.ui;
    if (modules.presets) presetsModule = modules.presets;
    if (modules.reactivity) reactivityModule = modules.reactivity;
    if (modules.live) liveModule = modules.live;
    if (modules.lfo) lfoModule = modules.lfo;
    if (modules.journey) journeyModule = modules.journey;
    if (modules.lights) lightsModule = modules.lights;
    if (modules.compositor) {
        compositorModule = modules.compositor;
        // Pass the Three.js renderer so compositor can allocate its FBOs.
        if (compositorModule.init) compositorModule.init(renderer);
    }
    if (modules.projection) projectionModule = modules.projection;
    if (modules.remoteGPU) {
        remoteGPUModule = modules.remoteGPU;
        // v10.0: No real-time frame streaming — A100 is offline HQ only.
        // WS connection kept alive for handshake, progress messages, and keepalive.
        // v9.0: Auto-connect to same-origin /ws on page load
        if (remoteGPUModule.autoConnect) {
            remoteGPUModule.autoConnect();
        }
    }
    if (modules.hqRender) {
        hqRenderModule = modules.hqRender;
        if (hqRenderModule.init) hqRenderModule.init(
            { getCurrentManifoldType, isGPUFractalActive: () => gpuFractalActive },
            remoteGPUModule,
        );
        // Route WS text messages to HQ render handler
        if (remoteGPUModule && remoteGPUModule.onServerMessage && hqRenderModule.handleRenderMessage) {
            remoteGPUModule.onServerMessage((msg) => hqRenderModule.handleRenderMessage(msg));
        }
    }

    // v7.0: Wire lights module with audio + shared buffers
    if (lightsModule) {
        if (lightsModule.setModules) lightsModule.setModules({ audio: audioModule });
        if (lightsModule.setBuffers) lightsModule.setBuffers(lightPositionsData, lightColorsData);
    }

    // Wire presets module with all module references
    if (presetsModule && presetsModule.setModules) {
        presetsModule.setModules({
            colors: colorsModule,
            postprocessing: postprocessingModule,
            animation: animationModule,
            audio: audioModule,
            reactivity: reactivityModule,
            lfo: lfoModule,
            journey: journeyModule,
            engine: { getCurrentManifoldType, getCurrentParams, setCurrentParams, loadManifold, getBackgroundType, setBackground },
        });
    }

    // Wire reactivity module with all module references
    if (reactivityModule && reactivityModule.setModules) {
        reactivityModule.setModules({
            audio: audioModule,
            postprocessing: postprocessingModule,
            colors: colorsModule,
            live: liveModule,
            lights: lightsModule,
            compositor: compositorModule, // v7.0: Wave 5 compositor targets
            engine: {
                setMeshScale: (v) => { if (currentMesh) currentMesh.scale.setScalar(v); },
                setAutoRotateSpeed: (v) => { customAutoRotateSpeed = v * 2; },
                setFractalUniform: (name, value) => {
                    if (gpuFractalActive && gpuFractalQuad && gpuFractalQuad.material.uniforms) {
                        const u = gpuFractalQuad.material.uniforms;
                        if (u[name]) u[name].value = value;
                    }
                },
                setFractalJuliaC: (component, value) => {
                    if (gpuFractalActive && gpuFractalQuad && gpuFractalQuad.material.uniforms) {
                        const u = gpuFractalQuad.material.uniforms;
                        if (u.uJuliaC) {
                            const idx = { x: 0, y: 1, z: 2, w: 3 }[component];
                            if (idx !== undefined) u.uJuliaC.value.setComponent(idx, value);
                        }
                    }
                },
                setGPUFractalFocalLength: (v) => { gpuFractalFocalLength = v; },
                setOrbitTrapComponent: (axis, value) => {
                    if (gpuFractalActive && gpuFractalQuad && gpuFractalQuad.material.uniforms) {
                        const u = gpuFractalQuad.material.uniforms;
                        if (u.uOrbitTrapPoint) u.uOrbitTrapPoint.value[axis] = value;
                    }
                },
            },
        });
    }

    // Wire LFO module
    if (lfoModule && lfoModule.setModules) {
        lfoModule.setModules({
            audio: audioModule,
            reactivity: reactivityModule,
            engine: {
                setAutoRotateSpeed: (v) => { customAutoRotateSpeed = v * 2; },
            },
        });
    }

    // Wire journey module
    if (journeyModule && journeyModule.setModules) {
        journeyModule.setModules({
            audio: audioModule,
            reactivity: reactivityModule,
            lfo: lfoModule,
            colors: colorsModule,
            postprocessing: postprocessingModule,
            engine: {
                setAutoRotateSpeed: (v) => { customAutoRotateSpeed = v * 2; },
            },
        });
    }

    // Wire animation param handlers to engine/modules
    if (animationModule && animationModule.registerParam) {
        animationModule.registerParam('colorCycleSpeed', (v) => {
            if (colorsModule) colorsModule.setColorCycleSpeed(v);
        });
        animationModule.registerParam('bloomStrength', (v) => {
            if (postprocessingModule) postprocessingModule.setBloomParams({ strength: v });
        });
        animationModule.registerParam('rotationSpeed', (v) => {
            customAutoRotateSpeed = v * 2;
        });
        animationModule.registerParam('chromaticAmount', (v) => {
            if (postprocessingModule) postprocessingModule.setChromaticAberration(v);
        });
        animationModule.registerParam('grainIntensity', (v) => {
            if (postprocessingModule) postprocessingModule.setFilmGrain(v);
        });
        animationModule.registerParam('fractalPower', (v) => {
            setFractalUniform('uPower', v);
        });
        animationModule.registerParam('fractalScale', (v) => {
            setFractalUniform('uScale', v);
        });
        animationModule.registerParam('juliaC_x', (v) => {
            if (gpuFractalActive && gpuFractalQuad && gpuFractalQuad.material.uniforms.uJuliaC) {
                gpuFractalQuad.material.uniforms.uJuliaC.value.x = v;
            }
        });
        animationModule.registerParam('juliaC_y', (v) => {
            if (gpuFractalActive && gpuFractalQuad && gpuFractalQuad.material.uniforms.uJuliaC) {
                gpuFractalQuad.material.uniforms.uJuliaC.value.y = v;
            }
        });
        animationModule.registerParam('focalLength', (v) => {
            gpuFractalFocalLength = v;
        });
    }
}

// --- Resize ---
function onResize() {
    const w = container.clientWidth, h = container.clientHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    if (postprocessingModule && postprocessingModule.onResize) {
        postprocessingModule.onResize(w, h);
    }
    if (compositorModule && compositorModule.onResize) {
        compositorModule.onResize(w, h);
    }
}

// --- Animation Loop ---
function animate() {
    requestAnimationFrame(animate);
    const dt = clock.getDelta();
    const elapsed = clock.getElapsedTime();
    const perfFrameStart = performance.now();

    // Smooth camera lerp (cinematic transition when switching manifolds)
    if (cameraLerping && targetCameraPos) {
        const camBlend = 1 - Math.exp(-3.0 * dt);
        camera.position.lerp(targetCameraPos, camBlend);
        if (camera.position.distanceTo(targetCameraPos) < 0.01) {
            camera.position.copy(targetCameraPos);
            cameraLerping = false;
        }
    }

    // Custom auto-rotate: orbit both camera and target around the origin (Y axis).
    // Unlike OrbitControls auto-rotate, this keeps the object centered regardless
    // of where WASD fly or arrow look has moved the view.
    if (customAutoRotate) {
        const rotAngle = customAutoRotateSpeed * dt * 0.1;  // convert speed to radians/frame
        camera.position.applyAxisAngle(_yAxis, rotAngle);
        controls.target.applyAxisAngle(_yAxis, rotAngle);
    }

    // Update controls BEFORE reading camera position for GPU fractals
    controls.update();

    // WASD fly movement: velocity-based with smooth acceleration/deceleration
    {
        const camDist = camera.position.distanceTo(controls.target);
        const maxSpeed = flySpeed * Math.max(camDist * 0.5, 0.01);

        // Camera-local axes (reuse temp vectors)
        camera.getWorldDirection(_forward);
        _right.crossVectors(_forward, camera.up).normalize();
        _up.copy(camera.up).normalize();

        // Build desired velocity from key state
        _desired.set(0, 0, 0);
        if (flyKeys.w) _desired.addScaledVector(_forward, maxSpeed);
        if (flyKeys.s) _desired.addScaledVector(_forward, -maxSpeed);
        if (flyKeys.d) _desired.addScaledVector(_right, maxSpeed);
        if (flyKeys.a) _desired.addScaledVector(_right, -maxSpeed);
        if (flyKeys.e) _desired.addScaledVector(_up, maxSpeed);
        if (flyKeys.q) _desired.addScaledVector(_up, -maxSpeed);
        if (_desired.length() > maxSpeed) _desired.setLength(maxSpeed);

        // Smooth velocity: ramp up slowly, coast down smoothly
        const anyKey = flyKeys.w || flyKeys.a || flyKeys.s || flyKeys.d || flyKeys.q || flyKeys.e;
        const rate = anyKey ? 2.5 : 4.0;  // accel ~0.4s ramp, decel ~0.25s coast
        const blend = 1 - Math.exp(-rate * dt);
        flyVelocity.lerp(_desired, blend);

        // Apply velocity if significant
        if (flyVelocity.length() > maxSpeed * 0.001) {
            _delta.copy(flyVelocity).multiplyScalar(dt);
            camera.position.add(_delta);
            controls.target.add(_delta);
        } else {
            flyVelocity.set(0, 0, 0);
        }
    }

    // Arrow key look: rotate orbit target around camera (pivot view direction)
    {
        // Desired angular velocity from key state
        const desiredYaw = ((lookKeys.right ? 1 : 0) - (lookKeys.left ? 1 : 0)) * lookSpeed;
        const desiredPitch = ((lookKeys.up ? 1 : 0) - (lookKeys.down ? 1 : 0)) * lookSpeed;

        // Smooth angular velocity — slow ramp, long cinematic coast
        const anyLook = lookKeys.up || lookKeys.down || lookKeys.left || lookKeys.right;
        const lookRate = anyLook ? 1.5 : 2.0;
        const lookBlend = 1 - Math.exp(-lookRate * dt);
        lookVelocity.yaw += (desiredYaw - lookVelocity.yaw) * lookBlend;
        lookVelocity.pitch += (desiredPitch - lookVelocity.pitch) * lookBlend;

        // Apply rotation if significant
        if (Math.abs(lookVelocity.yaw) > 0.001 || Math.abs(lookVelocity.pitch) > 0.001) {
            _offset.copy(controls.target).sub(camera.position);

            // Yaw: rotate offset around world up axis
            const yawAngle = lookVelocity.yaw * dt;
            _offset.applyAxisAngle(camera.up, -yawAngle);

            // Pitch: rotate offset around camera-local right axis
            const pitchAngle = lookVelocity.pitch * dt;
            camera.getWorldDirection(_right);
            _right.crossVectors(_right, camera.up).normalize();
            _offset.applyAxisAngle(_right, pitchAngle);

            // Clamp pitch to avoid flipping (keep orbit target above/below horizon limits)
            const upDot = _dir.copy(_offset).normalize().dot(camera.up);
            if (Math.abs(upDot) > 0.95) {
                // Too close to poles, undo pitch
                _offset.applyAxisAngle(_right, -pitchAngle);
            }

            controls.target.copy(camera.position).add(_offset);
        } else {
            lookVelocity.yaw = 0;
            lookVelocity.pitch = 0;
        }
    }

    // Auto-play param sweep (merged into animate loop — no separate RAF)
    updateAutoPlayers();

    // Smooth zoom: lerp camera distance toward target.
    // OrbitControls handles rotation/pan, we handle distance separately.
    // After controls.update() sets the camera direction, we adjust the radius.
    if (gpuFractalActive) {
        _dir.copy(camera.position).sub(controls.target);
        const currentDist = _dir.length();
        if (currentDist > 1e-8 && Math.abs(currentDist - gpuFractalTargetDist) > currentDist * 1e-4) {
            const zoomBlend = 1 - Math.exp(-4.0 * dt);  // smooth frame-rate independent zoom
            const newDist = currentDist + (gpuFractalTargetDist - currentDist) * zoomBlend;
            _dir.normalize().multiplyScalar(newDist);
            camera.position.copy(controls.target).add(_dir);
        }
    }

    // Update GPU fractal uniforms
    if (gpuFractalActive && gpuFractalQuad && gpuFractalQuad.material.uniforms) {
        const u = gpuFractalQuad.material.uniforms;
        if (u.uTime) u.uTime.value = elapsed;
        if (u.uResolution) u.uResolution.value.set(container.clientWidth, container.clientHeight);
        if (u.uCameraPos) {
            u.uCameraPos.value.copy(camera.position);
        }
        if (u.uCameraTarget) {
            u.uCameraTarget.value.copy(controls.target);
        }
        if (u.uFocalLength) {
            u.uFocalLength.value = gpuFractalFocalLength;
        }
        // Per-frame shadow jitter seed (v5.0 — breaks penumbra banding)
        if (u.uShadowJitter) {
            u.uShadowJitter.value = (performance.now() % 10000) * 0.001;
        }

        // v7.0: Push projection mode uniforms (Task #10)
        if (projectionModule) {
            if (u.uProjectionMode) u.uProjectionMode.value = projectionModule.getMode();
            if (u.uEyeSeparation) u.uEyeSeparation.value = projectionModule.getEyeSeparation();
            if (u.uDomeAngle) u.uDomeAngle.value = projectionModule.getDomeAngle();
            // Write to featureUniforms for WGSL path
            featureUniforms[0] = projectionModule.getMode();      // projectionMode (read as i32 in WGSL)
            featureUniforms[1] = projectionModule.getEyeSeparation();
            featureUniforms[2] = projectionModule.getDomeAngle();
        }

        if (u.uColorOffset && colorsModule) {
            u.uColorOffset.value = colorsModule.getCycleOffset();
        }

        // Push dynamic palette coefficients to GPU fractal
        if (colorsModule && colorsModule.getCurrentCoefficients) {
            const coeff = colorsModule.getCurrentCoefficients();
            if (u.uPaletteA) u.uPaletteA.value.set(coeff.a[0], coeff.a[1], coeff.a[2]);
            if (u.uPaletteB) u.uPaletteB.value.set(coeff.b[0], coeff.b[1], coeff.b[2]);
            if (u.uPaletteC) u.uPaletteC.value.set(coeff.c[0], coeff.c[1], coeff.c[2]);
            if (u.uPaletteD) u.uPaletteD.value.set(coeff.d[0], coeff.d[1], coeff.d[2]);
        }

        // Push audio levels to GPU fractal for shape modulation
        // When reactivity module is active, it sets these via setFractalUniform().
        // Otherwise, fall back to direct audio push.
        if (!(reactivityModule && reactivityModule.isEnabled && reactivityModule.isEnabled()
              && reactivityModule.getBindings && reactivityModule.getBindings().length > 0)) {
            if (audioModule && audioModule.isActive && audioModule.isActive() && audioModule.isReactive && audioModule.isReactive()) {
                const sens = audioModule.getSensitivity();
                const ab = audioModule.getLegacyBass ? audioModule.getLegacyBass() : audioModule.getBass();
                const am = audioModule.getLegacyMid ? audioModule.getLegacyMid() : audioModule.getMid();
                const at = audioModule.getLegacyTreble ? audioModule.getLegacyTreble() : audioModule.getTreble();
                if (u.uAudioBass) u.uAudioBass.value = ab * sens;
                if (u.uAudioMid) u.uAudioMid.value = am * sens;
                if (u.uAudioTreble) u.uAudioTreble.value = at * sens;
            } else {
                if (u.uAudioBass) u.uAudioBass.value = 0.0;
                if (u.uAudioMid) u.uAudioMid.value = 0.0;
                if (u.uAudioTreble) u.uAudioTreble.value = 0.0;
            }
            // Zero out mod channels when not driven by reactivity
            if (u.uAudioMod1) u.uAudioMod1.value = 0.0;
            if (u.uAudioMod2) u.uAudioMod2.value = 0.0;
            if (u.uAudioMod3) u.uAudioMod3.value = 0.0;
            if (u.uAudioMod4) u.uAudioMod4.value = 0.0;
        }

        // Progressive rendering: detect camera movement, ramp quality over time
        const camMoved = !camera.position.equals(prevCamPos)
            || !controls.target.equals(prevCamTarget);

        // Camera velocity for temporal accumulation
        const camVelocity = camera.position.distanceTo(prevCamPos)
            + controls.target.distanceTo(prevCamTarget);
        // Param velocity: suppress temporal blend during auto-play sweeps
        // to prevent ghosting from blending old fractal shape with new
        let paramVelocity = 0;
        for (const key in paramAutoPlayers) {
            paramVelocity += Math.abs(paramAutoPlayers[key].lastDelta || 0);
        }
        const totalVelocity = camVelocity + paramVelocity * 10;
        if (postprocessingModule && postprocessingModule.updateTemporalBlend) {
            postprocessingModule.updateTemporalBlend(totalVelocity);
        }

        if (camMoved) {
            framesSinceMove = 0;
            prevCamPos.copy(camera.position);
            prevCamTarget.copy(controls.target);
        } else {
            framesSinceMove++;
        }

        // v7.0: Path tracing auto-switch (Task #12)
        if (pathTracingEnabled && gpuFractalActive) {
            if (framesSinceMove >= 30) {
                // Camera still — enable PT mode, high temporal blend for stochastic convergence
                if (postprocessingModule && postprocessingModule.setPathTraceMode) postprocessingModule.setPathTraceMode(1);
                if (u.uPathTraceMode) u.uPathTraceMode.value = 1;
                if (u.uPathTraceDepth) u.uPathTraceDepth.value = 1;
                // Write to featureUniforms for WGSL
                featureUniforms[3] = 1; // pathTraceMode
                featureUniforms[4] = 1; // pathTraceDepth
            } else {
                // Camera moving — disable PT, use standard temporal with neighborhood clamp
                if (postprocessingModule && postprocessingModule.setPathTraceMode) postprocessingModule.setPathTraceMode(0);
                if (u.uPathTraceMode) u.uPathTraceMode.value = 0;
                if (u.uPathTraceDepth) u.uPathTraceDepth.value = 0;
                featureUniforms[3] = 0;
                featureUniforms[4] = 0;
            }
        } else {
            featureUniforms[3] = 0;
            featureUniforms[4] = 0;
        }

        // Find base quality level from stillness ramp
        let level = PROGRESSIVE_RAMP[0];
        for (const l of PROGRESSIVE_RAMP) {
            if (framesSinceMove >= l.frames) level = l;
        }

        // Scale epsilon with camera distance for infinite zoom.
        // Closer camera = finer epsilon = resolves smaller fractal detail.
        // The DE (distance estimator) is mathematically exact at any scale —
        // we just need epsilon small enough to match the viewing scale.
        const camDist = camera.position.distanceTo(controls.target);
        const baseDistance = 4.3; // initial camera distance from origin
        const distRatio = Math.max(camDist / baseDistance, 1e-7);
        const zoomEpsilon = level.epsilon * distRatio;

        // Modestly increase steps at close range (DE less reliable near surface)
        const depthFactor = Math.max(0, Math.log2(1 / Math.max(distRatio, 0.001)));
        const zoomSteps = Math.min(Math.round(level.steps + depthFactor * 30), 512);

        if (u.uQualitySteps) u.uQualitySteps.value = zoomSteps;
        if (u.uQualityEpsilon) u.uQualityEpsilon.value = zoomEpsilon;

        // Progressive AO ramp: 2 samples while moving, 5 when camera still
        if (u.uAoSamples) {
            u.uAoSamples.value = framesSinceMove >= 15 ? 5 : 2;
        }

        // v7.0: Update light positions + audio-reactive intensities
        if (lightsModule && lightsModule.isEnabled && lightsModule.isEnabled()) {
            lightsModule.update(dt, elapsed);
        }

        // v7.0: Write light + feature data to GPU buffers (WGSL path)
        // lightPositionsData / lightColorsData are populated by lights.js (Wave 2)
        // For now they contain zeros, preserving legacy single-light behavior.
        if (gpuDevice && gpuLightBuffer) {
            gpuDevice.queue.writeBuffer(gpuLightBuffer, 0, lightPositionsData);
        }
        if (gpuDevice && gpuFeatureBuffer) {
            // All zeros: legacyLighting=0 means multi-light (Wave 2 sets legacyLighting=1 until ready)
            // featureUniforms is reused each frame (no per-frame allocation)
            gpuDevice.queue.writeBuffer(gpuFeatureBuffer, 0, featureUniforms);
        }

        // v7.0: Update GLSL DataTexture uniforms (Three.js path)
        // lightPositionsData / lightColorsData written by lights.js (Wave 2)
        if (gpuFractalQuad && gpuFractalQuad.material.uniforms.uLightPositions) {
            const lu = gpuFractalQuad.material.uniforms;
            if (lu.uLightPositions.value) {
                lu.uLightPositions.value.image.data.set(lightPositionsData);
                lu.uLightPositions.value.needsUpdate = true;
            }
            if (lu.uLightColors && lu.uLightColors.value) {
                lu.uLightColors.value.image.data.set(lightColorsData);
                lu.uLightColors.value.needsUpdate = true;
            }
        }

        // Morph auto-play
        if (morphAutoPlay && morphEnabled) {
            const step = dt / morphDuration;
            morphFactor += step * morphAutoDirection;
            if (morphFactor >= 1.0) { morphFactor = 1.0; morphAutoDirection = -1; }
            if (morphFactor <= 0.0) { morphFactor = 0.0; morphAutoDirection = 1; }
            if (u.uMorphFactor) u.uMorphFactor.value = morphFactor;
        }

        // v10.0: Feed current uniform state to HQ render module (no real-time streaming)
        if (hqRenderModule && _cachedPackUniforms) {
            const packed = _cachedPackUniforms(u, currentManifoldType);
            hqRenderModule.updateUniforms(currentManifoldType, packed, lightPositionsData, lightColorsData, featureUniforms);
            if (hqRenderModule.isCapturing()) {
                hqRenderModule.captureKeyframe(packed);
            }
        }

        // v7.0: Sync per-frame uniforms to compositor Layer 1 material
        if (compositorModule?.isEnabled?.() && compositorLayer1Material) {
            const src = u;
            const dst = compositorLayer1Material.uniforms;
            if (dst) {
                if (dst.uTime && src.uTime)             dst.uTime.value = src.uTime.value;
                if (dst.uResolution && src.uResolution) dst.uResolution.value.copy(src.uResolution.value);
                if (dst.uCameraPos && src.uCameraPos)   dst.uCameraPos.value.copy(src.uCameraPos.value);
                if (dst.uCameraTarget && src.uCameraTarget) dst.uCameraTarget.value.copy(src.uCameraTarget.value);
                if (dst.uFocalLength && src.uFocalLength) dst.uFocalLength.value = src.uFocalLength.value;
                if (dst.uShadowJitter && src.uShadowJitter) dst.uShadowJitter.value = src.uShadowJitter.value;
                if (dst.uColorOffset && src.uColorOffset) dst.uColorOffset.value = src.uColorOffset.value;
                if (dst.uPaletteA && src.uPaletteA) dst.uPaletteA.value.copy(src.uPaletteA.value);
                if (dst.uPaletteB && src.uPaletteB) dst.uPaletteB.value.copy(src.uPaletteB.value);
                if (dst.uPaletteC && src.uPaletteC) dst.uPaletteC.value.copy(src.uPaletteC.value);
                if (dst.uPaletteD && src.uPaletteD) dst.uPaletteD.value.copy(src.uPaletteD.value);
                if (dst.uProjectionMode && src.uProjectionMode) dst.uProjectionMode.value = src.uProjectionMode.value;
                if (dst.uEyeSeparation && src.uEyeSeparation) dst.uEyeSeparation.value = src.uEyeSeparation.value;
                if (dst.uDomeAngle && src.uDomeAngle) dst.uDomeAngle.value = src.uDomeAngle.value;
                if (dst.uLightPositions?.value && src.uLightPositions?.value) {
                    dst.uLightPositions.value.image.data.set(src.uLightPositions.value.image.data);
                    dst.uLightPositions.value.needsUpdate = true;
                }
                if (dst.uLightColors?.value && src.uLightColors?.value) {
                    dst.uLightColors.value.image.data.set(src.uLightColors.value.image.data);
                    dst.uLightColors.value.needsUpdate = true;
                }
                if (dst.uLegacyLighting !== undefined && src.uLegacyLighting !== undefined)
                    dst.uLegacyLighting.value = src.uLegacyLighting.value;
            }
        }
    }

    // Update background uniforms (all background types)
    if (backgroundType !== 'off' && backgroundMesh && backgroundMesh.material.uniforms) {
        const bu = backgroundMesh.material.uniforms;
        if (bu.uTime) bu.uTime.value = elapsed;
        if (bu.uResolution) bu.uResolution.value.set(container.clientWidth, container.clientHeight);
        if (bu.uColorOffset && colorsModule) bu.uColorOffset.value = colorsModule.getCycleOffset();
        if (bu.uCameraDir) camera.getWorldDirection(bu.uCameraDir.value);

        // Palette coefficients for plasma/echo
        if (bu.uPaletteA && colorsModule && colorsModule.getCurrentCoefficients) {
            const coeff = colorsModule.getCurrentCoefficients();
            bu.uPaletteA.value.set(coeff.a[0], coeff.a[1], coeff.a[2]);
            bu.uPaletteB.value.set(coeff.b[0], coeff.b[1], coeff.b[2]);
            bu.uPaletteC.value.set(coeff.c[0], coeff.c[1], coeff.c[2]);
            bu.uPaletteD.value.set(coeff.d[0], coeff.d[1], coeff.d[2]);
        }

        // Audio data for echo/warp backgrounds
        if ((backgroundType === 'echo' || backgroundType === 'warp') && bu.uAudioBass) {
            if (audioModule && audioModule.isActive && audioModule.isActive()) {
                const sens = audioModule.getSensitivity ? audioModule.getSensitivity() : 1.0;
                const bass = audioModule.getLegacyBass ? audioModule.getLegacyBass() : (audioModule.getBass ? audioModule.getBass() : 0);
                const mid = audioModule.getLegacyMid ? audioModule.getLegacyMid() : (audioModule.getMid ? audioModule.getMid() : 0);
                const treble = audioModule.getLegacyTreble ? audioModule.getLegacyTreble() : (audioModule.getTreble ? audioModule.getTreble() : 0);
                bu.uAudioBass.value = bass * sens;
                bu.uAudioMid.value = mid * sens;
                bu.uAudioTreble.value = treble * sens;
            } else {
                bu.uAudioBass.value = 0.0;
                bu.uAudioMid.value = 0.0;
                bu.uAudioTreble.value = 0.0;
            }
        }
    }

    // Update modules
    if (colorsModule && colorsModule.update) colorsModule.update(dt, elapsed);
    if (audioModule && audioModule.update) audioModule.update(dt);

    // Audio-reactive bindings: use reactivity module if available, else fallback to legacy
    if (reactivityModule && reactivityModule.isEnabled && reactivityModule.isEnabled()
        && reactivityModule.getBindings && reactivityModule.getBindings().length > 0) {
        // Reactivity engine handles all audio→visual bindings
        reactivityModule.update(dt);
    } else if (audioModule && audioModule.isReactive && audioModule.isReactive()
               && audioModule.isActive && audioModule.isActive()) {
        // Legacy fallback: hard-coded 3-band bindings
        const bass = audioModule.getLegacyBass ? audioModule.getLegacyBass() : audioModule.getBass();
        const mid = audioModule.getLegacyMid ? audioModule.getLegacyMid() : audioModule.getMid();
        const treble = audioModule.getLegacyTreble ? audioModule.getLegacyTreble() : audioModule.getTreble();
        const sens = audioModule.getSensitivity();

        if (postprocessingModule) {
            postprocessingModule.setBloomParams({ strength: 0.3 + bass * sens * 0.3 });
        }
        if (currentMesh) {
            currentMesh.scale.setScalar(1.0 + bass * sens * 0.1);
        }
        if (colorsModule) {
            colorsModule.setColorCycleSpeed(0.5 + mid * sens * 1.5);
        }
        if (controls) {
            customAutoRotateSpeed = 1.0 + mid * sens * 2.0;
        }
        if (postprocessingModule) {
            postprocessingModule.setChromaticAberration(0.001 + treble * sens * 0.02);
        }
    }
    // LFO slow oscillators (applied after reactivity)
    if (lfoModule && lfoModule.update) lfoModule.update(dt);

    // Journey mode (mood detection + scene management)
    if (journeyModule && journeyModule.update) journeyModule.update(dt);

    if (animationModule && animationModule.update) animationModule.update(dt);
    if (shadersModule && shadersModule.update) shadersModule.update(dt, elapsed);

    // Update recording timer
    if (recordingActive) {
        const indicator = document.getElementById('recording-indicator');
        if (indicator) {
            const secs = Math.floor((performance.now() - recordingStartTime) / 1000);
            const m = Math.floor(secs / 60);
            const s = secs % 60;
            indicator.textContent = `REC ${m}:${s.toString().padStart(2, '0')}`;
        }
    }

    // Update LOD levels based on camera distance
    if (currentLOD) currentLOD.update(camera);

    // v8.0: Remote GPU render path — remote frame feeds into post-processing chain
    if (remoteGPUActive && remoteFrameTexture && postprocessingModule) {
        // Remote texture replaces local fractal rendering.
        // Post-processing chain (9 passes) runs locally on the remote frame.
        postprocessingModule.enableCompositorInput(true);
        postprocessingModule.setCompositorTexture(remoteFrameTexture);
        postprocessingModule.render();
    }
    // v7.0: Compositor render path (multi-layer fractal blending, Wave 5)
    else if (compositorModule && compositorModule.isEnabled && compositorModule.isEnabled()) {
        const compositeTexture = compositorModule.render(camera);
        if (compositeTexture && postprocessingModule) {
            postprocessingModule.enableCompositorInput(true);
            postprocessingModule.setCompositorTexture(compositeTexture);
            postprocessingModule.render();
        }
    } else {
        // Standard single-fractal render path.
        if (postprocessingModule && postprocessingModule.enableCompositorInput) {
            postprocessingModule.enableCompositorInput(false);
        }
        if (postprocessingModule && postprocessingModule.isEnabled && postprocessingModule.isEnabled()) {
            postprocessingModule.render();
        } else {
            renderer.render(scene, camera);
        }
    }

    // FPS tracking — always active (feeds performance tier auto-detection)
    perfFrameCount++;
    const now = performance.now();
    const frameTime = now - perfFrameStart;
    if (now - perfLastTime >= 250) {
        perfFPS = perfFrameCount / ((now - perfLastTime) / 1000);
        perfFrameCount = 0;
        perfLastTime = now;

        // v7.0: Performance tier auto-detection (Task #16) — runs every 250ms window
        updatePerfTier();

        // Performance overlay display (only when visible)
        if (perfOverlayVisible) {
            const el = document.getElementById('perf-overlay');
            if (el) {
                const u = gpuFractalQuad?.material?.uniforms;
                const steps = u?.uQualitySteps?.value ?? '-';
                const eps = u?.uQualityEpsilon?.value;
                const epsStr = eps != null ? eps.toFixed(5) : '-';
                let text = `FPS: ${perfFPS.toFixed(0)}  Frame: ${frameTime.toFixed(1)} ms\nSteps: ${steps}  Epsilon: ${epsStr}`;
                // Audio analysis path indicator
                if (audioModule && audioModule.isGPUComputeActive && audioModule.isGPUComputeActive()) {
                    text += '\nAudio: GPU compute FFT';
                } else if (audioModule && audioModule.isWorkletActive && audioModule.isWorkletActive()) {
                    const lat = audioModule.getWorkletLatency();
                    const latStr = lat >= 0 ? (lat * 1000).toFixed(1) + ' ms' : 'n/a';
                    text += `\nAudio: worklet ${latStr}`;
                } else if (audioModule) {
                    text += '\nAudio: main thread';
                }
                // Temporal reprojection stats
                if (postprocessingModule && postprocessingModule.isTemporalEnabled && postprocessingModule.isTemporalEnabled()) {
                    const hit = postprocessingModule.getTemporalHitRate();
                    text += `\nTemporal: ${(hit * 100).toFixed(0)}% reuse`;
                }
                // Adaptive tile stats
                if (adaptiveTilesActive && adaptiveTilesModule) {
                    const s = adaptiveTilesModule.getTileStats();
                    const reduction = adaptiveTilesModule.getStepReduction();
                    if (s.total > 0) {
                        text += `\nTiles: ${s.near}n ${s.medium}m ${s.far}f ${s.background}bg  (${(reduction * 100).toFixed(0)}% saved)`;
                    } else {
                        text += '\nTiles: adaptive (awaiting stats)';
                    }
                }
                // GPU mode
                text += `\nGPU: ${gpuAvailable ? 'WebGPU + WebGL' : 'WebGL only'}`;
                // v7.0: Performance tier
                text += `\nTier: ${currentPerfTier.toUpperCase()}${perfTierLocked ? ' (locked)' : ''}`;
                // v7.0: Path tracing convergence
                if (pathTracingEnabled && gpuFractalActive) {
                    const convergence = Math.min(100, Math.floor((framesSinceMove / 30) * 100));
                    text += `\nPT: ${pathTracingEnabled ? 'active' : 'off'} ${convergence}%`;
                }
                // v8.0: Remote GPU badge
                if (remoteGPUActive && remoteGPUModule) {
                    const info = remoteGPUModule.getServerInfo?.() || {};
                    const rtt = remoteGPUModule.getLatency?.() ?? 0;
                    const gpuTime = remoteGPUModule.getLastGPUTimeUs?.() ?? 0;
                    text += `\n--- REMOTE GPU ---`;
                    text += `\n${info.gpu || 'Unknown GPU'}`;
                    text += `\nRTT: ${rtt.toFixed(1)} ms  Render: ${(gpuTime / 1000).toFixed(1)} ms`;
                }
                el.textContent = text;
                el.style.whiteSpace = 'pre';
            }
        }
    }
}

// v7.0: Performance tier update — called each 250ms window (Task #16)
function updatePerfTier() {
    if (perfTierLocked) return;
    if (perfFPS <= 0) return;

    if (perfFPS < 30) {
        perfUpgradeCount = 0;
        perfDowngradeCount++;
        if (perfDowngradeCount >= PERF_DOWNGRADE_THRESHOLD) {
            if (currentPerfTier === PERF_TIERS.HIGH) currentPerfTier = PERF_TIERS.MEDIUM;
            else if (currentPerfTier === PERF_TIERS.MEDIUM) currentPerfTier = PERF_TIERS.LOW;
            perfDowngradeCount = 0;
            applyPerfTier();
        }
    } else if (perfFPS > 50) {
        perfDowngradeCount = 0;
        perfUpgradeCount++;
        if (perfUpgradeCount >= PERF_UPGRADE_THRESHOLD) {
            if (currentPerfTier === PERF_TIERS.LOW) currentPerfTier = PERF_TIERS.MEDIUM;
            else if (currentPerfTier === PERF_TIERS.MEDIUM) currentPerfTier = PERF_TIERS.HIGH;
            perfUpgradeCount = 0;
            applyPerfTier();
        }
    } else {
        perfUpgradeCount = 0;
        perfDowngradeCount = 0;
    }
}

function applyPerfTier() {
    console.log(`engine.js: Performance tier → ${currentPerfTier}`);
    // Tier effects applied by modules checking getPerformanceTier()
}

// --- Performance Overlay ---
export function togglePerfOverlay() {
    perfOverlayVisible = !perfOverlayVisible;
    const el = document.getElementById('perf-overlay');
    if (el) el.style.display = perfOverlayVisible ? 'block' : 'none';
    // Note: FPS tracking runs unconditionally now (feeds perf tier auto-detection)
    // No need to reset counters on toggle — tier detection runs whether or not overlay is visible
}

// --- Effect Pass-through (for UI wiring) ---
export function enableDOF(on) {
    if (postprocessingModule) postprocessingModule.enableDOF(on);
}

export function setDOFParams(params) {
    if (postprocessingModule) postprocessingModule.setDOFParams(params);
}

export function enableBloom(on) {
    if (postprocessingModule) postprocessingModule.enableBloom(on);
}

export function setBloomParams(params) {
    if (postprocessingModule) postprocessingModule.setBloomParams(params);
}

export function enableChromatic(on) {
    if (postprocessingModule) postprocessingModule.enableChromatic(on);
}

export function setChromaticAberration(amount) {
    if (postprocessingModule) postprocessingModule.setChromaticAberration(amount);
}

export function enableGrain(on) {
    if (postprocessingModule) postprocessingModule.enableGrain(on);
}

export function setFilmGrain(intensity) {
    if (postprocessingModule) postprocessingModule.setFilmGrain(intensity);
}

export function enableTemporal(on) {
    if (postprocessingModule) postprocessingModule.enableTemporal(on);
}

export function setTemporalStrength(v) {
    if (postprocessingModule) postprocessingModule.setTemporalStrength(v);
}

// --- v5.0 Post-processing proxies ---
export function enableColorGrading(on) {
    if (postprocessingModule) postprocessingModule.enableColorGrading(on);
}
export function setColorGradingParams(params) {
    if (postprocessingModule) postprocessingModule.setColorGradingParams(params);
}
export function enableVignette(on) {
    if (postprocessingModule) postprocessingModule.enableVignette(on);
}
export function setVignetteParams(params) {
    if (postprocessingModule) postprocessingModule.setVignetteParams(params);
}
export function setToneMappingMode(mode) {
    if (postprocessingModule) postprocessingModule.setToneMappingMode(mode);
}
export function setToneMappingExposure(v) {
    if (postprocessingModule) postprocessingModule.setToneMappingExposure(v);
}

export function setFractalUniform(name, value) {
    if (gpuFractalActive && gpuFractalQuad && gpuFractalQuad.material.uniforms) {
        const u = gpuFractalQuad.material.uniforms;
        if (u[name]) u[name].value = value;
    }
}

export function setGPUFractalFocalLength(v) {
    gpuFractalFocalLength = v;
}

// --- Morph ---
export function enableMorph(on) { morphEnabled = on; }
export function setMorphFactor(v) {
    morphFactor = Math.max(0, Math.min(1, v));
    setFractalUniform('uMorphFactor', morphFactor);
}
export function setMorphAutoPlay(on) { morphAutoPlay = on; morphAutoDirection = 1; }
export function setMorphDuration(s) { morphDuration = Math.max(1, s); }
export function getMorphFactor() { return morphFactor; }
export function isMorphEnabled() { return morphEnabled; }

export function isTemporalEnabled() {
    return postprocessingModule?.isTemporalEnabled?.() ?? false;
}

export function getTemporalHitRate() {
    return postprocessingModule?.getTemporalHitRate?.() ?? 0;
}

// --- WebGPU Access ---
export function getRendererType() {
    return gpuAvailable ? 'WebGPU+WebGL' : 'WebGL';
}

// --- v7.0 Wave 0A: Light + Feature buffer accessors ---
// lights.js (Wave 2) calls these to write into the shared Float32Arrays.
// engine.js uploads the arrays to GPU each frame automatically.
export function getLightPositionsData() { return lightPositionsData; }
export function getLightColorsData() { return lightColorsData; }
export function getGPULightBuffer() { return gpuLightBuffer; }
export function getGPUFeatureBuffer() { return gpuFeatureBuffer; }

export function isWebGPUAvailable() {
    return gpuAvailable;
}

export function getGPUDevice() {
    return gpuDevice;
}

export function getGPUAdapter() {
    return gpuAdapter;
}

export function isAdaptiveTilesActive() {
    return adaptiveTilesActive && adaptiveTilesModule?.isInitialized?.();
}

export function getAdaptiveTileStats() {
    return adaptiveTilesModule?.getTileStats?.() ?? null;
}

export function getAdaptiveStepReduction() {
    return adaptiveTilesModule?.getStepReduction?.() ?? 0;
}

// --- Background Management ---
export function setBackground(type) {
    // Dispose old background mesh
    if (backgroundMesh) {
        scene.remove(backgroundMesh);
        backgroundMesh.geometry.dispose();
        backgroundMesh.material.dispose();
        backgroundMesh = null;
    }

    backgroundType = type || 'off';

    // Tell the fractal shader whether a background is active (controls mirror vs transparent)
    if (gpuFractalActive && gpuFractalQuad && gpuFractalQuad.material.uniforms.uBgActive) {
        gpuFractalQuad.material.uniforms.uBgActive.value = backgroundType === 'off' ? 0.0 : 1.0;
    }

    if (backgroundType === 'off') {
        scene.background = new THREE.Color(0x1a1a2e);
        return;
    }

    // Create new background via shaders dispatcher
    if (shadersModule && shadersModule.createBackground) {
        backgroundMesh = shadersModule.createBackground(backgroundType);
        if (backgroundMesh) {
            scene.add(backgroundMesh);
            scene.background = null;  // let shader background show through
        } else {
            // Fallback if type unknown
            scene.background = new THREE.Color(0x1a1a2e);
            backgroundType = 'off';
        }
    }
}

export function getBackgroundType() { return backgroundType; }

// Backward-compat wrapper for old code paths
export function enableNebula(on) {
    setBackground(on ? 'nebula' : 'off');
}

// --- Getters ---
export function getScene() { return scene; }
export function getCamera() { return camera; }
export function getRenderer() { return renderer; }
export function getControls() { return controls; }
export function getContainer() { return container; }
export function getCurrentManifoldType() { return currentManifoldType; }
export function getDisplayNames() { return DISPLAY_NAMES; }
export function getGPUFractals() { return GPU_FRACTALS; }
export function getCurrentParams() { return currentParams; }
export function setCurrentParams(p) { currentParams = p; }
export function getReactivityModule() { return reactivityModule; }
export function getLiveModule() { return liveModule; }
export function getAudioModule() { return audioModule; }
export function getLFOModule() { return lfoModule; }
export function getJourneyModule() { return journeyModule; }
export function setFlySpeed(v) { flySpeed = v; }
export function getFlySpeed() { return flySpeed; }

// --- v7.0 Wave 5: Compositor accessors ---

/**
 * Returns the compositor module reference, or null if not registered.
 * Used by UI code to call compositor-specific APIs (blend mode, opacity, etc.)
 * without importing compositor.js directly.
 */
export function getCompositorModule() { return compositorModule; }

/**
 * Returns true when the compositor is registered and currently enabled.
 * Checked by UI to show/hide compositor controls.
 */
export function isCompositorEnabled() { return compositorModule?.isEnabled?.() ?? false; }

/**
 * Register the Layer 1 material so per-frame uniforms can be synced.
 * Called by UI code when the Layer 1 fractal type changes.
 */
export function setCompositorLayer1Material(mat) {
    compositorLayer1Material = mat;
}

// --- v7.0 Wave 3: Projection module accessors (Task #10) ---

/**
 * Set the active projection mode (0=Perspective, 1=Equirectangular, 2=Fisheye, 3=StereoL, 4=StereoR).
 * Proxies to projectionModule if registered.
 */
export function setProjectionMode(mode) {
    if (projectionModule && projectionModule.setMode) projectionModule.setMode(mode);
}

/**
 * Set stereo eye separation in meters (affects modes 3 and 4).
 */
export function setEyeSeparation(v) {
    if (projectionModule && projectionModule.setEyeSeparation) projectionModule.setEyeSeparation(v);
}

/**
 * Set fisheye dome angle in radians (affects mode 2).
 */
export function setDomeAngle(v) {
    if (projectionModule && projectionModule.setDomeAngle) projectionModule.setDomeAngle(v);
}

/**
 * Returns the projection module reference for direct API access.
 */
export function getProjectionModule() { return projectionModule; }

// --- v7.0 Wave 4: Path tracing accessors (Task #12) ---

/**
 * Enable or disable stochastic path tracing auto-switch.
 * When enabled: PT mode activates after 30 frames of camera stillness.
 * When camera moves: reverts to standard temporal accumulation.
 */
export function enablePathTracing(on) {
    pathTracingEnabled = !!on;
    if (!on && postprocessingModule && postprocessingModule.setPathTraceMode) {
        // Disable PT mode immediately when toggled off
        postprocessingModule.setPathTraceMode(0);
    }
}

export function isPathTracingActive() { return pathTracingEnabled; }

/**
 * Returns the convergence ratio (0-1) based on frames since last camera move.
 * Use this to drive the PT convergence progress bar in the UI.
 */
export function getPTConvergenceRatio() {
    if (!pathTracingEnabled || !gpuFractalActive) return 0;
    return Math.min(1, framesSinceMove / 30);
}

// --- v7.0 Cross-cutting: Performance tier (Task #16) ---

/**
 * Returns the current performance tier string: 'low', 'medium', or 'high'.
 */
export function getPerformanceTier() { return currentPerfTier; }

/**
 * Lock the performance tier to a specific value, bypassing auto-detection.
 * Pass null to unlock and resume auto-detection.
 */
export function setPerformanceTierLock(tier) {
    if (tier === null) {
        perfTierLocked = false;
        return;
    }
    perfTierLocked = true;
    currentPerfTier = tier;
    applyPerfTier();
}

// --- v8.0: Remote GPU Rendering ---

let remoteGPUActive = false;        // true when connected and receiving frames
let remoteFrameTexture = null;      // Three.js texture from last remote frame
let remoteFrameStale = false;       // flag for stale frame detection

/**
 * Inject a decoded texture from the remote GPU into the local render path.
 * Called by the remote-gpu module's onFrame callback.
 */
function injectRemoteTexture(texture) {
    remoteFrameTexture = texture;
    remoteGPUActive = true;
    remoteFrameStale = false;
}

/**
 * Handle remote GPU disconnect — instant fallback to local rendering.
 */
function onRemoteGPUDisconnect() {
    remoteGPUActive = false;
    remoteFrameTexture = null;
    console.log('engine.js: remote GPU disconnected, reverting to local rendering');
}

/**
 * Send current frame uniforms to the remote GPU.
 * Called from animate() when remote GPU is connected.
 */
function sendRemoteFrame() {
    if (!remoteGPUModule || !remoteGPUModule.isConnected()) return;
    if (!gpuFractalActive || !gpuFractalQuad) return;
    if (!_cachedPackUniforms) return;

    const u = gpuFractalQuad.material.uniforms;
    const primaryBuf = _cachedPackUniforms(u, currentManifoldType);
    const flags = (pathTracingEnabled && framesSinceMove >= 30) ? 0x01 : 0;

    remoteGPUModule.sendFrame(
        currentManifoldType,
        primaryBuf,
        lightPositionsData,
        featureUniforms,
        container.clientWidth,
        container.clientHeight,
        flags
    );
}

// Cache reference to packUniforms — lazy-loaded from fractals-wgsl.js
let _cachedPackUniforms = null;
function _loadPackUniforms() {
    import('/static/js/fractals-wgsl.js').then(m => {
        _cachedPackUniforms = m.packUniforms;
        if (!_cachedPackUniforms) {
            console.error('engine: packUniforms export missing from fractals-wgsl.js');
        } else {
            console.log('engine: packUniforms loaded OK');
        }
    }).catch(e => {
        console.error('engine: fractals-wgsl.js import failed, retrying in 2s:', e.message);
        setTimeout(_loadPackUniforms, 2000);
    });
}
_loadPackUniforms();

export function getRemoteGPUModule() { return remoteGPUModule; }
export function isRemoteGPUActive() { return remoteGPUActive; }
export function getFramesSinceMove() { return framesSinceMove; }
export function getHQRenderModule() { return hqRenderModule; }
