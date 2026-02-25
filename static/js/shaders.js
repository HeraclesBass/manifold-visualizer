/**
 * shaders.js — GLSL utility library and shader material factory.
 * Provides reusable GLSL snippets (noise, SDF ops, rotation matrices, palettes)
 * and a factory for creating Three.js ShaderMaterials with standard uniforms.
 */
import * as THREE from 'three';

// ---------------------------------------------------------------------------
// GLSL Utility Functions
// ---------------------------------------------------------------------------

/**
 * Reusable GLSL function library. Concatenate into fragment shaders as needed.
 * Includes: rotation matrices, 3D simplex noise, SDF operations.
 */
export const GLSL_UTILS = /* glsl */ `
//
// Rotation matrices
//
mat3 rotateX(float a) {
    float s = sin(a), c = cos(a);
    return mat3(1.0, 0.0, 0.0,
                0.0,   c,  -s,
                0.0,   s,   c);
}

mat3 rotateY(float a) {
    float s = sin(a), c = cos(a);
    return mat3(  c, 0.0,   s,
                0.0, 1.0, 0.0,
                 -s, 0.0,   c);
}

mat3 rotateZ(float a) {
    float s = sin(a), c = cos(a);
    return mat3(  c,  -s, 0.0,
                  s,   c, 0.0,
                0.0, 0.0, 1.0);
}

//
// 3D Simplex Noise  (Ashima Arts — compact version)
//
vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x * 34.0) + 1.0) * x); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

float snoise(vec3 v) {
    const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
    const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);

    vec3 i  = floor(v + dot(v, C.yyy));
    vec3 x0 = v - i + dot(i, C.xxx);

    vec3 g  = step(x0.yzx, x0.xyz);
    vec3 l  = 1.0 - g;
    vec3 i1 = min(g.xyz, l.zxy);
    vec3 i2 = max(g.xyz, l.zxy);

    vec3 x1 = x0 - i1 + C.xxx;
    vec3 x2 = x0 - i2 + C.yyy;
    vec3 x3 = x0 - D.yyy;

    i = mod289(i);
    vec4 p = permute(permute(permute(
             i.z + vec4(0.0, i1.z, i2.z, 1.0))
           + i.y + vec4(0.0, i1.y, i2.y, 1.0))
           + i.x + vec4(0.0, i1.x, i2.x, 1.0));

    float n_ = 0.142857142857;
    vec3 ns = n_ * D.wyz - D.xzx;

    vec4 j = p - 49.0 * floor(p * ns.z * ns.z);

    vec4 x_ = floor(j * ns.z);
    vec4 y_ = floor(j - 7.0 * x_);

    vec4 x = x_ * ns.x + ns.yyyy;
    vec4 y = y_ * ns.x + ns.yyyy;
    vec4 h = 1.0 - abs(x) - abs(y);

    vec4 b0 = vec4(x.xy, y.xy);
    vec4 b1 = vec4(x.zw, y.zw);

    vec4 s0 = floor(b0) * 2.0 + 1.0;
    vec4 s1 = floor(b1) * 2.0 + 1.0;
    vec4 sh = -step(h, vec4(0.0));

    vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

    vec3 p0 = vec3(a0.xy, h.x);
    vec3 p1 = vec3(a0.zw, h.y);
    vec3 p2 = vec3(a1.xy, h.z);
    vec3 p3 = vec3(a1.zw, h.w);

    vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
    p0 *= norm.x;
    p1 *= norm.y;
    p2 *= norm.z;
    p3 *= norm.w;

    vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
    m = m * m;
    return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

//
// SDF Operations
//
float opUnion(float d1, float d2) {
    return min(d1, d2);
}

float opIntersection(float d1, float d2) {
    return max(d1, d2);
}

float opSubtraction(float d1, float d2) {
    return max(-d1, d2);
}

float opSmoothUnion(float d1, float d2, float k) {
    float h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}
`;

// ---------------------------------------------------------------------------
// Cosine Palette
// ---------------------------------------------------------------------------

/**
 * IQ-style cosine palette: vec3 palette(float t, vec3 a, vec3 b, vec3 c, vec3 d)
 * a = bias, b = amplitude, c = frequency, d = phase
 * See: https://iquilezles.org/articles/palettes/
 */
export const GLSL_PALETTE = /* glsl */ `
vec3 palette(float t, vec3 a, vec3 b, vec3 c, vec3 d) {
    return a + b * cos(6.28318530718 * (c * t + d));
}
`;

// ---------------------------------------------------------------------------
// Fullscreen Quad Vertex Shader
// ---------------------------------------------------------------------------

/**
 * Vertex shader for fullscreen-quad raymarching.
 * The quad is a PlaneGeometry(2,2) positioned at the origin.
 * Outputs vUv (0..1) and vRayDir (world-space ray direction from camera).
 *
 * Uniforms expected:
 *   uResolution (vec2) — viewport width/height
 *   uCameraPos  (vec3) — camera world position
 *   uCameraTarget (vec3) — look-at target
 */
export const FULLSCREEN_VERTEX = /* glsl */ `
uniform vec2 uResolution;
uniform vec3 uCameraPos;
uniform vec3 uCameraTarget;
uniform float uFocalLength;

varying vec2 vUv;
varying vec3 vRayDir;

void main() {
    vUv = uv;

    // Clip-space position for fullscreen quad
    gl_Position = vec4(position.xy, 0.0, 1.0);

    // Compute ray direction using focal length for zoom
    vec2 screenPos = position.xy; // -1..1
    float aspect = uResolution.x / uResolution.y;

    // Camera basis vectors
    vec3 forward = normalize(uCameraTarget - uCameraPos);
    vec3 worldUp = vec3(0.0, 1.0, 0.0);
    vec3 right   = normalize(cross(forward, worldUp));
    vec3 up      = cross(right, forward);

    vRayDir = normalize(forward * uFocalLength + right * screenPos.x * aspect * 0.5 + up * screenPos.y * 0.5);
}
`;

// ---------------------------------------------------------------------------
// Shader Material Factory
// ---------------------------------------------------------------------------

/**
 * Create a THREE.ShaderMaterial with standard raymarching uniforms.
 *
 * Standard uniforms always included:
 *   uTime        (float)  — elapsed time in seconds
 *   uResolution  (vec2)   — viewport size in pixels
 *   uCameraPos   (vec3)   — camera world position
 *   uCameraTarget(vec3)   — orbit-controls target
 *
 * @param {string} vertexShader   — GLSL vertex source
 * @param {string} fragmentShader — GLSL fragment source
 * @param {Object} customUniforms — additional uniforms (Three.js uniform format)
 * @returns {THREE.ShaderMaterial}
 */
export function createShaderMaterial(vertexShader, fragmentShader, customUniforms = {}) {
    const uniforms = {
        uTime:         { value: 0.0 },
        uResolution:   { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
        uCameraPos:    { value: new THREE.Vector3(3.0, 2.0, 4.0) },
        uCameraTarget: { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uFocalLength:  { value: 1.5 },
        ...customUniforms,
    };

    return new THREE.ShaderMaterial({
        vertexShader,
        fragmentShader,
        uniforms,
        depthWrite: false,
        depthTest: false,
        toneMapped: false,
        side: THREE.DoubleSide,
    });
}

// ---------------------------------------------------------------------------
// Background Vertex Shader (shared by all backgrounds)
// ---------------------------------------------------------------------------

const BG_VERTEX = /* glsl */ `
varying vec2 vUv;
void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.999, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Void Background — near-black vertical gradient
// ---------------------------------------------------------------------------

export function createVoidBackground() {
    const fragment = /* glsl */ `
precision highp float;
uniform float uTime;
uniform vec2  uResolution;
varying vec2 vUv;

${GLSL_UTILS}

void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float aspect = uResolution.x / uResolution.y;
    vec2 st = vec2((uv.x - 0.5) * aspect, uv.y - 0.5);

    // Near-black vertical gradient
    vec3 col = mix(vec3(0.005, 0.005, 0.015), vec3(0.02, 0.02, 0.05), uv.y);

    // Extremely faint, slow-moving dark clouds
    float n = snoise(vec3(st * 1.5, uTime * 0.003)) * 0.5 + 0.5;
    col += vec3(0.01, 0.01, 0.025) * n * 0.4;

    // Sparse dim stars
    float stars = pow(max(snoise(vec3(st * 250.0, 0.0)), 0.0), 25.0);
    col += stars * vec3(0.3, 0.35, 0.4) * 0.5;

    // Deep vignette
    float vig = 1.0 - 0.5 * length(uv - 0.5);
    col *= vig;

    gl_FragColor = vec4(col, 1.0);
}
`;
    const uniforms = {
        uTime:       { value: 0.0 },
        uResolution: { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
    };
    const material = new THREE.ShaderMaterial({
        vertexShader: BG_VERTEX,
        fragmentShader: fragment,
        uniforms,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
    mesh.renderOrder = -1000;
    mesh.frustumCulled = false;
    return mesh;
}

// ---------------------------------------------------------------------------
// Starfield Background — multi-layer star parallax + milky way band
// ---------------------------------------------------------------------------

export function createStarfieldBackground() {
    const fragment = /* glsl */ `
precision highp float;
uniform float uTime;
uniform vec2  uResolution;
uniform vec3  uCameraDir;
uniform float uColorOffset;
varying vec2 vUv;

${GLSL_UTILS}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float starLayer(vec2 uv, float scale, float parallax) {
    vec2 shifted = uv + uCameraDir.xz * parallax;
    vec2 gv = fract(shifted * scale) - 0.5;
    vec2 id = floor(shifted * scale);
    float d = 1.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec2 offs = vec2(float(x), float(y));
            float h = hash21(id + offs);
            vec2 starPos = offs - 0.5 + vec2(fract(h * 100.0), fract(h * 1000.0));
            float size = fract(h * 10.0);
            float star = length(gv - starPos);
            d = min(d, star / (0.008 + size * 0.025));
        }
    }
    return smoothstep(1.0, 0.0, d);
}

void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float aspect = uResolution.x / uResolution.y;
    vec2 st = vec2((uv.x - 0.5) * aspect, uv.y - 0.5);

    vec3 col = vec3(0.006, 0.006, 0.018);

    // Multi-octave milky way band — richer structure
    vec2 mwShift = uCameraDir.xz * 0.015;
    float mwY = st.y + st.x * 0.3;
    float band = exp(-mwY * mwY * 12.0);
    float mw1 = snoise(vec3((st + mwShift) * 2.0, uTime * 0.002)) * 0.5 + 0.5;
    float mw2 = snoise(vec3((st + mwShift) * 5.0, uTime * 0.003 + 10.0)) * 0.5 + 0.5;
    float mw3 = snoise(vec3((st + mwShift) * 12.0, uTime * 0.001 + 20.0)) * 0.5 + 0.5;
    float mwDensity = mw1 * 0.5 + mw2 * 0.3 + mw3 * 0.2;
    col += vec3(0.06, 0.04, 0.09) * mwDensity * band;
    // Dark lanes in the milky way
    float darkLane = smoothstep(0.45, 0.55, mw2) * band * 0.5;
    col -= vec3(0.02, 0.015, 0.025) * darkLane;
    col = max(col, vec3(0.0));

    // Four star layers at different depths
    float s1 = starLayer(st, 400.0, 0.005);  // ultra-far, tiny
    float s2 = starLayer(st, 200.0, 0.015);  // far
    float s3 = starLayer(st, 100.0, 0.03);   // mid
    float s4 = starLayer(st, 50.0, 0.06);    // near, big

    // Twinkle on near layers
    vec2 tid3 = floor(st * 100.0);
    float tw3 = 0.7 + 0.3 * sin(hash21(tid3) * 6.28 + uTime * 2.5);
    vec2 tid4 = floor(st * 50.0);
    float tw4 = 0.6 + 0.4 * sin(hash21(tid4) * 6.28 + uTime * 1.8);
    s3 *= tw3;
    s4 *= tw4;

    // Color temperature per star (hash-driven: blue-white to warm yellow-orange)
    vec2 cid3 = floor(st * 100.0);
    float ctemp3 = hash21(cid3 + 77.0);
    vec3 scolor3 = mix(vec3(0.6, 0.7, 1.0), vec3(1.0, 0.85, 0.6), ctemp3);
    vec2 cid4 = floor(st * 50.0);
    float ctemp4 = hash21(cid4 + 77.0);
    vec3 scolor4 = mix(vec3(0.7, 0.8, 1.0), vec3(1.0, 0.75, 0.5), ctemp4);

    col += s1 * vec3(0.4, 0.45, 0.6) * 0.3;
    col += s2 * vec3(0.6, 0.65, 0.8) * 0.5;
    col += s3 * scolor3 * 0.7;
    col += s4 * scolor4 * 0.9;

    // Soft glow around brightest near stars
    float glow4 = starLayer(st, 50.0, 0.06);
    col += scolor4 * glow4 * glow4 * 0.15 * tw4;

    float vig = 1.0 - 0.2 * length(uv - 0.5);
    col *= vig;

    gl_FragColor = vec4(col, 1.0);
}
`;
    const uniforms = {
        uTime:        { value: 0.0 },
        uResolution:  { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
        uCameraDir:   { value: new THREE.Vector3(0, 0, -1) },
        uColorOffset: { value: 0.0 },
    };
    const material = new THREE.ShaderMaterial({
        vertexShader: BG_VERTEX,
        fragmentShader: fragment,
        uniforms,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
    mesh.renderOrder = -1000;
    mesh.frustumCulled = false;
    return mesh;
}

// ---------------------------------------------------------------------------
// Plasma Background — aurora ribbons, palette-driven
// ---------------------------------------------------------------------------

export function createPlasmaBackground() {
    const fragment = /* glsl */ `
precision highp float;
uniform float uTime;
uniform vec2  uResolution;
uniform vec3  uCameraDir;
uniform float uColorOffset;
uniform vec3  uPaletteA;
uniform vec3  uPaletteB;
uniform vec3  uPaletteC;
uniform vec3  uPaletteD;
varying vec2 vUv;

${GLSL_UTILS}
${GLSL_PALETTE}

void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float aspect = uResolution.x / uResolution.y;
    vec2 st = vec2((uv.x - 0.5) * aspect, uv.y - 0.5);
    vec2 camShift = uCameraDir.xz * 0.04 + uCameraDir.xy * 0.03;

    // Base: dim star underlay
    vec3 col = vec3(0.01, 0.01, 0.025);
    float stars = pow(max(snoise(vec3((st + camShift * 0.3) * 180.0, 0.0)), 0.0), 18.0);
    col += stars * vec3(0.4, 0.45, 0.5);

    // Three aurora ribbons at different angles/speeds
    float t = uTime * 0.03;
    for (int i = 0; i < 3; i++) {
        float fi = float(i);
        float angle = fi * 0.8 + 0.3;
        float speed = (1.0 + fi * 0.4) * t;

        // Rotated + shifted coords
        vec2 p = st + camShift;
        float cs = cos(angle), sn = sin(angle);
        vec2 rp = vec2(p.x * cs - p.y * sn, p.x * sn + p.y * cs);

        // Directional noise ribbon
        float n = snoise(vec3(rp.x * 2.0 + speed, rp.y * 4.0 + fi * 10.0, speed * 0.3));
        float ribbon = exp(-pow((rp.y + n * 0.3) * 5.0, 2.0));

        // Color from user palette
        float pt = n * 0.5 + 0.5 + uColorOffset + fi * 0.33;
        vec3 ribbonColor = palette(pt, uPaletteA, uPaletteB, uPaletteC, uPaletteD);

        col += ribbonColor * ribbon * (0.15 - fi * 0.03);
    }

    // Vignette
    float vig = 1.0 - 0.3 * length(uv - 0.5);
    col *= vig;

    gl_FragColor = vec4(col, 1.0);
}
`;
    const uniforms = {
        uTime:        { value: 0.0 },
        uResolution:  { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
        uCameraDir:   { value: new THREE.Vector3(0, 0, -1) },
        uColorOffset: { value: 0.0 },
        uPaletteA:    { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:    { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:    { value: new THREE.Vector3(1.0, 1.0, 1.0) },
        uPaletteD:    { value: new THREE.Vector3(0.0, 0.33, 0.67) },
    };
    const material = new THREE.ShaderMaterial({
        vertexShader: BG_VERTEX,
        fragmentShader: fragment,
        uniforms,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
    mesh.renderOrder = -1000;
    mesh.frustumCulled = false;
    return mesh;
}

// ---------------------------------------------------------------------------
// Echo Background — radial glow + audio pulse rings + turbulence
// ---------------------------------------------------------------------------

export function createEchoBackground() {
    const fragment = /* glsl */ `
precision highp float;
uniform float uTime;
uniform vec2  uResolution;
uniform vec3  uCameraDir;
uniform float uColorOffset;
uniform vec3  uPaletteA;
uniform vec3  uPaletteB;
uniform vec3  uPaletteC;
uniform vec3  uPaletteD;
uniform float uAudioBass;
uniform float uAudioMid;
uniform float uAudioTreble;
varying vec2 vUv;

${GLSL_UTILS}
${GLSL_PALETTE}

float fbm(vec3 p) {
    float f = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; i++) {
        f += amp * snoise(p);
        p *= 2.01;
        amp *= 0.5;
    }
    return f;
}

void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float aspect = uResolution.x / uResolution.y;
    vec2 center = vec2(0.5 * aspect, 0.5);
    vec2 st = vec2(uv.x * aspect, uv.y);
    float dist = length(st - center);

    // Base: near-black with soft radial glow
    vec3 col = vec3(0.01, 0.01, 0.025);
    float glow = exp(-dist * dist * 6.0);
    vec3 glowColor = palette(uColorOffset, uPaletteA, uPaletteB, uPaletteC, uPaletteD);
    col += glowColor * glow * 0.15;

    // FBM turbulence displaced by audio
    float audioEnergy = uAudioBass * 0.5 + uAudioMid * 0.3 + uAudioTreble * 0.2;
    vec3 fbmCoord = vec3(st * 3.0, uTime * 0.02 + audioEnergy * 0.5);
    float turb = fbm(fbmCoord);
    vec3 turbColor = palette(turb + uColorOffset + 0.5, uPaletteA, uPaletteB, uPaletteC, uPaletteD);
    col += turbColor * abs(turb) * 0.08;

    // Pulse ring 1: bass-driven
    float ring1 = abs(dist - 0.15 - uAudioBass * 0.12);
    ring1 = smoothstep(0.02, 0.0, ring1);
    vec3 ring1Color = palette(uColorOffset + 0.2, uPaletteA, uPaletteB, uPaletteC, uPaletteD);
    col += ring1Color * ring1 * (0.15 + uAudioBass * 0.2);

    // Pulse ring 2: treble-driven
    float ring2 = abs(dist - 0.3 - uAudioTreble * 0.1);
    ring2 = smoothstep(0.015, 0.0, ring2);
    vec3 ring2Color = palette(uColorOffset + 0.6, uPaletteA, uPaletteB, uPaletteC, uPaletteD);
    col += ring2Color * ring2 * (0.1 + uAudioTreble * 0.15);

    // Vignette
    float vig = 1.0 - 0.3 * length(uv - 0.5);
    col *= vig;

    gl_FragColor = vec4(col, 1.0);
}
`;
    const uniforms = {
        uTime:        { value: 0.0 },
        uResolution:  { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
        uCameraDir:   { value: new THREE.Vector3(0, 0, -1) },
        uColorOffset: { value: 0.0 },
        uPaletteA:    { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:    { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:    { value: new THREE.Vector3(1.0, 1.0, 1.0) },
        uPaletteD:    { value: new THREE.Vector3(0.0, 0.33, 0.67) },
        uAudioBass:   { value: 0.0 },
        uAudioMid:    { value: 0.0 },
        uAudioTreble: { value: 0.0 },
    };
    const material = new THREE.ShaderMaterial({
        vertexShader: BG_VERTEX,
        fragmentShader: fragment,
        uniforms,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
    mesh.renderOrder = -1000;
    mesh.frustumCulled = false;
    return mesh;
}

// ---------------------------------------------------------------------------
// Deep Background — galaxies, cosmic dust, distant nebulae
// ---------------------------------------------------------------------------

export function createDeepBackground() {
    const fragment = /* glsl */ `
precision highp float;
uniform float uTime;
uniform vec2  uResolution;
uniform vec3  uCameraDir;
uniform float uColorOffset;
varying vec2 vUv;

${GLSL_UTILS}
${GLSL_PALETTE}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float fbm(vec3 p) {
    float f = 0.0, amp = 0.5;
    for (int i = 0; i < 5; i++) {
        f += amp * snoise(p);
        p *= 2.01;
        amp *= 0.5;
    }
    return f;
}

// Spiral galaxy shape
float galaxy(vec2 p, float arms, float twist) {
    float r = length(p);
    float a = atan(p.y, p.x);
    float spiral = sin(a * arms - r * twist + 1.5);
    float density = exp(-r * 3.0) * smoothstep(-0.2, 0.8, spiral);
    return density * smoothstep(1.2, 0.0, r);
}

void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float aspect = uResolution.x / uResolution.y;
    vec2 st = vec2((uv.x - 0.5) * aspect, uv.y - 0.5);
    vec2 camShift = uCameraDir.xz * 0.02;

    vec3 col = vec3(0.004, 0.004, 0.012);

    // Cosmic dust — subtle large-scale color variation
    float dust1 = fbm(vec3((st + camShift) * 1.5, uTime * 0.002));
    float dust2 = fbm(vec3((st + camShift) * 2.5 + 30.0, uTime * 0.003));
    col += vec3(0.03, 0.015, 0.04) * smoothstep(-0.2, 0.5, dust1) * 0.5;
    col += vec3(0.01, 0.02, 0.04) * smoothstep(-0.1, 0.6, dust2) * 0.4;

    // Main galaxy (off-center, tilted)
    vec2 gp = (st + camShift) * 2.5 - vec2(0.2, 0.1);
    float cs = cos(0.4), sn = sin(0.4);
    gp = vec2(gp.x * cs - gp.y * sn, gp.x * sn + gp.y * cs);
    gp.y *= 2.0;  // foreshorten for tilt
    float g = galaxy(gp, 3.0, 8.0);
    float gNoise = snoise(vec3(gp * 8.0, uTime * 0.005)) * 0.3 + 0.7;
    vec3 galaxyColor = palette(length(gp) * 2.0 + uColorOffset,
        vec3(0.15, 0.1, 0.2), vec3(0.3, 0.2, 0.4), vec3(0.8, 0.8, 0.8), vec3(0.2, 0.4, 0.7));
    col += galaxyColor * g * gNoise * 0.4;
    // Bright core
    float core = exp(-length(gp) * length(gp) * 20.0);
    col += vec3(0.4, 0.35, 0.5) * core * 0.3;

    // Small distant galaxy
    vec2 gp2 = (st + camShift) * 4.0 + vec2(0.8, -0.5);
    float g2 = galaxy(gp2, 2.0, 5.0);
    col += vec3(0.15, 0.12, 0.2) * g2 * 0.2;

    // Sparse stars
    float stars = pow(max(snoise(vec3(st * 200.0, 0.0)), 0.0), 22.0);
    float stars2 = pow(max(snoise(vec3(st * 350.0, 5.0)), 0.0), 25.0);
    col += stars * vec3(0.6, 0.65, 0.8) * 0.5;
    col += stars2 * vec3(0.4, 0.45, 0.55) * 0.3;

    float vig = 1.0 - 0.3 * length(uv - 0.5);
    col *= vig;

    gl_FragColor = vec4(col, 1.0);
}
`;
    const uniforms = {
        uTime:        { value: 0.0 },
        uResolution:  { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
        uCameraDir:   { value: new THREE.Vector3(0, 0, -1) },
        uColorOffset: { value: 0.0 },
    };
    const material = new THREE.ShaderMaterial({
        vertexShader: BG_VERTEX,
        fragmentShader: fragment,
        uniforms,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
    mesh.renderOrder = -1000;
    mesh.frustumCulled = false;
    return mesh;
}

// ---------------------------------------------------------------------------
// Grid Background — synthwave perspective grid
// ---------------------------------------------------------------------------

export function createGridBackground() {
    const fragment = /* glsl */ `
precision highp float;
uniform float uTime;
uniform vec2  uResolution;
uniform vec3  uCameraDir;
uniform float uColorOffset;
uniform vec3  uPaletteA;
uniform vec3  uPaletteB;
uniform vec3  uPaletteC;
uniform vec3  uPaletteD;
varying vec2 vUv;

${GLSL_UTILS}
${GLSL_PALETTE}

void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float aspect = uResolution.x / uResolution.y;
    vec2 st = vec2((uv.x - 0.5) * aspect, uv.y - 0.5);

    vec3 col = vec3(0.005, 0.005, 0.02);

    // Perspective-projected grid on a ground plane
    float horizon = 0.0;
    float gridY = st.y - horizon;

    if (gridY < -0.01) {
        // Below horizon — ground plane grid
        float depth = -0.15 / gridY;  // perspective projection
        float gridX = st.x * depth + uCameraDir.x * 0.5;
        float scrollZ = depth + uTime * 0.3;

        // Grid lines with depth fade
        float lineX = smoothstep(0.04, 0.0, abs(fract(gridX * 0.8) - 0.5));
        float lineZ = smoothstep(0.04, 0.0, abs(fract(scrollZ * 0.5) - 0.5));
        float grid = max(lineX, lineZ);

        // Depth fog
        float fog = exp(-depth * 0.15);
        grid *= fog;

        // Color from palette
        vec3 gridColor = palette(depth * 0.1 + uColorOffset,
            uPaletteA, uPaletteB, uPaletteC, uPaletteD);
        col += gridColor * grid * 0.4;

        // Glow along grid lines
        col += gridColor * grid * grid * 0.15;
    }

    // Horizon glow line
    float horizonGlow = exp(-abs(gridY) * 40.0);
    vec3 hColor = palette(uColorOffset + 0.3, uPaletteA, uPaletteB, uPaletteC, uPaletteD);
    col += hColor * horizonGlow * 0.3;

    // Sun/moon glow above horizon
    float sunDist = length(st - vec2(0.0, 0.15));
    float sun = exp(-sunDist * sunDist * 30.0);
    vec3 sunColor = palette(uColorOffset, uPaletteA, uPaletteB, uPaletteC, uPaletteD);
    col += sunColor * sun * 0.25;

    // Vertical scanlines (subtle CRT feel)
    float scanline = 0.95 + 0.05 * sin(gl_FragCoord.y * 2.0);
    col *= scanline;

    // Sparse stars above horizon
    if (gridY > 0.0) {
        float stars = pow(max(snoise(vec3(st * 200.0, 0.0)), 0.0), 22.0);
        col += stars * vec3(0.5, 0.5, 0.6) * 0.4;
    }

    float vig = 1.0 - 0.25 * length(uv - 0.5);
    col *= vig;

    gl_FragColor = vec4(col, 1.0);
}
`;
    const uniforms = {
        uTime:        { value: 0.0 },
        uResolution:  { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
        uCameraDir:   { value: new THREE.Vector3(0, 0, -1) },
        uColorOffset: { value: 0.0 },
        uPaletteA:    { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:    { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:    { value: new THREE.Vector3(1.0, 1.0, 1.0) },
        uPaletteD:    { value: new THREE.Vector3(0.0, 0.33, 0.67) },
    };
    const material = new THREE.ShaderMaterial({
        vertexShader: BG_VERTEX,
        fragmentShader: fragment,
        uniforms,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
    mesh.renderOrder = -1000;
    mesh.frustumCulled = false;
    return mesh;
}

// ---------------------------------------------------------------------------
// Warp Background — hyperspace tunnel streaks
// ---------------------------------------------------------------------------

export function createWarpBackground() {
    const fragment = /* glsl */ `
precision highp float;
uniform float uTime;
uniform vec2  uResolution;
uniform vec3  uCameraDir;
uniform float uColorOffset;
uniform vec3  uPaletteA;
uniform vec3  uPaletteB;
uniform vec3  uPaletteC;
uniform vec3  uPaletteD;
uniform float uAudioBass;
uniform float uAudioMid;
uniform float uAudioTreble;
varying vec2 vUv;

${GLSL_UTILS}
${GLSL_PALETTE}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float aspect = uResolution.x / uResolution.y;
    vec2 center = vec2(0.5, 0.5) + uCameraDir.xz * 0.05;
    vec2 st = vec2((uv.x - center.x) * aspect, uv.y - center.y);

    float dist = length(st);
    float angle = atan(st.y, st.x);

    vec3 col = vec3(0.004, 0.004, 0.012);

    // Speed factor (audio-reactive if available)
    float speed = 1.0 + uAudioBass * 2.0 + uAudioMid;

    // Radial streaks — star trails warping toward viewer
    float numStreaks = 80.0;
    float streakAngle = floor(angle * numStreaks / 6.28318) / numStreaks * 6.28318;
    float streakId = hash21(vec2(streakAngle * 100.0, 1.0));

    // Streak position along radial axis (scrolling outward)
    float radialPhase = fract(streakId + uTime * speed * 0.15);
    float streakDist = radialPhase * 0.8;
    float streakWidth = 0.002 + streakId * 0.003;

    // Angular proximity to streak center
    float angleDiff = abs(angle - streakAngle - 0.5 / numStreaks);
    angleDiff = min(angleDiff, 6.28318 - angleDiff);
    float angularMask = smoothstep(streakWidth, 0.0, angleDiff);

    // Radial proximity — elongated streak toward center
    float radialLen = 0.05 + streakId * 0.15;
    float radialMask = smoothstep(streakDist + radialLen, streakDist, dist)
                     * smoothstep(streakDist - 0.01, streakDist + 0.01, dist);

    // Streak brightness (brighter near edge, fades toward center)
    float brightness = smoothstep(0.0, 0.4, dist) * (0.3 + streakId * 0.7);
    float streak = angularMask * radialMask * brightness;

    // Color from palette + variation per streak
    vec3 streakColor = palette(streakId + uColorOffset,
        uPaletteA, uPaletteB, uPaletteC, uPaletteD);
    col += streakColor * streak * 0.6;

    // Second layer of streaks (denser, dimmer)
    float numStreaks2 = 160.0;
    float sa2 = floor(angle * numStreaks2 / 6.28318) / numStreaks2 * 6.28318;
    float sid2 = hash21(vec2(sa2 * 200.0, 2.0));
    float rp2 = fract(sid2 + uTime * speed * 0.2);
    float ad2 = abs(angle - sa2 - 0.5 / numStreaks2);
    ad2 = min(ad2, 6.28318 - ad2);
    float am2 = smoothstep(0.001, 0.0, ad2);
    float rm2 = smoothstep(rp2 * 0.8 + 0.08, rp2 * 0.8, dist)
              * smoothstep(rp2 * 0.8 - 0.01, rp2 * 0.8 + 0.01, dist);
    float b2 = smoothstep(0.0, 0.3, dist) * sid2 * 0.5;
    col += vec3(0.5, 0.6, 0.8) * am2 * rm2 * b2 * 0.3;

    // Central glow
    float coreGlow = exp(-dist * dist * 15.0);
    vec3 coreColor = palette(uColorOffset + 0.5, uPaletteA, uPaletteB, uPaletteC, uPaletteD);
    col += coreColor * coreGlow * 0.1;

    // Outer radial glow
    float outerGlow = smoothstep(0.6, 0.0, dist) * 0.03;
    col += vec3(0.1, 0.1, 0.2) * outerGlow;

    float vig = 1.0 - 0.3 * length(uv - 0.5);
    col *= vig;

    gl_FragColor = vec4(col, 1.0);
}
`;
    const uniforms = {
        uTime:        { value: 0.0 },
        uResolution:  { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
        uCameraDir:   { value: new THREE.Vector3(0, 0, -1) },
        uColorOffset: { value: 0.0 },
        uPaletteA:    { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:    { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:    { value: new THREE.Vector3(1.0, 1.0, 1.0) },
        uPaletteD:    { value: new THREE.Vector3(0.0, 0.33, 0.67) },
        uAudioBass:   { value: 0.0 },
        uAudioMid:    { value: 0.0 },
        uAudioTreble: { value: 0.0 },
    };
    const material = new THREE.ShaderMaterial({
        vertexShader: BG_VERTEX,
        fragmentShader: fragment,
        uniforms,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
    mesh.renderOrder = -1000;
    mesh.frustumCulled = false;
    return mesh;
}

// ---------------------------------------------------------------------------
// Background Dispatcher
// ---------------------------------------------------------------------------

/**
 * Create a background mesh by type string.
 * @param {string} type — 'off','void','nebula','starfield','plasma','echo','deep','grid','warp'
 * @returns {THREE.Mesh|null} — mesh or null for 'off'
 */
export function createBackground(type) {
    switch (type) {
        case 'void':      return createVoidBackground();
        case 'nebula':    return createNebulaBackground();
        case 'starfield': return createStarfieldBackground();
        case 'plasma':    return createPlasmaBackground();
        case 'echo':      return createEchoBackground();
        case 'deep':      return createDeepBackground();
        case 'grid':      return createGridBackground();
        case 'warp':      return createWarpBackground();
        default:          return null;
    }
}

// ---------------------------------------------------------------------------
// Nebula Background Shader
// ---------------------------------------------------------------------------

const NEBULA_FRAGMENT = /* glsl */ `
precision highp float;

uniform float uTime;
uniform float uColorOffset;
uniform vec2  uResolution;
uniform vec3  uCameraDir;   // camera look direction for distant parallax

varying vec2 vUv;

${GLSL_UTILS}
${GLSL_PALETTE}

// Fractal Brownian Motion — 5 octaves of simplex noise
float fbm(vec3 p) {
    float f = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 5; i++) {
        f += amp * snoise(p);
        p *= 2.01;
        amp *= 0.5;
    }
    return f;
}

void main() {
    vec2 uv = gl_FragCoord.xy / uResolution;
    float aspect = uResolution.x / uResolution.y;

    // Camera-relative offset — very subtle parallax for distant feel
    // Small multiplier = background barely moves = feels extremely far away
    vec2 camShift = uCameraDir.xz * 0.03 + uCameraDir.xy * 0.02;

    // 3D coordinate for volumetric noise sampling
    // Smaller noise scales = larger features = feels more distant
    vec3 p = vec3((uv.x - 0.5) * aspect + camShift.x, uv.y - 0.5 + camShift.y, uTime * 0.008);

    // Layer multiple FBM at different scales — reduced for grander, more distant feel
    float n1 = fbm(p * 1.2);
    float n2 = fbm(p * 2.0 + vec3(10.0, 20.0, uTime * 0.012));
    float n3 = fbm(p * 3.5 + vec3(30.0, 40.0, uTime * 0.005));

    // Combine layers — weighted density
    float nebula = smoothstep(-0.3, 0.8, n1) * 0.6
                 + smoothstep(-0.1, 0.9, n2) * 0.3
                 + smoothstep(0.0, 1.0, n3) * 0.1;

    // Color via cosine palette — deep space purples/blues
    float t = nebula * 2.0 + uColorOffset;
    vec3 col = palette(t,
        vec3(0.15, 0.10, 0.20),
        vec3(0.35, 0.25, 0.40),
        vec3(0.8, 0.8, 0.8),
        vec3(0.20, 0.50, 0.80)
    );

    // Apply nebula density — darker where no gas
    col *= nebula * 0.9;

    // Subtle star field from high-frequency noise — shifted by camera for parallax
    vec2 starUV = uv + camShift * 0.5;
    float stars = pow(max(snoise(vec3(starUV * 200.0, 0.0)), 0.0), 20.0);
    col += stars * vec3(0.8, 0.9, 1.0);

    // Vignette
    float vig = 1.0 - 0.3 * length(uv - 0.5);
    col *= vig;

    gl_FragColor = vec4(col, 1.0);
}
`;

/**
 * Create a nebula background mesh (fullscreen quad rendered behind everything).
 * Add to scene and update uniforms each frame via engine.
 *
 * @returns {THREE.Mesh} — mesh with nebula ShaderMaterial
 */
export function createNebulaBackground() {
    const uniforms = {
        uTime:        { value: 0.0 },
        uColorOffset: { value: 0.0 },
        uResolution:  { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
        uCameraDir:   { value: new THREE.Vector3(0, 0, -1) },
    };

    const material = new THREE.ShaderMaterial({
        vertexShader: BG_VERTEX,
        fragmentShader: NEBULA_FRAGMENT,
        uniforms,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
    });

    const geom = new THREE.PlaneGeometry(2, 2);
    const mesh = new THREE.Mesh(geom, material);
    mesh.renderOrder = -1000;
    mesh.frustumCulled = false;

    return mesh;
}

// ---------------------------------------------------------------------------
// Per-Frame Update Hook
// ---------------------------------------------------------------------------

/**
 * Called each frame by engine.js animate loop.
 * Currently a no-op; extend later for global shader-driven animations.
 *
 * @param {number} dt      — delta time since last frame (seconds)
 * @param {number} elapsed — total elapsed time (seconds)
 */
export function update(dt, elapsed) {
    // Reserved for future shader-driven global effects
}
