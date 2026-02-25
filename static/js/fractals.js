/**
 * fractals.js — GPU fractal renderer module.
 * Creates THREE.ShaderMaterials with raymarching fragment shaders for:
 *   - Mandelbulb  (power-N distance estimator)
 *   - Julia 3D    (quaternion iteration)
 *   - Mandelbox   (box-fold + sphere-fold)
 *
 * Each shader builds a camera ray per-pixel, sphere-traces the SDF,
 * and colors the result with an IQ cosine palette.
 */
import * as THREE from 'three';
import { GLSL_UTILS, FULLSCREEN_VERTEX, GLSL_PALETTE, createShaderMaterial } from './shaders.js';

// ---------------------------------------------------------------------------
// v7.0 DataTexture factory — dummy 8x1 RGBA Float32 texture (zero-filled)
// Used as placeholder for light position/color textures before lights.js sets real data.
// ---------------------------------------------------------------------------

// Create a 8x1 RGBA Float32 DataTexture filled with zeros (dummy light data)
function createDummyLightTexture() {
    const data = new Float32Array(8 * 4); // 8 pixels x 4 channels (RGBA)
    const tex = new THREE.DataTexture(data, 8, 1, THREE.RGBAFormat, THREE.FloatType);
    tex.needsUpdate = true;
    return tex;
}

// ---------------------------------------------------------------------------
// Shared GLSL preamble injected into every fragment shader
// ---------------------------------------------------------------------------

const FRAGMENT_HEADER = /* glsl */ `
precision highp float;

uniform float uTime;
uniform float uColorOffset;
uniform vec2  uResolution;
uniform vec3  uCameraPos;
uniform vec3  uCameraTarget;

// Dynamic palette coefficients (driven from JS colors.js)
uniform vec3 uPaletteA;
uniform vec3 uPaletteB;
uniform vec3 uPaletteC;
uniform vec3 uPaletteD;

// Audio-reactive modulation (0-1 range, driven from JS audio.js / reactivity.js)
uniform float uAudioBass;
uniform float uAudioMid;
uniform float uAudioTreble;

// Extended audio modulation channels (driven from reactivity.js bindings)
uniform float uAudioMod1;
uniform float uAudioMod2;
uniform float uAudioMod3;
uniform float uAudioMod4;
uniform float uBgActive;  // 1.0 when a scene background is active, 0.0 for mirror mode

varying vec2 vUv;
varying vec3 vRayDir;

${GLSL_UTILS}
${GLSL_PALETTE}

uniform int   uQualitySteps;
uniform float uQualityEpsilon;
uniform float uFocalLength;
uniform float uVolumetricIntensity;

// --- Visual quality uniforms (v4.0) ---
uniform int   uOrbitTrapMode;       // 0=off, 1=point, 2=line, 3=plane
uniform vec3  uOrbitTrapPoint;      // reference point/direction for orbit trap
uniform float uSoftShadowEnable;    // 0=off, >0=softness factor
uniform int   uAoSamples;           // 2=fast, 5=quality
uniform float uFogTintEnable;       // 0=off, 0-1=palette fog blend

// --- Morph uniforms (v4.0 Sprint 3) ---
uniform float uMorphFactor;        // 0-1 blend between primary and target DE
uniform int   uMorphTargetType;    // target fractal type index (unused in single-DE shaders)

// --- CSG uniforms (v4.0 Sprint 4) ---
uniform int   uCsgMode;            // 0=off, 1=union, 2=intersect, 3=subtract, 4=smooth
uniform int   uCsgSecondType;      // second fractal type index
uniform float uCsgSmoothK;         // smooth union blend distance

// --- v5.0 Visual Quality ---
uniform float uSpecularStrength;   // slot 57: Blinn-Phong specular (0=off, default 0)
uniform float uFresnelStrength;    // slot 58: Fresnel rim glow (0=off, default 0)
uniform float uShadowJitter;       // slot 59: per-frame hash seed for shadow jitter
uniform float uStepGlow;           // slot 60: step-count proximity glow (0=off)
uniform int   uToneMappingMode;    // slot 61: WGSL tone mapping (0=linear, 1=reinhard, 2=ACES)
uniform float uToneMappingExposure; // slot 62: WGSL tone mapping exposure

// --- Orbit trap global (written by iterationCount, read by main) ---
float _orbitTrapResult;

// --- Raymarching constants ---
#define MAX_STEPS 512
#define MAX_DIST  200.0
#define SURF_DIST 0.001

// --- v7.0 Multi-light system (8 lights via DataTexture) ---
uniform sampler2D uLightPositions;  // 8x1 RGBA float: xyz=position, w=intensity
uniform sampler2D uLightColors;     // 8x1 RGBA float: xyz=color, w=phase

// --- v7.0 Feature flags ---
uniform int uLegacyLighting;       // 1=single light (default, backward compat), 0=8-light system
uniform int uProjectionMode;       // 0=perspective (default)
uniform float uEyeSeparation;      // stereo eye offset (default 0)
uniform float uDomeAngle;          // fisheye dome angle (default PI)
uniform int uPathTraceMode;        // 0=off (default)
uniform int uPathTraceDepth;       // 0=off (default)

// Read light data from DataTexture (8 lights, 1D lookup)
vec4 getLightPosition(int idx) {
    return texture2D(uLightPositions, vec2((float(idx) + 0.5) / 8.0, 0.5));
}
vec4 getLightColor(int idx) {
    return texture2D(uLightColors, vec2((float(idx) + 0.5) / 8.0, 0.5));
}
`;

// ---------------------------------------------------------------------------
// Camera ray builder (shared across all fractals)
// ---------------------------------------------------------------------------

const GLSL_CAMERA_RAY = /* glsl */ `
// Build camera ray from fragment position
// uv is already aspect-corrected: (gl_FragCoord - 0.5*res) / res.y
// uFocalLength controls zoom (higher = more zoomed in)
vec3 getRayDir(vec2 uv, vec3 ro, vec3 lookAt) {
    vec3 forward = normalize(lookAt - ro);
    vec3 right   = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 up      = cross(right, forward);
    return normalize(forward * uFocalLength + right * uv.x + up * uv.y);
}

// v7.0: Multi-projection ray generation
// Dispatches to the correct projection formula based on uProjectionMode.
// getRayDir is kept for backward-compat use by encaseReflection and stereo fallback.
vec3 getProjectedRay(vec2 uv, vec3 ro, vec3 lookAt) {
    if (uProjectionMode == 0) {
        // Perspective (default — delegates to existing getRayDir)
        return getRayDir(uv, ro, lookAt);
    }

    vec3 forward = normalize(lookAt - ro);
    vec3 right   = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 up      = cross(right, forward);

    if (uProjectionMode == 1) {
        // Equirectangular (360 panorama)
        // uv.x in [-aspect, aspect] remapped to longitude [-PI, PI]
        // uv.y in [-0.5, 0.5] remapped to latitude [-PI/2, PI/2]
        float theta = uv.x * 3.14159265;   // longitude: -PI..PI
        float phi   = uv.y * 1.5707963;    // latitude:  -PI/2..PI/2
        vec3 dir = vec3(
            cos(phi) * sin(theta),
            sin(phi),
            cos(phi) * cos(theta)
        );
        // Rotate local direction into camera space
        return normalize(right * dir.x + up * dir.y + forward * dir.z);
    }

    if (uProjectionMode == 2) {
        // Fisheye / Dome projection
        float r = length(uv);
        if (r > 1.0) return forward;  // outside dome circle — point straight ahead
        float angle  = r * uDomeAngle;
        vec2  uvNorm = r > 0.001 ? uv / r : vec2(0.0);
        vec3  dir    = forward * cos(angle) +
                       (right * uvNorm.x + up * uvNorm.y) * sin(angle);
        return normalize(dir);
    }

    if (uProjectionMode == 3 || uProjectionMode == 4) {
        // Stereo left / right — perspective ray from already-offset ro
        // (caller adds eye offset to ro before calling getProjectedRay)
        return getRayDir(uv, ro, lookAt);
    }

    // Fallback: perspective
    return getRayDir(uv, ro, lookAt);
}
`;

// ---------------------------------------------------------------------------
// Normal estimation via central differences (shared)
// ---------------------------------------------------------------------------

const GLSL_CALC_NORMAL = /* glsl */ `
vec3 calcNormal(vec3 p) {
    vec2 e = vec2(0.001, 0.0);
    return normalize(vec3(
        DE(p + e.xyy) - DE(p - e.xyy),
        DE(p + e.yxy) - DE(p - e.yxy),
        DE(p + e.yyx) - DE(p - e.yyx)
    ));
}
`;

// ---------------------------------------------------------------------------
// Simple directional + ambient lighting (shared)
// ---------------------------------------------------------------------------

const GLSL_LIGHTING = /* glsl */ `
// --- Hash for shadow jitter (per-pixel + per-frame) ---
float shadowHash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031 + uShadowJitter);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// --- Soft Shadow (cone-traced penumbra with jitter) ---
float softShadow(vec3 ro, vec3 rd, float mint, float maxt, float k) {
    float res = 1.0;
    float t = mint;
    // Per-pixel jitter to break banding (temporal accumulation smooths noise)
    t += shadowHash(gl_FragCoord.xy) * 0.02;
    for (int i = 0; i < 32; i++) {
        if (t > maxt) break;
        float d = DE(ro + rd * t);
        if (d < 0.001) return 0.0;
        res = min(res, k * d / t);
        t += clamp(d, 0.02, 0.2);
    }
    return clamp(res, 0.0, 1.0);
}

// --- v7.0 Path Tracing Utilities ---

// Halton sequence (low-discrepancy quasi-random)
float halton(int index, int base) {
    float f = 1.0;
    float r = 0.0;
    int i = index;
    for (int j = 0; j < 20; j++) {
        if (i <= 0) break;
        f /= float(base);
        r += f * float(i - (i / base) * base); // i mod base without mod()
        i /= base;
    }
    return r;
}

vec2 halton2D(int seed) {
    return vec2(halton(seed, 2), halton(seed, 3));
}

// Cosine-weighted hemisphere sampling (Malley's method)
vec3 cosineSampleHemisphere(vec3 normal, vec2 rand) {
    // Map rand to disk via concentric mapping
    float r = sqrt(rand.x);
    float theta = 6.28318 * rand.y;
    float x = r * cos(theta);
    float y = r * sin(theta);
    float z = sqrt(max(0.0, 1.0 - rand.x)); // cosine-weighted height

    // Build tangent space from normal
    vec3 tangent = normalize(cross(normal, abs(normal.y) < 0.9 ? vec3(0,1,0) : vec3(1,0,0)));
    vec3 bitangent = cross(normal, tangent);

    return normalize(tangent * x + bitangent * y + normal * z);
}

vec3 getLighting(vec3 p, vec3 n, vec3 rd, vec3 baseColor) {
    // v7.0: Legacy single-light fallback (preserves v6.1 look when uLegacyLighting == 1)
    if (uLegacyLighting == 1) {
        // --- Original single-light code (v6.1, pixel-identical) ---
        vec3 lightDir = normalize(vec3(0.8, 0.9, -0.6));
        float diff = max(dot(n, lightDir), 0.0);
        float headlight = max(dot(n, -rd), 0.0);
        float rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);

        // AO (adaptive)
        float ao = 0.0;
        if (uAoSamples >= 5) {
            vec3 tangent = normalize(cross(n, abs(n.y) < 0.9 ? vec3(0,1,0) : vec3(1,0,0)));
            vec3 bitangent = cross(n, tangent);
            vec3 dirs[5];
            dirs[0] = n;
            dirs[1] = normalize(n + tangent * 0.7);
            dirs[2] = normalize(n - tangent * 0.7);
            dirs[3] = normalize(n + bitangent * 0.7);
            dirs[4] = normalize(n - bitangent * 0.7);
            float radii[3]; radii[0] = 0.02; radii[1] = 0.1; radii[2] = 0.35;
            for (int d = 0; d < 5; d++) {
                for (int r = 0; r < 3; r++) {
                    float expected = radii[r];
                    float actual = DE(p + dirs[d] * expected);
                    ao += (expected - actual) / expected;
                }
            }
            ao = 1.0 - clamp(ao / 15.0, 0.0, 1.0);
        } else {
            float aoStep = 0.05;
            for (int i = 1; i <= 2; i++) {
                float fi = float(i);
                float expected = fi * aoStep;
                float actual = DE(p + n * expected);
                ao += (expected - actual) / expected;
            }
            ao = 1.0 - clamp(ao * 0.5, 0.0, 1.0);
        }

        float shadow = 1.0;
        if (uSoftShadowEnable > 0.001) {
            shadow = softShadow(p + n * 0.01, lightDir, 0.02, 10.0, 8.0 / uSoftShadowEnable);
            shadow = mix(1.0, shadow, 0.7);
        }

        vec3 ambient = vec3(0.15, 0.12, 0.18);
        vec3 col = baseColor * (ambient
            + diff * vec3(1.0, 0.95, 0.9) * 0.6 * shadow
            + headlight * vec3(0.9, 0.9, 1.0) * 0.5);
        col += rim * vec3(0.2, 0.3, 0.6) * 0.4;
        col *= ao;

        if (uSpecularStrength > 0.001) {
            vec3 halfVec = normalize(lightDir - rd);
            float spec = pow(max(dot(n, halfVec), 0.0), 32.0) * uSpecularStrength * shadow;
            col += vec3(1.0, 0.97, 0.9) * spec;
        }
        if (uFresnelStrength > 0.001) {
            float fresnel = pow(1.0 - max(dot(n, -rd), 0.0), 4.0) * uFresnelStrength;
            col += baseColor * fresnel;
        }
        return col;
    }

    // --- v7.0 Multi-light path ---
    // (active only when uLegacyLighting == 0, set by lights.js when enabled)

    // AO (shared — computed once regardless of light count)
    float ao = 0.0;
    if (uAoSamples >= 5) {
        vec3 tangent = normalize(cross(n, abs(n.y) < 0.9 ? vec3(0,1,0) : vec3(1,0,0)));
        vec3 bitangent = cross(n, tangent);
        vec3 dirs[5];
        dirs[0] = n;
        dirs[1] = normalize(n + tangent * 0.7);
        dirs[2] = normalize(n - tangent * 0.7);
        dirs[3] = normalize(n + bitangent * 0.7);
        dirs[4] = normalize(n - bitangent * 0.7);
        float radii[3]; radii[0] = 0.02; radii[1] = 0.1; radii[2] = 0.35;
        for (int d = 0; d < 5; d++) {
            for (int r = 0; r < 3; r++) {
                float expected = radii[r];
                float actual = DE(p + dirs[d] * expected);
                ao += (expected - actual) / expected;
            }
        }
        ao = 1.0 - clamp(ao / 15.0, 0.0, 1.0);
    } else {
        float aoStep = 0.05;
        for (int i = 1; i <= 2; i++) {
            float fi = float(i);
            float expected = fi * aoStep;
            float actual = DE(p + n * expected);
            ao += (expected - actual) / expected;
        }
        ao = 1.0 - clamp(ao * 0.5, 0.0, 1.0);
    }

    // Accumulate light contributions
    vec3 ambient = vec3(0.05, 0.04, 0.06);
    vec3 col = baseColor * ambient;

    // Headlight from camera (always active)
    float headlight = max(dot(n, -rd), 0.0);
    col += baseColor * headlight * vec3(0.3, 0.3, 0.35) * 0.25;

    // 8-light loop: each light is a point light with position, intensity, and color
    for (int i = 0; i < 8; i++) {
        vec4 lightPosI = getLightPosition(i);  // xyz=pos, w=intensity
        vec4 lightColI = getLightColor(i);     // xyz=color, w=phase

        float intensity = lightPosI.w;
        if (intensity < 0.001) continue;  // skip inactive lights

        vec3 lightPos = lightPosI.xyz;
        vec3 lightColor = lightColI.xyz;

        // Point light direction and distance attenuation
        vec3 toLight = lightPos - p;
        float dist = length(toLight);
        vec3 lightDir = normalize(toLight);
        float attenuation = 1.0 / (1.0 + dist * dist * 0.1);

        // Diffuse
        float diff = max(dot(n, lightDir), 0.0);
        col += baseColor * lightColor * diff * intensity * attenuation * 0.6;

        // Blinn-Phong specular (all active lights contribute specular)
        if (uSpecularStrength > 0.001) {
            vec3 halfVec = normalize(lightDir - rd);
            float spec = pow(max(dot(n, halfVec), 0.0), 32.0) * uSpecularStrength;
            col += lightColor * spec * intensity * attenuation;
        }

        // Shadows only for lights 0 and 7 (key + beat strobe) — budget: max 2 shadow casts
        if (uSoftShadowEnable > 0.001 && (i == 0 || i == 7)) {
            float shadow = softShadow(p + n * 0.01, lightDir, 0.02, 10.0, 8.0 / uSoftShadowEnable);
            shadow = mix(1.0, shadow, 0.5);
            col *= shadow;
        }
    }

    // Rim glow (camera-dependent, not per-light)
    float rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
    col += rim * vec3(0.2, 0.3, 0.6) * 0.3;

    // Fresnel rim glow
    if (uFresnelStrength > 0.001) {
        float fresnel = pow(1.0 - max(dot(n, -rd), 0.0), 4.0) * uFresnelStrength;
        col += baseColor * fresnel;
    }

    col *= ao;
    return col;
}
`;

// ---------------------------------------------------------------------------
// See-through for inner-fractal viewing (shared)
// ---------------------------------------------------------------------------
// When the camera is close enough that the outer surface substantially fills
// the screen, the shell becomes translucent to reveal inner fractal layers.
// Activates per-pixel based on first-hit distance < SEE_THRU_DIST.

const GLSL_SEETHROUGH = /* glsl */ `
#define SEE_THRU_DIST 0.8
#define SEE_THRU_SKIP 0.01

float secondLayerMarch(vec3 ro, vec3 rd, float firstT) {
    float t2 = firstT + SEE_THRU_SKIP;
    float d2 = MAX_DIST;
    for (int i = 0; i < 96; i++) {
        vec3 p = ro + rd * t2;
        d2 = DE(p);
        if (d2 < uQualityEpsilon || t2 > MAX_DIST) break;
        t2 += d2;
    }
    return (t2 < MAX_DIST && d2 < uQualityEpsilon) ? t2 : -1.0;
}
`;

// ---------------------------------------------------------------------------
// Mirror encasement — reflective sphere environment (shared)
// ---------------------------------------------------------------------------
// The fractal exists inside an invisible mirrored sphere. When a ray misses
// the fractal, it bounces off the encasing sphere and marches back toward
// the fractal from the other side, creating reflections of the object in
// every direction. Near-miss rays produce a glow aura — the whole space
// feels connected to the fractal's geometry.

const GLSL_MIRROR_ENCASE = /* glsl */ `
#define ENCASE_RADIUS 3.0
#define REFL_STEPS 96
#define REFL_MAX_DIST 8.0

// Find where a ray exits the enclosing sphere
float sphereExit(vec3 ro, vec3 rd, float R) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - R * R;
    float disc = b * b - c;
    if (disc < 0.0) return -1.0;
    float t = -b + sqrt(disc);
    return t > 0.001 ? t : -1.0;
}

// Reflect ray off encasing sphere, march back toward the fractal
vec3 encaseReflection(vec3 ro, vec3 rd, int primarySteps, float iterMult) {
    // --- Primary near-miss glow (halo around the fractal) ---
    float glow = float(primarySteps) / float(uQualitySteps);
    glow = pow(glow, 3.0);
    vec3 glowCol = palette(
        glow * 2.0 + uColorOffset,
        uPaletteA, uPaletteB, uPaletteC, uPaletteD
    ) * glow * 0.5;

    // --- Sphere reflection ---
    float tExit = sphereExit(ro, rd, ENCASE_RADIUS);
    if (tExit < 0.0) return glowCol + vec3(0.01, 0.01, 0.02);

    vec3 exitP = ro + rd * tExit;
    vec3 sphereN = normalize(exitP);
    vec3 reflRd = reflect(rd, sphereN);

    // March reflected ray toward the fractal
    float t = 0.0;
    float d = MAX_DIST;
    int reflSteps = 0;
    for (int i = 0; i < REFL_STEPS; i++) {
        vec3 p = exitP + reflRd * t;
        d = DE(p);
        if (d < uQualityEpsilon * 2.0 || t > REFL_MAX_DIST) break;
        t += d;
        reflSteps = i;
    }

    vec3 col = vec3(0.0);
    if (d < uQualityEpsilon * 2.0 && t < REFL_MAX_DIST) {
        // Reflected fractal — shade and dim
        vec3 p = exitP + reflRd * t;
        vec3 n = calcNormal(p);
        float iter = iterationCount(p);
        vec3 baseColor = palette(
            iter * iterMult + uColorOffset,
            uPaletteA, uPaletteB, uPaletteC, uPaletteD
        );
        col = getLighting(p, n, reflRd, baseColor) * 0.35;

        // Fade distant reflections
        float reflFog = 1.0 - exp(-0.02 * t * t);
        col = mix(col, vec3(0.01, 0.01, 0.03), reflFog);
    }

    // Reflected near-miss glow (faint halo from the other side)
    float reflGlow = float(reflSteps) / float(REFL_STEPS);
    reflGlow = pow(reflGlow, 3.0);
    col += palette(
        reflGlow * 2.0 + uColorOffset + 0.5,
        uPaletteA, uPaletteB, uPaletteC, uPaletteD
    ) * reflGlow * 0.15;

    return col + glowCol + vec3(0.01, 0.01, 0.02);
}
`;

// ---------------------------------------------------------------------------
// Shared main() body — all 3 fractals use this with fractal-specific iterMult
// ---------------------------------------------------------------------------

const GLSL_MAIN_BODY = (iterMult) => `
// --- Orbit trap distance (generic, works with any fractal's DE) ---
float orbitTrapDist(vec3 pos) {
    // Re-iterate DE-style but track min distance to trap geometry
    // This is an approximation using the hit point's neighborhood
    float minDist = 1e10;
    vec3 z = pos;
    for (int i = 0; i < 8; i++) {
        if (uOrbitTrapMode == 1) {
            // Point trap
            minDist = min(minDist, length(z - uOrbitTrapPoint));
        } else if (uOrbitTrapMode == 2) {
            // Line trap (along trap direction)
            vec3 lineDir = normalize(uOrbitTrapPoint + vec3(0.001));
            float proj = dot(z, lineDir);
            minDist = min(minDist, length(z - lineDir * proj));
        } else if (uOrbitTrapMode == 3) {
            // Plane trap (perpendicular to trap direction)
            vec3 planeN = normalize(uOrbitTrapPoint + vec3(0.001));
            minDist = min(minDist, abs(dot(z, planeN)));
        }
        // Simple chaotic iteration to explore the orbit
        z = abs(z) * 1.5 - pos;
    }
    return clamp(minDist, 0.0, 10.0);
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * uResolution) / uResolution.y;
    vec3 ro = uCameraPos;

    // v7.0: Stereo eye offset — shift ray origin left or right before ray gen
    if (uProjectionMode == 3 || uProjectionMode == 4) {
        vec3 fwd = normalize(uCameraTarget - ro);
        vec3 rt  = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
        float eyeSign = uProjectionMode == 3 ? -1.0 : 1.0;
        ro += rt * eyeSign * uEyeSeparation * 0.5;
    }

    // v7.0: Per-frame sub-pixel jitter for path tracing
    if (uPathTraceMode == 1) {
        int frameSeed = int(uShadowJitter * 10000.0);
        int pixelSeed = int(gl_FragCoord.x) * 1973 + int(gl_FragCoord.y) * 9277 + frameSeed;
        vec2 jitter = halton2D(pixelSeed);
        uv += (jitter - 0.5) / uResolution.y;
    }

    vec3 rd = getProjectedRay(uv, ro, uCameraTarget);
    vec3 bg = mix(vec3(0.02, 0.02, 0.06), vec3(0.05, 0.05, 0.15), vUv.y);
    float alpha = 1.0;  // 1.0 = fractal hit, 0.0 = missed (show background through)

    // Sphere-trace
    float t = 0.0;
    float d;
    int steps = 0;
    for (int i = 0; i < MAX_STEPS; i++) {
        if (i >= uQualitySteps) break;
        vec3 p = ro + rd * t;
        d = DE(p);
        if (d < uQualityEpsilon || t > MAX_DIST) break;
        t += d;
        steps = i;
    }

    // Palette-tinted fog color
    vec3 fogColor = vec3(0.02, 0.02, 0.06);
    if (uFogTintEnable > 0.001) {
        vec3 palFog = palette(uColorOffset + 0.7, uPaletteA, uPaletteB, uPaletteC, uPaletteD) * 0.08;
        fogColor = mix(fogColor, palFog, uFogTintEnable);
    }

    vec3 col;
    if (t < MAX_DIST && d < uQualityEpsilon) {
        vec3 p = ro + rd * t;
        vec3 n = calcNormal(p);

        _orbitTrapResult = 1e10; // reset before iterationCount
        float iter = iterationCount(p);

        // Color parameter: blend iteration count with orbit trap when enabled
        // _orbitTrapResult is set by iterationCount() for Mandelbulb/Julia3D/Mandelbox
        // Other fractals fall back to the generic orbitTrapDist() approximation
        float colorParam = iter * ${iterMult};
        if (uOrbitTrapMode > 0) {
            float trapDist = _orbitTrapResult < 1e9 ? _orbitTrapResult : orbitTrapDist(p);
            colorParam = mix(colorParam, trapDist * 3.0, 0.7);
        }

        vec3 baseColor = palette(
            colorParam + uColorOffset + uAudioMid * 0.3,
            uPaletteA, uPaletteB, uPaletteC, uPaletteD
        );

        col = getLighting(p, n, rd, baseColor);

        // Audio-reactive glow emission (uAudioMod4)
        vec3 glowColor = palette(
            colorParam + uColorOffset + 0.5,
            uPaletteA, uPaletteB, uPaletteC, uPaletteD
        );
        col += glowColor * uAudioMod4 * 0.15;

        float fog = 1.0 - exp(-0.0005 * t * t);
        col = mix(col, fogColor, fog);

        // See-through: close surfaces become translucent to reveal inner layers
        if (t < SEE_THRU_DIST) {
            float alpha = mix(0.15, 1.0, smoothstep(0.0, SEE_THRU_DIST, t));
            float t2 = secondLayerMarch(ro, rd, t);
            vec3 inner;
            if (t2 > 0.0) {
                vec3 p2 = ro + rd * t2;
                vec3 n2 = calcNormal(p2);
                _orbitTrapResult = 1e10;
                float iter2 = iterationCount(p2);
                float colorParam2 = iter2 * ${iterMult};
                if (uOrbitTrapMode > 0) {
                    float trapDist2 = _orbitTrapResult < 1e9 ? _orbitTrapResult : orbitTrapDist(p2);
                    colorParam2 = mix(colorParam2, trapDist2 * 3.0, 0.7);
                }
                vec3 bc2 = palette(
                    colorParam2 + uColorOffset + uAudioMid * 0.3,
                    uPaletteA, uPaletteB, uPaletteC, uPaletteD
                );
                inner = getLighting(p2, n2, rd, bc2);
                inner += glowColor * uAudioMod4 * 0.1;
                float fog2 = 1.0 - exp(-0.0005 * t2 * t2);
                inner = mix(inner, fogColor, fog2);
            } else {
                inner = bg;
            }
            col = mix(inner, col, alpha);
        }

        // v7.0: Single-bounce diffuse path tracing
        if (uPathTraceDepth >= 1 && uPathTraceMode == 1) {
            // Generate bounce direction from surface normal
            int bounceSeed = int(uShadowJitter * 10000.0) + int(gl_FragCoord.x * 31.0 + gl_FragCoord.y * 37.0);
            vec2 bounceRand = halton2D(bounceSeed + 1000);
            vec3 bounceDir = cosineSampleHemisphere(n, bounceRand);

            // March secondary ray (reduced budget: 64 steps)
            float t2 = 0.01;
            float d2;
            bool hit2 = false;
            for (int j = 0; j < 64; j++) {
                vec3 p2 = p + bounceDir * t2;
                d2 = DE(p2);
                if (d2 < uQualityEpsilon * 2.0) { hit2 = true; break; }
                if (t2 > 8.0) break; // shorter max distance for bounce
                t2 += d2;
            }

            if (hit2) {
                vec3 p2 = p + bounceDir * t2;
                vec3 n2 = calcNormal(p2);
                // Simple diffuse color at bounce hit (no recursion)
                vec3 bounceColor = palette(t2 * 0.3 + uColorOffset, uPaletteA, uPaletteB, uPaletteC, uPaletteD);
                // Ambient + simple directional
                vec3 bounceLit = bounceColor * (0.2 + 0.6 * max(dot(n2, normalize(vec3(0.8, 0.9, -0.6))), 0.0));
                // Energy conservation: multiply by albedo, scale 0.5 (conservative cosine PDF)
                col += baseColor * bounceLit * 0.5;
            }
        }
    } else {
        col = encaseReflection(ro, rd, steps, ${iterMult});
        if (uBgActive > 0.5) {
            // Background active — let it show through, keep near-miss glow
            float glowStrength = pow(float(steps) / float(uQualitySteps), 3.0);
            alpha = glowStrength * 0.8;
        }
        // else alpha stays 1.0 — mirror reflection visible
    }

    // --- Step-count proximity glow (v5.0) ---
    if (uStepGlow > 0.001) {
        float stepRatio = pow(float(steps) / float(uQualitySteps), 4.0);
        vec3 glowCol = palette(
            stepRatio * 2.0 + uColorOffset + 0.3,
            uPaletteA, uPaletteB, uPaletteC, uPaletteD
        );
        col += glowCol * stepRatio * uStepGlow;
    }

    // --- Volumetric atmosphere / god rays with directional scattering ---
    if (uVolumetricIntensity > 0.001) {
        float volAccum = 0.0;
        float vt = 0.2;
        // Henyey-Greenstein phase function (g=0.7 forward bias)
        vec3 volLightDir = normalize(vec3(0.8, 0.9, -0.6));
        float cosTheta = dot(rd, volLightDir);
        float g = 0.7;
        float phase = (1.0 - g*g) / (4.0 * 3.14159 * pow(1.0 + g*g - 2.0*g*cosTheta, 1.5));
        for (int i = 0; i < 32; i++) {
            vec3 vp = ro + rd * vt;
            float vd = DE(vp);
            volAccum += exp(-vd * 8.0) * 0.03 * phase;
            vt += max(vd, 0.05);
            if (vt > min(t, MAX_DIST) || volAccum > 1.0) break;
        }
        volAccum = min(volAccum, 1.0);
        vec3 volColor = palette(
            uColorOffset + 0.25,
            uPaletteA, uPaletteB, uPaletteC, uPaletteD
        );
        float volMod = uVolumetricIntensity * (1.0 + uAudioMod4 * 2.0);
        col += volColor * volAccum * volMod * 0.4;
    }

    // Gamma moved to post-processing ToneMapping pass (v5.0)
    gl_FragColor = vec4(col, alpha);
}
`;

// ---------------------------------------------------------------------------
// Mandelbulb
// ---------------------------------------------------------------------------

const MANDELBULB_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform float uPower;
uniform int   uMaxIter;
uniform float uBailout;

${GLSL_CAMERA_RAY}

// --- Mandelbulb Distance Estimator ---
// Uses the standard power-N formulation with analytic DE via running derivative.
// Audio: bass modulates power, uAudioMod1 adds subtle position offset for geometry morphing.
float DE(vec3 pos) {
    vec3 z = pos + vec3(uAudioMod1 * 0.02, uAudioMod2 * 0.02, 0.0);
    float dr = 1.0;
    float r  = 0.0;
    float power = uPower + uAudioBass * 0.8 + uAudioTreble * 0.4 + uAudioMod3 * 0.3;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;
        r = length(z);
        if (r > uBailout) break;

        // Convert to spherical coordinates (clamp to avoid NaN from acos)
        float theta = acos(clamp(z.z / r, -1.0, 1.0));
        float phi   = atan(z.y, z.x);

        // Update running derivative
        dr = pow(r, power - 1.0) * power * dr + 1.0;

        // Scale and rotate the point
        float zr = pow(r, power);
        theta *= power;
        phi   *= power;

        // Back to cartesian
        z = zr * vec3(
            sin(theta) * cos(phi),
            sin(theta) * sin(phi),
            cos(theta)
        );
        z += pos;
    }

    return 0.5 * log(max(r, 1e-10)) * r / max(dr, 1e-10);
}

// Iteration count for coloring (smooth — eliminates color banding)
// Also tracks orbit trap min-distance (written to _orbitTrapResult)
float iterationCount(vec3 pos) {
    vec3 z = pos;
    float r = 0.0;
    float power = uPower;
    float trapMin = 1e10;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;
        r = length(z);

        // Track orbit trap distance (real orbit)
        if (uOrbitTrapMode == 1) {
            trapMin = min(trapMin, length(z - uOrbitTrapPoint));
        } else if (uOrbitTrapMode == 2) {
            vec3 ld = normalize(uOrbitTrapPoint + vec3(0.001));
            trapMin = min(trapMin, length(z - ld * dot(z, ld)));
        } else if (uOrbitTrapMode == 3) {
            vec3 pn = normalize(uOrbitTrapPoint + vec3(0.001));
            trapMin = min(trapMin, abs(dot(z, pn)));
        }

        if (r > uBailout) {
            _orbitTrapResult = clamp(trapMin, 0.0, 10.0);
            return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);
        }

        float theta = acos(clamp(z.z / r, -1.0, 1.0));
        float phi   = atan(z.y, z.x);
        float zr    = pow(r, power);
        theta *= power;
        phi   *= power;
        z = zr * vec3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
        z += pos;
    }
    _orbitTrapResult = clamp(trapMin, 0.0, 10.0);
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('1.0')}
`;

// ---------------------------------------------------------------------------
// Julia 3D (Quaternion)
// ---------------------------------------------------------------------------

const JULIA3D_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform vec4 uJuliaC;
uniform int  uMaxIter;

${GLSL_CAMERA_RAY}

// --- Quaternion multiplication ---
vec4 qMul(vec4 a, vec4 b) {
    return vec4(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}

// --- Quaternion square ---
vec4 qSq(vec4 q) {
    return vec4(
        q.x * q.x - dot(q.yzw, q.yzw),
        2.0 * q.x * q.yzw
    );
}

// --- Julia 3D Distance Estimator ---
// Iterates q = q*q + c in quaternion space.
// Audio: bass subtly shifts the c constant, mod channels add extra morphing.
float DE(vec3 pos) {
    vec4 z = vec4(pos, 0.0);
    vec4 c = uJuliaC + vec4(uAudioBass * 0.04 + uAudioMod1 * 0.02, -uAudioBass * 0.03 + uAudioMod2 * 0.02, uAudioTreble * 0.05, uAudioMod3 * 0.01);
    float dz = 1.0;
    float r = 0.0;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;
        r = length(z);
        if (r > 4.0) break;

        // Running derivative: d|z_{n+1}|/d|z_0| = 2 * |z_n| * dz + 1
        dz = 2.0 * r * dz + 1.0;

        // Quaternion square + c
        z = qSq(z) + c;
    }

    r = length(z);
    return 0.5 * r * log(max(r, 1e-10)) / max(dz, 1e-10);
}

// Iteration count for coloring (smooth + orbit trap)
float iterationCount(vec3 pos) {
    vec4 z = vec4(pos, 0.0);
    vec4 c = uJuliaC;
    float trapMin = 1e10;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        // Track orbit trap (using xyz of quaternion)
        if (uOrbitTrapMode == 1) {
            trapMin = min(trapMin, length(z.xyz - uOrbitTrapPoint));
        } else if (uOrbitTrapMode == 2) {
            vec3 ld = normalize(uOrbitTrapPoint + vec3(0.001));
            trapMin = min(trapMin, length(z.xyz - ld * dot(z.xyz, ld)));
        } else if (uOrbitTrapMode == 3) {
            vec3 pn = normalize(uOrbitTrapPoint + vec3(0.001));
            trapMin = min(trapMin, abs(dot(z.xyz, pn)));
        }

        float r = length(z);
        if (r > 4.0) {
            _orbitTrapResult = clamp(trapMin, 0.0, 10.0);
            return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);
        }
        z = qSq(z) + c;
    }
    _orbitTrapResult = clamp(trapMin, 0.0, 10.0);
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('1.0')}
`;

// ---------------------------------------------------------------------------
// Mandelbox
// ---------------------------------------------------------------------------

const MANDELBOX_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform float uScale;
uniform float uMinRadius;
uniform float uFixedRadius;
uniform int   uMaxIter;

${GLSL_CAMERA_RAY}

// --- Box Fold ---
// Reflects each component with audio-modulated fold limit.
// uAudioMod2 opens/closes the box fold — dramatic geometry shifts on beat.
vec3 boxFold(vec3 z) {
    float foldLimit = 1.0 + uAudioMod2 * 0.5;
    return clamp(z, -foldLimit, foldLimit) * 2.0 - z;
}

// --- Sphere Fold ---
// Inverts inside minRadius, scales between minRadius and fixedRadius.
// uAudioMod3 modulates the inner sphere inversion threshold.
void sphereFold(inout vec3 z, inout float dz) {
    float modMinR = uMinRadius + uAudioMod3 * 0.15;
    float minR2 = modMinR * modMinR;
    float fixR2 = uFixedRadius * uFixedRadius;
    float r2 = dot(z, z);

    if (r2 < minR2) {
        float temp = fixR2 / minR2;
        z   *= temp;
        dz  *= temp;
    } else if (r2 < fixR2) {
        float temp = fixR2 / r2;
        z   *= temp;
        dz  *= temp;
    }
}

// --- Mandelbox Distance Estimator ---
// Audio: bass modulates scale, mod channels add fold variation + position morphing.
float DE(vec3 pos) {
    float scale = uScale + uAudioBass * 0.15 + uAudioTreble * 0.1 + uAudioMod1 * 0.08;
    vec3 z = pos + vec3(uAudioMod1 * 0.02, uAudioMid * 0.01, uAudioMod4 * 0.02);
    float dz = 1.0;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        // Box fold (audio-modulated limit)
        z = boxFold(z);

        // Sphere fold (audio-modulated minRadius)
        sphereFold(z, dz);

        // Linear map
        z = z * scale + pos;
        dz = dz * abs(scale) + 1.0;
    }

    float r = length(z);
    return r / max(abs(dz), 1e-10);
}

// Iteration count for coloring (smooth + orbit trap)
float iterationCount(vec3 pos) {
    float scale = uScale;
    vec3 z = pos;
    float dz = 1.0;
    float minR2 = uMinRadius * uMinRadius;
    float fixR2 = uFixedRadius * uFixedRadius;
    float trapMin = 1e10;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        z = boxFold(z);

        // Track orbit trap (real orbit)
        if (uOrbitTrapMode == 1) {
            trapMin = min(trapMin, length(z - uOrbitTrapPoint));
        } else if (uOrbitTrapMode == 2) {
            vec3 ld = normalize(uOrbitTrapPoint + vec3(0.001));
            trapMin = min(trapMin, length(z - ld * dot(z, ld)));
        } else if (uOrbitTrapMode == 3) {
            vec3 pn = normalize(uOrbitTrapPoint + vec3(0.001));
            trapMin = min(trapMin, abs(dot(z, pn)));
        }

        // Inline sphere fold
        float r2 = dot(z, z);
        if (r2 < minR2) {
            float temp = fixR2 / minR2;
            z *= temp; dz *= temp;
        } else if (r2 < fixR2) {
            float temp = fixR2 / r2;
            z *= temp; dz *= temp;
        }

        z = z * scale + pos;
        dz = dz * abs(scale) + 1.0;

        float r = length(z);
        if (r > 100.0) {
            _orbitTrapResult = clamp(trapMin, 0.0, 10.0);
            return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);
        }
    }
    _orbitTrapResult = clamp(trapMin, 0.0, 10.0);
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('2.0')}
`;

// ---------------------------------------------------------------------------
// Sierpinski Tetrahedron (IFS)
// ---------------------------------------------------------------------------

const SIERPINSKI_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform float uScale;
uniform float uMinRadius;   // repurposed: vertex offset
uniform int   uMaxIter;

${GLSL_CAMERA_RAY}

// --- Sierpinski Tetrahedron Distance Estimator ---
// IFS: fold toward 4 tetrahedron vertices, scale.
// Audio: bass modulates scale, mod2 opens/closes tetrahedron, mod3 breaks symmetry.
float DE(vec3 pos) {
    float scale = uScale + uAudioBass * 0.15 + uAudioTreble * 0.1;
    float offset = uMinRadius + uAudioMod2 * 0.3;
    vec3 z = pos + vec3(uAudioMod1 * 0.02, uAudioMid * 0.01, uAudioMod4 * 0.02);

    // Tetrahedron vertices
    vec3 a1 = vec3( 1.0,  1.0,  1.0) * offset;
    vec3 a2 = vec3(-1.0, -1.0,  1.0) * offset;
    vec3 a3 = vec3( 1.0, -1.0, -1.0) * offset;
    vec3 a4 = vec3(-1.0,  1.0, -1.0) * (offset + uAudioMod3 * 0.2);

    float r;
    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        // Fold toward nearest vertex
        float d;
        vec3 c;

        c = a1; d = length(z - a1);
        float dB = length(z - a2); if (dB < d) { d = dB; c = a2; }
        float dC = length(z - a3); if (dC < d) { d = dC; c = a3; }
        float dD = length(z - a4); if (dD < d) { d = dD; c = a4; }

        // Scale and translate toward vertex
        z = z * scale - c * (scale - 1.0);
    }

    r = length(z);
    return (r - 1.5) * pow(abs(scale), -float(uMaxIter));
}

// Iteration count for coloring
float iterationCount(vec3 pos) {
    float scale = uScale;
    float offset = uMinRadius;
    vec3 z = pos;

    vec3 a1 = vec3( 1.0,  1.0,  1.0) * offset;
    vec3 a2 = vec3(-1.0, -1.0,  1.0) * offset;
    vec3 a3 = vec3( 1.0, -1.0, -1.0) * offset;
    vec3 a4 = vec3(-1.0,  1.0, -1.0) * offset;

    float minDist = 1e10;
    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        vec3 c = a1;
        float d = length(z - a1);
        float dB = length(z - a2); if (dB < d) { d = dB; c = a2; }
        float dC = length(z - a3); if (dC < d) { d = dC; c = a3; }
        float dD = length(z - a4); if (dD < d) { d = dD; c = a4; }

        z = z * scale - c * (scale - 1.0);

        float r = length(z);
        if (r > 100.0) return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);
        minDist = min(minDist, r);
    }
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('2.0')}
`;

// ---------------------------------------------------------------------------
// Kaleidoscopic IFS (KaliBox)
// ---------------------------------------------------------------------------

const KALI_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform float uScale;
uniform float uMinRadius;
uniform float uFixedRadius;
uniform float uBailout;    // repurposed: fold angle
uniform int   uMaxIter;

${GLSL_CAMERA_RAY}

// --- Rotation matrix for kaleidoscopic fold ---
mat3 kaliRotation(float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return mat3(
        c, s, 0.0,
       -s, c, 0.0,
        0.0, 0.0, 1.0
    );
}

// --- Box Fold (shared with Mandelbox) ---
vec3 kaliBoxFold(vec3 z, float foldLimit) {
    return clamp(z, -foldLimit, foldLimit) * 2.0 - z;
}

// --- Sphere Fold ---
void kaliSphereFold(inout vec3 z, inout float dz, float minR, float fixR) {
    float minR2 = minR * minR;
    float fixR2 = fixR * fixR;
    float r2 = dot(z, z);

    if (r2 < minR2) {
        float temp = fixR2 / minR2;
        z   *= temp;
        dz  *= temp;
    } else if (r2 < fixR2) {
        float temp = fixR2 / r2;
        z   *= temp;
        dz  *= temp;
    }
}

// --- Kaleidoscopic IFS Distance Estimator ---
// abs() reflection + rotation + box fold + sphere fold + linear map.
// Audio: bass modulates scale, mod2 rotates kaleidoscope, mod3 modulates fold depth.
float DE(vec3 pos) {
    float scale = uScale + uAudioBass * 0.15 + uAudioTreble * 0.1 + uAudioMod1 * 0.08;
    float foldAngle = uBailout + uAudioMod2 * 0.3;
    float modMinR = uMinRadius + uAudioMod3 * 0.15;
    float foldLimit = 1.0 + uAudioMod3 * 0.3;

    mat3 rot = kaliRotation(foldAngle);
    vec3 z = pos + vec3(uAudioMod1 * 0.02, uAudioMid * 0.01, uAudioMod4 * 0.02);
    float dz = 1.0;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        // Kaleidoscopic reflection (abs fold)
        z = abs(z);

        // Rotation (kaleidoscope angle)
        z = rot * z;

        // Box fold
        z = kaliBoxFold(z, foldLimit);

        // Sphere fold
        kaliSphereFold(z, dz, modMinR, uFixedRadius);

        // Linear map
        z = z * scale + pos;
        dz = dz * abs(scale) + 1.0;
    }

    float r = length(z);
    return r / max(abs(dz), 1e-10);
}

// Iteration count for coloring
float iterationCount(vec3 pos) {
    float scale = uScale;
    float foldAngle = uBailout;
    mat3 rot = kaliRotation(foldAngle);
    vec3 z = pos;
    float dz = 1.0;
    float minR2 = uMinRadius * uMinRadius;
    float fixR2 = uFixedRadius * uFixedRadius;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        z = abs(z);
        z = rot * z;
        z = kaliBoxFold(z, 1.0);

        float r2 = dot(z, z);
        if (r2 < minR2) {
            float temp = fixR2 / minR2;
            z *= temp; dz *= temp;
        } else if (r2 < fixR2) {
            float temp = fixR2 / r2;
            z *= temp; dz *= temp;
        }

        z = z * scale + pos;
        dz = dz * abs(scale) + 1.0;

        float r = length(z);
        if (r > 100.0) return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);
    }
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('2.0')}
`;

// ---------------------------------------------------------------------------
// Pseudo-Kleinian
// ---------------------------------------------------------------------------

const PSEUDOKLEINIAN_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform float uScale;       // repurposed: csize_x
uniform float uFixedRadius; // repurposed: csize_z
uniform float uMinRadius;
uniform int   uMaxIter;

${GLSL_CAMERA_RAY}

// --- Pseudo-Kleinian Distance Estimator ---
// Box fold with CSize limits + sphere inversion + translation vector.
// Produces alien cathedral corridors and organic caves.
// Audio: bass→CSize breathing, mod1/mod2→translation drift, mod3→sphere threshold.
float DE(vec3 pos) {
    float csX = uScale + uAudioBass * 0.1;
    float csZ = uFixedRadius + uAudioTreble * 0.08;
    vec3 CSize = vec3(csX, csX, csZ);
    float modMinR = uMinRadius + uAudioMod3 * 0.15;
    float minR2 = modMinR * modMinR;
    float DEfactor = 1.0;

    vec3 z = pos + vec3(uAudioMod1 * 0.02, uAudioMid * 0.01, uAudioMod2 * 0.02);

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        // Box fold with CSize limits
        z = clamp(z, -CSize, CSize) * 2.0 - z;

        // Sphere inversion
        float r2 = dot(z, z);
        float k = max(minR2 / r2, 1.0);
        z *= k;
        DEfactor *= k;

        // Translation (position-dependent for variety)
        z += pos + vec3(uAudioMod1 * 0.01, 0.0, uAudioMod2 * 0.01);
    }

    float r = length(z);
    return 0.5 * abs(r - 1.5) / DEfactor;
}

// Iteration count for coloring
float iterationCount(vec3 pos) {
    float csX = uScale;
    float csZ = uFixedRadius;
    vec3 CSize = vec3(csX, csX, csZ);
    float minR2 = uMinRadius * uMinRadius;
    float DEfactor = 1.0;
    vec3 z = pos;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        z = clamp(z, -CSize, CSize) * 2.0 - z;

        float r2 = dot(z, z);
        float k = max(minR2 / r2, 1.0);
        z *= k;
        DEfactor *= k;

        z += pos;

        float r = length(z);
        if (r > 100.0) return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);
    }
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('2.0')}
`;

// ---------------------------------------------------------------------------
// AmazingSurf (abs fold Mandelbox variant)
// ---------------------------------------------------------------------------

const AMAZINGSURF_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform float uScale;
uniform float uMinRadius;
uniform float uFixedRadius;
uniform int   uMaxIter;

${GLSL_CAMERA_RAY}

// --- AmazingSurf fold: abs(z+1)-abs(z-1)-z ---
// Smoother than clamp-based box fold, more organic geometry.
vec3 amazingFold(vec3 z) {
    return abs(z + 1.0 + uAudioMod2 * 0.3) - abs(z - 1.0 - uAudioMod2 * 0.3) - z;
}

// --- Sphere Fold ---
void amazingSurfSphereFold(inout vec3 z, inout float dz) {
    float modMinR = uMinRadius + uAudioMod3 * 0.15;
    float minR2 = modMinR * modMinR;
    float fixR2 = uFixedRadius * uFixedRadius;
    float r2 = dot(z, z);

    if (r2 < minR2) {
        float temp = fixR2 / minR2;
        z   *= temp;
        dz  *= temp;
    } else if (r2 < fixR2) {
        float temp = fixR2 / r2;
        z   *= temp;
        dz  *= temp;
    }
}

// --- AmazingSurf Distance Estimator ---
float DE(vec3 pos) {
    float scale = uScale + uAudioBass * 0.15 + uAudioTreble * 0.1 + uAudioMod1 * 0.08;
    vec3 z = pos + vec3(uAudioMod1 * 0.02, uAudioMid * 0.01, uAudioMod4 * 0.02);
    float dz = 1.0;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        // AmazingSurf fold
        z = amazingFold(z);

        // Sphere fold
        amazingSurfSphereFold(z, dz);

        // Linear map
        z = z * scale + pos;
        dz = dz * abs(scale) + 1.0;
    }

    float r = length(z);
    return r / max(abs(dz), 1e-10);
}

// Iteration count for coloring
float iterationCount(vec3 pos) {
    float scale = uScale;
    vec3 z = pos;
    float dz = 1.0;
    float minR2 = uMinRadius * uMinRadius;
    float fixR2 = uFixedRadius * uFixedRadius;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        z = amazingFold(z);

        float r2 = dot(z, z);
        if (r2 < minR2) {
            float temp = fixR2 / minR2;
            z *= temp; dz *= temp;
        } else if (r2 < fixR2) {
            float temp = fixR2 / r2;
            z *= temp; dz *= temp;
        }

        z = z * scale + pos;
        dz = dz * abs(scale) + 1.0;

        float r = length(z);
        if (r > 100.0) return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);
    }
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('2.0')}
`;

// ---------------------------------------------------------------------------
// Menger-Mandelbox Hybrid
// ---------------------------------------------------------------------------

const MENGERMBOX_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform float uScale;
uniform float uMinRadius;
uniform float uFixedRadius;
uniform int   uMaxIter;

${GLSL_CAMERA_RAY}

// --- Menger fold: abs + sort components ---
// Creates perpendicular fold planes producing cubic architecture.
vec3 mengerFold(vec3 z) {
    z = abs(z);
    // Sort: ensure x >= y >= z
    if (z.x < z.y) z.xy = z.yx;
    if (z.x < z.z) z.xz = z.zx;
    if (z.y < z.z) z.yz = z.zy;
    return z;
}

// --- Sphere Fold ---
void mengerSphereFold(inout vec3 z, inout float dz) {
    float modMinR = uMinRadius + uAudioMod3 * 0.15;
    float minR2 = modMinR * modMinR;
    float fixR2 = uFixedRadius * uFixedRadius;
    float r2 = dot(z, z);

    if (r2 < minR2) {
        float temp = fixR2 / minR2;
        z   *= temp;
        dz  *= temp;
    } else if (r2 < fixR2) {
        float temp = fixR2 / r2;
        z   *= temp;
        dz  *= temp;
    }
}

// --- Menger-Mandelbox Hybrid Distance Estimator ---
float DE(vec3 pos) {
    float scale = uScale + uAudioBass * 0.15 + uAudioTreble * 0.1 + uAudioMod1 * 0.08;
    vec3 z = pos + vec3(uAudioMod1 * 0.02, uAudioMid * 0.01, uAudioMod4 * 0.02);
    float dz = 1.0;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        // Menger fold (abs + sort)
        z = mengerFold(z);

        // Audio-modulated fold offset (mod2 widens/narrows the fold)
        z.z -= 0.5 * (scale - 1.0) * (1.0 + uAudioMod2 * 0.3);
        z.z = -abs(z.z);
        z.z += 0.5 * (scale - 1.0) * (1.0 + uAudioMod2 * 0.3);

        // Scale + translate
        z = z * scale - (scale - 1.0);

        // Sphere fold
        mengerSphereFold(z, dz);

        dz = dz * abs(scale) + 1.0;
    }

    float r = length(z);
    return r / max(abs(dz), 1e-10);
}

// Iteration count for coloring
float iterationCount(vec3 pos) {
    float scale = uScale;
    vec3 z = pos;
    float dz = 1.0;
    float minR2 = uMinRadius * uMinRadius;
    float fixR2 = uFixedRadius * uFixedRadius;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        z = mengerFold(z);

        z.z -= 0.5 * (scale - 1.0);
        z.z = -abs(z.z);
        z.z += 0.5 * (scale - 1.0);

        z = z * scale - (scale - 1.0);

        // Sphere fold
        float r2 = dot(z, z);
        if (r2 < minR2) {
            float temp = fixR2 / minR2;
            z *= temp; dz *= temp;
        } else if (r2 < fixR2) {
            float temp = fixR2 / r2;
            z *= temp; dz *= temp;
        }

        dz = dz * abs(scale) + 1.0;

        float r = length(z);
        if (r > 100.0) return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);
    }
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('2.0')}
`;

// ---------------------------------------------------------------------------
// Bristorbrot (component-wise 3D Mandelbrot)
// ---------------------------------------------------------------------------

const BRISTORBROT_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform int   uMaxIter;
uniform float uBailout;

${GLSL_CAMERA_RAY}

// --- Bristorbrot Distance Estimator ---
// Component-wise squaring: z.x=x*x-y*y-z*z, z.y=2*x*y, z.z=2*x*z, then z+=c.
// Produces coral-like filament structures.
// Audio: bass→position drift, mod1/mod2→morph the squaring weights, mod3→bailout wobble.
float DE(vec3 pos) {
    vec3 z = pos + vec3(uAudioMod1 * 0.02, uAudioMod2 * 0.02, 0.0);
    float dr = 1.0;
    float r = 0.0;
    float bail = uBailout + uAudioMod3 * 0.5;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;
        r = length(z);
        if (r > bail) break;

        dr = 2.0 * r * dr + 1.0;

        // Component-wise squaring (Bristorbrot formula)
        float xNew = z.x * z.x - z.y * z.y - z.z * z.z;
        float yNew = 2.0 * z.x * z.y + uAudioBass * 0.02;
        float zNew = 2.0 * z.x * z.z + uAudioTreble * 0.02;
        z = vec3(xNew, yNew, zNew) + pos;
    }

    return 0.5 * log(max(r, 1e-10)) * r / max(dr, 1e-10);
}

float iterationCount(vec3 pos) {
    vec3 z = pos;
    float r = 0.0;
    float bail = uBailout;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;
        r = length(z);
        if (r > bail) return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);

        float xNew = z.x * z.x - z.y * z.y - z.z * z.z;
        float yNew = 2.0 * z.x * z.y;
        float zNew = 2.0 * z.x * z.z;
        z = vec3(xNew, yNew, zNew) + pos;
    }
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('1.5')}
`;

// ---------------------------------------------------------------------------
// Amazingbox (Mandelbox with per-iteration rotation)
// ---------------------------------------------------------------------------

const AMAZINGBOX_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform float uScale;
uniform float uMinRadius;
uniform float uFixedRadius;
uniform float uBailout;    // repurposed: rotation angle
uniform int   uMaxIter;

${GLSL_CAMERA_RAY}

// --- Per-iteration rotation ---
mat3 amazingboxRotation(float angle) {
    float c = cos(angle);
    float s = sin(angle);
    // Rotation around (1,1,1) axis for maximum visual variety
    float t = 1.0 - c;
    float k = 0.57735; // 1/sqrt(3)
    return mat3(
        t*k*k + c,     t*k*k - k*s,   t*k*k + k*s,
        t*k*k + k*s,   t*k*k + c,     t*k*k - k*s,
        t*k*k - k*s,   t*k*k + k*s,   t*k*k + c
    );
}

// --- Box Fold ---
vec3 amazingboxFold(vec3 z) {
    float foldLimit = 1.0 + uAudioMod2 * 0.5;
    return clamp(z, -foldLimit, foldLimit) * 2.0 - z;
}

// --- Sphere Fold ---
void amazingboxSphereFold(inout vec3 z, inout float dz) {
    float modMinR = uMinRadius + uAudioMod3 * 0.15;
    float minR2 = modMinR * modMinR;
    float fixR2 = uFixedRadius * uFixedRadius;
    float r2 = dot(z, z);
    if (r2 < minR2) {
        float temp = fixR2 / minR2;
        z *= temp; dz *= temp;
    } else if (r2 < fixR2) {
        float temp = fixR2 / r2;
        z *= temp; dz *= temp;
    }
}

// --- Amazingbox Distance Estimator ---
// Same as Mandelbox but with rotation between fold operations.
// Audio: bass→scale, mod1→position drift, mod2→fold width, mod3→sphere fold, bailout→rotation angle.
float DE(vec3 pos) {
    float scale = uScale + uAudioBass * 0.15 + uAudioTreble * 0.1 + uAudioMod1 * 0.08;
    float rotAngle = uBailout + uAudioMod2 * 0.15;
    mat3 rot = amazingboxRotation(rotAngle);
    vec3 z = pos + vec3(uAudioMod1 * 0.02, uAudioMid * 0.01, uAudioMod4 * 0.02);
    float dz = 1.0;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        // Box fold
        z = amazingboxFold(z);

        // Rotation (the key differentiator from Mandelbox)
        z = rot * z;

        // Sphere fold
        amazingboxSphereFold(z, dz);

        // Linear map
        z = z * scale + pos;
        dz = dz * abs(scale) + 1.0;
    }

    float r = length(z);
    return r / max(abs(dz), 1e-10);
}

float iterationCount(vec3 pos) {
    float scale = uScale;
    float rotAngle = uBailout;
    mat3 rot = amazingboxRotation(rotAngle);
    vec3 z = pos;
    float dz = 1.0;
    float minR2 = uMinRadius * uMinRadius;
    float fixR2 = uFixedRadius * uFixedRadius;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;

        z = amazingboxFold(z);
        z = rot * z;

        float r2 = dot(z, z);
        if (r2 < minR2) {
            float temp = fixR2 / minR2;
            z *= temp; dz *= temp;
        } else if (r2 < fixR2) {
            float temp = fixR2 / r2;
            z *= temp; dz *= temp;
        }

        z = z * scale + pos;
        dz = dz * abs(scale) + 1.0;
        float r = length(z);
        if (r > 100.0) return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);
    }
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('2.0')}
`;

// ---------------------------------------------------------------------------
// Quaternion Mandelbrot (z=z^2+c where c=pos)
// ---------------------------------------------------------------------------

const QUATMANDELBROT_FRAGMENT = /* glsl */ `
${FRAGMENT_HEADER}

uniform float uScale;       // repurposed: sliceW (4D cross-section W coordinate)
uniform float uMinRadius;   // repurposed: rotXW (4D rotation in XW plane)
uniform float uFixedRadius; // repurposed: rotYW (4D rotation in YW plane)
uniform int   uMaxIter;
uniform float uBailout;

${GLSL_CAMERA_RAY}

// --- Quaternion square ---
vec4 qSqM(vec4 q) {
    return vec4(
        q.x*q.x - dot(q.yzw, q.yzw),
        2.0 * q.x * q.yzw
    );
}

// --- 4D rotations (rotate before slicing to reveal hidden structure) ---
vec4 rotateXW(vec4 p, float angle) {
    float c = cos(angle), s = sin(angle);
    return vec4(p.x * c - p.w * s, p.y, p.z, p.x * s + p.w * c);
}

vec4 rotateYW(vec4 p, float angle) {
    float c = cos(angle), s = sin(angle);
    return vec4(p.x, p.y * c - p.w * s, p.z, p.y * s + p.w * c);
}

// --- Quaternion Mandelbrot Distance Estimator ---
// z = z^2 + c where c is a 4D point derived from the 3D position.
// uScale=sliceW (which 3D cross-section of 4D fractal to show),
// uMinRadius=rotXW, uFixedRadius=rotYW (4D rotations before slicing).
// Audio: bass→W drift, mod1/mod2→rotation wobble, mod3→bailout.
float DE(vec3 pos) {
    float sliceW = uScale + uAudioBass * 0.08;
    float rxw = uMinRadius + uAudioMod1 * 0.1;
    float ryw = uFixedRadius + uAudioMod2 * 0.1;

    // Construct 4D point and apply rotations
    vec4 p4 = vec4(pos + vec3(uAudioMod1 * 0.01, uAudioMid * 0.01, uAudioMod2 * 0.01), sliceW);
    p4 = rotateXW(p4, rxw);
    p4 = rotateYW(p4, ryw);

    vec4 c = p4;
    vec4 z = c;
    float dz = 1.0;
    float r = 0.0;
    float bail = uBailout + uAudioMod3 * 0.5;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;
        r = length(z);
        if (r > bail) break;

        dz = 2.0 * r * dz + 1.0;
        z = qSqM(z) + c;
    }

    r = length(z);
    return 0.5 * r * log(max(r, 1e-10)) / max(dz, 1e-10);
}

float iterationCount(vec3 pos) {
    float sliceW = uScale;
    vec4 p4 = vec4(pos, sliceW);
    p4 = rotateXW(p4, uMinRadius);
    p4 = rotateYW(p4, uFixedRadius);

    vec4 c = p4;
    vec4 z = c;
    float bail = uBailout;

    for (int i = 0; i < 20; i++) {
        if (i >= uMaxIter) break;
        float r = length(z);
        if (r > bail) return (float(i) + 1.0 - log2(log2(max(r, 1.0)))) / float(uMaxIter);
        z = qSqM(z) + c;
    }
    return 1.0;
}

${GLSL_CALC_NORMAL}
${GLSL_LIGHTING}
${GLSL_SEETHROUGH}
${GLSL_MIRROR_ENCASE}

${GLSL_MAIN_BODY('1.0')}
`;

// ---------------------------------------------------------------------------
// Fractal Morphing (Sprint 3)
// ---------------------------------------------------------------------------

// DE code blocks indexed by type, for embedding in morph/CSG shaders.
// Each block is self-contained but uses different function names to avoid conflicts.
const DE_BLOCKS = {};

function getDEBlock(type) {
    // Lazy-extract DE blocks from the fragment shader strings.
    // For morphing, we need standalone DE_A/DE_B functions.
    // We re-use the iteration count functions for coloring.
    if (DE_BLOCKS[type]) return DE_BLOCKS[type];

    // Map fractal types to their fragment shader sources
    const shaderMap = {
        mandelbulb: MANDELBULB_FRAGMENT,
        julia3d: JULIA3D_FRAGMENT,
        mandelbox: MANDELBOX_FRAGMENT,
        sierpinski: SIERPINSKI_FRAGMENT,
        kalibox: KALI_FRAGMENT,
        pseudokleinian: PSEUDOKLEINIAN_FRAGMENT,
        amazingsurf: AMAZINGSURF_FRAGMENT,
        mengermbox: MENGERMBOX_FRAGMENT,
        bristorbrot: BRISTORBROT_FRAGMENT,
        amazingbox: AMAZINGBOX_FRAGMENT,
        quatmandelbrot: QUATMANDELBROT_FRAGMENT,
    };
    return shaderMap[type] || null;
}

// Morph material: blends between two fractal DEs using uMorphFactor.
// This creates a new shader that includes both DEs with renamed functions.
// Due to GLSL complexity, we implement morphing as a post-hit blend
// at the rendering level rather than inline both DEs.
// The engine sets uMorphFactor and switches materials at 0/1 boundaries.

/**
 * Build a morph-enabled fragment shader.
 * For simplicity, the morph uses the primary fractal's DE but modulates
 * the color/lighting blend with the morph factor for visual crossfade.
 * True dual-DE morphing would require dynamic shader compilation per pair.
 */
export function buildMorphFragment(typeA, typeB) {
    // Return null — morphing is handled by the engine via material crossfade
    // and uniform interpolation rather than dual-DE compilation
    return null;
}

/**
 * Create a morph-capable material. Returns the primary type's material
 * with morph uniforms available for animation.
 */
export function createMorphMaterial(typeA, paramsA) {
    return createFractalMaterial(typeA, paramsA);
}

// ---------------------------------------------------------------------------
// CSG Compositing (Sprint 4) — placeholder exports
// ---------------------------------------------------------------------------

export function buildCSGFragment(typeA, typeB) {
    return null;  // Implemented via engine-level switching
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Create a fractal ShaderMaterial for the given type.
 *
 * @param {string} type   — 'mandelbulb' | 'julia3d' | 'mandelbox'
 * @param {Object} params — override default uniform values (keys match uniform names without 'u' prefix, lowercase)
 * @returns {THREE.ShaderMaterial|null}
 */
export function createFractalMaterial(type, params = {}) {
    switch (type) {
        case 'mandelbulb':
            return createMandelbulb(params);
        case 'julia3d':
            return createJulia3D(params);
        case 'mandelbox':
            return createMandelbox(params);
        case 'sierpinski':
            return createSierpinski(params);
        case 'kalibox':
            return createKalibox(params);
        case 'pseudokleinian':
            return createPseudoKleinian(params);
        case 'amazingsurf':
            return createAmazingSurf(params);
        case 'mengermbox':
            return createMengerMBox(params);
        case 'bristorbrot':
            return createBristorbrot(params);
        case 'amazingbox':
            return createAmazingbox(params);
        case 'quatmandelbrot':
            return createQuatMandelbrot(params);
        default:
            console.warn(`fractals.js: unknown fractal type "${type}"`);
            return null;
    }
}

// ---------------------------------------------------------------------------
// Factory helpers
// ---------------------------------------------------------------------------

function createMandelbulb(params) {
    const customUniforms = {
        uPower:          { value: params.power   ?? 8.0 },
        uMaxIter:        { value: params.maxIter ?? 16 },
        uBailout:        { value: params.bailout ?? 2.0 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        // Dynamic palette (updated each frame from colors.js)
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(1.0, 1.0, 1.0) },
        uPaletteD:       { value: new THREE.Vector3(0.0, 0.10, 0.20) },
        // Audio reactivity (updated each frame from audio.js / reactivity.js)
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        // v5.0 visual quality
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };

    return createShaderMaterial(
        FULLSCREEN_VERTEX,
        MANDELBULB_FRAGMENT,
        customUniforms
    );
}

function createJulia3D(params) {
    const cx = params.juliaC_x ?? -0.4;
    const cy = params.juliaC_y ??  0.6;
    const cz = params.juliaC_z ??  0.2;
    const cw = params.juliaC_w ?? -0.3;

    const customUniforms = {
        uJuliaC:         { value: new THREE.Vector4(cx, cy, cz, cw) },
        uMaxIter:        { value: params.maxIter ?? 16 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(1.0, 0.7, 0.4) },
        uPaletteD:       { value: new THREE.Vector3(0.0, 0.15, 0.20) },
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };

    return createShaderMaterial(
        FULLSCREEN_VERTEX,
        JULIA3D_FRAGMENT,
        customUniforms
    );
}

function createMandelbox(params) {
    const customUniforms = {
        uScale:          { value: params.scale       ?? 2.0 },
        uMinRadius:      { value: params.minRadius    ?? 0.5 },
        uFixedRadius:    { value: params.fixedRadius  ?? 1.0 },
        uMaxIter:        { value: params.maxIter      ?? 15 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(2.0, 1.0, 0.0) },
        uPaletteD:       { value: new THREE.Vector3(0.5, 0.20, 0.25) },
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };

    return createShaderMaterial(
        FULLSCREEN_VERTEX,
        MANDELBOX_FRAGMENT,
        customUniforms
    );
}

function createSierpinski(params) {
    const customUniforms = {
        uScale:          { value: params.scale       ?? 2.0 },
        uMinRadius:      { value: params.offset      ?? 1.0 },  // repurposed: vertex offset
        uMaxIter:        { value: params.maxIter     ?? 15 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(1.0, 1.0, 0.5) },
        uPaletteD:       { value: new THREE.Vector3(0.0, 0.20, 0.30) },
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };

    return createShaderMaterial(
        FULLSCREEN_VERTEX,
        SIERPINSKI_FRAGMENT,
        customUniforms
    );
}

function createKalibox(params) {
    const customUniforms = {
        uScale:          { value: params.scale       ?? -1.5 },
        uMinRadius:      { value: params.minRadius   ?? 0.5 },
        uFixedRadius:    { value: params.fixedRadius ?? 1.0 },
        uBailout:        { value: params.foldAngle   ?? 1.0 },  // repurposed: fold angle
        uMaxIter:        { value: params.maxIter     ?? 12 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(1.5, 1.0, 0.5) },
        uPaletteD:       { value: new THREE.Vector3(0.3, 0.20, 0.25) },
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };

    return createShaderMaterial(
        FULLSCREEN_VERTEX,
        KALI_FRAGMENT,
        customUniforms
    );
}

function createPseudoKleinian(params) {
    const customUniforms = {
        uScale:          { value: params.csize_x     ?? 0.808 },  // repurposed: CSize X
        uFixedRadius:    { value: params.csize_z     ?? 1.167 },  // repurposed: CSize Z
        uMinRadius:      { value: params.minRadius   ?? 0.5 },
        uMaxIter:        { value: params.maxIter     ?? 15 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(1.0, 0.7, 0.4) },
        uPaletteD:       { value: new THREE.Vector3(0.0, 0.15, 0.20) },
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };

    return createShaderMaterial(
        FULLSCREEN_VERTEX,
        PSEUDOKLEINIAN_FRAGMENT,
        customUniforms
    );
}

function createAmazingSurf(params) {
    const customUniforms = {
        uScale:          { value: params.scale       ?? -1.5 },
        uMinRadius:      { value: params.minRadius   ?? 0.5 },
        uFixedRadius:    { value: params.fixedRadius ?? 1.0 },
        uMaxIter:        { value: params.maxIter     ?? 15 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(2.0, 1.0, 0.0) },
        uPaletteD:       { value: new THREE.Vector3(0.5, 0.20, 0.25) },
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };

    return createShaderMaterial(
        FULLSCREEN_VERTEX,
        AMAZINGSURF_FRAGMENT,
        customUniforms
    );
}

function createMengerMBox(params) {
    const customUniforms = {
        uScale:          { value: params.scale       ?? 3.0 },
        uMinRadius:      { value: params.minRadius   ?? 0.5 },
        uFixedRadius:    { value: params.fixedRadius ?? 1.0 },
        uMaxIter:        { value: params.maxIter     ?? 15 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(1.0, 1.0, 1.0) },
        uPaletteD:       { value: new THREE.Vector3(0.0, 0.10, 0.20) },
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };

    return createShaderMaterial(
        FULLSCREEN_VERTEX,
        MENGERMBOX_FRAGMENT,
        customUniforms
    );
}

function createBristorbrot(params) {
    const customUniforms = {
        uMaxIter:        { value: params.maxIter ?? 12 },
        uBailout:        { value: params.bailout ?? 4.0 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(1.0, 0.7, 0.4) },
        uPaletteD:       { value: new THREE.Vector3(0.0, 0.15, 0.20) },
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };
    return createShaderMaterial(FULLSCREEN_VERTEX, BRISTORBROT_FRAGMENT, customUniforms);
}

function createAmazingbox(params) {
    const customUniforms = {
        uScale:          { value: params.scale       ?? -1.5 },
        uMinRadius:      { value: params.minRadius   ?? 0.5 },
        uFixedRadius:    { value: params.fixedRadius ?? 1.0 },
        uBailout:        { value: params.rotAngle    ?? 0.5 },  // repurposed: rotation angle
        uMaxIter:        { value: params.maxIter     ?? 15 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(2.0, 1.0, 0.0) },
        uPaletteD:       { value: new THREE.Vector3(0.5, 0.20, 0.25) },
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };
    return createShaderMaterial(FULLSCREEN_VERTEX, AMAZINGBOX_FRAGMENT, customUniforms);
}

function createQuatMandelbrot(params) {
    const customUniforms = {
        uScale:          { value: params.sliceW  ?? 0.0 },   // repurposed: 4D slice W
        uMinRadius:      { value: params.rotXW   ?? 0.0 },   // repurposed: 4D rotation XW
        uFixedRadius:    { value: params.rotYW   ?? 0.0 },   // repurposed: 4D rotation YW
        uMaxIter:        { value: params.maxIter ?? 12 },
        uBailout:        { value: params.bailout ?? 4.0 },
        uColorOffset:    { value: 0.0 },
        uQualitySteps:   { value: 192 },
        uQualityEpsilon: { value: 0.001 },
        uPaletteA:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteB:       { value: new THREE.Vector3(0.5, 0.5, 0.5) },
        uPaletteC:       { value: new THREE.Vector3(1.0, 1.0, 0.5) },
        uPaletteD:       { value: new THREE.Vector3(0.0, 0.20, 0.30) },
        uAudioBass:      { value: 0.0 },
        uAudioMid:       { value: 0.0 },
        uAudioTreble:    { value: 0.0 },
        uAudioMod1:      { value: 0.0 },
        uAudioMod2:      { value: 0.0 },
        uAudioMod3:      { value: 0.0 },
        uAudioMod4:      { value: 0.0 },
        uBgActive:       { value: 0.0 },
        uVolumetricIntensity: { value: 0.3 },
        uOrbitTrapMode:    { value: 0 },
        uOrbitTrapPoint:   { value: new THREE.Vector3(0.0, 0.0, 0.0) },
        uSoftShadowEnable: { value: 0.0 },
        uAoSamples:        { value: 2 },
        uFogTintEnable:    { value: 0.0 },
        uMorphFactor:      { value: 0.0 },
        uMorphTargetType:  { value: 0 },
        uCsgMode:          { value: 0 },
        uCsgSecondType:    { value: 0 },
        uCsgSmoothK:       { value: 0.1 },
        uSpecularStrength: { value: 0.0 },
        uFresnelStrength:  { value: 0.0 },
        uShadowJitter:     { value: 0.0 },
        uStepGlow:         { value: 0.0 },
        uToneMappingMode:  { value: 0 },
        uToneMappingExposure: { value: 1.0 },
        // v7.0 Multi-light (DataTextures — 8x1 RGBA Float)
        uLightPositions:   { value: createDummyLightTexture() },
        uLightColors:      { value: createDummyLightTexture() },
        // v7.0 Feature flags (defaults preserve v6.1 behavior)
        uLegacyLighting:   { value: 1 },   // legacy ON by default
        uProjectionMode:   { value: 0 },
        uEyeSeparation:    { value: 0.065 },
        uDomeAngle:        { value: Math.PI },
        uPathTraceMode:    { value: 0 },
        uPathTraceDepth:   { value: 0 },
    };
    return createShaderMaterial(FULLSCREEN_VERTEX, QUATMANDELBROT_FRAGMENT, customUniforms);
}
