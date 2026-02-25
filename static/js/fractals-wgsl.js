/**
 * fractals-wgsl.js — WGSL translations of the 3 GPU fractal shaders.
 *
 * Provides compute shader versions that write to a storage texture.
 * Each fractal (Mandelbulb, Julia3D, Mandelbox) shares the same uniform
 * buffer layout and rendering pipeline (palette, lighting, raymarching).
 *
 * Used when WebGPU is available; WebGL GLSL path remains the fallback.
 */

// ---------------------------------------------------------------------------
// Uniform buffer layout (std140-compatible, matches GLSL uniforms)
// ---------------------------------------------------------------------------

export const UNIFORM_BUFFER_SIZE = 256; // bytes, padded to 256 alignment

// ---------------------------------------------------------------------------
// v7.0 Wave 0A — Second UBO + Micro-UBO structs
// ---------------------------------------------------------------------------

/**
 * LightUniforms WGSL struct (256 bytes).
 * 8 lights × 8 floats each: pos(vec3f) + intensity(f32) + color(vec3f) + phase(f32).
 * Exported for reuse by adaptive-tiles.js and future lights.js module.
 */
export const WGSL_LIGHT_STRUCT = /* wgsl */ `
struct Light {
    pos: vec3f,
    intensity: f32,
    color: vec3f,
    phase: f32,
};

struct LightUniforms {
    lights: array<Light, 8>,
};
`;

/**
 * FeatureUniforms WGSL struct (32 bytes).
 * 8 × f32/i32 slots for projection mode, stereo, path-trace, and legacy flags.
 * Exported for reuse by projection.js, compositor.js, and adaptive-tiles.js.
 */
export const WGSL_FEATURE_STRUCT = /* wgsl */ `
struct FeatureUniforms {
    projectionMode: i32,    // 0=perspective, 1=equirect, 2=fisheye, 3=stereoL, 4=stereoR
    eyeSeparation: f32,     // stereo eye offset
    domeAngle: f32,         // fisheye dome angle in radians
    pathTraceMode: i32,     // 0=off, 1=enabled
    pathTraceDepth: i32,    // 0=off, 1=one bounce
    legacyLighting: i32,    // 1=use original single light, 0=use multi-light
    _reserved0: f32,
    _reserved1: f32,
};
`;

export const WGSL_UNIFORM_STRUCT = /* wgsl */ `
struct Uniforms {
    time: f32,
    colorOffset: f32,
    resolution: vec2f,
    cameraPos: vec3f,
    focalLength: f32,
    cameraTarget: vec3f,
    volumetricIntensity: f32,
    paletteA: vec3f,
    qualitySteps: i32,
    paletteB: vec3f,
    qualityEpsilon: f32,
    paletteC: vec3f,
    audioBass: f32,
    paletteD: vec3f,
    audioMid: f32,
    audioTreble: f32,
    audioMod1: f32,
    audioMod2: f32,
    audioMod3: f32,
    audioMod4: f32,
    // Fractal-specific params
    power: f32,
    maxIter: i32,
    bailout: f32,
    scale: f32,
    minRadius: f32,
    fixedRadius: f32,
    _pad0: f32,
    juliaC: vec4f,
    // Visual quality (v4.0) — layout: vec3f first to satisfy 16-byte alignment
    orbitTrapPoint: vec3f,     // slots 44-46 (aligned to 16 bytes at offset 176)
    orbitTrapMode: i32,        // slot 47 (fills vec3f's 4th slot)
    softShadowEnable: f32,     // slot 48
    aoSamples: i32,            // slot 49
    fogTintEnable: f32,        // slot 50
    // Morph (v4.0 Sprint 3)
    morphFactor: f32,          // slot 51
    morphTargetType: i32,      // slot 52
    // CSG (v4.0 Sprint 4)
    csgMode: i32,              // slot 53
    csgSecondType: i32,        // slot 54
    csgSmoothK: f32,           // slot 55
    _pad1: f32,                // slot 56
    // v5.0 Visual Quality
    specularStrength: f32,     // slot 57
    fresnelStrength: f32,      // slot 58
    shadowJitter: f32,         // slot 59
    stepGlow: f32,             // slot 60
    toneMappingMode: i32,      // slot 61
    toneMappingExposure: f32,  // slot 62
    _pad2: f32,                // slot 63
};

// v7.0 Wave 0A — Light and Feature structs (defined before use in shaders)
${WGSL_LIGHT_STRUCT}
${WGSL_FEATURE_STRUCT}

// v7.0: Output is rgba16float — HDR values survive to Three.js post-processing chain (GLSL path)
// WGSL path is self-contained: tone mapping + gamma applied in-shader before textureStore
// This means WGSL output is already display-ready LDR despite the rgba16float format
// The wider format prevents banding in the tone mapping curve itself
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var outputTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> lights: LightUniforms;
@group(0) @binding(3) var<uniform> features: FeatureUniforms;
`;

// ---------------------------------------------------------------------------
// Shared WGSL utility functions (palette, camera ray, lighting, normals)
// ---------------------------------------------------------------------------

export const WGSL_UTILS = /* wgsl */ `
const MAX_STEPS: i32 = 512;
const MAX_DIST: f32 = 200.0;
const SEE_THRU_DIST: f32 = 0.8;
const SEE_THRU_SKIP: f32 = 0.01;
const ENCASE_RADIUS: f32 = 3.0;
const REFL_STEPS: i32 = 96;
const REFL_MAX_DIST: f32 = 8.0;

fn palette(t: f32, a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> vec3f {
    return a + b * cos(6.28318 * (c * t + d));
}

fn getRayDir(uv: vec2f, ro: vec3f, lookAt: vec3f) -> vec3f {
    let forward = normalize(lookAt - ro);
    let right = normalize(cross(forward, vec3f(0.0, 1.0, 0.0)));
    let up = cross(right, forward);
    return normalize(forward * u.focalLength + right * uv.x + up * uv.y);
}

// v7.0: Multi-projection ray generation
// Reads features.projectionMode / eyeSeparation / domeAngle from FeatureUniforms @binding(3).
// getRayDir is kept for backward-compat use by encaseReflection and stereo fallback.
fn getProjectedRay(uv: vec2f, ro: vec3f, lookAt: vec3f) -> vec3f {
    if (features.projectionMode == 0) {
        // Perspective (default)
        return getRayDir(uv, ro, lookAt);
    }

    let forward = normalize(lookAt - ro);
    let right   = normalize(cross(forward, vec3f(0.0, 1.0, 0.0)));
    let up      = cross(right, forward);

    if (features.projectionMode == 1) {
        // Equirectangular (360 panorama)
        let theta = uv.x * 3.14159265;   // longitude: -PI..PI
        let phi   = uv.y * 1.5707963;    // latitude:  -PI/2..PI/2
        let dir = vec3f(
            cos(phi) * sin(theta),
            sin(phi),
            cos(phi) * cos(theta)
        );
        return normalize(right * dir.x + up * dir.y + forward * dir.z);
    }

    if (features.projectionMode == 2) {
        // Fisheye / Dome projection
        let r = length(uv);
        if (r > 1.0) { return forward; }  // outside dome circle
        let angle  = r * features.domeAngle;
        let uvNorm = select(vec2f(0.0), uv / r, r > 0.001);
        let dir    = forward * cos(angle) +
                     (right * uvNorm.x + up * uvNorm.y) * sin(angle);
        return normalize(dir);
    }

    // Stereo (3=left, 4=right) or unrecognised: perspective ray from offset ro
    // (caller has already applied the eye offset to ro)
    return getRayDir(uv, ro, lookAt);
}

fn calcNormal(p: vec3f) -> vec3f {
    let e = vec2f(0.001, 0.0);
    return normalize(vec3f(
        DE(p + e.xyy) - DE(p - e.xyy),
        DE(p + e.yxy) - DE(p - e.yxy),
        DE(p + e.yyx) - DE(p - e.yyx)
    ));
}

// Hash for shadow jitter (per-pixel + per-frame)
fn shadowHash(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031 + u.shadowJitter);
    p3 += dot(p3, vec3f(p3.y, p3.z, p3.x) + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn softShadow(ro: vec3f, rd: vec3f, mint: f32, maxt: f32, k: f32, fragCoord: vec2f) -> f32 {
    var res: f32 = 1.0;
    var t: f32 = mint;
    // Per-pixel jitter to break penumbra banding
    t += shadowHash(fragCoord) * 0.02;
    for (var i: i32 = 0; i < 32; i++) {
        if (t > maxt) { break; }
        let d = DE(ro + rd * t);
        if (d < 0.001) { return 0.0; }
        res = min(res, k * d / t);
        t += clamp(d, 0.02, 0.2);
    }
    return clamp(res, 0.0, 1.0);
}

// --- v7.0 Path Tracing Utilities ---

fn halton(idx: i32, base: i32) -> f32 {
    var f: f32 = 1.0;
    var r: f32 = 0.0;
    var i: i32 = idx;
    for (var j: i32 = 0; j < 20; j++) {
        if (i <= 0) { break; }
        f /= f32(base);
        r += f * f32(i - (i / base) * base);
        i /= base;
    }
    return r;
}

fn halton2D(seed: i32) -> vec2f {
    return vec2f(halton(seed, 2), halton(seed, 3));
}

fn cosineSampleHemisphere(normal: vec3f, rand: vec2f) -> vec3f {
    let r = sqrt(rand.x);
    let theta = 6.28318 * rand.y;
    let x = r * cos(theta);
    let y = r * sin(theta);
    let z = sqrt(max(0.0, 1.0 - rand.x));

    let tangent = normalize(cross(normal, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(normal.y) >= 0.9)));
    let bitangent = cross(normal, tangent);

    return normalize(tangent * x + bitangent * y + normal * z);
}

fn getLighting(p: vec3f, n: vec3f, rd: vec3f, baseColor: vec3f, fragCoord: vec2f) -> vec3f {
    // v7.0: Legacy single-light fallback (preserves v6.1 look when features.legacyLighting == 1)
    if (features.legacyLighting == 1) {
        // --- Original single-light code (v6.1, pixel-identical) ---
        let lightDir = normalize(vec3f(0.8, 0.9, -0.6));
        let diff = max(dot(n, lightDir), 0.0);
        let headlight = max(dot(n, -rd), 0.0);
        let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);

        // Adaptive hemisphere AO
        var ao: f32 = 0.0;
        if (u.aoSamples >= 5) {
            // 5 directions (normal + 4 at 45deg) x 3 radii = 15 DE calls
            let tangent = normalize(cross(n, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) >= 0.9)));
            let bitangent = cross(n, tangent);
            let d0 = n;
            let d1 = normalize(n + tangent * 0.7);
            let d2 = normalize(n - tangent * 0.7);
            let d3 = normalize(n + bitangent * 0.7);
            let d4 = normalize(n - bitangent * 0.7);
            let r0: f32 = 0.02; let r1: f32 = 0.1; let r2: f32 = 0.35;
            // Direction 0
            ao += (r0 - DE(p + d0 * r0)) / r0; ao += (r1 - DE(p + d0 * r1)) / r1; ao += (r2 - DE(p + d0 * r2)) / r2;
            // Direction 1
            ao += (r0 - DE(p + d1 * r0)) / r0; ao += (r1 - DE(p + d1 * r1)) / r1; ao += (r2 - DE(p + d1 * r2)) / r2;
            // Direction 2
            ao += (r0 - DE(p + d2 * r0)) / r0; ao += (r1 - DE(p + d2 * r1)) / r1; ao += (r2 - DE(p + d2 * r2)) / r2;
            // Direction 3
            ao += (r0 - DE(p + d3 * r0)) / r0; ao += (r1 - DE(p + d3 * r1)) / r1; ao += (r2 - DE(p + d3 * r2)) / r2;
            // Direction 4
            ao += (r0 - DE(p + d4 * r0)) / r0; ao += (r1 - DE(p + d4 * r1)) / r1; ao += (r2 - DE(p + d4 * r2)) / r2;
            ao = 1.0 - clamp(ao / 15.0, 0.0, 1.0);
        } else {
            let aoStep: f32 = 0.05;
            for (var i: i32 = 1; i <= 2; i++) {
                let fi = f32(i);
                let expected = fi * aoStep;
                let actual = DE(p + n * expected);
                ao += (expected - actual) / expected;
            }
            ao = 1.0 - clamp(ao * 0.5, 0.0, 1.0);
        }

        // Soft shadows
        var shadow: f32 = 1.0;
        if (u.softShadowEnable > 0.001) {
            shadow = softShadow(p + n * 0.01, lightDir, 0.02, 10.0, 8.0 / u.softShadowEnable, fragCoord);
            shadow = mix(1.0, shadow, 0.7);
        }

        let ambient = vec3f(0.15, 0.12, 0.18);
        var col = baseColor * (ambient
            + diff * vec3f(1.0, 0.95, 0.9) * 0.6 * shadow
            + headlight * vec3f(0.9, 0.9, 1.0) * 0.5);
        col += rim * vec3f(0.2, 0.3, 0.6) * 0.4;
        col *= ao;

        // Blinn-Phong specular
        if (u.specularStrength > 0.001) {
            let halfVec = normalize(lightDir - rd);
            let spec = pow(max(dot(n, halfVec), 0.0), 32.0) * u.specularStrength * shadow;
            col += vec3f(1.0, 0.97, 0.9) * spec;
        }

        // Palette-tinted Fresnel rim glow
        if (u.fresnelStrength > 0.001) {
            let fresnel = pow(1.0 - max(dot(n, -rd), 0.0), 4.0) * u.fresnelStrength;
            col += baseColor * fresnel;
        }

        return col;
    }

    // --- v7.0 Multi-light path ---
    // (active only when features.legacyLighting == 0, set by lights.js when enabled)

    // AO (shared — computed once regardless of light count)
    var ao: f32 = 0.0;
    if (u.aoSamples >= 5) {
        // 5 directions (normal + 4 at 45deg) x 3 radii = 15 DE calls
        let tangent = normalize(cross(n, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) >= 0.9)));
        let bitangent = cross(n, tangent);
        let d0 = n;
        let d1 = normalize(n + tangent * 0.7);
        let d2 = normalize(n - tangent * 0.7);
        let d3 = normalize(n + bitangent * 0.7);
        let d4 = normalize(n - bitangent * 0.7);
        let r0: f32 = 0.02; let r1: f32 = 0.1; let r2: f32 = 0.35;
        // Direction 0
        ao += (r0 - DE(p + d0 * r0)) / r0; ao += (r1 - DE(p + d0 * r1)) / r1; ao += (r2 - DE(p + d0 * r2)) / r2;
        // Direction 1
        ao += (r0 - DE(p + d1 * r0)) / r0; ao += (r1 - DE(p + d1 * r1)) / r1; ao += (r2 - DE(p + d1 * r2)) / r2;
        // Direction 2
        ao += (r0 - DE(p + d2 * r0)) / r0; ao += (r1 - DE(p + d2 * r1)) / r1; ao += (r2 - DE(p + d2 * r2)) / r2;
        // Direction 3
        ao += (r0 - DE(p + d3 * r0)) / r0; ao += (r1 - DE(p + d3 * r1)) / r1; ao += (r2 - DE(p + d3 * r2)) / r2;
        // Direction 4
        ao += (r0 - DE(p + d4 * r0)) / r0; ao += (r1 - DE(p + d4 * r1)) / r1; ao += (r2 - DE(p + d4 * r2)) / r2;
        ao = 1.0 - clamp(ao / 15.0, 0.0, 1.0);
    } else {
        let aoStep: f32 = 0.05;
        for (var i: i32 = 1; i <= 2; i++) {
            let fi = f32(i);
            let expected = fi * aoStep;
            let actual = DE(p + n * expected);
            ao += (expected - actual) / expected;
        }
        ao = 1.0 - clamp(ao * 0.5, 0.0, 1.0);
    }

    // Accumulate light contributions
    let ambient = vec3f(0.05, 0.04, 0.06);
    var col = baseColor * ambient;

    // Headlight from camera (always active)
    let headlight = max(dot(n, -rd), 0.0);
    col += baseColor * headlight * vec3f(0.3, 0.3, 0.35) * 0.25;

    // 8-light loop: each light is a point light with position, intensity, and color
    for (var i: i32 = 0; i < 8; i++) {
        let lightIntensity = lights.lights[i].intensity;
        if (lightIntensity < 0.001) { continue; }  // skip inactive lights

        let lightPos = lights.lights[i].pos;
        let lightColor = lights.lights[i].color;

        // Point light direction and distance attenuation
        let toLight = lightPos - p;
        let dist = length(toLight);
        let lightDir = normalize(toLight);
        let attenuation = 1.0 / (1.0 + dist * dist * 0.1);

        // Diffuse
        let diff = max(dot(n, lightDir), 0.0);
        col += baseColor * lightColor * diff * lightIntensity * attenuation * 0.6;

        // Blinn-Phong specular (all active lights contribute specular)
        if (u.specularStrength > 0.001) {
            let halfVec = normalize(lightDir - rd);
            let spec = pow(max(dot(n, halfVec), 0.0), 32.0) * u.specularStrength;
            col += lightColor * spec * lightIntensity * attenuation;
        }

        // Shadows only for lights 0 and 7 (key + beat strobe) — budget: max 2 shadow casts
        // fragCoord is passed for per-pixel jitter in softShadow
        if (u.softShadowEnable > 0.001 && (i == 0 || i == 7)) {
            let shadow = softShadow(p + n * 0.01, lightDir, 0.02, 10.0, 8.0 / u.softShadowEnable, fragCoord);
            col *= mix(1.0, shadow, 0.5);
        }
    }

    // Rim glow (camera-dependent, not per-light)
    let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
    col += rim * vec3f(0.2, 0.3, 0.6) * 0.3;

    // Fresnel rim glow
    if (u.fresnelStrength > 0.001) {
        let fresnel = pow(1.0 - max(dot(n, -rd), 0.0), 4.0) * u.fresnelStrength;
        col += baseColor * fresnel;
    }

    col *= ao;
    return col;
}

fn sphereExit(ro: vec3f, rd: vec3f, R: f32) -> f32 {
    let b = dot(ro, rd);
    let c = dot(ro, ro) - R * R;
    let disc = b * b - c;
    if (disc < 0.0) { return -1.0; }
    let t = -b + sqrt(disc);
    if (t > 0.001) { return t; }
    return -1.0;
}

fn encaseReflection(ro: vec3f, rd: vec3f, primarySteps: i32, iterMult: f32, fragCoord: vec2f) -> vec3f {
    let glow = pow(f32(primarySteps) / f32(u.qualitySteps), 3.0);
    let glowCol = palette(
        glow * 2.0 + u.colorOffset,
        u.paletteA, u.paletteB, u.paletteC, u.paletteD
    ) * glow * 0.5;

    let tExit = sphereExit(ro, rd, ENCASE_RADIUS);
    if (tExit < 0.0) { return glowCol + vec3f(0.01, 0.01, 0.02); }

    let exitP = ro + rd * tExit;
    let sphereN = normalize(exitP);
    let reflRd = reflect(rd, sphereN);

    var t: f32 = 0.0;
    var d: f32 = MAX_DIST;
    var reflSteps: i32 = 0;
    for (var i: i32 = 0; i < REFL_STEPS; i++) {
        let p = exitP + reflRd * t;
        d = DE(p);
        if (d < u.qualityEpsilon * 2.0 || t > REFL_MAX_DIST) { break; }
        t += d;
        reflSteps = i;
    }

    var col = vec3f(0.0);
    if (d < u.qualityEpsilon * 2.0 && t < REFL_MAX_DIST) {
        let p = exitP + reflRd * t;
        let n = calcNormal(p);
        let iter = iterationCount(p);
        let baseColor = palette(
            iter * iterMult + u.colorOffset,
            u.paletteA, u.paletteB, u.paletteC, u.paletteD
        );
        col = getLighting(p, n, reflRd, baseColor, fragCoord) * 0.35;
        let reflFog = 1.0 - exp(-0.02 * t * t);
        col = mix(col, vec3f(0.01, 0.01, 0.03), reflFog);
    }

    let reflGlow = pow(f32(reflSteps) / f32(REFL_STEPS), 3.0);
    col += palette(
        reflGlow * 2.0 + u.colorOffset + 0.5,
        u.paletteA, u.paletteB, u.paletteC, u.paletteD
    ) * reflGlow * 0.15;

    return col + glowCol + vec3f(0.01, 0.01, 0.02);
}

fn secondLayerMarch(ro: vec3f, rd: vec3f, firstT: f32) -> f32 {
    var t2 = firstT + SEE_THRU_SKIP;
    var d2: f32 = MAX_DIST;
    for (var i: i32 = 0; i < 96; i++) {
        let p = ro + rd * t2;
        d2 = DE(p);
        if (d2 < u.qualityEpsilon || t2 > MAX_DIST) { break; }
        t2 += d2;
    }
    if (t2 < MAX_DIST && d2 < u.qualityEpsilon) { return t2; }
    return -1.0;
}
`;

// ---------------------------------------------------------------------------
// Shared compute main body (parameterized by iterMult)
// ---------------------------------------------------------------------------

export const WGSL_MAIN_BODY = (iterMult) => /* wgsl */ `
// Orbit trap distance (generic)
fn orbitTrapDist(pos: vec3f) -> f32 {
    var minDist: f32 = 1e10;
    var z = pos;
    for (var i: i32 = 0; i < 8; i++) {
        if (u.orbitTrapMode == 1) {
            minDist = min(minDist, length(z - u.orbitTrapPoint));
        } else if (u.orbitTrapMode == 2) {
            let lineDir = normalize(u.orbitTrapPoint + vec3f(0.001));
            let proj = dot(z, lineDir);
            minDist = min(minDist, length(z - lineDir * proj));
        } else if (u.orbitTrapMode == 3) {
            let planeN = normalize(u.orbitTrapPoint + vec3f(0.001));
            minDist = min(minDist, abs(dot(z, planeN)));
        }
        z = abs(z) * 1.5 - pos;
    }
    return clamp(minDist, 0.0, 10.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let dims = textureDimensions(outputTex);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }

    let fragCoord = vec2f(f32(gid.x) + 0.5, f32(dims.y - gid.y) - 0.5);
    let res = vec2f(f32(dims.x), f32(dims.y));
    var uv = (fragCoord - 0.5 * res) / res.y;
    let vUvY = f32(gid.y) / res.y;

    var ro = u.cameraPos;

    // v7.0: Stereo eye offset — shift ray origin left or right before ray gen
    if (features.projectionMode == 3 || features.projectionMode == 4) {
        let fwd = normalize(u.cameraTarget - ro);
        let rt  = normalize(cross(fwd, vec3f(0.0, 1.0, 0.0)));
        let eyeSign = select(-1.0, 1.0, features.projectionMode == 4);
        ro += rt * eyeSign * features.eyeSeparation * 0.5;
    }

    // v7.0: Per-frame sub-pixel jitter for path tracing
    if (features.pathTraceMode == 1) {
        let frameSeed = i32(u.shadowJitter * 10000.0);
        let pixelSeed = i32(gid.x) * 1973 + i32(gid.y) * 9277 + frameSeed;
        let jitter = halton2D(pixelSeed);
        uv += (jitter - 0.5) / f32(dims.y);
    }

    let rd = getProjectedRay(uv, ro, u.cameraTarget);

    // Sphere-trace
    var t: f32 = 0.0;
    var d: f32 = 0.0;
    var steps: i32 = 0;
    for (var i: i32 = 0; i < MAX_STEPS; i++) {
        if (i >= u.qualitySteps) { break; }
        let p = ro + rd * t;
        d = DE(p);
        if (d < u.qualityEpsilon || t > MAX_DIST) { break; }
        t += d;
        steps = i;
    }

    // Palette-tinted fog
    var fogColor = vec3f(0.02, 0.02, 0.06);
    if (u.fogTintEnable > 0.001) {
        let palFog = palette(u.colorOffset + 0.7, u.paletteA, u.paletteB, u.paletteC, u.paletteD) * 0.08;
        fogColor = mix(fogColor, palFog, u.fogTintEnable);
    }

    var col: vec3f;
    if (t < MAX_DIST && d < u.qualityEpsilon) {
        let p = ro + rd * t;
        let n = calcNormal(p);
        let iter = iterationCount(p);

        var colorParam = iter * ${iterMult};
        if (u.orbitTrapMode > 0) {
            let trapDist = orbitTrapDist(p);
            colorParam = mix(colorParam, trapDist * 3.0, 0.7);
        }

        let baseColor = palette(
            colorParam + u.colorOffset + u.audioMid * 0.3,
            u.paletteA, u.paletteB, u.paletteC, u.paletteD
        );
        col = getLighting(p, n, rd, baseColor, fragCoord);

        // Audio-reactive glow
        let glowColor = palette(
            colorParam + u.colorOffset + 0.5,
            u.paletteA, u.paletteB, u.paletteC, u.paletteD
        );
        col += glowColor * u.audioMod4 * 0.15;

        let fog = 1.0 - exp(-0.0005 * t * t);
        col = mix(col, fogColor, fog);

        // See-through
        if (t < SEE_THRU_DIST) {
            let alpha = mix(0.15, 1.0, smoothstep(0.0, SEE_THRU_DIST, t));
            let t2 = secondLayerMarch(ro, rd, t);
            var inner: vec3f;
            if (t2 > 0.0) {
                let p2 = ro + rd * t2;
                let n2 = calcNormal(p2);
                let iter2 = iterationCount(p2);
                var colorParam2 = iter2 * ${iterMult};
                if (u.orbitTrapMode > 0) {
                    colorParam2 = mix(colorParam2, orbitTrapDist(p2) * 3.0, 0.7);
                }
                let bc2 = palette(
                    colorParam2 + u.colorOffset + u.audioMid * 0.3,
                    u.paletteA, u.paletteB, u.paletteC, u.paletteD
                );
                inner = getLighting(p2, n2, rd, bc2, fragCoord);
                inner += glowColor * u.audioMod4 * 0.1;
                let fog2 = 1.0 - exp(-0.0005 * t2 * t2);
                inner = mix(inner, fogColor, fog2);
            } else {
                inner = mix(vec3f(0.02, 0.02, 0.06), vec3f(0.05, 0.05, 0.15), vUvY);
            }
            col = mix(inner, col, alpha);
        }

        // v7.0: Single-bounce diffuse path tracing
        if (features.pathTraceDepth >= 1 && features.pathTraceMode == 1) {
            let bounceSeed = i32(u.shadowJitter * 10000.0) + i32(f32(gid.x) * 31.0 + f32(gid.y) * 37.0);
            let bounceRand = halton2D(bounceSeed + 1000);
            let bounceDir = cosineSampleHemisphere(n, bounceRand);

            var t2: f32 = 0.01;
            var d2: f32 = 0.0;
            var hit2: bool = false;
            for (var j: i32 = 0; j < 64; j++) {
                let p2 = p + bounceDir * t2;
                d2 = DE(p2);
                if (d2 < u.qualityEpsilon * 2.0) { hit2 = true; break; }
                if (t2 > 8.0) { break; }
                t2 += d2;
            }

            if (hit2) {
                let p2 = p + bounceDir * t2;
                let n2 = calcNormal(p2);
                let bounceColor = palette(t2 * 0.3 + u.colorOffset, u.paletteA, u.paletteB, u.paletteC, u.paletteD);
                let bounceLit = bounceColor * (0.2 + 0.6 * max(dot(n2, normalize(vec3f(0.8, 0.9, -0.6))), 0.0));
                // Energy conservation: multiply by albedo, scale 0.5 (conservative cosine PDF)
                col += baseColor * bounceLit * 0.5;
            }
        }
    } else {
        col = encaseReflection(ro, rd, steps, ${iterMult}, fragCoord);
    }

    // Step-count proximity glow (v5.0)
    if (u.stepGlow > 0.001) {
        let stepRatio = pow(f32(steps) / f32(u.qualitySteps), 4.0);
        let glowCol = palette(
            stepRatio * 2.0 + u.colorOffset + 0.3,
            u.paletteA, u.paletteB, u.paletteC, u.paletteD
        );
        col += glowCol * stepRatio * u.stepGlow;
    }

    // Volumetric atmosphere with directional scattering
    if (u.volumetricIntensity > 0.001) {
        var volAccum: f32 = 0.0;
        var vt: f32 = 0.2;
        // Henyey-Greenstein phase function (g=0.7 forward bias)
        let volLightDir = normalize(vec3f(0.8, 0.9, -0.6));
        let cosTheta = dot(rd, volLightDir);
        let g: f32 = 0.7;
        let phase = (1.0 - g*g) / (4.0 * 3.14159 * pow(1.0 + g*g - 2.0*g*cosTheta, 1.5));
        for (var i: i32 = 0; i < 32; i++) {
            let vp = ro + rd * vt;
            let vd = DE(vp);
            volAccum += exp(-vd * 8.0) * 0.03 * phase;
            vt += max(vd, 0.05);
            if (vt > min(t, MAX_DIST) || volAccum > 1.0) { break; }
        }
        volAccum = min(volAccum, 1.0);
        let volColor = palette(
            u.colorOffset + 0.25,
            u.paletteA, u.paletteB, u.paletteC, u.paletteD
        );
        let volMod = u.volumetricIntensity * (1.0 + u.audioMod4 * 2.0);
        col += volColor * volAccum * volMod * 0.4;
    }

    // WGSL tone mapping (bypasses Three.js postprocessing chain)
    col *= u.toneMappingExposure;
    if (u.toneMappingMode == 1) {
        col = col / (1.0 + col); // Reinhard
    } else if (u.toneMappingMode == 2) {
        // ACES filmic (Narkowicz 2015)
        let a: f32 = 2.51; let b: f32 = 0.03; let c: f32 = 2.43; let d: f32 = 0.59; let e: f32 = 0.14;
        col = clamp((col * (a * col + b)) / (col * (c * col + d) + e), vec3f(0.0), vec3f(1.0));
    }
    col = pow(col, vec3f(0.4545)); // gamma
    textureStore(outputTex, vec2i(gid.xy), vec4f(col, 1.0));
}
`;

// ---------------------------------------------------------------------------
// Mandelbulb WGSL
// ---------------------------------------------------------------------------

export const MANDELBULB_DE = /* wgsl */ `
fn DE(pos: vec3f) -> f32 {
    var z = pos + vec3f(u.audioMod1 * 0.02, u.audioMod2 * 0.02, 0.0);
    var dr: f32 = 1.0;
    var r: f32 = 0.0;
    let power = u.power + u.audioBass * 0.8 + u.audioTreble * 0.4 + u.audioMod3 * 0.3;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        r = length(z);
        if (r > u.bailout) { break; }

        let theta = acos(clamp(z.z / r, -1.0, 1.0));
        let phi = atan2(z.y, z.x);

        dr = pow(r, power - 1.0) * power * dr + 1.0;
        let zr = pow(r, power);
        let th = theta * power;
        let ph = phi * power;

        z = zr * vec3f(sin(th) * cos(ph), sin(th) * sin(ph), cos(th));
        z += pos;
    }

    return 0.5 * log(max(r, 1e-10)) * r / max(dr, 1e-10);
}

fn iterationCount(pos: vec3f) -> f32 {
    var z = pos;
    var r: f32 = 0.0;
    let power = u.power;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        r = length(z);
        if (r > u.bailout) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }

        let theta = acos(clamp(z.z / r, -1.0, 1.0));
        let phi = atan2(z.y, z.x);
        let zr = pow(r, power);
        let th = theta * power;
        let ph = phi * power;
        z = zr * vec3f(sin(th) * cos(ph), sin(th) * sin(ph), cos(th));
        z += pos;
    }
    return 1.0;
}
`;
export const MANDELBULB_ITER_MULT = '1.0';

export const MANDELBULB_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${MANDELBULB_DE}
${WGSL_MAIN_BODY(MANDELBULB_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// Julia 3D (Quaternion) WGSL
// ---------------------------------------------------------------------------

export const JULIA3D_DE = /* wgsl */ `
fn qSq(q: vec4f) -> vec4f {
    return vec4f(
        q.x * q.x - dot(q.yzw, q.yzw),
        2.0 * q.x * q.yzw
    );
}

fn DE(pos: vec3f) -> f32 {
    var z = vec4f(pos, 0.0);
    let c = u.juliaC + vec4f(
        u.audioBass * 0.04 + u.audioMod1 * 0.02,
        -u.audioBass * 0.03 + u.audioMod2 * 0.02,
        u.audioTreble * 0.05,
        u.audioMod3 * 0.01
    );
    var dz: f32 = 1.0;
    var r: f32 = 0.0;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        r = length(z);
        if (r > 4.0) { break; }
        dz = 2.0 * r * dz + 1.0;
        z = qSq(z) + c;
    }

    r = length(z);
    return 0.5 * r * log(max(r, 1e-10)) / max(dz, 1e-10);
}

fn iterationCount(pos: vec3f) -> f32 {
    var z = vec4f(pos, 0.0);
    let c = u.juliaC;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        let r = length(z);
        if (r > 4.0) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }
        z = qSq(z) + c;
    }
    return 1.0;
}
`;
export const JULIA3D_ITER_MULT = '1.0';

export const JULIA3D_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${JULIA3D_DE}
${WGSL_MAIN_BODY(JULIA3D_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// Mandelbox WGSL
// ---------------------------------------------------------------------------

export const MANDELBOX_DE = /* wgsl */ `
fn boxFold(z: vec3f) -> vec3f {
    let foldLimit = 1.0 + u.audioMod2 * 0.5;
    return clamp(z, vec3f(-foldLimit), vec3f(foldLimit)) * 2.0 - z;
}

fn sphereFold(z_in: vec3f, dz_in: f32) -> vec2f {
    let modMinR = u.minRadius + u.audioMod3 * 0.15;
    let minR2 = modMinR * modMinR;
    let fixR2 = u.fixedRadius * u.fixedRadius;
    let r2 = dot(z_in, z_in);

    if (r2 < minR2) {
        return vec2f(fixR2 / minR2, r2);
    } else if (r2 < fixR2) {
        return vec2f(fixR2 / r2, r2);
    }
    return vec2f(1.0, r2);
}

fn DE(pos: vec3f) -> f32 {
    let scale = u.scale + u.audioBass * 0.15 + u.audioTreble * 0.1 + u.audioMod1 * 0.08;
    var z = pos + vec3f(u.audioMod1 * 0.02, u.audioMid * 0.01, u.audioMod4 * 0.02);
    var dz: f32 = 1.0;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        z = boxFold(z);
        let sf = sphereFold(z, dz);
        z *= sf.x;
        dz *= sf.x;
        z = z * scale + pos;
        dz = dz * abs(scale) + 1.0;
    }

    let r = length(z);
    return r / max(abs(dz), 1e-10);
}

fn iterationCount(pos: vec3f) -> f32 {
    let scale = u.scale;
    var z = pos;
    var dz: f32 = 1.0;
    let minR2 = u.minRadius * u.minRadius;
    let fixR2 = u.fixedRadius * u.fixedRadius;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        z = boxFold(z);
        let r2 = dot(z, z);
        if (r2 < minR2) {
            let temp = fixR2 / minR2;
            z *= temp;
            dz *= temp;
        } else if (r2 < fixR2) {
            let temp = fixR2 / r2;
            z *= temp;
            dz *= temp;
        }
        z = z * scale + pos;
        dz = dz * abs(scale) + 1.0;
        let r = length(z);
        if (r > 100.0) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }
    }
    return 1.0;
}
`;
export const MANDELBOX_ITER_MULT = '2.0';

export const MANDELBOX_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${MANDELBOX_DE}
${WGSL_MAIN_BODY(MANDELBOX_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// Sierpinski Tetrahedron WGSL
// ---------------------------------------------------------------------------

export const SIERPINSKI_DE = /* wgsl */ `
fn DE(pos: vec3f) -> f32 {
    let scl = u.scale + u.audioBass * 0.15 + u.audioTreble * 0.1;
    let offset = u.minRadius + u.audioMod2 * 0.3;
    var z = pos + vec3f(u.audioMod1 * 0.02, u.audioMid * 0.01, u.audioMod4 * 0.02);

    let a1 = vec3f( 1.0,  1.0,  1.0) * offset;
    let a2 = vec3f(-1.0, -1.0,  1.0) * offset;
    let a3 = vec3f( 1.0, -1.0, -1.0) * offset;
    let a4 = vec3f(-1.0,  1.0, -1.0) * (offset + u.audioMod3 * 0.2);

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }

        var c = a1;
        var d = length(z - a1);
        let dB = length(z - a2); if (dB < d) { d = dB; c = a2; }
        let dC = length(z - a3); if (dC < d) { d = dC; c = a3; }
        let dD = length(z - a4); if (dD < d) { d = dD; c = a4; }

        z = z * scl - c * (scl - 1.0);
    }

    let r = length(z);
    return (r - 1.5) * pow(abs(scl), -f32(u.maxIter));
}

fn iterationCount(pos: vec3f) -> f32 {
    let scl = u.scale;
    let offset = u.minRadius;
    var z = pos;

    let a1 = vec3f( 1.0,  1.0,  1.0) * offset;
    let a2 = vec3f(-1.0, -1.0,  1.0) * offset;
    let a3 = vec3f( 1.0, -1.0, -1.0) * offset;
    let a4 = vec3f(-1.0,  1.0, -1.0) * offset;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }

        var c = a1;
        var d = length(z - a1);
        let dB = length(z - a2); if (dB < d) { d = dB; c = a2; }
        let dC = length(z - a3); if (dC < d) { d = dC; c = a3; }
        let dD = length(z - a4); if (dD < d) { d = dD; c = a4; }

        z = z * scl - c * (scl - 1.0);

        let r = length(z);
        if (r > 100.0) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }
    }
    return 1.0;
}
`;
export const SIERPINSKI_ITER_MULT = '2.0';

export const SIERPINSKI_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${SIERPINSKI_DE}
${WGSL_MAIN_BODY(SIERPINSKI_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// Kaleidoscopic IFS (KaliBox) WGSL
// ---------------------------------------------------------------------------

export const KALI_DE = /* wgsl */ `
fn kaliBoxFold(z: vec3f, foldLimit: f32) -> vec3f {
    return clamp(z, vec3f(-foldLimit), vec3f(foldLimit)) * 2.0 - z;
}

fn kaliSphereFold(z_in: vec3f, dz_in: f32, minR: f32, fixR: f32) -> vec2f {
    let minR2 = minR * minR;
    let fixR2 = fixR * fixR;
    let r2 = dot(z_in, z_in);

    if (r2 < minR2) {
        return vec2f(fixR2 / minR2, r2);
    } else if (r2 < fixR2) {
        return vec2f(fixR2 / r2, r2);
    }
    return vec2f(1.0, r2);
}

fn DE(pos: vec3f) -> f32 {
    let scl = u.scale + u.audioBass * 0.15 + u.audioTreble * 0.1 + u.audioMod1 * 0.08;
    let foldAngle = u.bailout + u.audioMod2 * 0.3;
    let modMinR = u.minRadius + u.audioMod3 * 0.15;
    let foldLimit = 1.0 + u.audioMod3 * 0.3;

    let cosA = cos(foldAngle);
    let sinA = sin(foldAngle);

    var z = pos + vec3f(u.audioMod1 * 0.02, u.audioMid * 0.01, u.audioMod4 * 0.02);
    var dz: f32 = 1.0;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }

        // Kaleidoscopic reflection
        z = abs(z);

        // Rotation
        let rx = z.x * cosA + z.y * sinA;
        let ry = -z.x * sinA + z.y * cosA;
        z = vec3f(rx, ry, z.z);

        // Box fold
        z = kaliBoxFold(z, foldLimit);

        // Sphere fold
        let sf = kaliSphereFold(z, dz, modMinR, u.fixedRadius);
        z *= sf.x;
        dz *= sf.x;

        // Linear map
        z = z * scl + pos;
        dz = dz * abs(scl) + 1.0;
    }

    let r = length(z);
    return r / max(abs(dz), 1e-10);
}

fn iterationCount(pos: vec3f) -> f32 {
    let scl = u.scale;
    let foldAngle = u.bailout;
    let cosA = cos(foldAngle);
    let sinA = sin(foldAngle);
    var z = pos;
    var dz: f32 = 1.0;
    let minR2 = u.minRadius * u.minRadius;
    let fixR2 = u.fixedRadius * u.fixedRadius;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }

        z = abs(z);
        let rx = z.x * cosA + z.y * sinA;
        let ry = -z.x * sinA + z.y * cosA;
        z = vec3f(rx, ry, z.z);
        z = kaliBoxFold(z, 1.0);

        let r2 = dot(z, z);
        if (r2 < minR2) {
            let temp = fixR2 / minR2;
            z *= temp;
            dz *= temp;
        } else if (r2 < fixR2) {
            let temp = fixR2 / r2;
            z *= temp;
            dz *= temp;
        }

        z = z * scl + pos;
        dz = dz * abs(scl) + 1.0;
        let r = length(z);
        if (r > 100.0) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }
    }
    return 1.0;
}
`;
export const KALI_ITER_MULT = '2.0';

export const KALI_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${KALI_DE}
${WGSL_MAIN_BODY(KALI_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// Pseudo-Kleinian WGSL
// ---------------------------------------------------------------------------

export const PSEUDOKLEINIAN_DE = /* wgsl */ `
fn DE(pos: vec3f) -> f32 {
    let csX = u.scale + u.audioBass * 0.1;
    let csZ = u.fixedRadius + u.audioTreble * 0.08;
    let CSize = vec3f(csX, csX, csZ);
    let modMinR = u.minRadius + u.audioMod3 * 0.15;
    let minR2 = modMinR * modMinR;
    var DEfactor: f32 = 1.0;

    var z = pos + vec3f(u.audioMod1 * 0.02, u.audioMid * 0.01, u.audioMod2 * 0.02);

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }

        // Box fold with CSize limits
        z = clamp(z, -CSize, CSize) * 2.0 - z;

        // Sphere inversion
        let r2 = dot(z, z);
        let k = max(minR2 / r2, 1.0);
        z *= k;
        DEfactor *= k;

        // Translation
        z += pos + vec3f(u.audioMod1 * 0.01, 0.0, u.audioMod2 * 0.01);
    }

    let r = length(z);
    return 0.5 * abs(r - 1.5) / DEfactor;
}

fn iterationCount(pos: vec3f) -> f32 {
    let csX = u.scale;
    let csZ = u.fixedRadius;
    let CSize = vec3f(csX, csX, csZ);
    let minR2 = u.minRadius * u.minRadius;
    var DEfactor: f32 = 1.0;
    var z = pos;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }

        z = clamp(z, -CSize, CSize) * 2.0 - z;

        let r2 = dot(z, z);
        let k = max(minR2 / r2, 1.0);
        z *= k;
        DEfactor *= k;

        z += pos;

        let r = length(z);
        if (r > 100.0) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }
    }
    return 1.0;
}
`;
export const PSEUDOKLEINIAN_ITER_MULT = '2.0';

export const PSEUDOKLEINIAN_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${PSEUDOKLEINIAN_DE}
${WGSL_MAIN_BODY(PSEUDOKLEINIAN_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// AmazingSurf WGSL
// ---------------------------------------------------------------------------

export const AMAZINGSURF_DE = /* wgsl */ `
fn amazingFold(z: vec3f) -> vec3f {
    return abs(z + 1.0 + u.audioMod2 * 0.3) - abs(z - 1.0 - u.audioMod2 * 0.3) - z;
}

fn amazingSurfSphereFold(z_in: vec3f, dz_in: f32) -> vec2f {
    let modMinR = u.minRadius + u.audioMod3 * 0.15;
    let minR2 = modMinR * modMinR;
    let fixR2 = u.fixedRadius * u.fixedRadius;
    let r2 = dot(z_in, z_in);

    if (r2 < minR2) {
        return vec2f(fixR2 / minR2, r2);
    } else if (r2 < fixR2) {
        return vec2f(fixR2 / r2, r2);
    }
    return vec2f(1.0, r2);
}

fn DE(pos: vec3f) -> f32 {
    let scl = u.scale + u.audioBass * 0.15 + u.audioTreble * 0.1 + u.audioMod1 * 0.08;
    var z = pos + vec3f(u.audioMod1 * 0.02, u.audioMid * 0.01, u.audioMod4 * 0.02);
    var dz: f32 = 1.0;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        z = amazingFold(z);
        let sf = amazingSurfSphereFold(z, dz);
        z *= sf.x;
        dz *= sf.x;
        z = z * scl + pos;
        dz = dz * abs(scl) + 1.0;
    }

    let r = length(z);
    return r / max(abs(dz), 1e-10);
}

fn iterationCount(pos: vec3f) -> f32 {
    let scl = u.scale;
    var z = pos;
    var dz: f32 = 1.0;
    let minR2 = u.minRadius * u.minRadius;
    let fixR2 = u.fixedRadius * u.fixedRadius;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        z = amazingFold(z);
        let r2 = dot(z, z);
        if (r2 < minR2) {
            let temp = fixR2 / minR2;
            z *= temp;
            dz *= temp;
        } else if (r2 < fixR2) {
            let temp = fixR2 / r2;
            z *= temp;
            dz *= temp;
        }
        z = z * scl + pos;
        dz = dz * abs(scl) + 1.0;
        let r = length(z);
        if (r > 100.0) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }
    }
    return 1.0;
}
`;
export const AMAZINGSURF_ITER_MULT = '2.0';

export const AMAZINGSURF_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${AMAZINGSURF_DE}
${WGSL_MAIN_BODY(AMAZINGSURF_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// Menger-Mandelbox Hybrid WGSL
// ---------------------------------------------------------------------------

export const MENGERMBOX_DE = /* wgsl */ `
fn mengerFold(z_in: vec3f) -> vec3f {
    var z = abs(z_in);
    // Sort: ensure x >= y >= z
    if (z.x < z.y) { z = vec3f(z.y, z.x, z.z); }
    if (z.x < z.z) { z = vec3f(z.z, z.y, z.x); }
    if (z.y < z.z) { z = vec3f(z.x, z.z, z.y); }
    return z;
}

fn mengerSphereFold(z_in: vec3f, dz_in: f32) -> vec2f {
    let modMinR = u.minRadius + u.audioMod3 * 0.15;
    let minR2 = modMinR * modMinR;
    let fixR2 = u.fixedRadius * u.fixedRadius;
    let r2 = dot(z_in, z_in);

    if (r2 < minR2) {
        return vec2f(fixR2 / minR2, r2);
    } else if (r2 < fixR2) {
        return vec2f(fixR2 / r2, r2);
    }
    return vec2f(1.0, r2);
}

fn DE(pos: vec3f) -> f32 {
    let scl = u.scale + u.audioBass * 0.15 + u.audioTreble * 0.1 + u.audioMod1 * 0.08;
    var z = pos + vec3f(u.audioMod1 * 0.02, u.audioMid * 0.01, u.audioMod4 * 0.02);
    var dz: f32 = 1.0;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }

        // Menger fold
        z = mengerFold(z);

        // Z correction with audio mod
        let halfScaleM1 = 0.5 * (scl - 1.0) * (1.0 + u.audioMod2 * 0.3);
        z = vec3f(z.x, z.y, -(abs(z.z - halfScaleM1)) + halfScaleM1);

        // Scale + translate
        z = z * scl - (scl - 1.0);

        // Sphere fold
        let sf = mengerSphereFold(z, dz);
        z *= sf.x;
        dz *= sf.x;

        dz = dz * abs(scl) + 1.0;
    }

    let r = length(z);
    return r / max(abs(dz), 1e-10);
}

fn iterationCount(pos: vec3f) -> f32 {
    let scl = u.scale;
    var z = pos;
    var dz: f32 = 1.0;
    let minR2 = u.minRadius * u.minRadius;
    let fixR2 = u.fixedRadius * u.fixedRadius;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }

        z = mengerFold(z);

        let halfScaleM1 = 0.5 * (scl - 1.0);
        z = vec3f(z.x, z.y, -(abs(z.z - halfScaleM1)) + halfScaleM1);

        z = z * scl - (scl - 1.0);

        let r2 = dot(z, z);
        if (r2 < minR2) {
            let temp = fixR2 / minR2;
            z *= temp;
            dz *= temp;
        } else if (r2 < fixR2) {
            let temp = fixR2 / r2;
            z *= temp;
            dz *= temp;
        }

        dz = dz * abs(scl) + 1.0;
        let r = length(z);
        if (r > 100.0) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }
    }
    return 1.0;
}
`;
export const MENGERMBOX_ITER_MULT = '2.0';

export const MENGERMBOX_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${MENGERMBOX_DE}
${WGSL_MAIN_BODY(MENGERMBOX_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// Bristorbrot WGSL
// ---------------------------------------------------------------------------

export const BRISTORBROT_DE = /* wgsl */ `
fn DE(pos: vec3f) -> f32 {
    var z = pos + vec3f(u.audioMod1 * 0.02, u.audioMod2 * 0.02, 0.0);
    var dr: f32 = 1.0;
    var r: f32 = 0.0;
    let bail = u.bailout + u.audioMod3 * 0.5;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        r = length(z);
        if (r > bail) { break; }
        dr = 2.0 * r * dr + 1.0;

        let xNew = z.x * z.x - z.y * z.y - z.z * z.z;
        let yNew = 2.0 * z.x * z.y + u.audioBass * 0.02;
        let zNew = 2.0 * z.x * z.z + u.audioTreble * 0.02;
        z = vec3f(xNew, yNew, zNew) + pos;
    }
    return 0.5 * log(max(r, 1e-10)) * r / max(dr, 1e-10);
}

fn iterationCount(pos: vec3f) -> f32 {
    var z = pos;
    var r: f32 = 0.0;
    let bail = u.bailout;
    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        r = length(z);
        if (r > bail) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }
        let xNew = z.x * z.x - z.y * z.y - z.z * z.z;
        let yNew = 2.0 * z.x * z.y;
        let zNew = 2.0 * z.x * z.z;
        z = vec3f(xNew, yNew, zNew) + pos;
    }
    return 1.0;
}
`;
export const BRISTORBROT_ITER_MULT = '1.5';

export const BRISTORBROT_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${BRISTORBROT_DE}
${WGSL_MAIN_BODY(BRISTORBROT_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// Amazingbox WGSL
// ---------------------------------------------------------------------------

export const AMAZINGBOX_DE = /* wgsl */ `
fn amazingboxFold(z: vec3f) -> vec3f {
    let foldLimit = 1.0 + u.audioMod2 * 0.5;
    return clamp(z, vec3f(-foldLimit), vec3f(foldLimit)) * 2.0 - z;
}

fn amazingboxSphereFold(z_in: vec3f, dz_in: f32) -> vec2f {
    let modMinR = u.minRadius + u.audioMod3 * 0.15;
    let minR2 = modMinR * modMinR;
    let fixR2 = u.fixedRadius * u.fixedRadius;
    let r2 = dot(z_in, z_in);
    if (r2 < minR2) { return vec2f(fixR2 / minR2, r2); }
    else if (r2 < fixR2) { return vec2f(fixR2 / r2, r2); }
    return vec2f(1.0, r2);
}

fn DE(pos: vec3f) -> f32 {
    let scl = u.scale + u.audioBass * 0.15 + u.audioTreble * 0.1 + u.audioMod1 * 0.08;
    let rotAngle = u.bailout + u.audioMod2 * 0.15;
    let cosA = cos(rotAngle); let sinA = sin(rotAngle);
    let k: f32 = 0.57735;
    let t = 1.0 - cosA;

    var z = pos + vec3f(u.audioMod1 * 0.02, u.audioMid * 0.01, u.audioMod4 * 0.02);
    var dz: f32 = 1.0;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        z = amazingboxFold(z);
        // Rotation around (1,1,1)
        let rx = z.x*(t*k*k+cosA) + z.y*(t*k*k-k*sinA) + z.z*(t*k*k+k*sinA);
        let ry = z.x*(t*k*k+k*sinA) + z.y*(t*k*k+cosA) + z.z*(t*k*k-k*sinA);
        let rz = z.x*(t*k*k-k*sinA) + z.y*(t*k*k+k*sinA) + z.z*(t*k*k+cosA);
        z = vec3f(rx, ry, rz);
        let sf = amazingboxSphereFold(z, dz);
        z *= sf.x; dz *= sf.x;
        z = z * scl + pos;
        dz = dz * abs(scl) + 1.0;
    }
    let r = length(z);
    return r / max(abs(dz), 1e-10);
}

fn iterationCount(pos: vec3f) -> f32 {
    let scl = u.scale;
    let rotAngle = u.bailout;
    let cosA = cos(rotAngle); let sinA = sin(rotAngle);
    let k: f32 = 0.57735; let t = 1.0 - cosA;
    var z = pos; var dz: f32 = 1.0;
    let minR2 = u.minRadius * u.minRadius;
    let fixR2 = u.fixedRadius * u.fixedRadius;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        z = amazingboxFold(z);
        let rx = z.x*(t*k*k+cosA) + z.y*(t*k*k-k*sinA) + z.z*(t*k*k+k*sinA);
        let ry = z.x*(t*k*k+k*sinA) + z.y*(t*k*k+cosA) + z.z*(t*k*k-k*sinA);
        let rz = z.x*(t*k*k-k*sinA) + z.y*(t*k*k+k*sinA) + z.z*(t*k*k+cosA);
        z = vec3f(rx, ry, rz);
        let r2 = dot(z, z);
        if (r2 < minR2) { let tmp = fixR2/minR2; z *= tmp; dz *= tmp; }
        else if (r2 < fixR2) { let tmp = fixR2/r2; z *= tmp; dz *= tmp; }
        z = z * scl + pos;
        dz = dz * abs(scl) + 1.0;
        let r = length(z);
        if (r > 100.0) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }
    }
    return 1.0;
}
`;
export const AMAZINGBOX_ITER_MULT = '2.0';

export const AMAZINGBOX_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${AMAZINGBOX_DE}
${WGSL_MAIN_BODY(AMAZINGBOX_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// Quaternion Mandelbrot WGSL
// ---------------------------------------------------------------------------

export const QUATMANDELBROT_DE = /* wgsl */ `
fn qSqM(q: vec4f) -> vec4f {
    return vec4f(q.x*q.x - dot(q.yzw, q.yzw), 2.0 * q.x * q.yzw);
}

fn rotateXW(p: vec4f, angle: f32) -> vec4f {
    let c = cos(angle); let s = sin(angle);
    return vec4f(p.x * c - p.w * s, p.y, p.z, p.x * s + p.w * c);
}

fn rotateYW(p: vec4f, angle: f32) -> vec4f {
    let c = cos(angle); let s = sin(angle);
    return vec4f(p.x, p.y * c - p.w * s, p.z, p.y * s + p.w * c);
}

fn DE(pos: vec3f) -> f32 {
    let sliceW = u.scale + u.audioBass * 0.08;
    let rxw = u.minRadius + u.audioMod1 * 0.1;
    let ryw = u.fixedRadius + u.audioMod2 * 0.1;

    var p4 = vec4f(pos + vec3f(u.audioMod1 * 0.01, u.audioMid * 0.01, u.audioMod2 * 0.01), sliceW);
    p4 = rotateXW(p4, rxw);
    p4 = rotateYW(p4, ryw);

    let c = p4;
    var z = c;
    var dz: f32 = 1.0;
    var r: f32 = 0.0;
    let bail = u.bailout + u.audioMod3 * 0.5;

    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        r = length(z);
        if (r > bail) { break; }
        dz = 2.0 * r * dz + 1.0;
        z = qSqM(z) + c;
    }
    r = length(z);
    return 0.5 * r * log(max(r, 1e-10)) / max(dz, 1e-10);
}

fn iterationCount(pos: vec3f) -> f32 {
    let sliceW = u.scale;
    var p4 = vec4f(pos, sliceW);
    p4 = rotateXW(p4, u.minRadius);
    p4 = rotateYW(p4, u.fixedRadius);

    let c = p4;
    var z = c;
    let bail = u.bailout;
    for (var i: i32 = 0; i < 20; i++) {
        if (i >= u.maxIter) { break; }
        let r = length(z);
        if (r > bail) { return (f32(i) + 1.0 - log2(log2(max(r, 1.0)))) / f32(u.maxIter); }
        z = qSqM(z) + c;
    }
    return 1.0;
}
`;
export const QUATMANDELBROT_ITER_MULT = '1.0';

export const QUATMANDELBROT_WGSL = /* wgsl */ `
${WGSL_UNIFORM_STRUCT}
${WGSL_UTILS}
${QUATMANDELBROT_DE}
${WGSL_MAIN_BODY(QUATMANDELBROT_ITER_MULT)}
`;

// ---------------------------------------------------------------------------
// Uniform buffer packing (matches WGSL struct layout)
// ---------------------------------------------------------------------------

/**
 * Pack JS uniform values into a Float32Array for the GPU uniform buffer.
 * Layout matches the Uniforms struct (std140 with vec3 + scalar padding).
 *
 * @param {Object} uniforms — Three.js uniform dict (key → {value})
 * @param {string} fractalType — 'mandelbulb' | 'julia3d' | 'mandelbox'
 * @returns {Float32Array}
 */
export function packUniforms(uniforms, fractalType) {
    const buf = new Float32Array(64); // 256 bytes / 4
    const u = uniforms;
    const v = (name) => u[name]?.value ?? 0;
    const v3 = (name) => u[name]?.value ?? { x: 0, y: 0, z: 0 };
    const v4 = (name) => u[name]?.value ?? { x: 0, y: 0, z: 0, w: 0 };

    // Offset 0: time, colorOffset, resolution.xy
    buf[0] = v('uTime');
    buf[1] = v('uColorOffset');
    buf[2] = v('uResolution')?.x ?? window.innerWidth;
    buf[3] = v('uResolution')?.y ?? window.innerHeight;

    // Offset 4: cameraPos.xyz, focalLength
    const cp = v3('uCameraPos');
    buf[4] = cp.x; buf[5] = cp.y; buf[6] = cp.z;
    buf[7] = v('uFocalLength');

    // Offset 8: cameraTarget.xyz, volumetricIntensity
    const ct = v3('uCameraTarget');
    buf[8] = ct.x; buf[9] = ct.y; buf[10] = ct.z;
    buf[11] = v('uVolumetricIntensity');

    // Offset 12: paletteA.xyz, qualitySteps (i32 at byte offset 60)
    const pa = v3('uPaletteA');
    buf[12] = pa.x; buf[13] = pa.y; buf[14] = pa.z;
    new Int32Array(buf.buffer, 15 * 4, 1)[0] = v('uQualitySteps');

    // Offset 16: paletteB.xyz, qualityEpsilon
    const pb = v3('uPaletteB');
    buf[16] = pb.x; buf[17] = pb.y; buf[18] = pb.z;
    buf[19] = v('uQualityEpsilon');

    // Offset 20: paletteC.xyz, audioBass
    const pc = v3('uPaletteC');
    buf[20] = pc.x; buf[21] = pc.y; buf[22] = pc.z;
    buf[23] = v('uAudioBass');

    // Offset 24: paletteD.xyz, audioMid
    const pd = v3('uPaletteD');
    buf[24] = pd.x; buf[25] = pd.y; buf[26] = pd.z;
    buf[27] = v('uAudioMid');

    // Offset 28: audioTreble, audioMod1-4
    buf[28] = v('uAudioTreble');
    buf[29] = v('uAudioMod1');
    buf[30] = v('uAudioMod2');
    buf[31] = v('uAudioMod3');
    buf[32] = v('uAudioMod4');

    // Offset 33: fractal-specific
    buf[33] = v('uPower');
    new Int32Array(buf.buffer, 34 * 4, 1)[0] = v('uMaxIter');
    buf[35] = v('uBailout');
    buf[36] = v('uScale');
    buf[37] = v('uMinRadius');
    buf[38] = v('uFixedRadius');
    buf[39] = 0; // _pad0

    // Offset 40: juliaC (vec4f)
    if (fractalType === 'julia3d') {
        const jc = v4('uJuliaC');
        buf[40] = jc.x; buf[41] = jc.y; buf[42] = jc.z; buf[43] = jc.w;
    }

    // Offset 44: visual quality (v4.0) — vec3f first for alignment
    const otp = v3('uOrbitTrapPoint');
    buf[44] = otp.x; buf[45] = otp.y; buf[46] = otp.z;
    new Int32Array(buf.buffer, 47 * 4, 1)[0] = v('uOrbitTrapMode');
    buf[48] = v('uSoftShadowEnable');
    new Int32Array(buf.buffer, 49 * 4, 1)[0] = v('uAoSamples');
    buf[50] = v('uFogTintEnable');
    // Morph (Sprint 3)
    buf[51] = v('uMorphFactor');
    new Int32Array(buf.buffer, 52 * 4, 1)[0] = v('uMorphTargetType');
    // CSG (Sprint 4)
    new Int32Array(buf.buffer, 53 * 4, 1)[0] = v('uCsgMode');
    new Int32Array(buf.buffer, 54 * 4, 1)[0] = v('uCsgSecondType');
    buf[55] = v('uCsgSmoothK');
    buf[56] = 0; // _pad1
    // v5.0 visual quality
    buf[57] = v('uSpecularStrength');
    buf[58] = v('uFresnelStrength');
    buf[59] = v('uShadowJitter');
    buf[60] = v('uStepGlow');
    new Int32Array(buf.buffer, 61 * 4, 1)[0] = v('uToneMappingMode');
    buf[62] = v('uToneMappingExposure') || 1.0;
    buf[63] = 0; // _pad2

    return buf;
}

// ---------------------------------------------------------------------------
// WebGPU Pipeline Factory
// ---------------------------------------------------------------------------

const pipelineCache = new Map();

// v7.0 Wave 0A — Dummy buffers for backward-compatible dispatchFractalCompute calls.
// Lazily allocated on first use; provide zero-filled data so all 11 fractals
// compile and render correctly when lightBuffer/featureBuffer are not yet supplied.
let dummyLightBuffer = null;
let dummyFeatureBuffer = null;

/**
 * Ensure dummy uniform buffers exist for bindings 2 and 3.
 * Called at the top of dispatchFractalCompute when callers omit the new args.
 *
 * @param {GPUDevice} device
 */
function ensureDummyBuffers(device) {
    if (!dummyLightBuffer) {
        dummyLightBuffer = device.createBuffer({
            size: 256, // LightUniforms: 8 lights × 8 floats × 4 bytes = 256
            usage: GPUBufferUsage.UNIFORM,
        });
        dummyFeatureBuffer = device.createBuffer({
            size: 32,  // FeatureUniforms: 8 × 4 bytes = 32
            usage: GPUBufferUsage.UNIFORM,
        });
    }
}

/**
 * Create (or retrieve cached) a WebGPU compute pipeline for the given fractal type.
 *
 * @param {GPUDevice} device
 * @param {string} fractalType — 'mandelbulb' | 'julia3d' | 'mandelbox'
 * @returns {{ pipeline: GPUComputePipeline, bindGroupLayout: GPUBindGroupLayout }}
 */
export function getOrCreatePipeline(device, fractalType) {
    if (pipelineCache.has(fractalType)) {
        return pipelineCache.get(fractalType);
    }

    let shaderCode;
    switch (fractalType) {
        case 'mandelbulb': shaderCode = MANDELBULB_WGSL; break;
        case 'julia3d':    shaderCode = JULIA3D_WGSL; break;
        case 'mandelbox':  shaderCode = MANDELBOX_WGSL; break;
        case 'sierpinski': shaderCode = SIERPINSKI_WGSL; break;
        case 'kalibox':         shaderCode = KALI_WGSL; break;
        case 'pseudokleinian': shaderCode = PSEUDOKLEINIAN_WGSL; break;
        case 'amazingsurf':    shaderCode = AMAZINGSURF_WGSL; break;
        case 'mengermbox':     shaderCode = MENGERMBOX_WGSL; break;
        case 'bristorbrot':    shaderCode = BRISTORBROT_WGSL; break;
        case 'amazingbox':     shaderCode = AMAZINGBOX_WGSL; break;
        case 'quatmandelbrot': shaderCode = QUATMANDELBROT_WGSL; break;
        default:
            console.warn(`fractals-wgsl: unknown type "${fractalType}"`);
            return null;
    }

    const shaderModule = device.createShaderModule({ code: shaderCode });

    // v7.0 Wave 0A — bind group layout updated for LightUniforms (@binding 2)
    // and FeatureUniforms (@binding 3). Pipeline cache is keyed by fractalType,
    // so existing entries are invalidated automatically on new device sessions.
    const bindGroupLayout = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: {
                access: 'write-only', format: 'rgba16float', viewDimension: '2d'
            }},
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        ]
    });

    const pipeline = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
        compute: { module: shaderModule, entryPoint: 'main' }
    });

    const result = { pipeline, bindGroupLayout };
    pipelineCache.set(fractalType, result);
    return result;
}

/**
 * Dispatch the fractal compute shader to render into a storage texture.
 *
 * @param {GPUDevice} device
 * @param {string} fractalType
 * @param {GPUTexture} outputTexture — must be rgba16float, STORAGE_BINDING usage
 * @param {GPUBuffer} uniformBuffer — 256 bytes, already written
 * @param {GPUBuffer|null} lightBuffer — 256-byte LightUniforms buffer (v7.0 Wave 0A); null = dummy zeros
 * @param {GPUBuffer|null} featureBuffer — 32-byte FeatureUniforms buffer (v7.0 Wave 0A); null = dummy zeros
 * @returns {GPUCommandBuffer}
 */
export function dispatchFractalCompute(device, fractalType, outputTexture, uniformBuffer, lightBuffer = null, featureBuffer = null) {
    // Ensure dummy buffers exist for backward-compatible callers that omit the new args.
    ensureDummyBuffers(device);

    const { pipeline, bindGroupLayout } = getOrCreatePipeline(device, fractalType);
    if (!pipeline) return null;

    const bindGroup = device.createBindGroup({
        layout: bindGroupLayout,
        entries: [
            { binding: 0, resource: { buffer: uniformBuffer } },
            { binding: 1, resource: outputTexture.createView() },
            { binding: 2, resource: { buffer: lightBuffer || dummyLightBuffer } },
            { binding: 3, resource: { buffer: featureBuffer || dummyFeatureBuffer } },
        ]
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);

    // Dispatch workgroups: 8x8 threads per group
    const width = outputTexture.width;
    const height = outputTexture.height;
    pass.dispatchWorkgroups(
        Math.ceil(width / 8),
        Math.ceil(height / 8)
    );
    pass.end();

    return encoder.finish();
}

/**
 * Get the list of available WGSL fractal types.
 */
export function getAvailableTypes() {
    return ['mandelbulb', 'julia3d', 'mandelbox', 'sierpinski', 'kalibox', 'pseudokleinian', 'amazingsurf', 'mengermbox', 'bristorbrot', 'amazingbox', 'quatmandelbrot'];
}
