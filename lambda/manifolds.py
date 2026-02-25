"""Manifold generators — mesh and GPU fractal configurations.

Extracted from app.py for use by both Flask and FastAPI (GPU server).
Pure Python + NumPy, zero web framework dependencies.
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _triangulate_grid(rows, cols, closed_u=False, closed_v=False):
    """Convert a (rows x cols) quad grid into triangle face indices.

    If closed_u / closed_v, the last row/col wraps to the first.
    """
    faces = []
    r_range = rows if closed_u else rows - 1
    c_range = cols if closed_v else cols - 1
    for i in range(r_range):
        i1 = (i + 1) % rows
        for j in range(c_range):
            j1 = (j + 1) % cols
            a = i * cols + j
            b = i * cols + j1
            c = i1 * cols + j1
            d = i1 * cols + j
            faces.append([a, b, c])
            faces.append([a, c, d])
    return faces


def _vertex_normals(verts, faces):
    """Compute per-vertex normals by averaging adjacent face normals."""
    verts = np.asarray(verts, dtype=np.float64)
    normals = np.zeros_like(verts)
    for f in faces:
        v0, v1, v2 = verts[f[0]], verts[f[1]], verts[f[2]]
        n = np.cross(v1 - v0, v2 - v0)
        normals[f[0]] += n
        normals[f[1]] += n
        normals[f[2]] += n
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths == 0] = 1.0
    normals /= lengths
    return normals.tolist()


def _numeric_curvature(verts, faces):
    """Approximate Gaussian curvature via the angle-defect method.

    K(v) = (2*pi - sum of incident angles) / A_mixed
    """
    verts = np.asarray(verts, dtype=np.float64)
    n = len(verts)
    angle_sum = np.zeros(n)
    area_sum = np.zeros(n)

    for f in faces:
        i0, i1, i2 = f
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        e01 = v1 - v0
        e02 = v2 - v0
        e10 = v0 - v1
        e12 = v2 - v1
        e20 = v0 - v2
        e21 = v1 - v2

        def _angle(a, b):
            cos_a = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)
            return np.arccos(np.clip(cos_a, -1.0, 1.0))

        a0 = _angle(e01, e02)
        a1 = _angle(e10, e12)
        a2 = _angle(e20, e21)

        angle_sum[i0] += a0
        angle_sum[i1] += a1
        angle_sum[i2] += a2

        tri_area = 0.5 * np.linalg.norm(np.cross(e01, e02))
        area_sum[i0] += tri_area / 3.0
        area_sum[i1] += tri_area / 3.0
        area_sum[i2] += tri_area / 3.0

    area_sum[area_sum == 0] = 1e-30
    curvature = (2.0 * math.pi - angle_sum) / area_sum
    return curvature.tolist()


# ---------------------------------------------------------------------------
# Manifold generators
# ---------------------------------------------------------------------------

def generate_torus(resolution, R=2.0, r=0.7, **kwargs):
    n = resolution
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.linspace(0, 2 * np.pi, n, endpoint=False)
    U, V = np.meshgrid(u, v, indexing="ij")

    X = (R + r * np.cos(V)) * np.cos(U)
    Y = (R + r * np.cos(V)) * np.sin(U)
    Z = r * np.sin(V)

    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).tolist()
    faces = _triangulate_grid(n, n, closed_u=True, closed_v=True)
    normals = _vertex_normals(verts, faces)

    # Analytic Gaussian curvature
    curvature = (np.cos(V) / (r * (R + r * np.cos(V)))).ravel().tolist()

    return verts, faces, normals, curvature


def generate_klein_bottle(resolution, scale=2.0, **kwargs):
    n = resolution
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.linspace(0, 2 * np.pi, n, endpoint=False)
    U, V = np.meshgrid(u, v, indexing="ij")

    # "Figure-8" Klein bottle immersion
    a = float(scale)
    X = (a + np.cos(U / 2) * np.sin(V) - np.sin(U / 2) * np.sin(2 * V)) * np.cos(U)
    Y = (a + np.cos(U / 2) * np.sin(V) - np.sin(U / 2) * np.sin(2 * V)) * np.sin(U)
    Z = np.sin(U / 2) * np.sin(V) + np.cos(U / 2) * np.sin(2 * V)

    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).tolist()
    faces = _triangulate_grid(n, n, closed_u=True, closed_v=True)
    normals = _vertex_normals(verts, faces)
    curvature = _numeric_curvature(verts, faces)

    return verts, faces, normals, curvature


def generate_mobius_strip(resolution, width=0.4, **kwargs):
    n_u = resolution
    n_t = max(resolution // 3, 6)
    w = float(width)
    u = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    t = np.linspace(-w, w, n_t)
    U, T = np.meshgrid(u, t, indexing="ij")

    X = (1 + T / 2 * np.cos(U / 2)) * np.cos(U)
    Y = (1 + T / 2 * np.cos(U / 2)) * np.sin(U)
    Z = T / 2 * np.sin(U / 2)

    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).tolist()
    # Mobius strip: closed in u, open in t
    faces = _triangulate_grid(n_u, n_t, closed_u=True, closed_v=False)
    normals = _vertex_normals(verts, faces)
    curvature = _numeric_curvature(verts, faces)

    return verts, faces, normals, curvature


def generate_sphere(resolution, radius=1.5, **kwargs):
    r = float(radius)
    n = resolution
    u = np.linspace(0.01, np.pi - 0.01, n)  # avoid poles
    v = np.linspace(0, 2 * np.pi, n, endpoint=False)
    U, V = np.meshgrid(u, v, indexing="ij")

    X = r * np.sin(U) * np.cos(V)
    Y = r * np.sin(U) * np.sin(V)
    Z = r * np.cos(U)

    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).tolist()
    faces = _triangulate_grid(n, n, closed_u=False, closed_v=True)
    normals = _vertex_normals(verts, faces)

    # Constant Gaussian curvature for a sphere
    curvature = [1.0 / (r * r)] * (n * n)

    return verts, faces, normals, curvature


def generate_projective_plane(resolution, **kwargs):
    """Boy's surface immersion of RP2 in R3."""
    n = resolution
    u = np.linspace(0, np.pi, n)
    v = np.linspace(0, np.pi, n)
    U, V = np.meshgrid(u, v, indexing="ij")

    # Boy's surface parametrization (Bryant-Kusner)
    sqrt2 = math.sqrt(2)

    # Direct trigonometric parametrization
    denom = (
        np.sin(U) * np.sin(U) * np.sin(2 * V) * np.sin(2 * V)
        + np.cos(U) * np.cos(U)
    ) + 1e-30

    x1 = (
        sqrt2
        * np.cos(2 * V)
        * np.cos(U)
        * np.cos(U)
        + np.cos(V) * np.sin(2 * U)
    ) / denom

    x2 = (
        sqrt2
        * np.sin(2 * V)
        * np.cos(U)
        * np.cos(U)
        + np.sin(V) * np.sin(2 * U)
    ) / denom

    x3 = 3 * np.cos(U) * np.cos(U) / denom - 1

    X = x1
    Y = x2
    Z = x3

    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).tolist()
    faces = _triangulate_grid(n, n, closed_u=False, closed_v=False)
    normals = _vertex_normals(verts, faces)
    curvature = _numeric_curvature(verts, faces)

    return verts, faces, normals, curvature


def generate_menger_sponge(resolution, iteration_depth=2, **kwargs):
    """Generate a Menger sponge via recursive cube subdivision."""
    iteration_depth = max(1, min(int(iteration_depth), 3))

    def _cube_verts_faces(cx, cy, cz, half):
        v = [
            [cx - half, cy - half, cz - half],
            [cx + half, cy - half, cz - half],
            [cx + half, cy + half, cz - half],
            [cx - half, cy + half, cz - half],
            [cx - half, cy - half, cz + half],
            [cx + half, cy - half, cz + half],
            [cx + half, cy + half, cz + half],
            [cx - half, cy + half, cz + half],
        ]
        f = [
            [0,1,2],[0,2,3],
            [4,6,5],[4,7,6],
            [0,4,5],[0,5,1],
            [2,6,7],[2,7,3],
            [0,3,7],[0,7,4],
            [1,5,6],[1,6,2],
        ]
        return v, f

    def _subdivide(centers, half):
        new_centers = []
        new_half = half / 3.0
        for cx, cy, cz in centers:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if (dx == 0) + (dy == 0) + (dz == 0) >= 2:
                            continue
                        new_centers.append((
                            cx + dx * 2 * new_half,
                            cy + dy * 2 * new_half,
                            cz + dz * 2 * new_half,
                        ))
        return new_centers, new_half

    centers = [(0.0, 0.0, 0.0)]
    half = 1.5

    for _ in range(iteration_depth):
        centers, half = _subdivide(centers, half)

    all_verts = []
    all_faces = []
    offset = 0
    for cx, cy, cz in centers:
        v, f = _cube_verts_faces(cx, cy, cz, half)
        all_verts.extend(v)
        all_faces.extend([[fi + offset for fi in face] for face in f])
        offset += 8

    normals = _vertex_normals(all_verts, all_faces)
    curvature = _numeric_curvature(all_verts, all_faces)

    return all_verts, all_faces, normals, curvature


def generate_sierpinski_tetrahedron(resolution, iteration_depth=3, **kwargs):
    """Generate a Sierpinski tetrahedron (Sierpinski triangle in 3D)."""
    iteration_depth = max(1, min(int(iteration_depth), 5))

    def _tet_verts_faces(v0, v1, v2, v3, offset):
        verts = [v0.tolist(), v1.tolist(), v2.tolist(), v3.tolist()]
        faces = [
            [offset, offset+1, offset+2],
            [offset, offset+1, offset+3],
            [offset, offset+2, offset+3],
            [offset+1, offset+2, offset+3],
        ]
        return verts, faces

    def _subdivide_tet(v0, v1, v2, v3):
        m01 = (v0 + v1) / 2
        m02 = (v0 + v2) / 2
        m03 = (v0 + v3) / 2
        m12 = (v1 + v2) / 2
        m13 = (v1 + v3) / 2
        m23 = (v2 + v3) / 2
        return [
            (v0, m01, m02, m03),
            (m01, v1, m12, m13),
            (m02, m12, v2, m23),
            (m03, m13, m23, v3),
        ]

    s = 2.0
    base_verts = [
        np.array([s, s, s]),
        np.array([s, -s, -s]),
        np.array([-s, s, -s]),
        np.array([-s, -s, s]),
    ]

    tets = [tuple(base_verts)]
    for _ in range(iteration_depth):
        new_tets = []
        for tet in tets:
            new_tets.extend(_subdivide_tet(*tet))
        tets = new_tets

    all_verts = []
    all_faces = []
    offset = 0
    for v0, v1, v2, v3 in tets:
        v, f = _tet_verts_faces(v0, v1, v2, v3, offset)
        all_verts.extend(v)
        all_faces.extend(f)
        offset += 4

    normals = _vertex_normals(all_verts, all_faces)
    curvature = _numeric_curvature(all_verts, all_faces)

    return all_verts, all_faces, normals, curvature


def generate_fractal_torus(resolution, iteration_depth=3, R=2.0, **kwargs):
    """Generate a fractal torus with multi-frequency surface deformation."""
    iteration_depth = max(1, min(int(iteration_depth), 6))
    R = float(R)
    r = 0.7
    n = resolution
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.linspace(0, 2 * np.pi, n, endpoint=False)
    U, V = np.meshgrid(u, v, indexing="ij")

    r_deformed = np.full_like(U, r)
    for k in range(1, iteration_depth + 1):
        freq = 2 ** k
        amplitude = r * 0.15 / k
        r_deformed += amplitude * np.sin(freq * U) * np.cos(freq * V)
        r_deformed += amplitude * 0.5 * np.cos(freq * U + freq * V)

    X = (R + r_deformed * np.cos(V)) * np.cos(U)
    Y = (R + r_deformed * np.cos(V)) * np.sin(U)
    Z = r_deformed * np.sin(V)

    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).tolist()
    faces = _triangulate_grid(n, n, closed_u=True, closed_v=True)
    normals = _vertex_normals(verts, faces)
    curvature = _numeric_curvature(verts, faces)

    return verts, faces, normals, curvature


def generate_apollonian_gasket(resolution, iteration_depth=2, **kwargs):
    """Generate an Apollonian gasket — recursively packed mutually tangent spheres."""
    iteration_depth = max(1, min(int(iteration_depth), 3))

    def _descartes_curvature(k1, k2, k3):
        return k1 + k2 + k3 + 2.0 * math.sqrt(abs(k1 * k2 + k2 * k3 + k1 * k3))

    def _sphere_center_from_tangent(c1, r1, c2, r2, c3, r3, r4):
        c1, c2, c3 = np.array(c1), np.array(c2), np.array(c3)
        w1 = 1.0 / (r1 + 1e-12)
        w2 = 1.0 / (r2 + 1e-12)
        w3 = 1.0 / (r3 + 1e-12)
        centroid = (w1 * c1 + w2 * c2 + w3 * c3) / (w1 + w2 + w3)
        mid = (c1 + c2 + c3) / 3.0
        direction = centroid - mid
        d_len = np.linalg.norm(direction)
        if d_len > 1e-12:
            direction /= d_len
        r_avg = (r1 + r2 + r3) / 3.0
        center = mid + direction * (r_avg + r4) * 0.5
        return center.tolist()

    def _uv_sphere(cx, cy, cz, radius, n_lat=8, n_lon=8):
        verts = []
        u_vals = np.linspace(0.01, np.pi - 0.01, n_lat)
        v_vals = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
        for u_val in u_vals:
            for v_val in v_vals:
                x = cx + radius * math.sin(u_val) * math.cos(v_val)
                y = cy + radius * math.sin(u_val) * math.sin(v_val)
                z = cz + radius * math.cos(u_val)
                verts.append([x, y, z])
        faces = _triangulate_grid(n_lat, n_lon, closed_u=False, closed_v=True)
        return verts, faces

    r0 = 0.8
    a = 2.0 * r0
    tet_verts = [
        np.array([1, 1, 1], dtype=float),
        np.array([1, -1, -1], dtype=float),
        np.array([-1, 1, -1], dtype=float),
        np.array([-1, -1, 1], dtype=float),
    ]
    edge_len = np.linalg.norm(tet_verts[0] - tet_verts[1])
    scale_factor = a / edge_len
    tet_verts = [v * scale_factor for v in tet_verts]

    spheres = [(v.tolist(), r0) for v in tet_verts]

    filled_triples = set()

    def _fill_gaps(sphere_list, depth):
        if depth <= 0:
            return []
        new_spheres = []
        n_sph = len(sphere_list)
        for i in range(n_sph):
            for j in range(i + 1, n_sph):
                for k in range(j + 1, n_sph):
                    triple_key = (i, j, k)
                    if triple_key in filled_triples:
                        continue
                    filled_triples.add(triple_key)

                    ci, ri = sphere_list[i]
                    cj, rj = sphere_list[j]
                    ck, rk = sphere_list[k]

                    ki_c = 1.0 / (ri + 1e-12)
                    kj_c = 1.0 / (rj + 1e-12)
                    kk_c = 1.0 / (rk + 1e-12)
                    k_new = _descartes_curvature(ki_c, kj_c, kk_c)
                    r_new = 1.0 / (k_new + 1e-12)

                    if r_new < 0.02:
                        continue

                    c_new = _sphere_center_from_tangent(ci, ri, cj, rj, ck, rk, r_new)
                    new_spheres.append((c_new, r_new))

        if depth > 1 and new_spheres:
            combined = sphere_list + new_spheres
            deeper = _fill_gaps(combined, depth - 1)
            new_spheres.extend(deeper)

        return new_spheres

    additional = _fill_gaps(spheres, iteration_depth)
    all_spheres = spheres + additional

    all_verts = []
    all_faces = []
    all_curv = []
    offset = 0
    for center, radius in all_spheres:
        sv, sf = _uv_sphere(center[0], center[1], center[2], radius)
        all_verts.extend(sv)
        all_faces.extend([[idx + offset for idx in face] for face in sf])
        all_curv.extend([1.0 / (radius * radius)] * len(sv))
        offset += len(sv)

    normals = _vertex_normals(all_verts, all_faces)

    return all_verts, all_faces, normals, all_curv


def generate_hyperbolic_paraboloid(resolution, scale=1.5, **kwargs):
    """Generate a hyperbolic paraboloid (saddle surface)."""
    scale = float(scale)
    n = resolution
    u = np.linspace(-2, 2, n)
    v = np.linspace(-2, 2, n)
    U, V = np.meshgrid(u, v, indexing="ij")

    X = U
    Y = V
    Z = U * V / scale

    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).tolist()
    faces = _triangulate_grid(n, n, closed_u=False, closed_v=False)
    normals = _vertex_normals(verts, faces)

    c2 = scale * scale
    curvature = (-c2 / (c2 + U**2 + V**2)**2).ravel().tolist()

    return verts, faces, normals, curvature


def generate_catenoid(resolution, scale=1.0, **kwargs):
    """Generate a catenoid — a minimal surface of revolution."""
    scale = float(scale)
    if scale < 0.01:
        scale = 0.01
    n = resolution
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.linspace(-2, 2, n)
    U, V = np.meshgrid(u, v, indexing="ij")

    X = scale * np.cosh(V / scale) * np.cos(U)
    Y = scale * np.cosh(V / scale) * np.sin(U)
    Z = V

    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).tolist()
    faces = _triangulate_grid(n, n, closed_u=True, closed_v=False)
    normals = _vertex_normals(verts, faces)

    curvature = (-1.0 / (scale**2 * np.cosh(V / scale)**4)).ravel().tolist()

    return verts, faces, normals, curvature


def generate_helicoid(resolution, pitch=1.0, turns=2, **kwargs):
    """Generate a helicoid — a ruled minimal surface."""
    pitch = float(pitch)
    turns = float(turns)
    n = resolution
    u = np.linspace(0, 2 * np.pi * turns, n)
    v = np.linspace(-1, 1, max(n // 2, 6))
    U, V = np.meshgrid(u, v, indexing="ij")

    X = V * np.cos(pitch * U)
    Y = V * np.sin(pitch * U)
    Z = U

    n_u = n
    n_v = max(n // 2, 6)
    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).tolist()
    faces = _triangulate_grid(n_u, n_v, closed_u=False, closed_v=False)
    normals = _vertex_normals(verts, faces)

    p2 = pitch * pitch
    curvature = (-p2 / (p2 + V**2)**2).ravel().tolist()

    return verts, faces, normals, curvature


def generate_enneper_surface(resolution, order=1, **kwargs):
    """Generate an Enneper surface — a minimal surface with self-intersections."""
    order = int(order)
    n = resolution
    u = np.linspace(-2, 2, n)
    v = np.linspace(-2, 2, n)
    U, V = np.meshgrid(u, v, indexing="ij")

    if order == 1:
        X = U - U**3 / 3.0 + U * V**2
        Y = V - V**3 / 3.0 + V * U**2
        Z = U**2 - V**2
    else:
        X = U - U**(2 * order + 1) / (2 * order + 1) + U * V**(2 * order)
        Y = V - V**(2 * order + 1) / (2 * order + 1) + V * U**(2 * order)
        Z = U**2 - V**2

    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1).tolist()
    faces = _triangulate_grid(n, n, closed_u=False, closed_v=False)
    normals = _vertex_normals(verts, faces)

    if order == 1:
        curvature = (-4.0 / (1.0 + U**2 + V**2)**4).ravel().tolist()
    else:
        curvature = _numeric_curvature(verts, faces)

    return verts, faces, normals, curvature


# ---------------------------------------------------------------------------
# GPU Fractal generators (return shader config, not mesh data)
# ---------------------------------------------------------------------------

def generate_mandelbulb(resolution=None, power=8, maxIter=12, bailout=2.0, **kwargs):
    return {
        "type": "mandelbulb",
        "gpu_fractal": True,
        "shader_type": "mandelbulb",
        "params": {
            "power": float(power),
            "maxIter": int(maxIter),
            "bailout": float(bailout),
        },
        "info": MANIFOLD_INFO.get("mandelbulb", {}),
    }


def generate_julia3d(resolution=None, maxIter=12, **kwargs):
    return {
        "type": "julia3d",
        "gpu_fractal": True,
        "shader_type": "julia3d",
        "params": {
            "maxIter": int(maxIter),
        },
        "info": MANIFOLD_INFO.get("julia3d", {}),
    }


def generate_mandelbox(resolution=None, scale=2, minRadius=0.5, maxIter=15, **kwargs):
    return {
        "type": "mandelbox",
        "gpu_fractal": True,
        "shader_type": "mandelbox",
        "params": {
            "scale": float(scale),
            "minRadius": float(minRadius),
            "maxIter": int(maxIter),
        },
        "info": MANIFOLD_INFO.get("mandelbox", {}),
    }


def generate_sierpinski_gpu(resolution=None, scale=2, offset=1.0, maxIter=15, **kwargs):
    return {
        "type": "sierpinski",
        "gpu_fractal": True,
        "shader_type": "sierpinski",
        "params": {
            "scale": float(scale),
            "offset": float(offset),
            "maxIter": int(maxIter),
        },
        "info": MANIFOLD_INFO.get("sierpinski", {}),
    }


def generate_kalibox(resolution=None, scale=-1.5, minRadius=0.5, fixedRadius=1.0,
                     foldAngle=1.0, maxIter=12, **kwargs):
    return {
        "type": "kalibox",
        "gpu_fractal": True,
        "shader_type": "kalibox",
        "params": {
            "scale": float(scale),
            "minRadius": float(minRadius),
            "fixedRadius": float(fixedRadius),
            "foldAngle": float(foldAngle),
            "maxIter": int(maxIter),
        },
        "info": MANIFOLD_INFO.get("kalibox", {}),
    }


def generate_pseudokleinian(resolution=None, csize_x=0.808, csize_z=1.167,
                             minRadius=0.5, maxIter=15, **kwargs):
    return {
        "type": "pseudokleinian",
        "gpu_fractal": True,
        "shader_type": "pseudokleinian",
        "params": {
            "csize_x": float(csize_x),
            "csize_z": float(csize_z),
            "minRadius": float(minRadius),
            "maxIter": int(maxIter),
        },
        "info": MANIFOLD_INFO.get("pseudokleinian", {}),
    }


def generate_amazingsurf(resolution=None, scale=-1.5, minRadius=0.5,
                          fixedRadius=1.0, maxIter=15, **kwargs):
    return {
        "type": "amazingsurf",
        "gpu_fractal": True,
        "shader_type": "amazingsurf",
        "params": {
            "scale": float(scale),
            "minRadius": float(minRadius),
            "fixedRadius": float(fixedRadius),
            "maxIter": int(maxIter),
        },
        "info": MANIFOLD_INFO.get("amazingsurf", {}),
    }


def generate_mengermbox(resolution=None, scale=3.0, minRadius=0.5,
                         fixedRadius=1.0, maxIter=15, **kwargs):
    return {
        "type": "mengermbox",
        "gpu_fractal": True,
        "shader_type": "mengermbox",
        "params": {
            "scale": float(scale),
            "minRadius": float(minRadius),
            "fixedRadius": float(fixedRadius),
            "maxIter": int(maxIter),
        },
        "info": MANIFOLD_INFO.get("mengermbox", {}),
    }


def generate_bristorbrot(resolution=None, maxIter=12, bailout=4.0, **kwargs):
    return {
        "type": "bristorbrot",
        "gpu_fractal": True,
        "shader_type": "bristorbrot",
        "params": {
            "maxIter": int(maxIter),
            "bailout": float(bailout),
        },
        "info": MANIFOLD_INFO.get("bristorbrot", {}),
    }


def generate_amazingbox(resolution=None, scale=-1.5, minRadius=0.5,
                         fixedRadius=1.0, rotAngle=0.5, maxIter=15, **kwargs):
    return {
        "type": "amazingbox",
        "gpu_fractal": True,
        "shader_type": "amazingbox",
        "params": {
            "scale": float(scale),
            "minRadius": float(minRadius),
            "fixedRadius": float(fixedRadius),
            "rotAngle": float(rotAngle),
            "maxIter": int(maxIter),
        },
        "info": MANIFOLD_INFO.get("amazingbox", {}),
    }


def generate_quatmandelbrot(resolution=None, sliceW=0.0, rotXW=0.0, rotYW=0.0,
                             maxIter=12, bailout=4.0, **kwargs):
    return {
        "type": "quatmandelbrot",
        "gpu_fractal": True,
        "shader_type": "quatmandelbrot",
        "params": {
            "sliceW": float(sliceW),
            "rotXW": float(rotXW),
            "rotYW": float(rotYW),
            "maxIter": int(maxIter),
            "bailout": float(bailout),
        },
        "info": MANIFOLD_INFO.get("quatmandelbrot", {}),
    }


# ---------------------------------------------------------------------------
# Registry dictionaries
# ---------------------------------------------------------------------------

GENERATORS = {
    "torus": generate_torus,
    "klein_bottle": generate_klein_bottle,
    "mobius_strip": generate_mobius_strip,
    "sphere": generate_sphere,
    "projective_plane": generate_projective_plane,
    "menger_sponge": generate_menger_sponge,
    "sierpinski_tetrahedron": generate_sierpinski_tetrahedron,
    "fractal_torus": generate_fractal_torus,
    "apollonian_gasket": generate_apollonian_gasket,
    "hyperbolic_paraboloid": generate_hyperbolic_paraboloid,
    "catenoid": generate_catenoid,
    "helicoid": generate_helicoid,
    "enneper_surface": generate_enneper_surface,
    "mandelbulb": generate_mandelbulb,
    "julia3d": generate_julia3d,
    "mandelbox": generate_mandelbox,
    "sierpinski": generate_sierpinski_gpu,
    "kalibox": generate_kalibox,
    "pseudokleinian": generate_pseudokleinian,
    "amazingsurf": generate_amazingsurf,
    "mengermbox": generate_mengermbox,
    "bristorbrot": generate_bristorbrot,
    "amazingbox": generate_amazingbox,
    "quatmandelbrot": generate_quatmandelbrot,
}

MANIFOLD_PARAMS = {
    "torus": {
        "R": {"label": "Major Radius", "min": 0.5, "max": 5.0, "default": 2.0, "step": 0.01},
        "r": {"label": "Minor Radius", "min": 0.1, "max": 2.0, "default": 0.7, "step": 0.01},
    },
    "klein_bottle": {
        "scale": {"label": "Scale", "min": 0.5, "max": 4.0, "default": 2.0, "step": 0.01},
    },
    "mobius_strip": {
        "width": {"label": "Strip Width", "min": 0.1, "max": 1.0, "default": 0.4, "step": 0.01},
    },
    "sphere": {
        "radius": {"label": "Radius", "min": 0.3, "max": 4.0, "default": 1.5, "step": 0.01},
    },
    "projective_plane": {},
    "menger_sponge": {
        "iteration_depth": {"label": "Iteration Depth", "min": 1, "max": 3, "default": 2, "step": 1},
    },
    "sierpinski_tetrahedron": {
        "iteration_depth": {"label": "Iteration Depth", "min": 1, "max": 5, "default": 3, "step": 1},
    },
    "fractal_torus": {
        "iteration_depth": {"label": "Harmonic Layers", "min": 1, "max": 6, "default": 3, "step": 1},
        "R": {"label": "Major Radius", "min": 0.5, "max": 5.0, "default": 2.0, "step": 0.01},
    },
    "apollonian_gasket": {
        "iteration_depth": {"label": "Iteration Depth", "min": 1, "max": 3, "default": 2, "step": 1},
    },
    "hyperbolic_paraboloid": {
        "scale": {"label": "Scale", "min": 0.5, "max": 5.0, "default": 1.5, "step": 0.01},
    },
    "catenoid": {
        "scale": {"label": "Scale", "min": 0.1, "max": 3.0, "default": 1.0, "step": 0.01},
    },
    "helicoid": {
        "pitch": {"label": "Pitch", "min": 0.1, "max": 5.0, "default": 1.0, "step": 0.01},
        "turns": {"label": "Turns", "min": 0.5, "max": 5.0, "default": 2.0, "step": 0.1},
    },
    "enneper_surface": {
        "order": {"label": "Order", "min": 1, "max": 3, "default": 1, "step": 1},
    },
    "mandelbulb": {
        "power": {"label": "Power", "min": 0.1, "max": 200, "default": 8, "step": 0.05},
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 12, "step": 1},
        "bailout": {"label": "Bailout", "min": 0.01, "max": 200, "default": 2.0, "step": 0.01},
    },
    "julia3d": {
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 12, "step": 1},
        "juliaC_x": {"label": "Julia C.x", "min": -20, "max": 20, "default": -0.4, "step": 0.01},
        "juliaC_y": {"label": "Julia C.y", "min": -20, "max": 20, "default": 0.6, "step": 0.01},
        "juliaC_z": {"label": "Julia C.z", "min": -20, "max": 20, "default": 0.2, "step": 0.01},
        "juliaC_w": {"label": "Julia C.w", "min": -20, "max": 20, "default": -0.3, "step": 0.01},
    },
    "mandelbox": {
        "scale": {"label": "Scale", "min": -5, "max": 5, "default": -2, "step": 0.01},
        "minRadius": {"label": "Min Radius", "min": 0.1, "max": 1.2, "default": 0.5, "step": 0.01},
        "fixedRadius": {"label": "Fixed Radius", "min": 0.001, "max": 3, "default": 1.0, "step": 0.01},
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 15, "step": 1},
    },
    "sierpinski": {
        "scale": {"label": "Scale", "min": 1.5, "max": 3, "default": 2, "step": 0.01},
        "offset": {"label": "Vertex Offset", "min": 0.5, "max": 2, "default": 1.0, "step": 0.01},
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 15, "step": 1},
    },
    "kalibox": {
        "scale": {"label": "Scale", "min": -3, "max": 3, "default": -1.5, "step": 0.01},
        "minRadius": {"label": "Min Radius", "min": 0.1, "max": 1.2, "default": 0.5, "step": 0.01},
        "fixedRadius": {"label": "Fixed Radius", "min": 0.001, "max": 3, "default": 1.0, "step": 0.01},
        "foldAngle": {"label": "Fold Angle", "min": 0, "max": 3.14, "default": 1.0, "step": 0.01},
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 12, "step": 1},
    },
    "pseudokleinian": {
        "csize_x": {"label": "CSize X", "min": 0.1, "max": 2.0, "default": 0.808, "step": 0.01},
        "csize_z": {"label": "CSize Z", "min": 0.1, "max": 2.0, "default": 1.167, "step": 0.01},
        "minRadius": {"label": "Min Radius", "min": 0.1, "max": 1.2, "default": 0.5, "step": 0.01},
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 15, "step": 1},
    },
    "amazingsurf": {
        "scale": {"label": "Scale", "min": -3, "max": 3, "default": -1.5, "step": 0.01},
        "minRadius": {"label": "Min Radius", "min": 0.1, "max": 1.2, "default": 0.5, "step": 0.01},
        "fixedRadius": {"label": "Fixed Radius", "min": 0.001, "max": 3, "default": 1.0, "step": 0.01},
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 15, "step": 1},
    },
    "mengermbox": {
        "scale": {"label": "Scale", "min": -5, "max": 5, "default": 3.0, "step": 0.01},
        "minRadius": {"label": "Min Radius", "min": 0.1, "max": 1.2, "default": 0.5, "step": 0.01},
        "fixedRadius": {"label": "Fixed Radius", "min": 0.001, "max": 3, "default": 1.0, "step": 0.01},
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 15, "step": 1},
    },
    "bristorbrot": {
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 12, "step": 1},
        "bailout": {"label": "Bailout", "min": 1, "max": 20, "default": 4.0, "step": 0.1},
    },
    "amazingbox": {
        "scale": {"label": "Scale", "min": -3, "max": 3, "default": -1.5, "step": 0.01},
        "minRadius": {"label": "Min Radius", "min": 0.1, "max": 1.2, "default": 0.5, "step": 0.01},
        "fixedRadius": {"label": "Fixed Radius", "min": 0.001, "max": 3, "default": 1.0, "step": 0.01},
        "rotAngle": {"label": "Rotation Angle", "min": 0, "max": 3.14, "default": 0.5, "step": 0.01},
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 15, "step": 1},
    },
    "quatmandelbrot": {
        "sliceW": {"label": "4D Slice W", "min": -1.5, "max": 1.5, "default": 0.0, "step": 0.01},
        "rotXW": {"label": "4D Rotate XW", "min": 0, "max": 6.28, "default": 0.0, "step": 0.01},
        "rotYW": {"label": "4D Rotate YW", "min": 0, "max": 6.28, "default": 0.0, "step": 0.01},
        "maxIter": {"label": "Max Iterations", "min": 1, "max": 100, "default": 12, "step": 1},
        "bailout": {"label": "Bailout", "min": 1, "max": 20, "default": 4.0, "step": 0.1},
    },
}

MANIFOLD_INFO = {
    "torus": {"orientable": True, "euler_characteristic": 0, "genus": 1, "category": "classic"},
    "klein_bottle": {"orientable": False, "euler_characteristic": 0, "genus": None, "category": "classic"},
    "mobius_strip": {"orientable": False, "euler_characteristic": 0, "genus": None, "category": "classic"},
    "sphere": {"orientable": True, "euler_characteristic": 2, "genus": 0, "category": "classic"},
    "projective_plane": {"orientable": False, "euler_characteristic": 1, "genus": None, "category": "classic"},
    "menger_sponge": {"orientable": True, "euler_characteristic": None, "genus": None, "category": "fractal"},
    "sierpinski_tetrahedron": {"orientable": True, "euler_characteristic": None, "genus": None, "category": "fractal"},
    "fractal_torus": {"orientable": True, "euler_characteristic": 0, "genus": 1, "category": "fractal"},
    "apollonian_gasket": {"orientable": True, "euler_characteristic": None, "genus": None, "category": "fractal"},
    "hyperbolic_paraboloid": {"orientable": True, "euler_characteristic": 1, "genus": 0, "category": "classic"},
    "catenoid": {"orientable": True, "euler_characteristic": 0, "genus": 0, "category": "classic"},
    "helicoid": {"orientable": True, "euler_characteristic": 0, "genus": 0, "category": "classic"},
    "enneper_surface": {"orientable": True, "euler_characteristic": 1, "genus": 0, "category": "classic"},
    "mandelbulb": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
    "julia3d": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
    "mandelbox": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
    "sierpinski": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
    "kalibox": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
    "pseudokleinian": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
    "amazingsurf": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
    "mengermbox": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
    "bristorbrot": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
    "amazingbox": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
    "quatmandelbrot": {"orientable": None, "euler_characteristic": None, "genus": None, "category": "gpu_fractal"},
}
