"""Preset store — CRUD for saved manifold configurations.

Extracted from app.py for use by both Flask and FastAPI (GPU server).
"""

import json
import os

MAX_PRESETS = 50

# 12 curated default presets — psychedelic combos of manifolds + effects
DEFAULT_PRESETS = [
    {
        "name": "Neon Torus",
        "builtin": True,
        "manifold": "torus",
        "resolution": 60,
        "params": {"R": 2.0, "r": 0.7},
        "displayMode": "parametric",
        "palette": "neon",
        "bloom": True,
        "bloomStrength": 1.2,
        "chromatic": True,
        "chromaticAmount": 0.008,
        "grain": False,
        "grainIntensity": 0.15,
        "autoRotate": True,
        "rotateSpeed": 1.5,
    },
    {
        "name": "Klein Bottle Dream",
        "builtin": True,
        "manifold": "klein_bottle",
        "resolution": 50,
        "params": {"scale": 2.5},
        "displayMode": "parametric",
        "palette": "synthwave",
        "bloom": True,
        "bloomStrength": 0.9,
        "chromatic": True,
        "chromaticAmount": 0.012,
        "grain": True,
        "grainIntensity": 0.08,
        "autoRotate": True,
        "rotateSpeed": 0.8,
    },
    {
        "name": "Cosmic Sphere",
        "builtin": True,
        "manifold": "sphere",
        "resolution": 80,
        "params": {"radius": 2.0},
        "displayMode": "solid",
        "palette": "cosmic",
        "bloom": True,
        "bloomStrength": 1.5,
        "chromatic": False,
        "chromaticAmount": 0.005,
        "grain": False,
        "grainIntensity": 0.15,
        "autoRotate": True,
        "rotateSpeed": 0.5,
    },
    {
        "name": "Fractal Torus Pulse",
        "builtin": True,
        "manifold": "fractal_torus",
        "resolution": 50,
        "params": {"iteration_depth": 4, "R": 2.0},
        "displayMode": "parametric",
        "palette": "fire",
        "bloom": True,
        "bloomStrength": 1.8,
        "chromatic": True,
        "chromaticAmount": 0.015,
        "grain": True,
        "grainIntensity": 0.12,
        "autoRotate": True,
        "rotateSpeed": 2.0,
    },
    {
        "name": "Menger Void",
        "builtin": True,
        "manifold": "menger_sponge",
        "resolution": 30,
        "params": {"iteration_depth": 2},
        "displayMode": "solid",
        "palette": "ocean",
        "bloom": True,
        "bloomStrength": 0.6,
        "chromatic": False,
        "chromaticAmount": 0.005,
        "grain": False,
        "grainIntensity": 0.15,
        "autoRotate": True,
        "rotateSpeed": 1.0,
    },
    {
        "name": "Mandelbulb Power 8",
        "builtin": True,
        "manifold": "mandelbulb",
        "resolution": 30,
        "params": {"power": 8, "maxIter": 12, "bailout": 2.0},
        "displayMode": "solid",
        "palette": "psychedelic",
        "bloom": True,
        "bloomStrength": 1.0,
        "chromatic": True,
        "chromaticAmount": 0.010,
        "grain": False,
        "grainIntensity": 0.15,
        "autoRotate": False,
        "rotateSpeed": 1.0,
    },
    {
        "name": "Julia Dreamer",
        "builtin": True,
        "manifold": "julia3d",
        "resolution": 30,
        "params": {"maxIter": 14},
        "displayMode": "solid",
        "palette": "aurora",
        "bloom": True,
        "bloomStrength": 1.3,
        "chromatic": True,
        "chromaticAmount": 0.006,
        "grain": True,
        "grainIntensity": 0.05,
        "autoRotate": False,
        "rotateSpeed": 1.0,
    },
    {
        "name": "Mandelbox Cathedral",
        "builtin": True,
        "manifold": "mandelbox",
        "resolution": 30,
        "params": {"scale": 2.0, "minRadius": 0.5, "maxIter": 15},
        "displayMode": "solid",
        "palette": "neon",
        "bloom": True,
        "bloomStrength": 0.8,
        "chromatic": False,
        "chromaticAmount": 0.005,
        "grain": False,
        "grainIntensity": 0.15,
        "autoRotate": False,
        "rotateSpeed": 1.0,
    },
    {
        "name": "Enneper Waves",
        "builtin": True,
        "manifold": "enneper_surface",
        "resolution": 60,
        "params": {"order": 1},
        "displayMode": "parametric",
        "palette": "ocean",
        "bloom": True,
        "bloomStrength": 1.1,
        "chromatic": True,
        "chromaticAmount": 0.009,
        "grain": False,
        "grainIntensity": 0.15,
        "autoRotate": True,
        "rotateSpeed": 1.2,
    },
    {
        "name": "Hyperbolic Saddle",
        "builtin": True,
        "manifold": "hyperbolic_paraboloid",
        "resolution": 50,
        "params": {"scale": 1.5},
        "displayMode": "wireframe",
        "palette": "matrix",
        "bloom": True,
        "bloomStrength": 2.0,
        "chromatic": False,
        "chromaticAmount": 0.005,
        "grain": False,
        "grainIntensity": 0.15,
        "autoRotate": True,
        "rotateSpeed": 0.7,
    },
    {
        "name": "Apollonian Nebula",
        "builtin": True,
        "manifold": "apollonian_gasket",
        "resolution": 15,
        "params": {"iteration_depth": 2},
        "displayMode": "parametric",
        "palette": "cosmic",
        "bloom": True,
        "bloomStrength": 1.6,
        "chromatic": True,
        "chromaticAmount": 0.020,
        "grain": True,
        "grainIntensity": 0.10,
        "autoRotate": True,
        "rotateSpeed": 0.4,
    },
    {
        "name": "Mobius Acid Trip",
        "builtin": True,
        "manifold": "mobius_strip",
        "resolution": 70,
        "params": {"width": 0.6},
        "displayMode": "parametric",
        "palette": "psychedelic",
        "bloom": True,
        "bloomStrength": 2.2,
        "chromatic": True,
        "chromaticAmount": 0.025,
        "grain": True,
        "grainIntensity": 0.18,
        "autoRotate": True,
        "rotateSpeed": 3.0,
    },
]


class PresetStore:
    """File-backed preset storage with default merging."""

    def __init__(self, path=None):
        self.path = path or os.path.join(os.path.dirname(__file__), "..", "presets.json")

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path, "r") as f:
                data = json.load(f)
        else:
            data = {"presets": []}

        # Ensure all defaults are present (by name)
        existing_names = {p["name"] for p in data["presets"]}
        for default in DEFAULT_PRESETS:
            if default["name"] not in existing_names:
                data["presets"].insert(0, default)

        return data

    def _save(self, data):
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2)

    def list_all(self):
        return self._load()

    def get(self, name):
        data = self._load()
        for preset in data["presets"]:
            if preset["name"] == name:
                return preset
        return None

    def save(self, body):
        name = body.get("name", "").strip()
        if not name:
            return {"error": "Preset name cannot be empty"}, 400

        data = self._load()

        # Check if overwriting a builtin
        for preset in data["presets"]:
            if preset["name"] == name and preset.get("builtin"):
                return {"error": "Cannot overwrite built-in preset"}, 403

        # Remove existing with same name (overwrite)
        data["presets"] = [p for p in data["presets"] if p["name"] != name]

        # Enforce max limit (excluding builtins)
        user_presets = [p for p in data["presets"] if not p.get("builtin")]
        if len(user_presets) >= MAX_PRESETS:
            return {"error": f"Maximum {MAX_PRESETS} user presets reached"}, 400

        body["builtin"] = False
        data["presets"].append(body)
        self._save(data)

        return {"status": "saved", "name": name}, 201

    def delete(self, name):
        data = self._load()

        for preset in data["presets"]:
            if preset["name"] == name:
                if preset.get("builtin"):
                    return {"error": "Cannot delete built-in preset"}, 403
                data["presets"] = [p for p in data["presets"] if p["name"] != name]
                self._save(data)
                return {"status": "deleted", "name": name}, 200

        return {"error": f"Preset not found: {name}"}, 404
