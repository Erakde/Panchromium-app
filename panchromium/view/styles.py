# SPDX-License-Identifier: MIT
"""Looks for the 3D view: shading, lights, background and overlay text, as plain data.

A style changes only how the picture is drawn, never what is in it. Its lights and
material go to the Blender script too, so the render is lit like the view.
"""
from __future__ import annotations

import html
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, replace
from functools import reduce
from pathlib import Path

import numpy as np

from ..core.elements import hex_to_rgb


@dataclass(frozen=True)
class Light:
    """A distant light that moves with the camera, as in the view and in the Blender script."""
    position: tuple[float, float, float]   # relative to the camera: +x right, +y up, +z towards the viewer
    intensity: float = 1.0
    color: str = "#ffffff"

    @property
    def angles(self) -> tuple[float, float]:
        """(across, height) in degrees: across 0 is from the viewer, +90 from the right, ±180 from behind;
        height +90 is from straight above."""
        x, y, z = np.asarray(self.position, float) / (np.linalg.norm(self.position) or 1.0)
        return math.degrees(math.atan2(x, z)), math.degrees(math.asin(float(np.clip(y, -1.0, 1.0))))

    def aimed(self, across: float, height: float) -> Light:
        """This light moved to come from the direction given in degrees (see `angles`)."""
        a, h = math.radians(across), math.radians(height)
        pos = (math.cos(h) * math.sin(a), math.sin(h), math.cos(h) * math.cos(a))
        return replace(self, position=tuple(round(v, 6) for v in pos))


MAX_LIGHTS = 6


@dataclass(frozen=True)
class Lighting:
    """The lights and the ambient (fill from every side) of a picture."""
    lights: tuple[Light, ...]
    ambient: float = 0.0

    def to_json(self) -> str:
        return json.dumps({"ambient": self.ambient, "lights": [
            {"position": list(li.position), "intensity": li.intensity, "color": li.color} for li in self.lights]})

    @staticmethod
    def from_json(text: str) -> Lighting | None:
        """None when the text is not saved lighting."""
        try:
            d = json.loads(text)
            lights = tuple(Light(tuple(float(v) for v in li["position"]), float(li["intensity"]), str(li["color"]))
                           for li in d["lights"])
            return Lighting(lights[:MAX_LIGHTS], float(d["ambient"]))
        except (TypeError, ValueError, KeyError):
            return None


STYLE_MATERIAL = "From style"      # the name of a style's own finish
MATERIAL_PARAMS = ("metallic", "roughness", "specular", "coat", "sheen", "subsurface", "glow", "lamp")
LAMP_STRENGTH = 30.0   # a lamp at 100 % in Blender throws as much light as a ball glowing at this strength
LAMP_HOT = 4.0        # a lamp's bulb is up to this many times brighter in its middle: a hot, pale centre
LAMP_SURFACE = 4.5     # how fast its bulb brightens: fully on (0.9, still coloured) from 20 %. Below that it
                       # dims, its hot centre fading towards the rim; the halo starts at about 6 %


@dataclass(frozen=True)
class Material:
    """A surface for atoms and bonds, in the terms of Blender's Principled BSDF; every value is 0 to 1.

    The Blender script gets these values as they are. The view has no reflections or light inside the
    surface, so it shows a close Phong likeness (see `phong`): coat and metal show well, sheen and
    subsurface only as a softer shading."""
    name: str = "Custom"
    metallic: float = 0.0     # 0 plastic, paint, ceramic; 1 metal: the highlight takes the atom's colour
    roughness: float = 0.5    # 0 a mirror-sharp highlight, 1 a broad dull one
    specular: float = 0.5     # how strong the highlight of a non-metal is; 0.5 is most plastics
    coat: float = 0.0         # a clear glossy layer on top, as on a billiard ball or varnish
    sheen: float = 0.0        # a soft bright rim at grazing angles, as on velvet or cloth
    subsurface: float = 0.0   # light that enters and scatters, as in wax, ivory or skin
    glow: float = 0.0         # light of its own, in the atom's colour
    lamp: float = 0.0         # Blender: a real light source that lights its surroundings (atoms only)

    def values(self) -> tuple[float, ...]:
        return tuple(getattr(self, p) for p in MATERIAL_PARAMS)

    def same_surface(self, other: Material | None) -> bool:
        """Whether the two look the same, whatever their names."""
        return other is not None and self.values() == other.values()

    def to_dict(self) -> dict:
        return {"name": self.name, **{p: getattr(self, p) for p in MATERIAL_PARAMS}}

    @staticmethod
    def from_dict(d: dict) -> Material | None:
        """None when the dictionary is not a saved material. Values are kept between 0 and 1."""
        try:
            return Material(str(d["name"]), **{p: min(max(float(d.get(p, 0.0)), 0.0), 1.0) for p in MATERIAL_PARAMS})
        except (TypeError, ValueError, KeyError):
            return None

    def phong(self, diffuse: float = 1.0, ambient: float = 0.0) -> dict:
        """Keyword arguments for pyvista's add_mesh that look like this material under VTK's Phong lighting.

        `diffuse` and `ambient` are the style's and the lighting's. The highlight's colour is `highlight`."""
        m = self.metallic
        rough = min(self.roughness, self.roughness + (0.06 - self.roughness) * self.coat)   # the coat is sharp
        power = min(max(2.0 / max(rough, 0.05) ** 4 - 2.0, 1.0), 128.0)      # GGX roughness to Blinn-Phong
        spec = (self.specular * (1 - m) + m) * (1 - 0.7 * rough) + 0.6 * self.coat
        spec *= 1 - 0.5 * self.sheen
        glow = min(self.glow + self.lamp, 1.0)      # the view lights nothing else: a lamp just looks bright
        dif = diffuse * (1 - 0.7 * m) * (1 - 0.3 * self.subsurface) * (1 - 0.6 * glow)
        amb = ambient + 0.15 * m + 0.25 * self.subsurface + 0.1 * self.sheen    # stand-ins for reflected light
        amb += (1 - amb) * 0.8 * glow
        return dict(smooth_shading=True, ambient=round(min(amb, 1.0), 4), diffuse=round(dif, 4),
                    specular=round(min(max(spec, 0.0), 1.0), 4), specular_power=round(power, 2))

    def highlight(self, color: str | None) -> tuple[float, float, float]:
        """The highlight's colour: white, tinted towards `color` as far as the material is metal.
        None gives white (a mesh of several colours has one highlight colour)."""
        white = np.ones(3)
        tint = np.asarray(hex_to_rgb(color)) if color else white
        return tuple(float(v) for v in white + (tint - white) * self.metallic)


# Ready-made surfaces. They change only the finish: the colours stay the atoms' own.
MATERIALS: dict[str, Material] = {m.name: m for m in (
    Material("Plastic", roughness=0.5, specular=0.5),
    Material("Glossy", roughness=0.35, specular=0.5, coat=1.0),
    Material("Matte", roughness=0.9, specular=0.2),
    Material("Ivory", roughness=0.4, specular=0.4, coat=0.3, subsurface=0.4),
    Material("Porcelain", roughness=0.2, specular=0.5, coat=0.8, subsurface=0.15),
    Material("Wax", roughness=0.5, specular=0.35, subsurface=0.8),
    Material("Velvet", roughness=0.8, specular=0.2, sheen=1.0),
    Material("Chrome", metallic=1.0, roughness=0.12),
    Material("Brushed metal", metallic=1.0, roughness=0.4),
    Material("Car paint", metallic=0.6, roughness=0.35, coat=1.0),
    Material("Glow", roughness=0.5, specular=0.3, glow=0.8),
    Material("Lamp", roughness=0.5, specular=0.3, lamp=0.2),
)}
MATERIAL_TIPS = {
    "Plastic": "Smooth plastic: the atom's colour with a soft white highlight.",
    "Glossy": "A clear glossy coat over colour, like a billiard ball or a sweet.",
    "Matte": "No shine at all, like chalk or clay.",
    "Ivory": "Creamy and soft: light sinks a little into the surface under a faint polish.",
    "Porcelain": "Glazed ceramic: a bright, sharp glaze highlight over a soft body.",
    "Wax": "Light glows through the surface, like a candle.",
    "Velvet": "Cloth-like: dull, with a bright rim at the edges (fully only in Blender).",
    "Chrome": "Polished metal: a sharp highlight in the atom's own colour.",
    "Brushed metal": "Satin metal: a broad highlight in the atom's own colour.",
    "Car paint": "Metallic paint under a clear coat.",
    "Glow": "The atom gives off its own light, so it stays bright in the dark.",
    "Lamp": "The atom is a real light in Blender: a bulb in its own colour that lights up the polyhedron\n"
            "faces and the floor around it. Best with Cycles. In the view it only looks bright.",
}


def material_from_dicts(items) -> list[Material]:
    """Saved materials, skipping any that are damaged."""
    out = []
    for d in items if isinstance(items, list) else []:
        m = Material.from_dict(d) if isinstance(d, dict) else None
        if m is not None:
            out.append(m)
    return out


@dataclass(frozen=True)
class PolyFinish:
    """A surface for coordination polyhedra. The opacity stays the user's; choosing a finish sets it to `opacity`.

    Glass is drawn in the view with a highlight of its own and faces that show more as they turn edge-on, as
    real glass does (see render.glass_shade). In Blender it is real glass: light passes through, tinted by the
    polyhedron's colour, and the opacity sets how strong the tint is."""
    name: str
    opacity: float               # the opacity it starts at when chosen
    glass: bool = False
    roughness: float = 0.5       # 0 sharp highlight and clear glass, higher blurs it (frosted)
    gloss: float = 0.0           # how bright the highlight is in the view
    rim: float = 0.0             # glass: how much more a face shows when seen edge-on
    coat: float = 0.0            # Blender: a clear glossy layer, the reflections on glass
    ior: float = 1.0             # Blender: how much the glass bends light; 1 keeps the centre atom undistorted

    @property
    def shine(self) -> float:
        """Blinn-Phong power of the highlight."""
        return float(min(max(2.0 / max(self.roughness, 0.05) ** 4 - 2.0, 4.0), 160.0))


DEFAULT_POLY_FINISH = "Flat"
POLY_FINISHES: dict[str, PolyFinish] = {f.name: f for f in (
    PolyFinish("Flat", 0.6),
    PolyFinish("Satin", 0.85, roughness=0.4, gloss=0.35, coat=0.2),
    PolyFinish("Clear glass", 0.15, glass=True, roughness=0.15, gloss=1.0, rim=0.8, coat=1.0),
    PolyFinish("Tinted glass", 0.35, glass=True, roughness=0.15, gloss=1.0, rim=0.7, coat=1.0),
    PolyFinish("Frosted glass", 0.5, glass=True, roughness=0.45, gloss=0.45, rim=0.4, coat=0.3, ior=1.45),
)}
POLY_FINISH_TIPS = {
    "Flat": "Plain see-through colour, as before.",
    "Satin": "Soft, nearly solid colour with a gentle sheen on the faces that face the light.",
    "Clear glass": "Almost clear glass with a faint tint: bright highlights and edges, the inside in full view.",
    "Tinted glass": "Glass softly tinted in the polyhedron's colour, with bright highlights.",
    "Frosted glass": "Milky glass: a soft glow of colour that blurs what is inside (in Blender).",
}


@dataclass(frozen=True)
class Text:
    """One line of overlay text, `x`, `y` pixels in from a corner of the view, so lines never run together."""
    text: str
    x: int
    y: int
    size: int
    color: str
    font: str = "sans"     # sans, serif, serif-italic or mono
    corner: str = "top-left"   # top-left, bottom-left or bottom-right
    hint: bool = False         # help for the live view, left out of saved images


# How the contour is coloured: the style's own colour, a grey, or a shade of the colour of what it outlines.
CONTOUR_MODES = {"style": "Style's colour", "gray": "Grey", "object": "Shade of the object"}
DEFAULT_SHADE = 0.35


@dataclass(frozen=True)
class ViewStyle:
    name: str
    blurb: str
    background: tuple[str, str]           # bottom, top of a vertical gradient
    pattern: str | None = None            # drawn over the background: "grid", "paper" or None
    pattern_color: str = "#ffffff"
    pattern_opacity: float = 0.0
    line_color: str = "#cbd5e1"            # unit cell and polyhedron edges
    line_opacity: float = 1.0
    line_width: float = 2.0
    atom_res: int = 24                    # sphere segments
    bond_res: int = 12                    # tube sides
    smooth: bool = True
    ambient: float = 0.0
    diffuse: float = 1.0
    specular: float = 0.5
    specular_power: float = 30.0
    pbr: bool = False
    metallic: float = 0.0
    roughness: float = 0.5
    ssao: bool = False
    outline: str | None = None            # cel-shading outline colour, None for no outline
    outline_width: float = 0.06           # Å
    outline_mode: str = "style"           # the contour's colour: "style" (outline), "gray" or "object" (see CONTOUR_MODES)
    outline_shade: float = DEFAULT_SHADE  # gray: 0 black to 1 white; object: 0 black to 1 the object's own colour
    glow: bool = False                    # soft halo around the cell lines
    shader: str | None = None             # "pencil": hand-hatched colour-pencil shading of atoms and bonds
    lights: tuple[Light, ...] = ()
    plate: str | None = None              # overlay text layout: "neon" (retired Neon style) or None
    default_material: str = "Plastic"     # the ready-made material (MATERIALS) atoms and bonds start with
    text_color: str = "#e6edf3"
    muted_color: str = "#8b98a9"
    accent_color: str = "#ffffff"

    @property
    def dark(self) -> bool:
        r, g, b = hex_to_rgb(self.background[0])
        return 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5

    @property
    def lighting(self) -> Lighting:
        """The style's own lights, before any change by hand."""
        return Lighting(self.lights, self.ambient)

    @property
    def roughness_like(self) -> float:
        """A physically based roughness that gives about the same highlight as the style's shininess."""
        if self.pbr:
            return self.roughness
        if self.specular <= 0:
            return 1.0
        return round(min((2.0 / (self.specular_power + 2.0)) ** 0.25, 1.0), 3)   # Blinn-Phong to GGX

    @property
    def own_material(self) -> Material:
        """The style's own finish as a Material, the starting point when it is changed by hand."""
        return Material(STYLE_MATERIAL, metallic=self.metallic if self.pbr else 0.0, roughness=self.roughness_like,
                        specular=round(min(max(self.specular, 0.0), 1.0), 3))

    def contour_rgb(self, rgb) -> np.ndarray:
        """The contour's colour (0 to 1) around things of colour `rgb` (0 to 1, one (3,) or many (N, 3))."""
        rgb = np.asarray(rgb, float)
        if self.outline_mode == "gray":
            return np.full(rgb.shape, self.outline_shade)
        if self.outline_mode == "object":
            return rgb * self.outline_shade
        return np.broadcast_to(np.array(hex_to_rgb(self.outline or "#000000")), rgb.shape).copy()

    def material(self, ambient: float | None = None, surface: Material | None = None) -> dict:
        """Keyword arguments for pyvista's add_mesh, shared by atoms, bonds and partial sites.

        `ambient` replaces the style's own, when the lighting has been changed by hand. A `surface` replaces
        the style's finish; the pencil style keeps drawing in pencil."""
        if surface is not None and self.shader != "pencil":
            return surface.phong(self.diffuse, self.ambient if ambient is None else ambient)
        kw = dict(smooth_shading=self.smooth, ambient=self.ambient if ambient is None else ambient,
                  diffuse=self.diffuse)
        if self.pbr:
            kw.update(pbr=True, metallic=self.metallic, roughness=self.roughness)
        else:
            kw.update(specular=self.specular, specular_power=self.specular_power)
        return kw


# VTK's default light kit, written out so it can be changed and sent to Blender like any other lights:
# a warm key light, a cool fill from below, two back lights and a weak head light.
CLASSIC_LIGHTS = (
    Light((0.1116, 0.766, 0.633), 0.75, "#fff8e6"),
    Light((-0.0449, -0.9659, 0.2549), 0.25, "#e8eeff"),
    Light((0.9397, 0.0, -0.342), 0.2143),
    Light((-0.9397, 0.0, -0.342), 0.2143),
    Light((0.0, 0.0, 1.0), 0.25),
)
STUDIO_LIGHTS = (Light((1.0, 1.6, 1.2), 0.85), Light((-1.4, 0.3, 0.8), 0.35, "#dfe8ff"),
                 Light((0.0, -1.0, -0.6), 0.25))
SPECIMEN_LIGHTS = (Light((-0.8, 1.5, 1.4), 1.0), Light((1.5, -0.2, 0.6), 0.3, "#cfe0ff"))

# Ready-made light arrangements for the Lighting card, in its button order. Each one replaces the lights and
# the ambient; the style's own stay one click away (Reset). The user's own saved ones come after them.
LIGHTING_PRESETS: dict[str, Lighting] = {
    "Specimen": Lighting(SPECIMEN_LIGHTS, 0.18),
    "Studio": Lighting(STUDIO_LIGHTS, 0.12),
    "Rim": Lighting((Light((-0.6, 0.8, 1.0), 0.75), Light((1.2, 0.4, -1.0), 0.9, "#dbe7ff"),
                     Light((-1.2, 0.4, -1.0), 0.9, "#dbe7ff")), 0.1),
    "Dramatic": Lighting((Light((1.5, 0.6, 0.4), 1.2),), 0.04),
    "Warm and cool": Lighting((Light((-1.0, 1.2, 1.0), 1.0, "#ffe2b8"), Light((1.4, -0.2, 0.7), 0.45, "#b8d4ff")),
                              0.1),
}
LIGHTING_PRESET_TIPS = {
    "Specimen": "A bright key light from the upper left and a soft blue fill from the right (Shaded's own).",
    "Studio": "Soft white studio light: a key from the upper right, a cool fill and a light from behind.",
    "Rim": "Two pale lights from behind outline each atom with a bright rim, over a soft front light.",
    "Dramatic": "One strong light from the side and almost no ambient: deep shadows, strong shapes.",
    "Warm and cool": "A warm key from the upper left and a cool blue fill from the right, as in a photo studio.",
}


def lightings_from_json(text: str) -> dict[str, Lighting]:
    """Saved light arrangements by name, skipping any that are damaged."""
    try:
        items = json.loads(text or "{}")
    except ValueError:
        return {}
    out = {}
    for name, d in (items.items() if isinstance(items, dict) else ()):
        lighting = Lighting.from_json(json.dumps(d)) if name.strip() else None
        if lighting is not None:
            out[name.strip()] = lighting
    return out


def lightings_to_json(lightings: dict[str, Lighting]) -> str:
    return json.dumps({name: json.loads(li.to_json()) for name, li in lightings.items()})


# The order here is the order of the Style menu and toolbar. Shaded is the old Atlas style; Studio and Classic,
# which drew the same way with other lights and backgrounds, were retired (see retired_styles.py).
STYLES: dict[str, ViewStyle] = {s.name: s for s in (
    ViewStyle(
        "Shaded",
        "Lit, shiny atoms on navy paper with a faint grid, with ambient occlusion.",
        background=("#0f1a28", "#15243a"),
        pattern="grid", pattern_color="#8fb3d9", pattern_opacity=0.07,
        line_color="#c7d6e8", line_opacity=0.35, line_width=1.2,
        atom_res=40, bond_res=20,
        ambient=0.18, diffuse=0.85, specular=0.7, specular_power=55,
        ssao=True,
        lights=SPECIMEN_LIGHTS,
        default_material="Glossy",
        text_color="#eef2f7", muted_color="#8fa3ba", accent_color="#cfd8e3",
    ),
    ViewStyle(
        "Pencil-hatched",
        "Colour-pencil sketch: hatched atoms on warm paper, with a wobbly graphite outline.",
        background=("#efe7d6", "#f7f1e4"),
        pattern="paper", pattern_color="#8a7a5c", pattern_opacity=0.10,
        line_color="#4a443d", line_opacity=0.75, line_width=1.4,
        atom_res=40, bond_res=16,
        ambient=0.3, diffuse=0.8, specular=0.0, specular_power=1,
        outline="#4a433c", outline_width=0.010,
        shader="pencil",
        lights=(Light((-0.6, 0.8, 1.0), 1.0),),
        default_material="Matte",             # the view draws in pencil; Blender gets a dull finish
        text_color="#3b3631", muted_color="#7a6f60",
    ),
    ViewStyle(
        "Plain-shaded",
        "A flat, textbook-like drawing on white: even colours with a thin dark outline, no highlights or shadows.",
        background=("#ffffff", "#ffffff"),
        line_color="#475569", line_opacity=0.9, line_width=1.4,
        atom_res=40, bond_res=20,
        ambient=0.85, diffuse=0.15, specular=0.0, specular_power=1,   # nearly all ambient: flat, 2D-looking colour
        outline="#1f2937", outline_width=0.015,
        lights=(Light((0.0, 0.0, 1.0), 1.0),),                        # one head-on light: only a faint rim
        default_material="Matte",
        text_color="#111827", muted_color="#6b7280",
    ),
)}
DEFAULT_STYLE = "Shaded"
# Old style names saved in the settings, and the style each one is now. Neon, Studio and Classic were retired
# (see retired_styles.py).
STYLE_RENAMES = {"Retro": "Pencil-hatched"}
MAX_OUTLINE = 0.1               # Å, the thickest contour the Style card allows
DEFAULT_DENSITY = 0.35          # pencil density: 0 a light sketch, 1 fully coloured in


# ---------- background pictures ----------
def background_image(style: ViewStyle, width: int = 1920, height: int = 1200, step: int = 48) -> np.ndarray:
    """(height, width, 3) uint8: the gradient with the style's pattern on top, row 0 at the top."""
    lo, hi = np.array(hex_to_rgb(style.background[0])), np.array(hex_to_rgb(style.background[1]))
    t = np.linspace(1.0, 0.0, height)[:, None, None]          # 1 at the top row
    img = np.broadcast_to(lo + (hi - lo) * t, (height, width, 3)).copy()
    if style.pattern and style.pattern_opacity > 0:
        mask = np.zeros((height, width), bool)
        if style.pattern == "grid":
            mask[::step, :] = True
            mask[:, ::step] = True
        a = style.pattern_opacity
        if style.pattern == "paper":
            g = a * paper_grain(height, width)[..., None]
            img = img * (1 - g) + np.array(hex_to_rgb(style.pattern_color)) * g
        else:
            img[mask] = img[mask] * (1 - a) + np.array(hex_to_rgb(style.pattern_color)) * a
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def paper_grain(height: int, width: int, seed: int = 7) -> np.ndarray:
    """(height, width) in [0, 1]: fine tooth plus soft blotches, like drawing paper. The same every time."""
    rng = np.random.default_rng(seed)
    tooth = rng.random((height, width))
    coarse = rng.random((height // 40 + 2, width // 40 + 2))
    blotch = np.kron(coarse, np.ones((40, 40)))[:height, :width]
    k = np.ones(41) / 41                                    # soften the blocks into blotches
    blotch = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, blotch)
    blotch = np.apply_along_axis(lambda c: np.convolve(c, k, "same"), 0, blotch)
    fibres = np.sin(np.arange(width)[None, :] * 0.9 + rng.random((height, 1)) * 40) > 0.995
    return np.clip(0.55 * tooth ** 3 + 0.6 * (blotch - 0.5) + 0.4 * fibres, 0, 1)


# ---------- overlay text ----------
_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
# Anions go last, by electronegativity, so oxides read TiO2 and not O2Ti.
_ANIONS = {"H": 2.20, "B": 2.04, "Si": 1.90, "As": 2.18, "Te": 2.10, "P": 2.19, "Se": 2.55, "C": 2.55,
           "I": 2.66, "S": 2.58, "Br": 2.96, "N": 3.04, "Cl": 3.16, "O": 3.44, "F": 3.98}


def formula(symbols: list[str]) -> str:
    """Reduced formula: Hill order (C, H, then A to Z) with carbon, cations before anions without."""
    counts = Counter(symbols)
    if not counts:
        return ""
    g = reduce(math.gcd, counts.values())
    if "C" in counts:
        hill = {"C": 0, "H": 1}
        order = sorted(counts, key=lambda e: (hill.get(e, 2), e))
    else:
        order = sorted(counts, key=lambda e: (e in _ANIONS, _ANIONS.get(e, 0.0), e))
    return "".join(e + (str(counts[e] // g) if counts[e] // g > 1 else "") for e in order)


def pretty_formula(symbols: list[str]) -> str:
    return formula(symbols).translate(_SUBSCRIPT)


def spacegroup_html(hm: str) -> str:
    """A Hermann-Mauguin symbol as rich text, written the crystallographers' way: letters in italic, numbers and
    symbols upright, -3 as 3 with a bar over it, and a screw axis such as 42 as 4 with a subscript 2.
    'P 42/m n m' -> <i>P</i> 4<sub>2</sub>/<i>m</i> <i>n</i> <i>m</i>."""
    def token(t: str) -> str:
        out, i = [], 0
        while i < len(t):
            ch = t[i]
            if ch == "-" and t[i + 1:i + 2].isdigit():                       # -3: rotoinversion, a bar over the 3
                out.append(f"<span style='text-decoration:overline'>{t[i + 1]}</span>")
                i += 2
            elif ch.isdigit() and t[i + 1:i + 2].isdigit():                  # 21, 42, 63: screw axes
                out.append(f"{ch}<sub>{t[i + 1]}</sub>")
                i += 2
            elif ch.isalpha():
                j = i
                while j < len(t) and t[j].isalpha():
                    j += 1
                out.append(f"<i>{t[i:j]}</i>")
                i = j
            else:
                out.append(html.escape(ch))
                i += 1
        return "".join(out)
    return " ".join(token(t) for t in hm.split())


def plate_text(style: ViewStyle, name: str, symbols: list[str], spacegroup: str,
               n_atoms: int, n_bonds: int, grid: tuple[int, int, int]) -> list[Text]:
    """The overlay lines for a style; empty when the style has none."""
    cells = " × ".join(str(g) for g in grid)
    title = name[:1].upper() + name[1:].replace("_", " ")
    if style.plate == "neon":
        return [
            Text(title.upper(), 30, 26, 46, style.text_color, "sans"),
            Text(f"{pretty_formula(symbols)}   ·   {spacegroup}", 33, 92, 19, style.accent_color, "mono"),
            Text(f"{n_atoms} ATOMS  /  {n_bonds} BONDS  /  {cells}", 30, 26, 15, style.muted_color, "mono",
                 "bottom-right"),
        ]
    return []


_FONT_FILES = {
    "serif": ("pala.ttf", "times.ttf", "DejaVuSerif.ttf", "Times New Roman.ttf"),
    "serif-italic": ("palai.ttf", "timesi.ttf", "DejaVuSerif-Italic.ttf", "Times New Roman Italic.ttf"),
    "mono": ("consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc", "cour.ttf"),
    "sans": ("bahnschrift.ttf", "segoeui.ttf", "DejaVuSans.ttf", "Helvetica.ttc"),
}
_FONT_DIRS = ([Path.home() / "AppData/Local/Microsoft/Windows/Fonts", Path("C:/Windows/Fonts")] if sys.platform == "win32"
              else [Path("/usr/share/fonts/truetype/dejavu"), Path("/System/Library/Fonts"), Path("/Library/Fonts"),
                    Path.home() / "Library/Fonts"])


def font_file(font: str) -> str | None:
    """A TrueType file for the font, or None to fall back on VTK's built-in families."""
    for name in _FONT_FILES.get(font, ()):
        for d in _FONT_DIRS:
            if (d / name).is_file():
                return str(d / name)
    return None
