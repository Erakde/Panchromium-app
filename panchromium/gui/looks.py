# SPDX-License-Identifier: MIT
"""A look: one of the ready-made styles with everything the user changed on top of it (lights, material of
all atoms, ambient occlusion, contours, fog, pencil density, metal reflections and background).

The window keeps these in its saved settings (QSettings), most of them per style. Here a look is a plain dict
that can be kept as one of "My styles", written to a style file and read back, and written into the
settings again. Restoring a part of the style removes its keys, so the style's own value comes back."""
from __future__ import annotations

import json
import re

from ..view.render import FOG_REFERENCES
from ..view.styles import CONTOUR_MODES, MATERIALS, MAX_OUTLINE, STYLES, Lighting, Material

FORMAT = "panchromium-style"
VERSION = 1
STYLE_SUFFIX = ".pstyle"
FOG_KEYS = ("view/fog", "view/fog_own", "view/fog_color", "view/fog_strength", "view/fog_reference",
            "view/fog_offset", "view/fog_length")


def style_keys(style: str, part: str) -> list[str]:
    """The saved-settings keys of one part of a style: lighting, material, occlusion or contours."""
    return {"lighting": [f"view/lights/{style}"], "material": [f"view/material/{style}"],
            "occlusion": [f"view/occlusion/{style}"],
            "contours": [f"view/outline_width/{style}", f"view/outline_mode/{style}",
                         f"view/outline_shade/{style}"]}[part]


def all_keys() -> list[str]:
    """Every key a look sets, for every style: what "Restore all to default" removes."""
    keys = [k for s in STYLES for part in ("lighting", "material", "occlusion", "contours") for k in style_keys(s, part)]
    return keys + list(FOG_KEYS) + ["view/pencil_density", "view/reflections"]


def _float(v, lo: float, hi: float, default: float) -> float:
    try:
        return min(max(float(v), lo), hi)
    except (TypeError, ValueError):
        return default


def clean(look) -> dict | None:
    """A look with every value checked and kept in range; None when it is not a look at all."""
    if not isinstance(look, dict) or look.get("base") not in STYLES:
        return None
    base = STYLES[look["base"]]
    lighting = Lighting.from_json(look["lighting"]) if isinstance(look.get("lighting"), str) else None
    material = Material.from_dict(look["material"]) if isinstance(look.get("material"), dict) else None
    fog = look.get("fog") if isinstance(look.get("fog"), dict) else {}
    color = str(fog.get("color", "#b8c2cc"))
    mode = look.get("outline_mode", base.outline_mode)
    return {
        "base": look["base"],
        "background": str(look.get("background", "From style")),
        **({"background_color": look["background_color"]}
           if re.fullmatch(r"#[0-9a-fA-F]{6}", str(look.get("background_color", ""))) else {}),
        "lighting": (lighting or base.lighting).to_json(),
        "material": (material or MATERIALS[base.default_material]).to_dict(),
        "occlusion": bool(look.get("occlusion", base.ssao)),
        "outline_width": _float(look.get("outline_width"), 0.0, MAX_OUTLINE, base.outline_width),
        "outline_mode": mode if mode in CONTOUR_MODES else base.outline_mode,
        "outline_shade": _float(look.get("outline_shade"), 0.0, 1.0, base.outline_shade),
        "density": _float(look.get("density"), 0.0, 1.0, 0.5),
        "reflections": bool(look.get("reflections", True)),
        "fog": {"on": bool(fog.get("on", False)), "own": bool(fog.get("own", False)),
                "color": color if len(color) == 7 and color.startswith("#") else "#b8c2cc",
                "strength": _float(fog.get("strength"), 0.05, 1.0, 0.7),
                "reference": fog.get("reference") if fog.get("reference") in FOG_REFERENCES else "front",
                "offset": _float(fog.get("offset"), -1.0, 1.0, 0.25),
                "length": _float(fog.get("length"), 0.05, 2.0, 0.75)},
    }


def write_prefs(prefs, look: dict) -> None:
    """Put a (clean) look into the saved settings: its style's parts, and the fog, density and reflections.
    A value equal to the style's own is removed rather than written, so the style counts as unchanged."""
    s = look["base"]
    base = STYLES[s]

    def put(key: str, value, default):
        if value == default:
            prefs.remove(key)
        else:
            prefs.setValue(key, value)

    lighting = Lighting.from_json(look["lighting"])
    put(f"view/lights/{s}", lighting.to_json(), base.lighting.to_json())
    material = Material.from_dict(look["material"])
    put(f"view/material/{s}", json.dumps(material.to_dict()), json.dumps(MATERIALS[base.default_material].to_dict()))
    put(f"view/occlusion/{s}", look["occlusion"], base.ssao)
    put(f"view/outline_width/{s}", look["outline_width"], base.outline_width)
    put(f"view/outline_mode/{s}", look["outline_mode"], base.outline_mode)
    put(f"view/outline_shade/{s}", look["outline_shade"], base.outline_shade)
    prefs.setValue("view/pencil_density", look["density"])
    prefs.setValue("view/reflections", look["reflections"])
    if "background_color" in look:
        prefs.setValue("view/background_color", look["background_color"])
    fog = look["fog"]
    for key, name in zip(FOG_KEYS, ("on", "own", "color", "strength", "reference", "offset", "length")):
        prefs.setValue(key, fog[name])


def looks_from_json(text: str) -> dict[str, dict]:
    """My styles as saved: {name: look}, leaving out any that are damaged."""
    try:
        raw = json.loads(text) if text else {}
    except ValueError:
        return {}
    out = {}
    for name, look in (raw.items() if isinstance(raw, dict) else ()):
        look = clean(look)
        if look is not None:
            out[str(name)] = look
    return out


def looks_to_json(looks: dict[str, dict]) -> str:
    return json.dumps(looks)


def style_file_text(name: str, look: dict) -> str:
    return json.dumps({"format": FORMAT, "version": VERSION, "name": name, "look": look}, indent=1)


def read_style_file(text: str) -> tuple[str, dict]:
    """(name, look) from a style file; ValueError when it is not one."""
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ValueError("this is not a Panchromium style file") from e
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("this is not a Panchromium style file")
    look = clean(data.get("look"))
    if look is None:
        raise ValueError("the style in this file is damaged or of a style this program doesn't have")
    return str(data.get("name") or "Imported style"), look
