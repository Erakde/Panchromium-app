# SPDX-License-Identifier: MIT
"""View styles taken out of the app, kept so they can be brought back.

To bring one back, add it to the list in `STYLES` (styles.py), e.g. `NEON,` after "Shaded", and
remove it from `RETIRED_STYLES`. The machinery each one needs (the cell glow, the "neon" captions in
`plate_text`) is still in the app, and the tests keep checking it with these styles. Studio and Classic drew
exactly like Shaded, only with other lights, finish and background; the tests still use them as a light and a
plain dark style.
"""
from __future__ import annotations

from .styles import CLASSIC_LIGHTS, STUDIO_LIGHTS, Light, ViewStyle  # noqa: F401  (CLASSIC_LIGHTS for the tests)

# Retired 2026-11-21.
NEON = ViewStyle(
    "Neon",
    "Glossy atoms on a deep violet night, cyan and magenta rim lights, glowing cell.",
    background=("#04020a", "#1d1040"),
    pattern="grid", pattern_color="#8b5cf6", pattern_opacity=0.12,
    line_color="#22d3ee", line_width=1.6, glow=True,
    atom_res=40, bond_res=20,
    ambient=0.08, diffuse=1.0, specular=1.0, specular_power=80,
    ssao=True,
    lights=(Light((0.9, 1.3, 1.4), 1.0), Light((-1.8, 0.4, -0.6), 0.9, "#e879f9"),
            Light((1.4, -1.0, -0.8), 0.9, "#22d3ee")),
    plate="neon", text_color="#f5f3ff", muted_color="#a78bfa", accent_color="#22d3ee",
)

# Retired 2026-11-25: the same drawing as Shaded (once Atlas), with other lights, finish and background.
STUDIO = ViewStyle(
    "Studio",
    "Soft white studio light, plain plastic, ambient occlusion.",
    background=("#d5dbe4", "#fbfcfe"),
    line_color="#334155", line_opacity=0.8, line_width=1.5,
    atom_res=40, bond_res=20,
    ambient=0.12, diffuse=0.9, specular=0.35, specular_power=18,
    ssao=True,
    lights=STUDIO_LIGHTS,
    text_color="#0f172a", muted_color="#64748b",
)

CLASSIC = ViewStyle(
    "Classic",
    "The original look: a dark gradient and VTK's light kit.",
    background=("#0e1116", "#1b2433"),
    lights=CLASSIC_LIGHTS,
)

RETIRED_STYLES: dict[str, ViewStyle] = {s.name: s for s in (NEON, STUDIO, CLASSIC)}
