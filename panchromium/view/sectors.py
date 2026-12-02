# SPDX-License-Identifier: MIT
"""A unit sphere split into coloured sectors around the z axis, shared by the viewer and the exports."""
from __future__ import annotations

import numpy as np


def sector_sphere(fractions, segments: int = 48, rings: int = 24) -> tuple[np.ndarray, list[list[int]], np.ndarray]:
    """Return vertices (V,3), outward-facing faces, and each vertex's sector index (V,).

    Every sector has its own vertices, so one colour can never bleed across a boundary.
    """
    verts, faces, owner = [], [], []
    start = 0.0
    for k, f in enumerate(fractions):
        steps = max(2, int(round(segments * f)))
        lons = 2 * np.pi * (start + f * np.arange(steps + 1) / steps)
        base = len(verts)
        width = steps + 1

        def at(ring, step):
            return base + 1 + (ring - 1) * width + step

        verts.append((0.0, 0.0, 1.0))
        for ring in range(1, rings):
            lat = np.pi * ring / rings
            for lon in lons:
                verts.append((np.sin(lat) * np.cos(lon), np.sin(lat) * np.sin(lon), np.cos(lat)))
        verts.append((0.0, 0.0, -1.0))
        south = len(verts) - 1
        owner += [k] * (len(verts) - base)
        for s in range(steps):
            faces.append([base, at(1, s), at(1, s + 1)])
            for ring in range(1, rings - 1):
                faces.append([at(ring, s), at(ring + 1, s), at(ring + 1, s + 1), at(ring, s + 1)])
            faces.append([at(rings - 1, s), south, at(rings - 1, s + 1)])
        start += f
    return np.array(verts), faces, np.array(owner)
