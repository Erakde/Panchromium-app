"""Directions in a crystal, for pointing the camera: along a lattice direction [uvw], or straight at a
lattice plane (hkl), which is along the plane's normal.

Cartesian coordinates are the ones the picture uses: the rows of `lattice` are a, b and c in Å.
"""
from __future__ import annotations

import numpy as np

AXES = {"a": (1, 0, 0), "b": (0, 1, 0), "c": (0, 0, 1)}

# Below this angle between c and the line of sight, c can't point up on the screen, so b does.
_UP_MIN_ANGLE = np.radians(10)


def along(lattice: np.ndarray, uvw) -> np.ndarray:
    """The direction [uvw] = u·a + v·b + w·c, as a unit vector."""
    return _unit(np.asarray(uvw, float) @ np.asarray(lattice, float), f"[{_indices(uvw)}]")


def normal_to(lattice: np.ndarray, hkl) -> np.ndarray:
    """The normal of the plane (hkl) = h·a* + k·b* + l·c*, as a unit vector."""
    reciprocal = np.linalg.inv(np.asarray(lattice, float)).T       # rows: a*, b*, c* (no 2π)
    return _unit(np.asarray(hkl, float) @ reciprocal, f"({_indices(hkl)})")


def view_up(lattice: np.ndarray, direction) -> np.ndarray:
    """Which way is up on the screen when looking along `direction`: c, as far as it can be, or b
    when the line of sight runs close to c. Always at right angles to `direction`."""
    d = _unit(direction, "the direction")
    lattice = np.asarray(lattice, float)
    for axis in (lattice[2], lattice[1]):
        u = axis / np.linalg.norm(axis)
        side = u - np.dot(u, d) * d                     # the part of the axis across the line of sight
        if np.linalg.norm(side) > np.sin(_UP_MIN_ANGLE):
            return side / np.linalg.norm(side)
    raise AssertionError("b and c can't both lie along one line")   # they span a plane in any real cell


def _unit(v, name: str) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-9:
        raise ValueError(f"{name} has no direction: at least one index must not be 0")
    return v / n


def _indices(ix) -> str:
    return " ".join(f"{x:g}" for x in ix)


# The perspective camera's distance, as a multiple of the height the picture shows at the crystal's centre.
# Near: strong perspective, a wide lens. Far: almost flat, a long lens. It only depends on the lens angle,
# so zooming or turning keeps it.
MIN_DISTANCE, MAX_DISTANCE, DEFAULT_DISTANCE = 0.6, 20.0, 2.0


def perspective_angle(distance: float) -> float:
    """The vertical lens angle in degrees that sees one picture height from `distance` picture heights away."""
    return float(np.degrees(2 * np.arctan(0.5 / distance)))


def perspective_distance(angle: float) -> float:
    """The distance, in picture heights, of a lens with this vertical angle in degrees."""
    return float(0.5 / np.tan(np.radians(angle) / 2))
