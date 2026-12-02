# SPDX-License-Identifier: MIT
"""Find what a ray through the picture hits first. Plain geometry, so it needs no window."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import ItemSet, Scene, Settings, atom_drawn, atom_radii, atom_visible, poly_style_of

BOND_MARGIN = 0.05   # Å added to a bond's radius, because thin bonds are hard to click
OPAQUE = 0.99        # polyhedra below this opacity can't hide what is behind them


@dataclass(frozen=True)
class Hit:
    kind: str     # "atoms", "bonds" or "polyhedra", as in ItemSet
    key: tuple


def _hit_atoms(sc: Scene, st: Settings, o: np.ndarray, d: np.ndarray) -> tuple[float, tuple] | None:
    idx = np.where(atom_drawn(sc, st))[0]
    if not len(idx):
        return None
    rel = sc.atoms.cart[idx] - o
    along = rel @ d
    off2 = (rel * rel).sum(1) - along ** 2
    r2 = atom_radii(sc, st)[idx] ** 2
    hit = (off2 < r2) & (along >= 0)
    if not hit.any():
        return None
    entry = along[hit] - np.sqrt(r2[hit] - off2[hit])
    best = int(np.argmin(entry))
    return float(entry[best]), sc.atom_key(int(idx[hit][best]))


def _hit_bonds(sc: Scene, st: Settings, o: np.ndarray, d: np.ndarray) -> tuple[float, tuple] | None:
    if not len(sc.pairs):
        return None
    shown = atom_visible(sc, st)
    idx = np.where(shown[sc.pairs[:, 0]] & shown[sc.pairs[:, 1]])[0]
    if not len(idx):
        return None
    a = sc.atoms.cart[sc.pairs[idx, 0]]
    u = sc.atoms.cart[sc.pairs[idx, 1]] - a
    w = a - o
    uu, ud, uw, dw = (u * u).sum(1), u @ d, (u * w).sum(1), w @ d
    denom = uu - ud ** 2
    s = np.divide(ud * dw - uw, denom, out=np.zeros(len(idx)), where=denom > 1e-12)
    s = np.clip(s, 0, 1)
    t = dw + ud * s
    gap = np.linalg.norm(w + u * s[:, None] - t[:, None] * d, axis=1)
    radii = np.array([st.bond_rules[r].radius for r in sc.rule_idx[idx]]) + BOND_MARGIN
    hit = (gap < radii) & (t >= 0)
    if not hit.any():
        return None
    best = int(np.argmin(t[hit]))
    return float(t[hit][best]), sc.bond_key(int(idx[hit][best]))


def _hit_polyhedra(sc: Scene, o: np.ndarray, d: np.ndarray) -> tuple[float, tuple, str] | None:
    found = None
    for el, p in sc.polyhedra.items():
        if not p.faces:
            continue
        tris = [(f[0], f[i], f[i + 1], owner) for f, owner in zip(p.faces, p.face_center) for i in range(1, len(f) - 1)]
        t = np.array(tris)
        a = p.points[t[:, 0]]
        e1, e2 = p.points[t[:, 1]] - a, p.points[t[:, 2]] - a
        q = np.cross(d, e2)
        det = (e1 * q).sum(1)
        ok = np.abs(det) > 1e-12
        inv = np.divide(1.0, det, out=np.zeros(len(t)), where=ok)
        w = o - a
        u = (w * q).sum(1) * inv
        r = np.cross(w, e1)
        v = (r @ d) * inv
        dist = (e2 * r).sum(1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (dist >= 0)
        if hit.any():
            best = int(np.argmin(dist[hit]))
            if found is None or dist[hit][best] < found[0]:
                center = p.centers[int(t[hit][best, 3])]
                found = float(dist[hit][best]), sc.atom_key(center), el
    return found


def pick(sc: Scene, st: Settings, origin, direction) -> Hit | None:
    """The item under the ray. See-through polyhedra lose to the atoms and bonds inside them."""
    o = np.asarray(origin, float)
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    atom, bond = _hit_atoms(sc, st, o, d), _hit_bonds(sc, st, o, d)
    solid = None
    if atom and (not bond or atom[0] <= bond[0]):
        solid = Hit("atoms", atom[1]), atom[0]
    elif bond:
        solid = Hit("bonds", bond[1]), bond[0]
    poly = _hit_polyhedra(sc, o, d)
    if poly and (solid is None or (poly_style_of(st, poly[2], poly[1]).opacity >= OPAQUE and poly[0] < solid[1])):
        return Hit("polyhedra", poly[1])
    return solid[0] if solid else None


def atoms_in_box(sc: Scene, st: Settings, to_view, box) -> ItemSet:
    """The drawn atoms whose centres fall inside a box on the screen, hidden behind others or not.

    to_view is the camera's 4x4 matrix from world to view coordinates, where the picture runs from -1 to 1
    across and up. box is (x0, y0, x1, y1) in those coordinates, corners in any order.
    """
    idx = np.where(atom_drawn(sc, st))[0]
    if not len(idx):
        return ItemSet()
    pts = np.c_[sc.atoms.cart[idx], np.ones(len(idx))] @ np.asarray(to_view, float).T
    front = pts[:, 3] > 1e-12                       # behind the camera a point flips over, so leave it out
    xy = pts[:, :2] / np.where(front, pts[:, 3], 1.0)[:, None]
    x0, x1 = sorted((box[0], box[2]))
    y0, y1 = sorted((box[1], box[3]))
    inside = front & (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    return ItemSet(atoms=frozenset(sc.atom_key(int(i)) for i in idx[inside]))
