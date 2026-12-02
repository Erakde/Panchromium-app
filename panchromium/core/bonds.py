# SPDX-License-Identifier: MIT
"""Bond search (cKDTree) and coordination polyhedra (ConvexHull)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from .elements import covalent_radius_span
from .supercell import AtomSet

if TYPE_CHECKING:
    from ..view.styles import Material


@dataclass
class BondRule:
    """Bond between element types a and b within [min_len, max_len] (Å)."""
    a: str
    b: str
    max_len: float
    min_len: float = 0.0
    radius: float = 0.06         # half the width: bonds start 0.12 Å thick
    color: str | None = None     # None -> two-tone, atom colours
    enabled: bool = True
    # the bonds' own material; None: a two-tone bond's halves take their atoms' materials, a bond of one
    # colour the material of all atoms and bonds
    material: Material | None = None


def auto_rules(symbols, tolerance: float = 0.45, short_factor: float = 0.6) -> list[BondRule]:
    """Cross-element pairs on by default; same-element pairs off (unless the structure is elemental).

    The default range spans every radius an element can have. The minimum is a factor, not a
    fixed margin, because multiple bonds shrink with size: U=O is about 0.85 Å under the radii sum.
    """
    els = sorted(set(map(str, symbols)))
    rules = []
    for i, a in enumerate(els):
        for b in els[i:]:
            a_lo, a_hi = covalent_radius_span(a)
            b_lo, b_hi = covalent_radius_span(b)
            on = (a != b) or len(els) == 1
            rules.append(BondRule(a, b, round(a_hi + b_hi + tolerance, 2),
                                  round((a_lo + b_lo) * short_factor, 2), enabled=on))
    return rules


def find_bonds(atoms: AtomSet, rules: list[BondRule]) -> tuple[np.ndarray, np.ndarray]:
    """Return (pairs (B,2) atom indices, rule index (B,))."""
    sym = atoms.symbols
    pairs_all, rid_all = [], []
    for r_i, r in enumerate(rules):
        if not r.enabled:
            continue
        ia = np.where(sym == r.a)[0]
        ib = np.where(sym == r.b)[0]
        if not len(ia) or not len(ib):
            continue
        coo = cKDTree(atoms.cart[ia]).sparse_distance_matrix(
            cKDTree(atoms.cart[ib]), r.max_len, output_type="ndarray")
        gi, gj = ia[coo["i"]], ib[coo["j"]]
        keep = (coo["v"] >= max(r.min_len, 1e-3)) & ((gi < gj) if r.a == r.b else (gi != gj))
        p = np.stack([gi[keep], gj[keep]], 1)
        pairs_all.append(p)
        rid_all.append(np.full(len(p), r_i))
    if not pairs_all:
        return np.zeros((0, 2), int), np.zeros(0, int)
    return np.vstack(pairs_all), np.concatenate(rid_all)


@dataclass
class Polyhedra:
    points: np.ndarray                                   # (P,3) vertices (per-polyhedron copies)
    faces: list[list[int]] = field(default_factory=list)  # polygonal faces, outward CCW
    centers: list[int] = field(default_factory=list)      # centre atom indices
    ligands: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # all ligand atom indices
    face_center: list[int] = field(default_factory=list)  # for each face, its polyhedron's place in `centers`
    point_atom: np.ndarray = field(default_factory=lambda: np.zeros(0, int))    # (P,) the atom at each vertex
    point_center: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # (P,) its polyhedron's place in `centers`


COPLANAR = 0.01   # degrees: hull triangles closer than this in direction lie in one plane
MAX_FACE_TOLERANCE = 30.0   # degrees, the most the face angle tolerance can be set to


def _outward_triangles(v: np.ndarray, hull: ConvexHull) -> tuple[np.ndarray, np.ndarray]:
    """The hull's triangles, each turned counter-clockwise seen from outside, and their unit normals."""
    tris = hull.simplices.copy()
    normals = hull.equations[:, :3] / np.linalg.norm(hull.equations[:, :3], axis=1, keepdims=True)
    turn = np.einsum("ij,ij->i", np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]), normals) < 0
    tris[turn] = tris[turn][:, [0, 2, 1]]
    return tris, normals


def _boundary_loop(tris: np.ndarray) -> list[int] | None:
    """The outline of a patch of outward triangles, in order; None unless it is one simple loop."""
    directed = {(int(a), int(b)) for t in tris for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    nxt: dict[int, int] = {}
    for a, b in directed:
        if (b, a) not in directed:
            if a in nxt:
                return None              # the patch touches itself at a corner
            nxt[a] = b
    if not nxt:
        return None
    start = min(nxt)
    loop = [start]
    while nxt[loop[-1]] != start:
        loop.append(nxt[loop[-1]])
        if len(loop) > len(nxt):
            return None
    return loop if len(loop) == len(nxt) else None


def _polygon_faces(v: np.ndarray, hull: ConvexHull, tolerance: float = 0.0) -> list[list[int]]:
    """Merge neighbouring hull triangles into polygons (so cubes show squares, not triangles).

    Triangles join a face while their direction stays within `tolerance` degrees of the face's mean
    direction; 0 joins only triangles in one plane. A distorted cube at 10 degrees shows six four-sided
    faces instead of twelve triangles. Each face keeps its corners in order, counter-clockwise from outside."""
    tris, normals = _outward_triangles(v, hull)
    area = 0.5 * np.linalg.norm(np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]), axis=1)
    limit = np.cos(np.radians(min(max(tolerance, COPLANAR), MAX_FACE_TOLERANCE)))
    region = -np.ones(len(tris), int)
    faces = []
    for seed in np.argsort(-area, kind="stable"):
        if region[seed] >= 0:
            continue
        r = len(faces) + 1000000           # any mark that differs from -1
        region[seed] = r
        members, total, stack = [int(seed)], normals[seed] * area[seed], [int(seed)]
        while stack:
            for nb in hull.neighbors[stack.pop()]:
                mean = total / np.linalg.norm(total)
                if region[nb] < 0 and normals[nb] @ mean >= limit:
                    region[nb] = r
                    members.append(int(nb))
                    total = total + normals[nb] * area[nb]
                    stack.append(int(nb))
        loop = _boundary_loop(tris[members]) if len(members) > 1 else tris[seed].tolist()
        if loop is None:                     # an odd patch: keep its triangles apart
            faces += [tris[m].tolist() for m in members]
        else:
            faces.append([int(k) for k in loop])
    return faces


def build_polyhedra(atoms: AtomSet, pairs: np.ndarray, center_el: str,
                    ligand_elements: set[str] | None = None, min_vertices: int = 4,
                    centers: np.ndarray | None = None, tolerance: float = 0.0,
                    tolerances: dict[int, float] | None = None) -> Polyhedra:
    """One convex polyhedron per CORE atom of `center_el`; vertices = its bonded neighbours
    (other elements only, unless `ligand_elements` is given).

    `centers` overrides which atoms count as centres, for sites shared by several elements.
    `tolerance` is the face angle tolerance in degrees (see _polygon_faces); `tolerances` gives some
    centre atoms (by index) one of their own."""
    sym, core = atoms.symbols, atoms.core
    is_center = sym == center_el if centers is None else centers
    nbrs: dict[int, list[int]] = {}
    for i, j in pairs:
        for c, l in ((i, j), (j, i)):
            if not is_center[c] or not core[c]:
                continue
            ok = (sym[l] in ligand_elements) if ligand_elements else (sym[l] != sym[c])
            if ok:
                nbrs.setdefault(int(c), []).append(int(l))
    pts, faces, centers, lig, face_center, owner = [], [], [], [], [], []
    off = 0
    for c, ls in nbrs.items():
        if len(ls) < min_vertices:
            continue
        v = atoms.cart[ls]
        try:
            hull = ConvexHull(v)
        except Exception:  # coplanar / degenerate
            continue
        tol = tolerances.get(c, tolerance) if tolerances else tolerance
        pts.append(v)
        new_faces = [[k + off for k in f] for f in _polygon_faces(v, hull, tol)]
        faces += new_faces
        face_center += [len(centers)] * len(new_faces)
        owner += [len(centers)] * len(ls)
        centers.append(c)
        lig += ls
        off += len(v)
    if not pts:
        return Polyhedra(np.zeros((0, 3)))
    return Polyhedra(np.vstack(pts), faces, centers, np.unique(lig), face_center, np.array(lig, int),
                     np.array(owner, int))
