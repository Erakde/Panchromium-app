# SPDX-License-Identifier: MIT
"""Polyhedron edges: lines or tubes, solid, dashed or dotted, and which edges lie on the far side.

An edge is on the far side (a back edge) when both faces it joins turn away from the camera, so which
edges those are changes as the view turns. `BackEdges` follows the camera on every render and swaps the
geometry of the front and back edges only when the split changes; the Blender script gets the split
seen from its camera."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyvista as pv

from .model import DEFAULT_EDGE_COLOR, PolyStyle

LIFT = 0.004          # edges sit this share further out from their polyhedron's middle than the faces,
                      # so the faces never cover them where they meet
DASH, GAP = 0.25, 0.15     # Å, dashes of lines; tubes stretch them with their thickness
DOT_STEP = 0.15            # Å between dots on a line
MIN_BACK_OPACITY = 0.05    # far edges behind faces this opaque or more are barely there
LINE_TO_RADIUS = 0.01      # Å of tube radius per px of line width, where lines can't be drawn (Blender, glTF)


def edge_list(faces: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """(E,2) the vertex pairs of the edges between faces, and (E,2) the two faces each edge joins."""
    seen: dict[tuple[int, int], list[int]] = {}
    for f_i, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            seen.setdefault((a, b) if a < b else (b, a), []).append(f_i)
    edges = np.array(list(seen), int).reshape(-1, 2)
    pair = np.array([(fs[0], fs[-1]) for fs in seen.values()], int).reshape(-1, 2)
    return edges, pair


def face_frames(points: np.ndarray, faces: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """(F,3) each face's outward unit normal (Newell's method, for faces not quite flat) and (F,3) its middle."""
    normals, mids = np.zeros((len(faces), 3)), np.zeros((len(faces), 3))
    for k, f in enumerate(faces):
        v = points[f]
        w = np.roll(v, -1, axis=0)
        n = np.array([((v[:, 1] - w[:, 1]) * (v[:, 2] + w[:, 2])).sum(),
                      ((v[:, 2] - w[:, 2]) * (v[:, 0] + w[:, 0])).sum(),
                      ((v[:, 0] - w[:, 0]) * (v[:, 1] + w[:, 1])).sum()])
        normals[k] = n / (np.linalg.norm(n) or 1.0)
        mids[k] = v.mean(0)
    return normals, mids


def back_mask(normals: np.ndarray, mids: np.ndarray, pair: np.ndarray, camera: dict | None) -> np.ndarray:
    """(E,) True for edges whose two faces both turn away from the camera. None: no camera, no back edges."""
    if camera is None or not len(pair):
        return np.zeros(len(pair), bool)
    eye, focal = np.asarray(camera["position"], float), np.asarray(camera["focal"], float)
    if camera.get("parallel"):
        away = normals @ (focal - eye) > 0
    else:
        away = np.einsum("ij,ij->i", normals, mids - eye) > 0
    return away[pair[:, 0]] & away[pair[:, 1]]


def lifted(points: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """The vertices pushed a little outward from the middle of their own polyhedron."""
    out = points.copy()
    for n in np.unique(owner):
        k = owner == n
        mid = points[k].mean(0)
        out[k] = mid + (points[k] - mid) * (1 + LIFT)
    return out


def pieces(points: np.ndarray, edges: np.ndarray, pattern: str, size: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(S,2,3) the segments and (D,3) the dots that draw these edges. `size` is a tube's radius (0 for lines):
    dashes and dots of thick tubes are spaced wider, so they stay apart."""
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    if pattern == "solid":
        return np.stack([a, b], 1), np.zeros((0, 3))
    segs, dots = [], []
    if pattern == "dashed":
        dash, gap = max(DASH, 6 * size), max(GAP, 4 * size)
        for p, q in zip(a, b):
            length = float(np.linalg.norm(q - p))
            n = max(1, round((length + gap) / (dash + gap)))
            d = length / (n + (n - 1) * gap / dash)               # stretched a little so both ends are dashes
            for t in np.arange(n) * d * (1 + gap / dash) / length:
                segs.append((p + (q - p) * t, p + (q - p) * (t + d / length)))
    else:
        step = max(DOT_STEP, 4 * size)
        for p, q in zip(a, b):
            n = max(1, round(float(np.linalg.norm(q - p)) / step))
            dots += [p + (q - p) * t for t in (np.arange(n + 1) / n)[1:-1]] or [(p + q) / 2]
        dots += list(points[np.unique(edges)])                     # a dot on every corner too
    return (np.array(segs, float).reshape(-1, 2, 3), np.array(dots, float).reshape(-1, 3))


def ball_mesh(centres: np.ndarray, radius: float, res: int = 10) -> pv.PolyData:
    """A small ball at each centre, all in one mesh."""
    return pv.PolyData(np.asarray(centres, float).reshape(-1, 3)).glyph(
        geom=pv.Sphere(radius=radius, theta_resolution=res, phi_resolution=res), orient=False, scale=False)


def corner_balls(points: np.ndarray, edges: np.ndarray, pattern: str, radius: float) -> tuple[np.ndarray, float]:
    """(centres, radius) of the balls a tube edge set needs: its dots, or for solid and dashed tubes a ball
    on every corner, so the tubes meet in a round joint instead of showing their open ends."""
    segs, dots = pieces(points, edges, pattern, radius)
    if len(dots):
        return dots, radius * 1.4
    return (points[np.unique(edges)] if len(edges) else np.zeros((0, 3))), radius


def edge_mesh(points: np.ndarray, edges: np.ndarray, shape: str, pattern: str, radius: float,
              res: int = 10) -> pv.PolyData:
    """The edges as one mesh: lines or points for screen lines; tubes with round joints, or balls, for tubes."""
    tube = shape == "tube"
    segs, dots = pieces(points, edges, pattern, radius if tube else 0.0)
    if len(dots) and not tube:
        return pv.PolyData(dots)
    if not len(segs) and not len(dots):
        return pv.PolyData()
    if not tube:
        n = len(segs)
        lines = np.column_stack([np.full(n, 2), np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)]).ravel()
        return pv.PolyData(segs.reshape(-1, 3), lines=lines)
    centres, r = corner_balls(points, edges, pattern, radius)
    balls = ball_mesh(centres, r, res)
    if not len(segs):
        return balls
    n = len(segs)
    lines = np.column_stack([np.full(n, 2), np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)]).ravel()
    bars = pv.PolyData(segs.reshape(-1, 3), lines=lines).tube(radius=radius, n_sides=res, capping=True)
    return bars.append_polydata(balls)


def edge_color(ps: PolyStyle, face_color: str) -> str:
    """The edges' colour: their own, the faces', or by default a light grey (80 %)."""
    if ps.edge_tint == "own":
        return ps.edge_color
    if ps.edge_tint == "polyhedron":
        return face_color
    return DEFAULT_EDGE_COLOR


@dataclass
class EdgeSet:
    """One group of polyhedra's edges in the view, split into front and back as the camera turns."""
    points: np.ndarray
    edges: np.ndarray
    normals: np.ndarray
    mids: np.ndarray
    pair: np.ndarray
    style: PolyStyle
    front: object = None                 # actors, filled in by the caller
    back: object = None
    mask: np.ndarray | None = field(default=None)

    @staticmethod
    def of(points: np.ndarray, faces: list[list[int]], owner: np.ndarray, style: PolyStyle) -> EdgeSet:
        edges, pair = edge_list(faces)
        normals, mids = face_frames(points, faces)
        return EdgeSet(lifted(points, owner), edges, normals, mids, pair, style)

    @property
    def back_pattern(self) -> str:
        """How the far edges are drawn: like the others, or dashed."""
        return self.style.edge_pattern if self.style.back_edges == "same" else "dashed"

    def meshes(self, mask: np.ndarray, res: int = 10) -> tuple[pv.PolyData, pv.PolyData | None]:
        """(front edges, back edges); back edges are None when they are hidden. Far edges are kept apart even
        when drawn like the others, so they can look as if seen through the faces in front of them."""
        ps = self.style
        r = ps.edge_radius
        front = edge_mesh(self.points, self.edges[~mask], ps.edge_shape, ps.edge_pattern, r, res)
        if ps.back_edges == "hidden":
            return front, None
        thin = 1.0 if ps.back_edges == "same" else 0.8
        return front, edge_mesh(self.points, self.edges[mask], ps.edge_shape, self.back_pattern, r * thin, res)

    def follow(self, camera: dict | None, res: int = 10) -> None:
        """Split the edges as seen from this camera; the actors' geometry changes only if the split did."""
        mask = back_mask(self.normals, self.mids, self.pair, camera)
        if self.mask is not None and np.array_equal(mask, self.mask):
            return
        self.mask = mask
        front, back = self.meshes(mask, res)
        for actor, mesh in ((self.front, front), (self.back, back)):
            if actor is not None and mesh is not None:
                actor.GetMapper().SetInputData(mesh)
                actor.SetVisibility(mesh.n_points > 0)


def vtk_camera(pl) -> dict:
    cam = pl.renderer.GetActiveCamera()
    return {"position": cam.GetPosition(), "focal": cam.GetFocalPoint(), "parallel": bool(cam.GetParallelProjection())}


class BackEdges:
    """Keeps every edge set of a plotter split into front and back edges as its camera moves."""

    def __init__(self, pl: pv.Plotter):
        self.pl = pl
        self.sets: list[EdgeSet] = []
        pl.renderer.AddObserver("StartEvent", lambda *_: self.update())

    @staticmethod
    def of(pl: pv.Plotter) -> BackEdges:
        """The plotter's watcher, made on first use."""
        watch = getattr(pl, "_back_edges", None)
        if watch is None:
            watch = BackEdges(pl)
            pl._back_edges = watch
        return watch

    def update(self) -> None:
        if not self.sets:
            return
        camera = vtk_camera(self.pl)
        for s in self.sets:
            s.follow(camera)
