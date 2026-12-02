# SPDX-License-Identifier: MIT
"""Fast PyVista rendering: glyph-instanced atoms, merged bond tubes, merged polyhedra."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pyvista as pv

from ..core.elements import hex_to_rgb
from .model import (AxesStyle, ItemSet, LegendStyle, Scene, Settings, atom_colors, atom_drawn, atom_materials,
                    atom_radii, atom_scales, atom_shapes, bond_surface, atom_visible, edge_surface, element_material, element_radius, is_anisotropic, legend_entries,
                    material_groups, partial_groups, poly_color, poly_groups)
from .polyedges import MIN_BACK_OPACITY, BackEdges, EdgeSet, back_mask, edge_color, vtk_camera
from .sectors import sector_sphere
from .styles import (DEFAULT_DENSITY, POLY_FINISHES, Lighting, Material, PolyFinish, Text, ViewStyle,
                     background_image, font_file)


def _tile_faces(flat: np.ndarray, n_verts: int, copies: int) -> np.ndarray:
    """A pyvista face array repeated for `copies` meshes of `n_verts` points each, laid one after another."""
    is_size = np.zeros(len(flat), bool)
    pos = 0
    while pos < len(flat):
        is_size[pos] = True
        pos += int(flat[pos]) + 1
    offsets = (np.arange(copies) * n_verts)[:, None] * ~is_size[None]
    return (flat[None] + offsets).ravel()


ATOM_RES = 24      # the atoms' sphere resolution in the view; the principal ellipses are laid on its faces


def shaped_mesh(centres: np.ndarray, shapes: np.ndarray, verts: np.ndarray, flat: np.ndarray) -> pv.PolyData:
    """One copy of a unit-sphere mesh per centre, each turned into its (3,3) shape: balls or ellipsoids.

    The normals follow the shape (inverse transpose), so a squashed sphere still shades smoothly.
    A shape that mirrors (negative determinant, as some ellipsoids' axes come out) would turn the faces inside
    out, and the contour hull would then shrink into the atom and vanish: one axis is flipped instead, which
    draws the same ellipsoid."""
    shapes = np.array(shapes, float)
    shapes[np.linalg.det(shapes) < 0, :, 0] *= -1
    pts = np.einsum("mij,kj->mki", shapes, verts) + centres[:, None]
    normals = np.einsum("mji,kj->mki", np.linalg.inv(shapes), verts)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    mesh = pv.PolyData(pts.reshape(-1, 3), _tile_faces(flat, len(verts), len(centres)))
    mesh.point_data["Normals"] = normals.reshape(-1, 3)
    return mesh


def partial_meshes(sc: Scene, st: Settings, res: int = 24) -> list[tuple[pv.PolyData, float]]:
    """Partial and shared sites: (merged mesh, opacity), one per distinct way of drawing a site."""
    if st.model == "wireframe":
        return []
    out = []
    shapes = atom_shapes(sc, st)
    drawn = atom_drawn(sc, st)
    for g in partial_groups(sc, st):
        idx = g.indices[drawn[g.indices]]
        if not len(idx):
            continue
        verts, faces, owner = sector_sphere(g.fractions, res, res)
        flat = np.concatenate([[len(f), *f] for f in faces])
        rgb = (np.array([hex_to_rgb(c) for c in g.colors]) * 255).astype(np.uint8)[owner]
        mesh = shaped_mesh(sc.atoms.cart[idx], shapes[idx], verts, flat)
        mesh.point_data["rgb"] = np.tile(rgb, (len(idx), 1))
        out.append((mesh, g.opacity))
    return out


def _plain_atoms(sc: Scene, st: Settings) -> np.ndarray:
    """Visible atoms that are not partial or shared sites (partial_meshes draws those), nor hidden by a polyhedron."""
    vis = np.array([st.atom_styles[x].visible for x in sc.atoms.symbols], bool)
    return vis & ~sc.structure.partial[sc.atoms.origin] & atom_drawn(sc, st)


def _rgb255(colors) -> np.ndarray:
    return (np.array([hex_to_rgb(c) for c in colors]).reshape(-1, 3) * 255).astype(np.uint8)


def atom_mesh(sc: Scene, st: Settings, res: int = ATOM_RES, keep: np.ndarray | None = None) -> pv.PolyData | None:
    """The atoms as balls, or as displacement ellipsoids; None in the wireframe model, which draws no atoms.

    `keep` (a mask over the atoms) keeps only those atoms. Atoms with a look of their own get its colour
    and size."""
    syms = sc.atoms.symbols
    vis = _plain_atoms(sc, st)
    if keep is not None:
        vis &= keep
    if st.model == "wireframe" or not vis.any():
        return None
    rgb = _rgb255(np.asarray(atom_colors(sc, st), object)[vis])
    sphere = pv.Sphere(radius=1, theta_resolution=res, phi_resolution=res)
    if st.model == "ellipsoid":
        mesh = shaped_mesh(sc.atoms.cart[vis], atom_shapes(sc, st)[vis], sphere.points, sphere.faces)
        mesh.point_data["rgb"] = np.repeat(rgb, sphere.n_points, axis=0)
        return mesh
    pts = pv.PolyData(sc.atoms.cart[vis])
    pts["r"] = np.array([element_radius(st, x) for x in syms[vis]]) * atom_scales(sc, st)[vis]
    pts["rgb"] = rgb
    return pts.glyph(geom=sphere, scale="r", orient=False, factor=1.0)


@lru_cache(maxsize=8)
def _unit_rings(res: int, surface_res: int | None) -> np.ndarray:
    """The three principal rings of the unit sphere, `res` points each. With `surface_res`, each point is moved
    onto the flat faces of the sphere mesh of that resolution (the one the atoms are drawn with), so the rings
    lie on the drawn surface instead of floating above its faces between their corners. A linear map keeps a
    point on its face, so this holds for every ellipsoid made from that sphere."""
    t = np.linspace(0, 2 * np.pi, res, endpoint=False)
    c, s, z = np.cos(t), np.sin(t), np.zeros(res)
    rings = np.concatenate([np.column_stack(v) for v in ((c, s, z), (z, c, s), (s, z, c))])
    if not surface_res:
        return rings
    sphere = pv.Sphere(radius=1, theta_resolution=surface_res, phi_resolution=surface_res)
    out = rings.copy()
    for i, d in enumerate(rings):
        hit, _ = sphere.ray_trace((0.0, 0.0, 0.0), 2 * d, first_point=True)
        if len(hit):
            out[i] = hit
    return out


def ellipse_mesh(sc: Scene, st: Settings, res: int = 48, lift: float = 1.003,
                 surface_res: int | None = ATOM_RES) -> pv.PolyData | None:
    """The three principal ellipses of each anisotropic atom, as closed lines lying on its surface.

    `surface_res`: the resolution of the drawn ellipsoid, whose faces the lines follow (None: the true
    ellipsoid). `lift` raises them a hair above it; the view also draws them a little in front in depth."""
    if st.model != "ellipsoid" or not st.principal_ellipses:
        return None
    vis = atom_drawn(sc, st) & is_anisotropic(sc.structure.u_cart[sc.atoms.origin])
    if not vis.any():
        return None
    rings = _unit_rings(res, surface_res) * lift
    shapes, centres = atom_shapes(sc, st)[vis], sc.atoms.cart[vis]
    pts = (np.einsum("mij,kj->mki", shapes, rings) + centres[:, None]).reshape(-1, 3)
    starts = np.arange(len(centres) * 3) * res
    ring = np.r_[np.arange(res), 0]                                  # closed: back to the first point
    lines = np.column_stack([np.full(len(starts), res + 1), starts[:, None] + ring[None]]).ravel()
    return pv.PolyData(pts, lines=lines)


@dataclass
class BondPieces:
    """The drawn bonds as straight pieces. A bond of one colour is one piece from atom to atom, so it shades as
    one smooth cylinder, and so is a two-tone bond between atoms of the same colour and material (Ti-Ti);
    other two-tone bonds are two halves meeting in their middle, each in its atom's colour."""
    rule: np.ndarray      # (n,) the rule index of each piece
    start: np.ndarray     # (n, 3)
    end: np.ndarray       # (n, 3)
    rgb: np.ndarray       # (n, 3) 0 to 1
    atoms: np.ndarray     # (n, 2) a whole bond's two atoms; a half's own atom, twice
    bond: np.ndarray      # (n,) the bond each piece belongs to: an index into the scene's pairs

    @property
    def whole(self) -> np.ndarray:
        return self.atoms[:, 0] != self.atoms[:, 1]


def bond_pieces(sc: Scene, st: Settings) -> BondPieces | None:
    """The pieces of the bonds between visible atoms; None if there are none."""
    if not len(sc.pairs):
        return None
    shown = atom_visible(sc, st)
    both = shown[sc.pairs[:, 0]] & shown[sc.pairs[:, 1]]
    pairs, rid, idx = sc.pairs[both], sc.rule_idx[both], np.where(both)[0]
    if not len(pairs):
        return None
    cart = sc.atoms.cart
    colors = atom_colors(sc, st)
    rgb = np.array([hex_to_rgb(c) for c in colors]).reshape(-1, 3)
    own = atom_materials(sc, st, None)          # None: the common material, the same for both
    i, j = pairs[:, 0], pairs[:, 1]
    # whole: a bond of one colour, or a two-tone bond whose atoms have the same colour and material
    one = np.array([st.bond_rules[r].color is not None or (colors[a] == colors[b] and own[a] == own[b])
                    for r, a, b in zip(rid.tolist(), i.tolist(), j.tolist())], bool)
    a, b = cart[i], cart[j]
    mid = (a + b) / 2
    h = ~one
    fixed = np.array([hex_to_rgb(st.bond_rules[r].color) if st.bond_rules[r].color else rgb[a]
                      for r, a in zip(rid[one].tolist(), i[one].tolist())]).reshape(-1, 3)
    return BondPieces(rule=np.concatenate([rid[one], rid[h], rid[h]]),
                      start=np.concatenate([a[one], a[h], mid[h]]),
                      end=np.concatenate([b[one], mid[h], b[h]]),
                      rgb=np.concatenate([fixed, rgb[i[h]], rgb[j[h]]]),
                      atoms=np.concatenate([pairs[one], np.c_[i[h], i[h]], np.c_[j[h], j[h]]]),
                      bond=np.concatenate([idx[one], idx[h], idx[h]]))


def piece_surfaces(sc: Scene, st: Settings, bp: BondPieces, common: Material | None) -> list[Material | None]:
    """Each piece's material: the bond's own (Settings.bond_looks), else its pair's or atom's (`bond_surface`)."""
    mats = atom_materials(sc, st, common)
    own = st.bond_looks
    out = []
    for r_i, a, b in zip(bp.rule.tolist(), bp.atoms[:, 0].tolist(), bp.bond.tolist()):
        m = own.get(sc.bond_key(b)) if own else None
        out.append(m if m is not None else bond_surface(st.bond_rules[r_i], mats[a], common))
    return out


def _piece_lines(bp: BondPieces, mask: np.ndarray) -> pv.PolyData:
    """The chosen pieces as two-point lines, each with its colour."""
    n = int(mask.sum())
    pts = np.empty((2 * n, 3))
    pts[0::2], pts[1::2] = bp.start[mask], bp.end[mask]
    cells = np.column_stack([np.full(n, 2), np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)]).ravel()
    pd = pv.PolyData(pts, lines=cells)
    pd.cell_data["rgb"] = (bp.rgb[mask] * 255).astype(np.uint8)
    return pd


def _pick_pieces(bp: BondPieces, keep: np.ndarray | None, select: np.ndarray | None) -> np.ndarray:
    mask = np.ones(len(bp.rule), bool)
    if keep is not None:                  # halves on these atoms, and whole bonds with both atoms among them
        mask &= keep[bp.atoms].all(1)
    if select is not None:
        mask &= select
    return mask


def bond_mesh(sc: Scene, st: Settings, res: int = 12, keep: np.ndarray | None = None,
              select: np.ndarray | None = None) -> pv.PolyData | None:
    """The bonds as tubes, all in one mesh: a bond of one colour is one cylinder, a two-tone bond two.

    None when space filling: the spheres touch, so bonds would only hide inside them. `keep` (a mask over the
    atoms) keeps only the halves on those atoms and the whole bonds between them; `select` (a mask over
    `bond_pieces`) keeps only those pieces."""
    if st.model == "spacefill":
        return None
    bp = bond_pieces(sc, st)
    if bp is None:
        return None
    mask = _pick_pieces(bp, keep, select)
    meshes = []
    for r_i in np.unique(bp.rule[mask]).tolist():        # one batch per rule: the tube radius is per rule
        meshes.append(_piece_lines(bp, mask & (bp.rule == r_i)).tube(
            radius=st.bond_rules[r_i].radius, n_sides=res, capping=False))
    if not meshes:
        return None
    return meshes[0] if len(meshes) == 1 else pv.merge(meshes)


def bond_groups(sc: Scene, st: Settings,
                common: Material | None) -> list[tuple[Material | None, np.ndarray, str | None]]:
    """(material, mask over `bond_pieces`, highlight colour): the bond pieces drawn together because they share
    a material (see `bond_surface`). As for atoms, a metal's highlight takes the piece's colour, so metallic
    pieces are drawn apart by colour. The group of the common material comes first."""
    bp = bond_pieces(sc, st)
    if bp is None:
        return []
    colors = atom_colors(sc, st)
    groups: dict[tuple, list] = {}
    for k, (r_i, i, surface) in enumerate(zip(bp.rule.tolist(), bp.atoms[:, 0].tolist(),
                                              piece_surfaces(sc, st, bp, common))):
        col = st.bond_rules[r_i].color or colors[i]
        groups.setdefault((surface, col if surface is not None and surface.metallic > 0 else None), []).append(k)
    out = []
    for mat, col in sorted(groups, key=lambda k: (k[0] is not common, k[1] or "")):
        mask = np.zeros(len(bp.rule), bool)
        mask[groups[mat, col]] = True
        out.append((mat, mask, col))
    return out


def wire_mesh(sc: Scene, st: Settings) -> pv.PolyData | None:
    """The bonds as coloured lines, for the wireframe model."""
    bp = bond_pieces(sc, st)
    return None if bp is None else _piece_lines(bp, np.ones(len(bp.rule), bool))


def lone_atoms(sc: Scene, st: Settings) -> pv.PolyData | None:
    """Visible atoms without a drawn bond, as coloured points, so the wireframe model doesn't lose them."""
    shown = atom_visible(sc, st)
    bonded = np.zeros(len(shown), bool)
    if len(sc.pairs):
        both = shown[sc.pairs[:, 0]] & shown[sc.pairs[:, 1]]
        bonded[sc.pairs[both].ravel()] = True
    lone = atom_drawn(sc, st) & ~bonded
    if not lone.any():
        return None
    pts = pv.PolyData(sc.atoms.cart[lone])
    pts["rgb"] = _rgb255(np.asarray(atom_colors(sc, st), object)[lone])
    return pts


def poly_faces(sc: Scene, el: str, centers: list[int] | None = None) -> list[list[int]]:
    """The faces of `el`'s polyhedra, or of those at these places in its `centers` only."""
    p = sc.polyhedra.get(el)
    if p is None:
        return []
    if centers is None:
        return p.faces
    wanted = set(centers)
    return [f for f, owner in zip(p.faces, p.face_center) if owner in wanted]


def polyhedra_mesh(sc: Scene, el: str, centers: list[int] | None = None) -> pv.PolyData | None:
    """`el`'s polyhedra as one mesh, or those at these places in its `centers` only."""
    faces = poly_faces(sc, el, centers)
    if not faces:
        return None
    flat = np.concatenate([[len(f), *f] for f in faces])
    return pv.PolyData(sc.polyhedra[el].points, flat)


def poly_edge_set(sc: Scene, el: str, centers: list[int], style) -> EdgeSet | None:
    """The edges of these polyhedra of `el`, ready to split into front and back."""
    faces = poly_faces(sc, el, centers)
    if not faces:
        return None
    p = sc.polyhedra[el]
    return EdgeSet.of(p.points, faces, p.point_center, style)


def selection_mesh(sc: Scene, st: Settings, sel: ItemSet, res: int = 16) -> pv.DataSet | None:
    """A shell just outside each selected item, to draw over the picture."""
    parts = []
    shown = atom_visible(sc, st)
    drawn = atom_drawn(sc, st)
    idx = [i for i in range(len(sc.atoms.cart)) if sc.atom_key(i) in sel.atoms and drawn[i]]
    if idx:
        sphere = pv.Sphere(radius=1.0, theta_resolution=res, phi_resolution=res)
        shapes = np.eye(3) * atom_radii(sc, st)[:, None, None] if st.model == "wireframe" else atom_shapes(sc, st)
        parts.append(shaped_mesh(sc.atoms.cart[idx], shapes[idx] * 1.15, sphere.points, sphere.faces))
    by_rule: dict[int, list] = {}
    for b, (i, j) in enumerate(sc.pairs.tolist()):
        if sc.bond_key(b) in sel.bonds and shown[i] and shown[j]:
            by_rule.setdefault(int(sc.rule_idx[b]), []).append((i, j))
    for r_i, pairs in by_rule.items():
        p = np.array(pairs)
        n = len(p)
        pts = np.empty((2 * n, 3))
        pts[0::2], pts[1::2] = sc.atoms.cart[p[:, 0]], sc.atoms.cart[p[:, 1]]
        lines = np.column_stack([np.full(n, 2), np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)]).ravel()
        parts.append(pv.PolyData(pts, lines=lines).tube(radius=st.bond_rules[r_i].radius * 1.4, n_sides=res))
    for p in sc.polyhedra.values():
        faces = []
        points = p.points.copy()
        for n, c in enumerate(p.centers):
            if sc.atom_key(c) not in sel.polyhedra:
                continue
            mine = [f for f, owner in zip(p.faces, p.face_center) if owner == n]
            faces += mine
            used = sorted({v for f in mine for v in f})
            centre = sc.atoms.cart[c]
            points[used] = centre + (points[used] - centre) * 1.03
        if faces:
            parts.append(pv.PolyData(points, np.concatenate([[len(f), *f] for f in faces])))
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else pv.merge(parts)


_CELL_EDGES = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))


def cell_corners(sc: Scene) -> np.ndarray:
    """(8, 3) corners of ONE unit cell at the origin; corner i has fractional coordinates (i>>2, i>>1 & 1, i & 1)."""
    return np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) @ sc.structure.lattice


def cell_mesh(sc: Scene) -> pv.PolyData:
    """Outline of ONE unit cell at the origin, independent of the grid."""
    lines = np.hstack([np.full((12, 1), 2), np.array(_CELL_EDGES)]).ravel()
    return pv.PolyData(cell_corners(sc), lines=lines)


def dashed_cell_mesh(sc: Scene, dash: float = 0.3, gap: float = 0.2) -> pv.PolyData:
    """The cell outline as dashes about `dash` Å long and `gap` Å apart, each edge starting and ending on a dash."""
    c = cell_corners(sc)
    pts = []
    for a, b in _CELL_EDGES:
        length = float(np.linalg.norm(c[b] - c[a]))
        n = max(1, round((length + gap) / (dash + gap)))         # dashes on this edge
        d = length / (n + (n - 1) * gap / dash)                   # stretched a little so both ends are dashes
        t0 = np.arange(n) * d * (1 + gap / dash) / length
        for t in t0:
            pts += [c[a] + (c[b] - c[a]) * t, c[a] + (c[b] - c[a]) * (t + d / length)]
    m = len(pts) // 2
    lines = np.column_stack([np.full(m, 2), np.arange(0, 2 * m, 2), np.arange(1, 2 * m, 2)]).ravel()
    return pv.PolyData(np.array(pts), lines=lines)


def solid_cell_mesh(sc: Scene, shape: str = "cylinder", radius: float = 0.04, res: int = 20) -> pv.PolyData:
    """The cell outline as bars with depth: round tubes with ball joints, or square bars with cube joints.

    A square bar's faces lie along the cell's faces, so the bars meet cleanly at the corners."""
    c = cell_corners(sc)
    if shape == "cylinder":
        tubes = cell_mesh(sc).tube(radius=radius, n_sides=res, capping=False)
        joints = pv.PolyData(c).glyph(geom=pv.Sphere(radius=radius, theta_resolution=res, phi_resolution=res),
                                      scale=False, orient=False)
        return pv.merge([tubes, joints])
    lat = sc.structure.lattice
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    pts, faces = [], []
    for a, b in _CELL_EDGES:
        u = c[b] - c[a]
        u = u / np.linalg.norm(u)
        axis = int(np.argmax(np.abs(np.linalg.inv(lat).T @ u)))      # the lattice vector this edge runs along
        v = lat[(axis + 1) % 3] - np.dot(lat[(axis + 1) % 3], u) * u  # across the bar, in a cell face
        v /= np.linalg.norm(v)
        w = np.cross(u, v)
        p0, p1 = c[a] - u * radius, c[b] + u * radius                # overlap at the corners: cube joints
        box = np.array([e + sv * radius * v + sw * radius * w for e in (p0, p1) for sv in (-1, 1) for sw in (-1, 1)])
        for q in quads:                                              # own vertices per face: sharp edges
            faces.append([4, *range(len(pts), len(pts) + 4)])
            pts.extend(box[list(q)])
    mesh = pv.PolyData(np.array(pts), np.concatenate(faces))
    return mesh.compute_normals(cell_normals=False, split_vertices=True, auto_orient_normals=True)


def square_cell_joints(sc: Scene, radius: float, grow: float = 1.01) -> pv.PolyData:
    """Blocks over the corners of the square-bar cell, a hair larger than the bars, for Blender.

    The bars overlap at the corners, so two bars' faces lie in the same plane there; the view doesn't mind, but
    Cycles shades such doubled faces black. Each block is the hull of the bar ends that meet at that corner,
    grown about the corner, so it covers the doubled faces (a cube in a right-angled cell)."""
    c, lat = cell_corners(sc), sc.structure.lattice
    ends: dict[int, list] = {}
    for a, b in _CELL_EDGES:
        u = (c[b] - c[a]) / np.linalg.norm(c[b] - c[a])
        axis = int(np.argmax(np.abs(np.linalg.inv(lat).T @ u)))
        v = lat[(axis + 1) % 3] - np.dot(lat[(axis + 1) % 3], u) * u
        v /= np.linalg.norm(v)
        w = np.cross(u, v)
        for k, d in ((a, u), (b, -u)):
            ends.setdefault(k, []).extend(c[k] + e * radius * d + sv * radius * v + sw * radius * w
                                          for e in (-1, 1) for sv in (-1, 1) for sw in (-1, 1))
    blocks = []
    for k, pts in ends.items():
        pts = c[k] + (np.array(pts) - c[k]) * grow
        blocks.append(pv.PolyData(pts).delaunay_3d().extract_surface(algorithm='dataset_surface').triangulate())
    return pv.merge(blocks)


GIZMO_REACH = 1.45     # half the marker's box, in arrow lengths: room for the labels beyond the tips
HEAD_LEN, HEAD_R = 5.7, 2.6     # arrowhead length and radius, in shaft radii
LABEL_HALF = 0.4       # half a label's extent past its centre, in label heights: where its nearest edge is


def axes_directions(lattice: np.ndarray, ax: AxesStyle) -> np.ndarray:
    """(3, 3) the a, b and c arrows, each as a vector of its length in marker units (the full size is 1)."""
    d = lattice / np.linalg.norm(lattice, axis=1, keepdims=True)
    return d * np.asarray(ax.arrow_scales)[:, None]


def axes_meshes(lattice: np.ndarray, ax: AxesStyle, res: int = 16) -> list[pv.PolyData]:
    """The three arrows, from the origin along the lattice directions, in marker units."""
    out = []
    r = ax.thickness * GIZMO_REACH / ax.size              # shaft radius in arrow lengths: thickness and size are both px
    for vec in axes_directions(lattice, ax):
        n = float(np.linalg.norm(vec))
        d = vec / n
        head = min(HEAD_LEN * r, n / 2) if ax.head == "cone" else r if ax.head == "round" else 0.0
        shaft = max(n - head, 1e-3)
        parts = [pv.Cylinder(center=d * shaft / 2, direction=d, radius=r, height=shaft, resolution=res)]
        if ax.head == "cone":
            parts.append(pv.Cone(center=d * (shaft + head / 2), direction=d, height=head, radius=HEAD_R * r, resolution=res))
        elif ax.head == "round":      # a half sphere of the bar's own radius closes the end
            parts.append(pv.Sphere(radius=r, center=d * shaft, theta_resolution=res, phi_resolution=res))
        out.append(pv.merge(parts).triangulate() if len(parts) > 1 else parts[0].triangulate())
    return out


def spread_labels(points: np.ndarray, away: np.ndarray, gap: float, rounds: int = 30) -> np.ndarray:
    """Push 2D label centres apart until no two are closer than `gap`. Two labels on the very same spot are
    split sideways, across the direction `away` of the first. (The Blender script repeats this loop.)"""
    p = np.array(points, float)
    for _ in range(rounds):
        moved = False
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                d = p[j] - p[i]
                n = float(np.linalg.norm(d))
                if n >= gap:
                    continue
                u = d / n if n > 1e-6 else np.array([-away[i][1], away[i][0]])
                k = (gap - n) / 2
                p[i], p[j] = p[i] - u * k, p[j] + u * k
                moved = True
        if not moved:
            break
    return p


def axes_label_places(lattice: np.ndarray, ax: AxesStyle, right: np.ndarray, up: np.ndarray,
                      offset: float, gap: float = 0.0) -> np.ndarray:
    """(3, 3) where the a, b, c labels go: past each arrow's tip, `offset` further along the arrow's direction
    as it looks on the screen (`right` and `up` are the screen's axes), so a label never lies on its own bar,
    however the crystal is turned. An arrow pointing straight at the viewer has no direction on the screen,
    so its label goes to the upper right. Labels closer than `gap` to each other are then pushed apart."""
    tips = axes_directions(lattice, ax)
    flat, away = [], []
    for tip in tips:
        s = np.array([tip @ right, tip @ up])
        n = float(np.linalg.norm(s))
        s = s / n if n > 1e-3 else np.array([0.7071, 0.7071])
        away.append(s)
        flat.append(np.array([tip @ right, tip @ up]) + s * offset)
    flat = spread_labels(np.array(flat), away, gap)
    depth = tips - np.outer(tips @ right, right) - np.outer(tips @ up, up)         # along the line of sight
    return flat[:, :1] * right + flat[:, 1:] * up + depth


def axes_label_offset(label_px: float, unit_px: float, gap_px: float = 0.0) -> float:
    """How far past the tip a label's centre sits, in arrow lengths: half the label plus `gap_px`."""
    return (LABEL_HALF * label_px + gap_px) / max(unit_px, 1e-6)


def axes_viewport(window: tuple[int, int], ax: AxesStyle, dpr: float = 1.0) -> tuple[float, float, float, float]:
    """The marker's square in normalised window coordinates (xmin, ymin, xmax, ymax). It may reach past the
    window: the marker can be moved partly or wholly out of the view. `window` is in pixels and `dpr` how many
    of them make one of the pixels the sizes are given in."""
    w, h = max(window[0], 1), max(window[1], 1)
    side = ax.size * dpr
    x0, y0 = ax.x * w - side / 2, ax.y * h - side / 2
    return x0 / w, y0 / h, (x0 + side) / w, (y0 + side) / h


def label_font_file(family: str, bold: bool, italic: bool) -> str | None:
    """The font file for a family and style, or None when it can't be found (matplotlib is optional)."""
    try:
        from matplotlib import font_manager as fm
        return fm.findfont(fm.FontProperties(family=family, weight="bold" if bold else "normal",
                                             style="italic" if italic else "normal"), fallback_to_default=False)
    except Exception:  # noqa: BLE001  (no matplotlib, or no such font)
        return None


def _style_label_font(prop, ax: AxesStyle) -> None:
    """Give a VTK text property the labels' font: the font file when there is one, else VTK's own Arial, Times
    or Courier."""
    path = label_font_file(ax.font_family, ax.bold, ax.italic)
    if path:
        prop.SetFontFamily(4)           # VTK_FONT_FILE
        prop.SetFontFile(path)
        return
    name = ax.font_family.lower()
    prop.SetFontFamilyAsString("Times" if "times" in name or "serif" in name else
                               "Courier" if "courier" in name or "mono" in name or "consolas" in name else "Arial")
    prop.SetBold(ax.bold)
    prop.SetItalic(ax.italic)


def clear_axes(pl: pv.Plotter) -> None:
    """Take the axes marker off the plotter."""
    old = getattr(pl, "_axes_marker", None)
    if old is None:
        return
    pl._axes_marker = None
    pl._axes_layout = None
    ren, cam_obs, win_obs = old
    pl.renderer.GetActiveCamera().RemoveObserver(cam_obs)
    pl.render_window.RemoveObserver(win_obs)
    pl.render_window.RemoveRenderer(ren)
    _drop_overlay_layer(pl)


def _drop_overlay_layer(pl: pv.Plotter) -> None:
    """Back to one layer once neither the axes marker nor the legend is drawn over the view."""
    if getattr(pl, "_axes_marker", None) is None and getattr(pl, "_legend", None) is None:
        pl.render_window.SetNumberOfLayers(1)


def _tiling(pl: pv.Plotter) -> bool:
    """Whether VTK is drawing a screenshot larger than the window, in tiles."""
    return tuple(pl.render_window.GetTileScale()) != (1, 1)


def overlay_scale(pl: pv.Plotter) -> int:
    return getattr(pl, "_overlay_scale", 1)


def set_overlay_scale(pl: pv.Plotter, scale: int) -> None:
    """Get the axes marker and the legend ready for a screenshot `scale` times the window (1: back to normal).

    VTK draws such a screenshot in tiles, zooming every camera and shifting its window centre for each tile
    itself. It adds the tile's shift to a centre the camera already had without scaling that centre, so the
    axes marker (which is placed by its window centre) would land nearer the middle, and it never grows text.
    So for the screenshot the marker's centre is given `scale` times over and the labels are `scale` times
    larger; their layouts are skipped while the tiles are drawn. The view may show them so for a moment."""
    pl._overlay_scale = max(int(scale), 1)
    for name in ("_axes_layout", "_legend_layout"):
        layout = getattr(pl, name, None)
        if layout is not None:
            layout()


def _label_size(labels, size: float, scale: int) -> None:
    """Labels at their size (points, which VTK grows with the window's DPI), `scale` times for a screenshot."""
    for t in labels:
        t.GetTextProperty().SetFontSize(int(round(size * scale)))


def update_axes(pl: pv.Plotter, lattice: np.ndarray, show: bool, ax: AxesStyle) -> None:
    """Put the axes marker in its place in the view, or take it away.

    The marker is a second renderer laid over the whole window. Its camera looks the way the main one does, so
    the arrows turn with the crystal, and it is shifted and scaled so the marker stays where it was put (a share
    of the window) at its size (in screen pixels, scaled with the display's own scaling), whatever the window
    is. It can therefore also lie partly or wholly outside the window."""
    clear_axes(pl)
    if not show:
        return
    from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D, vtkRenderer
    ren = vtkRenderer()
    ren.SetLayer(1)
    ren.InteractiveOff()
    for m, color in zip(axes_meshes(lattice, ax), ax.arrow_colors):
        actor = pv.Actor(mapper=pv.DataSetMapper(m))
        actor.prop.color = color
        actor.prop.ambient, actor.prop.diffuse, actor.prop.specular = 0.35, 0.7, 0.25
        ren.AddActor(actor)
    labels = []
    if ax.labels:
        for name, color in zip("abc", ax.arrow_colors):
            t = vtkBillboardTextActor3D()
            t.SetInput(name)
            p = t.GetTextProperty()
            p.SetColor(*hex_to_rgb(color))
            p.SetJustificationToCentered()
            p.SetVerticalJustificationToCentered()
            p.SetFontSize(int(round(ax.label_size)))          # points: VTK grows them with the window's DPI
            _style_label_font(p, ax)
            ren.AddActor(t)
            labels.append(t)
    cam = ren.GetActiveCamera()
    cam.ParallelProjectionOn()
    main = pl.renderer.GetActiveCamera()

    def layout(*_):
        if _tiling(pl):
            return
        k = overlay_scale(pl)
        look = np.array(main.GetPosition()) - np.array(main.GetFocalPoint())
        look = look / (np.linalg.norm(look) or 1.0)
        up = np.array(main.GetViewUp())
        right = np.cross(up, look)
        right = right / (np.linalg.norm(right) or 1.0)
        up = np.cross(look, right)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetPosition(*(look * 10))
        cam.SetViewUp(*up)
        cam.SetClippingRange(1, 20)
        w, h = pl.render_window.GetSize()
        dpr = pl.render_window.GetDPI() / 72              # the display's scaling: 1 on a plain screen
        side = ax.size * dpr
        cam.SetParallelScale(h * GIZMO_REACH / max(side, 1.0))          # half the window's height, in arrow lengths
        cam.SetWindowCenter(k * (1 - 2 * ax.x), k * (1 - 2 * ax.y))      # the marker's centre goes to (x, y)
        _label_size(labels, ax.label_size, k)
        if labels:
            px = ax.label_size * dpr
            unit = side / (2 * GIZMO_REACH)
            places = axes_label_places(lattice, ax, right, up, axes_label_offset(px, unit, ax.label_gap * dpr), px / unit)
            for t, pos in zip(labels, places):
                t.SetPosition(*pos)

    layout()
    pl._axes_layout = layout
    pl.render_window.SetNumberOfLayers(2)
    pl.render_window.AddRenderer(ren)
    cam_obs = main.AddObserver("ModifiedEvent", layout)
    win_obs = pl.render_window.AddObserver("StartEvent", layout)
    pl._axes_marker = (ren, cam_obs, win_obs)


# ---------- legend ----------
LEGEND_DISTANCE = 1e6  # px, the legend camera's distance: far enough that every ball is seen straight on
LEGEND_CHAR = 0.62     # a symbol's width per character, in label heights: enough to find the legend under the mouse


def legend_offsets(lg: LegendStyle, names: list[str]) -> list[tuple[float, float]]:
    """Each entry's ball centre from the legend's top left corner, in style pixels: (right, down).

    In a column each entry sits one row height under the last. In a row each entry starts where the last one's
    symbol ends (its width is guessed from its number of characters), plus the spacing."""
    tall = max(lg.ball_size, lg.label_size)
    if not lg.horizontal:
        return [(lg.ball_size / 2, tall / 2 + i * lg.row_height) for i in range(len(names))]
    out, left = [], 0.0
    for name in names:
        out.append((left + lg.ball_size / 2, tall / 2))
        left += lg.ball_size + lg.label_gap + LEGEND_CHAR * lg.label_size * len(name) + lg.spacing
    return out


def legend_rows(window: tuple[int, int], lg: LegendStyle, names: list[str] | int,
                dpr: float = 1.0) -> list[tuple[float, float, float]]:
    """(ball centre x, entry centre y, symbol's left edge x) in window pixels, from the bottom left, one per name
    (or for `names` entries when it is a number). The legend hangs from its top left corner at (x, y), a share of
    the window, down in a column or across in a row."""
    if isinstance(names, int):
        names = [""] * names
    w, h = max(window[0], 1), max(window[1], 1)
    left, top = lg.x * w, lg.y * h
    text = (lg.ball_size / 2 + lg.label_gap) * dpr                # from a ball's centre to its symbol
    return [(left + dx * dpr, top - dy * dpr, left + dx * dpr + text) for dx, dy in legend_offsets(lg, names)]


def legend_box(window: tuple[int, int], lg: LegendStyle, names: list[str], dpr: float = 1.0) -> tuple[float, float, float, float]:
    """The legend's rough box in normalised window coordinates (xmin, ymin, xmax, ymax), for picking it up."""
    w, h = max(window[0], 1), max(window[1], 1)
    names = names or ["XX"]
    tall = max(lg.ball_size, lg.label_size)
    if lg.horizontal:
        last = legend_offsets(lg, names)[-1][0] - lg.ball_size / 2
        width = last + lg.ball_size + lg.label_gap + LEGEND_CHAR * lg.label_size * len(names[-1])
        height = tall
    else:
        longest = max(len(s) for s in names)
        width = lg.ball_size + lg.label_gap + LEGEND_CHAR * lg.label_size * longest
        height = len(names) * lg.row_height - lg.spacing
    x0, y1 = lg.x * w, lg.y * h
    return x0 / w, (y1 - height * dpr) / h, (x0 + width * dpr) / w, y1 / h


def _luma(rgb) -> float:
    r, g, b = rgb
    return 0.299 * r + 0.587 * g + 0.114 * b


def legend_text_color(lg: LegendStyle, background: tuple[float, float, float], style_text: str | None = None) -> str:
    """The symbols' colour: the chosen one, else the style's text colour (the one of its captions), else, or when
    that would hardly show on the background (another background was picked), black on light and white on dark."""
    if lg.text_color:
        return lg.text_color
    if style_text and abs(_luma(hex_to_rgb(style_text)) - _luma(background)) >= 0.4:
        return style_text
    return "#000000" if _luma(background) > 0.5 else "#ffffff"


def _background_rgb(pl: pv.Plotter, style: ViewStyle | None = None) -> tuple[float, float, float]:
    """The view's background colour, the middle of a gradient. A patterned background (a picture) is the style's."""
    ren = pl.renderer
    if style is not None and ren.GetTexturedBackground():
        mid = (np.array(hex_to_rgb(style.background[0])) + hex_to_rgb(style.background[1])) / 2
        return tuple(float(v) for v in mid)
    lo = np.array(ren.GetBackground())
    if ren.GetGradientBackground():
        lo = (lo + np.array(ren.GetBackground2())) / 2
    return tuple(float(v) for v in lo)


def clear_legend(pl: pv.Plotter) -> None:
    """Take the legend off the plotter."""
    old = getattr(pl, "_legend", None)
    if old is None:
        return
    pl._legend = None
    pl._legend_layout = None
    ren, win_obs = old
    pl.render_window.RemoveObserver(win_obs)
    pl.render_window.RemoveRenderer(ren)
    _drop_overlay_layer(pl)


def legend_finishes(st: Settings, style: ViewStyle, entries: list[tuple[str, str]], ambient: float,
                    material: Material | None = None, reflections: bool = False) -> list[dict]:
    """How each legend ball is shaded: like its element's atoms in the picture, with the element's own material
    or the one for all atoms (None: the style's finish), and reflecting like them when reflections are on.

    Each is {"kw": add_mesh shading keywords, "surface": the material or None, "reflective": bool}."""
    out = []
    for el, color in entries:
        surface = element_material(st, el, material) if style.shader != "pencil" else None
        refl = reflective(surface, style, reflections)
        kw = (dict(smooth_shading=True, pbr=True, metallic=surface.metallic, roughness=max(surface.roughness, 0.04))
              if refl else style.material(ambient, surface))
        out.append({"kw": kw, "surface": surface, "reflective": refl})
    return out


def _shade_ball(actor, color: str, finish: dict | None) -> None:
    """Give a legend ball its colour and its element's finish (or a plain glossy one without a finish)."""
    prop = actor.prop
    prop.color = color
    if finish is None:
        prop.interpolation = "phong"
        prop.ambient, prop.diffuse, prop.specular, prop.specular_power = 0.25, 0.8, 0.6, 40
        return
    kw, surface = finish["kw"], finish["surface"]
    if kw.get("pbr"):
        prop.interpolation = "pbr"
        prop.metallic, prop.roughness = kw["metallic"], kw["roughness"]
    else:
        prop.interpolation = "phong" if kw.get("smooth_shading", True) else "flat"
        for name in ("ambient", "diffuse", "specular", "specular_power"):
            if name in kw:
                setattr(prop, name, kw[name])
    if surface is not None:
        actor.GetProperty().SetSpecularColor(surface.highlight(color))   # a metal's highlight takes its colour
        if finish["reflective"]:
            set_reflective(actor, surface)


def update_legend(pl: pv.Plotter, entries: list[tuple[str, str]], show: bool, lg: LegendStyle,
                  finishes: list[dict] | None = None, style: ViewStyle | None = None,
                  density: float = DEFAULT_DENSITY, lighting: Lighting | None = None) -> None:
    """Put the legend in its place in the view, or take it away.

    Like the axes marker it is a renderer of its own laid over the window, but its camera never turns: it looks at
    the window in pixels, so the balls and symbols keep their size and place (a share of the window) whatever the
    window is and however the crystal is turned. A light from the upper left shades the balls. `finishes` (from
    `legend_finishes`) gives each ball its element's material; metals reflect the same room as the crystal.
    The symbols take the `style`'s text colour unless one is chosen. In the pencil style the balls are hatched in
    colour pencil with a graphite outline, like the atoms (`density` and `lighting` as for them)."""
    clear_legend(pl)
    if not show or not entries:
        return
    from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D, vtkRenderer
    ren = vtkRenderer()
    ren.SetLayer(1)
    ren.InteractiveOff()
    ren.AutomaticLightCreationOff()
    ball = pv.Sphere(radius=1.0, theta_resolution=40, phi_resolution=40)
    text = legend_text_color(lg, _background_rgb(pl, style), style.text_color if style is not None else None)
    pl._legend_text = text
    pencil = style is not None and style.shader == "pencil"
    dpi = pl.render_window.GetDPI() / 72
    shell = None
    if style is not None and style.outline and style.outline_width > 0:
        pad = style.outline_width / 0.5          # the atoms' outline, as a share of a typical radius (0.5 A)
        shell = wobbly(ball, pad) if pencil else hull(ball, pad)
    balls, labels, shells, pencils = [], [], [], []
    finishes = finishes or [None] * len(entries)
    for (el, color), finish in zip(entries, finishes):
        # The colour goes in as per-point colours, as the atoms' does: VTK's physically based shading treats an
        # actor's own colour differently, which made a metal ball darker than its atoms, with a silver rim.
        painted = ball.copy()
        painted.point_data.set_scalars(np.tile((np.array(hex_to_rgb(color)) * 255).round().astype(np.uint8),
                                               (painted.n_points, 1)), "rgb")
        mapper = pv.DataSetMapper(painted)
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        a = pv.Actor(mapper=mapper)
        _shade_ball(a, color, finish)
        a._surface = finish["surface"] if finish is not None else None
        a._styled = finish is not None
        if pencil:
            pencil_shade(a, style.background[1], dpi, density, lighting or style.lighting)
            pencils.append(a)
        ren.AddActor(a)
        balls.append(a)
        if shell is not None:
            o = pv.Actor(mapper=pv.DataSetMapper(shell))
            o.prop.color = tuple(style.contour_rgb(hex_to_rgb(color)))
            o.prop.lighting = False
            o.prop.culling = "front"
            ren.AddActor(o)
            shells.append(o)
        t = vtkBillboardTextActor3D()
        t.SetInput(el)
        p = t.GetTextProperty()
        p.SetColor(*hex_to_rgb(text))
        p.SetJustificationToLeft()
        p.SetVerticalJustificationToCentered()
        p.SetFontSize(int(round(lg.label_size)))          # points: VTK grows them with the window's DPI
        _style_label_font(p, lg)
        ren.AddActor(t)
        labels.append(t)
    cam = ren.GetActiveCamera()
    cam.ParallelProjectionOn()

    def layout(*_):
        if _tiling(pl):
            return
        w, h = pl.render_window.GetSize()
        dpr = pl.render_window.GetDPI() / 72
        r = lg.ball_size * dpr / 2
        # Far away, so every ball is seen straight on: VTK's metal shading takes the direction to the camera
        # from each point, as if in perspective, and from 1000 px a ball off the window's centre was seen at a
        # slant, so its rim on the far side caught the room's grey reflection as a silver ring.
        cam.SetFocalPoint(w / 2, h / 2, 0)
        cam.SetPosition(w / 2, h / 2, LEGEND_DISTANCE)
        cam.SetViewUp(0, 1, 0)
        cam.SetParallelScale(h / 2)
        _label_size(labels, lg.label_size, overlay_scale(pl))
        cam.SetClippingRange(LEGEND_DISTANCE - 4000, LEGEND_DISTANCE + 4000)
        rows = legend_rows((w, h), lg, [el for el, _ in entries], dpr)
        for i, (a, t, (bx, cy, tx)) in enumerate(zip(balls, labels, rows)):
            a.SetScale(r, r, r)
            a.SetPosition(bx, cy, 0)
            t.SetPosition(tx, cy, 2 * r + 1)              # in front of the balls and their outlines
            if shells:
                shells[i].SetScale(r, r, r)
                shells[i].SetPosition(bx, cy, 0)

    layout()
    pl._legend_layout = layout
    pl.render_window.SetNumberOfLayers(2)
    pl.render_window.AddRenderer(ren)
    win_obs = pl.render_window.AddObserver("StartEvent", layout)
    pl._legend = (ren, win_obs)
    pl._legend_balls = [a for a in balls if a._styled]
    pl._legend_pencil = pencils
    sync_legend_lights(pl)
    if any(f is not None and f["reflective"] for f in finishes):
        sync_legend_room(pl)


def legend_pencil_balls(pl: pv.Plotter) -> list:
    """The legend's balls drawn in colour pencil, for changing their density, light or stroke width in place."""
    return list(getattr(pl, "_legend_pencil", [])) if getattr(pl, "_legend", None) is not None else []


def sync_legend_lights(pl: pv.Plotter) -> None:
    """Light the legend's balls with the crystal's lights. They are camera lights, so from the legend's own camera
    they fall on the balls just as they fall on the atoms. Without any, one light from the upper left."""
    from vtkmodules.vtkRenderingCore import vtkLight
    old = getattr(pl, "_legend", None)
    if old is None:
        return
    ren = old[0]
    ren.RemoveAllLights()
    lights = [li for li in pl.renderer.GetLights() if li.GetSwitch()]
    if not lights:
        li = vtkLight()
        li.SetLightTypeToCameraLight()
        li.SetPosition(-1, 1, 1.6)
        li.SetFocalPoint(0, 0, 0)
        lights = [li]
    for li in lights:
        copy = vtkLight()
        copy.DeepCopy(li)
        ren.AddLight(copy)


def sync_legend_room(pl: pv.Plotter) -> None:
    """Let the legend's metal balls reflect the same studio room as the crystal's metals.

    The room's picture is in camera directions and the legend's camera never turns, so it is used as it is."""
    old = getattr(pl, "_legend", None)
    if old is None:
        return
    ren, main = old[0], pl.renderer
    if main.GetUseImageBasedLighting() and main.GetEnvironmentTexture() is not None:
        ren.SetEnvironmentTexture(main.GetEnvironmentTexture(), False)
        ren.SetEnvironmentUp(0, 1, 0)
        ren.SetEnvironmentRight(1, 0, 0)
        ren.UseImageBasedLightingOn()
    else:
        ren.UseImageBasedLightingOff()


def set_legend_ambient(pl: pv.Plotter, lighting: Lighting) -> None:
    """New ambient for the legend's balls, as `set_ambient` does for the crystal's atoms, without a redraw."""
    for a in getattr(pl, "_legend_balls", []) if getattr(pl, "_legend", None) is not None else []:
        prop = a.GetProperty()
        if a._surface is not None:
            prop.SetAmbient(a._surface.phong(ambient=lighting.ambient)["ambient"])
        else:
            prop.SetAmbient(lighting.ambient)


# ---------- looks ----------
def set_lights(pl: pv.Plotter, lighting: Lighting) -> None:
    """Replace the plotter's lights. They are camera lights, so they turn with the view."""
    pl.remove_all_lights()
    for li in lighting.lights:
        pl.add_light(pv.Light(position=li.position, focal_point=(0, 0, 0), color=li.color,
                              intensity=li.intensity, light_type="camera light"))
    if not lighting.lights:
        # A dark light: without any light VTK leaves the surface normals out of its shaders, and the glass
        # and pencil shaders need them.
        pl.add_light(pv.Light(position=(0, 0, 1), focal_point=(0, 0, 0), intensity=0.0, light_type="camera light"))
    sync_legend_lights(pl)            # the legend's balls are lit as the atoms are


def set_ambient(actors: dict, lighting: Lighting) -> None:
    """Change the ambient of drawn actors in place; outlines, glows and line cells are unlit and keep theirs.

    An actor drawn with a material keeps the material's share of ambient on top of the lighting's."""
    for key, a in actors.items():
        if key == "selection" or ("_" in key and not key.endswith("_back")):
            continue
        prop = a.GetProperty()
        if not prop.GetLighting():
            continue
        surface = getattr(a, "_surface", None)
        if surface is not None:
            prop.SetAmbient(surface.phong(ambient=lighting.ambient)["ambient"])
        else:
            prop.SetAmbient(max(lighting.ambient, 0.1) if key.startswith("poly") else lighting.ambient)


# Reflections: metals mirror their surroundings, and with nothing to mirror they look black or flat. VTK's
# physically based shading can light them from a picture of the surroundings (image-based lighting), so the
# view gets a soft studio room, built from the style's background and with a bright patch where each light is.
# The room turns with the camera, as the lights do, so a highlight sits where the light is.
def environment_image(lighting: Lighting, background: tuple[str, str], width: int = 256,
                      height: int = 128) -> np.ndarray:
    """(height, width, 3) float32 linear radiance around the camera, as an equirectangular picture.

    Row 0 looks straight down; directions are the camera's: +x right, +y up, +z towards the viewer."""
    theta = ((np.arange(width) + 0.5) / width - 0.5) * 2 * np.pi
    phi = ((np.arange(height) + 0.5) / height - 0.5) * np.pi
    t, p = np.meshgrid(theta, phi)
    d = np.stack([np.cos(p) * np.cos(t), np.sin(p), np.cos(p) * np.sin(t)], -1)
    lo, hi = (np.asarray(hex_to_rgb(c)) ** 2.2 for c in background)
    floor, sky = 0.7 * 0.08 + 0.3 * lo, 0.7 * 0.8 + 0.3 * hi            # mostly grey, a little of the background
    k = np.clip((d[..., 1] + 0.25) / 0.7, 0, 1)[..., None]
    k = k * k * (3 - 2 * k)
    img = (floor + (sky - floor) * k) * (0.35 + lighting.ambient)
    for li in lighting.lights:
        n = np.linalg.norm(li.position)
        if n == 0 or li.intensity <= 0:
            continue
        c = np.clip((d @ (np.asarray(li.position) / n) - np.cos(np.radians(18))) /
                    (np.cos(np.radians(8)) - np.cos(np.radians(18))), 0, 1)[..., None]
        img = img + c * c * (3 - 2 * c) * 5.0 * li.intensity * np.asarray(hex_to_rgb(li.color)) ** 2.2
    return img.astype(np.float32)


class Reflections:
    """The surroundings that metals reflect in the view, on or off. The room follows the camera."""

    def __init__(self, pl: pv.Plotter):
        self.pl = pl
        self.on = False
        pl.renderer.AddObserver("StartEvent", lambda *_: self._follow_camera())

    def set(self, lighting: Lighting, background: tuple[str, str], on: bool = True) -> None:
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonDataModel import vtkImageData
        from vtkmodules.vtkRenderingCore import vtkTexture
        ren = self.pl.renderer
        self.on = on
        if not on:
            ren.UseImageBasedLightingOff()
            sync_legend_room(self.pl)
            return
        img = environment_image(lighting, background)
        data = vtkImageData()
        data.SetDimensions(img.shape[1], img.shape[0], 1)
        data.GetPointData().SetScalars(numpy_to_vtk(img.reshape(-1, 3), deep=True))
        tex = vtkTexture()
        tex.SetInputData(data)
        tex.SetColorModeToDirectScalars()     # radiance as it is, not through a colour map
        tex.MipmapOn()
        tex.InterpolateOn()
        ren.SetEnvironmentTexture(tex, False)
        ren.UseImageBasedLightingOn()
        sync_legend_room(self.pl)          # the legend's metals reflect the new room too

    def _follow_camera(self) -> None:
        if not self.on:
            return
        cam = self.pl.renderer.GetActiveCamera()
        fwd = np.subtract(cam.GetFocalPoint(), cam.GetPosition())
        right = np.cross(fwd, cam.GetViewUp())
        if np.linalg.norm(right) == 0 or np.linalg.norm(fwd) == 0:
            return
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd / np.linalg.norm(fwd))
        self.pl.renderer.SetEnvironmentUp(*up)
        self.pl.renderer.SetEnvironmentRight(*right)


def reflective(surface: Material | None, style: ViewStyle, reflections: bool) -> bool:
    """Whether a material is drawn with physically based shading and reflections: metals, when they are on."""
    return reflections and surface is not None and surface.metallic > 0 and style.shader != "pencil"


def set_reflective(actor, surface: Material) -> None:
    """Coat and specular level for an actor drawn with physically based shading."""
    prop = actor.GetProperty()
    f0 = np.sqrt(0.08 * min(max(surface.specular, 0.01), 1.0))      # Blender's specular level to an IOR
    prop.SetBaseIOR(float((1 + f0) / (1 - f0)))
    prop.SetCoatStrength(float(surface.coat))
    prop.SetCoatRoughness(0.05)


OCCLUSION_BIAS = 0.05    # times the occlusion radius; see apply_look
# VTK's ambient occlusion keeps each pixel's distance from the camera as a 16-bit float, which has 11
# significant bits: 200 Å away it can only tell depths 0.125 Å apart. A surface sloping away from the camera
# is then stored as flat steps, and each step shades the next one as a ring (the stripes on bonds and atoms
# seen from far away, e.g. with a long perspective camera distance). The bias must clear one such step.
DEPTH_STEPS_CLEARED = 1.6


def depth_step(far: float) -> float:
    """The smallest depth difference a 16-bit float can hold at `far` from the camera."""
    return 2.0 ** (np.floor(np.log2(max(far, 1e-6))) - 10)


OCCLUSION_REACH = 2.5    # the occlusion radius is at least this many biases, so a far camera keeps some shading


def occlusion_fit(radius: float, far: float) -> tuple[float, float]:
    """The occlusion radius and bias for a crystal whose far side is `far` from the camera. The bias (how far
    in front a neighbour must be to shade a point) is a share of the radius, but never less than the stored
    depth's precision there, so the steps don't shade; the radius then grows to keep reaching past the bias."""
    bias = max(OCCLUSION_BIAS * radius, DEPTH_STEPS_CLEARED * depth_step(far))
    return max(radius, OCCLUSION_REACH * bias), bias


def _far_depth(ren) -> float:
    """The distance from the camera, along its view, to the far side of everything visible."""
    b = ren.ComputeVisiblePropBounds()
    if b[0] > b[1]:
        return 1.0
    cam = ren.GetActiveCamera()
    lo, hi = np.array(b[0::2]), np.array(b[1::2])
    centre, half = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2
    return float(np.dot(centre - np.array(cam.GetPosition()), cam.GetDirectionOfProjection()) + half)


def _fit_occlusion_bias(pl: pv.Plotter) -> None:
    """Before each frame: the occlusion bias for where the camera now stands (zooming and the perspective
    camera distance move it)."""
    ren = pl.renderer
    ssao = getattr(getattr(ren, "_render_passes", None), "_ssao_pass", None)
    if ssao is not None:
        radius, bias = occlusion_fit(ren._pc_occlusion_radius, _far_depth(ren))
        ssao.SetRadius(radius)
        ssao.SetBias(bias)


def apply_look(pl: pv.Plotter, style: ViewStyle, override: tuple[str, str] | None = None,
               occlusion_radius: float = 0.6, lighting: Lighting | None = None) -> None:
    """Lights, background and ambient occlusion for a style. `override` replaces the style's background and
    `lighting` its lights."""
    ren = pl.renderer
    set_lights(pl, lighting or style.lighting)
    if override is None and style.pattern:
        tex = pv.Texture(background_image(style)[::-1].copy())     # VTK puts row 0 at the bottom
        tex.interpolate = True
        ren.SetBackgroundTexture(tex)
        ren.TexturedBackgroundOn()
        ren.GradientBackgroundOff()
    else:
        ren.TexturedBackgroundOff()
        lo, hi = override or style.background
        pl.set_background(lo, top=hi)
    try:
        pl.disable_ssao()
        if style.ssao:
            # The bias keeps smooth spheres from shading themselves in bands (at 1 % of the radius they did,
            # and showed as stripes on atoms seen through see-through polyhedra); before each frame
            # _fit_occlusion_bias raises it for a far camera (see DEPTH_STEPS_CLEARED).
            # 64 samples a pixel look the same as 128 once blurred, at half the cost while turning the crystal
            pl.enable_ssao(radius=occlusion_radius, bias=OCCLUSION_BIAS * occlusion_radius, kernel_size=64, blur=True)
            ren._pc_occlusion_radius = occlusion_radius
            if not getattr(ren, "_pc_bias_follows", False):
                ren.AddObserver("StartEvent", lambda *_: _fit_occlusion_bias(pl))
                ren._pc_bias_follows = True
            _fit_occlusion_bias(pl)
    except Exception:  # noqa: BLE001  some drivers lack the depth texture SSAO needs; the picture works without
        pass


def occlusion_radius(sc: Scene, st: Settings) -> float:
    """Ambient occlusion reaches about one typical atom radius, so crevices darken but open faces don't."""
    r = atom_radii(sc, st)
    return float(np.clip(np.median(r) * 1.2, 0.2, 2.0)) if len(r) else 0.6


def hull(mesh: pv.PolyData, pad: float) -> pv.PolyData:
    """The mesh pushed out along its normals, for an inverted-hull (cel) outline."""
    m = mesh.copy()
    m.clear_data()
    m = m.triangulate().compute_normals(cell_normals=False, split_vertices=False, auto_orient_normals=False)
    m.points = m.points + m.point_data["Normals"] * pad
    return m


# Fog (depth cueing): every surface fades towards the background with its distance from the camera, so the
# front of the crystal stands out. Added after VTK's lighting and texturing, so it works with every style.
_FOG_IMPL = """//VTK::TCoord::Impl
  {
    float fogZ = gl_FragCoord.z * 2.0 - 1.0;
    float fogDepth = fogPerspective > 0.5
        ? 2.0 * fogNear * fogFar / (fogFar + fogNear - fogZ * (fogFar - fogNear))
        : fogNear + gl_FragCoord.z * (fogFar - fogNear);
    float fogK = fogAmount * smoothstep(fogStart, fogEnd, fogDepth);
    float fogY = fogTileY0 + gl_FragCoord.y / fogHeight * fogTileSpan;   // 0 at the bottom of the whole picture
    vec3 fogColor = mix(fogBottom, fogTop, clamp(fogY, 0.0, 1.0));
    fragOutput0.rgb = mix(fragOutput0.rgb, fogColor, fogK);
  }
"""


FOG_REFERENCES = ("front", "centre", "selection")


class Fog:
    """Depth fog on a plotter's actors.

    The fog starts at a reference depth, the front or centre of the crystal or the selected items, moved
    forwards (negative) or backwards (positive) by `offset`, and thickens over `length` until it is `strength`
    thick. Offset and length are fractions of the crystal's depth, so they mean the same for a small cell and
    a big block, at any zoom. The uniforms follow the camera on every render: moving the camera or changing
    any setting needs no redraw."""

    def __init__(self, pl: pv.Plotter, strength: float = 0.0, reference: str = "front", offset: float = 0.25,
                 length: float = 0.75):
        self.pl = pl
        self.strength = strength                 # 0 off, 1 the fog hides what is past its end completely
        self.reference = reference               # one of FOG_REFERENCES
        self.offset = offset                     # where the fog starts, from the reference, in crystal depths
        self.length = length                     # how far it takes to thicken fully, in crystal depths
        self.focus: np.ndarray | None = None     # the selected items' positions, for the "selection" reference
        self.colors = ("#000000", "#000000")    # bottom and top of the background the fog fades into
        self.box = np.zeros((1, 3))              # corners of the crystal's bounding box
        self._actors: list = []
        pl.renderer.AddObserver("StartEvent", lambda *_: self.update())

    @property
    def on(self) -> bool:
        return self.strength > 0

    def fit(self, points: np.ndarray) -> None:
        """Measure the fog against these points (the crystal)."""
        if len(points):
            lo, hi = points.min(0), points.max(0)
            self.box = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]]
                                 for i in (0, 1) for j in (0, 1) for k in (0, 1)])

    def span(self) -> tuple[float, float, float]:
        """(start, end, amount): distances from the camera where the fog starts and is thickest, and how thick."""
        cam = self.pl.renderer.GetActiveCamera()
        pos, focal = np.array(cam.GetPosition()), np.array(cam.GetFocalPoint())
        view = (focal - pos) / (np.linalg.norm(focal - pos) or 1.0)
        depth = (self.box - pos) @ view
        front, back = float(depth.min()), max(float(depth.max()), float(depth.min()) + 0.5)
        size = back - front
        if self.reference == "selection" and self.focus is not None and len(self.focus):
            ref = float(((self.focus - pos) @ view).mean())
        elif self.reference in ("centre", "selection"):     # nothing selected: the centre stands in
            ref = (front + back) / 2
        else:
            ref = front
        start = ref + self.offset * size
        return start, start + max(self.length, 0.02) * size, float(np.clip(self.strength, 0.0, 1.0))

    def shade(self, actor) -> None:
        actor.GetShaderProperty().AddFragmentShaderReplacement("//VTK::TCoord::Impl", True, _FOG_IMPL, False)
        self._actors.append(actor)
        self._set(actor, self.span())

    def forget(self) -> None:
        self._actors.clear()

    def update(self) -> None:
        if self._actors:
            span = self.span()
            for a in self._actors:
                self._set(a, span)

    def _set(self, actor, span: tuple[float, float, float]) -> None:
        cam = self.pl.renderer.GetActiveCamera()
        near, far = cam.GetClippingRange()
        start, end, amount = span
        u = actor.GetShaderProperty().GetFragmentCustomUniforms()
        u.SetUniformf("fogNear", float(near))
        u.SetUniformf("fogFar", float(far))
        u.SetUniformf("fogPerspective", 0.0 if cam.GetParallelProjection() else 1.0)
        u.SetUniformf("fogStart", start)
        u.SetUniformf("fogEnd", end)
        u.SetUniformf("fogAmount", amount)
        u.SetUniform3f("fogBottom", list(hex_to_rgb(self.colors[0])))
        u.SetUniform3f("fogTop", list(hex_to_rgb(self.colors[1])))
        u.SetUniformf("fogHeight", float(max(self.pl.renderer.GetSize()[1], 1)))
        tile = self.pl.render_window.GetTileViewport()     # a big screenshot is drawn in tiles
        u.SetUniformf("fogTileY0", float(tile[1]))
        u.SetUniformf("fogTileSpan", float(tile[3] - tile[1]))


def selection_points(sc: Scene, sel: ItemSet) -> np.ndarray:
    """(n, 3) positions of the selected atoms, polyhedron centres and bond midpoints."""
    cart = sc.atoms.cart
    idx = [i for i in range(len(cart)) if sc.atom_key(i) in sel.atoms or sc.atom_key(i) in sel.polyhedra]
    mids = [(cart[i] + cart[j]) / 2 for b, (i, j) in enumerate(sc.pairs.tolist()) if sc.bond_key(b) in sel.bonds]
    return np.vstack([cart[idx].reshape(-1, 3), np.array(mids).reshape(-1, 3)])


# Colour pencil, drawn in screen space: strokes of the atom's colour on the paper, denser where the
# surface turns from the light, cross-hatched in the shade and touched with graphite in the darkest parts.
_PENCIL_DEC = """//VTK::Light::Dec
float pencilHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float pencilStrokes(vec2 p, vec2 dir, float period, float seed) {
  float across = dot(p, dir);
  float along = dot(p, vec2(-dir.y, dir.x));
  float row = floor(across / period);
  float dash = floor((along + pencilHash(vec2(row, seed)) * 40.0) / 18.0);
  float jitter = pencilHash(vec2(row, dash + seed));
  float wave = 0.5 + 0.5 * sin(6.2831853 * (across / period + 0.35 * jitter) + 0.15 * sin(along * 0.05));
  return wave * (0.75 + 0.5 * pencilHash(vec2(dash, row + seed * 3.0)));
}
"""
_PENCIL_IMPL = """//VTK::Light::Impl
  {
    vec3 ink = diffuseColor;
    vec3 n = normalize(normalVCVSOutput);
    if (!gl_FrontFacing) n = -n;
    float d = clamp(dot(n, normalize(pencilLight)), 0.0, 1.0);
    float rim = 1.0 - clamp(abs(n.z), 0.0, 1.0);
    float tone = clamp(0.1 + 0.95 * d - 0.35 * rim * rim, 0.0, 1.0);     // 1 in the light, 0 in the shade
    vec2 p = gl_FragCoord.xy / pencilScale;
    float tooth = pencilHash(floor(p));
    float s1 = pencilStrokes(p, normalize(vec2(1.0, 1.0)), 4.5, 1.0);
    float s2 = pencilStrokes(p, normalize(vec2(1.0, -0.6)), 4.0, 7.0);
    float k = pencilDensity;                                             // 0 light sketch, 1 fully coloured in
    float pig = (0.08 + 0.22 * (1.0 - tone) + 0.62 * k) * (0.6 + 0.4 * tooth);   // the wash under the strokes
    pig = max(pig, smoothstep(0.05, 0.0, s1 - (0.05 + 0.85 * (1.0 - tone) + 0.7 * k)) * 0.95);
    pig = max(pig, smoothstep(0.05, 0.0, s2 - 1.1 * (0.6 - tone + 0.45 * k)) * 0.9);
    pig *= 0.8 + 0.2 * tooth;                                            // the paper's tooth breaks the strokes
    pig = clamp(pig, 0.0, 1.0);
    vec3 col = mix(paperColor, ink * 0.92, pig);
    float graphite = smoothstep(0.3, 0.0, tone) * smoothstep(0.05, 0.0, s2 - 0.45);
    col = mix(col, vec3(0.23, 0.21, 0.19), 0.55 * graphite);
    float alpha = fragOutput0.a;
    if (alpha < 0.999) alpha = clamp(alpha * (0.3 + 1.1 * pig), 0.0, 1.0);   // see-through between the strokes
    fragOutput0 = vec4(col, alpha);
  }
"""


def pencil_shade(actor, paper: str, scale: float = 1.0, density: float = DEFAULT_DENSITY,
                 lighting: Lighting | None = None) -> None:
    """Draw the actor as colour pencil.

    `scale` widens the strokes for high-DPI screens and big screenshots; `density` (0 to 1) is how heavily
    the pencil is laid on, from a light sketch to fully coloured in. The shading follows the strongest light."""
    sp = actor.GetShaderProperty()      # VTK declares the custom uniforms itself
    sp.AddFragmentShaderReplacement("//VTK::Light::Dec", True, _PENCIL_DEC, False)
    sp.AddFragmentShaderReplacement("//VTK::Light::Impl", True, _PENCIL_IMPL, False)
    set_pencil_scale(actor, scale)
    set_pencil_density(actor, density)
    set_pencil_light(actor, lighting)
    sp.GetFragmentCustomUniforms().SetUniform3f("paperColor", list(hex_to_rgb(paper)))


PENCIL_LIGHT = (-0.6, 0.8, 1.0)      # where the pencil's light comes from when there are no lights


def set_pencil_light(actor, lighting: Lighting | None) -> None:
    lights = lighting.lights if lighting else ()
    pos = max(lights, key=lambda li: li.intensity).position if lights else PENCIL_LIGHT
    actor.GetShaderProperty().GetFragmentCustomUniforms().SetUniform3f("pencilLight", [float(v) for v in pos])


def set_pencil_scale(actor, scale: float) -> None:
    actor.GetShaderProperty().GetFragmentCustomUniforms().SetUniformf("pencilScale", float(scale))


def set_pencil_density(actor, density: float) -> None:
    actor.GetShaderProperty().GetFragmentCustomUniforms().SetUniformf("pencilDensity",
                                                                      float(np.clip(density, 0.0, 1.0)))


def is_pencil(key: str) -> bool:
    """Whether draw_scene gave this actor the pencil shader (in the pencil style)."""
    return key.startswith(("atoms", "bonds", "partial", "poly")) and "_" not in key


def wobbly(mesh: pv.PolyData, pad: float, seed: int = 3) -> pv.PolyData:
    """An outline hull whose thickness wanders, so it reads as drawn by hand."""
    h = hull(mesh, 0.0)
    rng = np.random.default_rng(seed)
    p = h.points
    wave = np.sin(p @ rng.normal(size=3) * 3.0 + rng.random() * 6) + 0.5 * np.sin(p @ rng.normal(size=3) * 7.0)
    h.points = p + h.point_data["Normals"] * (pad * (1.0 + 0.45 * wave))[:, None]
    return h


def add_plate(pl: pv.Plotter, texts: list[Text], scale: int = 1) -> list:
    """Overlay text actors, offset in pixels from a corner so they keep their spacing at any window size.

    `scale` matches a screenshot taken at that scale, which enlarges the picture but not 2D text."""
    from vtkmodules.vtkCommonCore import VTK_FONT_FILE
    from vtkmodules.vtkRenderingCore import vtkCoordinate, vtkTextActor
    corners = {"top-left": (0.0, 1.0, 1, -1, 0), "bottom-left": (0.0, 0.0, 1, 1, 0),
               "bottom-right": (1.0, 0.0, -1, 1, 2)}
    k = scale * pl.render_window.GetDPI() / 72     # VTK grows fonts with the DPI, so the gaps must grow too
    actors = []
    for t in texts:
        ax, ay, sx, sy, justify = corners[t.corner]
        a = vtkTextActor()
        a.SetInput(t.text)
        prop = a.GetTextProperty()
        f = font_file(t.font)
        if f:
            prop.SetFontFamily(VTK_FONT_FILE)
            prop.SetFontFile(f)
        else:
            {"serif": prop.SetFontFamilyToTimes, "serif-italic": prop.SetFontFamilyToTimes,
             "mono": prop.SetFontFamilyToCourier}.get(t.font, prop.SetFontFamilyToArial)()
            prop.SetItalic(t.font == "serif-italic")
        prop.SetFontSize(t.size * scale)
        prop.SetColor(hex_to_rgb(t.color))
        prop.SetJustification(justify)
        prop.SetVerticalJustification(2 if sy < 0 else 0)
        ref = vtkCoordinate()
        ref.SetCoordinateSystemToNormalizedViewport()
        ref.SetValue(ax, ay)
        pos = a.GetPositionCoordinate()
        pos.SetCoordinateSystemToDisplay()
        pos.SetReferenceCoordinate(ref)
        pos.SetValue(sx * t.x * k, sy * t.y * k)
        pl.add_actor(a, reset_camera=False, render=False)
        actors.append(a)
    return actors


# Glass: VTK fades a see-through face's highlight with its opacity, so faint glass would lose its shine. The
# glass shader adds its own highlight from the view's lights, at full strength, and lets a face show more as
# it turns edge-on (the Fresnel effect), which is what makes clear glass read as glass.
GLASS_LIGHTS = 6
_GLASS_IMPL = """//VTK::Light::Impl
  {
    vec3 gn = normalize(normalVCVSOutput);
    if (gn.z < 0.0) gn = -gn;                         // both sides of a face catch the light
    float edgeOn = pow(1.0 - clamp(gn.z, 0.0, 1.0), 3.0);
    vec4 gl[GLASS_LIGHTS] = vec4[GLASS_LIGHTS](GLASS_LIST);
    float hl = 0.0;
    for (int i = 0; i < GLASS_LIGHTS; ++i) {
      if (gl[i].w > 0.0) {
        vec3 h = normalize(normalize(gl[i].xyz) + vec3(0.0, 0.0, 1.0));
        hl += gl[i].w * pow(max(dot(gn, h), 0.0), glassShine);
      }
    }
    hl = clamp(hl * glassGloss, 0.0, 1.0);
    float a = fragOutput0.a;
    a = a + (1.0 - a) * glassRim * edgeOn;
    vec3 c = mix(fragOutput0.rgb, glassRimColor, 0.5 * glassRim * edgeOn);
    fragOutput0 = vec4(mix(c, vec3(1.0), hl), max(a, hl));
  }
""".replace("GLASS_LIGHTS", str(GLASS_LIGHTS)).replace(
    "GLASS_LIST", ", ".join(f"glassLight{i}" for i in range(GLASS_LIGHTS)))


def glass_shade(actor, finish: PolyFinish, rim_color: str, lighting: Lighting) -> None:
    """Draw the actor as glass of this finish; `rim_color` is what a face turns towards when seen edge-on."""
    sp = actor.GetShaderProperty()      # VTK declares the custom uniforms itself
    sp.AddFragmentShaderReplacement("//VTK::Light::Impl", True, _GLASS_IMPL, False)
    u = sp.GetFragmentCustomUniforms()
    u.SetUniformf("glassShine", finish.shine)
    u.SetUniformf("glassGloss", float(finish.gloss))
    u.SetUniformf("glassRim", float(finish.rim))
    u.SetUniform3f("glassRimColor", [float(v) for v in hex_to_rgb(rim_color)])
    set_glass_lights(actor, lighting)
    actor._glass = True


def set_glass_lights(actor, lighting: Lighting) -> None:
    """The lights the glass highlight comes from: direction relative to the camera, and strength."""
    u = actor.GetShaderProperty().GetFragmentCustomUniforms()
    lights = [li for li in lighting.lights if li.intensity > 0 and np.linalg.norm(li.position) > 0]
    for i in range(GLASS_LIGHTS):
        if i < len(lights):
            x, y, z = (float(v) for v in lights[i].position)
            u.SetUniform4f(f"glassLight{i}", [x, y, z, float(lights[i].intensity)])
        else:
            u.SetUniform4f(f"glassLight{i}", [0.0, 0.0, 1.0, 0.0])


def is_glass(actor) -> bool:
    return getattr(actor, "_glass", False)


def _hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(np.clip(rgb, 0, 1) * 255).round().astype(int))


def _finished_polyhedra(pl: pv.Plotter, m: pv.PolyData, el: str, color: str, opacity: float,
                        pf: PolyFinish, ambient: float, lighting: Lighting) -> dict:
    """Polyhedra of a finish other than Flat: "poly<el>", and for glass also "poly<el>_back".

    Glass draws the far faces first and the near ones over them (a polyhedron is convex), so the far faces
    and their highlights show through without depth sorting. The edges are drawn apart (_poly_edges)."""
    out = {}
    kw = dict(color=color, opacity=opacity, ambient=ambient, smooth_shading=False, reset_camera=False,
              render=False)
    rgb = np.asarray(hex_to_rgb(color))
    if not pf.glass:
        out["poly" + el] = pl.add_mesh(m, diffuse=0.85, specular=pf.gloss, specular_power=pf.shine, **kw)
        return out
    rim = _hex(0.55 * rgb + 0.45)          # a face seen edge-on turns pale, as glass does
    for key, cull in (("poly" + el + "_back", "front"), ("poly" + el, "back")):
        a = pl.add_mesh(m, culling=cull, diffuse=0.55, specular=0.0, **kw)
        glass_shade(a, pf, rim, lighting)
        out[key] = a
    return out


def _poly_edges(pl: pv.Plotter, es: EdgeSet, name: str, color: str, opacity: float, surface: dict,
                pencil: bool) -> dict:
    """The edges of one polyhedron group: "poly<name>_edges" for the near ones and "poly<name>_back_edges"
    for the far ones, unless those are hidden. Lines are flat screen lines; tubes are shaded like bonds,
    in their own material. The far edges show as much as the faces in front of them let through."""
    ps = es.style
    mask = back_mask(es.normals, es.mids, es.pair, vtk_camera(pl))
    front, back = es.meshes(mask)
    seen_through = max(1.0 - ps.opacity, MIN_BACK_OPACITY)
    out = {}
    for key, mesh, alpha in (("_edges", front, opacity), ("_back_edges", back, opacity * seen_through)):
        if mesh is None:
            continue
        pattern = ps.edge_pattern if key == "_edges" else es.back_pattern
        if not mesh.n_points:        # pyvista draws no empty mesh: start with all edges, follow() swaps them
            mesh = es.meshes(np.zeros(len(es.edges), bool))[0]
            if key == "_back_edges" and pattern != ps.edge_pattern:
                mesh = es.meshes(np.ones(len(es.edges), bool))[1]
        if ps.edge_shape == "tube":
            a = pl.add_mesh(mesh, color=color, opacity=alpha, reset_camera=False, render=False,
                            **dict(surface, smooth_shading=True))
        elif pattern == "dotted":
            a = pl.add_mesh(mesh, color=color, opacity=alpha, point_size=ps.edge_width * 2.2,
                            render_points_as_spheres=True, lighting=False, reset_camera=False, render=False)
        else:
            a = pl.add_mesh(mesh, color=color, opacity=alpha, line_width=ps.edge_width * (1.2 if pencil else 1.0),
                            lighting=False, reset_camera=False, render=False)
        out["poly" + name + key] = a
    es.front, es.back = out.get("poly" + name + "_edges"), out.get("poly" + name + "_back_edges")
    es.mask = mask if front.n_points and (back is None or back.n_points) else None
    es.follow(vtk_camera(pl))         # sets the true split, and hides an actor that has nothing to draw
    return out


def draw_scene(pl: pv.Plotter, sc: Scene, st: Settings, style: ViewStyle, line_color: str | None = None,
               density: float = DEFAULT_DENSITY, fog: Fog | None = None, lighting: Lighting | None = None,
               material: Material | None = None, reflections: bool = False) -> dict:
    """Add atoms, bonds, partial sites, polyhedra and the cell to the plotter; returns the actors by name.

    `density` is the pencil density, used by the pencil style only. With a `fog` that is on, every actor
    fades into the background with depth. `lighting` gives the ambient when it was changed by hand.
    `material` is the finish of all atoms and bonds (None: the style's), unless an element has its own.
    Elements of different materials are separate actors: "atoms", "atoms1", ... and "bonds", "bonds1", ...
    With `reflections`, metals are drawn with physically based shading, mirroring the plotter's `Reflections`."""
    actors: dict[str, object] = {}
    line = line_color or style.line_color
    pencil = style.shader == "pencil"
    dpi = pl.render_window.GetDPI() / 72
    ambient = (lighting or style.lighting).ambient

    def finish(surface: Material | None) -> dict:
        if reflective(surface, style, reflections):
            return dict(smooth_shading=True, pbr=True, metallic=surface.metallic,
                        roughness=max(surface.roughness, 0.04))
        return style.material(ambient, surface)

    mat = finish(material)
    split = not pencil and (any(s.material for s in st.atom_styles.values())
                            or any(lk.material for lk in st.atom_looks.values())
                            or (material is not None and material.metallic > 0))
    groups = material_groups(sc, st, material) if split else [(material, None, None)]
    meshes = []
    for i, (surface, keep, tint) in enumerate(groups):
        meshes.append(("atoms" + (str(i) if i else ""), atom_mesh(sc, st, style.atom_res, keep), 1.0,
                       finish(surface), surface, tint))
    if st.model != "wireframe":       # bonds group by their own materials: a pair's own, or its atoms'
        bonds = bond_groups(sc, st, material) if not pencil else [(material, None, None)]
        for i, (surface, select, tint) in enumerate(bonds):
            meshes.append(("bonds" + (str(i) if i else ""), bond_mesh(sc, st, style.bond_res, select=select), 1.0,
                           finish(surface), surface, tint))
    meshes += [(f"partial{i}", m, o, mat, material, None)
               for i, (m, o) in enumerate(partial_meshes(sc, st, max(style.atom_res, 12)))]
    for key, mesh, opacity, kw, surface, tint in meshes:
        if mesh is None:
            continue
        actors[key] = pl.add_mesh(mesh, scalars="rgb", rgb=True, opacity=opacity, reset_camera=False,
                                  render=False, **kw)
        if surface is not None and not pencil:
            actors[key].GetProperty().SetSpecularColor(surface.highlight(tint))   # a metal's highlight is tinted
            actors[key]._surface = surface       # set_ambient keeps the material's share of ambient
            if reflective(surface, style, reflections):
                set_reflective(actors[key], surface)
        if pencil:
            pencil_shade(actors[key], style.background[1], dpi, density, lighting or style.lighting)
        if style.outline and style.outline_width > 0 and opacity >= 1:
            shell = wobbly(mesh, style.outline_width) if pencil else hull(mesh, style.outline_width)
            colour = {"color": tuple(style.contour_rgb((0.5, 0.5, 0.5)))}     # one colour, if not per point
            if style.outline_mode != "style" and "rgb" in mesh.point_data and shell.n_points == mesh.n_points:
                # each point of the hull takes the contour colour of the point of the atom or bond it came from
                ink = style.contour_rgb(np.asarray(mesh.point_data["rgb"], float) / 255)
                shell.point_data["rgb"] = (np.clip(ink, 0, 1) * 255).round().astype(np.uint8)
                colour = {"scalars": "rgb", "rgb": True}
            actors[key + "_outline"] = pl.add_mesh(shell, **colour, lighting=False, culling="front",
                                                   reset_camera=False, render=False)
    ellipses = ellipse_mesh(sc, st)
    if ellipses is not None:
        actors["atoms_ellipses"] = pl.add_mesh(ellipses, color=style.outline or "#1a1a1a", line_width=st.ellipse_width,
                                               lighting=False, reset_camera=False, render=False)
        # The rings sit just above the surface. With ambient occlusion on the depth test let the
        # surface poke through them, so they looked chopped; a small depth offset keeps them on top.
        mapper = actors["atoms_ellipses"].GetMapper()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, -4)
    if st.model == "wireframe":     # lines and points get no pencil shader: it needs surface normals
        wire = wire_mesh(sc, st)
        if wire is not None:
            actors["wire"] = pl.add_mesh(wire, scalars="rgb", rgb=True, line_width=st.wire_width,
                                         render_lines_as_tubes=True, ambient=ambient, reset_camera=False,
                                         render=False)
        lone = lone_atoms(sc, st)
        if lone is not None:
            actors["wire_atoms"] = pl.add_mesh(lone, scalars="rgb", rgb=True, point_size=st.wire_width * 2.5,
                                               render_points_as_spheres=True, reset_camera=False, render=False)
    watch = BackEdges.of(pl)
    watch.sets = []
    for g in poly_groups(sc, st):
        ps, name = g.style, g.name
        m = polyhedra_mesh(sc, g.rule, g.centers)
        if m is None:
            continue
        color = g.color
        pf = POLY_FINISHES.get(ps.finish, POLY_FINISHES["Flat"])
        glass = not pencil and pf.glass
        if not pencil and pf.name != "Flat":
            actors.update(_finished_polyhedra(pl, m, name, color, ps.opacity, pf, max(ambient, 0.1),
                                              lighting or style.lighting))
        else:
            actors["poly" + name] = pl.add_mesh(m, color=color, opacity=ps.opacity, ambient=max(ambient, 0.1),
                                                smooth_shading=False, reset_camera=False, render=False)
            if pencil:
                # Hatched faces, each at its own density as it turns from the light. The edges are drawn
                # apart, as pencil lines: VTK's built-in edges would be hatched over by the same shader.
                pencil_shade(actors["poly" + name], style.background[1], dpi, density, lighting or style.lighting)
        if not ps.edges:
            continue
        es = poly_edge_set(sc, g.rule, g.centers, ps)
        if es is None:
            continue
        ecolor = edge_color(ps, color)
        opacity = min(0.4 + ps.opacity, 0.95) if glass else (0.85 if pencil else 1.0)
        surface = edge_surface(st, g.element, ps, material)
        edges = _poly_edges(pl, es, name, ecolor, opacity, finish(surface), pencil)
        for key, a in edges.items():
            if ps.edge_shape == "tube" and not pencil and surface is not None:
                a.GetProperty().SetSpecularColor(surface.highlight(ecolor))
                if reflective(surface, style, reflections):
                    set_reflective(a, surface)
            if pencil and ps.edge_shape == "tube":
                pencil_shade(a, style.background[1], dpi, density, lighting or style.lighting)
        actors.update(edges)
        watch.sets.append(es)
    if st.show_cell:
        cs = st.cell_style
        color = cs.color or line
        if cs.solid:
            cell_mat = cs.material or material      # its own material, or all atoms' one
            kw = dict(finish(cell_mat), smooth_shading=cs.shape == "cylinder")
            actors["cell"] = pl.add_mesh(solid_cell_mesh(sc, cs.shape, cs.radius, max(style.bond_res, 12)),
                                         color=color, reset_camera=False, render=False, **kw)
            if cell_mat is not None and not pencil:
                actors["cell"].GetProperty().SetSpecularColor(cell_mat.highlight(color))
                actors["cell"]._surface = cell_mat
                if reflective(cell_mat, style, reflections):
                    set_reflective(actors["cell"], cell_mat)
        else:
            cell = cell_mesh(sc) if cs.shape == "line" else dashed_cell_mesh(sc)
            width = cs.width or style.line_width
            if style.glow:
                for k, (w, o) in enumerate(((7.0, 0.07), (3.5, 0.18))):
                    actors[f"cell_glow{k}"] = pl.add_mesh(cell, color=color, opacity=o, line_width=width * w,
                                                          lighting=False, reset_camera=False, render=False)
            actors["cell"] = pl.add_mesh(cell, color=color, opacity=style.line_opacity, line_width=width,
                                         lighting=False, reset_camera=False, render=False)
    update_axes(pl, sc.structure.lattice, st.show_axes, st.axes_style)
    entries = legend_entries(sc, st) if st.show_legend else []
    update_legend(pl, entries, st.show_legend, st.legend_style,
                  legend_finishes(st, style, entries, ambient, material, reflections), style, density,
                  lighting or style.lighting)
    if fog is not None:
        fog.forget()
        if fog.on:
            fog.fit(np.vstack([sc.atoms.cart, cell_corners(sc)]) if st.show_cell else sc.atoms.cart)
            for a in actors.values():
                fog.shade(a)
    return actors
