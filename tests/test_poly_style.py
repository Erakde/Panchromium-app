# SPDX-License-Identifier: MIT
"""Polyhedron customisation: edges, back edges, centre and corner atoms, hidden bonds, face merging, own looks."""
import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from scipy.spatial import ConvexHull

from panchromium.core.bonds import _polygon_faces
from panchromium.core.structure import load_cif
from panchromium.export.blender import BlenderLook, export_bpy_script, export_gltf
from panchromium.view import polyedges, render
from panchromium.view.model import (DEFAULT_EDGE_COLOR, PolyStyle, atom_drawn, atom_scales, build_scene,
                                    default_settings, edge_surface,
                                    poly_atom_scales, poly_groups)
from panchromium.view.pick import pick
from panchromium.view.retired_styles import RETIRED_STYLES, STUDIO
from panchromium.view.styles import MATERIALS, STYLES

HERE = Path(__file__).parent
ALL_STYLES = {**STYLES, **RETIRED_STYLES}   # the tests still draw with retired styles


def _rutile(**style):
    s = load_cif(str(HERE / "rutile.cif"))
    st = default_settings(s)
    st.grid = (2, 2, 2)
    st.poly_styles["Ti"] = PolyStyle(**style)
    return s, st, build_scene(s, st)


def _draw(sc, st, style="Studio", size=(160, 120)):
    pl = pv.Plotter(off_screen=True, window_size=size)
    return pl, render.draw_scene(pl, sc, st, ALL_STYLES[style])


def _script_data(path):
    text = Path(path).read_text(encoding="utf-8")
    ast.parse(text)
    return json.loads(text.split('r"""', 1)[1].split('"""', 1)[0])


def _cube(jiggle=0.0):
    v = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    v[7] += jiggle            # one corner pushed out along the diagonal: three faces bend a little
    return v, ConvexHull(v)


# ---------- faces ----------
def test_a_cube_has_six_square_faces_in_order():
    v, hull = _cube()
    faces = _polygon_faces(v, hull)
    assert sorted(len(f) for f in faces) == [4] * 6
    for f in faces:                           # counter-clockwise seen from outside
        n = np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]])
        assert n @ (v[f].mean(0) - v.mean(0)) > 0


def test_face_tolerance_merges_a_distorted_cube_back_to_six_faces():
    v, hull = _cube(0.08)
    assert len(_polygon_faces(v, hull, 0.0)) == 9          # three bent faces fall into triangles
    merged = _polygon_faces(v, hull, 10.0)
    assert sorted(len(f) for f in merged) == [4] * 6
    assert len(_polygon_faces(v, hull, 30.0)) == 6         # the cube's own corners (90 degrees) never merge


def test_face_tolerance_reaches_the_scene(monkeypatch):
    from panchromium.view import model
    seen = []
    real = model.build_polyhedra
    monkeypatch.setattr(model, "build_polyhedra", lambda *a, **k: seen.append(k) or real(*a, **k))
    s, st, sc = _rutile(face_tolerance=12.0)
    key = sc.atom_key(sc.polyhedra["Ti"].centers[0])
    st.poly_looks[key] = replace(st.poly_styles["Ti"], face_tolerance=20.0)
    build_scene(s, st)
    assert seen[-1]["tolerance"] == 12.0 and list(seen[-1]["tolerances"].values()) == [20.0]


# ---------- atoms and bonds ----------
def test_corner_atoms_shrink_or_hide_and_the_centre_can_hide():
    s, st, sc = _rutile(corner_scale=0.5)
    p = sc.polyhedra["Ti"]
    corners = np.unique(p.point_atom)
    assert np.all(poly_atom_scales(sc, st)[corners] == 0.5)
    assert np.all(poly_atom_scales(sc, st)[p.centers] == 1.0)
    assert np.allclose(atom_scales(sc, st)[corners], 0.5)
    st.poly_styles["Ti"] = replace(st.poly_styles["Ti"], corner_scale=0.0, show_center=False)
    drawn = atom_drawn(sc, st)
    assert not drawn[corners].any() and not drawn[p.centers].any()
    mesh = render.atom_mesh(sc, st)
    assert mesh is None or mesh.n_points < render.atom_mesh(sc, replace(st, poly_styles={})).n_points
    # hidden atoms can't be clicked: a ray through a hidden centre finds no atom
    c = sc.atoms.cart[p.centers[0]]
    hit = pick(sc, replace(st, poly_styles={"Ti": replace(st.poly_styles["Ti"], opacity=0.3)}), c + [0, 0, 50], [0, 0, -1])
    assert hit is None or hit.kind != "atoms" or hit.key != sc.atom_key(p.centers[0])


def test_hiding_centre_bonds_keeps_the_others():
    s, st, sc = _rutile()
    before = len(sc.pairs)
    st.poly_styles["Ti"].hide_bonds = True
    sc2 = build_scene(s, st)
    p = sc2.polyhedra["Ti"]
    centres = set(p.centers)
    for i, j in sc2.pairs.tolist():
        for c, other in ((i, j), (j, i)):
            if c in centres:
                n = p.centers.index(c)
                assert other not in p.point_atom[p.point_center == n].tolist()
    assert len(sc2.pairs) < before and len(sc2.polyhedra["Ti"].centers) == len(sc.polyhedra["Ti"].centers)


# ---------- edges ----------
def test_edges_of_a_cube():
    v, hull = _cube()
    faces = _polygon_faces(v, hull)
    edges, pair = polyedges.edge_list(faces)
    assert len(edges) == 12 and np.all(pair[:, 0] != pair[:, 1])
    segs, dots = polyedges.pieces(v, edges, "solid")
    assert len(segs) == 12 and not len(dots)
    segs, _ = polyedges.pieces(v, edges, "dashed")
    assert len(segs) > 12
    _, dots = polyedges.pieces(v, edges, "dotted")
    assert len(dots) >= 8 + 12


def test_back_edges_are_the_ones_behind():
    v, hull = _cube()
    faces = _polygon_faces(v, hull)
    edges, pair = polyedges.edge_list(faces)
    normals, mids = polyedges.face_frames(v, faces)
    for parallel in (True, False):
        cam = {"position": (3.0, 4.0, 10.0), "focal": (0.5, 0.5, 0.5), "parallel": parallel}
        back = polyedges.back_mask(normals, mids, pair, cam)
        # Seen from above one corner, the three edges at the far corner (the origin) are behind.
        assert back.sum() == 3 and np.all((edges[back] == 0).any(axis=1))
    # Looking straight down, the bottom edges are outline edges, not back edges.
    straight = {"position": (0.5, 0.5, 10.0), "focal": (0.5, 0.5, 0.5), "parallel": True}
    assert not polyedges.back_mask(normals, mids, pair, straight).any()
    assert not polyedges.back_mask(normals, mids, pair, None).any()


@pytest.mark.parametrize("shape,pattern", [("line", "solid"), ("line", "dashed"), ("line", "dotted"),
                                           ("tube", "solid"), ("tube", "dashed"), ("tube", "dotted")])
def test_every_edge_kind_draws(shape, pattern):
    s, st, sc = _rutile(edge_shape=shape, edge_pattern=pattern, edge_tint="own", edge_color="#ff0000")
    pl, actors = _draw(sc, st)
    a = actors["polyTi_edges"]
    assert a.GetProperty().GetColor() == pytest.approx((1.0, 0.0, 0.0))
    assert a.GetMapper().GetInput().GetNumberOfPoints() > 0
    pl.screenshot(return_img=True)
    pl.close()


def test_edges_off_draw_nothing_and_faces_have_no_built_in_edges():
    s, st, sc = _rutile(edges=False)
    pl, actors = _draw(sc, st)
    assert "polyTi_edges" not in actors and not actors["polyTi"].GetProperty().GetEdgeVisibility()
    pl.close()


def test_back_edges_follow_the_camera():
    s, st, sc = _rutile(opacity=0.3, back_edges="dashed")
    pl, actors = _draw(sc, st, size=(200, 160))
    pl.view_vector((1, 0, 0))
    pl.screenshot(return_img=True)
    front, back = actors["polyTi_edges"], actors["polyTi_back_edges"]
    n_front = front.GetMapper().GetInput().GetNumberOfPoints()
    assert n_front > 0 and back.GetMapper().GetInput().GetNumberOfPoints() > 0
    st2 = replace(st, poly_styles={"Ti": replace(st.poly_styles["Ti"], back_edges="hidden")})
    pl2, actors2 = _draw(sc, st2)
    assert "polyTi_back_edges" not in actors2
    pl.close()
    pl2.close()


def test_tube_edges_take_their_material():
    s, st, sc = _rutile(edge_shape="tube", edge_material=MATERIALS["Chrome"])
    pl, actors = _draw(sc, st)
    assert actors["polyTi_edges"].GetProperty().GetSpecular() > 0
    pl.close()


# ---------- own looks ----------
def test_a_polyhedron_of_its_own_look_is_drawn_apart():
    s, st, sc = _rutile()
    p = sc.polyhedra["Ti"]
    key = sc.atom_key(p.centers[0])
    st.poly_looks[key] = replace(st.poly_styles["Ti"], color="#00ff00", show_center=False, hide_bonds=True).own_look()
    sc = build_scene(s, st)
    groups = poly_groups(sc, st)
    assert [g.name for g in groups] == ["Ti", "Ti.1"] and len(groups[1].centers) == 1
    c = sc.polyhedra["Ti"].centers[groups[1].centers[0]]
    assert sc.atom_key(c) == key and not atom_drawn(sc, st)[c]
    assert not any(c in pair for pair in sc.pairs.tolist()
                   if (pair[1] if pair[0] == c else pair[0]) in sc.polyhedra["Ti"].point_atom.tolist())
    pl, actors = _draw(sc, st)
    assert "polyTi.1" in actors and actors["polyTi.1"].GetProperty().GetColor() == pytest.approx((0, 1, 0))
    pl.close()


# ---------- exports ----------
def test_blender_script_gets_edges_and_own_looks(tmp_path):
    s, st, sc = _rutile(edge_shape="tube", edge_pattern="dashed", corner_scale=0.5, back_edges="dashed",
                        edge_material=MATERIALS["Chrome"])
    key = sc.atom_key(sc.polyhedra["Ti"].centers[0])
    st.poly_looks[key] = replace(st.poly_styles["Ti"], edge_pattern="dotted", back_edges="same").own_look()
    sc = build_scene(s, st)
    cam = {"position": [30.0, 2.0, 3.0], "focal": [2.0, 2.0, 3.0], "up": [0, 0, 1], "parallel": False, "scale": 5,
           "angle": 30, "clip": [1, 100], "size": [320, 240]}
    look = BlenderLook.from_style(STUDIO, camera=cam)
    export_bpy_script(sc, st, tmp_path / "s.py", look)
    d = _script_data(tmp_path / "s.py")
    ti, own = d["polyhedra"]["Ti"], d["polyhedra"]["Ti.1"]
    assert ti["edges"]["segments"] and ti["edges"]["surface"]["metallic"] == 1.0
    assert ti["back_edges"]["segments"]
    assert own["edges"]["dots"]["verts"] and own["back_edges"] is None
    assert any(k.startswith("O.") for k in d["atoms"])           # the shrunk corner oxygens are a group of their own
    small = [v["radius"] for k, v in d["atoms"].items() if k.startswith("O.")]
    assert all(r < d["atoms"]["O"]["radius"] for r in small) if "O" in d["atoms"] else small


def test_blender_lines_become_thin_bars_and_glass_keeps_its_shade(tmp_path):
    s, st, sc = _rutile(finish="Tinted glass", edge_shape="line", edge_width=3.0)
    export_bpy_script(sc, st, tmp_path / "s.py")
    e = _script_data(tmp_path / "s.py")["polyhedra"]["Ti"]["edges"]
    assert e["radius"] == pytest.approx(3.0 * polyedges.LINE_TO_RADIUS) and e["surface"] is None


def test_gltf_gets_dashed_edges(tmp_path):
    s, st, sc = _rutile(edge_pattern="dashed", corner_scale=0.0)
    export_gltf(sc, st, tmp_path / "x.gltf")
    assert (tmp_path / "x.gltf").stat().st_size > 0


def test_far_edges_fade_behind_more_opaque_faces():
    seen = {}
    for opacity in (0.2, 0.8):
        s, st, sc = _rutile(opacity=opacity)            # far edges drawn like the others
        pl, actors = _draw(sc, st)
        assert "polyTi_back_edges" in actors
        seen[opacity] = actors["polyTi_back_edges"].GetProperty().GetOpacity()
        assert actors["polyTi_edges"].GetProperty().GetOpacity() == pytest.approx(1.0)
        pl.close()
    assert seen[0.2] == pytest.approx(0.8) and seen[0.8] == pytest.approx(0.2)


def test_tube_edges_meet_in_round_joints():
    v, hull = _cube()
    edges, _ = polyedges.edge_list(_polygon_faces(v, hull))
    solid = polyedges.edge_mesh(v, edges, "tube", "solid", 0.05)
    bars_only = polyedges.pieces(v, edges, "solid")[0]
    assert solid.n_points > len(bars_only) * 2 * 10            # tubes plus a ball on each of the 8 corners
    centres, r = polyedges.corner_balls(v, edges, "solid", 0.05)
    assert len(centres) == 8 and r == 0.05
    lines = polyedges.edge_mesh(v, edges, "line", "solid", 0.05)
    assert lines.n_lines == 12 and lines.n_cells == 12          # lines get no balls


def test_blender_bars_get_round_joints(tmp_path):
    s, st, sc = _rutile(corner_scale=0.0)
    export_bpy_script(sc, st, tmp_path / "s.py")
    e = _script_data(tmp_path / "s.py")["polyhedra"]["Ti"]["edges"]
    assert e["segments"] and e["dots"]["verts"] and e["dots"]["faces"]


def test_polyhedron_follows_its_centre_atoms_own_colour(tmp_path):
    from panchromium.view.model import AtomLook, center_poly_color
    s, st, sc = _rutile()
    c = sc.polyhedra["Ti"].centers[0]
    st.atom_looks[sc.atom_key(c)] = AtomLook(color="#00ffff")       # this Ti atom is cyan, the element grey
    groups = poly_groups(sc, st)
    assert [g.name for g in groups] == ["Ti", "Ti.1"] and groups[1].color == "#00ffff"
    assert groups[0].color == st.atom_styles["Ti"].color and groups[1].centers == [0]
    assert center_poly_color(sc, st, "Ti", c, st.poly_styles["Ti"]) == "#00ffff"
    pl, actors = _draw(sc, st)
    assert actors["polyTi.1"].GetProperty().GetColor() == pytest.approx((0, 1, 1))
    pl.close()
    export_bpy_script(sc, st, tmp_path / "s.py")
    assert _script_data(tmp_path / "s.py")["polyhedra"]["Ti.1"]["rgb"] == [0.0, 1.0, 1.0]
    st.poly_styles["Ti"].color = "#ff0000"                            # a colour chosen for the polyhedra wins
    assert [g.color for g in poly_groups(sc, st)] == ["#ff0000"]


# ---------- defaults: grey tube edges in the centre atom's material ----------
def test_new_polyhedra_get_grey_tube_edges():
    ps = PolyStyle()
    assert (ps.edge_shape, ps.edge_pattern, ps.edge_radius, ps.edge_tint) == ("tube", "solid", 0.05, "default")
    assert polyedges.edge_color(ps, "#ff0000") == DEFAULT_EDGE_COLOR == "#cccccc"
    assert polyedges.edge_color(replace(ps, edge_tint="polyhedron"), "#ff0000") == "#ff0000"
    assert polyedges.edge_color(replace(ps, edge_tint="own", edge_color="#123456"), "#ff0000") == "#123456"


def test_tube_edges_take_the_centre_atoms_material_but_never_its_lamp(tmp_path):
    s, st, sc = _rutile()
    assert edge_surface(st, "Ti", st.poly_styles["Ti"], None) is None             # the style's finish, like Ti
    st.atom_styles["Ti"].material = MATERIALS["Chrome"]
    assert edge_surface(st, "Ti", st.poly_styles["Ti"], None) == MATERIALS["Chrome"]
    own = replace(MATERIALS["Plastic"], name="Custom", roughness=0.9)
    assert edge_surface(st, "Ti", replace(st.poly_styles["Ti"], edge_material=own), None) == own
    st.atom_styles["Ti"].material = MATERIALS["Lamp"]
    assert edge_surface(st, "Ti", st.poly_styles["Ti"], None).lamp == 0.0
    st.atom_styles["Ti"].material = MATERIALS["Chrome"]
    export_bpy_script(sc, st, tmp_path / "s.py")
    e = _script_data(tmp_path / "s.py")["polyhedra"]["Ti"]["edges"]
    assert e["surface"]["metallic"] == MATERIALS["Chrome"].metallic and e["radius"] == 0.05
    _draw(sc, st)                                                                    # the view draws them too
