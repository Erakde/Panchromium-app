# SPDX-License-Identifier: MIT
"""Polyhedra rules: a centre element with chosen corner elements, several rules per element, one polyhedron
per centre atom, and the neighbourhoods the builder lists."""
from pathlib import Path

import pyvista as pv

from panchromium.core.structure import load_cif
from panchromium.export.blender import export_bpy_script
from panchromium.view import render
from panchromium.view.model import (PolyStyle, all_environments, build_scene, default_settings, environments, poly_color, poly_groups,
                                    rule_element, rule_key, rule_label)
from panchromium.view.project import decode, encode
from panchromium.view.styles import STYLES

HERE = Path(__file__).parent


def _load(name: str, grid=(2, 2, 2)):
    s = load_cif(str(HERE / name))
    st = default_settings(s)
    st.grid = grid
    for r in st.bond_rules:          # Cu-Bi (3.12 A) starts off as a cation pair; these tests need its bonds
        if {r.a, r.b} == {"Bi", "Cu"}:
            r.enabled = True
    return s, st


def _rule(st, el, corners=None, **look):
    key = rule_key(el, corners)
    st.poly_styles[key] = PolyStyle(ligands=corners, center=el, **look)
    return key


def _centres(sc, rule):
    p = sc.polyhedra.get(rule)
    return {sc.atom_key(c) for c in p.centers} if p is not None else set()


def test_rule_keys_and_labels():
    s, st = _load("rutile.cif")
    assert rule_key("Cu", None) == "Cu"
    assert rule_key("Cu", {"O", "I"}) == "Cu-I_O"
    key = _rule(st, "Ti", {"O"})
    assert key == "Ti-O" and rule_element(st, key) == "Ti"
    assert rule_label(st, key) == "Ti – O"
    st.poly_styles["Ti"] = PolyStyle()              # an older picture: the key is the element
    assert rule_element(st, "Ti") == "Ti" and rule_label(st, "Ti") == "Ti – all neighbours"
    assert poly_color(st, key) == st.atom_styles["Ti"].color


def test_one_polyhedron_per_centre_the_more_specific_rule_wins_a_tie():
    s, st = _load("rutile.cif")
    every = _rule(st, "Ti")
    only_o = _rule(st, "Ti", {"O"})
    sc = build_scene(s, st)
    assert not _centres(sc, every)                  # same corners: the rule naming its corners wins
    alone = default_settings(s)
    alone.grid = st.grid
    alone.poly_styles["Ti"] = PolyStyle()
    assert _centres(sc, only_o) == _centres(build_scene(s, alone), "Ti")


def test_more_corners_win():
    s, st = _load("Bi12Rh3Cu2I5.cif", (1, 1, 1))     # each Cu has 3 I and 2 Bi neighbours
    only_i = _rule(st, "Cu", {"I"})
    both = _rule(st, "Cu", {"I", "Bi"})
    sc = build_scene(s, st)
    assert not _centres(sc, only_i)
    assert _centres(sc, both)
    p = sc.polyhedra[both]
    assert {str(sc.atoms.symbols[i]) for i in p.point_atom} == {"Bi", "I"}


def test_corner_elements_choose_the_vertices():
    s, st = _load("Bi12Rh3Cu2I5.cif", (1, 1, 1))
    _rule(st, "Rh", {"Bi"})                          # RhBi8
    sc = build_scene(s, st)
    p = sc.polyhedra["Rh-Bi"]
    assert p.centers and len(p.point_atom) == 8 * len(p.centers)


def test_switched_off_rules():
    s, st = _load("rutile.cif")
    only_o = _rule(st, "Ti", {"O"})
    st.poly_styles[only_o].whole_element = False
    assert not _centres(build_scene(s, st), only_o)
    every = _rule(st, "Ti")                          # an all-neighbours rule off still draws the Ctrl+P atoms
    st.poly_styles[every].whole_element = False
    sc = build_scene(s, st)
    titanium = {sc.atom_key(i) for i in range(len(sc.atoms.cart)) if sc.atoms.symbols[i] == "Ti"}
    one = next(iter(titanium))
    st.poly_centers = frozenset({one})
    assert _centres(build_scene(s, st), every) == {one}


def test_environments():
    s, st = _load("rutile.cif")
    assert environments(s, st, "Ti") == [({"O": 6}, 2)]
    assert environments(s, st, "O") == [({"Ti": 3}, 4)]
    s, st = _load("Bi12Rh3Cu2I5.cif")
    assert environments(s, st, "Cu") == [({"Bi": 2, "I": 3}, 8)]


def test_all_environments_match_one_element_at_a_time():
    for name in ("rutile.cif", "Bi12Rh3Cu2I5.cif", "a-Na2[Y(BO3)(OH)2].cif"):
        s, st = _load(name)
        every = all_environments(s, st)
        assert set(every) == set(map(str, s.elements))
        for el in s.elements:
            assert environments(s, st, el) == every[el]


def test_rules_draw_and_export(tmp_path):
    s, st = _load("rutile.cif")
    _rule(st, "Ti", {"O"}, color="#ff0000")
    sc = build_scene(s, st)
    groups = poly_groups(sc, st)
    assert [(g.name, g.element, g.rule, g.color) for g in groups] == [("Ti-O", "Ti", "Ti-O", "#ff0000")]
    pl = pv.Plotter(off_screen=True, window_size=(120, 90))
    actors = render.draw_scene(pl, sc, st, STYLES["Shaded"])
    assert "polyTi-O" in actors
    pl.close()
    out = tmp_path / "scene.py"
    export_bpy_script(sc, st, out)
    assert "Ti-O" in out.read_text(encoding="utf-8")


def test_rules_survive_saving():
    s, st = _load("rutile.cif")
    _rule(st, "Ti", {"O"}, finish="Satin")
    back = decode(encode(st))
    ps = back.poly_styles["Ti-O"]
    assert ps.ligands == {"O"} and ps.center == "Ti" and ps.finish == "Satin"
