# SPDX-License-Identifier: MIT
"""Hand edits to the picture: deleting, keeping edits across rebuilds, undo, and picking with a ray."""
import ast
import json
from pathlib import Path

import numpy as np

from panchromium.core.structure import load_cif
from panchromium.export.blender import export_bpy_script, export_gltf
from panchromium.view import render
from panchromium.view.model import (EditHistory, ItemSet, PolyStyle, build_scene, default_settings, restore_bonds,
                                    single_item)
from panchromium.view.pick import atoms_in_box, pick

HERE = Path(__file__).parent
Z = np.array([0.0, 0.0, -1.0])


def _setup(cif="NaCl.cif"):
    s = load_cif(str(HERE / cif))
    return s, default_settings(s)


def _delete(st, **items):
    st.edits = st.edits | ItemSet(**{k: frozenset(v) for k, v in items.items()})


def test_no_edits_changes_nothing():
    s, st = _setup()
    sc = build_scene(s, st)
    st.edits = ItemSet()
    again = build_scene(s, st)
    assert np.array_equal(sc.pairs, again.pairs) and np.array_equal(sc.atoms.cart, again.atoms.cart)


def test_deleting_one_bond_removes_only_that_bond():
    s, st = _setup()
    sc = build_scene(s, st)
    key = sc.bond_key(0)
    _delete(st, bonds=[key])
    after = build_scene(s, st)
    assert len(after.pairs) == len(sc.pairs) - 1
    assert key not in after.all_items().bonds


def test_deleted_bond_stays_gone_when_the_table_or_grid_changes():
    s, st = _setup()
    key = build_scene(s, st).bond_key(0)
    _delete(st, bonds=[key])
    rule = next(r for r in st.bond_rules if r.a != r.b)
    rule.max_len += 0.2                                # live table edit
    assert key not in build_scene(s, st).all_items().bonds
    st.grid = (2, 2, 2)
    grown = build_scene(s, st)
    assert len(grown.pairs) > 0 and key not in grown.all_items().bonds


def test_deleting_bonds_never_removes_atoms():
    s, st = _setup()
    sc = build_scene(s, st)
    _delete(st, bonds=sc.all_items().bonds)
    assert np.array_equal(build_scene(s, st).atoms.cart, sc.atoms.cart)


def test_delete_all_bonds_then_connect_brings_them_back():
    s, st = _setup()
    sc = build_scene(s, st)
    _delete(st, bonds=sc.all_items().bonds)
    assert len(build_scene(s, st).pairs) == 0
    st.edits = restore_bonds(st.edits)
    assert len(build_scene(s, st).pairs) == len(sc.pairs)


def test_connect_on_selected_atoms_restores_only_their_bonds():
    s, st = _setup()
    sc = build_scene(s, st)
    _delete(st, bonds=sc.all_items().bonds)
    atom = sc.atom_key(int(sc.pairs[0, 0]))
    st.edits = restore_bonds(st.edits, frozenset([atom]))
    back = build_scene(s, st).all_items().bonds
    assert back and all(atom in b for b in back)


def test_deleting_one_bond_leaves_the_others():
    s, st = _setup()
    sc = build_scene(s, st)
    _delete(st, bonds=[sc.bond_key(0)])
    assert len(build_scene(s, st).pairs) == len(sc.pairs) - 1


def test_deleting_an_atom_takes_its_bonds_and_survives_a_grid_change():
    s, st = _setup()
    sc = build_scene(s, st)
    i = int(sc.pairs[0, 0])
    key = sc.atom_key(i)
    touching = int((sc.pairs == i).any(axis=1).sum())
    _delete(st, atoms=[key])
    after = build_scene(s, st)
    assert key not in after.all_items().atoms
    assert len(after.pairs) == len(sc.pairs) - touching
    st.grid = (2, 1, 1)
    assert key not in build_scene(s, st).all_items().atoms


def test_deleting_a_polyhedron_keeps_its_atoms_and_the_others():
    s, st = _setup()
    st.poly_styles["Na"] = PolyStyle()
    sc = build_scene(s, st)
    p = sc.polyhedra["Na"]
    centre = sc.atom_key(p.centers[0])
    _delete(st, polyhedra=[centre])
    after = build_scene(s, st)
    q = after.polyhedra["Na"]
    assert len(q.centers) == len(p.centers) - 1
    assert len(q.faces) == len(p.faces) - 8
    assert centre in after.all_items().atoms
    assert centre not in {after.atom_key(c) for c in q.centers}


def test_polyhedra_survive_deleting_all_bonds_and_index_the_scene_atoms():
    s, st = _setup()
    st.poly_styles["Na"] = PolyStyle()
    sc = build_scene(s, st)
    _delete(st, bonds=sc.all_items().bonds)
    after = build_scene(s, st)
    p = after.polyhedra["Na"]
    assert len(after.pairs) == 0 and len(p.centers) == len(sc.polyhedra["Na"].centers)
    assert all(after.atoms.symbols[c] == "Na" for c in p.centers)
    assert p.ligands.max() < len(after.atoms.cart)
    assert all(after.atoms.symbols[i] == "Cl" for i in p.ligands)


def test_deleted_ligand_atom_changes_its_polyhedra():
    s, st = _setup()
    st.poly_styles["Na"] = PolyStyle()
    sc = build_scene(s, st)
    p = sc.polyhedra["Na"]
    ligand = int(p.ligands[0])
    _delete(st, atoms=[sc.atom_key(ligand)])
    after = build_scene(s, st)
    assert sc.atom_key(ligand) not in after.all_items().atoms
    assert len(after.polyhedra["Na"].faces) != len(p.faces)


def test_exports_include_edits(tmp_path):
    s, st = _setup()
    sc = build_scene(s, st)
    _delete(st, bonds=[sc.bond_key(0)])
    after = build_scene(s, st)
    p = tmp_path / "x.py"
    export_bpy_script(after, st, p)
    data = json.loads(p.read_text(encoding="utf-8").split('r"""', 1)[1].split('"""', 1)[0])
    assert len(data["bonds"]) == 2 * len(after.pairs)      # one cylinder per half of a two-tone bond


def test_an_empty_picture_draws_and_exports(tmp_path):
    s, st = _setup()
    st.poly_styles["Na"] = PolyStyle()
    _delete(st, atoms=build_scene(s, st).all_items().atoms)
    sc = build_scene(s, st)
    assert len(sc.atoms.cart) == 0 and len(sc.pairs) == 0
    assert render.atom_mesh(sc, st) is None and render.bond_mesh(sc, st) is None
    assert render.polyhedra_mesh(sc, "Na") is None and render.partial_meshes(sc, st) == []
    p = tmp_path / "x.py"
    export_bpy_script(sc, st, p)
    ast.parse(p.read_text(encoding="utf-8"))
    export_gltf(sc, st, tmp_path / "x.gltf")


def test_edits_on_a_mixed_site_and_with_major_only():
    s, st = _setup("occupancy_mixed.cif")
    sc = build_scene(s, st)
    assert sc.all_items().bonds
    _delete(st, bonds=[sc.bond_key(0)])
    assert len(build_scene(s, st).pairs) == len(sc.pairs) - 1
    s, st = _setup("occupancy_split.cif")
    st.major_only = True
    sc = build_scene(s, st)
    i = int(sc.pairs[0, 0])
    key = sc.atom_key(i)
    _delete(st, atoms=[key])
    st.major_only = False
    assert key not in build_scene(s, st).all_items().atoms


def test_history_undoes_and_redoes():
    a, b, c = ItemSet(), single_item("atoms", (1, 1, 1)), single_item("bonds", ((0, 0, 0), (1, 1, 1)))
    h = EditHistory()
    assert not h.can_undo and not h.can_redo
    h.record(a)
    h.record(b)
    assert h.undo(c) == b and h.undo(b) == a
    assert not h.can_undo and h.can_redo
    assert h.redo(a) == b
    h.record(b)
    assert not h.can_redo


def test_item_sets_combine():
    a, b = single_item("atoms", (1, 2, 3)), single_item("polyhedra", (1, 2, 3))
    assert not ItemSet() and a
    assert (a | b).atoms == a.atoms and (a | b).polyhedra == b.polyhedra
    assert not (a ^ a) and (a ^ b) == (a | b) and not (a & b) and (a | b) - a == b


def test_pick_atom_along_a_ray():
    s, st = _setup()
    sc = build_scene(s, st)
    i = int(np.argmax(sc.atoms.cart[:, 2]))                 # nearest the viewer looking down -z
    hit = pick(sc, st, sc.atoms.cart[i] + [0, 0, 50.0], Z)
    assert hit.kind == "atoms" and hit.key == sc.atom_key(i)


def test_pick_ignores_what_is_behind_the_ray():
    s, st = _setup()
    sc = build_scene(s, st)
    i = int(np.argmin(sc.atoms.cart[:, 2]))
    assert pick(sc, st, sc.atoms.cart[i] - [0, 0, 5.0], Z) is None


def test_pick_nearest_of_two_atoms_in_line_and_miss():
    s, st = _setup()
    sc = build_scene(s, st)
    far = np.array([1000.0, 1000.0, 50.0])
    assert pick(sc, st, far, Z) is None
    xy = sc.atoms.cart[0, :2]
    same = [i for i in range(len(sc.atoms.cart)) if np.allclose(sc.atoms.cart[i, :2], xy)]
    assert len(same) > 1
    top = max(same, key=lambda i: sc.atoms.cart[i, 2])
    hit = pick(sc, st, [*xy, 50.0], Z)
    assert hit.key == sc.atom_key(top)


def test_pick_skips_hidden_atoms():
    s, st = _setup()
    sc = build_scene(s, st)
    for sty in st.atom_styles.values():
        sty.visible = False
    assert pick(sc, st, sc.atoms.cart[0] + [0, 0, 50.0], Z) is None


def test_pick_bond_at_its_midpoint():
    s, st = _setup()
    sc = build_scene(s, st)
    for b in range(len(sc.pairs)):
        i, j = sc.pairs[b]
        mid = (sc.atoms.cart[i] + sc.atoms.cart[j]) / 2
        u = sc.atoms.cart[j] - sc.atoms.cart[i]
        if abs(u[2]) < 1e-6:                                 # lies flat, so the ray meets it side on
            hit = pick(sc, st, mid + [0, 0, 0.5], Z)         # start just above, under any other atom
            assert hit.kind == "bonds" and hit.key == sc.bond_key(b)
            return
    raise AssertionError("no flat bond")


def test_pick_polyhedron_and_prefer_atoms_inside():
    s, st = _setup()
    st.poly_styles["Na"] = PolyStyle()
    sc = build_scene(s, st)
    st.edits = ItemSet(bonds=sc.all_items().bonds)
    sc = build_scene(s, st)
    p = sc.polyhedra["Na"]
    c = sc.atoms.cart[p.centers[0]]
    for sty in st.atom_styles.values():
        sty.radius = 0.05
    hit = pick(sc, st, c + [0.3, 0.2, 0.0], Z)               # inside the outline, off the atoms
    assert hit is not None and hit.kind == "polyhedra"
    assert pick(sc, st, c + [0, 0, 0.4], Z).kind == "atoms"  # see-through: the atom inside wins


def test_opaque_polyhedron_hides_what_is_inside():
    s, st = _setup()
    st.poly_styles["Na"] = PolyStyle(opacity=1.0)
    sc = build_scene(s, st)
    st.edits = ItemSet(bonds=sc.all_items().bonds)
    sc = build_scene(s, st)
    p = sc.polyhedra["Na"]
    i = max(p.centers, key=lambda k: sc.atoms.cart[k, 2])
    hit = pick(sc, st, sc.atoms.cart[i] + [0.5, 0.2, 20.0], Z)   # misses the top ligand, meets the centre atom
    assert hit.kind == "polyhedra"


def test_selection_mesh_covers_each_kind():
    s, st = _setup()
    st.poly_styles["Na"] = PolyStyle()
    sc = build_scene(s, st)
    assert render.selection_mesh(sc, st, ItemSet()) is None
    assert render.selection_mesh(sc, st, single_item("atoms", sc.atom_key(0))).n_points > 0
    assert render.selection_mesh(sc, st, single_item("bonds", sc.bond_key(0))).n_points > 0
    c = sc.atom_key(sc.polyhedra["Na"].centers[0])
    assert render.selection_mesh(sc, st, single_item("polyhedra", c)).n_cells == 8
    assert render.selection_mesh(sc, st, sc.all_items()).n_points > 0


def test_box_selects_atoms_in_front_and_behind():
    s, st = _setup()
    sc = build_scene(s, st)
    view = np.eye(4)                                     # looking down -z, view coordinates = world x and y
    every = atoms_in_box(sc, st, view, (-1e3, -1e3, 1e3, 1e3))
    assert every.atoms == frozenset(sc.atom_key(i) for i in range(len(sc.atoms.cart))) and not every.bonds
    x, y = sc.atoms.cart[0, :2]
    column = {sc.atom_key(i) for i in range(len(sc.atoms.cart)) if np.allclose(sc.atoms.cart[i, :2], (x, y))}
    assert len(column) > 1                               # atoms hidden behind the front one are taken too
    assert atoms_in_box(sc, st, view, (x + 0.1, y + 0.1, x - 0.1, y - 0.1)).atoms == column   # corners any order
    assert not atoms_in_box(sc, st, view, (1e3, 1e3, 2e3, 2e3))


def test_box_leaves_out_hidden_atoms_and_those_behind_the_camera():
    s, st = _setup()
    sc = build_scene(s, st)
    behind = np.eye(4)
    behind[3] = [0, 0, 0, -1]                            # every point lands behind the camera
    assert not atoms_in_box(sc, st, behind, (-1e3, -1e3, 1e3, 1e3))
    for el in st.atom_styles:
        st.atom_styles[el].visible = el != "Na"
    found = atoms_in_box(sc, st, np.eye(4), (-1e3, -1e3, 1e3, 1e3)).atoms
    na = {sc.atom_key(i) for i in range(len(sc.atoms.cart)) if sc.atoms.symbols[i] == "Na"}
    assert found and not (found & na)
