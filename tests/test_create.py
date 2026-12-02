# SPDX-License-Identifier: MIT
"""Creating by hand: new atoms, inserted bonds, chosen polyhedra, and the distance histogram data."""
from pathlib import Path

import numpy as np
import pytest

from panchromium.core.structure import load_cif
from panchromium.export.blender import export_bpy_script
from panchromium.view.model import (ItemSet, PolyStyle, add_atoms, add_element_styles, asymmetric_keys, bond_key,
                                    box_keys, build_scene, default_settings, new_atom_keys,
                                    pair_distances, polyhedron_atom_keys)
from panchromium.view.pick import pick

HERE = Path(__file__).parent


def _setup(cif="NaCl.cif"):
    s = load_cif(str(HERE / cif))
    st = default_settings(s)
    st.picture, st.complete = box_keys(s, (0, 0, 0), (1, 1, 1)), False
    return s, st


def test_new_atom_with_symmetry_adds_its_whole_orbit():
    s, _ = _setup()
    t = s.with_atom("Fe", (0.25, 0.25, 0.25))
    assert len(t.frac) == len(s.frac) + 8            # the tetrahedral sites of a face-centred cubic cell
    assert t.added.sum() == 8 and not t.added[:len(s.frac)].any()
    assert t.symbols[-1] == "Fe" and t.labels[-1] == "Fe1*"
    assert len(s.frac) == 8 and not s.added.any()    # the original is untouched, which is how undo works


def test_new_atom_without_symmetry_is_one_site():
    s, _ = _setup()
    t = s.with_atom("Fe", (0.25, 0.25, 0.25), use_symmetry=False)
    assert len(t.frac) == len(s.frac) + 1
    assert asymmetric_keys(t) - asymmetric_keys(s) == {(2500, 2500, 2500)}


def test_new_atom_is_rejected_on_an_occupied_position_or_bad_element():
    s, _ = _setup()
    with pytest.raises(ValueError, match="already an atom"):
        s.with_atom("Fe", (0, 0, 0))
    with pytest.raises(ValueError, match="already an atom"):
        s.with_atom("Fe", (1.0, 0, 0))               # the same site, one cell along
    with pytest.raises(ValueError, match="not an element"):
        s.with_atom("Qq", (0.1, 0.1, 0.1))


def test_element_name_is_tidied():
    s, _ = _setup()
    assert s.with_atom(" fe", (0.1, 0.2, 0.3)).symbols[-1] == "Fe"


def test_second_new_atom_gets_its_own_label():
    s, _ = _setup()
    t = s.with_atom("Fe", (0.1, 0.2, 0.3), use_symmetry=False).with_atom("Fe", (0.3, 0.2, 0.1), use_symmetry=False)
    assert t.labels[-2:] == ["Fe1*", "Fe2*"]


def test_new_element_appears_in_the_picture_with_style_and_bonds():
    s, st = _setup()
    n_rules = len(st.bond_rules)
    t = s.with_atom("Fe", (0.25, 0.25, 0.25))
    first = [(r.a, r.b) for r in st.bond_rules]
    add_element_styles(st, t)
    assert "Fe" in st.atom_styles and len(st.bond_rules) > n_rules
    assert [(r.a, r.b) for r in st.bond_rules][:n_rules] == first    # places kept, so rule_idx stays valid
    st.picture, st.edits = add_atoms(st, new_atom_keys(t, len(s.frac)))
    sc = build_scene(t, st)
    assert (sc.atoms.symbols == "Fe").sum() == 8
    assert any("Fe" in (sc.atoms.symbols[i], sc.atoms.symbols[j]) for i, j in sc.pairs)


def test_new_atom_outside_the_cell_stays_where_typed():
    s, st = _setup()
    t = s.with_atom("Fe", (1.2, 0.3, 0.3), use_symmetry=False)
    add_element_styles(st, t)
    keys = new_atom_keys(t, len(s.frac))
    assert keys == {(12000, 3000, 3000)}
    st.picture, st.edits = add_atoms(st, keys)
    sc = build_scene(t, st)
    assert (12000, 3000, 3000) in sc.all_items().atoms


def test_fill_includes_new_atoms_and_they_survive_major_only():
    s, st = _setup("occupancy_split.cif")
    t = s.with_atom("Fe", (0.11, 0.13, 0.17), use_symmetry=False)
    add_element_styles(st, t)
    st.picture = box_keys(t, (0, 0, 0), (1, 1, 1))
    st.major_only = True
    assert "Fe" in build_scene(t, st).atoms.symbols


def test_new_element_rules_cover_new_atoms():
    s, st = _setup()
    t = s.with_atom("Fe", (0.25, 0.25, 0.25))
    add_element_styles(st, t)
    st.picture, st.edits = add_atoms(st, new_atom_keys(t, len(s.frac)))
    assert build_scene(t, st).rule_idx.max() < len(st.bond_rules)


def test_insert_bond_joins_a_pair_the_table_does_not_allow():
    s, st = _setup()
    sc = build_scene(s, st)
    na = [sc.atom_key(i) for i in range(len(sc.atoms.cart)) if sc.atoms.symbols[i] == "Na"][:2]
    key = bond_key(*na)
    assert key not in sc.all_items().bonds
    st.inserted = frozenset([key])
    after = build_scene(s, st)
    assert key in after.all_items().bonds and len(after.pairs) == len(sc.pairs) + 1
    assert st.bond_rules[after.rule_idx[-1]].a == "Na" and st.bond_rules[after.rule_idx[-1]].b == "Na"


def test_inserted_bond_survives_rebuilds_and_table_edits():
    s, st = _setup()
    sc = build_scene(s, st)
    a, b = sc.atom_key(0), sc.atom_key(1)
    st.inserted = frozenset([bond_key(a, b)])
    for r in st.bond_rules:
        r.enabled = False
    after = build_scene(s, st)
    assert len(after.pairs) == 1


def test_inserted_bond_waits_while_an_atom_is_missing():
    s, st = _setup()
    sc = build_scene(s, st)
    a, b = sc.atom_key(0), sc.atom_key(1)
    key = bond_key(a, b)
    st.inserted = frozenset([key])
    st.edits = ItemSet(atoms=frozenset([a]))
    assert key not in build_scene(s, st).all_items().bonds
    st.edits = ItemSet()
    assert key in build_scene(s, st).all_items().bonds


def test_inserted_bond_is_not_doubled_when_the_table_allows_it():
    s, st = _setup()
    sc = build_scene(s, st)
    st.inserted = frozenset([sc.bond_key(0)])
    assert len(build_scene(s, st).pairs) == len(sc.pairs)


def test_inserted_bond_reaches_exports_and_picking(tmp_path):
    s, st = _setup()
    for r in st.bond_rules:
        r.enabled = False
    sc = build_scene(s, st)
    na = [i for i in range(len(sc.atoms.cart)) if sc.atoms.symbols[i] == "Na"][:2]
    st.inserted = frozenset([bond_key(sc.atom_key(na[0]), sc.atom_key(na[1]))])
    after = build_scene(s, st)
    p = tmp_path / "x.py"
    export_bpy_script(after, st, p)
    assert '"bonds": [{' in p.read_text(encoding="utf-8").replace("\n", "")
    i, j = after.pairs[0]
    mid = (after.atoms.cart[i] + after.atoms.cart[j]) / 2
    side = np.cross(after.atoms.cart[j] - after.atoms.cart[i], [1.0, 0.3, 0.2])
    hit = pick(after, st, mid + side / np.linalg.norm(side) * 0.5, -side)
    assert hit.kind == "bonds"


def test_polyhedron_on_a_chosen_atom_only():
    s, st = _setup()
    sc = build_scene(s, st)
    centre_atoms = [sc.atom_key(i) for i in range(len(sc.atoms.cart)) if sc.atoms.symbols[i] == "Na"]
    st.poly_styles["Na"] = PolyStyle()
    everywhere = len(build_scene(s, st).polyhedra["Na"].centers)
    st.poly_styles["Na"] = PolyStyle(whole_element=False)
    st.poly_centers = frozenset(centre_atoms[:1])
    after = build_scene(s, st)
    p = after.polyhedra["Na"]
    assert len(p.centers) == 1 < everywhere and len(p.faces) == 8
    assert after.atom_key(p.centers[0]) == centre_atoms[0]


def test_removing_and_readding_a_chosen_polyhedron():
    s, st = _setup()
    sc = build_scene(s, st)
    key = next(sc.atom_key(i) for i in range(len(sc.atoms.cart)) if sc.atoms.symbols[i] == "Na")
    st.poly_styles["Na"] = PolyStyle(whole_element=False)
    st.poly_centers = frozenset([key])
    st.edits = ItemSet(polyhedra=frozenset([key]))
    assert len(build_scene(s, st).polyhedra["Na"].centers) == 0
    st.edits = ItemSet()
    assert len(build_scene(s, st).polyhedra["Na"].centers) == 1


def _na_with_polyhedron_style(st):
    st.poly_styles["Na"] = PolyStyle(whole_element=False)
    return (0, 0, 0)


def test_polyhedron_atoms_are_its_vertices_and_stay_when_it_goes():
    s, st = _setup()
    st.picture = asymmetric_keys(s)
    key = _na_with_polyhedron_style(st)
    neighbours = polyhedron_atom_keys(s, st, frozenset([key]))
    assert len(neighbours) == 6 and key not in neighbours
    st.picture |= neighbours
    st.poly_centers = frozenset([key])
    with_poly = build_scene(s, st)
    assert len(with_poly.polyhedra["Na"].centers) == 1
    st.edits = ItemSet(polyhedra=frozenset([key]))
    without = build_scene(s, st)
    assert len(without.polyhedra["Na"].centers) == 0
    assert without.all_items().atoms == with_poly.all_items().atoms


def test_polyhedron_atoms_leave_deleted_atoms_deleted():
    s, st = _setup()
    st.picture = asymmetric_keys(s)
    key = _na_with_polyhedron_style(st)
    gone = next(iter(polyhedron_atom_keys(s, st, frozenset([key]))))
    st.edits = ItemSet(atoms=frozenset([gone]))
    neighbours = polyhedron_atom_keys(s, st, frozenset([key]))
    assert len(neighbours) == 5 and gone not in neighbours


def test_polyhedron_atoms_are_empty_when_no_polyhedron_can_form():
    s, st = _setup()
    key = _na_with_polyhedron_style(st)
    for rule in st.bond_rules:
        rule.enabled = False
    assert polyhedron_atom_keys(s, st, frozenset([key])) == frozenset()


def test_pair_distances_find_the_nacl_bond():
    s, _ = _setup()
    d, w = pair_distances(s, "Cl", "Na")
    near = np.isclose(d, 2.82, atol=0.01)
    assert w[near].sum() == 24                       # 4 formula units, 6 neighbours each
    assert d.max() <= 8.0


def test_pair_distances_count_like_pairs_once():
    s, _ = _setup()
    d, w = pair_distances(s, "Na", "Na")
    near = np.isclose(d, 3.99, atol=0.02)
    assert w[near].sum() == 24                       # 4 atoms, 12 neighbours each, shared by two ends


def test_pair_distances_skip_alternatives_and_absent_elements():
    s, _ = _setup()
    assert len(pair_distances(s, "Fe", "Na")[0]) == 0
    s, _ = _setup("occupancy_split.cif")
    tagged = np.where(s.disorder_groups != 0)[0]
    el = s.symbols[tagged[0]]
    d, _ = pair_distances(s, el, el)
    a, b = s.frac[tagged[s.disorder_groups[tagged] == 1][0]], s.frac[tagged[s.disorder_groups[tagged] == 2][0]]
    apart = np.linalg.norm((a - b) @ s.lattice)
    assert not np.isclose(d, apart, atol=1e-3).any()
