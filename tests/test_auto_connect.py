# SPDX-License-Identifier: MIT
"""Auto-connect: atoms added while it is off come in unbonded; Connect Atoms gives them their bonds."""
from dataclasses import replace
from pathlib import Path

from panchromium.core.structure import load_cif
from panchromium.view.model import (ItemSet, PolyStyle, add_atoms, asymmetric_keys, bonds_left_unmade, bonds_made_for, box_keys,
                                    build_scene, connect_atoms, default_settings)

CIF = str(Path(__file__).parent / "NaCl.cif")


def _setup():
    s = load_cif(CIF)
    st = default_settings(s)
    st.picture = asymmetric_keys(s)
    st.complete = False
    return s, st


def _fill_cell(s, st, auto_connect: bool):
    """What the window does for Fill cell: add the atoms, then work out which bonds stay unmade."""
    picture, edits = add_atoms(st, box_keys(s, (0, 0, 0), (1, 1, 1)))
    new = replace(st, picture=picture, edits=edits)
    new.unmade = bonds_made_for(st, picture, edits) if auto_connect else bonds_left_unmade(s, st, s, new)
    return new


def test_auto_connect_on_bonds_new_atoms():
    s, st = _setup()
    st = _fill_cell(s, st, True)
    assert not st.unmade
    assert len(build_scene(s, st).pairs) > 0


def test_auto_connect_off_adds_atoms_unbonded_and_keeps_old_bonds():
    s, st = _setup()
    st = replace(st, picture=box_keys(s, (0, 0, 0), (0.5, 0.5, 0.5)))   # a corner of the cell, with some bonds
    before = build_scene(s, st).all_items()
    assert before.bonds
    st = _fill_cell(s, st, False)
    after = build_scene(s, st).all_items()
    assert len(after.atoms) > len(before.atoms)
    assert after.bonds == before.bonds          # no bond made, none lost
    assert st.unmade


def test_connect_atoms_gives_every_missing_bond():
    s, st = _setup()
    full = build_scene(s, _fill_cell(s, st, True)).all_items().bonds
    st = _fill_cell(s, st, False)
    some = next(iter(st.unmade))
    st.edits = ItemSet(bonds=frozenset([some]))   # a deleted bond comes back too
    st.edits, st.unmade = connect_atoms(st)
    assert build_scene(s, st).all_items().bonds == full


def test_connect_atoms_only_on_the_selection():
    s, st = _setup()
    st = _fill_cell(s, st, False)
    atom = next(iter(st.unmade))[0]
    st.edits, st.unmade = connect_atoms(st, frozenset([atom]))
    bonds = build_scene(s, st).all_items().bonds
    assert bonds and all(atom in b for b in bonds)
    assert st.unmade                                 # the other atoms are still unbonded


def test_auto_connect_on_again_bonds_atoms_added_later():
    s, st = _setup()
    st = _fill_cell(s, st, False)
    st.picture = asymmetric_keys(s)                  # the filled atoms go away, their unmade bonds stay recorded
    st = _fill_cell(s, st, True)
    assert not st.unmade


def test_unmade_bonds_leave_polyhedra_standing():
    s, st = _setup()
    st = _fill_cell(s, st, False)
    st.poly_styles["Na"] = PolyStyle()           # polyhedra need no drawn bonds
    assert sum(len(p.centers) for p in build_scene(s, st).polyhedra.values()) > 0


def test_table_edit_with_auto_connect_off_makes_no_bonds_but_allows_polyhedra():
    """What the Bonds tab does when a pair is switched on while Auto-connect is off."""
    from panchromium.view.model import bonds_made_by_rules, rule_key
    s = load_cif(str(Path(__file__).parent / "rutile.cif"))
    st = default_settings(s)
    st.picture = box_keys(s, (0, 0, 0), (1, 1, 1))
    for r in st.bond_rules:
        r.enabled = False
    st.complete = True
    before = build_scene(s, st).all_items()
    assert not before.bonds
    drawn = [replace(r) for r in st.bond_rules]
    ti_o = next(r for r in st.bond_rules if {r.a, r.b} == {"O", "Ti"})
    ti_o.enabled = True
    st.unmade = bonds_left_unmade(s, replace(st, bond_rules=drawn), s, st)
    after = build_scene(s, st).all_items()
    assert not after.bonds                      # no new bonds ...
    assert after.atoms == before.atoms          # ... and Complete bonds brings no atoms for them
    key = rule_key("Ti", ("O",))
    st.poly_styles[key] = PolyStyle(ligands=("O",), center="Ti")
    assert build_scene(s, st).polyhedra[key].centers     # but the pair builds polyhedra
    st.poly_styles.pop(key)
    made = replace(st, unmade=bonds_made_by_rules(s, st, {frozenset(("O", "Ti"))}))
    assert build_scene(s, made).all_items().bonds       # with Auto-connect on, editing the pair makes them
    st.edits, st.unmade = connect_atoms(st)
    assert build_scene(s, st).all_items().bonds         # and so does Connect Atoms


def test_polyhedra_rule_with_auto_connect_off_brings_corners_unbonded():
    """What the Polyhedra tab does on Apply while Auto-connect is off: the corner atoms a polyhedron brings in
    come without bonds, so the bonds drawn stay as they were."""
    from panchromium.view.model import rule_key
    s = load_cif(str(Path(__file__).parent / "rutile.cif"))
    st = default_settings(s)
    st.picture = box_keys(s, (0, 0, 0), (1, 1, 1))
    st.complete = False
    before = build_scene(s, st).all_items()
    rules = {k: replace(v) for k, v in st.poly_styles.items()}
    key = rule_key("Ti", ("O",))
    st.poly_styles[key] = PolyStyle(ligands=("O",), center="Ti")
    st.unmade = bonds_left_unmade(s, replace(st, poly_styles=rules), s, st)
    sc = build_scene(s, st)
    after = sc.all_items()
    assert sc.polyhedra[key].centers and len(after.atoms) > len(before.atoms)
    assert after.bonds <= before.bonds
