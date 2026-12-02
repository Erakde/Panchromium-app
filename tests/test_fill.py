# SPDX-License-Identifier: MIT
"""Building the picture: filling, packing, growing and completing."""
from pathlib import Path

import numpy as np

from panchromium.core.structure import load_cif
from panchromium.view.model import (ItemSet, add_atoms, asymmetric_keys, box_keys, build_scene, complete_keys,
                                    _to_keys, molecules, whole_molecule_keys,
                                    default_settings, neighbour_keys)

HERE = Path(__file__).parent
MOLECULE = """data_m
_cell_length_a 20
_cell_length_b 20
_cell_length_c 20
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C -0.03 0.5 0.5
O1 O 0.03 0.5 0.5
"""
CHAIN = """data_c
_cell_length_a 20
_cell_length_b 20
_cell_length_c 20
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.1 0.1 0.1
O1 O 0.16 0.1 0.1
C2 C 0.8 0.8 0.8
O2 O 0.86 0.8 0.8
"""


def _setup(cif="NaCl.cif"):
    s = load_cif(str(HERE / cif))
    return s, default_settings(s)


def _text(tmp_path, text):
    p = tmp_path / "m.cif"
    p.write_text(text, encoding="utf-8")
    s = load_cif(str(p))
    return s, default_settings(s)


def test_asymmetric_unit_has_one_atom_per_cif_site():
    for cif, sites in (("NaCl.cif", 2), ("rutile.cif", 2)):
        s, st = _setup(cif)
        keys = asymmetric_keys(s)
        assert len(keys) == sites
        st.picture, st.complete = keys, False
        assert len(build_scene(s, st).atoms.cart) == sites


def test_asymmetric_unit_keeps_coordinates_outside_the_cell(tmp_path):
    s, st = _text(tmp_path, MOLECULE)
    st.picture, st.complete = asymmetric_keys(s), False
    sc = build_scene(s, st)
    assert sorted(np.round(sc.atoms.frac[:, 0], 3).tolist()) == [-0.03, 0.03]
    assert len(sc.pairs) == 1                                  # whole, not split across the cell


def test_fill_cell_matches_the_old_filled_box():
    for cif in ("NaCl.cif", "rutile.cif"):
        s, st = _setup(cif)
        boxed = build_scene(s, st)
        st.picture = box_keys(s, (0, 0, 0), (1, 1, 1))
        built = build_scene(s, st)
        order = lambda a: a[np.lexsort(a.T)]                   # noqa: E731
        assert np.allclose(order(boxed.atoms.cart), order(built.atoms.cart))
        assert len(boxed.pairs) == len(built.pairs)


def test_fill_cell_without_boundary_has_one_copy_of_each_atom():
    s, _ = _setup()
    assert len(box_keys(s, (0, 0, 0), (1, 1, 1), boundary=False)) == len(s.frac)


def test_packing_range_matches_grid_and_allows_negative_cells():
    s, st = _setup()
    st.grid, st.complete = (2, 2, 2), False
    boxed = build_scene(s, st)
    st.picture = box_keys(s, (0, 0, 0), (2, 2, 2))
    assert len(build_scene(s, st).atoms.cart) == len(boxed.atoms.cart)
    st.picture = box_keys(s, (-1, 0, 0), (1, 1, 1))
    sc = build_scene(s, st)
    assert sc.atoms.frac[:, 0].min() == -1 and sc.atoms.frac[:, 0].max() == 1


def test_half_cell_range():
    s, st = _setup()
    keys = box_keys(s, (0, 0, 0), (0.5, 1, 1))
    assert all(k[0] <= 5000 for k in keys) and keys


def test_filling_after_deleting_everything_brings_atoms_back():
    s, st = _setup()
    st.picture, st.complete = box_keys(s, (0, 0, 0), (1, 1, 1)), False
    sc = build_scene(s, st)
    st.edits = ItemSet(atoms=sc.all_items().atoms)
    assert len(build_scene(s, st).atoms.cart) == 0
    st.picture, st.edits = add_atoms(st, box_keys(s, (0, 0, 0), (1, 1, 1)))
    again = build_scene(s, st)
    assert len(again.atoms.cart) == len(sc.atoms.cart) and len(again.pairs) == len(sc.pairs)


def test_add_atoms_keeps_other_hand_edits():
    s, st = _setup()
    a, b = (1, 2, 3), (4, 5, 6)
    st.picture = frozenset()
    st.edits = ItemSet(frozenset([a, b]), frozenset([(a, b)]))
    picture, edits = add_atoms(st, frozenset([a]))
    assert picture == {a} and edits.atoms == {b} and edits.bonds == {(a, b)}


def test_bonds_only_join_picture_atoms_unless_completing():
    s, st = _setup()
    st.picture = box_keys(s, (0, 0, 0), (1, 1, 1))
    st.complete = False
    inside = build_scene(s, st)
    st.complete = True
    shell = build_scene(s, st)
    assert len(shell.atoms.cart) > len(inside.atoms.cart) and len(shell.pairs) > len(inside.pairs)


def test_grow_adds_the_six_neighbours_of_one_atom():
    s, st = _setup()
    na = (0, 0, 0)
    st.picture, st.complete = frozenset([na]), False
    assert len(build_scene(s, st).atoms.cart) == 1
    found = neighbour_keys(s, st, frozenset([na]))
    assert len(found) == 6
    st.picture, st.edits = add_atoms(st, found)
    sc = build_scene(s, st)
    assert len(sc.atoms.cart) == 7 and len(sc.pairs) == 6


def test_grow_finds_bonds_across_cell_edges():
    s, st = _setup()
    st.picture, st.complete = frozenset([(10000, 10000, 10000)]), False
    assert len(neighbour_keys(s, st, st.picture)) == 6
    st.picture = frozenset([(-20000, 0, 0)])
    assert len(neighbour_keys(s, st, st.picture)) == 6


def test_grow_brings_back_a_deleted_atom():
    s, st = _setup()
    na = (0, 0, 0)
    st.picture, st.complete = frozenset([na]), False
    found = neighbour_keys(s, st, frozenset([na]))
    one = next(iter(found))
    st.picture, st.edits = add_atoms(st, found)
    st.edits = ItemSet(atoms=frozenset([one]))
    st.picture, st.edits = add_atoms(st, neighbour_keys(s, st, frozenset([na])))
    assert one not in st.edits.atoms and one in build_scene(s, st).all_items().atoms


def test_complete_finds_a_whole_molecule_only(tmp_path):
    s, st = _text(tmp_path, CHAIN)
    st.picture = frozenset([(1000, 1000, 1000)])
    st.complete = False
    found = complete_keys(s, st, st.picture)
    assert found == {(1000, 1000, 1000), (1600, 1000, 1000)}   # the far molecule stays out


def test_complete_refuses_an_extended_network():
    s, st = _setup()
    st.picture, st.complete = frozenset([(0, 0, 0)]), False
    assert complete_keys(s, st, st.picture, limit=300) is None


def test_edits_and_shared_sites_work_in_a_picture():
    s, st = _setup("occupancy_mixed.cif")
    st.picture = box_keys(s, (0, 0, 0), (1, 1, 1))
    boxed_st = default_settings(s)
    assert len(build_scene(s, st).atoms.cart) == len(build_scene(s, boxed_st).atoms.cart)


def test_major_only_applies_inside_a_picture():
    s, st = _setup("occupancy_split.cif")
    st.picture, st.complete = box_keys(s, (0, 0, 0), (1, 1, 1)), False
    everything = build_scene(s, st)
    st.major_only = True
    assert len(build_scene(s, st).atoms.cart) < len(everything.atoms.cart)


def test_empty_picture_builds():
    s, st = _setup()
    st.picture = frozenset()
    sc = build_scene(s, st)
    assert len(sc.atoms.cart) == 0 and len(sc.pairs) == 0



def _whole_copies(s, st, keys) -> int:
    """How many whole molecules `keys` holds; fails if one of them is cut."""
    count = 0
    for mol in molecules(s, st):
        for shift in np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3):
            copy = _to_keys(mol + shift)
            assert copy <= keys or not copy & keys, "a molecule is cut"
            count += copy <= keys
    return count


def test_whole_molecules_draws_ethylene_on_all_eight_corners():
    s, st = _setup("ethylene_cod.cif")
    cut = box_keys(s, (0, 0, 0), (1, 1, 1))
    whole = whole_molecule_keys(s, st, (0, 0, 0), (1, 1, 1))
    assert cut < whole
    assert _whole_copies(s, st, whole) == 8 + 1          # one on each corner, one in the middle
    assert len(whole) == 9 * 2                           # C2 only: the 1944 study placed no hydrogens
    assert box_keys(s, (0, 0, 0), (1, 1, 1), False) < whole_molecule_keys(s, st, (0, 0, 0), (1, 1, 1), False)


def test_whole_molecules_draws_anthracene_on_corners_with_no_atom_inside():
    # P2_1/a, a molecule on every corner and on the ab face centres; four of the corner molecules have
    # all their atoms just outside the cell, so without the switch they are not drawn at all
    s, st = _setup("anthracene_cod.cif")
    cut = box_keys(s, (0, 0, 0), (1, 1, 1))
    whole = whole_molecule_keys(s, st, (0, 0, 0), (1, 1, 1))
    assert cut < whole
    assert [len(m) for m in molecules(s, st)] == [24, 24]          # C14H10
    assert _whole_copies(s, st, whole) == 8 + 2
    assert len(whole) == 10 * 24


def test_whole_molecules_leaves_networks_cut_at_the_walls():
    s, st = _setup()
    assert whole_molecule_keys(s, st, (0, 0, 0), (2, 1, 1)) == box_keys(s, (0, 0, 0), (2, 1, 1))


def test_whole_molecules_completes_clusters_and_keeps_every_atom_in_the_box():
    s, st = _setup("Bi9Cu8I13_100K.cif")
    cut = box_keys(s, (0, 0, 0), (1, 1, 1))
    whole = whole_molecule_keys(s, st, (0, 0, 0), (1, 1, 1))
    assert cut < whole
    assert [len(m) for m in molecules(s, st)] == [9] * 8      # the Bi9 clusters; the Cu-I network is no molecule
    assert _whole_copies(s, st, whole) == 18                  # every cluster that reaches into the cell
