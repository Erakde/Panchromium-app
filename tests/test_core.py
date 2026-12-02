# SPDX-License-Identifier: MIT
from pathlib import Path
import numpy as np
from panchromium.core.structure import load_cif
from panchromium.core.supercell import build_supercell
from panchromium.core.bonds import auto_rules, find_bonds, build_polyhedra, BondRule
from panchromium.core.elements import covalent_radius, covalent_radius_span, default_color

CIF = str(Path(__file__).parent / "NaCl.cif")
RUTILE = str(Path(__file__).parent / "rutile.cif")
CELL = """data_t
_cell_length_a 5
_cell_length_b 5
_cell_length_c 5
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na1 Na 0 0 0
Cl1 Cl 0.5 0.5 0.5
"""

def test_load_and_bonds():
    s = load_cif(CIF)
    assert len(s.frac) == 8
    at = build_supercell(s, (2, 2, 2), boundary=True)
    pairs, _ = find_bonds(at, [BondRule("Na", "Cl", 3.0)])
    d = np.linalg.norm(at.cart[pairs[:, 0]] - at.cart[pairs[:, 1]], axis=1)
    assert np.allclose(d, 2.82)
    poly = build_polyhedra(at, pairs, "Na", min_vertices=6)
    assert len(poly.centers) > 0 and len(poly.faces) == 8 * len(poly.centers)


def test_scene_polyhedra_complete_in_single_cell():
    from panchromium.view.model import default_settings, build_scene, PolyStyle
    s = load_cif(CIF); st = default_settings(s)
    st.poly_styles["Na"] = PolyStyle()
    sc = build_scene(s, st)
    # 4 Na in the cell + face/edge duplicates; every polyhedron must be a full octahedron
    p = sc.polyhedra["Na"]
    assert len(p.centers) >= 4 and len(p.faces) == 8 * len(p.centers)


def test_symmetry_expansion_rutile():
    s = load_cif(RUTILE)
    assert sorted(s.symbols) == ["O", "O", "O", "O", "Ti", "Ti"]
    at = build_supercell(s, (1, 1, 1))
    pairs, _ = find_bonds(at, [BondRule("O", "Ti", 2.2)])
    d = np.linalg.norm(at.cart[pairs[:, 0]] - at.cart[pairs[:, 1]], axis=1)
    assert sorted(set(d.round(3).tolist())) == [1.947, 1.984]


def test_cif_without_symmetry_is_p1(tmp_path):
    p = tmp_path / "x.cif"
    p.write_text(CELL, encoding="utf-8")
    assert load_cif(str(p)).symbols == ["Na", "Cl"]


def test_cif_uses_first_block_with_atoms(tmp_path):
    p = tmp_path / "x.cif"
    p.write_text("data_global\n_audit_creation_method x\n\n" + CELL, encoding="utf-8")
    s = load_cif(str(p))
    assert s.name == "t" and len(s.frac) == 2


def test_element_fallbacks():
    assert covalent_radius("D") == covalent_radius("H")
    assert default_color("D") == default_color("H")
    assert covalent_radius("Bk") != 1.5  # past the table: from gemmi, not the last-resort value
    assert covalent_radius("Cm") == 1.69  # last element in the paper, from the table
    assert covalent_radius_span("D") == covalent_radius_span("H")


def _rule(a, b):
    return next(r for r in auto_rules([a, b]) if {r.a, r.b} == {a, b})


def test_auto_range_covers_every_radius_of_an_element():
    fe_o = _rule("Fe", "O")
    assert fe_o.max_len == 2.63          # high-spin Fe 1.52 + O 0.66 + 0.45
    assert fe_o.min_len == 1.19          # 0.6 x (low-spin Fe 1.32 + O 0.66)
    assert _rule("C", "C").min_len == 0.83  # 0.6 x (sp C 0.69 + sp C 0.69)


def test_auto_range_keeps_short_multiple_bonds():
    assert _rule("U", "O").min_len < 1.78   # uranyl U=O
    assert _rule("V", "O").min_len < 1.58   # vanadyl V=O
    assert _rule("Cr", "Cr").min_len < 1.80  # quintuple Cr-Cr


def test_min_length_excludes_shorter_pairs():
    at = build_supercell(load_cif(CIF), (2, 2, 2), boundary=True)
    pairs, _ = find_bonds(at, [BondRule("Na", "Cl", 3.0, min_len=2.9)])
    assert len(pairs) == 0
