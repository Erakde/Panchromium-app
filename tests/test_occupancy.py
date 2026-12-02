# SPDX-License-Identifier: MIT
import ast
import json
from pathlib import Path

import numpy as np
import pytest

from panchromium.core.bonds import BondRule
from panchromium.core.structure import load_cif
from panchromium.export.blender import export_bpy_script, export_gltf
from panchromium.view import render
from panchromium.view.model import PolyStyle, build_scene, default_settings, partial_groups
from panchromium.view.sectors import sector_sphere

HERE = Path(__file__).parent
MIXED, VACANCY, SPLIT = (str(HERE / f"occupancy_{n}.cif") for n in ("mixed", "vacancy", "split"))


def _scene(path, **options):
    s = load_cif(path)
    st = default_settings(s)
    for k, v in options.items():
        setattr(st, k, v)
    return s, st, build_scene(s, st)


def test_fully_occupied_structure_is_untouched():
    s, st, sc = _scene(str(HERE / "NaCl.cif"))
    assert not s.has_partial and not s.has_shared_sites and not s.has_disorder
    assert partial_groups(sc, st) == []
    assert render.partial_meshes(sc, st) == []
    assert len(render.atom_mesh(sc, st).points) > 0


def test_mixed_site_becomes_one_atom_in_majority_element():
    s, st, sc = _scene(MIXED)
    assert s.composition(0) == (("Fe", 0.6), ("Mn", 0.4))
    assert "Mn" not in sc.atoms.symbols.tolist()
    key = np.round(sc.atoms.cart, 3)
    assert len(np.unique(key, axis=0)) == len(key)            # no two atoms on one spot


def test_majority_counts_an_element_split_over_several_labels(tmp_path):
    p = tmp_path / "x.cif"
    head = Path(MIXED).read_text(encoding="utf-8").split("Fe1 Fe")[0]
    p.write_text(head + "Fe2 Fe 0 0 0 0.3\nFe3 Fe 0 0 0 0.3\nMn1 Mn 0 0 0 0.4\nO1 O 0.5 0.5 0.5 1\n", encoding="utf-8")
    s, _, sc = _scene(str(p))
    assert s.composition(0)[0] == ("Fe", pytest.approx(0.6))
    assert "Mn" not in sc.atoms.symbols.tolist()


def test_elements_sharing_a_site_do_not_bond_by_default():
    s = load_cif(MIXED)
    rules = {(r.a, r.b): r.enabled for r in default_settings(s).bond_rules}
    assert rules[("Fe", "Mn")] is False and rules[("Fe", "O")] is True and rules[("Mn", "O")] is True


def test_mixed_site_has_one_bond_per_pair_of_positions():
    s = load_cif(MIXED)
    st = default_settings(s)
    for r in st.bond_rules:          # metal-metal contacts (Fe-Fe 3.08 A) are in range too; only M-O here
        r.enabled = r.enabled and "O" in (r.a, r.b)
    sc = build_scene(s, st)
    key = np.sort(sc.pairs, axis=1)
    assert len(sc.pairs) > 0 and len(np.unique(key, axis=0)) == len(key)
    d = np.linalg.norm(sc.atoms.cart[sc.pairs[:, 0]] - sc.atoms.cart[sc.pairs[:, 1]], axis=1)
    assert np.allclose(d, 2.175)
    assert {str(x) for x in sc.atoms.symbols[sc.pairs].ravel()} == {"Fe", "O"}


def test_minority_rule_alone_still_draws_the_bond():
    s = load_cif(MIXED)
    st = default_settings(s)
    for r in st.bond_rules:
        r.enabled = (r.a, r.b) == ("Mn", "O")
    assert len(build_scene(s, st).pairs) > 0


def test_mixed_site_has_one_polyhedron_even_for_the_minority_element():
    s = load_cif(MIXED)
    st = default_settings(s)
    st.poly_styles["Mn"] = PolyStyle()
    p = build_scene(s, st).polyhedra["Mn"]
    assert len(p.centers) > 0 and len(p.faces) == 8 * len(p.centers)
    st.poly_styles["Fe"] = PolyStyle()
    sc = build_scene(s, st)
    assert len(sc.polyhedra["Mn"].centers) == 0               # the majority element takes the site
    assert len(sc.polyhedra["Fe"].centers) == len(p.centers)


def test_mixed_site_sectors_follow_occupancy():
    _, st, sc = _scene(MIXED)
    g = partial_groups(sc, st)
    assert len(g) == 1 and g[0].fractions == (0.6, 0.4) and g[0].parts == ("Fe", "Mn") and g[0].opacity == 1
    expected = 0.6 * st.atom_styles["Fe"].radius + 0.4 * st.atom_styles["Mn"].radius
    assert g[0].radius == pytest.approx(expected, abs=1e-3)


def test_vacancy_as_white_sector():
    _, st, sc = _scene(VACANCY)
    g = partial_groups(sc, st)
    assert len(g) == 1 and g[0].fractions == (0.75, 0.25) and g[0].colors[1] == "#ffffff"
    assert g[0].parts == ("Na", "vacancy") and g[0].opacity == 1


def test_vacancy_as_transparency():
    _, st, sc = _scene(VACANCY, partial_transparent=True)
    g = partial_groups(sc, st)
    assert len(g) == 1 and g[0].fractions == (1.0,) and g[0].parts == ("Na",) and g[0].opacity == 0.75


def test_rounded_occupancies_fill_the_site(tmp_path):
    text = Path(MIXED).read_text(encoding="utf-8")
    p = tmp_path / "x.cif"
    p.write_text(text.replace("0.6\n", "0.495\n").replace("0.4\n", "0.5\n"), encoding="utf-8")
    _, st, sc = _scene(str(p))
    assert partial_groups(sc, st)[0].parts == ("Mn", "Fe")    # no sliver of vacancy, majority first


def test_hiding_one_element_keeps_a_mixed_site():
    s, st, sc = _scene(MIXED)
    st.atom_styles["Fe"].visible = False
    g = partial_groups(sc, st)
    assert g[0].parts == ("Mn", "vacancy") and g[0].fractions == (0.4, 0.6)
    assert render.bond_mesh(sc, st) is not None


def test_alternative_positions_do_not_bond():
    s = load_cif(SPLIT)
    st = default_settings(s)
    rule = next(r for r in st.bond_rules if (r.a, r.b) == ("O", "O"))
    rule.enabled, rule.min_len, rule.max_len = True, 0.5, 1.0     # the split is 0.84 Å
    sc = build_scene(s, st)
    assert (rule in st.bond_rules) and st.bond_rules.index(rule) not in sc.rule_idx.tolist()
    s.disorder_groups[:] = 0                                      # same geometry, no tags: bonded
    assert st.bond_rules.index(rule) in build_scene(s, st).rule_idx.tolist()


def test_groups_in_different_assemblies_can_coexist():
    s = load_cif(SPLIT)
    s.disorder_assemblies[s.labels.index("O1B")] = "B"
    a, b = s.labels.index("O1A"), s.labels.index("O1B")
    assert not s.disorder_conflict(np.array([a]), np.array([b]))[0]


def test_major_only_hides_the_less_occupied_group():
    s, _, sc = _scene(SPLIT, major_only=True)
    assert "O1B" not in sc.atoms.labels.tolist() and "O1A" in sc.atoms.labels.tolist()
    assert sc.structure.occupancies[sc.structure.labels.index("O1A")] == 0.6
    assert len(s.frac) == 3                                       # the loaded structure keeps every atom


def test_sector_sphere_faces_point_outward_and_cover_the_sphere():
    verts, faces, owner = sector_sphere((0.6, 0.4), 48, 24)
    assert np.allclose(np.linalg.norm(verts, axis=1), 1)
    area = np.zeros(2)
    for f in faces:
        a, b, c = verts[f[0]], verts[f[1]], verts[f[2]]
        normal = np.cross(b - a, c - a)
        if not np.any(normal):                                    # degenerate corner: use the far one
            normal = np.cross(c - a, verts[f[-1]] - a)
        assert normal @ verts[f].mean(0) > 0
        for k in range(1, len(f) - 1):
            area[owner[f[0]]] += np.linalg.norm(np.cross(verts[f[k]] - verts[f[0]], verts[f[k + 1]] - verts[f[0]])) / 2
    assert area[0] / area.sum() == pytest.approx(0.6, abs=0.01)
    assert {owner[i] for f in faces for i in f} == {0, 1}
    assert all(len({owner[i] for i in f}) == 1 for f in faces)    # no face crosses a boundary


def test_partial_mesh_has_every_site_at_the_right_place():
    _, st, sc = _scene(MIXED)
    (mesh, opacity), = render.partial_meshes(sc, st, 12)
    g = partial_groups(sc, st)[0]
    assert opacity == 1 and mesh.n_points % len(g.indices) == 0
    n = mesh.n_points // len(g.indices)
    centres = mesh.points.reshape(len(g.indices), n, 3)
    assert np.allclose(np.linalg.norm(centres - sc.atoms.cart[g.indices][:, None], axis=2), g.radius, atol=1e-3)
    assert mesh.n_cells == len(g.indices) * len(sector_sphere(g.fractions, 12, 12)[1])
    assert mesh.point_data["rgb"].shape == (mesh.n_points, 3)


def test_blender_script_carries_partial_sites(tmp_path):
    _, st, sc = _scene(VACANCY, partial_transparent=True)
    p = tmp_path / "x.py"
    export_bpy_script(sc, st, p)
    script = p.read_text(encoding="utf-8")
    ast.parse(script)
    data = json.loads(script.split('r"""', 1)[1].split('"""', 1)[0])
    assert "Na" not in data["atoms"] and "Cl" in data["atoms"]
    g = data["partial"][0]
    assert g["alpha"] == 0.75 and len(g["face_part"]) == len(g["faces"]) and g["pos"]
    export_bpy_script(_scene(MIXED)[2], _scene(MIXED)[1], p)
    data = json.loads(p.read_text(encoding="utf-8").split('r"""', 1)[1].split('"""', 1)[0])
    assert [x["name"] for x in data["partial"][0]["parts"]] == ["Fe", "Mn"]
    assert set(data["partial"][0]["face_part"]) == {0, 1}


def test_gltf_marks_transparent_sites(tmp_path):
    _, st, sc = _scene(VACANCY, partial_transparent=True)
    g = tmp_path / "x.gltf"
    export_gltf(sc, st, g)
    doc = json.loads(g.read_text(encoding="utf-8"))
    assert any(m.get("alphaMode") == "BLEND" for m in doc["materials"])
