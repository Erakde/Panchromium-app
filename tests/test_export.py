# SPDX-License-Identifier: MIT
import ast
import json
from pathlib import Path
from panchromium.core.structure import load_cif
from panchromium.view.model import default_settings, build_scene, PolyStyle
from panchromium.view import render
from panchromium.export.blender import export_bpy_script, export_gltf

CIF = str(Path(__file__).parent / "NaCl.cif")

def test_render_and_export(tmp_path):
    s = load_cif(CIF); st = default_settings(s); st.grid = (2, 2, 2)
    st.bond_rules = [r for r in st.bond_rules if (r.a, r.b) == ("Cl", "Na")]
    st.bond_rules[0].max_len = 3.0
    st.poly_styles["Na"] = PolyStyle()
    sc = build_scene(s, st)
    assert render.atom_mesh(sc, st).n_points > 0
    assert render.bond_mesh(sc, st).n_points > 0
    assert render.polyhedra_mesh(sc, "Na").n_cells > 0
    p = tmp_path / "x.py"; export_bpy_script(sc, st, p); script = p.read_text(encoding="utf-8"); ast.parse(script)
    data = json.loads(script.split('r"""', 1)[1].split('"""', 1)[0])
    assert data["atoms"]["Na"]["rgb"] == [0.4072, 0.107, 0.8879]    # #ab5cf2 as linear values
    assert {b["name"] for b in data["bonds"]} == {"bond_Cl", "bond_Na"}
    assert '"Standard"' in script
    g = tmp_path / "x.gltf"; export_gltf(sc, st, g); doc = json.loads(g.read_text(encoding="utf-8"))
    assert len(doc["meshes"]) == 5                                  # atoms, bonds, polyhedra, edges, cell
    assert sum(m.get("alphaMode") == "BLEND" for m in doc["materials"]) == 1
