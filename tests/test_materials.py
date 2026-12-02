# SPDX-License-Identifier: MIT
"""Materials: ready-made and hand-made finishes for atoms and bonds, in the view and in the Blender script."""
import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from panchromium.core.elements import hex_to_rgb
from panchromium.core.structure import load_cif
from panchromium.export.blender import BlenderLook, export_bpy_script
from panchromium.view import render
from panchromium.view.model import build_scene, default_settings, element_material, material_groups
from panchromium.view.retired_styles import RETIRED_STYLES, STUDIO
from panchromium.view.styles import (MATERIAL_PARAMS, MATERIAL_TIPS, MATERIALS, STYLES, Lighting, Material,
                                     material_from_dicts)

HERE = Path(__file__).parent
ALL_STYLES = {**STYLES, **RETIRED_STYLES}   # the tests still draw with retired styles


def _scene(cif="rutile.cif"):
    s = load_cif(str(HERE / cif))
    st = default_settings(s)
    return st, build_scene(s, st)


def _draw(sc, st, style="Studio", material=None, lighting=None):
    pl = pv.Plotter(off_screen=True, window_size=(160, 120))
    return render.draw_scene(pl, sc, st, ALL_STYLES[style], lighting=lighting, material=material)


def _script_data(path):
    text = Path(path).read_text(encoding="utf-8")
    ast.parse(text)
    return json.loads(text.split('r"""', 1)[1].split('"""', 1)[0])


def test_presets_are_valid_and_explained():
    assert {"Plastic", "Glossy", "Matte", "Ivory", "Chrome", "Brushed metal"} <= set(MATERIALS)
    for name, m in MATERIALS.items():
        assert m.name == name and MATERIAL_TIPS[name]
        assert all(0.0 <= v <= 1.0 for v in m.values())


def test_material_saves_loads_and_clamps():
    m = MATERIALS["Ivory"]
    assert Material.from_dict(m.to_dict()) == m
    assert Material.from_dict({"name": "x", "metallic": 3, "roughness": -1}).values()[:2] == (1.0, 0.0)
    assert Material.from_dict({"metallic": 1}) is None
    assert material_from_dicts([m.to_dict(), "junk", {"bad": 1}]) == [m]
    assert material_from_dicts("not a list") == []


def test_phong_likeness_orders_the_finishes():
    chrome, brushed = MATERIALS["Chrome"].phong(), MATERIALS["Brushed metal"].phong()
    matte, glossy = MATERIALS["Matte"].phong(), MATERIALS["Glossy"].phong()
    assert chrome["specular_power"] > brushed["specular_power"] > matte["specular_power"]
    assert glossy["specular"] > MATERIALS["Plastic"].phong()["specular"] > matte["specular"]
    assert chrome["diffuse"] < matte["diffuse"]             # a metal's colour is in its highlight
    assert MATERIALS["Glow"].phong(ambient=0.0)["ambient"] > 0.5
    assert MATERIALS["Ivory"].phong(ambient=0.1)["ambient"] > 0.1
    for m in MATERIALS.values():
        kw = m.phong()
        assert 0 <= kw["specular"] <= 1 and 1 <= kw["specular_power"] <= 128 and kw["ambient"] <= 1


def test_metal_highlight_takes_the_colour_and_plastic_stays_white():
    assert MATERIALS["Chrome"].highlight("#ff0000") == pytest.approx((1.0, 0.0, 0.0))
    assert MATERIALS["Plastic"].highlight("#ff0000") == pytest.approx((1.0, 1.0, 1.0))
    assert MATERIALS["Chrome"].highlight(None) == pytest.approx((1.0, 1.0, 1.0))


def test_style_finish_round_trips_to_its_material():
    for style in STYLES.values():
        own = style.own_material
        assert own.metallic == 0 and 0 <= own.roughness <= 1 and 0 <= own.specular <= 1


def test_one_material_for_all_keeps_one_atom_actor():
    st, sc = _scene()
    actors = _draw(sc, st, material=MATERIALS["Glossy"])
    assert {"atoms", "bonds"} <= set(actors) and "atoms1" not in actors
    prop = actors["atoms"].GetProperty()
    assert prop.GetSpecularPower() == pytest.approx(MATERIALS["Glossy"].phong()["specular_power"])


def test_an_element_with_its_own_material_is_drawn_apart():
    st, sc = _scene()
    st.atom_styles["Ti"].material = MATERIALS["Chrome"]
    groups = material_groups(sc, st, MATERIALS["Plastic"])
    syms = sc.atoms.symbols
    assert groups[0][0] == MATERIALS["Plastic"] and set(syms[groups[0][1]]) == {"O"}
    assert groups[1][0] == MATERIALS["Chrome"] and set(syms[groups[1][1]]) == {"Ti"}
    assert groups[1][2] == st.atom_styles["Ti"].color
    assert element_material(st, "O", None) is None and element_material(st, "Ti", None) == MATERIALS["Chrome"]
    actors = _draw(sc, st, material=MATERIALS["Plastic"])
    assert {"atoms", "atoms1", "bonds", "bonds1"} <= set(actors)
    parts = [render.atom_mesh(sc, st, 12, syms == el).n_points for el in ("O", "Ti")]
    assert sum(parts) == render.atom_mesh(sc, st, 12).n_points            # no atom lost or doubled
    halves = [render.bond_mesh(sc, st, 8, syms == el).n_cells for el in ("O", "Ti")]
    assert sum(halves) == render.bond_mesh(sc, st, 8).n_cells and all(halves)
    ti = actors["atoms1"].GetProperty()
    assert np.allclose(ti.GetSpecularColor(), hex_to_rgb(st.atom_styles["Ti"].color), atol=1e-3)


def test_lighting_changes_keep_the_material_ambient():
    st, sc = _scene()
    actors = _draw(sc, st, material=MATERIALS["Wax"])
    render.set_ambient(actors, Lighting((), 0.2))
    want = MATERIALS["Wax"].phong(ambient=0.2)["ambient"]
    assert actors["atoms"].GetProperty().GetAmbient() == pytest.approx(want) and want > 0.2


def test_pencil_style_keeps_its_pencil_with_any_material():
    st, sc = _scene()
    st.atom_styles["Ti"].material = MATERIALS["Chrome"]
    actors = _draw(sc, st, style="Pencil-hatched", material=MATERIALS["Glow"])
    assert "atoms1" not in actors
    assert actors["atoms"].GetProperty().GetAmbient() == pytest.approx(STYLES["Pencil-hatched"].ambient)


def test_blender_script_gets_the_materials(tmp_path):
    st, sc = _scene()
    st.atom_styles["Ti"].material = replace(MATERIALS["Chrome"], roughness=0.3, name="Custom")
    look = BlenderLook.from_style(STUDIO, material=MATERIALS["Ivory"])
    export_bpy_script(sc, st, tmp_path / "s.py", look)
    data = _script_data(tmp_path / "s.py")
    ivory = {p: getattr(MATERIALS["Ivory"], p) for p in MATERIAL_PARAMS}
    assert data["atoms"]["O"]["surface"] == ivory and data["surface"] == ivory
    assert data["atoms"]["Ti"]["surface"]["metallic"] == 1.0 and data["atoms"]["Ti"]["surface"]["roughness"] == 0.3
    assert {b["name"]: b["surface"]["metallic"] for b in data["bonds"]} == {"bond_O": 0.0, "bond_Ti": 1.0}


def test_blender_script_keeps_the_style_finish_without_materials(tmp_path):
    st, sc = _scene()
    export_bpy_script(sc, st, tmp_path / "s.py")
    data = _script_data(tmp_path / "s.py")
    assert data["surface"] is None and all(a["surface"] is None for a in data["atoms"].values())


# ---------- reflections ----------
def test_reflected_room_is_brightest_where_the_light_is():
    from panchromium.view.styles import Light
    img = render.environment_image(Lighting((Light((1.0, 0.0, 0.0), 1.0),), 0.1), ("#000000", "#ffffff"), 64, 32)
    row, col = np.unravel_index(img.sum(-1).argmax(), img.shape[:2])
    assert 14 <= row <= 18 and col in (31, 32)              # +x: level, in the middle of the picture
    assert img[-1].mean() > img[0].mean()                    # bright above, dark below


def test_metals_are_drawn_with_reflections_when_on():
    st, sc = _scene()
    st.atom_styles["Ti"].material = MATERIALS["Chrome"]
    pl = pv.Plotter(off_screen=True, window_size=(160, 120))
    render.Reflections(pl).set(STUDIO.lighting, STUDIO.background)
    assert pl.renderer.GetUseImageBasedLighting()
    actors = render.draw_scene(pl, sc, st, STUDIO, material=MATERIALS["Ivory"], reflections=True)
    assert actors["atoms1"].GetProperty().GetInterpolationAsString() == "Physically based rendering"
    assert actors["atoms"].GetProperty().GetInterpolationAsString() != "Physically based rendering"
    off = _draw(sc, st, material=MATERIALS["Ivory"])
    assert off["atoms1"].GetProperty().GetInterpolationAsString() != "Physically based rendering"
    pencil = render.draw_scene(pl, sc, st, STYLES["Pencil-hatched"], material=MATERIALS["Chrome"], reflections=True)
    assert pencil["atoms"].GetProperty().GetInterpolationAsString() != "Physically based rendering"


# ---------- polyhedron finishes ----------
def _poly_scene(finish, opacity=0.35):
    from panchromium.view.model import PolyStyle
    s = load_cif(str(HERE / "rutile.cif"))
    st = default_settings(s)
    st.poly_styles["Ti"] = PolyStyle(None, opacity, True, finish=finish)
    return st, build_scene(s, st)


def test_poly_finishes_are_explained_and_glass_is_see_through():
    from panchromium.view.styles import DEFAULT_POLY_FINISH, POLY_FINISH_TIPS, POLY_FINISHES
    assert DEFAULT_POLY_FINISH == "Flat" and {"Clear glass", "Tinted glass", "Frosted glass"} <= set(POLY_FINISHES)
    for name, pf in POLY_FINISHES.items():
        assert POLY_FINISH_TIPS[name] and 0 < pf.opacity <= 1 and 4 <= pf.shine <= 160
    glass = [pf for pf in POLY_FINISHES.values() if pf.glass]
    assert all(pf.opacity < POLY_FINISHES["Flat"].opacity for pf in glass)
    assert POLY_FINISHES["Clear glass"].opacity < POLY_FINISHES["Tinted glass"].opacity


def test_glass_polyhedra_draw_far_faces_first_with_their_own_highlight():
    st, sc = _poly_scene("Tinted glass")
    pl = pv.Plotter(off_screen=True, window_size=(160, 120))
    actors = render.draw_scene(pl, sc, st, STUDIO)
    keys = list(actors)
    assert keys.index("polyTi_back") < keys.index("polyTi") and "polyTi_edges" in actors
    assert actors["polyTi_back"].GetProperty().GetFrontfaceCulling()
    assert actors["polyTi"].GetProperty().GetBackfaceCulling()
    assert render.is_glass(actors["polyTi"]) and not render.is_glass(actors["atoms"])
    assert actors["polyTi"].GetProperty().GetOpacity() == pytest.approx(0.35)
    render.set_glass_lights(actors["polyTi"], Lighting((), 0.2))       # no lights: no highlight, no error
    pl.screenshot(return_img=True)                                       # the shader compiles
    pl.close()


def test_flat_and_pencil_polyhedra_stay_one_actor():
    for finish, style in (("Flat", "Studio"), ("Clear glass", "Pencil-hatched"), ("Satin", "Studio")):
        st, sc = _poly_scene(finish)
        actors = _draw(sc, st, style)
        assert "polyTi" in actors and "polyTi_back" not in actors
        assert not render.is_glass(actors["polyTi"])


def test_blender_script_gets_the_poly_finish(tmp_path):
    for finish in ("Flat", "Satin", "Tinted glass"):
        st, sc = _poly_scene(finish)
        export_bpy_script(sc, st, tmp_path / "s.py")
        f = _script_data(tmp_path / "s.py")["polyhedra"]["Ti"]["finish"]
        if finish == "Flat":
            assert f is None
        elif finish == "Satin":
            assert f["glass"] is False and f["surface"]["roughness"] == pytest.approx(0.4)
        else:
            assert f["glass"] and 0 < f["tint"] <= 1 and len(f["edge_rgb"]) == 3


# ---------- single atoms ----------
def test_a_single_atom_gets_its_own_colour_size_and_material():
    from panchromium.view.model import AtomLook, atom_colors, atom_materials, atom_radii, atom_scales
    st, sc = _scene()
    ti = [i for i, el in enumerate(sc.atoms.symbols) if el == "Ti"]
    i = ti[0]
    before = atom_radii(sc, st)[i]
    st.atom_looks[sc.atom_key(i)] = AtomLook("#ff00ff", 1.5, MATERIALS["Chrome"])
    assert atom_colors(sc, st)[i] == "#ff00ff" and atom_colors(sc, st)[ti[1]] == st.atom_styles["Ti"].color
    assert atom_scales(sc, st)[i] == 1.5 and atom_radii(sc, st)[i] == pytest.approx(1.5 * before)
    assert atom_materials(sc, st, MATERIALS["Plastic"])[i] == MATERIALS["Chrome"]
    assert atom_materials(sc, st, MATERIALS["Plastic"])[ti[1]] == MATERIALS["Plastic"]
    groups = material_groups(sc, st, MATERIALS["Plastic"])
    chrome = [g for g in groups if g[0] == MATERIALS["Chrome"]]
    assert len(chrome) == 1 and chrome[0][1].sum() == 1 and chrome[0][1][i] and chrome[0][2] == "#ff00ff"
    assert sum(g[1].sum() for g in groups) == len(sc.atoms.cart)        # every atom in one group
    actors = _draw(sc, st, material=MATERIALS["Plastic"])
    x0, x1 = actors["atoms1"].GetBounds()[:2]                              # the one big chrome atom
    assert x1 - x0 == pytest.approx(2 * 1.5 * st.atom_styles["Ti"].radius, rel=0.02)
    assert not AtomLook() and AtomLook(scale=2.0)


def test_single_atom_looks_go_to_blender(tmp_path):
    from panchromium.view.model import AtomLook
    st, sc = _scene()
    i = next(i for i, el in enumerate(sc.atoms.symbols) if el == "Ti")
    st.atom_looks[sc.atom_key(i)] = AtomLook("#ff0000", 2.0, MATERIALS["Glossy"])
    export_bpy_script(sc, st, tmp_path / "s.py")
    data = _script_data(tmp_path / "s.py")
    own = data["atoms"]["Ti.1"]
    assert len(own["pos"]) == 1 and own["radius"] == pytest.approx(2.0 * st.atom_styles["Ti"].radius)
    assert own["rgb"] == [1.0, 0.0, 0.0] and own["surface"]["coat"] == 1.0
    assert len(data["atoms"]["Ti"]["pos"]) == sum(sc.atoms.symbols == "Ti") - 1
    assert any(b["name"] == "bond_Ti.1" and b["rgb"] == [1.0, 0.0, 0.0] for b in data["bonds"])


def test_own_looks_keep_their_ellipsoids_in_blender(tmp_path):
    from dataclasses import replace
    from panchromium.view.model import AtomLook
    st, sc = _scene("adp_monoclinic.cif")
    st = replace(st, model="ellipsoid")
    el = str(sc.atoms.symbols[0])
    st.atom_looks[sc.atom_key(0)] = AtomLook("#ff0000", 1.0, MATERIALS["Glossy"])
    export_bpy_script(sc, st, tmp_path / "s.py")
    data = _script_data(tmp_path / "s.py")
    for d in data["atoms"].values():
        assert len(d["shape"]) == len(d["pos"])
    assert len(data["atoms"][el + ".1"]["pos"]) == 1


def test_each_style_starts_with_a_ready_made_material():
    assert all(style.default_material in MATERIALS for style in STYLES.values())
    assert STYLES["Shaded"].default_material == "Glossy" and STYLES["Plain-shaded"].default_material == "Matte"


def test_a_bond_of_one_colour_is_one_cylinder_of_one_material():
    """A one-colour bond is one piece from atom to atom (no seam in its middle) and takes the material for all
    atoms and bonds, even when its atoms have materials of their own."""
    st, sc = _scene()
    st.atom_styles["Ti"].material = MATERIALS["Chrome"]
    two = render.bond_pieces(sc, st)
    for r in st.bond_rules:
        r.color = "#c8a45e"
    one = render.bond_pieces(sc, st)
    assert one.whole.all() and not two.whole.any() and len(two.rule) == 2 * len(one.rule)
    groups = render.bond_groups(sc, st, MATERIALS["Plastic"])
    assert [g[0] for g in groups] == [MATERIALS["Plastic"]]
    actors = _draw(sc, st, material=MATERIALS["Plastic"])
    assert "bonds" in actors and "bonds1" not in actors


def test_a_pair_with_its_own_material_is_drawn_apart_and_goes_to_blender(tmp_path):
    st, sc = _scene()
    for r in st.bond_rules:
        r.enabled = {r.a, r.b} == {"O", "Ti"}
    sc = build_scene(sc.structure, st)
    ti_o = next(r for r in st.bond_rules if r.enabled)
    ti_o.color, ti_o.material = "#c8a45e", MATERIALS["Brushed metal"]
    groups = render.bond_groups(sc, st, MATERIALS["Plastic"])
    assert [(g[0], g[2]) for g in groups] == [(MATERIALS["Brushed metal"], "#c8a45e")]   # metal: tinted highlight
    ti_o.color = None                       # two-tone: both halves take the pair's material, each its colour
    groups = render.bond_groups(sc, st, MATERIALS["Plastic"])
    assert [g[0].name for g in groups] == ["Brushed metal"] * 2
    look = BlenderLook.from_style(STUDIO, material=MATERIALS["Plastic"])
    export_bpy_script(sc, st, tmp_path / "s.py", look)
    bonds = _script_data(tmp_path / "s.py")["bonds"]
    assert bonds and all(b["surface"]["metallic"] == 1.0 for b in bonds)
    ti_o.color = "#c8a45e"
    export_bpy_script(sc, st, tmp_path / "t.py", look)
    bonds = _script_data(tmp_path / "t.py")["bonds"]
    assert len(bonds) == len(sc.pairs) and {b["name"] for b in bonds} == {"bond_O-Ti"}   # one cylinder each


def test_two_tone_bond_between_alike_atoms_is_one_cylinder():
    """Ti-Ti in rutile: both halves would have the same colour and material, so it is drawn whole (no seam)."""
    st, sc = _scene()
    for r in st.bond_rules:
        r.enabled = True
    sc = build_scene(sc.structure, st)
    bp = render.bond_pieces(sc, st)
    same = bp.rule == next(n for n, r in enumerate(st.bond_rules) if r.a == r.b == "Ti")
    assert same.any() and bp.whole[same].all() and not bp.whole[~same].any()
    st.atom_looks[sc.atom_key(int(bp.atoms[same][0, 0]))] = __import__(
        "panchromium.view.model", fromlist=["AtomLook"]).AtomLook(material=MATERIALS["Chrome"])
    assert not render.bond_pieces(sc, st).whole.all()       # one Ti in Chrome: its bonds split again


def test_a_single_bond_gets_its_own_material():
    st, sc = _scene()
    key = sc.bond_key(0)
    st.bond_looks[key] = MATERIALS["Chrome"]
    bp = render.bond_pieces(sc, st)
    surf = render.piece_surfaces(sc, st, bp, MATERIALS["Plastic"])
    mine = bp.bond == 0
    assert all(m == MATERIALS["Chrome"] for m, k in zip(surf, mine) if k)
    assert all(m != MATERIALS["Chrome"] for m, k in zip(surf, mine) if not k)
    from panchromium.view.project import decode, encode
    assert decode(json.loads(json.dumps(encode(st)))).bond_looks == {key: MATERIALS["Chrome"]}
