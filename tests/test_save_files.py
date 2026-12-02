"""Picture files (.pchr), style files and looks, the PNG plan, and the unit cell's own material."""
import json
from pathlib import Path

import numpy as np
import pytest

from panchromium.core.structure import load_cif
from panchromium.gui import looks
from panchromium.gui.image_dialog import plan_image, to_pixels
from panchromium.gui.picture_area import MARGIN, PictureSize, fit_rect
from panchromium.view.model import (AtomLook, CellStyle, ItemSet, PolyStyle, build_scene, default_settings)
from panchromium.view.project import decode, encode, load_picture, save_picture
from panchromium.view.styles import MATERIALS, STYLES, Lighting

DATA = Path(__file__).parent


def _picture():
    s = load_cif(DATA / "rutile.cif")
    st = default_settings(s)
    sc = build_scene(s, st)
    st.picture = frozenset(sc.atom_key(i) for i in range(len(sc.atoms.cart)))
    st.edits = ItemSet(bonds=frozenset([sc.bond_key(0)]))
    st.atom_styles["Ti"].color = "#123456"
    st.atom_looks[sc.atom_key(0)] = AtomLook(color="#ff0000", scale=1.5, material=MATERIALS["Chrome"])
    st.poly_styles["Ti"] = PolyStyle(ligands={"O"}, finish="Clear glass", opacity=0.3)
    st.cell_style = CellStyle(shape="square", material=MATERIALS["Matte"])
    return s, st


def test_settings_survive_encoding():
    _, st = _picture()
    back = decode(json.loads(json.dumps(encode(st))))
    assert back == st


def test_unknown_class_is_refused():
    with pytest.raises(ValueError):
        decode({"__dc__": "Popen", "args": "x"})


def test_picture_file_round_trip_with_added_atom(tmp_path):
    s, st = _picture()
    s2 = s.with_atom("Fe", (0.1, 0.2, 0.3))
    text = (DATA / "rutile.cif").read_text(encoding="utf-8")
    p = tmp_path / "pic.pchr"
    save_picture(p, text, "rutile.cif", s2, st, {"base": "Shaded"}, {"perspective": True})
    data = load_picture(p)
    back = data["structure"]
    assert len(back.frac) == len(s2.frac) and back.added.sum() == s2.added.sum() > 0
    assert np.allclose(back.frac, s2.frac) and back.labels == s2.labels
    assert list(back.asym_atoms) == list(s2.asym_atoms)
    assert data["settings"] == st and data["cif_name"] == "rutile.cif"
    assert data["view"] == {"perspective": True}
    # the same picture comes out of it
    assert np.allclose(build_scene(back, data["settings"]).atoms.cart, build_scene(s2, st).atoms.cart)


def test_picture_file_reads_in_a_text_editor(tmp_path):
    s, st = _picture()
    text = (DATA / "rutile.cif").read_text(encoding="utf-8").replace("\n", "\r\n")    # a Windows CIF
    p = tmp_path / "pic.pchr"
    save_picture(p, text, "rutile.cif", s, st, {"base": "Shaded"}, {"position": [1.0, 2.0, 3.0]})
    raw = p.read_text(encoding="utf-8")
    assert r"\n" not in raw and r"\r" not in raw         # no escaped line breaks anywhere
    lines = raw.splitlines()
    assert len(lines) > 50 and max(len(x) for x in lines) < 200
    assert '    "_cell_length_a 4.594",' in lines                # each CIF line on a line of its own
    assert '"position": [1.0, 2.0, 3.0]' in raw                # short lists stay on one line
    data = load_picture(p)
    assert data["settings"] == st and len(data["structure"].frac) == len(s.frac)


def test_old_one_line_picture_files_still_open(tmp_path):
    s, st = _picture()
    text = (DATA / "rutile.cif").read_text(encoding="utf-8")
    p = tmp_path / "old.pchr"
    p.write_text(json.dumps({"format": "panchromium-picture", "version": 1, "cif_name": "rutile.cif", "cif": text,
                             "added": {}, "settings": encode(st), "look": None, "view": None}), encoding="utf-8")
    data = load_picture(p)
    assert data["cif"] == text and data["settings"] == st


def test_other_files_are_not_pictures(tmp_path):
    p = tmp_path / "x.pchr"
    p.write_text("{\"format\": \"something\"}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_picture(p)


class FakePrefs(dict):
    def setValue(self, k, v):  # noqa: N802
        self[k] = v

    def remove(self, k):
        self.pop(k, None)


def test_look_cleaning_and_writing():
    base = STYLES["Shaded"]
    look = looks.clean({"base": "Shaded", "occlusion": not base.ssao, "outline_width": 99,
                        "fog": {"on": True, "reference": "nowhere"}})
    assert look["outline_width"] <= 1 and look["fog"]["reference"] == "front"
    assert looks.clean({"base": "No such style"}) is None
    prefs = FakePrefs()
    looks.write_prefs(prefs, look)
    assert prefs["view/occlusion/Shaded"] == (not base.ssao)
    assert "view/lights/Shaded" not in prefs          # the style's own lights: nothing written
    assert prefs["view/fog"] is True
    lit = Lighting.from_json(look["lighting"])
    assert lit == base.lighting


def test_style_file_round_trip():
    look = looks.clean({"base": "Pencil-hatched", "density": 0.8})
    name, back = looks.read_style_file(looks.style_file_text("Mine", look))
    assert name == "Mine" and back == look
    with pytest.raises(ValueError):
        looks.read_style_file("{}")
    assert looks.looks_from_json(looks.looks_to_json({"Mine": look})) == {"Mine": look}


def test_restore_all_covers_every_style():
    keys = looks.all_keys()
    for s in STYLES:
        assert f"view/lights/{s}" in keys and f"view/material/{s}" in keys and f"view/occlusion/{s}" in keys


def test_png_plan_fit_window_and_picture_size():
    p = plan_image(1000, 500, None, 17, "cm", 300)              # Fit window: the height follows the view
    assert p.width == to_pixels(17, "cm", 300) == 2008 and p.height == 1004
    assert p.scale * 1000 >= 1.5 * p.width          # drawn larger, then scaled down
    q = plan_image(500, 500, PictureSize(1000, 1000, "px"), 0, "cm", 300)   # the size comes from the picture
    assert (q.width, q.height) == (1000, 1000)
    r = plan_image(900, 300, PictureSize(6, 2, "in"), 0, "cm", 600)
    assert (r.width, r.height) == (3600, 1200)


def test_picture_size_text_and_shape():
    s = PictureSize(17, 12, "cm")
    assert PictureSize.from_text(s.to_text()) == s and s.label() == "17 × 12 cm"
    assert PictureSize.from_text("") is None and PictureSize.from_text("1 2 furlongs") is None
    r = fit_rect(1000, 600, 1.0)                     # a square in a wide window: full height bar the margin
    assert r.width() == r.height() == 600 - 2 * MARGIN and r.center().x() in (499, 500)
    r = fit_rect(400, 1000, 2.0)                     # wide in a tall window
    assert r.width() == 400 - 2 * MARGIN and r.height() == (400 - 2 * MARGIN) // 2
    assert fit_rect(800, 600, None).size().toTuple() == (800, 600)


def test_cell_material_reaches_blender(tmp_path):
    from panchromium.export.blender import export_bpy_script
    s, st = _picture()
    sc = build_scene(s, st)
    p = tmp_path / "x.py"
    export_bpy_script(sc, st, p)
    data = p.read_text(encoding="utf-8")
    assert '"cell_surface": {"metallic": 0.0, "roughness": 0.9' in data


def _overlay_plotter():
    import pyvista as pv
    from panchromium.view import render
    s = load_cif(DATA / "rutile.cif")
    st = default_settings(s)
    st.show_axes = st.show_legend = True
    style = STYLES["Plain-shaded"]
    pl = pv.Plotter(off_screen=True, window_size=(400, 300))
    pl.enable_parallel_projection()
    render.apply_look(pl, style)
    render.draw_scene(pl, build_scene(s, st), st, style, style.line_color)
    pl.view_vector((1, 0.3, 0.2), viewup=(0, 0, 1))
    pl.reset_camera()
    return pl


def _corners(img):
    """The bottom left (axes) and top right (legend) corners of a picture, shrunk to 400 × 300."""
    from PIL import Image
    small = np.asarray(Image.fromarray(img).resize((400, 300), Image.LANCZOS)).astype(float)
    return small[200:, :120], small[:110, 300:]


def test_axes_and_legend_keep_their_place_in_a_large_png():
    from panchromium.view import render
    pl = _overlay_plotter()
    plain = _corners(pl.screenshot(None, return_img=True))
    render.set_overlay_scale(pl, 3)
    big = _corners(pl.screenshot(None, return_img=True, scale=3))
    render.set_overlay_scale(pl, 1)
    for a, b in zip(plain, big):
        assert np.abs(a - b).mean() < 6         # was 20+ when VTK's tiles moved the marker and lost the legend
    pl.render()
    assert np.abs(_corners(pl.screenshot(None, return_img=True))[0] - plain[0]).mean() < 1    # the view is back
    pl.close()


def test_blender_cell_bars_match_the_view(tmp_path):
    """Round and square bars go to Blender as the view's own mesh (with corner joints), in the view's line
    colour, also in a slanted (monoclinic) cell; lines and dashes stay thin tubes."""
    from panchromium.export.blender import BlenderLook, export_bpy_script
    style = STYLES["Shaded"]
    look = BlenderLook.from_style(style, style.lighting, style.background, None, True, None, False, "#cbd5e1")
    for cif in ("NaCl.cif", "adp_monoclinic.cif"):
        s = load_cif(DATA / cif)
        st = default_settings(s)
        sc = build_scene(s, st)
        for shape in ("cylinder", "square", "line"):
            st.cell_style = CellStyle(shape=shape)
            p = tmp_path / f"{shape}.py"
            export_bpy_script(sc, st, p, look)
            text = p.read_text(encoding="utf-8")
            data = json.loads(text.split('r"""', 1)[1].split('"""', 1)[0])
            assert (data["cell_mesh"] is not None) == (shape != "line"), (cif, shape)
            assert data["cell_rgb"][0] > 0.5                     # the view's pale line colour, not dark grey
            if shape == "square":
                assert len(data["cell_mesh"]["faces"]) > 144      # the bars and the corner blocks


def test_cell_casts_no_shadow_by_default(tmp_path):
    from panchromium.export.blender import export_bpy_script
    s = load_cif(DATA / "NaCl.cif")
    st = default_settings(s)
    assert st.cell_style.shadows is False
    sc = build_scene(s, st)
    for on in (False, True):
        st.cell_style = CellStyle(shadows=on)
        p = tmp_path / "x.py"
        export_bpy_script(sc, st, p)
        text = p.read_text(encoding="utf-8")
        assert json.loads(text.split('r"""', 1)[1].split('"""', 1)[0])["cell_shadows"] is on
        assert "cell_obj.visible_shadow = False" in text
