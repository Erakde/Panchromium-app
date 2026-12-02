# SPDX-License-Identifier: MIT
"""View styles: they change how the picture is drawn, never what is in it."""
from pathlib import Path

import numpy as np
import pyvista as pv

from panchromium.core.structure import load_cif
from panchromium.view import render
from panchromium.view.model import build_scene, default_settings
from panchromium.view.retired_styles import CLASSIC, NEON, RETIRED_STYLES, STUDIO
from panchromium.view.styles import (DEFAULT_STYLE, STYLE_RENAMES, STYLES, background_image, formula, plate_text, pretty_formula,
                                     spacegroup_html)

HERE = Path(__file__).parent


def _scene(cif="rutile.cif"):
    s = load_cif(str(HERE / cif))
    st = default_settings(s)
    return s, st, build_scene(s, st)


def test_there_are_the_promised_styles():
    assert set(STYLES) == {"Shaded", "Plain-shaded", "Pencil-hatched"}
    for name in ("Neon", "Studio", "Classic"):                        # kept aside to bring back
        assert name not in STYLES and name in RETIRED_STYLES
    assert set(STYLE_RENAMES.values()) <= set(STYLES)
    assert DEFAULT_STYLE == "Shaded"
    assert all(s.blurb for s in STYLES.values())


def test_styles_come_in_the_menu_order():
    assert list(STYLES) == ["Shaded", "Pencil-hatched", "Plain-shaded"]


def test_shaded_is_the_old_atlas_look():
    style = STYLES["Shaded"]
    assert style.background == ("#0f1a28", "#15243a") and style.pattern == "grid" and style.ssao
    assert style.specular == 0.7 and style.specular_power == 55 and len(style.lights) == 2


def test_space_group_letters_are_italic_numbers_and_symbols_upright():
    assert spacegroup_html("P 42/m n m") == "<i>P</i> 4<sub>2</sub>/<i>m</i> <i>n</i> <i>m</i>"
    assert spacegroup_html("F m -3 m") == "<i>F</i> <i>m</i> <span style='text-decoration:overline'>3</span> <i>m</i>"
    assert spacegroup_html("P 1 21/c 1") == "<i>P</i> 1 2<sub>1</sub>/<i>c</i> 1"


def test_formula_puts_cations_first_and_reduces():
    assert formula(["Ti", "Ti", "O", "O", "O", "O"]) == "TiO2"
    assert formula(["Cl", "Na"] * 4) == "NaCl"
    assert formula(["O", "Si", "O"] * 3) == "SiO2"
    assert formula(["H", "C", "O", "C", "H", "H", "H", "H", "H"]) == "C2H6O"    # Hill order with carbon
    assert pretty_formula(["Ti", "O", "O"]) == "TiO₂"
    assert formula([]) == ""


def test_background_image_has_gradient_and_pattern():
    img = background_image(STYLES["Shaded"], 200, 100, step=20)
    assert img.shape == (100, 200, 3) and img.dtype == np.uint8
    plain = background_image(CLASSIC, 200, 100)
    assert plain[0].mean() > plain[-1].mean()          # lighter at the top
    assert not np.array_equal(img[0], img[1])          # a grid line on row 0 and not on row 1


def test_no_style_in_use_has_captions():
    for style in STYLES.values():
        assert style.plate is None
        assert plate_text(style, "x", ["Na"], "P1", 1, 0, (1, 1, 1)) == []
    lines = plate_text(NEON, "rutile", ["Ti", "O", "O"], "P 42/m n m", 6, 6, (1, 1, 2))   # kept for the retired style
    joined = " ".join(t.text for t in lines)
    assert "RUTILE" in joined and "TiO₂" in joined and "P 42/m n m" in joined and "1 × 1 × 2" in joined


def test_plain_shaded_is_flat_and_outlined():
    style = STYLES["Plain-shaded"]
    assert style.ambient > style.diffuse and style.specular == 0
    assert style.outline and not style.ssao and style.pattern is None


def test_every_style_draws_the_same_atoms_and_bonds():
    s, st, sc = _scene()
    counts = set()
    for style in (*STYLES.values(), *RETIRED_STYLES.values()):
        pl = pv.Plotter(off_screen=True, window_size=(200, 150))
        render.apply_look(pl, style, occlusion_radius=render.occlusion_radius(sc, st))
        actors = render.draw_scene(pl, sc, st, style)
        assert {"atoms", "bonds", "cell"} <= set(actors)
        assert ("atoms_outline" in actors) == bool(style.outline)
        uniforms = actors["atoms"].GetShaderProperty().GetFragmentCustomUniforms()
        assert uniforms.GetNumberOfUniforms() == (4 if style.shader == "pencil" else 0)
        texts = plate_text(style, s.name, s.symbols, s.spacegroup, len(sc.atoms.cart), len(sc.pairs), st.grid)
        assert len(render.add_plate(pl, texts, scale=2)) == len(texts)
        img = pl.screenshot()
        assert img.std() > 0                       # something was drawn
        pl.close()
        counts.add((len(sc.atoms.cart), len(sc.pairs)))
    assert len(counts) == 1


def test_paper_background_is_grainy_and_repeatable():
    a = background_image(STYLES["Pencil-hatched"], 120, 80)
    assert a.std() > 0 and np.array_equal(a, background_image(STYLES["Pencil-hatched"], 120, 80))


def test_hull_is_outside_the_mesh():
    _, st, sc = _scene()
    mesh = render.atom_mesh(sc, st, 10)
    h = render.hull(mesh, 0.1)
    assert h.n_points == mesh.n_points
    centre = mesh.points.mean(0)
    assert np.linalg.norm(h.points - centre, axis=1).mean() > np.linalg.norm(mesh.points - centre, axis=1).mean()
    w = render.wobbly(mesh, 0.1)
    gap = np.linalg.norm(w.points - mesh.points, axis=1)
    assert gap.min() > 0 and gap.max() > 1.5 * gap.min()       # always outside, but not evenly


def test_outline_width_zero_draws_no_contour():
    from dataclasses import replace
    s, st, sc = _scene()
    for width, expected in ((0.0, False), (0.05, True)):
        style = replace(STYLES["Plain-shaded"], outline_width=width)
        pl = pv.Plotter(off_screen=True, window_size=(200, 150))
        render.apply_look(pl, style)
        actors = render.draw_scene(pl, sc, st, style)
        assert ("atoms_outline" in actors) == expected
        pl.close()


def test_contour_goes_to_blender_unless_its_width_is_zero():
    from dataclasses import replace

    from panchromium.export.blender import BlenderLook, look_data
    plain = STYLES["Plain-shaded"]
    data = look_data(BlenderLook.from_style(replace(plain, outline_width=0.04)))
    assert data["outline"]["width"] == 0.04 and len(data["outline"]["rgb"]) == 3
    assert look_data(BlenderLook.from_style(replace(plain, outline_width=0.0)))["outline"] is None
    assert look_data(BlenderLook.from_style(STUDIO))["outline"] is None


def test_contour_grows_outward_on_mirrored_ellipsoids():
    from dataclasses import replace

    from panchromium.view.model import atom_shapes
    s = load_cif(str(HERE / "adp_monoclinic.cif"))
    st = replace(default_settings(s), model="ellipsoid")
    sc = build_scene(s, st)
    assert (np.linalg.det(atom_shapes(sc, st)) < 0).any()          # the Fe ellipsoids' axes come out mirrored
    meshes = [render.atom_mesh(sc, st, 16)] + [m for m, _ in render.partial_meshes(sc, st, 16)]
    for m in meshes:
        t = m.triangulate()
        out = np.einsum("ij,ij->i", render.hull(m, 0.05).points - t.points, t.point_data["Normals"])
        assert (out > 0).all()                                       # never into the atom, where it would vanish


def test_contour_colour_can_be_grey_or_a_shade_of_the_object():
    from dataclasses import replace

    from panchromium.export.blender import BlenderLook, look_data
    plain = STYLES["Plain-shaded"]
    red = (1.0, 0.0, 0.0)
    assert np.allclose(plain.contour_rgb(red), [0x1f / 255, 0x29 / 255, 0x37 / 255])        # the style's own
    assert np.allclose(replace(plain, outline_mode="gray", outline_shade=0.5).contour_rgb(red), 0.5)
    assert np.allclose(replace(plain, outline_mode="object", outline_shade=0.4).contour_rgb(red), [0.4, 0, 0])
    s, st, sc = _scene()
    style = replace(plain, outline_mode="object", outline_shade=0.5)
    pl = pv.Plotter(off_screen=True, window_size=(200, 150))
    render.apply_look(pl, style)
    actors = render.draw_scene(pl, sc, st, style)
    def rgb(actor):
        actor.mapper.Update()
        return pv.wrap(actor.mapper.GetInputDataObject(0, 0)).point_data["rgb"].astype(float)
    atoms, ink = rgb(actors["atoms"]), rgb(actors["atoms_outline"])
    assert np.allclose(ink, atoms * 0.5, atol=1)                     # every atom outlined in its own darker shade
    pl.close()
    data = look_data(BlenderLook.from_style(replace(plain, outline_mode="gray", outline_shade=1.0)))["outline"]
    assert data["mode"] == "gray" and np.allclose(data["gray"], 1.0)


def test_occlusion_bias_clears_the_depth_steps_of_a_far_camera():
    # 16-bit floats hold 11 significant bits: 0.125 Å steps between 128 and 256 Å from the camera
    assert render.depth_step(200.0) == 0.125 and render.depth_step(20.0) == 2.0 ** -6
    radius, bias = render.occlusion_fit(0.6, 20.0)          # a near camera keeps the usual look
    assert (radius, bias) == (0.6, render.OCCLUSION_BIAS * 0.6)
    radius, bias = render.occlusion_fit(0.2, 200.0)         # Ethylene with a long camera distance: no rings
    assert bias > render.depth_step(200.0) and radius >= render.OCCLUSION_REACH * bias


def test_occlusion_follows_the_camera():
    s, st, sc = _scene("ethylene_cod.cif")
    pl = pv.Plotter(off_screen=True, window_size=(200, 150))
    render.apply_look(pl, STYLES["Shaded"], occlusion_radius=render.occlusion_radius(sc, st))
    render.draw_scene(pl, sc, st, STYLES["Shaded"])
    ssao = pl.renderer._render_passes._ssao_pass
    pl.camera.position = (0, 0, 200)
    pl.camera.focal_point = (0, 0, 0)
    pl.screenshot()                          # a frame drawn from there
    assert ssao.GetBias() > render.depth_step(150.0)
    pl.close()
