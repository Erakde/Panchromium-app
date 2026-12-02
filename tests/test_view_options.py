# SPDX-License-Identifier: MIT
"""Fog, the unit-cell look, and polyhedra that take their centre atom's colour."""
from pathlib import Path

import numpy as np
import pyvista as pv
import pytest

from panchromium.core.elements import hex_to_rgb
from panchromium.core.structure import load_cif
from panchromium.export.blender import export_bpy_script
from panchromium.view import render
from panchromium.view.model import (AXES_HOME, AXIS_COLORS, CELL_SHAPES, LEGEND_HOME, AxesStyle, LegendStyle, PolyStyle, build_scene,
                                     default_settings, legend_entries, poly_color)
from panchromium.view.styles import STYLES
from panchromium.view.retired_styles import CLASSIC, NEON, RETIRED_STYLES, STUDIO

HERE = Path(__file__).parent
ALL_STYLES = {**STYLES, **RETIRED_STYLES}   # the tests still draw with retired styles


def _scene(cif="rutile.cif", **kw):
    s = load_cif(str(HERE / cif))
    st = default_settings(s)
    for k, v in kw.items():
        setattr(st, k, v)
    return s, st, build_scene(s, st)


def _draw(sc, st, style="Classic", fog=0.0, size=(240, 200)):
    style = ALL_STYLES[style] if isinstance(style, str) else style
    pl = pv.Plotter(off_screen=True, window_size=size)
    render.apply_look(pl, style)
    f = render.Fog(pl, fog)
    f.colors = style.background
    actors = render.draw_scene(pl, sc, st, style, fog=f)
    pl.camera_position = "iso"
    pl.reset_camera()
    return pl, f, actors


# ---------- polyhedra colour ----------
def test_polyhedra_take_the_centre_atom_colour_until_given_one():
    _, st, _ = _scene()
    st.poly_styles["Ti"] = PolyStyle()
    assert poly_color(st, "Ti") == st.atom_styles["Ti"].color
    st.atom_styles["Ti"].color = "#123456"
    assert poly_color(st, "Ti") == "#123456"            # follows the atom
    st.poly_styles["Ti"].color = "#abcdef"
    st.atom_styles["Ti"].color = "#654321"
    assert poly_color(st, "Ti") == "#abcdef"            # a chosen colour stays


def test_drawn_and_exported_polyhedra_use_the_atom_colour(tmp_path):
    s, st, _ = _scene()
    st.poly_styles["Ti"] = PolyStyle()
    st.atom_styles["Ti"].color = "#ff8800"
    sc = build_scene(s, st)
    pl, _, actors = _draw(sc, st)
    assert np.allclose(actors["polyTi"].GetProperty().GetColor(), hex_to_rgb("#ff8800"), atol=1e-3)
    pl.close()
    out = tmp_path / "x.py"
    export_bpy_script(sc, st, out)
    assert '"rgb": [1.0, 0.2462, 0.0]' in out.read_text(encoding="utf-8")   # #ff8800 in linear light


# ---------- unit cell ----------
def test_dashed_cell_starts_and_ends_on_the_corners():
    _, _, sc = _scene()
    m = render.dashed_cell_mesh(sc, dash=0.3, gap=0.2)
    corners = render.cell_corners(sc)
    assert m.n_lines > 12 * 5                       # rutile's edges are ~3-4.6 Å: several dashes each
    ends = m.points
    for c in corners:
        assert np.linalg.norm(ends - c, axis=1).min() < 1e-9
    seg = np.linalg.norm(ends[1::2] - ends[0::2], axis=1)
    assert seg.max() < 0.4                          # dashes, not lines


@pytest.mark.parametrize("shape", ["cylinder", "square"])
def test_solid_cell_bars_have_the_asked_thickness(shape):
    _, _, sc = _scene()
    m = render.solid_cell_mesh(sc, shape, radius=0.1)
    lo, hi = render.cell_corners(sc).min(0), render.cell_corners(sc).max(0)
    assert np.allclose(m.bounds[0::2], lo - 0.1, atol=1e-6)
    assert np.allclose(m.bounds[1::2], hi + 0.1, atol=1e-6)
    if shape == "square":
        assert m.n_cells == 12 * 6


@pytest.mark.parametrize("shape", CELL_SHAPES)
def test_every_cell_shape_draws_with_its_colour_and_width(shape):
    _, st, sc = _scene()
    st.cell_style.shape, st.cell_style.color, st.cell_style.width = shape, "#00ff00", 5.0
    pl, _, actors = _draw(sc, st, NEON)
    prop = actors["cell"].GetProperty()
    assert np.allclose(prop.GetColor(), (0, 1, 0))
    if st.cell_style.solid:
        assert "cell_glow0" not in actors           # the glow is for lines
    else:
        assert prop.GetLineWidth() == pytest.approx(5.0) and "cell_glow0" in actors
    assert pl.screenshot().std() > 0
    pl.close()


def test_cell_follows_the_style_line_colour_by_default():
    _, st, sc = _scene()
    assert st.cell_style.shape == "cylinder"         # the default cell is round bars
    st.cell_style.shape = "line"                     # screen lines also take the style's width
    pl, _, actors = _draw(sc, st, NEON)
    assert np.allclose(actors["cell"].GetProperty().GetColor(), hex_to_rgb(NEON.line_color), atol=1e-3)
    assert actors["cell"].GetProperty().GetLineWidth() == pytest.approx(NEON.line_width)
    pl.close()


def test_export_uses_the_cell_look(tmp_path):
    s, st, sc = _scene()
    st.cell_style.shape, st.cell_style.radius, st.cell_style.color = "square", 0.07, "#ffffff"
    out = tmp_path / "x.py"
    export_bpy_script(sc, st, out)
    text = out.read_text(encoding="utf-8")
    assert '"cell_radius": 0.07' in text and '"cell_square": true' in text and '"cell_rgb": [1.0, 1.0, 1.0]' in text


# ---------- axes ----------
def _marker(pl):
    return pl._axes_marker[0] if getattr(pl, "_axes_marker", None) else None


def test_axes_are_on_by_default_and_not_in_the_crystal():
    _, st, sc = _scene()
    assert st.show_axes
    st.show_axes = False
    pl, _, actors = _draw(sc, st)
    assert _marker(pl) is None and not any("axis" in k for k in actors)
    st.show_axes = True
    pl2, _, actors2 = _draw(sc, st)
    assert _marker(pl2) is not None and set(actors2) == set(actors)     # a marker of its own, not an actor of the scene
    pl.close(), pl2.close()


def test_default_axes_are_grey_rounded_labelled_and_equal():
    ax = AxesStyle()
    assert ax.shared and ax.color == "#808080" and ax.head == "round" and ax.labels
    assert (ax.font_family, ax.bold, ax.italic) == ("Arial", True, True) and (ax.x, ax.y) == AXES_HOME == (0.10, 0.10)
    assert (ax.size, ax.thickness, ax.label_size, ax.label_gap) == (200.0, 8.0, 38.0, 5.0)
    assert ax.arrow_colors == ("#808080",) * 3 and ax.arrow_scales == (1.0,) * 3
    ax.shared, ax.colors, ax.scales = False, AXIS_COLORS, (1, 0.5, 1)
    assert ax.arrow_colors == AXIS_COLORS and ax.arrow_scales == (1, 0.5, 1)


@pytest.mark.parametrize("head", ["none", "cone", "round"])
def test_axes_arrows_run_along_the_lattice(head):
    s, st, sc = _scene()
    st.axes_style.head = head
    for m, vec in zip(render.axes_meshes(s.lattice, st.axes_style), s.lattice):
        d = vec / np.linalg.norm(vec)
        along = m.points @ d
        assert along.min() >= -0.1 and along.max() == pytest.approx(1.0, abs=1e-2)      # every head ends exactly at the tip


@pytest.mark.parametrize("x, y", [(0.1, 0.15), (0.9, 0.85), (0.0, 1.0), (0.5, 0.5)])
def test_axes_sit_where_x_and_y_say_whatever_the_window(x, y):
    ax = AxesStyle(x=x, y=y, size=200)
    for window in ((500, 400), (300, 600), (1600, 900)):
        x0, y0, x1, y1 = render.axes_viewport(window, ax)
        assert (x1 - x0) * window[0] == pytest.approx((y1 - y0) * window[1]) == pytest.approx(200)   # px: not a share of the window
        assert (x0 + x1) / 2 == pytest.approx(x) and (y0 + y1) / 2 == pytest.approx(y)    # the centre is where it is put


def test_axes_size_follows_the_display_scaling_only():
    ax = AxesStyle(size=200)
    side = lambda window, dpr: (lambda v: (v[2] - v[0]) * window[0])(render.axes_viewport(window, ax, dpr))
    assert side((500, 400), 1.0) == pytest.approx(side((1920, 1080), 1.0))        # a bigger window: same marker
    assert side((1000, 800), 2.0) == pytest.approx(2 * side((500, 400), 1.0))     # a 2x display: twice the pixels


def test_axes_size_in_pixels_holds_while_the_window_changes():
    _, st, sc = _scene()
    st.show_axes = True
    st.axes_style.size, st.axes_style.x, st.axes_style.y = 100, 0.5, 0.5
    pl, _, _ = _draw(sc, st, size=(400, 400))
    cam = _marker(pl).GetActiveCamera()
    for size in ((400, 400), (800, 600), (300, 900)):
        pl.window_size = size
        pl.screenshot()                      # draws, so the marker lays itself out for this window
        w, h = pl.render_window.GetSize()
        # the camera sees h/2 px as `parallel scale` arrow lengths; an arrow length is always 100/(2*reach) px
        assert cam.GetParallelScale() * (100 / (2 * render.GIZMO_REACH)) == pytest.approx(h / 2, rel=1e-6)
    pl.close()


def test_axes_thickness_is_in_pixels_and_does_not_follow_the_size():
    s, _, _ = _scene()
    d = s.lattice[0] / np.linalg.norm(s.lattice[0])

    def radius_px(ax):
        m = render.axes_meshes(s.lattice, ax)[0]
        across = np.linalg.norm(m.points - np.outer(m.points @ d, d), axis=1).max()     # in arrow lengths
        return across * ax.size / (2 * render.GIZMO_REACH)
    assert radius_px(AxesStyle(thickness=10, size=200)) == pytest.approx(5, rel=1e-6)
    assert radius_px(AxesStyle(thickness=10, size=400)) == pytest.approx(5, rel=1e-6)    # a bigger marker, same bars
    assert radius_px(AxesStyle(thickness=20, size=200)) == pytest.approx(10, rel=1e-6)


def test_rounded_end_is_a_half_sphere_of_the_bars_radius():
    s, _, _ = _scene()
    ax = AxesStyle(head="round", thickness=20, size=200)
    r = 20 * render.GIZMO_REACH / 200
    m = render.axes_meshes(s.lattice, ax)[0]
    d = s.lattice[0] / np.linalg.norm(s.lattice[0])
    assert (m.points @ d).max() == pytest.approx(1.0, abs=1e-3)           # the cap ends at the tip, no longer
    cap = m.points[m.points @ d > 1 - r * 0.9]
    assert np.linalg.norm(cap - np.outer(cap @ d, d), axis=1).max() <= r + 1e-6      # and is no wider than the bar


def test_label_distance_brings_labels_closer():
    far = render.axes_label_offset(40, 69, 20)
    near = render.axes_label_offset(40, 69, 0)
    assert 0 < near < far and far - near == pytest.approx(20 / 69)


def test_crowded_axis_labels_are_pushed_apart():
    s, st, _ = _scene()
    right, up = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    lat = np.array([[1.0, 0, 0.05], [0, 1.0, 0], [1.0, 0.0, -0.05]])     # a and c nearly on top of each other on the screen
    gap = 0.4
    places = render.axes_label_places(lat, st.axes_style, right, up, 0.2, gap)
    flat = np.array([[p @ right, p @ up] for p in places])
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.linalg.norm(flat[i] - flat[j]) >= gap * 0.95
    same = render.axes_label_places(lat, st.axes_style, right, up, 0.2, 0.0)
    assert np.linalg.norm(same[0] - same[2]) < gap                       # without the push they collide


def test_axes_can_leave_the_window_and_still_draw():
    _, st, sc = _scene()
    st.show_axes, st.axes_style.x, st.axes_style.y = True, -0.3, 1.4
    assert render.axes_viewport((500, 400), st.axes_style)[0] < 0
    pl, _, _ = _draw(sc, st)
    assert pl.screenshot().std() > 0
    pl.close()


@pytest.mark.parametrize("seed", range(8))
def test_axis_labels_never_lie_on_their_own_bar(seed):
    s, st, _ = _scene()
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    right, up = q[:, 0], q[:, 1]                      # a random way of looking at the crystal
    offset = render.axes_label_offset(14, 40, 2)
    tips = render.axes_directions(s.lattice, st.axes_style)
    for tip, place in zip(tips, render.axes_label_places(s.lattice, st.axes_style, right, up, offset)):
        bar, label = np.array([tip @ right, tip @ up]), np.array([place @ right, place @ up])
        if np.linalg.norm(bar) > 1e-3:
            assert np.linalg.norm(label) == pytest.approx(np.linalg.norm(bar) + offset, rel=1e-6)   # straight past the tip
            assert label @ bar > 0
        else:
            assert np.linalg.norm(label - bar) == pytest.approx(offset)       # end-on arrow: beside the dot


def test_axes_font_is_chosen_and_reaches_the_labels():
    ax = AxesStyle(font_family="Courier", bold=True, italic=False)
    from vtkmodules.vtkRenderingCore import vtkTextProperty
    p = vtkTextProperty()
    render._style_label_font(p, ax)
    assert p.GetFontFamily() == 4 or (p.GetBold() and not p.GetItalic())    # a font file, or VTK's own bold Courier
    assert render.label_font_file("no such font family anywhere", False, False) is None


def test_axes_size_and_font_size_are_separate():
    ax = AxesStyle()
    box = render.axes_viewport((900, 700), ax)
    ax.label_size *= 2
    assert render.axes_viewport((900, 700), ax) == box           # the font does not change the marker


def test_axes_stay_put_while_the_camera_turns():
    _, st, sc = _scene()
    st.show_axes = True
    pl, _, _ = _draw(sc, st)
    ren = _marker(pl)
    before = ren.GetViewport()
    pl.camera_position = [(10, -3, 2), (0, 0, 0), (0, 0, 1)]
    pl.render()
    assert ren.GetViewport() == before
    look = np.array(ren.GetActiveCamera().GetPosition())
    assert look / np.linalg.norm(look) == pytest.approx(np.array([10, -3, 2]) / np.linalg.norm([10, -3, 2]), abs=1e-6)
    st.show_axes = False
    render.draw_scene(pl, sc, st, CLASSIC)
    assert _marker(pl) is None
    pl.close()


def test_export_carries_the_axes(tmp_path):
    _, st, sc = _scene()
    out = tmp_path / "x.py"
    st.show_axes = False
    export_bpy_script(sc, st, out)
    assert '"axes": null' in out.read_text(encoding="utf-8")
    st.show_axes, st.axes_style.x = True, 0.75
    export_bpy_script(sc, st, out)
    text = out.read_text(encoding="utf-8")
    assert '"x": 0.75' in text and '"arrows": [{"verts"' in text and '"labels": [{"tip"' in text
    # the marker is soft matte whatever the atoms' material, and stays out of shadows and reflections
    # (marker_only: twice for the axes' arrows and labels, twice for the legend's balls and symbols)
    assert 'surf=MATTE))' in text and text.count('        marker_only(o)') == 4 and '"visible_shadow"' in text


# ---------- fog ----------
def test_fog_off_leaves_the_shaders_alone():
    _, st, sc = _scene(grid=(2, 2, 2))
    pl, _, actors = _draw(sc, st, fog=0.0)
    assert all(a.GetShaderProperty().GetFragmentCustomUniforms().GetNumberOfUniforms() == 0 for a in actors.values())
    pl.close()


def test_fog_fades_the_back_towards_the_background():
    _, st, sc = _scene(grid=(3, 3, 3))
    clear, _, _ = _draw(sc, st, fog=0.0)
    a = clear.screenshot().astype(float)
    clear.close()
    pl, fog, actors = _draw(sc, st, fog=1.0)
    assert all(a_.GetShaderProperty().GetFragmentCustomUniforms().GetNumberOfUniforms() > 0
               for a_ in actors.values())
    b = pl.screenshot().astype(float)
    bg = np.array(hex_to_rgb(CLASSIC.background[0])) * 255
    drawn = np.abs(a - a[0, 0]).sum(-1) > 30         # pixels with something on them
    assert np.abs(b - bg).sum(-1)[drawn].mean() < np.abs(a - bg).sum(-1)[drawn].mean()   # closer to background
    fog.strength = 0.1                               # a new strength needs no redraw
    pl.render()
    c = pl.screenshot().astype(float)
    assert np.abs(c - a).mean() < np.abs(b - a).mean()
    pl.close()


def test_fog_moves_with_its_reference_offset_and_length():
    _, st, sc = _scene(grid=(2, 2, 2))
    pl, fog, _ = _draw(sc, st, fog=0.8)
    fog.reference, fog.offset, fog.length = "front", 0.0, 1.0
    front, back, amount = fog.span()                 # from the front to the back of the crystal
    assert amount == pytest.approx(0.8) and back > front
    depth = back - front
    fog.reference = "centre"
    assert fog.span()[0] == pytest.approx(front + depth / 2)
    fog.offset = -0.25                               # forwards, towards the viewer
    assert fog.span()[0] == pytest.approx(front + depth / 4)
    fog.offset, fog.length = 0.5, 0.1
    start, end, _ = fog.span()
    assert start == pytest.approx(back) and end - start == pytest.approx(0.1 * depth)

    fog.reference, fog.offset = "selection", 0.0
    fog.focus = None                                 # nothing selected: the centre stands in
    assert fog.span()[0] == pytest.approx(front + depth / 2)
    cam = pl.renderer.GetActiveCamera()
    view = np.subtract(cam.GetFocalPoint(), cam.GetPosition())
    view /= np.linalg.norm(view)
    nearest = sc.atoms.cart[np.argmin(sc.atoms.cart @ view)]
    fog.focus = nearest[None]
    expected = float((nearest - np.array(cam.GetPosition())) @ view)
    assert fog.span()[0] == pytest.approx(expected)          # the fog starts at the selected atom
    assert front <= expected < front + depth / 2
    pl.close()


def test_fog_further_back_fogs_less():
    _, st, sc = _scene(grid=(3, 3, 3))
    clear, _, _ = _draw(sc, st, fog=0.0)
    a = clear.screenshot().astype(float)
    clear.close()
    pl, fog, _ = _draw(sc, st, fog=1.0)
    diffs = []
    for offset in (-0.5, 0.0, 0.5):
        fog.offset = offset
        pl.render()
        diffs.append(np.abs(pl.screenshot().astype(float) - a).mean())
    assert diffs[0] > diffs[1] > diffs[2]
    pl.close()


def test_selection_points_cover_atoms_bonds_and_polyhedra():
    from panchromium.view.model import ItemSet
    _, _, sc = _scene()
    i, j = sc.pairs[0]
    sel = ItemSet(atoms=frozenset([sc.atom_key(0)]), bonds=frozenset([sc.bond_key(0)]),
                  polyhedra=frozenset([sc.atom_key(1)]))
    pts = render.selection_points(sc, sel)
    assert len(pts) == 3
    assert any(np.allclose(p, (sc.atoms.cart[i] + sc.atoms.cart[j]) / 2) for p in pts)
    assert render.selection_points(sc, ItemSet()).shape == (0, 3)


# ---------- legend ----------
def _legend(pl):
    return pl._legend[0] if getattr(pl, "_legend", None) else None


def test_legend_is_on_by_default_and_not_in_the_crystal():
    _, st, sc = _scene()
    assert st.show_legend
    st.show_legend = False
    pl, _, actors = _draw(sc, st)
    assert _legend(pl) is None
    st.show_legend = True
    pl2, _, actors2 = _draw(sc, st)
    assert _legend(pl2) is not None and set(actors2) == set(actors)     # a layer of its own, not an actor of the scene
    assert _legend(pl2).GetActors().GetNumberOfItems() == 4             # a ball and a symbol each for Ti and O
    pl.close(), pl2.close()


def test_legend_balls_wear_their_atoms_material():
    from panchromium.view.styles import MATERIALS, Lighting
    _, st, sc = _scene(show_legend=True)
    st.atom_styles["Ti"].material = MATERIALS["Matte"]
    pl = pv.Plotter(off_screen=True, window_size=(240, 200))
    style = CLASSIC
    render.apply_look(pl, style)
    actors = render.draw_scene(pl, sc, st, style, material=MATERIALS["Glossy"])
    balls = [a for a in pl._legend[0].GetActors() if hasattr(a, "_surface")]
    ti, o = balls
    assert ti._surface.name == "Matte" and o._surface.name == "Glossy"     # the element's own, else the one for all
    # coloured like the atoms, by per-point colours: an actor's own colour shades darker under metal shading
    assert o.GetMapper().GetScalarVisibility() and o.GetMapper().GetColorMode() == 2    # direct scalars
    rgb = o.GetMapper().GetInput().GetPointData().GetScalars()
    assert tuple(rgb.GetTuple3(0)) == tuple(round(v * 255) for v in hex_to_rgb(st.atom_styles["O"].color))
    want = MATERIALS["Matte"].phong(style.diffuse, style.lighting.ambient)
    assert ti.prop.specular == pytest.approx(want["specular"]) and ti.prop.specular_power == pytest.approx(want["specular_power"])
    atoms = [a for k, a in actors.items() if getattr(a, "_surface", None) is MATERIALS["Matte"] and k.startswith("atoms")]
    assert atoms and atoms[0].prop.specular == pytest.approx(ti.prop.specular)             # same finish as the atoms
    assert pl._legend[0].GetLights().GetNumberOfItems() == pl.renderer.GetLights().GetNumberOfItems()   # same lights
    render.set_lights(pl, Lighting((), 0.4))                          # a light change without a redraw
    render.set_legend_ambient(pl, Lighting((), 0.4))
    assert pl._legend[0].GetLights().GetNumberOfItems() == 1
    assert o.prop.ambient == pytest.approx(MATERIALS["Glossy"].phong(ambient=0.4)["ambient"])
    # a metal reflects the crystal's room when reflections are on
    st.atom_styles["Ti"].material = MATERIALS["Chrome"]
    refl = render.Reflections(pl)
    refl.set(style.lighting, style.background)
    render.draw_scene(pl, sc, st, style, reflections=True)
    ti = [a for a in pl._legend[0].GetActors() if getattr(a, "_surface", None) is MATERIALS["Chrome"]][0]
    assert ti.prop.interpolation.name == "PBR" and pl._legend[0].GetUseImageBasedLighting()
    pl.close()


def test_metal_legend_ball_looks_the_same_anywhere_in_the_window():
    """A ball away from the window's centre was seen at a slant, so a metal one got a silver rim on its far side."""
    from panchromium.view.styles import MATERIALS
    _, st, sc = _scene(show_legend=True)
    st.legend_style.ball_size = 60
    style, crops = NEON, []
    for x, y in ((0.85, 0.95), (0.02, 0.30)):
        st.legend_style.x, st.legend_style.y = x, y
        pl = pv.Plotter(off_screen=True, window_size=(600, 450))
        render.apply_look(pl, style)
        render.Reflections(pl).set(style.lighting, style.background)
        render.draw_scene(pl, sc, st, style, material=MATERIALS["Chrome"], reflections=True)
        pl.reset_camera()
        pl.camera.zoom(0.2)                                             # the crystal well away from the legend
        img = pl.screenshot().astype(float)
        pl.close()
        px, py = int(round(x * 600)), int(round((1 - y) * 450))
        crops.append(img[py:py + 60, px:px + 60])                       # the first ball
    yy, xx = np.mgrid[:60, :60]
    inside = (yy - 29.5) ** 2 + (xx - 29.5) ** 2 < 27 ** 2              # the ball only, not the background
    assert np.abs(crops[0] - crops[1])[inside].mean() < 4


def test_legend_lists_visible_elements_in_their_colours():
    s, st, sc = _scene()
    assert legend_entries(sc, st) == [("Ti", st.atom_styles["Ti"].color), ("O", st.atom_styles["O"].color)]
    st.atom_styles["O"].visible = False
    assert [el for el, _ in legend_entries(sc, st)] == ["Ti"]
    st.atom_styles["Ti"].color = "#123456"
    assert legend_entries(sc, st) == [("Ti", "#123456")]


def test_legend_lists_every_element_of_a_shared_site():
    s, st, sc = _scene("occupancy_mixed.cif")
    assert {el for el, _ in legend_entries(sc, st)} == set(s.elements)


def test_legend_and_axes_share_the_overlay_layer():
    _, st, sc = _scene()
    st.show_legend = st.show_axes = True
    pl, _, _ = _draw(sc, st)
    render.clear_axes(pl)
    assert pl.render_window.GetNumberOfLayers() == 2                   # the legend is still drawn over the view
    render.clear_legend(pl)
    assert pl.render_window.GetNumberOfLayers() == 1
    pl.close()


def test_legend_rows_hang_from_the_corner_in_pixels():
    lg = LegendStyle(x=0.5, y=0.75, ball_size=30, label_size=20, label_gap=4, spacing=10)
    for window in ((400, 400), (1200, 800)):
        rows = render.legend_rows(window, lg, 3)
        assert rows[0][0] == pytest.approx(0.5 * window[0] + 15) and rows[0][2] == pytest.approx(0.5 * window[0] + 34)
        assert rows[0][1] == pytest.approx(0.75 * window[1] - 15)
        assert rows[0][1] - rows[1][1] == pytest.approx(40) == rows[1][1] - rows[2][1]     # px, whatever the window
    assert render.legend_rows((400, 400), lg, 2, dpr=2.0)[0][1] == pytest.approx(300 - 30)
    x0, y0, x1, y1 = render.legend_box((400, 400), lg, ["Ti", "O"])
    assert (x0, y1) == (0.5, 0.75) and (y1 - y0) * 400 == pytest.approx(2 * 40 - 10) and x1 > x0


def test_horizontal_legend_runs_across_in_one_row():
    lg = LegendStyle(x=0.1, y=0.9, ball_size=30, label_size=20, label_gap=4, spacing=10, horizontal=True)
    rows = render.legend_rows((400, 400), lg, ["Ti", "O", "Na"])
    assert len({cy for _, cy, _ in rows}) == 1 and rows[0][1] == pytest.approx(0.9 * 400 - 15)     # one row
    assert rows[0][0] == pytest.approx(40 + 15)
    # the next ball starts after the ball, the gap, the symbol "Ti" and the spacing
    assert rows[1][0] - rows[0][0] == pytest.approx(30 + 4 + render.LEGEND_CHAR * 20 * 2 + 10)
    assert rows[2][0] > rows[1][0] and all(tx > bx for bx, _, tx in rows)
    x0, y0, x1, y1 = render.legend_box((400, 400), lg, ["Ti", "O", "Na"])
    assert (x0, y1) == (0.1, 0.9) and (y1 - y0) * 400 == pytest.approx(30)
    assert x1 * 400 > rows[2][2]                                    # the box reaches past the last symbol
    vertical = render.legend_box((400, 400), LegendStyle(x=0.1, y=0.9, ball_size=30, label_size=20, label_gap=4,
                                                        spacing=10), ["Ti", "O", "Na"])
    assert x1 > vertical[2] and y0 > vertical[1]                    # wider and shorter than the column


def test_legend_text_is_dark_on_light_and_light_on_dark():
    assert render.legend_text_color(LegendStyle(), (1, 1, 1)) == "#000000"
    assert render.legend_text_color(LegendStyle(), (0.05, 0.07, 0.1)) == "#ffffff"
    assert render.legend_text_color(LegendStyle(text_color="#ff0000"), (1, 1, 1)) == "#ff0000"


def test_legend_text_takes_the_style_colour_unless_chosen():
    for style in (*STYLES.values(), NEON):
        bg = tuple((np.array(hex_to_rgb(style.background[0])) + hex_to_rgb(style.background[1])) / 2)
        assert render.legend_text_color(LegendStyle(), bg, style.text_color) == style.text_color
    # the style's light text on a white background picked by hand would hardly show: black instead
    assert render.legend_text_color(LegendStyle(), (1, 1, 1), STYLES["Shaded"].text_color) == "#000000"
    assert render.legend_text_color(LegendStyle(text_color="#ff0000"), (1, 1, 1), "#ffffff") == "#ff0000"
    _, st, sc = _scene(show_legend=True)
    pl, _, _ = _draw(sc, st, style="Studio")
    assert pl._legend_text == STUDIO.text_color
    pl.close()


def test_pencil_hatched_legend_balls_are_pencil_hatched_with_an_outline():
    _, st, sc = _scene(show_legend=True)
    pl, _, _ = _draw(sc, st, style="Pencil-hatched")
    balls = render.legend_pencil_balls(pl)
    assert len(balls) == 2                                              # Ti and O
    assert balls[0].GetShaderProperty().GetFragmentCustomUniforms().GetNumberOfUniforms() >= 4   # the pencil's
    assert pl._legend[0].GetActors().GetNumberOfItems() == 6             # ball, outline and symbol each
    pl.close()
    pl, _, _ = _draw(sc, st, style="Classic")
    assert render.legend_pencil_balls(pl) == [] and pl._legend[0].GetActors().GetNumberOfItems() == 4
    pl.close()


def test_export_carries_the_legend(tmp_path):
    import json
    _, st, sc = _scene()
    out = tmp_path / "x.py"
    st.show_legend = False
    export_bpy_script(sc, st, out)
    assert '"legend": null' in out.read_text(encoding="utf-8")
    st.show_legend = True
    export_bpy_script(sc, st, out)
    text = out.read_text(encoding="utf-8")
    data = json.loads(text.split('D = json.loads(r"""', 1)[1].split('""")', 1)[0])
    assert [e["name"] for e in data["legend"]["entries"]] == ["Ti", "O"]
    assert data["legend"]["x"] == LEGEND_HOME[0] and data["legend"]["y"] == LEGEND_HOME[1]
    column = data["legend"]["offsets"]
    assert column[0][0] == column[1][0] and column[1][1] > column[0][1]          # one under the other
    st.legend_style.horizontal = True
    export_bpy_script(sc, st, out)
    text = out.read_text(encoding="utf-8")
    row = json.loads(text.split('D = json.loads(r"""', 1)[1].split('""")', 1)[0])["legend"]["offsets"]
    assert row[0][1] == row[1][1] and row[1][0] > row[0][0]                      # side by side
