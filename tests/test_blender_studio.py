# SPDX-License-Identifier: MIT
"""Glowing atoms as lamps, depth fog and the studio sweep in the Blender script, and (when Blender is
installed) real renders that show each of them working."""
import ast
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from panchromium.core.structure import load_cif
from panchromium.export.blender import BlenderLook, FogLook, export_bpy_script
from panchromium.export.headless import RenderSettings, find_blender, render_command, render_data
from panchromium.view.model import build_scene, default_settings
from panchromium.view.retired_styles import STUDIO
from panchromium.view.styles import LAMP_STRENGTH, MATERIALS, STYLES, Lighting, Material

CIF = str(Path(__file__).parent / "NaCl.cif")


def _scene():
    s = load_cif(CIF)
    st = default_settings(s)
    st.grid = (2, 2, 2)
    return build_scene(s, st), st


def _data(path) -> dict:
    script = Path(path).read_text(encoding="utf-8")
    ast.parse(script)
    return json.loads(script.split('r"""', 1)[1].split('"""', 1)[0])


# ---------- lamps ----------
def test_lamp_is_a_material_setting_kept_between_sessions():
    lamp = MATERIALS["Lamp"]
    assert lamp.lamp > 0 and "lamp" in lamp.to_dict()
    assert Material.from_dict(lamp.to_dict()) == lamp
    assert Material.from_dict({"name": "old", "glow": 0.5}).lamp == 0.0     # materials saved before Lamp existed
    assert Material.from_dict({"name": "x", "lamp": 7}).lamp == 1.0


def test_a_lamp_looks_bright_in_the_view():
    plain, lamp = MATERIALS["Plastic"].phong(ambient=0.2), Material(lamp=1.0).phong(ambient=0.2)
    assert lamp["ambient"] > plain["ambient"] and lamp["diffuse"] < plain["diffuse"]


def test_lamp_reaches_the_script_for_atoms(tmp_path):
    sc, st = _scene()
    st.atom_styles["Na"].material = MATERIALS["Lamp"]
    export_bpy_script(sc, st, tmp_path / "s.py")
    data = _data(tmp_path / "s.py")
    assert data["lamp_strength"] == LAMP_STRENGTH
    assert data["atoms"]["Na"]["surface"]["lamp"] == MATERIALS["Lamp"].lamp
    script = (tmp_path / "s.py").read_text(encoding="utf-8")
    assert script.count("lamp=True") == 1                 # only atoms become lamps, never bonds or markers


# ---------- fog ----------
def test_fog_goes_to_the_script():
    look = BlenderLook.from_style(STUDIO)
    assert _look_fog(look) is None
    fogged = look.__class__(**{**look.__dict__, "fog": FogLook(10.0, 14.0, 0.7, ("#ffffff", "#000000"))})
    f = _look_fog(fogged)
    assert (f["start"], f["end"], f["amount"], f["own"]) == (10.0, 14.0, 0.7, False)
    assert f["rgb"] == [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]          # linear colours
    off = look.__class__(**{**look.__dict__, "fog": FogLook(10.0, 14.0, 0.0, ("#ffffff", "#ffffff"))})
    assert _look_fog(off) is None                                    # no strength: no fog


def _look_fog(look):
    from panchromium.export.blender import look_data
    return look_data(look)["fog"]


# ---------- studio sweep ----------
def test_sweep_settings_round_trip_and_clamp():
    rs = RenderSettings(sweep=True, sweep_color="#a0b0c0", sweep_roughness=0.3, sweep_angle=35.0, sweep_gap=1.5)
    assert RenderSettings.from_json(rs.to_json()) == rs
    bad = RenderSettings.from_json(json.dumps({"sweep": True, "sweep_color": "red", "sweep_angle": 90,
                                               "sweep_roughness": -1.0}))
    assert (bad.sweep, bad.sweep_color, bad.sweep_angle, bad.sweep_roughness) == (True, "#d8d4cc", 60.0, 0.0)
    assert render_data(RenderSettings())["sweep"] is None
    d = render_data(rs)["sweep"]
    assert d["angle"] == 35.0 and d["gap"] == 1.5 and all(0 < c < 1 for c in d["rgb"])


# ---------- real renders ----------
BLENDER = None if os.environ.get("PANCHROMIUM_NO_BLENDER") else find_blender()
needs_blender = pytest.mark.skipif(BLENDER is None, reason="Blender is not installed")


def _render(tmp_path, name, sc, st, look, **settings):
    from PIL import Image
    png = tmp_path / f"{name}.png"
    rs = RenderSettings(long_side=96, eevee_samples=8, cycles_samples=16, output=str(png), **settings)
    script = tmp_path / f"{name}.py"
    export_bpy_script(sc, st, script, look, rs)
    r = subprocess.run(render_command(BLENDER, script), capture_output=True, text=True, errors="replace",
                       timeout=300)
    assert r.returncode == 0 and "Traceback" not in r.stdout + r.stderr, r.stdout[-2000:] + r.stderr[-2000:]
    return np.asarray(Image.open(png).convert("RGB")).astype(float)


@needs_blender
@pytest.mark.parametrize("engine", ["eevee", "cycles"])
def test_lamp_lights_the_sweep_in_the_dark(tmp_path, engine):
    """No lights and no ambient: only the Na atoms shine. As lamps they light the floor; with Glow only,
    the floor stays nearly black."""
    sc, st = _scene()
    dark = BlenderLook.from_style(STUDIO, lighting=Lighting((), 0.0), background=("#000000", "#000000"))
    floors = {}
    for name, m in (("glow", MATERIALS["Glow"]), ("lamp", replace_lamp(1.0))):
        st.atom_styles["Na"].material = m
        img = _render(tmp_path, f"{name}_{engine}", sc, st, dark, engine=engine, sweep=True)
        floors[name] = img[-18:].mean()                 # the bottom of the picture: floor in front of the crystal
    assert floors["lamp"] > 2 * floors["glow"] + 5, floors


def replace_lamp(v):
    from dataclasses import replace
    return replace(MATERIALS["Lamp"], lamp=v)


@needs_blender
@pytest.mark.parametrize("engine", ["eevee", "cycles"])
def test_fog_of_its_own_colour_covers_the_crystal(tmp_path, engine):
    """Fog thick from right in front of the camera, in pure green: the crystal turns green, the background
    (white) stays as it was."""
    sc, st = _scene()
    st.show_axes = st.show_legend = False          # markers are never fogged, so they would spoil the average
    look = BlenderLook.from_style(STUDIO, background=("#ffffff", "#ffffff"))
    look = look.__class__(**{**look.__dict__, "fog": FogLook(0.0, 0.01, 1.0, ("#00ff00", "#00ff00"), own=True)})
    img = _render(tmp_path, f"fog_{engine}", sc, st, look, engine=engine)
    white = img.min(-1) > 235
    crystal = img[~white]
    assert white.mean() > 0.3 and len(crystal) > 0.05 * white.size     # background untouched, crystal there
    r, g, b = crystal.mean(0)
    assert g > r + 120 and g > b + 120, (r, g, b)                      # every atom and bond is green fog


def test_halo_setting_round_trips_and_reaches_the_script():
    assert RenderSettings().bloom is True
    rs = RenderSettings(bloom=False)
    assert RenderSettings.from_json(rs.to_json()) == rs
    assert render_data(rs)["bloom"] is False and render_data(RenderSettings())["bloom"] is True


def test_light_level_round_trips_and_leaves_the_view_alone(tmp_path):
    assert RenderSettings().light_level == 1.0
    rs = RenderSettings(light_level=0.25)
    assert RenderSettings.from_json(rs.to_json()) == rs
    assert RenderSettings(light_level=3.0).clamped().light_level == 1.0
    assert RenderSettings(light_level=-1.0).clamped().light_level == 0.0
    sc, st = _scene()
    export_bpy_script(sc, st, tmp_path / "full.py")
    export_bpy_script(sc, st, tmp_path / "dim.py", settings=rs)
    full, dim = _data(tmp_path / "full.py"), _data(tmp_path / "dim.py")
    assert dim["render"]["light_level"] == 0.25
    assert dim["look"] == full["look"]          # the look (the view's lights) is untouched: the script dims them
    assert "L[\"ambient\"] *= DIM" in (tmp_path / "dim.py").read_text(encoding="utf-8")


@needs_blender
def test_dimmed_lights_darken_the_crystal_but_not_the_lamps(tmp_path):
    """Lights at 0: a plain crystal goes black, while lamp atoms still shine as bright as before."""
    sc, st = _scene()
    look = BlenderLook.from_style(STUDIO, background=("#000000", "#000000"))
    full = _render(tmp_path, "full", sc, st, look, engine="cycles", bloom=False)
    dark = _render(tmp_path, "dark", sc, st, look, engine="cycles", bloom=False, light_level=0.0)
    assert dark.mean() < 0.1 * full.mean(), (full.mean(), dark.mean())
    st.atom_styles["Na"].material = replace_lamp(0.3)
    lamps = _render(tmp_path, "lamps", sc, st, look, engine="cycles", bloom=False, light_level=0.0)
    assert lamps.mean() > full.mean(), (full.mean(), lamps.mean())


@needs_blender
def test_halo_glows_around_lamps_in_the_dark(tmp_path):
    """Lamp atoms in a dark room: with the halo on, the dark space around the bulbs gets brighter."""
    sc, st = _scene()
    st.atom_styles["Na"].material = replace_lamp(0.3)
    dark = BlenderLook.from_style(STUDIO, lighting=Lighting((), 0.0), background=("#000000", "#000000"))
    plain = _render(tmp_path, "nohalo", sc, st, dark, engine="cycles", bloom=False)
    glow = _render(tmp_path, "halo", sc, st, dark, engine="cycles", bloom=True)
    assert glow.mean() > plain.mean() + 2, (plain.mean(), glow.mean())


@needs_blender
@pytest.mark.parametrize("angle", [0.0, 12.0])
def test_sweep_fills_an_orthographic_view_at_low_angles(tmp_path, angle):
    """Your T159 report: in Orthographic with a low Look down, a band of background showed below the floor.
    A dark sweep on a white background: no white may be left along the bottom of the picture."""
    sc, st = _scene()
    c = sc.atoms.cart.mean(0)
    rad = float(np.linalg.norm(np.ptp(sc.atoms.cart, axis=0)) / 2)
    # zoomed out, camera close: before the fix the whole bottom strip showed the background here
    cam = {"position": (c + np.array([0.1, -1.0, 0.1]) * rad * 3).tolist(), "focal": c.tolist(), "up": [0, 0, 1],
           "parallel": True, "scale": rad * 2.5, "angle": 30.0, "clip": [rad * 1.5, rad * 5], "size": [96, 72],
           "window": [800, 600]}
    look = BlenderLook.from_style(STUDIO, background=("#ffffff", "#ffffff"), camera=cam)
    img = _render(tmp_path, f"ortho_{angle:g}", sc, st, look, sweep=True, sweep_color="#404040", sweep_angle=angle)
    assert (img[-6:].min(-1) > 235).mean() < 0.02          # the floor reaches the bottom edge


@needs_blender
def test_sweep_shows_under_the_crystal(tmp_path):
    """A dark red sweep on a white background: the bottom of the picture turns red."""
    sc, st = _scene()
    look = BlenderLook.from_style(STUDIO, background=("#ffffff", "#ffffff"))
    img = _render(tmp_path, "sweep", sc, st, look, sweep=True, sweep_color="#802020")
    bottom = img[-10:].mean((0, 1))
    assert bottom[0] > bottom[1] + 20 and bottom[0] > bottom[2] + 20, bottom
