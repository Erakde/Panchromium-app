# SPDX-License-Identifier: MIT
"""Lights changed by hand: in the view, saved, and sent to Blender the same way."""
import ast
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyvista as pv
import pytest

from panchromium.core.structure import load_cif
from panchromium.export.blender import BlenderLook, camera_of, export_bpy_script, look_data
from panchromium.view import render
from panchromium.view.model import build_scene, default_settings
from panchromium.view.styles import STYLES, Light, Lighting
from panchromium.view.retired_styles import CLASSIC, CLASSIC_LIGHTS, NEON, STUDIO

HERE = Path(__file__).parent


def _scene():
    s = load_cif(str(HERE / "rutile.cif"))
    st = default_settings(s)
    return st, build_scene(s, st)


def _script_data(path):
    return json.loads(path.read_text(encoding="utf-8").split('r"""', 1)[1].split('"""', 1)[0])


@pytest.mark.parametrize("across,height", [(0, 0), (90, 0), (-90, 30), (150, -45), (-180, 10), (0, 89)])
def test_light_angles_round_trip(across, height):
    a, h = Light((0, 0, 1)).aimed(across, height).angles
    assert h == pytest.approx(height, abs=1e-3)
    assert math.cos(math.radians(a - across)) == pytest.approx(1.0, abs=1e-6)     # -180 and 180 are the same


def test_aimed_directions_follow_the_camera_axes():
    assert np.allclose(Light((0, 0, 1)).aimed(90, 0).position, (1, 0, 0))        # from the right
    assert np.allclose(Light((0, 0, 1)).aimed(0, 90).position, (0, 1, 0))        # from above
    assert np.allclose(Light((0, 0, 1)).aimed(180, 0).position, (0, 0, -1))      # from behind


def test_lighting_saves_and_loads():
    li = Lighting((Light((0.1, 0.5, 1.0), 0.8, "#ffeedd"), Light((-1, 0, 0), 0.2)), 0.15)
    assert Lighting.from_json(li.to_json()) == li
    assert Lighting.from_json("not json") is None
    assert Lighting.from_json('{"lights": [{"position": 3}]}') is None


def test_every_style_has_explicit_lights():
    assert all(s.lights for s in STYLES.values())
    assert CLASSIC.lights == CLASSIC_LIGHTS and len(CLASSIC_LIGHTS) == 5   # VTK's light kit


def test_view_uses_the_lights_and_ambient_given():
    st, sc = _scene()
    style = STUDIO
    lighting = Lighting((Light((1, 0, 0), 0.6, "#ff0000"),), 0.4)
    pl = pv.Plotter(off_screen=True, window_size=(160, 120))
    render.apply_look(pl, style, lighting=lighting)
    lights = pl.renderer.lights
    assert len(lights) == 1 and lights[0].intensity == pytest.approx(0.6)
    actors = render.draw_scene(pl, sc, st, style, lighting=lighting)
    assert actors["atoms"].GetProperty().GetAmbient() == pytest.approx(0.4)
    render.set_ambient(actors, replace(lighting, ambient=0.05))
    assert actors["atoms"].GetProperty().GetAmbient() == pytest.approx(0.05)
    render.set_lights(pl, Lighting((), 0.05))
    # only a dark stand-in, which keeps the surface normals in VTK's shaders
    assert [li.intensity for li in pl.renderer.lights] == [0.0]
    pl.close()


def test_pencil_shading_follows_the_strongest_light():
    st, sc = _scene()
    style = STYLES["Pencil-hatched"]
    pl = pv.Plotter(off_screen=True, window_size=(160, 120))
    lighting = Lighting((Light((0, 0, 1), 0.2), Light((1, 0, 0), 0.9)), 0.3)
    actors = render.draw_scene(pl, sc, st, style, lighting=lighting)
    u = actors["atoms"].GetShaderProperty().GetFragmentCustomUniforms()
    v = [0.0, 0.0, 0.0]
    u.GetUniform3f("pencilLight", v)
    assert np.allclose(v, (1, 0, 0))
    pl.close()


def test_blender_gets_the_view_lights_camera_and_background(tmp_path):
    st, sc = _scene()
    style = NEON
    lighting = replace(style.lighting, ambient=0.2)
    pl = pv.Plotter(off_screen=True, window_size=(300, 200))
    pl.enable_parallel_projection()
    render.apply_look(pl, style, lighting=lighting)
    render.draw_scene(pl, sc, st, style, lighting=lighting)
    pl.camera_position = "iso"
    pl.reset_camera()
    look = BlenderLook.from_style(style, lighting, camera=camera_of(pl), shadows=False)
    pl.close()
    out = tmp_path / "x.py"
    export_bpy_script(sc, st, out, look)
    ast.parse(out.read_text(encoding="utf-8"))
    L = _script_data(out)["look"]
    assert len(L["lights"]) == len(style.lights)
    for li, d in zip(style.lights, L["lights"]):
        assert d["energy"] == pytest.approx(math.pi * li.intensity * style.diffuse, abs=1e-3)
        assert np.allclose(d["dir"], np.array(li.position) / np.linalg.norm(li.position), atol=1e-5)
    assert L["ambient"] == 0.2 and L["shadows"] is False
    cam = L["camera"]
    assert cam["parallel"] and cam["scale"] > 0 and cam["size"] == [1920, 1280]
    assert L["background"][0] == [round(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92, 4)
                                  for x in (0x04 / 255, 0x02 / 255, 0x0a / 255)]
    assert L["roughness"] < 0.5 and L["specular"] == 1.0           # Neon is glossy


def test_unlit_and_dark_lights_are_left_out_of_blender():
    look = BlenderLook.from_style(STUDIO, Lighting((Light((0, 0, 0)), Light((0, 1, 0), 0.0),
                                                              Light((0, 1, 0), 0.5)), 0.1))
    assert len(look_data(look)["lights"]) == 1


def test_default_blender_script_is_lit_by_the_studio_style(tmp_path):
    st, sc = _scene()
    out = tmp_path / "x.py"
    export_bpy_script(sc, st, out)
    L = _script_data(out)["look"]
    assert len(L["lights"]) == len(STUDIO.lights) and L["camera"] is None


def test_blender_like_the_view_is_off_by_default_and_reaches_the_script(tmp_path):
    st, sc = _scene()
    assert look_data(BlenderLook.from_style(STUDIO))["match"] is False
    out = tmp_path / "x.py"
    export_bpy_script(sc, st, out, BlenderLook.from_style(STUDIO, match_view=True))
    text = out.read_text(encoding="utf-8")
    ast.parse(text)
    assert _script_data(out)["look"]["match"] is True
    # the ambient becomes the materials' own glow, the world stops lighting diffuse surfaces, no bounces
    assert 'L["ambient"] if L["match"] and lit' in text and "diffuse_bounces = 0" in text
    assert 'use_shadow = L["shadows"] and not L["match"]' in text


def test_lighting_presets_are_usable_and_keep_the_retired_looks():
    from panchromium.view.styles import LIGHTING_PRESET_TIPS, LIGHTING_PRESETS, MAX_LIGHTS
    assert set(LIGHTING_PRESET_TIPS) == set(LIGHTING_PRESETS)
    for preset in LIGHTING_PRESETS.values():
        assert 0 < len(preset.lights) <= MAX_LIGHTS and 0 <= preset.ambient <= 1
        assert Lighting.from_json(preset.to_json()) == preset          # can be saved like lights changed by hand
    assert LIGHTING_PRESETS["Specimen"] == STYLES["Shaded"].lighting
    assert LIGHTING_PRESETS["Studio"].lights == STUDIO.lights


def test_own_lights_are_saved_by_name_and_damaged_ones_skipped():
    from panchromium.view.styles import LIGHTING_PRESETS, lightings_from_json, lightings_to_json
    mine = {"Night": LIGHTING_PRESETS["Dramatic"], "Soft": Lighting((Light((0, 1, 1), 0.5, "#ffeedd"),), 0.3)}
    assert lightings_from_json(lightings_to_json(mine)) == mine
    assert lightings_from_json("") == {} and lightings_from_json("not json") == {} and lightings_from_json("[1]") == {}
    assert lightings_from_json('{"ok": {"ambient": 0.2, "lights": []}, "bad": {"lights": 3}, " ": {}}') ==         {"ok": Lighting((), 0.2)}
