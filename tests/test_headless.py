# SPDX-License-Identifier: MIT
"""Render settings, finding Blender, and (when Blender is installed) a real background render."""
import ast
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from panchromium.core.structure import load_cif
from panchromium.export import headless
from panchromium.export.blender import export_bpy_script
from panchromium.export.headless import (FINAL, QUICK, RENDER_FLAG, RenderSettings, find_blender, preset_values,
                                         progress, render_command)
from panchromium.view.model import PolyStyle, build_scene, default_settings

CIF = str(Path(__file__).parent / "NaCl.cif")


def _scene():
    s = load_cif(CIF)
    st = default_settings(s)
    st.grid = (2, 2, 2)
    st.poly_styles["Na"] = PolyStyle()
    return build_scene(s, st), st


def _data(script: str) -> dict:
    return json.loads(script.split('r"""', 1)[1].split('"""', 1)[0])


def test_defaults_are_cheap_and_final_is_bigger():
    assert (QUICK.engine, QUICK.long_side, QUICK.eevee_samples, QUICK.cycles_samples, QUICK.denoise) == \
        ("eevee", 640, 16, 32, True)
    assert FINAL.long_side > QUICK.long_side and FINAL.cycles_samples > QUICK.cycles_samples
    mine = RenderSettings(engine="cycles", device="GPU", transparent=True, output="x.png")
    p = preset_values(FINAL, mine)
    assert (p.engine, p.device, p.transparent, p.output) == ("cycles", "GPU", True, "x.png")
    assert (p.long_side, p.cycles_samples) == (FINAL.long_side, FINAL.cycles_samples)


def test_settings_round_trip_and_bad_values():
    rs = RenderSettings(engine="cycles", long_side=800, cycles_samples=64, denoise=False, device="GPU")
    assert RenderSettings.from_json(rs.to_json()) == rs
    assert RenderSettings.from_json("") == RenderSettings()
    assert RenderSettings.from_json("not json") == RenderSettings()
    odd = RenderSettings.from_json(json.dumps({"engine": "luxcore", "long_side": True, "eevee_samples": 0,
                                               "denoise": 1, "device": "TPU", "extra": 5}))
    assert odd == RenderSettings(eevee_samples=1)      # unknown values fall back, numbers are clamped


def test_script_carries_render_settings(tmp_path):
    sc, st = _scene()
    out = tmp_path / "pics" / "NaCl_cycles.png"
    rs = RenderSettings(engine="cycles", long_side=320, cycles_samples=8, transparent=True, output=str(out))
    p = tmp_path / "s.py"
    export_bpy_script(sc, st, p, settings=rs)
    script = p.read_text(encoding="utf-8")
    ast.parse(script)
    r = _data(script)["render"]
    assert r == {"engine": "cycles", "long_side": 320, "samples": 8, "denoise": True, "transparent": True,
                 "device": "CPU", "output": out.as_posix(), "sweep": None, "bloom": True,
                 "light_level": 1.0}
    assert RENDER_FLAG in script and "__FLAG__" not in script
    assert "BLENDER_EEVEE_NEXT" in script                 # the engine name Blender 4.2 to 4.5 use
    export_bpy_script(sc, st, p)                          # without settings: the quick test ones
    assert _data(p.read_text(encoding="utf-8"))["render"]["engine"] == "eevee"


def test_find_blender_order(tmp_path, monkeypatch):
    chosen, env = tmp_path / "mine.exe", tmp_path / "env.exe"
    chosen.write_text("")
    env.write_text("")
    monkeypatch.setenv("PANCHROMIUM_BLENDER", str(env))
    assert find_blender(str(chosen)) == chosen
    assert find_blender(str(tmp_path / "gone.exe")) == env     # a chosen file that was removed is skipped
    monkeypatch.setattr(headless, "blender_candidates", lambda: [tmp_path / "none.exe"])
    assert find_blender() is None


def test_version_order():
    paths = [Path(f"C:/Program Files/Blender Foundation/Blender {v}/blender.exe") for v in ("4.2", "5.0", "4.10")]
    assert [p.parent.name for p in sorted(paths, key=headless._version_key, reverse=True)] == \
        ["Blender 5.0", "Blender 4.10", "Blender 4.2"]


def test_command_and_progress():
    cmd = render_command("blender", "s.py")
    assert cmd[:2] == ["blender", "--background"] and cmd[-2:] == ["--", RENDER_FLAG]
    assert "--python-exit-code" in cmd
    assert progress("Fra:1 Mem:12M | Time:00:01.20 | Sample 12/32") == (12, 32)
    assert progress("Rendering 5 / 16 samples") == (5, 16)
    assert progress("Saved: 'x.png'") is None


BLENDER = None if os.environ.get("PANCHROMIUM_NO_BLENDER") else find_blender()


@pytest.mark.skipif(BLENDER is None, reason="Blender is not installed")
@pytest.mark.parametrize("engine", ["eevee", "cycles"])
def test_background_render(tmp_path, engine):
    """A real render, tiny and with few samples: the picture exists, has the asked size and isn't blank."""
    from PIL import Image
    sc, st = _scene()
    png = tmp_path / f"NaCl_{engine}.png"
    rs = RenderSettings(engine=engine, long_side=96, eevee_samples=4, cycles_samples=4, output=str(png))
    script = tmp_path / "s.py"
    export_bpy_script(sc, st, script, settings=rs)
    r = subprocess.run(render_command(BLENDER, script), capture_output=True, text=True, errors="replace",
                       timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    img = np.asarray(Image.open(png))
    assert img.shape[:2] == (72, 96)                     # no camera given: 4:3 at the long side
    assert img.std() > 5                                  # atoms on a background, not a flat colour


@pytest.mark.skipif(BLENDER is None, reason="Blender is not installed")
@pytest.mark.parametrize("engine", ["eevee", "cycles"])
def test_background_render_with_materials(tmp_path, engine):
    """Metal atoms, glass polyhedra and "Blender like this view" render too, in either engine."""
    from PIL import Image
    from panchromium.export.blender import BlenderLook
    from panchromium.view.retired_styles import STUDIO
    from panchromium.view.styles import MATERIALS
    sc, st = _scene()
    st.poly_styles["Na"] = PolyStyle(finish="Tinted glass", opacity=0.35)
    look = BlenderLook.from_style(STUDIO, material=MATERIALS["Chrome"], match_view=True)
    png = tmp_path / f"NaCl_{engine}.png"
    rs = RenderSettings(engine=engine, long_side=96, eevee_samples=4, cycles_samples=4, output=str(png))
    script = tmp_path / "s.py"
    export_bpy_script(sc, st, script, look, rs)
    r = subprocess.run(render_command(BLENDER, script), capture_output=True, text=True, errors="replace",
                       timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Traceback" not in r.stdout + r.stderr       # the script ran through
    img = np.asarray(Image.open(png))
    assert img.shape[:2] == (72, 96) and img.std() > 5
