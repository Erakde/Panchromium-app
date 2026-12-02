# SPDX-License-Identifier: MIT
"""Render the Blender script in the background: render settings, finding Blender, and the command line.

The settings are written into the script itself, so a script run by hand in Blender gives the same picture."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

ENGINES = {"eevee": "Eevee", "cycles": "Cycles"}
DEVICES = ("CPU", "GPU")
RENDER_FLAG = "--panchromium-render"   # after "--" on Blender's command line: render and write the PNG
_PROGRESS = re.compile(r"(?:Sample|Rendering)\s+(\d+)\s*/\s*(\d+)")
_HEX = re.compile(r"#[0-9a-fA-F]{6}")


@dataclass(frozen=True)
class RenderSettings:
    """How Blender renders. The defaults are the cheapest that still look good, for testing."""
    engine: str = "eevee"           # "eevee" or "cycles"
    long_side: int = 640            # px; the other side follows the view's shape
    eevee_samples: int = 16
    cycles_samples: int = 32
    denoise: bool = True            # Cycles only
    transparent: bool = False       # no background: a PNG with alpha
    device: str = "CPU"             # Cycles only: "CPU" or "GPU" (falls back to CPU when there is no GPU)
    output: str = ""                # PNG the render is written to; empty: Blender's default
    bloom: bool = True              # a soft halo around lamps (only when there are lamp atoms)
    light_level: float = 1.0        # Blender only: the view's lights and ambient scaled by this (0 to 1); the
                                    # lamps, glow and background stay, so lamps stand out in a darker scene
    sweep: bool = False             # stand the crystal on a studio sweep: a floor curving up into a back wall
    sweep_color: str = "#d8d4cc"    # its colour
    sweep_roughness: float = 0.7    # 0 glossy, 1 fully matte
    sweep_angle: float = 20.0       # degrees the camera looks down on the floor
    sweep_gap: float = 0.6          # room between the crystal and the wall, in crystal radii

    @property
    def samples(self) -> int:
        return self.cycles_samples if self.engine == "cycles" else self.eevee_samples

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(text: str) -> RenderSettings:
        """Saved settings; unknown keys and bad values fall back to the defaults."""
        try:
            raw = json.loads(text) if text else {}
        except (TypeError, ValueError):
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        base = RenderSettings()
        kept = {}
        for f in fields(RenderSettings):
            v, default = raw.get(f.name), getattr(base, f.name)
            if type(v) is type(default):        # a bool is not taken for a number, nor the other way
                kept[f.name] = v
            elif type(default) is float and type(v) is int:     # JSON may write 20.0 as 20
                kept[f.name] = float(v)
        return replace(base, **kept).clamped()

    def clamped(self) -> RenderSettings:
        return replace(self, engine=self.engine if self.engine in ENGINES else "eevee",
                       device=self.device if self.device in DEVICES else "CPU",
                       long_side=min(max(self.long_side, 16), 8192),
                       eevee_samples=min(max(self.eevee_samples, 1), 4096),
                       cycles_samples=min(max(self.cycles_samples, 1), 16384),
                       sweep_color=self.sweep_color if _HEX.fullmatch(self.sweep_color) else "#d8d4cc",
                       sweep_roughness=min(max(self.sweep_roughness, 0.0), 1.0),
                       sweep_angle=min(max(self.sweep_angle, 0.0), 60.0),
                       sweep_gap=min(max(self.sweep_gap, 0.0), 5.0),
                       light_level=min(max(self.light_level, 0.0), 1.0))


QUICK = RenderSettings()
FINAL = RenderSettings(long_side=1920, eevee_samples=64, cycles_samples=256)


def preset_values(preset: RenderSettings, current: RenderSettings) -> RenderSettings:
    """A preset sets size and samples; the engine, device, background and output stay as chosen."""
    return replace(current, long_side=preset.long_side, eevee_samples=preset.eevee_samples,
                   cycles_samples=preset.cycles_samples, denoise=preset.denoise)


def _linear(h: str) -> list[float]:
    """Hex colour (sRGB) to the linear values Blender's colour inputs expect."""
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [round(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4, 4) for x in c]


def render_data(rs: RenderSettings) -> dict:
    """The settings as the script reads them."""
    out = rs.output
    if out:
        out = Path(out).as_posix()
    sweep = ({"rgb": _linear(rs.sweep_color), "roughness": rs.sweep_roughness, "angle": rs.sweep_angle,
              "gap": rs.sweep_gap} if rs.sweep else None)
    return {"engine": rs.engine, "long_side": rs.long_side, "samples": rs.samples, "denoise": rs.denoise,
            "transparent": rs.transparent, "device": rs.device, "output": out, "sweep": sweep,
            "bloom": rs.bloom, "light_level": rs.light_level}


def _version_key(p: Path) -> tuple:
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", p.parent.name)     # .../Blender 4.5/blender.exe
    return tuple(int(x or 0) for x in m.groups()) if m else (0,)


def blender_candidates() -> list[Path]:
    """Where Blender may be, in the order to try: the PANCHROMIUM_BLENDER variable, PATH, then the usual
    install folders, newest version first. Not checked for existence."""
    found: list[Path] = []
    env = os.environ.get("PANCHROMIUM_BLENDER") or os.environ.get("BLENDER")
    if env:
        found.append(Path(env))
    on_path = shutil.which("blender")
    if on_path:
        found.append(Path(on_path))
    if sys.platform == "win32":
        installs = []
        for root in {os.environ.get("ProgramFiles", r"C:\Program Files"),
                     os.environ.get("ProgramW6432", r"C:\Program Files")}:
            installs += Path(root, "Blender Foundation").glob("Blender*/blender.exe")
        found += sorted(installs, key=_version_key, reverse=True)
        steam = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                     "Steam", "steamapps", "common", "Blender", "blender.exe")
        found.append(steam)
    elif sys.platform == "darwin":
        found += [Path("/Applications/Blender.app/Contents/MacOS/Blender"),
                  Path.home() / "Applications/Blender.app/Contents/MacOS/Blender"]
    else:
        found += [Path("/usr/bin/blender"), Path("/usr/local/bin/blender"), Path("/snap/bin/blender"),
                  Path("/var/lib/flatpak/exports/bin/org.blender.Blender")]
    return found


def find_blender(saved: str | None = None) -> Path | None:
    """The Blender program: the one the user chose if it still exists, else the newest one found."""
    for p in ([Path(saved)] if saved else []) + blender_candidates():
        if p.is_file():
            return p
    return None


def render_command(blender: str | Path, script: str | Path) -> list[str]:
    """Blender in the background (no window) running the script, which renders and writes the PNG.
    A Python error in the script makes Blender exit with code 1."""
    return [str(blender), "--background", "--python-exit-code", "1", "--python", str(script), "--", RENDER_FLAG]


def progress(line: str) -> tuple[int, int] | None:
    """(done, total) samples from a line of Blender's output, if it has them."""
    m = _PROGRESS.search(line)
    return (int(m.group(1)), int(m.group(2))) if m else None
