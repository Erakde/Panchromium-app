# SPDX-License-Identifier: MIT
"""My styles, style files (.pstyle) and Restore style.

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

from PySide6 import QtWidgets

from ..view import render as render_
from ..view.model import AxesStyle, CellStyle, LegendStyle, PolyStyle, default_settings
from ..view.styles import DEFAULT_DENSITY, MATERIALS, STYLES
from . import looks
from .common import BACKGROUNDS, CUSTOM_BG, DEFAULT_BG_COLOR


def _hex(value, default: str) -> str:
    """A saved colour, or `default` when it isn't one."""
    return str(value) if re.fullmatch(r"#[0-9a-fA-F]{6}", str(value)) else default


class MyStyles:
    def _current_look(self) -> dict:
        """The look as it is now: the style and all that was changed on top of it (see looks.py)."""
        mode, shade = self._contour_colour()
        f = self._fog
        return looks.clean({
            "base": self._style, "background": self._bg, "lighting": self._lighting.to_json(),
            **({"background_color": self._bg_color} if self._bg == CUSTOM_BG else {}),
            "material": self._material.to_dict(), "occlusion": self._occlusion(),
            "outline_width": self._outline_width(), "outline_mode": mode, "outline_shade": shade,
            "density": self._density, "reflections": self._reflect_on,
            "fog": {"on": self._fog_on, "own": self._fog_own, "color": self._fog_color, "strength": self._fog_strength,
                    "reference": f.reference, "offset": f.offset, "length": f.length}})

    def _apply_look_dict(self, look: dict):
        """Make a saved look the current one: it becomes its style's look, and that style is chosen."""
        looks.write_prefs(self._prefs, look)
        self._prefs.setValue("view/style", look["base"])
        self._style = look["base"]
        self._reload_look(look["background"] if look["background"] in BACKGROUNDS else "From style")

    def _reload_look(self, background: str | None = None):
        """Read the look back from the saved settings after they changed, and show it everywhere."""
        p = self._prefs
        self._density = min(max(p.value("view/pencil_density", DEFAULT_DENSITY, type=float), 0.0), 1.0)
        self._reflect_on = p.value("view/reflections", True, type=bool)
        self._bg_color = _hex(p.value("view/background_color", DEFAULT_BG_COLOR), DEFAULT_BG_COLOR)
        self._fog_own = p.value("view/fog_own", False, type=bool)
        color = str(p.value("view/fog_color", "#b8c2cc"))
        self._fog_color = color if re.fullmatch(r"#[0-9a-fA-F]{6}", color) else "#b8c2cc"
        self._fog_strength = min(max(p.value("view/fog_strength", 0.7, type=float), 0.05), 1.0)
        ref = p.value("view/fog_reference", "front")
        self._fog.reference = ref if ref in render_.FOG_REFERENCES else "front"
        self._fog.offset = min(max(p.value("view/fog_offset", 0.25, type=float), -1.0), 1.0)
        self._fog.length = min(max(p.value("view/fog_length", 0.75, type=float), 0.05), 2.0)
        self._fog_on = p.value("view/fog", False, type=bool)
        self._fog.strength = self._fog_strength if self._fog_on else 0.0
        act = self.view_actions["fog"]
        act.blockSignals(True)
        act.setChecked(self._fog_on)
        act.blockSignals(False)
        if background is not None:
            self._bg = background
            self.bg_actions[background].setChecked(True)
        if self.st is not None:
            self._build_controls()
        else:
            self._empty_state()
        self._set_style(self._style)       # lights, material, occlusion and contours, in the view and the panel
        self._fog.update()
        self.plotter.render()

    def _store_custom_looks(self):
        self._prefs.setValue("view/custom_looks", looks.looks_to_json(self._custom_looks))

    def _ask_style_name(self, title: str) -> str | None:
        name, ok = QtWidgets.QInputDialog.getText(self, title, "Name for this style:", text=self._style + " (mine)")
        name = name.strip()
        if not ok or not name:
            return None
        if name in STYLES:
            QtWidgets.QMessageBox.information(self, title, f"“{name}” is a ready-made style; pick another name.")
            return None
        if name in self._custom_looks and QtWidgets.QMessageBox.question(
                self, title, f"Replace your style “{name}”?") != QtWidgets.QMessageBox.Yes:
            return None
        return name

    def save_my_style(self):
        """Keep the look as it is now under a name, in Style ▸ My styles, for later sessions."""
        name = self._ask_style_name("Save my style")
        if name:
            self._custom_looks[name] = self._current_look()
            self._store_custom_looks()
            self.statusBar().showMessage(f"Saved “{name}”: choose it again from Style ▸ My styles")

    def _delete_my_style(self, name: str):
        self._custom_looks.pop(name, None)
        self._store_custom_looks()

    def _fill_my_styles_menu(self):
        m = self._my_styles_menu
        m.clear()
        if not self._custom_looks:
            m.addAction("None yet: use “Save current look as my style…”").setEnabled(False)
            return
        for name, look in self._custom_looks.items():
            a = m.addAction(name, lambda lk=look: self._apply_look_dict(lk))
            a.setToolTip(f"Based on {look['base']}. Choosing it makes it the {look['base']} style's look.")
        m.addSeparator()
        delete = QtWidgets.QMenu("Delete", m)
        for name in self._custom_looks:
            delete.addAction(name, lambda n=name: self._delete_my_style(n))
        m.addMenu(delete)

    def save_style_file(self):
        """File ▸ Save style to file…: the look, to share it or keep it outside the program."""
        name = self._ask_style_name("Save style to file")
        if not name:
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save style", f"{name}{looks.STYLE_SUFFIX}",
                                                     f"Panchromium style (*{looks.STYLE_SUFFIX})")
        if not p:
            return
        look = self._current_look()
        self._custom_looks[name] = look
        self._store_custom_looks()
        self._save(lambda: Path(p).write_text(looks.style_file_text(name, look), encoding="utf-8"),
                   f"Saved style {p}; it is also in Style ▸ My styles")

    def load_style_file(self):
        """File ▸ Load style from file…: use a saved look, and keep it in My styles."""
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load style", "",
                                                     f"Panchromium style (*{looks.STYLE_SUFFIX});;All files (*)")
        if not p:
            return
        try:
            name, look = looks.read_style_file(Path(p).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as e:
            QtWidgets.QMessageBox.critical(self, "Could not load style", f"{Path(p).name}: {e}")
            return
        if name in STYLES:
            name += " (loaded)"
        self._custom_looks[name] = look
        self._store_custom_looks()
        self._apply_look_dict(look)
        self.statusBar().showMessage(f"Loaded style “{name}”; it is also in Style ▸ My styles")

    def _restore_keys(self, keys):
        for k in keys:
            self._prefs.remove(k)
        self._reload_look()

    def _restore_items(self) -> list[tuple[str, bool, object, str]]:
        """(text, changed, how to restore, tip) for each part of the look and of the open picture."""
        s, base = self._style, STYLES[self._style]
        mode, shade = self._contour_colour()
        f = self._fog
        fog_now = (self._fog_on, self._fog_own, self._fog_color, self._fog_strength, f.reference, f.offset, f.length)

        def keys(part):
            return lambda: self._restore_keys(looks.style_keys(s, part))

        items = [
            (f"Lighting ({s})", self._lighting != base.lighting, keys("lighting"),
             f"the {s} style's own lights and ambient."),
            (f"Material of all atoms ({s})", self._material != MATERIALS[base.default_material], keys("material"),
             f"{base.default_material}, the {s} style's own material for all atoms."),
            (f"Ambient occlusion ({s})", self._occlusion() != base.ssao, keys("occlusion"),
             f"ambient occlusion {'on' if base.ssao else 'off'}, as the {s} style has it."),
        ]
        if base.outline:
            items.append((f"Contours ({s})", (round(self._outline_width(), 3), mode, round(shade, 2))
                          != (round(base.outline_width, 3), base.outline_mode, round(base.outline_shade, 2)),
                          keys("contours"), "the style's contour thickness and colour."))
        if base.shader == "pencil":
            items.append(("Pencil density", abs(self._density - DEFAULT_DENSITY) > 1e-6,
                          lambda: self._restore_keys(["view/pencil_density"]), "the pencil's own density."))
        items += [
            ("Fog", fog_now != (False, False, "#b8c2cc", 0.7, "front", 0.25, 0.75),
             lambda: self._restore_keys(looks.FOG_KEYS), "fog off, with its colour, strength, start and length as new."),
            ("Metal reflections", not self._reflect_on, lambda: self._restore_keys(["view/reflections"]),
             "metals reflect the room again."),
            ("Background", self._bg != "From style", lambda: self._set_background("From style"),
             "the style's own background."),
        ]
        if self.st is not None:
            items += [(text, changed, lambda k=kind: self._restore_picture(k), tip)
                      for kind, (text, changed, tip) in self._picture_changes().items()]
        return items

    def _picture_changes(self) -> dict[str, tuple[str, bool, str]]:
        """What of the open picture's own looks differs from new: atoms, polyhedra, cell, axes and legend."""
        st = self.st
        new = default_settings(self.structure)
        atoms = bool(st.atom_looks) or bool(st.bond_looks) or any(r.material for r in st.bond_rules) or any(
            (a.color, a.radius, a.material) != (new.atom_styles[el].color, new.atom_styles[el].radius, None)
            for el, a in st.atom_styles.items() if el in new.atom_styles)
        plain = PolyStyle()
        poly = bool(st.poly_looks) or any(
            ps != replace(plain, ligands=ps.ligands, whole_element=ps.whole_element, center=ps.center)
            for ps in st.poly_styles.values())
        return {"atoms": ("Atom colours, sizes and materials, bond materials", atoms,
                          "each element's own colour and size and no own material; no atom with a look of its own; "
                          "no pair or single bond with a material of its own."),
                "polyhedra": ("Polyhedron looks", poly,
                              "colour, opacity, finish and edges as new. Which polyhedra are drawn stays."),
                "cell": ("Unit cell look", st.cell_style != CellStyle(), "shape, colour, width and material as new."),
                "marks": ("Axes and legend looks", st.axes_style != AxesStyle() or st.legend_style != LegendStyle(),
                          "their colours, sizes, fonts and places as new.")}

    def _restore_picture(self, kind: str, rebuild: bool = True):
        st, new = self.st, default_settings(self.structure)
        if kind == "atoms":
            for el, a in st.atom_styles.items():
                if el in new.atom_styles:
                    a.color, a.radius, a.material = new.atom_styles[el].color, new.atom_styles[el].radius, None
            st.atom_looks = {}
            st.bond_looks = {}
            for r in st.bond_rules:
                r.material = None
        elif kind == "polyhedra":
            st.poly_styles = {rule: PolyStyle(ligands=ps.ligands, whole_element=ps.whole_element, center=ps.center)
                              for rule, ps in st.poly_styles.items()}
            st.poly_looks = {}
            self._pb_editing = None
        elif kind == "cell":
            st.cell_style = CellStyle()
        elif kind == "marks":
            st.axes_style, st.legend_style = AxesStyle(), LegendStyle()
        if rebuild:
            self._build_controls()
            self.request_rebuild()

    def _fill_restore_menu(self):
        m = self._restore_menu
        m.clear()
        items = self._restore_items()
        for text, changed, do, tip in items:
            a = m.addAction(text, do)
            a.setEnabled(changed)
            a.setToolTip(("Back to " + tip) if changed else "Not changed: nothing to restore.")
        m.addSeparator()
        a = m.addAction("Restore all to default…", self.restore_all)
        a.setToolTip("Every part above, for every style, and the open picture's looks.\n"
                     "Your saved lights, materials and styles are kept.")
        a.setEnabled(any(c for _, c, _, _ in items) or any(self._prefs.contains(k) for k in looks.all_keys()))

    def restore_all(self):
        if QtWidgets.QMessageBox.question(
                self, "Restore all to default",
                "Bring back every style's own lights, material, ambient occlusion and contours, no fog, the "
                "style's background, and new looks for the open picture's atoms, polyhedra, cell, axes and "
                "legend?\n\nYour saved lights, materials and styles are kept. This can't be undone.") \
                != QtWidgets.QMessageBox.Yes:
            return
        for k in looks.all_keys():
            self._prefs.remove(k)
        if self.st is not None:
            for kind in ("atoms", "polyhedra", "cell", "marks"):
                self._restore_picture(kind, rebuild=False)
            self.request_rebuild()
        self._reload_look("From style")
        self.statusBar().showMessage("Everything restored to default")
