# SPDX-License-Identifier: MIT
"""The Atoms tab: element colours, sizes and visibility, partial occupancy, and the Selected atoms card.

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

from dataclasses import replace

from PySide6 import QtWidgets

from ..view.model import AtomLook
from ..view.styles import MATERIALS, Material
from .widgets import ColorSwatch, Switch, muted, spin
from .common import SELECTED


class AtomsTab:
    def _set_looks(self, **changes) -> bool:
        """Change the own look of every selected atom; False when no atom that can have one is selected."""
        chosen = self._selected_atoms()
        if not chosen:
            self.statusBar().showMessage("Select atoms in the view first (click, Ctrl+click to add, "
                                         "Shift+drag for a box)")
            return False
        for key, _ in chosen:
            look = replace(self.st.atom_looks.get(key) or AtomLook(), **changes)
            if look:
                self.st.atom_looks[key] = look
            else:
                self.st.atom_looks.pop(key, None)
        return True

    def _change_looks(self, **changes):
        if self._set_looks(**changes):
            self._update_atom_card()
            self._update_material_status()
            if self._mat_target == SELECTED:
                self._fill_material_rows()
            self._fill_poly_details()       # a polyhedron follows its centre atom's own colour
            self.refresh()

    def _reset_looks(self, everywhere: bool = False):
        if everywhere:
            self.st.atom_looks.clear()
        elif not self._set_looks(color=None, scale=1.0, material=None):
            return
        self._update_atom_card()
        self._fill_material_rows()
        self._fill_poly_details()
        self.refresh()

    def _material_choices(self) -> list[tuple[str, Material | None]]:
        return [("Element's", None), *MATERIALS.items(), *((m.name, m) for m in self._custom_materials)]

    def _atom_look_card(self):
        c = self._card("Selected atoms")
        w = self._look
        w["status"] = muted("")
        w["status"].setWordWrap(True)
        c.body.addWidget(w["status"], 0, 0, 1, 3)
        c.body.addWidget(QtWidgets.QLabel("Colour"), 1, 0)
        w["color"] = ColorSwatch("#888888")
        w["color"].setToolTip("The selected atoms' own colour; their half of each two-tone bond takes it too.")
        w["color"].changed.connect(lambda col: self._change_looks(color=col))
        c.body.addWidget(w["color"], 1, 1)
        c.body.addWidget(QtWidgets.QLabel("Size"), 2, 0)
        w["scale"] = spin(100, 20, 400, 10, 0, " %")
        w["scale"].setToolTip("The selected atoms' size, as a share of their element's radius on the Atoms card.\n"
                              "Displacement ellipsoids keep their measured size.")
        w["scale"].valueChanged.connect(lambda v: self._change_looks(scale=round(v / 100, 3)))
        c.body.addWidget(w["scale"], 2, 1)
        c.body.addWidget(QtWidgets.QLabel("Material"), 3, 0)
        w["material"] = QtWidgets.QComboBox()
        w["material"].setToolTip("The selected atoms' own material. For the sliders, choose\n"
                                 "Apply to: Selected atoms on the Materials card (Style tab).")
        w["material"].activated.connect(
            lambda i: self._change_looks(material=self._material_choices()[i][1]))
        c.body.addWidget(w["material"], 3, 1, 1, 2)
        row = QtWidgets.QHBoxLayout()
        w["reset"] = QtWidgets.QToolButton(text="Back to element")
        w["reset"].setToolTip("The selected atoms take their element's colour, size and material again.")
        w["reset"].clicked.connect(lambda: self._reset_looks())
        row.addWidget(w["reset"])
        w["reset_all"] = QtWidgets.QToolButton(text="Reset all atoms")
        w["reset_all"].setToolTip("Every atom takes its element's look again.")
        w["reset_all"].clicked.connect(lambda: self._reset_looks(everywhere=True))
        row.addWidget(w["reset_all"])
        row.addStretch(1)
        c.body.addLayout(row, 4, 0, 1, 3)
        c.body.setColumnStretch(2, 1)
        self.forms["Atoms"].addWidget(c)
        self._update_atom_card()

    def _update_atom_card(self):
        """Show the selected atoms' look; with several of different looks, the first one's."""
        w = self._look
        if not w or not self.st:
            return
        chosen = self._selected_atoms()
        for k in ("color", "scale", "material", "reset"):
            w[k].setEnabled(bool(chosen))
        w["reset_all"].setEnabled(bool(self.st.atom_looks))
        n_own = len(self.st.atom_looks)
        mine = f" {n_own} atom{'s have' if n_own > 1 else ' has'} a look of {'their' if n_own > 1 else 'its'} own." \
            if n_own else ""
        if not chosen:
            skipped = " Partial and shared sites keep their element's look." if self.selection.atoms else ""
            w["status"].setText("Click an atom in the view (Ctrl+click or Shift+drag a box for several) "
                                "to give it a colour, size "
                                "or material of its own." + skipped + mine)
        else:
            names = sorted({el for _, el in chosen})
            w["status"].setText(f"{len(chosen)} atom{'s' if len(chosen) > 1 else ''} selected "
                                f"({', '.join(names)}).{mine}")
        key, el = chosen[0] if chosen else (None, None)
        look = self.st.atom_looks.get(key) or AtomLook()
        for k in ("color", "scale", "material"):
            w[k].blockSignals(True)
        w["color"].set_color(look.color or (self.st.atom_styles[el].color if el else "#888888"))
        w["scale"].setValue(look.scale * 100)
        box = w["material"]
        box.clear()
        choices = self._material_choices()
        for name, _ in choices:
            box.addItem(name)
        names = [n for n, _ in choices]
        box.setCurrentIndex(names.index(look.material.name) if look.material and look.material.name in names else 0)
        if look.material and look.material.name not in names:
            box.addItem(look.material.name)          # a hand-tuned one
            box.setCurrentIndex(box.count() - 1)
        for k in ("color", "scale", "material"):
            w[k].blockSignals(False)

    def _atoms_tab(self):
        st, s, form = self.st, self.structure, self.forms["Atoms"]
        c = self._card("Atoms")
        for col, h in enumerate(("Element", "Colour", "Radius")):
            c.body.addWidget(muted(h), 0, col)
        for r, (el, sty) in enumerate(st.atom_styles.items(), start=1):
            vis = Switch(el)
            vis.setChecked(sty.visible)
            vis.toggled.connect(lambda v, s_=sty: (setattr(s_, "visible", v), self.refresh()))
            sw = ColorSwatch(sty.color)
            sw.changed.connect(lambda col, s_=sty: (setattr(s_, "color", col), self._sync_poly_swatches(),
                                                    self.refresh()))
            rad = spin(sty.radius, 0.05, 3, 0.05, suffix=" Å")
            rad.setToolTip("Drawn sphere radius in Å (not the true atomic radius).")
            rad.valueChanged.connect(lambda v, s_=sty: (setattr(s_, "radius", v), self.refresh()))
            c.body.addWidget(vis, r, 0)
            c.body.addWidget(sw, r, 1)
            c.body.addWidget(rad, r, 2)
        form.addWidget(c)
        self._atom_look_card()

        # --- partial occupancy (only for structures that have any)
        if s.has_partial or s.has_disorder:
            c = self._card("Partial occupancy")
            row = 0
            if s.has_partial:
                sw = Switch("Show empty space as transparency")
                sw.setToolTip("On: a full sphere whose opacity equals its occupancy.\n"
                              "Off: a white sector shows the unoccupied part.")
                sw.setChecked(st.partial_transparent)
                sw.toggled.connect(lambda v: (setattr(st, "partial_transparent", v), self.refresh()))
                c.body.addWidget(sw, row, 0, 1, 2)
                row += 1
            if s.has_disorder:
                sw = Switch("Major positions only")
                sw.setToolTip("Hide the less occupied disorder groups. Atoms kept still show their own occupancy.")
                sw.setChecked(st.major_only)
                sw.toggled.connect(lambda v: (setattr(st, "major_only", v), self.request_rebuild()))
                c.body.addWidget(sw, row, 0, 1, 2)
            form.addWidget(c)
