# SPDX-License-Identifier: MIT
"""The Style tab's Materials card: ready-made and own materials, the sliders, metal reflections.

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

import json
from dataclasses import replace

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..view.model import AtomLook, element_material
from ..view.styles import (MATERIAL_PARAMS, MATERIAL_TIPS, MATERIALS, STYLE_MATERIAL, STYLES, Material,
                           material_from_dicts)
from .widgets import Fold, Switch, muted, tagged_button
from .common import BOND_TARGET, MATERIAL_LABELS, MATERIAL_SLIDER_TIPS, SELECTED


class MaterialsCard:
    def _load_material(self, style: str) -> Material:
        """The material of all atoms and bonds in a style, as last chosen, or the style's ready-made one."""
        try:
            d = json.loads(self._prefs.value(f"view/material/{style}", "") or "null")
        except ValueError:
            d = None
        return (Material.from_dict(d) if isinstance(d, dict) else None) or MATERIALS[STYLES[style].default_material]

    def _load_custom_materials(self) -> list[Material]:
        try:
            return material_from_dicts(json.loads(self._prefs.value("view/custom_materials", "") or "[]"))
        except ValueError:
            return []

    def _update_reflections(self, render: bool = True):
        """The room metals reflect: from the lights, the ambient and the background."""
        bg = self._bg_colors() or STYLES[self._style].background
        self._reflections.set(self._lighting, bg, self._reflect_on)
        if render:
            self.plotter.render()

    def _set_reflections(self, on: bool):
        self._reflect_on = on
        self._prefs.setValue("view/reflections", on)
        self._update_reflections(render=False)
        self.refresh()

    def _selected_atoms(self) -> list[tuple[tuple, str]]:
        """(key, element) of the selected atoms that can have a look of their own: not partial or shared sites."""
        sc, keys = self.scene, self.selection.atoms
        if not sc or not keys:
            return []
        partial = sc.structure.partial[sc.atoms.origin]
        return [(sc.atom_key(i), str(sc.atoms.symbols[i])) for i in range(len(sc.atoms.cart))
                if not partial[i] and sc.atom_key(i) in keys]

    def _selected_bonds(self) -> list[tuple]:
        """Keys of the selected bonds that are in the picture."""
        sc, keys = self.scene, self.selection.bonds
        if not sc or not keys:
            return []
        return [sc.bond_key(b) for b in range(len(sc.pairs)) if sc.bond_key(b) in keys]

    def _target_material(self) -> Material | None:
        """The material of what the card edits: all atoms, one element, one pair's bonds or the selected atoms and
        bonds (None: it follows all atoms, or for selected items their usual one). Selected items of different
        materials show None."""
        if self._mat_target == SELECTED:
            mats = {(self.st.atom_looks.get(k) or AtomLook()).material for k, _ in self._selected_atoms()}
            mats |= {self.st.bond_looks.get(k) for k in self._selected_bonds()}
            return mats.pop() if len(mats) == 1 else None
        rule = self._target_bond_rule()
        if rule is not None:
            return rule.material
        if self._mat_target and self.st and self._mat_target in self.st.atom_styles:
            return self.st.atom_styles[self._mat_target].material
        return self._material

    def _target_bond_rule(self):
        """The bond rule the card edits, when its target is the bonds of one pair; else None."""
        t = self._mat_target
        if not (self.st and isinstance(t, str) and t.startswith(BOND_TARGET)):
            return None
        return next((r for r in self.st.bond_rules if f"{r.a}-{r.b}" == t[len(BOND_TARGET):]), None)

    def _follow_selection(self) -> bool:
        """The Materials card's Apply to follows the selection: selecting atoms or bonds switches it to them, and
        clearing the selection goes back to what it was. True when it switched (and so refilled the card)."""
        chosen = bool(self._selected_atoms() or self._selected_bonds())
        if chosen and self._mat_target != SELECTED:
            self._mat_target_before = self._mat_target
            self._mat_target = SELECTED
        elif not chosen and self._mat_target == SELECTED and self._mat_target_before is not None:
            self._mat_target, self._mat_target_before = self._mat_target_before, None
        else:
            return False
        box = self._mat_target_box
        if box is not None:
            i = box.findData(self._mat_target)
            if i < 0:                       # gone since (a new structure): all atoms
                self._mat_target, i = "", box.findData("")
            box.blockSignals(True)
            box.setCurrentIndex(i)
            box.blockSignals(False)
        self._fill_material_rows()
        return True

    def _bond_materials_changed(self):
        """A pair's colour or material changed on the Bonds tab: the Materials card shows it, and the view."""
        if self._target_bond_rule() is not None:
            self._fill_material_rows()
        else:
            self._update_material_status()
        self.refresh()

    def _shown_material(self) -> Material:
        """What the sliders show: the target's material, or what it falls back on."""
        m = self._target_material()
        if m is None and self._mat_target == SELECTED:
            chosen = self._selected_atoms()
            if chosen:
                m = element_material(self.st, chosen[0][1], self._material)
        if m is None and self._mat_target:
            m = self._material
        return m or STYLES[self._style].own_material

    def _set_material(self, material: Material | None, rows: bool = True):
        """Give the target this material; None, for one element, goes back to all atoms' material, or for
        selected atoms to their elements'. All atoms always have one; each style keeps its own."""
        rule = self._target_bond_rule()
        if self._mat_target == SELECTED:
            bonds = self._selected_bonds()
            if not self._selected_atoms() and not bonds:
                self.statusBar().showMessage("Select atoms or bonds in the view first (click, Ctrl+click to add, "
                                             "Shift+drag for a box). Polyhedra: Polyhedron look card.")
                self._update_material_status()      # no button stays pressed for a change that was not made
                return
            if self._selected_atoms():
                self._set_looks(material=material)
                self._update_atom_card()
            for k in bonds:
                if material is None:
                    self.st.bond_looks.pop(k, None)
                else:
                    self.st.bond_looks[k] = material
        elif rule is not None:
            rule.material = material
        elif self._mat_target and self.st and self._mat_target in self.st.atom_styles:
            self.st.atom_styles[self._mat_target].material = material
        else:
            self._mat_target = ""
            if material is None:
                return
            self._material = material
            key = f"view/material/{self._style}"
            if material == MATERIALS[STYLES[self._style].default_material]:
                self._prefs.remove(key)
            else:
                self._prefs.setValue(key, json.dumps(material.to_dict()))
        if rows:
            self._fill_material_rows()
            self.refresh()
        else:
            self._update_material_status()
            self._mat_timer.start()

    def _tune_material(self, param: str, value: float):
        """A slider moved: the target's material with that one value changed."""
        new = replace(self._shown_material(), **{param: value})
        named = next((m for m in (*MATERIALS.values(), *self._custom_materials) if m.same_surface(new)), None)
        self._set_material(replace(new, name=named.name if named else "Custom"), rows=False)

    def _save_custom_material(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Save material", "Name for this material:")
        name = name.strip()
        if not ok or not name:
            return
        if name in MATERIALS or name in (STYLE_MATERIAL, "Custom"):
            QtWidgets.QMessageBox.information(self, "Save material",
                                              f"“{name}” is a ready-made name; pick another.")
            return
        m = replace(self._shown_material(), name=name)
        self._custom_materials = [c for c in self._custom_materials if c.name != name] + [m]
        self._store_custom_materials()
        self._set_material(m)

    def _delete_custom_material(self, name: str):
        self._custom_materials = [c for c in self._custom_materials if c.name != name]
        self._store_custom_materials()
        self._fill_material_rows()

    def _store_custom_materials(self):
        self._prefs.setValue("view/custom_materials", json.dumps([m.to_dict() for m in self._custom_materials]))
        self._update_atom_card()          # its material list shows them too
        self._cell_materials()            # and the Unit cell card's

    def _material_status(self) -> str:
        text = f"All atoms: {self._material.name}."
        own = [f"{el} {s.material.name}" for el, s in self.st.atom_styles.items() if s.material] if self.st else []
        if own:
            text += " Own material: " + ", ".join(own) + "."
        bonds = [f"{r.a}–{r.b} {r.material.name}" for r in self.st.bond_rules if r.material] if self.st else []
        if bonds:
            text += " Bonds: " + ", ".join(bonds) + "."
        n_own = sum(1 for lk in self.st.atom_looks.values() if lk.material) if self.st else 0
        if n_own:
            text += f" {n_own} single atom{'s' if n_own > 1 else ''} with a material of {'their' if n_own > 1 else 'its'} own."
        n_bonds = len(self.st.bond_looks) if self.st else 0
        if n_bonds:
            text += f" {n_bonds} single bond{'s' if n_bonds > 1 else ''} with a material of {'their' if n_bonds > 1 else 'its'} own."
        if self._mat_target == SELECTED and not self._selected_atoms() and not self._selected_bonds():
            text += (" Select atoms or bonds in the view (click, Ctrl+click, or Shift+drag a box) to give them a"
                     " material.")
        if STYLES[self._style].shader == "pencil":
            text += " The Pencil-hatched style draws in pencil, so materials show only in the Blender script."
        return text

    def _update_material_status(self):
        if self._mat_status is not None:
            self._mat_status.setText(self._material_status())
        current = self._target_material()
        for name, b in self._mat_buttons.items():    # the button of the material in use stays pressed
            b.setChecked(current.name == name if current is not None else name is None)

    def _material_card(self):
        c = self._card("Materials")
        self._mat_status = muted("")
        c.body.addWidget(self._mat_status, 0, 0, 1, 2)
        target = QtWidgets.QComboBox()
        self._mat_target_box = target
        self._fill_mat_targets(rows=False)
        target.setToolTip("What the material is for: every atom and its bonds, the atoms and bonds selected in\n"
                          "the view (a selected atom also its half of each two-tone bond), one element only, or\n"
                          "the bonds of one pair (the pairs the Bonds tab switches on, and those of bonds added\n"
                          "by hand). It switches to the selection by itself when you select atoms or\n"
                          "bonds, and back when you clear the selection. An element's, a pair's, or a single\n"
                          "atom's or bond's own material is kept when the material for all atoms changes.")
        target.currentIndexChanged.connect(lambda _: (setattr(self, "_mat_target", target.currentData()),
                                                      setattr(self, "_mat_target_before", None),
                                                      self._fill_material_rows()))
        row = QtWidgets.QHBoxLayout()
        name = QtWidgets.QLabel("Apply to")
        name.setMinimumWidth(64)
        row.addWidget(name)
        row.addWidget(target, 1)
        c.body.addLayout(row, 1, 0, 1, 2)
        box = QtWidgets.QWidget()
        self._mat_box = QtWidgets.QVBoxLayout(box)
        self._mat_box.setContentsMargins(0, 0, 0, 0)
        self._mat_box.setSpacing(8)
        c.body.addWidget(box, 2, 0, 1, 2)
        reflect = Switch("Reflections on metals")
        reflect.setToolTip("On: metals mirror a soft studio room with a bright patch for each light, as in Blender.\n"
                           "Off: metals get a plain coloured highlight. Drawing is a little lighter on slow\n"
                           "graphics cards, and changing the lights is quicker.")
        reflect.setChecked(self._reflect_on)
        reflect.toggled.connect(self._set_reflections)
        c.body.addWidget(reflect, 3, 0, 1, 2)
        c.body.addWidget(muted("Materials change the finish, not the colours. The view shows a close likeness; "
                               "the Blender script gets them exactly."), 4, 0, 1, 2)
        self.forms["Style"].addWidget(c)
        self._fill_material_rows()

    def _fill_mat_targets(self, rows: bool = True):
        """Apply to's list: all, the selection, each element, and the bonds of each pair the Bonds tab switches
        on, or that has bonds added by hand (Insert bond) in the picture. Pairs switched off with no bonds
        drawn are left out: there is nothing to give a material. `rows`: refill the card if the target went."""
        box, st, sc = self._mat_target_box, self.st, self.scene
        if box is None:
            return
        by_hand = set(sc.rule_idx.tolist()) if sc is not None and st is not None else set()
        items = [("All atoms and bonds", "")]
        if st:
            items.append(("Selected atoms and bonds", SELECTED))
            items += [(f"{el} only", el) for el in st.atom_styles]
            for n, rule in enumerate(st.bond_rules):
                if rule.enabled or n in by_hand:
                    items.append((f"{rule.a}–{rule.b} bonds" + ("" if rule.enabled else " (added by hand)"),
                                  BOND_TARGET + f"{rule.a}-{rule.b}"))
        if items == [(box.itemText(i), box.itemData(i)) for i in range(box.count())]:
            return
        gone = self._mat_target not in [d for _, d in items]
        if gone:
            self._mat_target = ""
        box.blockSignals(True)
        box.clear()
        for text, data in items:
            box.addItem(text, data)
        box.setCurrentIndex(box.findData(self._mat_target))
        box.blockSignals(False)
        if gone and rows:
            self._fill_material_rows()

    def _fill_material_rows(self):
        """Ready-made and saved materials as buttons, then one slider per value of the shown material."""
        box = self._mat_box
        if box is None:
            return
        while box.count():
            it = box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        current = self._target_material()
        self._mat_buttons = {}

        def button(text: str, tip: str, chosen: bool, slot, blender: bool = False) -> QtWidgets.QToolButton:
            b = tagged_button(text) if blender else QtWidgets.QToolButton(text=text)
            b.setCheckable(True)
            b.setChecked(chosen)
            b.setToolTip(tip)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            b.clicked.connect(lambda _=False: slot())
            return b

        grid_w = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(grid_w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        first = (button("Usual material", "Selected atoms follow their element's material again,\n"
                        "selected bonds their pair's (or their atoms').",
                        current is None, lambda: self._set_material(None)) if self._mat_target == SELECTED else
                 button("Same as atoms", "Two-tone bonds: each half takes its atom's material.\n"
                        "Bonds of one colour: the material for all atoms and bonds.", current is None,
                        lambda: self._set_material(None)) if self._target_bond_rule() is not None else
                 button("Same as all", "Follow the material for all atoms and bonds.", current is None,
                        lambda: self._set_material(None)) if self._mat_target else None)
        default = STYLES[self._style].default_material if not self._mat_target else None   # all atoms only

        def label(n: str) -> str:
            return f"{n} (default)" if n == default else n

        def tip(n: str) -> str:
            own = f"\nThe {self._style} style starts with it: click to go back to it." if n == default else ""
            return MATERIAL_TIPS.get(n, "") + own

        named = [button(label(n), tip(n), current is not None and current.name == n,
                        lambda m=m: self._set_material(m), blender=bool(m.lamp)) for n, m in MATERIALS.items()]
        self._mat_buttons = dict(zip(MATERIALS, named))
        buttons = named
        if first is not None:                  # all atoms always have a material: nothing to follow
            self._mat_buttons[None] = first
            buttons = [first] + named
        for k, b in enumerate(buttons):
            grid.addWidget(b, k // 3, k % 3)
        box.addWidget(grid_w)

        if self._custom_materials:
            box.addWidget(muted("Your materials (right-click one to delete it)"))
            mine_w = QtWidgets.QWidget()
            mine = QtWidgets.QGridLayout(mine_w)
            mine.setContentsMargins(0, 0, 0, 0)
            mine.setSpacing(6)
            for k, m in enumerate(self._custom_materials):
                b = button(m.name, "Your saved material. Right-click to delete it.",
                           current is not None and current.name == m.name, lambda m=m: self._set_material(m))
                b.setContextMenuPolicy(Qt.CustomContextMenu)
                b.customContextMenuRequested.connect(
                    lambda _pos, n=m.name, b=b: self._confirm_delete_material(n, b))
                mine.addWidget(b, k // 3, k % 3)
                self._mat_buttons[m.name] = b
            box.addWidget(mine_w)
        self._update_material_status()

        shown = self._shown_material()
        fold = Fold("Adjust material…", "materials")
        fold.head.setToolTip("The material's values as sliders, to tune it and save it as your own.")
        for param in MATERIAL_PARAMS:
            fold.body.addWidget(self._slider_row(
                MATERIAL_LABELS[param], 0, 100, round(getattr(shown, param) * 100), MATERIAL_SLIDER_TIPS[param],
                lambda v, p=param: self._tune_material(p, v / 100), blender=param == "lamp"))
        save = QtWidgets.QToolButton(text="Save as my material…")
        save.setToolTip("Keep these values as a button of your own, for this and later sessions.")
        save.clicked.connect(self._save_custom_material)
        fold.body.addWidget(save, 0, Qt.AlignLeft)
        box.addWidget(fold)

    def _confirm_delete_material(self, name: str, anchor: QtWidgets.QWidget):
        menu = QtWidgets.QMenu(anchor)
        menu.addAction(f"Delete “{name}”", lambda: self._delete_custom_material(name))
        menu.exec(QtGui.QCursor.pos())
