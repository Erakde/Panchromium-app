# SPDX-License-Identifier: MIT
"""Clicking and selecting in the view, and the hand edits: fill, grow, complete, add, delete, undo and redo.

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..view import render as render_
from ..view.model import (ItemSet, PolyStyle, add_atoms, add_element_styles, asymmetric_keys, bond_key,
                          bonds_left_unmade, bonds_made_for, box_keys, complete_keys, neighbour_keys, new_atom_keys,
                          polyhedron_atom_keys, single_item, whole_molecule_keys)
from ..view.pick import atoms_in_box, pick
from .widgets import AddAtomDialog
from .common import SELECTION_COLOR, SELECTED, CLICK_SLOP, RANGE_CARD


class Editing:
    def eventFilter(self, obj, e):  # noqa: N802
        """A left click that doesn't move selects. Shift+drag draws a box that selects the atoms in it, and
        Alt+drag pans. The camera still sees every other event, so plain drags rotate."""
        if obj is self.plotter.interactor:
            if self._axes_event(e) or self._legend_event(e) or self._band_event(e) or self._alt_pan(e):
                return True
            if e.type() == QtCore.QEvent.MouseButtonPress and e.button() == Qt.LeftButton:
                self._press = e.position()
            elif e.type() == QtCore.QEvent.MouseButtonRelease and e.button() == Qt.LeftButton:
                if self._press is not None and (e.position() - self._press).manhattanLength() <= CLICK_SLOP:
                    self._click(e.position(), bool(e.modifiers() & Qt.ControlModifier))
                self._press = None
        return super().eventFilter(obj, e)

    def _band_event(self, e) -> bool:
        """Shift+drag draws a box and selects the drawn atoms inside it, in front or behind; Ctrl+Shift+drag
        adds them to the selection. A Shift+click that hardly moves is a plain click. The camera never sees
        these events, so it doesn't pan."""
        kind = e.type()
        if (kind == QtCore.QEvent.MouseButtonPress and e.button() == Qt.LeftButton
                and e.modifiers() & Qt.ShiftModifier and not e.modifiers() & Qt.AltModifier):
            self._band_start = e.position()
            return True
        if self._band_start is None:
            return False
        if kind == QtCore.QEvent.MouseMove:
            if self._band is None:
                self._band = QtWidgets.QRubberBand(QtWidgets.QRubberBand.Rectangle, self.plotter.interactor)
            self._band.setGeometry(QtCore.QRect(self._band_start.toPoint(), e.position().toPoint()).normalized())
            self._band.show()
            return True
        if kind == QtCore.QEvent.MouseButtonRelease and e.button() == Qt.LeftButton:
            start, end = self._band_start, e.position()
            self._band_start = None
            if self._band is not None:
                self._band.hide()
            add = bool(e.modifiers() & Qt.ControlModifier)
            if (end - start).manhattanLength() <= CLICK_SLOP:
                self._click(end, add)
            else:
                self._box_select(start, end, add)
            return True
        return False

    def _alt_pan(self, e) -> bool:
        """Alt+drag pans the camera. VTK pans on Shift+drag, which now draws the selection box, so the press
        reaches the camera with Shift in place of Alt; the moves and release that follow need no change."""
        if not (e.type() == QtCore.QEvent.MouseButtonPress and e.button() == Qt.LeftButton
                and e.modifiers() & Qt.AltModifier):
            return False
        self.plotter.interactor.mousePressEvent(QtGui.QMouseEvent(
            e.type(), e.position(), e.globalPosition(), e.button(), e.buttons(), Qt.ShiftModifier))
        return True

    def _box_select(self, a: QtCore.QPointF, b: QtCore.QPointF, add: bool):
        """Select the atoms inside the box between two widget positions."""
        if not self.scene:
            return
        ren, widget = self.plotter.renderer, self.plotter.interactor
        vx0, vy0, vx1, vy1 = ren.GetViewport()

        def to_view(p: QtCore.QPointF) -> tuple[float, float]:    # widget pixels, y down, to -1..1, y up
            fx, fy = p.x() / widget.width(), 1 - p.y() / widget.height()
            return 2 * (fx - vx0) / (vx1 - vx0) - 1, 2 * (fy - vy0) / (vy1 - vy0) - 1

        m = ren.GetActiveCamera().GetCompositeProjectionTransformMatrix(ren.GetTiledAspectRatio(), -1, 1)
        matrix = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
        found = atoms_in_box(self.scene, self.st, matrix, (*to_view(a), *to_view(b)))
        self._select(self.selection | found if add else found)

    def _ray(self, pos: QtCore.QPointF) -> tuple[np.ndarray, np.ndarray]:
        """The line through a widget position, in world coordinates. VTK counts pixels from the bottom."""
        ren, widget = self.plotter.renderer, self.plotter.interactor
        w, h = ren.GetRenderWindow().GetSize()
        x, y = pos.x() * w / widget.width(), h - 1 - pos.y() * h / widget.height()
        ends = []
        for z in (0.0, 1.0):
            ren.SetDisplayPoint(x, y, z)
            ren.DisplayToWorld()
            p = ren.GetWorldPoint()
            ends.append(np.array(p[:3]) / p[3])
        return ends[0], ends[1] - ends[0]

    def _click(self, pos: QtCore.QPointF, add: bool):
        if not self.scene:
            return
        hit = pick(self.scene, self.st, *self._ray(pos))
        if hit is None:
            if not add:
                self._select(ItemSet())
            return
        item = single_item(hit.kind, hit.key)
        self._select(self.selection ^ item if add else item)

    def _select(self, items: ItemSet):
        self.selection = items
        self._update_edit_actions()
        self._draw_selection()
        self._show_status()
        self._update_atom_card()
        if not self._follow_selection() and self._mat_target == SELECTED:
            self._fill_material_rows()
        self._follow_poly_selection()

    def select_all(self):
        if self.scene:
            self._select(self.scene.all_items())

    def _apply_edits(self, edits: ItemSet):
        if self.st:
            self._apply_state(edits=edits)

    def _state(self) -> dict:
        st = self.st
        return {"structure": self.structure, "picture": st.picture, "edits": st.edits,
                "inserted": st.inserted, "poly_centers": st.poly_centers, "unmade": st.unmade}

    def _apply_state(self, **changes) -> bool:
        """Change the picture as one undoable step. False if that changes nothing."""
        old = self._state()
        new = {**old, **changes}
        if "picture" in changes and "unmade" not in changes:
            new["unmade"] = self._unmade_after(old, new)
        if all(new[k] is old[k] or (k != "structure" and new[k] == old[k]) for k in old):
            return False
        self.history.record(old)
        self._set_state(new)
        return True

    def _set_state(self, state: dict):
        new_structure = state["structure"] is not self.structure
        self.structure = state["structure"]
        for field in ("picture", "edits", "inserted", "poly_centers", "unmade"):
            setattr(self.st, field, state[field])
        self.selection = self.selection - self.st.edits
        if new_structure:
            self._build_controls()
            self._pack_values = None
        self._update_edit_actions()
        self.request_rebuild()

    def _unmade_after(self, old: dict, new: dict) -> frozenset:
        """The bonds left unmade once the picture goes from `old` to `new`: with Auto-connect on, atoms that
        come in get their bonds; with it off, they come in unbonded and the bonds already drawn stay."""
        fields = ("picture", "edits", "inserted", "poly_centers", "unmade")
        if self.act_auto.isChecked():
            return bonds_made_for(self.st, new["picture"], new["edits"])
        return bonds_left_unmade(old["structure"], replace(self.st, **{f: old[f] for f in fields}),
                                 new["structure"], replace(self.st, **{f: new[f] for f in fields}))

    def undo(self):
        if self.st and self.history.can_undo:
            self._set_state(self.history.undo(self._state()))

    def redo(self):
        if self.st and self.history.can_redo:
            self._set_state(self.history.redo(self._state()))

    def _add(self, keys: frozenset, fit: bool = True):
        picture, edits = add_atoms(self.st, keys)
        if self._apply_state(picture=picture, edits=edits):
            self._fit_cam = self._fit_cam or fit
        else:
            self.statusBar().showMessage("No new atoms: they are all in the picture already")

    def fill_asymmetric(self):
        if self.st:
            self._add(asymmetric_keys(self.structure))

    def fill_cell(self):
        if self.st:
            self._add(self._box_keys((0, 0, 0), (1, 1, 1)))

    def _box_keys(self, lo, hi) -> frozenset:
        """The atoms that filling a box adds: cut at its walls, or with molecules drawn whole."""
        if self.st.whole_molecules:
            return whole_molecule_keys(self.structure, self.st, lo, hi, self.st.boundary)
        return box_keys(self.structure, lo, hi, self.st.boundary)

    def show_packing(self):
        """Build ▸ Add range of cells…: open that card (unfolded, even if it was folded) and put the cursor in it."""
        self._show_card(RANGE_CARD)
        if self.st:
            self.pack_spins[0][0].setFocus()

    def fill_range(self):
        lo = [a.value() for a, _ in self.pack_spins]
        hi = [b.value() for _, b in self.pack_spins]
        if any(a > b for a, b in zip(lo, hi)):
            self.statusBar().showMessage("Range of cells: each From must not be above its To")
            return
        keys = self._box_keys(lo, hi)
        if self.pack_replace.isChecked():
            if self._apply_state(picture=keys, edits=replace(self.st.edits, atoms=frozenset())):
                self._fit_cam = True
        else:
            self._add(keys)

    def _seeds(self) -> frozenset:
        """The selected atoms, or every atom in the picture if none are selected."""
        return self.selection.atoms or (self.scene.all_items().atoms if self.scene else frozenset())

    def grow(self):
        if self.st and self.scene:
            self._add(neighbour_keys(self.structure, self.st, self._seeds()), fit=False)

    def complete(self):
        if not (self.st and self.scene):
            return
        keys = complete_keys(self.structure, self.st, self._seeds())
        if keys is None:
            self.statusBar().showMessage("Not completed: these atoms form an extended network, so add a range of cells instead")
        else:
            self._add(keys, fit=False)

    def ask_add_atom(self):
        if self.st:
            dialog = AddAtomDialog(self)
            if dialog.exec():
                self.add_atom(*dialog.values())

    def add_atom(self, element: str, position, use_symmetry: bool = True) -> bool:
        """Add a site to the structure in memory, and its atoms to the picture."""
        try:
            s = self.structure.with_atom(element, position, use_symmetry)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Could not add atom", str(e))
            return False
        add_element_styles(self.st, s)
        picture, edits = add_atoms(self.st, new_atom_keys(s, len(self.structure.frac)))
        return self._apply_state(structure=s, picture=picture, edits=edits)

    def insert_bond(self):
        if not self.st:
            return
        if len(self.selection.atoms) != 2:
            self.statusBar().showMessage("Insert bond: select exactly two atoms (Ctrl+click the second)")
            return
        key = bond_key(*sorted(self.selection.atoms))
        edits = replace(self.st.edits, bonds=self.st.edits.bonds - {key})
        if not self._apply_state(inserted=self.st.inserted | {key}, edits=edits):
            self.statusBar().showMessage("Those two atoms already have a hand-made bond")

    def add_polyhedra(self):
        if not (self.st and self.scene):
            return
        atoms = self.selection.atoms
        if not atoms:
            self.statusBar().showMessage("Add polyhedron: select the centre atoms first")
            return
        sc, st = self.scene, self.st
        for i in range(len(sc.atoms.cart)):
            if sc.atom_key(i) in atoms:
                element = sc.structure.composition(int(sc.atoms.origin[i]))[0][0]
                st.poly_styles.setdefault(element, PolyStyle(whole_element=False))
        self._wanted_polys = atoms
        edits = replace(st.edits, polyhedra=st.edits.polyhedra - atoms)
        neighbours = polyhedron_atom_keys(self.structure, st, atoms)   # they stay if the polyhedron is removed
        if not self._apply_state(poly_centers=st.poly_centers | atoms, edits=edits,
                                 picture=(st.picture or frozenset()) | atoms | neighbours):
            self.request_rebuild()    # styles may have changed even if the state hasn't

    def remove_polyhedra(self):
        if not self.st:
            return
        chosen = self.selection.atoms | self.selection.polyhedra
        if not chosen:
            self.statusBar().showMessage("Remove polyhedron: select the centre atoms or the polyhedra first")
            return
        self._apply_state(poly_centers=self.st.poly_centers - chosen,
                          edits=replace(self.st.edits, polyhedra=self.st.edits.polyhedra | chosen))

    def delete_selected(self):
        if self.st:
            self._apply_state(edits=self.st.edits | self.selection,
                              inserted=self.st.inserted - self.selection.bonds)

    def delete_everything(self):
        """Delete all: every atom, bond and polyhedron. The unit cell, axes and legend are not items, so they stay.
        The picture starts afresh rather than remembering each item as deleted, so a later Fill brings atoms back
        with their bonds and polyhedra."""
        if self.st:
            self._apply_state(picture=frozenset(), edits=ItemSet(), inserted=frozenset(),
                              poly_centers=frozenset(), unmade=frozenset())

    def _delete_all(self, kind: str):
        if self.st and self.scene:
            items = ItemSet(**{kind: getattr(self.scene.all_items(), kind)})
            self._apply_state(edits=self.st.edits | items, inserted=self.st.inserted - items.bonds)

    def _update_edit_actions(self):
        loaded = self.st is not None
        self.act_undo.setEnabled(self.history.can_undo)
        self.act_redo.setEnabled(self.history.can_redo)
        self.act_delete.setEnabled(bool(self.selection))
        self.act_clear.setEnabled(bool(self.selection))
        for act in (self.act_select_all, self.act_del_everything, self.act_del_bonds, self.act_del_polys, self.act_del_atoms,
                    self.act_fill_asym, self.act_fill_cell, self.act_grow, self.act_complete,
                    self.act_add_atom, self.act_insert_bond, self.act_add_poly, self.act_remove_poly):
            act.setEnabled(loaded)
        self.act_restore.setEnabled(loaded and bool(self.st.edits))

    def _draw_selection(self, render: bool = True, visible: bool = True):
        pl = self.plotter
        old = self._actors.pop("selection", None)
        if old is not None:
            pl.remove_actor(old, render=False)
        self._fog.focus = render_.selection_points(self.scene, self.selection) if self.scene else None
        if visible and self.scene and self.selection:
            mesh = render_.selection_mesh(self.scene, self.st, self.selection)
            if mesh is not None:
                self._actors["selection"] = pl.add_mesh(mesh, color=SELECTION_COLOR, opacity=0.45, lighting=False,
                                                        reset_camera=False, render=False)
        if render:
            pl.render()

    def _selection_text(self) -> str:
        sel, sc = self.selection, self.scene
        total = len(sel.atoms) + len(sel.bonds) + len(sel.polyhedra)
        if total == 1 and sc:
            for i in range(len(sc.atoms.cart)):
                if sc.atom_key(i) in sel.atoms:
                    made = " (added by hand)" if sc.structure.added[sc.atoms.origin[i]] else ""
                    return f"Selected: atom {sc.atoms.labels[i]}{made}"
                if sc.atom_key(i) in sel.polyhedra:
                    return f"Selected: polyhedron around {sc.atoms.labels[i]}"
            for b, (i, j) in enumerate(sc.pairs.tolist()):
                if sc.bond_key(b) in sel.bonds:
                    length = np.linalg.norm(sc.atoms.cart[i] - sc.atoms.cart[j])
                    return f"Selected: bond {sc.atoms.labels[i]}–{sc.atoms.labels[j]}, {length:.3f} Å"
        counts = ((len(sel.atoms), "atoms"), (len(sel.bonds), "bonds"), (len(sel.polyhedra), "polyhedra"))
        return "Selected: " + ", ".join(f"{n} {name}" for n, name in counts if n) if total else ""

    def _show_status(self):
        sc = self.scene
        if not sc:
            return
        npoly = sum(len(p.centers) for p in sc.polyhedra.values())
        text = f"{len(sc.atoms.cart)} atoms · {len(sc.pairs)} bonds · {npoly} polyhedra"
        chosen = self._selection_text()
        self.statusBar().showMessage(f"{text}  |  {chosen}" if chosen else text)
