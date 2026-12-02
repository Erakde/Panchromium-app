# SPDX-License-Identifier: MIT
"""File menu: PNG images (with the Save image dialog), glTF, the Blender script, and .pchr picture files.

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..export.blender import export_bpy_script, export_gltf
from ..view import render as render_
from ..view.model import EditHistory, ItemSet
from ..core.directions import MAX_DISTANCE, MIN_DISTANCE
from ..view.project import SUFFIX, load_picture, save_picture
from .image_dialog import ImageDialog
from .picture_area import PictureSize, PictureSizeDialog
from . import looks


class Saving:
    def _need_scene(self) -> bool:
        if not self.scene:
            self.statusBar().showMessage("Open a structure first")
        return self.scene is not None

    def _save(self, action, message: str):
        """Run a save action and report failure in a dialog: the desktop shortcut has no console."""
        try:
            action()
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Could not save", f"{type(e).__name__}: {e}")
        else:
            self.statusBar().showMessage(message)

    def export_script(self):
        if self._need_scene():
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Blender script", f"{self.structure.name}_blender.py", "Python (*.py)")
            if p:
                rs = replace(self._render, output=str(self._render_file(self._render.engine)))
                look = self._blender_look(rs.long_side)
                self._save(lambda: export_bpy_script(self.scene, self.st, p, look, rs),
                           f"Saved {p} — in Blender: Scripting ▸ Open ▸ Run, then F12 to render")

    def export_gltf(self):
        if self._need_scene():
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "glTF", f"{self.structure.name}.gltf", "glTF (*.gltf)")
            if p:
                self._save(lambda: export_gltf(self.scene, self.st, p), f"Saved {p}")

    def save_image(self):
        """Save image (PNG): ask for its dpi (and width, when the picture fits the window; see image_dialog),
        then draw the whole view and write it."""
        if not self._need_scene():
            return
        dialog = ImageDialog(self, lambda: tuple(self.plotter.render_window.GetSize()), self._prefs,
                             self._picture_size)
        if not dialog.exec():
            return
        plan = dialog.plan()
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Image", f"{self.structure.name}.png", "PNG (*.png)")
        if not p:
            return
        if not p.lower().endswith(".png"):
            p += ".png"
        render_.set_overlay_scale(self.plotter, plan.scale)
        self._draw_selection(visible=False)   # the highlight is not part of the figure
        self._draw_plate(scale=plan.scale, hints=False)
        self._scale_strokes(plan.scale)
        try:
            self._save(lambda: self._write_png(p, plan),
                       f"Saved {p}: {plan.width} × {plan.height} px at {plan.dpi} dpi")
        finally:
            self._scale_strokes(1)
            render_.set_overlay_scale(self.plotter, 1)
            self._draw_plate()
            self._draw_selection()

    def _write_png(self, path: str, plan):
        """Draw the view `plan.scale` times over, scale it to the size asked for and write it with its dpi."""
        img = self.plotter.screenshot(None, return_img=True, scale=plan.scale)
        img = np.ascontiguousarray(np.asarray(img)[..., :3].astype(np.uint8))
        q = QtGui.QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QtGui.QImage.Format_RGB888).copy()
        q = q.scaled(plan.width, plan.height, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        dots = round(plan.dpi / 0.0254)               # PNG keeps dots per metre
        q.setDotsPerMeterX(dots)
        q.setDotsPerMeterY(dots)
        if not q.save(path, "PNG"):
            raise OSError(f"could not write {path}")

    def set_picture_size(self, size, remember: bool = True):
        """Give the view the picture's shape (a PictureSize), or let it fill the window (None)."""
        self._picture_size = size
        self._area.set_aspect(None if size is None else size.aspect)
        self.act_picture_size.setText(f"Picture size ({size.label() if size else 'Fit window'})…")
        if remember:
            self._prefs.setValue("image/area", size.to_text() if size else "")

    def ask_picture_size(self):
        """View ▸ Picture size: the view follows the boxes while the dialog is open; Cancel puts it back."""
        before = self._picture_size
        dialog = PictureSizeDialog(self, before, self._last_size,
                                   lambda size: self.set_picture_size(size, remember=False))
        if not dialog.exec():
            self.set_picture_size(before, remember=False)
            return
        self._last_size = dialog.entered()
        self._prefs.setValue("image/area_last", self._last_size.to_text())
        self.set_picture_size(dialog.chosen())
        if self._picture_size is not None:
            self.statusBar().showMessage("The view now has the picture's shape: Save image and Blender use it")

    def save_picture_file(self, ask: bool = False):
        """File ▸ Save: the picture to its .pchr file (asking where the first time, or with Save as)."""
        if not self._need_scene() or self._cif_text is None:
            return
        p = self._picture_path
        if ask or not p:
            start = str(Path(p or self._cif_name or self.structure.name).with_suffix(SUFFIX))
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save picture", start,
                                                         f"Panchromium picture (*{SUFFIX})")
            if not p:
                return
            if not p.lower().endswith(SUFFIX):
                p += SUFFIX

        def write():
            save_picture(p, self._cif_text, self._cif_name, self.structure, self.st, self._current_look(),
                         self._view_state())
            self._picture_path = p
            self.setWindowTitle(f"Panchromium | {Path(p).name}")

        self._save(write, f"Saved {p}")

    def open_picture_file(self, path: str):
        """Open a picture saved with File ▸ Save: the structure, what was built, its looks, the style
        (which becomes the style's look here too) and the view."""
        try:
            data = load_picture(path)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Could not open", f"{Path(path).name}: {e}")
            return
        self.structure, self.st = data["structure"], data["settings"]
        self._cif_text = data["cif"]
        self._cif_name = data["cif_name"] or Path(path).with_suffix(".cif").name
        self._picture_path = path
        self.history = EditHistory()
        self._reset_poly_editor()
        self.selection = ItemSet()
        self.scene = None
        view = data["view"] if isinstance(data["view"], dict) else None
        level = 1.0
        if view is not None:
            self.act_auto.setChecked(bool(view.get("auto_connect", True)))
            try:
                self._persp_distance = min(max(float(view.get("distance", self._persp_distance)), MIN_DISTANCE),
                                           MAX_DISTANCE)
            except (TypeError, ValueError):
                pass
            try:
                level = min(max(float(view.get("light_level", 1.0)), 0.0), 1.0)
            except (TypeError, ValueError):
                pass
            (self.act_persp if view.get("perspective") else self.act_ortho).setChecked(True)
            if "picture_size" in view:        # older files have none: the size stays as it is
                self.set_picture_size(PictureSize.from_text(view["picture_size"]))
        self._render = replace(self._render, light_level=level)
        self._pending_view = view
        self.setWindowTitle(f"Panchromium | {Path(path).name}")
        self._pack_values = [(0, 1)] * 3
        look = looks.clean(data["look"])
        if look is not None:
            self._apply_look_dict(look)        # builds the panel too
        else:
            self._build_controls()
        self._pack_values = None
        self._update_connect_state()
        self._update_edit_actions()
        self._rebuild(reset_camera=view is None)
