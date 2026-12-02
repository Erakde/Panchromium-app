# SPDX-License-Identifier: MIT
"""Save image: the size and resolution of the PNG.

The PNG is always the whole view. With View ▸ Picture size set (see picture_area), the view already has the
picture's shape, so its width and height come from there and only the dpi is asked; with Fit window the
width is asked and the height follows the window's shape. Either way the picture is drawn at a few times the
view's size and scaled down to the pixels asked for, which smooths every edge further on top of the view's
own anti-aliasing, and the PNG carries its dpi so other programs print it at that size."""
from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6 import QtCore, QtWidgets

from .picture_area import UNITS, PictureSize, from_pixels, to_pixels

MAX_PIXELS = 20000          # px, the longest side a PNG may have
MAX_SCALE = 10              # the most times the window is drawn over

__all__ = ["ImageDialog", "ImagePlan", "plan_image", "to_pixels", "from_pixels"]


@dataclass(frozen=True)
class ImagePlan:
    """What to draw and write: the view is drawn `scale` times over and scaled to `width` × `height` px."""
    scale: int
    width: int
    height: int
    dpi: int


def plan_image(view_w: int, view_h: int, size: PictureSize | None, width: float, unit: str, dpi: int) -> ImagePlan:
    """The plan for a PNG of the picture `size` at `dpi`, or (size None: Fit window) `width` wide in `unit`
    with the view's shape, from a view of `view_w` × `view_h` px."""
    view_w, view_h = max(view_w, 1), max(view_h, 1)
    if size is None:
        out_w = min(to_pixels(width, unit, dpi), MAX_PIXELS)
        out_h = max(1, round(out_w * view_h / view_w))
    else:
        out_w, out_h = size.pixels(dpi)
        out_w = min(out_w, MAX_PIXELS)
    if out_h > MAX_PIXELS:
        out_w, out_h = max(1, round(out_w * MAX_PIXELS / out_h)), MAX_PIXELS
    if out_w > MAX_PIXELS:
        out_w, out_h = MAX_PIXELS, max(1, round(out_h * MAX_PIXELS / out_w))
    scale = max(1, math.ceil(out_w / view_w))
    if scale * view_w < 1.5 * out_w:          # draw at least half as large again, then scale down: smoother
        scale += 1
    return ImagePlan(min(scale, MAX_SCALE), out_w, out_h, dpi)


class ImageDialog(QtWidgets.QDialog):
    """Asks for the PNG's dpi, and its width when the picture fits the window."""

    def __init__(self, parent, view_size, prefs: QtCore.QSettings, size: PictureSize | None):
        super().__init__(parent)
        self.setWindowTitle("Save image")
        self._view = view_size          # callable: the view's size in px (width, height)
        self._prefs, self._size = prefs, size
        lay = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QLabel(f"Picture size: {size.label()}" if size else "Picture size: Fit window")
        head.setToolTip("Set under View ▸ Picture size. The PNG shows the whole view.")
        lay.addWidget(head)

        grid = QtWidgets.QGridLayout()
        self.w = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.1, maximum=20000)
        self.h = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.1, maximum=20000)
        self.h.setEnabled(False)
        self.h.setToolTip("Follows the view's shape.")
        self.unit = QtWidgets.QComboBox()
        for u in UNITS:
            self.unit.addItem(u)
        self.dpi = QtWidgets.QSpinBox(minimum=72, maximum=2400, singleStep=50, suffix=" dpi")
        self.dpi.setToolTip("Dots per inch. 300 is the usual minimum for print and journals; 600 for line art.")
        presets = QtWidgets.QHBoxLayout()
        for d in (300, 600):
            b = QtWidgets.QToolButton(text=str(d))
            b.clicked.connect(lambda _=False, d=d: self.dpi.setValue(d))
            presets.addWidget(b)
        grid.addWidget(QtWidgets.QLabel("Width"), 0, 0)
        grid.addWidget(self.w, 0, 1)
        grid.addWidget(self.unit, 0, 2)
        grid.addWidget(QtWidgets.QLabel("Height"), 1, 0)
        grid.addWidget(self.h, 1, 1)
        grid.addWidget(QtWidgets.QLabel("Resolution"), 2, 0)
        grid.addWidget(self.dpi, 2, 1)
        grid.addLayout(presets, 2, 2)
        lay.addLayout(grid)
        self.info = QtWidgets.QLabel()
        self.info.setObjectName("muted")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        unit = size.unit if size else str(prefs.value("image/unit", "cm"))
        self._unit = unit if unit in UNITS else "cm"
        self.unit.setCurrentText(self._unit)
        self._decimals()
        self.dpi.setValue(int(prefs.value("image/dpi", 300, type=int)))
        if size is None:
            self.w.setValue(float(prefs.value("image/width", 17.0, type=float)))
        else:
            self.w.setEnabled(False)
            self.w.setToolTip("Set under View ▸ Picture size.")
        for sig in (self.w.valueChanged, self.dpi.valueChanged):
            sig.connect(self._update)
        self.unit.currentTextChanged.connect(self._change_unit)
        self._update()

    def _decimals(self):
        for box in (self.w, self.h):
            box.setDecimals(0 if self._unit == "px" else 2)

    def _change_unit(self, unit: str):
        """Keep the same size, in the new unit."""
        px = to_pixels(self.w.value(), self._unit, self.dpi.value())
        self._unit = unit
        self._decimals()
        self.w.blockSignals(True)
        self.w.setValue(from_pixels(px, unit, self.dpi.value()))
        self.w.blockSignals(False)
        self._update()

    def plan(self) -> ImagePlan:
        vw, vh = self._view()
        return plan_image(vw, vh, self._size, self.w.value(), self._unit, self.dpi.value())

    def _update(self, *_):
        p = self.plan()
        for box, px in ((self.w, p.width), (self.h, p.height)):
            if box is self.w and self._size is None:
                continue
            box.blockSignals(True)
            box.setValue(from_pixels(px, self._unit, p.dpi))
            box.blockSignals(False)
        cm = (p.width / p.dpi * 2.54, p.height / p.dpi * 2.54)
        self.info.setText(f"{p.width} × {p.height} px, {cm[0]:.1f} × {cm[1]:.1f} cm at {p.dpi} dpi. "
                          f"Drawn at {p.scale}× the view and scaled down, for smooth edges.")

    def done(self, result: int):     # noqa: D401  (Qt's name) accept, reject and closing all end here
        if result:
            self._prefs.setValue("image/dpi", self.dpi.value())
            if self._size is None:
                self._prefs.setValue("image/unit", self._unit)
                self._prefs.setValue("image/width", self.w.value())
        super().done(result)
