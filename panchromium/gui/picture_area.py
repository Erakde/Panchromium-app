# SPDX-License-Identifier: MIT
"""The picture's size: the working area that the view shows, as in a slide or a page.

"Fit window" lets the view fill the window, as it always did. A set size (17 × 12 cm, say) gives the view that
shape, with dark bands around it, so the view *is* the picture: the crystal, the axes and the legend sit
exactly where Save image and Blender will put them, and nothing moves when the picture is saved."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets

from .theme import BG, BORDER

UNITS = {"cm": 2.54, "in": 1.0, "px": None}     # centimetres per inch; pixels need no conversion
MARGIN = 10                 # px between the window's edge and the picture, so its border shows


def to_pixels(value: float, unit: str, dpi: int) -> int:
    per_inch = UNITS[unit]
    return max(1, round(value if per_inch is None else value / per_inch * dpi))


def from_pixels(px: int, unit: str, dpi: int) -> float:
    per_inch = UNITS[unit]
    return float(px) if per_inch is None else px / dpi * per_inch


@dataclass(frozen=True)
class PictureSize:
    """A picture `width` × `height` in `unit` (cm, in or px)."""
    width: float
    height: float
    unit: str = "cm"

    @property
    def aspect(self) -> float:
        return self.width / self.height

    def pixels(self, dpi: int) -> tuple[int, int]:
        return to_pixels(self.width, self.unit, dpi), to_pixels(self.height, self.unit, dpi)

    def label(self) -> str:
        num = (lambda v: f"{v:g}") if self.unit != "px" else (lambda v: f"{round(v)}")
        return f"{num(self.width)} × {num(self.height)} {self.unit}"

    def to_text(self) -> str:
        return f"{self.width:g} {self.height:g} {self.unit}"

    @staticmethod
    def from_text(text) -> PictureSize | None:
        """A size written by to_text, or None (Fit window) for anything else."""
        try:
            w, h, unit = str(text).split()
            w, h = float(w), float(h)
        except (TypeError, ValueError):
            return None
        if unit not in UNITS or not (0 < w <= 20000 and 0 < h <= 20000):
            return None
        return PictureSize(w, h, unit)


def fit_rect(outer_w: int, outer_h: int, aspect: float | None) -> QtCore.QRect:
    """Where the view goes in a space `outer_w` × `outer_h`: all of it (aspect None), or the largest rectangle
    of that shape that fits inside the margin, in the middle."""
    if aspect is None:
        return QtCore.QRect(0, 0, outer_w, outer_h)
    room_w, room_h = max(outer_w - 2 * MARGIN, 1), max(outer_h - 2 * MARGIN, 1)
    w, h = (room_w, room_w / aspect) if room_w / room_h < aspect else (room_h * aspect, room_h)
    w, h = max(1, round(w)), max(1, round(h))
    return QtCore.QRect((outer_w - w) // 2, (outer_h - h) // 2, w, h)


class AreaView(QtWidgets.QWidget):
    """Holds the 3D view and gives it the picture's shape (or the whole space, for Fit window)."""

    def __init__(self, view: QtWidgets.QWidget, parent=None):
        super().__init__(parent)
        self._view = view
        view.setParent(self)
        self._aspect: float | None = None
        self.setAutoFillBackground(False)

    def set_aspect(self, aspect: float | None):
        self._aspect = aspect
        self._place()
        self.update()

    def resizeEvent(self, e):      # noqa: N802  (Qt's name)
        self._place()
        super().resizeEvent(e)

    def _place(self):
        self._view.setGeometry(fit_rect(self.width(), self.height(), self._aspect))

    def paintEvent(self, e):      # noqa: N802
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(BG).darker(140))
        if self._aspect is not None:
            p.setPen(QtGui.QPen(QtGui.QColor(BORDER), 1))
            p.drawRect(self._view.geometry().adjusted(-1, -1, 0, 0))


class PictureSizeDialog(QtWidgets.QDialog):
    """View ▸ Picture size: Fit window, or a width and height. The view takes the new shape as you type, so
    you see it at once; Cancel puts the old one back. `apply` is called with the size (or None)."""

    def __init__(self, parent, size: PictureSize | None, last: PictureSize, apply):
        super().__init__(parent)
        self.setWindowTitle("Picture size")
        self._apply, self._before = apply, size
        lay = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel("The view takes the picture's shape, so what you see is what Save image\n"
                                "and Blender give: the axes and the legend stay where you put them.")
        note.setObjectName("muted")
        lay.addWidget(note)
        row = QtWidgets.QHBoxLayout()
        self.fit = QtWidgets.QRadioButton("Fit window")
        self.fit.setToolTip("The view fills the window; the picture has the window's shape.")
        self.sized = QtWidgets.QRadioButton("Set size")
        self.sized.setToolTip("The view has this width and height's shape, with bands around it.")
        row.addWidget(self.fit)
        row.addWidget(self.sized)
        row.addStretch()
        lay.addLayout(row)

        grid = QtWidgets.QGridLayout()
        self.w = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.1, maximum=20000)
        self.h = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.1, maximum=20000)
        self.unit = QtWidgets.QComboBox()
        self.unit.addItems(list(UNITS))
        swap = QtWidgets.QToolButton(text="⇅")
        swap.setToolTip("Swap width and height: portrait ⇄ landscape.")
        swap.clicked.connect(self._swap)
        grid.addWidget(QtWidgets.QLabel("Width"), 0, 0)
        grid.addWidget(self.w, 0, 1)
        grid.addWidget(self.unit, 0, 2)
        grid.addWidget(QtWidgets.QLabel("Height"), 1, 0)
        grid.addWidget(self.h, 1, 1)
        grid.addWidget(swap, 1, 2)
        lay.addLayout(grid)
        presets = QtWidgets.QHBoxLayout()
        presets.addWidget(QtWidgets.QLabel("Shape"))
        for text, (pw, ph) in (("Square", (1, 1)), ("4:3", (4, 3)), ("3:2", (3, 2)), ("16:9", (16, 9))):
            b = QtWidgets.QToolButton(text=text)
            b.setToolTip("Keep the width; set the height for this shape.")
            b.clicked.connect(lambda _=False, r=pw / ph: self.h.setValue(self.w.value() / r))
            presets.addWidget(b)
        presets.addStretch()
        lay.addLayout(presets)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        start = size or last
        self._unit = start.unit
        self.unit.setCurrentText(start.unit)
        self._decimals()
        self.w.setValue(start.width)
        self.h.setValue(start.height)
        (self.fit if size is None else self.sized).setChecked(True)
        for sig in (self.w.valueChanged, self.h.valueChanged, self.fit.toggled):
            sig.connect(self._update)
        self.unit.currentTextChanged.connect(self._change_unit)
        self._update()

    def _decimals(self):
        for box in (self.w, self.h):
            box.setDecimals(0 if self._unit == "px" else 2)

    def _swap(self):
        w, h = self.w.value(), self.h.value()
        self.w.blockSignals(True)
        self.w.setValue(h)
        self.w.blockSignals(False)
        self.h.setValue(w)

    def _change_unit(self, unit: str):
        """Keep the same size, in the new unit (counted at 300 dpi between pixels and cm or in)."""
        for box in (self.w, self.h):
            px = to_pixels(box.value(), self._unit, 300)
            box.blockSignals(True)
            box.setDecimals(0 if unit == "px" else 2)
            box.setValue(from_pixels(px, unit, 300))
            box.blockSignals(False)
        self._unit = unit
        self._update()

    def chosen(self) -> PictureSize | None:
        return None if self.fit.isChecked() else PictureSize(self.w.value(), self.h.value(), self._unit)

    def entered(self) -> PictureSize:
        """The width and height in the boxes, even with Fit window on: remembered for next time."""
        return PictureSize(self.w.value(), self.h.value(), self._unit)

    def _update(self, *_):
        for box in (self.w, self.h, self.unit):
            box.setEnabled(self.sized.isChecked())
        self._apply(self.chosen())

    def reject(self):
        self._apply(self._before)
        super().reject()
