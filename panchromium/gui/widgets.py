# SPDX-License-Identifier: MIT
"""Custom modern widgets: toggle switch, colour popover (SV square + hue bar + swatches), cards."""
from __future__ import annotations

import json

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import theme

PRESETS = ["#ef4444", "#f97316", "#f59e0b", "#eab308", "#84cc16", "#22c55e", "#14b8a6", "#06b6d4",
           "#3b82f6", "#6366f1", "#8b5cf6", "#d946ef", "#ec4899", "#f43f5e", "#ffffff", "#e5e7eb",
           "#9ca3af", "#6b7280", "#374151", "#111827"]


class Switch(QtWidgets.QCheckBox):
    """iOS-style toggle. The text may be rich text, e.g. "Labels <i>a</i>, <i>b</i>, <i>c</i>"."""

    def __init__(self, text: str = ""):
        super().__init__(text)
        self.setCursor(Qt.PointingHandCursor)
        self._pos = 1.0 if self.isChecked() else 0.0
        self._anim = QtCore.QVariantAnimation(self, duration=120, valueChanged=self._set_pos)
        self.toggled.connect(self._animate)

    def _set_pos(self, v):
        self._pos = v
        self.update()

    def _animate(self, on):
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def setChecked(self, on):  # noqa: N802
        super().setChecked(on)
        self._pos = 1.0 if on else 0.0

    def _rich(self) -> QtGui.QTextDocument | None:
        """The text laid out as rich text when it has tags in it, or None for plain text."""
        if "<" not in self.text():
            return None
        doc = QtGui.QTextDocument()
        doc.setDocumentMargin(0)
        doc.setDefaultFont(self.font())
        doc.setHtml(f"<span style='color:{theme.TEXT}'>{self.text()}</span>")
        return doc

    def sizeHint(self):  # noqa: N802
        doc = self._rich()
        width = doc.idealWidth() if doc else self.fontMetrics().horizontalAdvance(self.text())
        return QtCore.QSize(38 + (8 + int(width + 1) if self.text() else 0), 22)

    def hitButton(self, pos):  # noqa: N802
        return self.rect().contains(pos)

    def paintEvent(self, _):  # noqa: N802
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.4)               # greyed out: the switch has no effect right now
        track = QtCore.QRectF(0, 3, 36, 16)
        p.setPen(Qt.NoPen)
        off, on = QtGui.QColor(theme.BORDER), QtGui.QColor(theme.ACCENT)
        t = self._pos
        p.setBrush(QtGui.QColor(*(int(off.getRgb()[i] + (on.getRgb()[i] - off.getRgb()[i]) * t) for i in range(3))))
        p.drawRoundedRect(track, 8, 8)
        p.setBrush(QtGui.QColor("white"))
        p.drawEllipse(QtCore.QPointF(9 + 18 * t, 11), 6.5, 6.5)
        doc = self._rich()
        if doc:
            p.translate(46, (self.height() - doc.size().height()) / 2)
            doc.drawContents(p)
        elif self.text():
            p.setPen(QtGui.QColor(theme.TEXT))
            p.drawText(QtCore.QRectF(46, 0, self.width() - 46, self.height()), Qt.AlignVCenter, self.text())


class _SV(QtWidgets.QWidget):
    changed = QtCore.Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setFixedSize(200, 140)
        self.h, self.s, self.v = 0.0, 1.0, 1.0
        self.setCursor(Qt.CrossCursor)

    def paintEvent(self, _):  # noqa: N802
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect())
        path = QtGui.QPainterPath()
        path.addRoundedRect(r, 8, 8)
        p.setClipPath(path)
        p.fillRect(r, QtGui.QColor.fromHsvF(self.h, 1, 1))
        g = QtGui.QLinearGradient(r.topLeft(), r.topRight())
        g.setColorAt(0, QtGui.QColor("white"))
        g.setColorAt(1, QtGui.QColor(255, 255, 255, 0))
        p.fillRect(r, g)
        g = QtGui.QLinearGradient(r.topLeft(), r.bottomLeft())
        g.setColorAt(0, QtGui.QColor(0, 0, 0, 0))
        g.setColorAt(1, QtGui.QColor("black"))
        p.fillRect(r, g)
        p.setClipping(False)
        x, y = self.s * r.width(), (1 - self.v) * r.height()
        p.setPen(QtGui.QPen(QtGui.QColor("white"), 2))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QtCore.QPointF(x, y), 6, 6)

    def _pick(self, e):
        self.s = min(max(e.position().x() / self.width(), 0), 1)
        self.v = 1 - min(max(e.position().y() / self.height(), 0), 1)
        self.update()
        self.changed.emit(self.s, self.v)

    mousePressEvent = mouseMoveEvent = _pick  # noqa: N815


class _Hue(QtWidgets.QWidget):
    changed = QtCore.Signal(float)

    def __init__(self):
        super().__init__()
        self.setFixedSize(200, 14)
        self.h = 0.0

    def paintEvent(self, _):  # noqa: N802
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(0, 2, self.width(), 10)
        g = QtGui.QLinearGradient(r.topLeft(), r.topRight())
        for i in range(7):
            g.setColorAt(i / 6, QtGui.QColor.fromHsvF(min(i / 6, 0.999), 1, 1))
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawRoundedRect(r, 5, 5)
        p.setBrush(QtGui.QColor("white"))
        p.drawEllipse(QtCore.QPointF(self.h * (self.width() - 14) + 7, 7), 7, 7)

    def _pick(self, e):
        self.h = min(max((e.position().x() - 7) / (self.width() - 14), 0), 0.999)
        self.update()
        self.changed.emit(self.h)

    mousePressEvent = mouseMoveEvent = _pick  # noqa: N815


GREYS = [("White", "#ffffff"), ("Grey 90 %", "#e6e6e6"), ("Grey 80 % (default edges)", "#cccccc"),
         ("Grey 70 %", "#b3b3b3"), ("Grey 60 %", "#999999"), ("Grey 50 %", "#808080"), ("Grey 40 %", "#666666"),
         ("Grey 30 %", "#4d4d4d"),
         ("Grey 20 %", "#333333"), ("Black", "#000000")]       # ten: a row of their own in the colour popup


def shades(color: str, name: str) -> list[tuple[str, str]]:
    """`color` itself with lighter tints and darker shades of it, named after `name`."""
    q = QtGui.QColor(color)
    if not q.isValid():
        return []
    rgb = (q.red(), q.green(), q.blue())

    def mix(to: int, t: float) -> str:
        return "#{:02x}{:02x}{:02x}".format(*(round(c + (to - c) * t) for c in rgb))

    return ([(f"{name}, {round(t * 100)} % lighter", mix(255, t)) for t in (0.7, 0.45, 0.2)] + [(name, q.name())]
            + [(f"{name}, {round(t * 100)} % darker", mix(0, t)) for t in (0.2, 0.4, 0.6)])


FAVORITES_KEY = "colors/favorites"     # the user's own colours, shared by every colour popup
MAX_FAVORITES = 20


def _settings() -> QtCore.QSettings:
    return QtCore.QSettings("Panchromium", "Panchromium")


def favorite_colors() -> list[str]:
    raw = _settings().value(FAVORITES_KEY, "")
    try:
        cols = json.loads(raw) if raw else []
    except (TypeError, ValueError):
        cols = []
    return [c for c in cols if isinstance(c, str) and QtGui.QColor(c).isValid()][:MAX_FAVORITES]


def save_favorite_colors(cols: list[str]):
    _settings().setValue(FAVORITES_KEY, json.dumps(cols[:MAX_FAVORITES]))


class ColorPopup(QtWidgets.QFrame):
    """Floating colour picker anchored to a swatch button: SV square, hue bar, the standard swatches, the
    swatch's own named presets (`presets`, e.g. studio sweep colours), the user's favourites, the hex code and,
    with a `default`, a Reset button."""
    changed = QtCore.Signal(str)

    def __init__(self, color: str, parent=None, presets: list[tuple[str, str]] | None = None,
                 default: str | None = None):
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint)
        self.setObjectName("popup")
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)
        self.sv, self.hue = _SV(), _Hue()
        lay.addWidget(self.sv)
        lay.addWidget(self.hue)
        lay.addLayout(self._grid([(c, c) for c in PRESETS]))
        if presets:
            lay.addWidget(muted("Suggested"))
            lay.addLayout(self._grid([(c, name) for name, c in presets]))
        fav_head = QtWidgets.QHBoxLayout()
        fav_head.addWidget(muted("Favourites"))
        fav_head.addStretch(1)
        add = QtWidgets.QToolButton(text="+ Add")
        add.setToolTip("Keep the current colour as a favourite, in every colour picker.\n"
                       "Right-click a favourite to remove it.")
        add.clicked.connect(self._add_favorite)
        fav_head.addWidget(add)
        lay.addLayout(fav_head)
        self._favs = QtWidgets.QWidget()
        self._favs.setLayout(QtWidgets.QGridLayout())
        self._favs.layout().setContentsMargins(0, 0, 0, 0)
        self._favs.layout().setSpacing(6)
        lay.addWidget(self._favs)
        self._fill_favorites()
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.hex = QtWidgets.QLineEdit()
        self.hex.setMaxLength(7)
        self.hex.editingFinished.connect(lambda: self.set_color(self.hex.text()))
        row.addWidget(self.hex, 1)
        if default:
            reset = QtWidgets.QToolButton(text="Reset")
            reset.setToolTip(f"Back to the default colour, {default}.")
            reset.clicked.connect(lambda: self.set_color(default))
            row.addWidget(reset)
        lay.addLayout(row)
        self.sv.changed.connect(lambda *_: self._from_hsv())
        self.hue.changed.connect(lambda h: (setattr(self.sv, "h", h), self.sv.update(), self._from_hsv()))
        self.set_color(color, emit=False)

    def _dot(self, c: str, tip: str) -> QtWidgets.QPushButton:
        b = QtWidgets.QPushButton()
        b.setFixedSize(16, 16)
        b.setCursor(Qt.PointingHandCursor)
        b.setToolTip(tip)
        b.setStyleSheet(f"background:{c};border-radius:8px;border:1px solid {theme.BORDER};padding:0")
        b.clicked.connect(lambda _=False, c=c: self.set_color(c))
        return b

    def _grid(self, colors: list[tuple[str, str]]) -> QtWidgets.QGridLayout:
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        for i, (c, tip) in enumerate(colors):
            grid.addWidget(self._dot(c, tip), i // 10, i % 10)
        return grid

    def _fill_favorites(self):
        grid = self._favs.layout()
        while grid.count():
            grid.takeAt(0).widget().deleteLater()
        favs = favorite_colors()
        for i, c in enumerate(favs):
            b = self._dot(c, f"{c}\nRight-click to remove.")
            b.setContextMenuPolicy(Qt.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda _=None, c=c: self._remove_favorite(c))
            grid.addWidget(b, i // 10, i % 10)
        if not favs:
            hint = muted("None yet: + Add keeps the current colour.")
            hint.setWordWrap(True)
            grid.addWidget(hint, 0, 0, 1, 10)
        self.adjustSize()

    def _add_favorite(self):
        c = QtGui.QColor(self.hex.text())
        if not c.isValid():
            return
        favs = [f for f in favorite_colors() if f != c.name()]
        save_favorite_colors([c.name()] + favs)          # newest first; the oldest drop off past the limit
        self._fill_favorites()

    def _remove_favorite(self, c: str):
        save_favorite_colors([f for f in favorite_colors() if f != c])
        self._fill_favorites()

    def _from_hsv(self):
        c = QtGui.QColor.fromHsvF(self.hue.h, self.sv.s, self.sv.v)
        self.hex.setText(c.name())
        self.changed.emit(c.name())

    def set_color(self, c: str, emit: bool = True):
        q = QtGui.QColor(c)
        if not q.isValid():
            return
        h, s, v, _ = q.getHsvF()
        self.hue.h = max(h, 0.0)
        self.sv.h, self.sv.s, self.sv.v = self.hue.h, s, v
        self.hue.update()
        self.sv.update()
        self.hex.setText(q.name())
        if emit:
            self.changed.emit(q.name())


class FontPopup(QtWidgets.QFrame):
    """Floating font chooser anchored to a button: family, bold, italic and size, applied as they change."""
    changed = QtCore.Signal(str, bool, bool, float)       # family, bold, italic, size in px

    def __init__(self, family: str, bold: bool, italic: bool, size: float, parent=None):
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint)
        self.setObjectName("popup")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        lay.addWidget(muted("Font"))
        self.family = QtWidgets.QFontComboBox()
        self.family.setCurrentFont(QtGui.QFont(family))
        self.family.setMinimumWidth(230)
        lay.addWidget(self.family)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.bold = QtWidgets.QToolButton(text="B", checkable=True)
        self.bold.setToolTip("Bold")
        self.italic = QtWidgets.QToolButton(text="I", checkable=True)
        self.italic.setToolTip("Italic")
        self.bold.setChecked(bold)
        self.italic.setChecked(italic)
        bf, itf = self.bold.font(), self.italic.font()
        bf.setBold(True)
        itf.setItalic(True)
        self.bold.setFont(bf)
        self.italic.setFont(itf)
        for b in (self.bold, self.italic):
            b.setFixedWidth(40)
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(QtWidgets.QLabel("Size"))
        self.size = spin(size, 6, 120, 1, 0, " px")
        self.size.setToolTip("Height of the labels in screen pixels: the same in any window or screen.")
        row.addWidget(self.size)
        lay.addLayout(row)
        self.preview = QtWidgets.QLabel("a   b   c")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(48)
        self.preview.setObjectName("muted")
        lay.addWidget(self.preview)
        self.family.currentFontChanged.connect(lambda *_: self._emit())
        self.bold.toggled.connect(lambda *_: self._emit())
        self.italic.toggled.connect(lambda *_: self._emit())
        self.size.valueChanged.connect(lambda *_: self._emit())
        self._preview()

    def _preview(self):
        f = QtGui.QFont(self.family.currentFont().family(), 20)
        f.setBold(self.bold.isChecked())
        f.setItalic(self.italic.isChecked())
        self.preview.setFont(f)

    def _emit(self):
        self._preview()
        self.changed.emit(self.family.currentFont().family(), self.bold.isChecked(), self.italic.isChecked(),
                          self.size.value())


class ColorSwatch(QtWidgets.QPushButton):
    changed = QtCore.Signal(str)

    def __init__(self, color: str, presets=None, default: str | None = None):
        """`presets`: named suggestions for the popup, [(name, colour), ...], or a function giving them when it
        opens (for suggestions that follow other colours)."""
        super().__init__()
        self._presets, self._default = presets, default
        self.setFixedSize(28, 28)
        self.setCursor(Qt.PointingHandCursor)
        self.set_color(color)
        self.clicked.connect(self._open)

    def set_color(self, c: str):
        self.color = c
        self.setStyleSheet(f"QPushButton{{background:{c};border:2px solid {theme.BORDER};border-radius:14px;padding:0}}"
                           f"QPushButton:hover{{border-color:{theme.ACCENT}}}")

    def _open(self):
        presets = self._presets() if callable(self._presets) else self._presets
        pop = ColorPopup(self.color, self.window(), presets, self._default)
        pop.changed.connect(lambda c: (self.set_color(c), self.changed.emit(c)))
        pop.adjustSize()
        at = self.mapToGlobal(QtCore.QPoint(-pop.sizeHint().width() // 2 + 14, 34))
        screen = (self.screen() or QtGui.QGuiApplication.primaryScreen()).availableGeometry()
        size = pop.sizeHint()
        if at.y() + size.height() > screen.bottom():        # no room below: open above the swatch
            at.setY(self.mapToGlobal(QtCore.QPoint(0, -6)).y() - size.height())
        at.setX(min(max(at.x(), screen.left()), screen.right() - size.width()))
        at.setY(max(at.y(), screen.top()))
        pop.move(at)
        pop.show()


class DistanceHistogram(QtWidgets.QWidget):
    """Bars of distances found in the crystal, with the bonded range shaded."""
    BIN = 0.05       # Å

    def __init__(self):
        super().__init__()
        self.setFixedHeight(84)
        self._counts = np.zeros(0)
        self._top = 6.0
        self._range = (0.0, 0.0)
        self._on = False

    def set_data(self, distances: np.ndarray, weights: np.ndarray):
        edges = np.arange(0, 8 + self.BIN, self.BIN)
        self._counts = np.histogram(distances, edges, weights=weights)[0]
        self.update()

    def set_range(self, lo: float, hi: float, on: bool):
        self._range, self._on = (lo, hi), on
        self._top = max(6.0, min(hi + 1.0, 8.0))
        self.update()

    def paintEvent(self, _):  # noqa: N802
        p = QtGui.QPainter(self)
        w, h, base = self.width(), self.height(), self.height() - 18
        x = lambda d: d / self._top * w  # noqa: E731
        lo, hi = self._range
        accent = QtGui.QColor(theme.ACCENT)
        accent.setAlpha(70 if self._on else 25)
        p.fillRect(QtCore.QRectF(x(lo), 0, x(hi) - x(lo), base), accent)
        top = self._counts.max() if len(self._counts) and self._counts.max() > 0 else 1
        p.setBrush(QtGui.QColor(theme.TEXT))
        p.setPen(Qt.NoPen)
        for i, n in enumerate(self._counts):
            if n > 0 and i * self.BIN < self._top:
                bar = max(2.0, n / top * (base - 4))
                p.drawRect(QtCore.QRectF(x(i * self.BIN), base - bar, max(1.5, x(self.BIN) - 0.5), bar))
        p.setPen(QtGui.QColor(theme.MUTED))
        p.drawLine(0, base, w, base)
        for d in range(0, int(self._top) + 1):
            flags = Qt.AlignLeft if d == 0 else Qt.AlignRight if x(d) > w - 12 else Qt.AlignHCenter
            left = 0 if d == 0 else min(x(d) - 12, w - 24)
            p.drawText(QtCore.QRectF(left, base + 2, 24, 14), flags, str(d))


class AddAtomDialog(QtWidgets.QDialog):
    """Ask for an element and a position in fractional coordinates."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add atom")
        form = QtWidgets.QFormLayout(self)
        self.element = QtWidgets.QLineEdit()
        self.element.setMaxLength(2)
        self.element.setPlaceholderText("Fe")
        form.addRow("Element", self.element)
        self.position = [spin(0.0, -5, 5, 0.05, 4) for _ in "xyz"]
        for lab, s in zip("xyz", self.position):
            form.addRow(lab, s)
        self.symmetry = Switch("Apply space-group symmetry")
        self.symmetry.setChecked(True)
        form.addRow(self.symmetry)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def values(self) -> tuple[str, list[float], bool]:
        return self.element.text(), [s.value() for s in self.position], self.symmetry.isChecked()


class Card(QtWidgets.QFrame):
    """A rounded box with a title. Clicking the title folds the box away to just its title, and back."""
    folded = QtCore.Signal(bool)

    def __init__(self, title: str, collapsed: bool = False):
        super().__init__()
        self.setObjectName("card")
        self.title = title
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 14)
        self.head = QtWidgets.QPushButton()   # a push button, as only those can align their text left
        self.head.setObjectName("cardTitle")
        self.head.setCursor(Qt.PointingHandCursor)
        self.head.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.head.setToolTip("Click to fold or unfold")
        self.head.clicked.connect(lambda: self.set_collapsed(not self.collapsed))
        outer.addWidget(self.head)
        self.content = QtWidgets.QWidget()
        self.body = QtWidgets.QGridLayout(self.content)
        self.body.setContentsMargins(0, 4, 0, 0)
        self.body.setSpacing(8)
        self.body.setColumnStretch(0, 1)
        outer.addWidget(self.content)
        self.collapsed = None
        self.set_collapsed(collapsed, tell=False)

    def set_collapsed(self, on: bool, tell: bool = True):
        if on == self.collapsed:
            return
        self.collapsed = on
        self.content.setVisible(not on)
        self.head.setText(f"{'▸' if on else '▾'}  {self.title.upper()}")
        if tell:
            self.folded.emit(on)


class Fold(QtWidgets.QWidget):
    """A small "▸ Adjust…" line that unfolds the rows under it. Folded at first; whether it is open is
    remembered under `key`, so a block rebuilt with new values keeps its state."""

    def __init__(self, text: str, key: str):
        super().__init__()
        self._key = f"panel/fold/{key}"
        self._text = text
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.head = QtWidgets.QToolButton()
        self.head.setObjectName("foldHead")
        self.head.setCursor(Qt.PointingHandCursor)
        self.head.setToolTip("Click to show or hide")
        self.head.clicked.connect(lambda: self.set_collapsed(not self.collapsed))
        lay.addWidget(self.head, 0, Qt.AlignLeft)
        self.content = QtWidgets.QWidget()
        self.body = QtWidgets.QVBoxLayout(self.content)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(4)
        lay.addWidget(self.content)
        self.collapsed = None
        self.set_collapsed(_settings().value(self._key, True, type=bool), save=False)

    def set_collapsed(self, on: bool, save: bool = True):
        if on == self.collapsed:
            return
        self.collapsed = on
        self.content.setVisible(not on)
        self.head.setText(f"{'▸' if on else '▾'}  {self._text}")
        if save:
            _settings().setValue(self._key, on)


BLENDER_TIP = "Blender only: changes the Blender render (and its script), not this view."


def blender_tag(tip: str = BLENDER_TIP) -> QtWidgets.QLabel:
    """A small "Blender" pill beside a control that only the Blender render shows."""
    lab = QtWidgets.QLabel("Blender")
    lab.setObjectName("blenderTag")
    lab.setToolTip(tip)
    lab.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
    return lab


def tagged_button(text: str, tip: str = BLENDER_TIP) -> QtWidgets.QToolButton:
    """A tool button whose text is followed by the "Blender" tag."""
    b = QtWidgets.QToolButton()
    lay = QtWidgets.QHBoxLayout(b)
    lay.setContentsMargins(8, 0, 8, 0)
    lay.setSpacing(5)
    name = QtWidgets.QLabel(text)
    tag = blender_tag(tip)
    lay.addStretch(1)
    for w in (name, tag):
        w.setAttribute(Qt.WA_TransparentForMouseEvents)
        lay.addWidget(w)
    lay.addStretch(1)
    b.setMinimumWidth(lay.sizeHint().width())
    b.setAccessibleName(text)
    return b


class WheelGuard(QtCore.QObject):
    """The mouse wheel over a number box, slider or drop-down scrolls the side panel instead of changing
    the value, so scrolling down the panel can't change settings by accident. Click the box first to use
    the wheel on it. Installed once on the whole application."""
    GUARDED = (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox, QtWidgets.QSlider)

    def eventFilter(self, obj, e):  # noqa: N802
        kind = e.type()
        if kind == QtCore.QEvent.Polish and isinstance(obj, self.GUARDED):
            obj.setFocusPolicy(Qt.StrongFocus)     # the wheel alone doesn't give them focus
        elif kind == QtCore.QEvent.Wheel and isinstance(obj, self.GUARDED) and not obj.hasFocus():
            area = obj.parentWidget()
            while area is not None and not isinstance(area, QtWidgets.QScrollArea):
                area = area.parentWidget()
            if area is not None:
                QtWidgets.QApplication.sendEvent(area.verticalScrollBar(), e)
            return True
        return False


def muted(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setObjectName("muted")
    lab.setWordWrap(True)
    return lab


def spin(v, lo, hi, step, dec=2, suffix=""):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setDecimals(dec)
    w.setValue(v)
    w.setSuffix(suffix)
    w.setFixedWidth(84)
    w.setKeyboardTracking(False)
    return w
