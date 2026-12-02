# SPDX-License-Identifier: MIT
"""The Structure tab: cell and space group, the Build card (which atoms, extending
along bonds, bonds) and the Range of cells card.

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from ..view.styles import spacegroup_html
from . import theme
from .widgets import Switch, muted, spin
from .common import RANGE_CARD


class StructureTab:
    def _structure_tab(self):
        st, s, form = self.st, self.structure, self.forms["Structure"]
        c = self._card("Structure")
        a, b, cc, al, be, ga = s.cell_params
        t = QtWidgets.QLabel(f"<span style='font-size:15px;font-weight:600'>{s.name}</span><br>"
                             f"<span style='color:{theme.MUTED}'>{spacegroup_html(s.spacegroup)} · {len(s.frac)} atoms/cell"
                             f"{f' ({int(s.added.sum())} added by hand)' if s.added.any() else ''} · "
                             f"{', '.join(s.elements)}</span><br>"
                             f"<span style='color:{theme.MUTED}'><i>a</i>={a:.3f} <i>b</i>={b:.3f} <i>c</i>={cc:.3f} Å<br>"
                             f"<i>α</i>={al:.2f} <i>β</i>={be:.2f} <i>γ</i>={ga:.2f}°</span>")
        t.setTextFormat(Qt.RichText)
        t.setWordWrap(True)
        c.body.addWidget(t, 0, 0, 1, 2)
        form.addWidget(c)

        c = self._card("Build")
        c.body.setColumnStretch(0, 1)
        row = 0

        def step(text: str, tip: str):
            nonlocal row
            lab = muted(text.upper())
            lab.setToolTip(tip)
            c.body.addWidget(lab, row, 0, 1, 2)
            row += 1

        def buttons(*items):
            """A row of buttons for these actions, as (action, text on the button or None for the action's own)."""
            nonlocal row
            box = QtWidgets.QHBoxLayout()
            box.setSpacing(6)
            for act, text in items:
                b = QtWidgets.QToolButton()
                if text:
                    # a shorter text than the menu's: a default action would put the menu's text back on
                    # every change of the action (greying out included), so the button follows it by hand
                    b.setText(text)
                    b.setToolTip(act.toolTip())
                    b.clicked.connect(act.trigger)
                    b.setEnabled(act.isEnabled())
                    act.enabledChanged.connect(b.setEnabled)   # Qt drops this link when the button goes
                else:
                    b.setDefaultAction(act)    # same text, tooltip and greying out as in the Build menu
                b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
                box.addWidget(b)
            c.body.addLayout(box, row, 0, 1, 2)
            row += 1

        def switch(sw: Switch):
            nonlocal row
            c.body.addWidget(sw, row, 0, 1, 2)
            row += 1

        step("Add atoms from the crystal", "Which atoms of the crystal come into the picture. Each adds to what is "
                                             "there; Delete ▸ Delete all starts again.")
        buttons((self.act_fill_cell, "Unit cell"), (self.act_packing, "Range of cells…"),
                (self.act_fill_asym, "Asymmetric unit"))
        step("Extend along the bonds", "Bring in the atoms bonded to those in the picture.")
        buttons((self.act_grow, None), (self.act_complete, None))
        step("Bonds", "Which bonds are drawn. Their lengths and looks: the Bonds tab.")
        connect = QtWidgets.QHBoxLayout()
        auto = Switch("Auto-connect")       # the same setting as Build ▸ Auto-connect and the Bonds tab's switch
        auto.setToolTip(self.act_auto.toolTip())
        auto.setChecked(self.act_auto.isChecked())
        auto.toggled.connect(self.act_auto.setChecked)
        self.act_auto.toggled.connect(auto.setChecked)   # Qt drops this link when the panel is rebuilt
        connect.addWidget(auto)
        connect.addStretch(1)
        b = QtWidgets.QToolButton()
        b.setDefaultAction(self.act_connect)
        connect.addWidget(b)
        c.body.addLayout(connect, row, 0, 1, 2)
        row += 1
        edge = Switch("Finish bonds at the edge")
        edge.setToolTip("Also show the atoms just outside the picture that are bonded to atoms in it,\n"
                        "so no bond ends in thin air.")
        edge.setChecked(st.complete)
        edge.toggled.connect(lambda v: (setattr(st, "complete", v), self.request_rebuild()))
        switch(edge)
        form.addWidget(c)

        c = self._card(RANGE_CARD)
        grid = QtWidgets.QGridLayout()
        grid.addWidget(muted("Axis"), 0, 0)
        grid.addWidget(muted("From"), 0, 1)
        grid.addWidget(muted("To"), 0, 2)
        self.pack_spins = []
        for i, lab in enumerate("abc", start=1):
            start, end = self._pack_values[i - 1] if self._pack_values else (0, 1)
            lo, hi = spin(start, -12, 12, 0.5), spin(end, -12, 12, 0.5)
            self.pack_spins.append((lo, hi))
            grid.addWidget(QtWidgets.QLabel(f"<i>{lab}</i>"), i, 0)
            grid.addWidget(lo, i, 1)
            grid.addWidget(hi, i, 2)
        c.body.addLayout(grid, 0, 0, 1, 2)
        self.pack_replace = Switch("Replace the picture")
        self.pack_replace.setToolTip("On: the picture becomes this range.\nOff: the range is added to the picture.")
        self.pack_replace.setChecked(True)
        c.body.addWidget(self.pack_replace, 1, 0, 1, 2)
        boundary = Switch("Close box on all faces")
        boundary.setToolTip("Include atoms that sit on the far faces of the box when filling, "
                            "so a unit cell looks complete (e.g. all 8 corner atoms).")
        boundary.setChecked(st.boundary)
        boundary.toggled.connect(lambda v: setattr(st, "boundary", v))
        c.body.addWidget(boundary, 2, 0, 1, 2)
        whole = Switch("Whole molecules")
        whole.setToolTip("As a rule, keep OFF for inorganic compounds.\n"
                         "ON is useful if the crystal is made of molecules or clusters so none is cut at the box walls,\n"
                         "and those centred on a corner or face are drawn too, even with no atom inside the cell.\n")
        whole.setChecked(st.whole_molecules)
        whole.toggled.connect(lambda v: setattr(st, "whole_molecules", v))
        c.body.addWidget(whole, 3, 0, 1, 2)
        fill = QtWidgets.QPushButton("Fill range")
        fill.clicked.connect(lambda: self.fill_range())
        c.body.addWidget(fill, 4, 0, 1, 2)
        form.addWidget(c)
