# SPDX-License-Identifier: MIT
"""The Bonds tab: the connectivity table with the distance histogram under it, and Connect Atoms.

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

from dataclasses import replace

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from ..view.model import bonds_left_unmade, bonds_made_by_rules, connect_atoms, pair_distances
from ..view.styles import MATERIALS
from .common import EDGE_METALS
from .widgets import GREYS, ColorSwatch, DistanceHistogram, Switch, muted, spin

MIN_ROWS = 3   # pairs the Connectivity table always shows; it grows down to the chart when there is room
NUMBER_WIDTH = 58    # px of each number box in the table: narrow, so the six columns fit the panel
BRASS = EDGE_METALS[0][1]           # a pair switched to one colour starts as brass rods: this colour...
ONE_COLOUR_MATERIAL = MATERIALS["Brushed metal"]   # ...with this material


class _Watch(QtCore.QObject):
    """Calls `on_resize` when a watched widget changes size, and `on_focus(widget)` when one gets focus."""

    def __init__(self, parent, on_resize=None, on_focus=None):
        super().__init__(parent)
        self.on_resize, self.on_focus = on_resize, on_focus

    def eventFilter(self, obj, e):  # noqa: N802
        if e.type() == QtCore.QEvent.Resize and self.on_resize:
            self.on_resize()
        elif e.type() == QtCore.QEvent.FocusIn and self.on_focus:
            self.on_focus(obj)
        return False


class BondsTab:
    def _bonds_tab(self):
        st, form = self.st, self.forms["Bonds"]
        c = self._card("Connectivity")
        top = QtWidgets.QHBoxLayout()
        auto = Switch("Auto-connect")        # the same setting as Build ▸ Auto-connect, kept in step with it
        auto.setToolTip(self.act_auto.toolTip())
        auto.setChecked(self.act_auto.isChecked())
        auto.toggled.connect(self.act_auto.setChecked)
        self.act_auto.toggled.connect(auto.setChecked)   # Qt drops this link when the panel is rebuilt
        top.addWidget(auto)
        top.addStretch(1)
        connect = QtWidgets.QToolButton()
        connect.setDefaultAction(self.act_connect)
        top.addWidget(connect)
        c.body.addLayout(top, 0, 0)
        # the pairs get a scroll area of their own, so the distance chart under them stays in sight
        rows = QtWidgets.QWidget()
        table = QtWidgets.QGridLayout(rows)
        table.setContentsMargins(0, 0, 0, 0)
        table.setHorizontalSpacing(6)
        table.setVerticalSpacing(8)
        table.setColumnStretch(0, 1)
        row_rule = {}                # the number boxes of each row, for the chart to follow the one in use
        focus = _Watch(rows, on_focus=lambda w: self._follow(row_rule[w]))
        heads = (("Pair", ""), ("Min Å", "Shortest bond length, in Å."), ("Max Å", "Longest bond length, in Å."),
                 ("Width Å", "Thickness of the bonds, in Å."), ("2-tone", ""), ("Colour", ""))
        for col, (h, tip) in enumerate(heads):
            head = muted(h)
            head.setWordWrap(False)
            head.setToolTip(tip)
            table.addWidget(head, 0, col)
        for r, rule in enumerate(st.bond_rules, start=1):
            on = Switch(f"{rule.a}–{rule.b}")
            on.setChecked(rule.enabled)
            on.toggled.connect(lambda v, r_=rule: (setattr(r_, "enabled", v), self._follow(r_), self._table_changed()))
            mn = spin(rule.min_len, 0, 8, 0.05)
            mn.setFixedWidth(NUMBER_WIDTH)
            mn.setToolTip("Pairs closer than this (Å) are not bonded.")
            ml = spin(rule.max_len, 0.5, 8, 0.05)
            ml.setFixedWidth(NUMBER_WIDTH)
            ml.setToolTip("Pairs further apart than this (Å) are not bonded.")

            def set_min(v, r_=rule, other=ml):
                r_.min_len = v
                if v > other.value():  # keep the range valid: push the other end along
                    other.setValue(v)
                self._follow(r_)
                self._table_changed()

            def set_max(v, r_=rule, other=mn):
                r_.max_len = v
                if v < other.value():
                    other.setValue(v)
                self._follow(r_)
                self._table_changed()
            mn.valueChanged.connect(set_min)
            ml.valueChanged.connect(set_max)
            rd = spin(rule.radius * 2, 0.02, 1.2, 0.02)
            rd.setFixedWidth(NUMBER_WIDTH)
            rd.setToolTip("How thick the bonds are, in Å.")
            rd.valueChanged.connect(lambda v, r_=rule: (setattr(r_, "radius", v / 2), self._follow(r_), self.refresh()))
            sw = ColorSwatch(rule.color or BRASS, GREYS + EDGE_METALS, BRASS)
            sw.setEnabled(rule.color is not None)
            sw.setToolTip("The colour of the whole bond. The picker suggests greys and brass.")
            tone = Switch("")
            tone.setChecked(rule.color is None)
            tone.setToolTip("On: each half of the bond takes the colour and material of its atom.\n"
                            "Off: the whole bond is one cylinder of the colour on the right. It starts as brass\n"
                            "with the Brushed metal material; Style tab ▸ Materials gives the pair another one.")

            def set_tone(v, r_=rule, sw_=sw):
                r_.color = None if v else sw_.color
                if not v and r_.material is None:              # one colour starts as brass rods
                    r_.material = ONE_COLOUR_MATERIAL
                elif v and r_.material == ONE_COLOUR_MATERIAL:  # two-tone goes back to the atoms' materials
                    r_.material = None
                sw_.setEnabled(not v)
                self._follow(r_)
                self._bond_materials_changed()
            tone.toggled.connect(set_tone)
            sw.changed.connect(lambda col, r_=rule: (setattr(r_, "color", col), self._follow(r_), self.refresh()))
            for box in (mn, ml, rd):     # clicking into a box shows that pair in the chart, before any change
                row_rule[box] = rule
                box.installEventFilter(focus)
            for col, w in enumerate((on, mn, ml, rd, tone, sw)):
                table.addWidget(w, r, col)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(rows)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        c.body.addWidget(scroll, 1, 0)
        self._bond_table = (scroll, rows, len(st.bond_rules))
        self._fit_bond_table()

        # the distances found in the crystal, for one pair, straight under the table
        head = QtWidgets.QHBoxLayout()
        title = muted("Distances in the crystal")
        title.setWordWrap(False)
        head.addWidget(title)
        head.addStretch(1)
        self.hist_pair = QtWidgets.QToolButton()
        self.hist_pair.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.hist_pair.setToolTip("The pair whose distances the chart shows.")
        menu = QtWidgets.QMenu(self.hist_pair)
        for rule in st.bond_rules:
            menu.addAction(f"{rule.a}–{rule.b}", lambda r_=rule: self._show_histogram(r_))
        self.hist_pair.setMenu(menu)
        head.addWidget(self.hist_pair)
        c.body.addLayout(head, 2, 0)
        self.histogram = DistanceHistogram()
        self.histogram.setToolTip("Bars count neighbouring pairs per cell, by distance in Å.\n"
                                  "The shaded band is the pair's bond range.")
        c.body.addWidget(self.histogram, 3, 0)
        form.addWidget(c)
        self._show_histogram(next((r for r in st.bond_rules if r.enabled), st.bond_rules[0]))
        self._rules_drawn = [replace(r) for r in st.bond_rules]   # the table as the picture was last built
        c.folded.connect(lambda _: QtCore.QTimer.singleShot(0, self._fit_bond_table))
        if getattr(self, "_bonds_watch", None) is None:    # the tab's scroll area lives as long as the window
            self._bonds_watch = _Watch(self, on_resize=self._fit_bond_table)
            self._scrolls["Bonds"].viewport().installEventFilter(self._bonds_watch)
        QtCore.QTimer.singleShot(0, self._fit_bond_table)

    def _fit_bond_table(self):
        """The table takes all the height of the panel down to just above the chart, so the chart is always
        in sight; with more pairs than fit, the table scrolls on its own. Never fewer than MIN_ROWS pairs."""
        if getattr(self, "_bond_table", None) is None:
            return
        scroll, rows, n = self._bond_table
        card = self._cards.get("Connectivity")
        if card is None or card.collapsed:
            return
        hint = rows.sizeHint().height()
        per_row = hint / (n + 1)
        # everything in the card but the table: the card's layout counts the table at its size hint, held
        # within its fixed height once it has one (its real height is a stale default before the first fit)
        held = scroll.sizeHint().expandedTo(scroll.minimumSize()).boundedTo(scroll.maximumSize()).height()
        rest = card.sizeHint().height() - held
        margins = self.forms["Bonds"].contentsMargins()
        room = self._scrolls["Bonds"].viewport().height() - margins.top() - margins.bottom() - rest - 2
        height = int(min(hint, max(per_row * (MIN_ROWS + 1), room)))
        if height != scroll.height():
            scroll.setFixedHeight(height)
        rows.setContentsMargins(0, 0, 8 if hint > height else 0, 0)    # room for the scroll bar

    def _follow(self, rule):
        """The chart shows the pair whose row was just used."""
        if rule is not self._hist_rule:
            self._show_histogram(rule)

    def _show_histogram(self, rule):
        self._hist_rule = rule
        self.hist_pair.setText(f"{rule.a}–{rule.b} ▾")
        self.histogram.set_data(*pair_distances(self.structure, rule.a, rule.b))
        self._update_histogram_range()

    def _update_histogram_range(self):
        r = self._hist_rule
        self.histogram.set_range(r.min_len, r.max_len, r.enabled)

    def _table_changed(self):
        """An edit to which bonds exist. With Auto-connect on, the picture follows the table at once: the edited
        pair draws all its bonds, even ones left unmade before. With it off, bonds the edit would add are left
        unmade, like those of atoms added while it is off: no new bonds, and so no atoms brought in by Complete
        bonds, but polyhedra can use the new pair. Connect Atoms makes them."""
        drawn = getattr(self, "_rules_drawn", None)
        if drawn is not None:
            if self.act_auto.isChecked():
                changed = {frozenset((r.a, r.b)) for r, old in zip(self.st.bond_rules, drawn) if r != old}
                self.st.unmade = bonds_made_by_rules(self.structure, self.st, changed)
            else:
                before = replace(self.st, bond_rules=drawn)
                self.st.unmade = bonds_left_unmade(self.structure, before, self.structure, self.st)
        self._rules_drawn = [replace(r) for r in self.st.bond_rules]
        self._update_histogram_range()
        self.request_rebuild()

    def connect_bonds(self):
        """Connect Atoms: the selected atoms, or all, get every bond the table allows that they don't have."""
        if not self.st:
            return
        edits, unmade = connect_atoms(self.st, self.selection.atoms)
        if not self._apply_state(edits=edits, unmade=unmade):
            self.statusBar().showMessage("Connect Atoms: no bonds missing")

    def _update_connect_state(self):
        self.act_connect.setEnabled(self.st is not None)
