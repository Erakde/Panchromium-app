# SPDX-License-Identifier: MIT
"""The Polyhedra tab: the Coordination polyhedra card (the list of rules, and New polyhedra) and the Polyhedron
look card, the one place where polyhedra are shaped. That card edits one thing at a time:

- new polyhedra (NEW): where they go and how they look, shown in the view as a preview at once; Add polyhedra keeps
  them, Cancel takes them away again;
- a rule (its key): every change shows at once, and Revert puts back the rule as it was when Edit was clicked;
- the selected polyhedra (SELECTED): a look of their own, which stays when their rule's look changes. The card
  switches to them by itself when polyhedra are clicked in the view, and back when the selection is cleared.

A rule says which polyhedra to build: around which centre element, with which corner elements, and how they
look. One element can have several rules, for its different surroundings in the crystal.

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

from dataclasses import replace

from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from ..view.model import (DEFAULT_EDGE_COLOR, PolyStyle, all_environments, bonds_left_unmade, edge_surface,
                          poly_color, center_poly_color, poly_style_of, rule_element, rule_key, rule_label)
from ..core.bonds import MAX_FACE_TOLERANCE
from ..view.styles import DEFAULT_POLY_FINISH, MATERIALS, POLY_FINISH_TIPS, POLY_FINISHES, Material
from .widgets import GREYS, ColorSwatch, Fold, Switch, muted, shades, spin
from .common import (MATERIAL_LABELS, MATERIAL_SLIDER_TIPS, CENTRE_MATERIAL, EDGE_MATERIAL_PARAMS, EDGE_METALS,
                     SELECTED)

NEW = "*new*"   # the look card's target while it shapes new polyhedra


def _formula(env: dict[str, int]) -> str:
    """A neighbourhood as text: "4 I", "2 I + 2 O"."""
    return " + ".join(f"{n} {el}" for el, n in env.items()) or "no neighbours"


def _new_look() -> PolyStyle:
    """The look new polyhedra start with."""
    return PolyStyle(finish=DEFAULT_POLY_FINISH)


def _clear(layout: QtWidgets.QLayout):
    """Remove and delete every widget and inner layout of a layout."""
    while layout.count():
        item = layout.takeAt(0)
        if item.widget() is not None:
            item.widget().hide()
            item.widget().deleteLater()
        elif item.layout() is not None:
            _clear(item.layout())


def _restyle(w: QtWidgets.QWidget):
    w.style().unpolish(w)
    w.style().polish(w)


class PolyhedraTab:
    def _reset_poly_editor(self):
        """A new file: the look card edits nothing, and no preview is waiting."""
        self._pd_target = None
        self._pd_new = None
        self._pd_revert = None
        self._pd_before_sel = None
        self._pb_editing = None

    def _sync_poly_swatches(self):
        """Polyhedra without a colour of their own show their centre atom's, which may just have changed."""
        for rule, sw in self._poly_swatches.items():
            if rule in self.st.poly_styles:
                sw.set_color(poly_color(self.st, rule))
        self._fill_poly_details()

    # ---- the Coordination polyhedra card: the rules ----

    def _polyhedra_tab(self):
        form, b = self.forms["Polyhedra"], self._pb
        c = self._card("Coordination polyhedra")
        intro = muted("Each rule draws polyhedra around one element. Edit shapes it on the card below, and the view "
                      "follows as you go.")
        intro.setToolTip("An element with different surroundings in the crystal can have a rule for each: Cu with I\n"
                         "corners in one colour, Cu with O corners in another.")
        c.body.addWidget(intro, 0, 0, 1, 3)
        b["rules"] = QtWidgets.QGridLayout()
        b["rules"].setSpacing(6)
        b["rules"].setColumnStretch(1, 1)
        c.body.addLayout(b["rules"], 1, 0, 1, 3)
        row = QtWidgets.QHBoxLayout()
        b["new"] = QtWidgets.QToolButton(text="New polyhedra")
        b["new"].setToolTip("Choose where new polyhedra go and how they look, on the card below. They show in the\n"
                            "view at once; Add polyhedra keeps them.")
        b["new"].clicked.connect(lambda: self._start_new_poly())
        row.addWidget(b["new"])
        row.addStretch(1)
        c.body.addLayout(row, 2, 0, 1, 3)
        hint = muted("Ctrl+P puts a polyhedron on the selected atoms, Ctrl+Shift+P removes it. One polyhedron per "
                     "atom: the rule giving more corners wins.")
        hint.setToolTip("When two rules fit an atom, the one giving more corners wins, then the one with fewer corner\n"
                        "elements. Corners come from the bonds the Bonds tab allows.")
        c.body.addWidget(hint, 3, 0, 1, 3)
        form.addWidget(c)
        self._poly_editor_card()
        self._fill_poly_rules()
        self._fill_poly_details()

    def _listed_rules(self) -> list[tuple[str, PolyStyle]]:
        """The rules the list shows: all but new polyhedra still being shaped."""
        new = self._pd_new
        return [(k, ps) for k, ps in self.st.poly_styles.items()
                if not (new and k == new["key"] and k not in new["before"])]

    def _fill_poly_rules(self):
        """The rule list: a switch, the rule, its colour and look, how many it draws, Edit and Remove."""
        b, st = self._pb, self.st
        if not b or not st:
            return
        sc = self.scene
        grid = b["rules"]
        _clear(grid)
        self._poly_swatches = {}
        rules = self._listed_rules()
        shaping = self._pd_new is not None
        b["new"].setObjectName("" if rules or shaping else "primary")
        _restyle(b["new"])
        b["new"].setEnabled(not shaping)
        if not rules:
            grid.addWidget(muted("New polyhedra are being shaped on the card below." if shaping else
                                 "No polyhedra yet. New polyhedra starts with the usual ones of this crystal."),
                           0, 0, 1, 5)
            return
        for r, (rule, ps) in enumerate(rules):
            on = Switch("")
            on.setChecked(ps.whole_element)
            on.setToolTip("Build this rule's polyhedra. Off keeps the rule and its look"
                          + (", and the polyhedra placed by hand with Ctrl+P." if not ps.ligands else "."))
            on.toggled.connect(lambda v, rule=rule: self._toggle_poly_rule(rule, v))
            p = sc.polyhedra.get(rule) if sc else None
            drawn = len(p.centers) if p is not None else 0
            name = QtWidgets.QLabel(f"{rule_label(st, rule)}<br><span style='font-size:small; opacity:0.7'>"
                                    f"{ps.finish}, {round(ps.opacity * 100)} % · {drawn or 'none'} drawn</span>")
            name.setWordWrap(True)
            name.setToolTip("The rule, its finish and opacity, and how many polyhedra it draws in the picture now.")
            sw = ColorSwatch(poly_color(st, rule), lambda rule=rule: self._face_presets(rule_element(st, rule)))
            sw.setToolTip("The faces' colour; changes at once.")
            sw.changed.connect(lambda col, rule=rule: self._recolor_poly_rule(rule, col))
            self._poly_swatches[rule] = sw
            editing = self._pd_target == rule
            edit = QtWidgets.QToolButton(text="Editing" if editing else "Edit")
            edit.setEnabled(not editing)
            edit.setToolTip("Shape this rule on the Polyhedron look card: where it goes and how it looks.")
            edit.clicked.connect(lambda _=False, rule=rule: self._edit_poly_rule(rule))
            remove = QtWidgets.QToolButton(text="×")
            remove.setToolTip("Remove this rule and its polyhedra.")
            remove.clicked.connect(lambda _=False, rule=rule: self._remove_poly_rule(rule))
            for col, wd in enumerate((on, name, sw, edit, remove)):
                grid.addWidget(wd, r, col)

    def _also_before_new(self, rule: str, **changes):
        """A change made in the list while new polyhedra are being shaped: Cancel must keep it."""
        new = self._pd_new
        if new and rule in new["before"]:
            for k, v in changes.items():
                setattr(new["before"][rule], k, v)

    def _recolor_poly_rule(self, rule: str, color: str):
        ps = self.st.poly_styles.get(rule)
        if ps is None:
            return
        ps.color = color
        self._also_before_new(rule, color=color)
        self._fill_poly_details()
        self.refresh()

    def _toggle_poly_rule(self, rule: str, on: bool):
        """Off keeps the rule and its look in the list but builds nothing (an all-neighbours rule still draws
        the polyhedra placed by hand)."""
        ps = self.st.poly_styles.get(rule)
        if ps is not None:
            before = self._poly_rules_now()
            ps.whole_element = on
            self._also_before_new(rule, whole_element=on)
            self._poly_rules_changed(before)

    def _remove_poly_rule(self, rule: str):
        st = self.st
        st.poly_styles.pop(rule, None)
        if self._pd_new:
            self._pd_new["before"].pop(rule, None)
        if self._pd_target == rule:
            self._pd_target, self._pd_revert, self._pb_editing = None, None, None
        self._fill_poly_rules()
        self._fill_poly_details()
        self.request_rebuild()

    def _poly_rules_now(self) -> dict:
        """A copy of the polyhedra rules, to compare the picture with after a change, or to put back."""
        return {k: replace(v) for k, v in self.st.poly_styles.items()}

    def _poly_rules_changed(self, before: dict):
        """Rebuild after the rules changed. Polyhedra bring in their corner atoms; with Auto-connect off these
        come in unbonded, like atoms added by hand, so a new polyhedron draws no new bonds (Connect Atoms
        makes them). With it on, the corners get their bonds."""
        if not self.act_auto.isChecked():
            old = replace(self.st, poly_styles=before)
            self.st.unmade = bonds_left_unmade(self.structure, old, self.structure, self.st)
        self.request_rebuild()

    def _report_poly_rule(self):
        """After a rebuild: say so if the polyhedra just placed draw nothing."""
        st, sc, applied = self.st, self.scene, self._pb_applied
        if not (st and sc and applied in st.poly_styles):
            return
        self._pb_applied = None
        p = sc.polyhedra.get(applied)
        if p is None or not p.centers:
            corners = st.poly_styles[applied].ligands
            self.statusBar().showMessage(
                f"No {rule_label(st, applied)} polyhedron: no {rule_element(st, applied)} atom in the picture has at "
                f"least 4 bonded {', '.join(sorted(corners)) if corners else 'neighbours'} that the Bonds tab "
                "allows, not all in one plane. Other centre or corners ▸ Found lists what they have.", 12000)

    # ---- what the look card edits ----

    def _start_new_poly(self, el: str | None = None, corners: set[str] | None = None):
        """New polyhedra: a preview, around the first usual surrounding unless told where."""
        if self._pd_new is None:
            self._pd_new = {"key": None, "before": self._poly_rules_now(), "look": _new_look()}
        self._pd_target, self._pd_revert, self._pb_editing = NEW, None, None
        if el is None:
            found = self._candidates()
            if found:
                el, env = found[0][0], found[0][1]
                corners = set(env)
            else:
                el = self.structure.elements[0]
        self._set_where(el, corners)

    def _add_new_poly(self):
        """Keep the new polyhedra: they become a rule like any other, still open for changes."""
        new = self._pd_new
        if not new:
            return
        key, replaced = new["key"], new["key"] in new["before"]
        self._pd_new = None
        self._edit_poly_rule(key)
        self.statusBar().showMessage(f"{'Changed' if replaced else 'Added'} the {rule_label(self.st, key)} polyhedra",
                                     5000)

    def _cancel_new_poly(self):
        """Take the preview away: the rules are as they were before New polyhedra."""
        new = self._pd_new
        if not new:
            return
        before = self._poly_rules_now()
        self.st.poly_styles = new["before"]
        self._pd_new = None
        if self._pd_target == NEW:
            self._pd_target = None
        self._fill_poly_rules()
        self._fill_poly_details()
        self._poly_rules_changed(before)

    def _edit_poly_rule(self, rule: str):
        """Open a rule on the look card. Its changes show at once; Revert puts back what it is now."""
        if self._pd_new:
            self._cancel_new_poly()
        if rule not in self.st.poly_styles:
            return
        self._pd_target = self._pb_editing = rule
        self._pd_revert = (rule, self._poly_rules_now())
        self._pd_before_sel = None
        self._fill_poly_rules()
        self._fill_poly_details()

    def _revert_poly_rule(self):
        if not self._pd_revert:
            return
        rule, rules = self._pd_revert
        before = self._poly_rules_now()
        self.st.poly_styles = {k: replace(v) for k, v in rules.items()}
        self._pd_target = self._pb_editing = rule
        self._fill_poly_rules()
        self._fill_poly_details()
        self._poly_rules_changed(before)

    def _close_poly_editor(self):
        self._pd_target, self._pd_revert, self._pb_editing = None, None, None
        self._fill_poly_rules()
        self._fill_poly_details()

    def _edit_selected_polys(self):
        if self._pd_target != SELECTED:
            self._pd_before_sel = self._pd_target
            self._pd_target = SELECTED
        self._fill_poly_details()

    def _follow_poly_selection(self):
        """Clicking polyhedra in the view opens them on the look card; clearing the selection goes back."""
        chosen = bool(self.selection.polyhedra) and bool(self._selected_polys())
        if chosen and self._pd_target != SELECTED:
            self._edit_selected_polys()
            return
        if not chosen and self._pd_target == SELECTED and not self._selected_polys():
            self._pd_target, self._pd_before_sel = self._pd_before_sel, None
        self._fill_poly_details()

    def _edited_key(self) -> str | None:
        """The rule the card shapes: the preview's, or the one being edited."""
        t = self._pd_target
        if t == NEW:
            return self._pd_new["key"] if self._pd_new else None
        return t if t != SELECTED and t in (self.st.poly_styles if self.st else {}) else None

    def _set_where(self, el: str, corners: set[str] | None):
        """The centre and corners of the new polyhedra, or of the rule being edited."""
        st = self.st
        key = rule_key(el, corners)
        before = self._poly_rules_now()
        if self._pd_target == NEW and self._pd_new:
            new = self._pd_new
            look = st.poly_styles.get(new["key"]) if new["key"] else None
            rules = {k: replace(v) for k, v in new["before"].items()}
            rules[key] = replace(look or new["look"], ligands=corners, center=el, whole_element=True)
            st.poly_styles = rules
            new["key"] = key
        else:
            old = self._edited_key()
            if old is None or old == key:
                return
            ps = replace(st.poly_styles[old], ligands=corners, center=el)
            st.poly_styles = {(key if k == old else k): (ps if k == old else v)
                              for k, v in st.poly_styles.items() if k != key}
            self._pd_target = self._pb_editing = key
        self._pb_applied = key
        self._fill_poly_rules()
        self._fill_poly_details()
        self._poly_rules_changed(before)

    def _pick_candidate(self, el: str, corners: set[str]):
        """An Around button. A surrounding that already has a rule opens that rule instead."""
        key = rule_key(el, corners)
        existing = self._pd_new["before"] if self._pd_target == NEW and self._pd_new else self.st.poly_styles
        if key in existing and key != self._pd_target:
            self._edit_poly_rule(key)
        else:
            self._set_where(el, corners)

    def _where_from_controls(self):
        w = self._pd
        corners = {el for el, box in w["corners"].items() if box.isChecked()} or None
        self._set_where(w["center"].currentData(), corners)

    def _take_environment(self, env: dict[str, int]):
        for el, box in self._pd["corners"].items():
            box.blockSignals(True)
            box.setChecked(el in env)
            box.blockSignals(False)
        self._where_from_controls()

    def _change_poly(self, **changes):
        """A change on the look card: to the new polyhedra or the rule being edited, shown at once; or, for
        selected polyhedra, a look of their own."""
        st = self.st
        if self._pd_target == SELECTED:
            chosen = self._selected_polys()
            if not chosen:
                self.statusBar().showMessage("Select polyhedra in the view first (click, Ctrl+click to add)")
                return
            for key, rule in chosen:
                base = st.poly_looks.get(key) or st.poly_styles[rule].own_look()
                st.poly_looks[key] = replace(base, **changes)
        else:
            ps = st.poly_styles.get(self._edited_key() or "")
            if ps is None:
                return
            for k, v in changes.items():
                setattr(ps, k, v)
            self._fill_poly_rules()
        self._fill_poly_details()
        if changes.keys() & {"hide_bonds", "face_tolerance"}:
            self.request_rebuild()       # these change which bonds and faces there are
        else:
            self.refresh()

    def _reset_poly_looks(self, everywhere: bool = False):
        st = self.st
        if everywhere:
            st.poly_looks.clear()
        else:
            for key, _ in self._selected_polys():
                st.poly_looks.pop(key, None)
        self._fill_poly_details()
        self.request_rebuild()

    # ---- the Polyhedron look card ----

    def _poly_editor_card(self):
        """Where the polyhedra go (for new ones and rules), then their whole look: faces, edges, atoms and bonds,
        merged faces. The buttons at the foot depend on what the card edits."""
        w, s = self._pd, self.structure
        c = self._card("Polyhedron look")
        box = QtWidgets.QVBoxLayout()
        box.setSpacing(8)
        c.body.addLayout(box, 0, 0, 1, 3)
        w["status"] = muted("")
        box.addWidget(w["status"])

        def header(text: str, tip: str = "") -> QtWidgets.QLabel:
            lab = muted(text.upper())
            lab.setToolTip(tip)
            return lab

        def rows_in(layout: QtWidgets.QBoxLayout) -> QtWidgets.QGridLayout:
            grid = QtWidgets.QGridLayout()
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(6)
            grid.setColumnStretch(1, 1)
            layout.addLayout(grid)
            return grid

        def add(grid: QtWidgets.QGridLayout, label: str, *widgets, tip: str = "") -> QtWidgets.QLabel:
            r = grid.rowCount()
            lab = QtWidgets.QLabel(label)
            lab.setToolTip(tip)
            grid.addWidget(lab, r, 0, Qt.AlignTop)
            line = QtWidgets.QHBoxLayout()
            line.setSpacing(6)
            for wd in widgets:
                if isinstance(wd, QtWidgets.QLayout):
                    line.addLayout(wd)
                    continue
                if tip and not wd.toolTip():
                    wd.setToolTip(tip)
                line.addWidget(wd)
            line.addStretch(1)
            grid.addLayout(line, r, 1)
            return lab

        def combo(items: list[tuple[str, object]], field: str) -> QtWidgets.QComboBox:
            cb = QtWidgets.QComboBox()
            for text, value in items:
                cb.addItem(text, value)
            cb.activated.connect(lambda i, b=cb: self._change_poly(**{field: b.itemData(i)}))
            return cb

        # ---- where: the usual surroundings as buttons, any other under a fold ----
        w["where"] = QtWidgets.QWidget()
        where = QtWidgets.QVBoxLayout(w["where"])
        where.setContentsMargins(0, 0, 0, 0)
        where.setSpacing(8)
        where.addWidget(header("Around", "Which atoms get a polyhedron, and which of their neighbours are its corners."))
        w["quick"] = QtWidgets.QGridLayout()
        w["quick"].setSpacing(6)
        where.addLayout(w["quick"])
        w["quick_key"] = None
        w["fold"] = Fold("Other centre or corners", "poly_builder")
        w["fold"].head.setToolTip("Any centre element with the corner elements you tick.")
        where.addWidget(w["fold"])
        other = rows_in(w["fold"].body)
        w["center"] = QtWidgets.QComboBox()
        for el in s.elements:
            w["center"].addItem(el, el)
        w["center"].currentIndexChanged.connect(lambda _: self._where_from_controls())
        add(other, "Centre atom", w["center"], tip="The element in the middle of the polyhedra.")
        w["envs"] = QtWidgets.QGridLayout()
        w["envs"].setSpacing(4)
        w["envs"].setColumnStretch(2, 1)
        add(other, "Found", w["envs"], tip="The surroundings of this element in one unit cell, by the bonds the Bonds tab\n"
                                           "allows (neighbours of its own element left out). Click one to take its\n"
                                           "elements as the corners.")
        w["env_key"] = None
        corners = QtWidgets.QGridLayout()
        corners.setSpacing(6)
        w["corners"] = {}
        for n, el in enumerate(s.elements):
            tick = QtWidgets.QCheckBox(el)
            tick.toggled.connect(lambda _: self._where_from_controls())
            w["corners"][el] = tick
            corners.addWidget(tick, n // 4, n % 4)
        corners.setColumnStretch(4, 1)
        w["corners_hint"] = muted("None ticked: all neighbours.")
        w["corners_hint"].setToolTip("With no corner atom ticked, every bonded neighbour of another element is a corner.")
        corners.addWidget(w["corners_hint"], (len(s.elements) + 3) // 4, 0, 1, 5)
        add(other, "Corner atoms", corners, tip="The elements at the corners. A centre gets a polyhedron when at least\n"
                                                "four of its bonded neighbours are of these elements; only those become corners.")
        box.addWidget(w["where"])

        # ---- the look ----
        w["look"] = QtWidgets.QWidget()
        look = QtWidgets.QVBoxLayout(w["look"])
        look.setContentsMargins(0, 0, 0, 0)
        look.setSpacing(8)
        look.addWidget(header("Faces"))
        faces = rows_in(look)
        w["color"] = ColorSwatch("#888888", lambda: self._face_presets(self._pd_element()))
        w["color"].setToolTip("The faces' colour: the centre atom's until you pick one.\n"
                              "The picker suggests greys and shades of the centre atom's colour.")
        w["color"].changed.connect(lambda col: self._change_poly(color=col))
        w["color_reset"] = QtWidgets.QToolButton(text="Centre's")
        w["color_reset"].setToolTip("Follow the centre atom's colour again.")
        w["color_reset"].clicked.connect(lambda: self._change_poly(color=None))
        add(faces, "Colour", w["color"], w["color_reset"])
        w["finish"] = QtWidgets.QComboBox()
        for name in POLY_FINISHES:
            w["finish"].addItem(name, name)
            w["finish"].setItemData(w["finish"].count() - 1, POLY_FINISH_TIPS[name], Qt.ToolTipRole)
        w["finish"].activated.connect(lambda i: self._change_poly(
            finish=w["finish"].itemData(i), opacity=POLY_FINISHES[w["finish"].itemData(i)].opacity))
        add(faces, "Material", w["finish"], tip="How the faces look. Glass shows the centre atom clearly, with bright\n"
                                                "highlights; choosing one also sets a fitting opacity.")
        w["opacity"] = spin(60, 5, 100, 5, 0, " %")
        w["opacity"].valueChanged.connect(lambda v: self._change_poly(opacity=round(v / 100, 3)))
        add(faces, "Opacity", w["opacity"], tip="How opaque the faces are.")

        fold = Fold("Edges", "poly_builder_edges")
        look.addWidget(fold)
        edges = rows_in(fold.body)
        w["edges"] = Switch("")
        w["edges"].toggled.connect(lambda on: self._change_poly(edges=on))
        add(edges, "Draw edges", w["edges"])
        w["shape"] = combo([("Tubes", "tube"), ("Lines", "line")], "edge_shape")
        add(edges, "Drawn as", w["shape"], tip="Tubes are round bars in the crystal, shaded like bonds, with a material.\n"
                                               "Lines keep the same thickness on screen at any zoom.")
        w["pattern"] = combo([("Solid", "solid"), ("Dashed", "dashed"), ("Dotted", "dotted")], "edge_pattern")
        add(edges, "Pattern", w["pattern"])
        w["width"] = spin(1.5, 0.5, 10, 0.5, 1, " px")
        w["width"].setToolTip("How thick lines are on screen.")
        w["width"].valueChanged.connect(lambda v: self._change_poly(edge_width=round(v, 2)))
        w["radius"] = spin(0.05, 0.005, 0.3, 0.005, 3, " Å")
        w["radius"].setToolTip("Half the thickness of a tube, as for bonds.")
        w["radius"].valueChanged.connect(lambda v: self._change_poly(edge_radius=round(v, 4)))
        add(edges, "Thickness", w["width"], w["radius"])
        w["tint"] = combo([("Default (grey 80 %)", "default"), ("Polyhedron's", "polyhedron"), ("Own", "own")],
                          "edge_tint")
        w["tint"].setToolTip("Default: a light grey, close to white. Polyhedron's: the faces' colour. Own: the colour\n"
                             "beside it, whose picker suggests greys, shades of the faces' colour and brass.")
        w["edge_color"] = ColorSwatch(DEFAULT_EDGE_COLOR, lambda: GREYS + shades(w["color"].color, "Polyhedron")
                                      + EDGE_METALS, DEFAULT_EDGE_COLOR)
        w["edge_color"].changed.connect(lambda col: self._change_poly(edge_tint="own", edge_color=col))
        add(edges, "Colour", w["tint"], w["edge_color"])
        w["material"] = QtWidgets.QComboBox()
        w["material"].activated.connect(lambda i: i < len(self._edge_materials())
                                        and self._change_poly(edge_material=self._edge_materials()[i][1]))
        w["material_label"] = add(edges, "Material", w["material"],
                                  tip="The tubes' material: the centre atom's unless you pick another (Style tab ▸\n"
                                      "Materials has the same choices). Lines are flat, so they have none.")
        sliders = Fold("Adjust material…", "edge_material")
        sliders.head.setToolTip("The tubes' material as sliders, to tune it.")
        w["mat_sliders"] = {}
        for param in EDGE_MATERIAL_PARAMS:
            row = self._slider_row(MATERIAL_LABELS[param], 0, 100, 0, MATERIAL_SLIDER_TIPS[param],
                                   lambda v, p=param: self._tune_edge_material(p, v / 100))
            w["mat_sliders"][param] = row
            sliders.body.addWidget(row)
        w["mat_box"] = sliders
        edges.addWidget(sliders, edges.rowCount(), 1)
        w["back"] = combo([("Like the others", "same"), ("Dashed", "dashed"), ("Hidden", "hidden")], "back_edges")
        add(edges, "Far edges", w["back"], tip="The edges on the far side of each polyhedron, behind its faces, as the\n"
                                               "view turns: drawn like the others, dashed and a little fainter, or left out.")

        fold = Fold("Atoms and bonds", "poly_builder_atoms")
        look.addWidget(fold)
        atoms = rows_in(fold.body)
        w["show_center"] = Switch("")
        w["show_center"].toggled.connect(lambda on: self._change_poly(show_center=on))
        add(atoms, "Centre atom", w["show_center"], tip="Draw the atom in the middle. Off, its bonds still reach the "
                                                        "middle,\nunless the next switch is off too.")
        w["bonds"] = Switch("")
        w["bonds"].toggled.connect(lambda on: self._change_poly(hide_bonds=not on))
        add(atoms, "Centre–corner bonds", w["bonds"], tip="Draw the bonds from the centre to the corners. Bonds between\n"
                                                          "corners, and to atoms outside, always stay.")
        w["corner"] = spin(100, 0, 100, 5, 0, " %")
        w["corner"].valueChanged.connect(lambda v: self._change_poly(corner_scale=round(v / 100, 3)))
        add(atoms, "Corner atoms", w["corner"], muted("0 % hides them"),
            tip="The size of the atoms at the corners, as a share of their usual size. 0 % hides them; their bonds\n"
                "stay. Displacement ellipsoids shrink too.")

        fold = Fold("Merging faces", "poly_builder_faces")
        look.addWidget(fold)
        merge = rows_in(fold.body)
        w["tolerance"] = spin(1, 0, MAX_FACE_TOLERANCE, 1, 0, " °")
        w["tolerance"].valueChanged.connect(lambda v: self._change_poly(face_tolerance=float(v)))
        add(merge, "Merge faces within", w["tolerance"],
            tip="Neighbouring triangles whose directions differ by less than this become one face, with edges only\n"
                "between the merged faces: a distorted cube shows six four-sided faces instead of twelve triangles.\n"
                "0 merges only triangles in one plane.")
        box.addWidget(w["look"])

        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(6)

        def button(key: str, text: str, tip: str, slot, primary: bool = False):
            btn = QtWidgets.QToolButton(text=text)
            btn.setToolTip(tip)
            if primary:
                btn.setObjectName("primary")
            btn.clicked.connect(lambda: slot())
            buttons.addWidget(btn)
            w[key] = btn

        button("add", "Add polyhedra", "Keep these polyhedra, as a rule in the list above.", self._add_new_poly, True)
        button("cancel", "Cancel", "Take the preview away again.", self._cancel_new_poly)
        button("revert", "Revert", "Put the rule back as it was when you clicked Edit.", self._revert_poly_rule)
        button("done", "Done", "Close the rule; its changes are already in the picture.", self._close_poly_editor)
        button("sel", "Selected polyhedra", "Give the polyhedra selected in the view a look of their own, which stays\n"
                                            "when their rule's look changes.", self._edit_selected_polys)
        button("reset", "Back to rule's look", "The selected polyhedra take their rule's look again.",
               self._reset_poly_looks)
        button("reset_all", "Reset all polyhedra", "Every polyhedron takes its rule's look again.",
               lambda: self._reset_poly_looks(everywhere=True))
        buttons.addStretch(1)
        box.addLayout(buttons)
        self.forms["Polyhedra"].addWidget(c)

    def _candidates(self) -> list[tuple[str, dict[str, int], int, int]]:
        """The usual surroundings: for each element whose most common neighbourhood has at least four atoms of
        other elements, (element, that neighbourhood, how many sites have it, how many other ones there are)."""
        out = []
        for el in self.structure.elements:
            found = self._environments().get(el, [])
            if found and sum(found[0][0].values()) >= 4:
                out.append((el, found[0][0], found[0][1], len(found) - 1))
        return out

    def _environments(self) -> dict:
        """Every element's neighbourhoods in one unit cell (see model.environments), kept until the bond
        table changes."""
        w, st = self._pd, self.st
        key = (tuple((r.a, r.b, r.min_len, r.max_len, r.enabled) for r in st.bond_rules), st.major_only)
        if w.get("envs_all") is None or w["envs_all"][0] != key:
            try:
                found = all_environments(self.structure, st)
            except Exception:  # noqa: BLE001  the lists are a help only
                found = {}
            w["envs_all"] = (key, found)
        return w["envs_all"][1]

    def _show_quick(self, current: str | None):
        """The Around buttons, the one for `current` pressed; ✓ on those that already have a rule."""
        w, st = self._pd, self.st
        existing = set(self._pd_new["before"]) if self._pd_target == NEW and self._pd_new else set(st.poly_styles)
        cands = self._candidates()
        key = (current, tuple(sorted(existing)), tuple((el, tuple(env.items())) for el, env, _, _ in cands))
        if key == w["quick_key"]:
            return
        w["quick_key"] = key
        grid = w["quick"]
        _clear(grid)
        for n, (el, env, count, others) in enumerate(cands):
            k = rule_key(el, set(env))
            made = k in existing and k != current
            btn = QtWidgets.QToolButton(text=f"{el} – {_formula(env)}{'  ✓' if made else ''}", checkable=True)
            btn.setChecked(k == current)
            btn.setToolTip(f"Every {el} atom, with its bonded {', '.join(sorted(env))} as the corners:\n"
                           f"{count} {el} site{'s' if count > 1 else ''} in the cell have {_formula(env)}"
                           + (f"; {others} other surrounding{'s' if others > 1 else ''} too (Other centre or corners)."
                              if others else ".")
                           + ("\nAlready a rule: click to open it." if made else ""))
            btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            btn.clicked.connect(lambda _=False, el=el, env=env: self._pick_candidate(el, set(env)))
            grid.addWidget(btn, n // 2, n % 2)
        if not cands:
            grid.addWidget(muted("No element has four or more bonded neighbours of other elements in the cell: "
                                 "choose any centre and corners under Other, or change the bonds on the Bonds tab."),
                           0, 0, 1, 2)

    def _show_environments(self, el: str):
        """The Found row: each neighbourhood of the centre element in the cell, as a button that ticks its corners."""
        w = self._pd
        key = (el, tuple((r.a, r.b, r.min_len, r.max_len, r.enabled) for r in self.st.bond_rules), self.st.major_only)
        if key == w["env_key"]:
            return
        w["env_key"] = key
        _clear(w["envs"])
        found = self._environments().get(el, [])
        if not found:
            w["envs"].addWidget(muted("none in the cell"), 0, 0)
        for n, (env, count) in enumerate(found[:9]):
            btn = QtWidgets.QToolButton(text=f"{_formula(env)}  ×{count}")
            btn.setToolTip(f"{count} {el} site{'s' if count > 1 else ''} in the cell with {_formula(env)} bonded.\n"
                           "Click to take these elements as the corners.")
            btn.setEnabled(bool(env))
            btn.clicked.connect(lambda _=False, env=env: self._take_environment(env))
            w["envs"].addWidget(btn, n // 2, n % 2)

    def _show_where(self, key: str):
        """The Around buttons and the Other controls, for the rule `key`."""
        w, st = self._pd, self.st
        ps = st.poly_styles[key]
        el = rule_element(st, key)
        widgets = [w["center"], *w["corners"].values()]
        for wd in widgets:
            wd.blockSignals(True)
        w["center"].setCurrentIndex(max(w["center"].findData(el), 0))
        for e, tick in w["corners"].items():
            tick.setChecked(bool(ps.ligands) and e in ps.ligands)
        for wd in widgets:
            wd.blockSignals(False)
        w["corners_hint"].setVisible(not ps.ligands)
        self._show_environments(el)
        self._show_quick(key)

    def _edge_materials(self) -> list[tuple[str, Material | None]]:
        return [(CENTRE_MATERIAL, None), *((n, m) for n, m in MATERIALS.items() if not m.lamp),
                *((m.name, m) for m in self._custom_materials)]

    def _pd_element(self) -> str:
        """The centre element of the polyhedra the look card shows."""
        if self._pd_target == SELECTED:
            chosen = self._selected_polys()
            return rule_element(self.st, chosen[0][1]) if chosen else ""
        key = self._edited_key()
        return rule_element(self.st, key) if key else ""

    def _face_presets(self, el: str) -> list[tuple[str, str]]:
        """Suggested face colours: greys, and shades of the centre atom's colour."""
        sty = self.st.atom_styles.get(el) if self.st else None
        return GREYS + (shades(sty.color, f"Centre atom ({el})") if sty else [])

    def _shown_edge_material(self) -> Material:
        """The tubes' material as the sliders show it: their own, else the centre atom's (the style's finish
        reads as the plain default material)."""
        ps = self._shown_poly_style() or PolyStyle()
        return edge_surface(self.st, self._pd_element(), ps, self._material) or Material()

    def _tune_edge_material(self, param: str, v: float):
        m = replace(self._shown_edge_material(), name="Custom", **{param: v})
        self._change_poly(edge_material=m)

    def _selected_polys(self) -> list[tuple[tuple, str]]:
        """(centre key, rule) of the selected polyhedra, and of those whose centre atom is selected."""
        sc = self.scene
        keys = self.selection.polyhedra | self.selection.atoms
        if not sc or not keys:
            return []
        return [(sc.atom_key(c), rule) for rule, p in sc.polyhedra.items() if rule in self.st.poly_styles
                for c in p.centers if sc.atom_key(c) in keys]

    def _shown_poly_style(self) -> PolyStyle | None:
        """The look the card shows: the new polyhedra's, the rule's, or the first selected polyhedron's."""
        if self._pd_target == SELECTED:
            chosen = self._selected_polys()
            return poly_style_of(self.st, chosen[0][1], chosen[0][0]) if chosen else None
        key = self._edited_key()
        return self.st.poly_styles.get(key) if key else None

    def _fill_poly_details(self):
        """Show on the look card what it edits, and that thing's look."""
        w, st = self._pd, self.st
        if not w or not st:
            return
        t = self._pd_target
        if t == NEW and not self._pd_new or t not in (NEW, SELECTED, None) and t not in st.poly_styles:
            t = self._pd_target = None
        key = self._edited_key()
        chosen = self._selected_polys() if t == SELECTED else []
        n_own = len(st.poly_looks)
        mine = (f" {n_own} polyhedr{'a have a look of their' if n_own > 1 else 'on has a look of its'} own."
                if n_own else "")
        if t == NEW:
            corners = ", ".join(sorted(st.poly_styles[key].ligands or ())) or "all neighbours"
            text = (f"<b>New polyhedra</b> around {rule_element(st, key)}, with {corners} as corners: shown in the view. "
                    "Add polyhedra keeps them.")
            if key in self._pd_new["before"]:
                text += f" This changes the {rule_label(st, key)} rule."
        elif t == SELECTED:
            if chosen:
                els = sorted({rule_label(st, rule) for _, rule in chosen})
                text = (f"<b>{len(chosen)} selected polyhedr{'a' if len(chosen) > 1 else 'on'}</b> ({', '.join(els)}): "
                        f"changes give them a look of their own.{mine}")
            else:
                text = ("<b>Selected polyhedra</b>: click a polyhedron or its centre atom in the view (Ctrl+click for "
                        "several) to give it a look of its own." + mine)
        elif key:
            text = f"<b>Rule {rule_label(st, key)}</b>: changes show at once.{mine}"
        else:
            text = ("Click <b>Edit</b> on a rule or <b>New polyhedra</b> above, or click polyhedra in the view to give "
                    "them a look of their own." + mine)
        w["status"].setText(text)
        w["where"].setVisible(key is not None)
        w["look"].setVisible(t is not None)
        changed = bool(self._pd_revert) and self._poly_rules_now() != self._pd_revert[1]
        for k, on in (("add", t == NEW), ("cancel", t == NEW), ("revert", key is not None and t != NEW),
                      ("done", key is not None and t != NEW), ("reset", t == SELECTED),
                      ("reset_all", t in (SELECTED, None) and bool(st.poly_looks)),
                      ("sel", t != SELECTED and bool(self._selected_polys()))):
            w[k].setVisible(on)
        w["revert"].setEnabled(changed)
        w["reset"].setEnabled(any(k in st.poly_looks for k, _ in chosen))
        if t is None:
            return
        if key:
            self._show_where(key)
        ps = self._shown_poly_style()
        w["look"].setEnabled(ps is not None)
        ps = ps or PolyStyle()
        keys = ("finish", "opacity", "edges", "shape", "pattern", "width", "radius", "tint", "material", "back",
                "show_center", "bonds", "corner", "tolerance")
        for k in keys:
            w[k].blockSignals(True)
        if chosen:      # its own colour, or its centre atom's own colour, or the element's
            sc, centre_key, rule = self.scene, chosen[0][0], chosen[0][1]
            center = next(c for c in sc.polyhedra[rule].centers if sc.atom_key(c) == centre_key)
            w["color"].set_color(center_poly_color(sc, st, rule, center, ps))
        elif key:
            w["color"].set_color(poly_color(st, key, ps))
        w["finish"].setCurrentIndex(max(w["finish"].findData(ps.finish), 0))
        w["opacity"].setValue(ps.opacity * 100)
        w["edges"].setChecked(ps.edges)
        for k, value in (("shape", ps.edge_shape), ("pattern", ps.edge_pattern), ("tint", ps.edge_tint),
                         ("back", ps.back_edges)):
            w[k].setCurrentIndex(max(w[k].findData(value), 0))
        tube = ps.edge_shape == "tube"
        w["width"].setValue(ps.edge_width)
        w["radius"].setValue(ps.edge_radius)
        w["width"].setVisible(not tube)
        w["radius"].setVisible(tube)
        w["edge_color"].set_color(ps.edge_color)
        mat = w["material"]
        mat.clear()
        names = self._edge_materials()
        for name, _ in names:
            mat.addItem(name)
        em = ps.edge_material
        at = next((i for i, (_, m) in enumerate(names) if m == em), None)
        if at is None and em is not None:     # tuned with the sliders: shown as its own entry
            mat.addItem(f"{em.name} (adjusted)" if em.name != "Custom" else "Custom")
            at = mat.count() - 1
        mat.setCurrentIndex(at or 0)
        for k in ("shape", "pattern", "width", "radius", "tint", "edge_color", "back"):
            w[k].setEnabled(ps.edges)
        for wd in (mat, w["material_label"], w["mat_box"]):
            wd.setEnabled(ps.edges and tube)
        shown_mat = self._shown_edge_material()
        for param, row in w["mat_sliders"].items():
            row.set_value(round(getattr(shown_mat, param) * 100))
        w["show_center"].setChecked(ps.show_center)
        w["bonds"].setChecked(not ps.hide_bonds)
        w["corner"].setValue(ps.corner_scale * 100)
        w["tolerance"].setValue(ps.face_tolerance)
        for k in keys:
            w[k].blockSignals(False)
