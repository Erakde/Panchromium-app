# SPDX-License-Identifier: MIT
"""The Scene tab: what is drawn. Model, View direction, Unit cell, Axes and Legend.

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from ..view import render as render_
from ..view.model import AXES_HOME, LEGEND_HOME, Settings, not_positive_definite, legend_entries
from ..core.directions import MAX_DISTANCE, MIN_DISTANCE, along, normal_to, perspective_angle, view_up
from ..view.styles import MATERIALS, STYLES
from .widgets import ColorSwatch, FontPopup, Switch, blender_tag, muted, spin
from .common import CELL_SHAPE_NAMES, _distance_to_slider, _slider_to_distance


class DisplayTab:
    def _set_model(self, model: str):
        if self.st is None or self.st.model == model:
            return
        self.st.model = model
        if self._model_rows is not None:
            self._model_rows()
        self._apply_look()      # ambient occlusion follows the atom size
        self.refresh()

    def _model_card(self, st: Settings):
        """How atoms and bonds are drawn: balls, ellipsoids, lines or touching spheres."""
        c = self._card("Model")
        buttons = QtWidgets.QGridLayout()
        buttons.setSpacing(6)
        for k, act in enumerate(self.model_actions.values()):   # the same choice as the toolbar's Model menu
            b = QtWidgets.QToolButton()
            b.setDefaultAction(act)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            buttons.addWidget(b, k // 2, k % 2)
        c.body.addLayout(buttons, 0, 0, 1, 2)

        prob_label = QtWidgets.QLabel("Probability")
        prob = spin(st.probability * 100, 5, 99, 5, 0, " %")
        prob.setToolTip("Each ellipsoid holds its atom's centre with this probability.\n"
                        "95 % by default; 50 % is the other common choice.")
        ellipses = Switch("Principal ellipses")
        ellipses.setToolTip("Draw the three principal ellipses on anisotropic atoms.\n"
                            "Isotropic atoms stay plain, so the two kinds are told apart.")
        ellipses.setChecked(st.principal_ellipses)
        s = self.structure
        if not s.has_adps:
            note = "This file has no displacement parameters, so every atom stays a ball."
        else:
            bad = not_positive_definite(s)
            note = (f"Not positive definite, drawn flattened: {', '.join(bad)}." if bad else "")
        adp_note = muted(note)
        adp_note.setWordWrap(True)
        c.body.addWidget(prob_label, 1, 0)
        c.body.addWidget(prob, 1, 1, Qt.AlignRight)
        c.body.addWidget(ellipses, 2, 0)
        ring_box = QtWidgets.QHBoxLayout()
        ring_label = QtWidgets.QLabel("Thickness")
        ring_width = spin(st.ellipse_width, 0.5, 8, 0.1, 1, " px")
        tip = ("Line width of the principal ellipses on screen, in pixels (1.4 by default).\n"
               "In Blender and glTF the rings are thin tubes that get thicker or thinner in step.")
        for w in (ring_label, ring_width):
            w.setToolTip(tip)
        ring_box.addWidget(ring_label)
        ring_box.addWidget(ring_width)
        c.body.addLayout(ring_box, 2, 1, Qt.AlignRight)
        c.body.addWidget(adp_note, 3, 0, 1, 2)
        wire_label = QtWidgets.QLabel("Line width")
        wire = spin(st.wire_width, 1, 12, 0.5, 1, " px")
        wire.setToolTip("Bond line width on screen, in pixels.")
        c.body.addWidget(wire_label, 4, 0)
        c.body.addWidget(wire, 4, 1, Qt.AlignRight)

        def update_rows():
            for w in (prob_label, prob, ellipses, ring_label, ring_width):
                w.setVisible(st.model == "ellipsoid")
            for w in (ring_label, ring_width):
                w.setEnabled(st.principal_ellipses)
            adp_note.setVisible(st.model == "ellipsoid" and bool(note))
            for w in (wire_label, wire):
                w.setVisible(st.model == "wireframe")

        self._model_rows = update_rows          # _set_model calls it, whichever button chose the model
        prob.valueChanged.connect(lambda v: (setattr(st, "probability", v / 100), self.refresh()))
        ellipses.toggled.connect(lambda v: (setattr(st, "principal_ellipses", v), update_rows(), self.refresh()))
        ring_width.valueChanged.connect(lambda v: (setattr(st, "ellipse_width", v), self.refresh()))
        wire.valueChanged.connect(lambda v: (setattr(st, "wire_width", v), self.refresh()))
        update_rows()
        self.forms["Scene"].addWidget(c)

    def _direction_card(self):
        """Which way the camera looks: down an axis, along [uvw] or straight at a plane (hkl); and the projection."""
        c = self._card("View direction")
        row = 0
        c.body.addWidget(QtWidgets.QLabel("Along an axis"), row, 0)
        axes = QtWidgets.QHBoxLayout()
        axes.setSpacing(6)
        for act in self.along_actions.values():          # the same actions as the toolbar's View menu
            b = QtWidgets.QToolButton()
            b.setDefaultAction(act)
            b.setText(act.text().split()[-1])
            font = b.font()
            font.setItalic(True)                         # a, b, c: lattice axes are written in italic
            b.setFont(font)
            b.setFixedWidth(52)
            axes.addWidget(b)
        c.body.addLayout(axes, row, 1, Qt.AlignRight)

        for kind, label, indices, tip in (
                ("uvw", "Along [uvw]", self._uvw,
                 "The lattice direction u·a + v·b + w·c. It points out of the screen, towards you.\n"
                 "[1 1 0] looks down the face diagonal of a and b; [1 1 1] down the body diagonal."),
                ("hkl", "At the plane (hkl)", self._hkl,
                 "Look straight at the lattice plane (hkl), along its normal, so the plane lies flat in the\n"
                 "screen. In a cubic cell this is the same as [hkl]; in other cells it usually is not.")):
            row += 1
            lab = QtWidgets.QLabel(label)
            lab.setToolTip(tip)
            c.body.addWidget(lab, row, 0)
            boxes = QtWidgets.QHBoxLayout()
            boxes.setSpacing(4)
            for i in range(3):
                box = QtWidgets.QSpinBox()
                box.setRange(-99, 99)
                box.setValue(indices[i])
                box.setFixedWidth(52)
                box.setToolTip(tip)
                box.valueChanged.connect(lambda v, ix=indices, k=i: ix.__setitem__(k, v))
                boxes.addWidget(box)
            go = QtWidgets.QToolButton(text="Look")
            go.setToolTip(tip)
            go.clicked.connect(lambda _=False, k=kind, ix=indices: self._look_along(k, list(ix)))
            boxes.addWidget(go)
            c.body.addLayout(boxes, row, 1, Qt.AlignRight)

        row += 1
        projection = QtWidgets.QHBoxLayout()
        projection.setSpacing(6)
        for act in (self.act_ortho, self.act_persp):
            b = QtWidgets.QToolButton()
            b.setDefaultAction(act)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            projection.addWidget(b)
        c.body.addLayout(projection, row, 0, 1, 2)

        row += 1
        tip = ("Perspective only. How far the camera stands from the crystal, in heights of the picture.\n"
               "Near: a wide lens, strong perspective, the far side much smaller.\n"
               "Far: a long lens, almost flat, like Orthographic.\n"
               "The crystal keeps its size on screen; zooming and turning keep the distance.\n"
               "The saved picture and the Blender script use the same lens.")
        dist_label = QtWidgets.QLabel("Camera distance")
        dist_label.setToolTip(tip)
        slider = QtWidgets.QSlider(Qt.Horizontal)
        slider.setRange(0, 1000)
        slider.setToolTip(tip)
        box = spin(self._persp_distance, MIN_DISTANCE, MAX_DISTANCE, 0.1, 2, " ×")
        box.setToolTip(tip + "\nType a value, or use the arrows for steps of 0.1.")
        slider.setValue(_distance_to_slider(self._persp_distance))
        slider.valueChanged.connect(lambda v: self._set_persp_distance(_slider_to_distance(v)))
        box.valueChanged.connect(self._set_persp_distance)
        dist_row = QtWidgets.QHBoxLayout()
        dist_row.addWidget(dist_label)
        dist_row.addWidget(slider, 1)
        dist_row.addWidget(box)
        c.body.addLayout(dist_row, row, 0, 1, 2)
        self._distance_widgets = (dist_label, slider, box)
        self._show_distance_row()
        row += 1
        note = muted("c points up on the screen, or b when you look close to c. The crystal is fitted to the "
                     "window; drag to turn it from there. The saved picture and the Blender script take the same "
                     "direction and projection.")
        note.setWordWrap(True)
        c.body.addWidget(note, row, 0, 1, 2)
        self.forms["Scene"].addWidget(c)

    def _look_along(self, kind: str, indices) -> None:
        """Turn the camera to look along [uvw] (kind "uvw") or straight at the plane (hkl) (kind "hkl").
        The direction points out of the screen, towards the viewer, and the crystal is fitted to the window."""
        if not self.structure:
            self.statusBar().showMessage("Open a structure first")
            return
        lattice = self.structure.lattice
        try:
            d = along(lattice, indices) if kind == "uvw" else normal_to(lattice, indices)
        except ValueError as e:
            text = str(e)
            self.statusBar().showMessage(text[0].upper() + text[1:])
            return
        self.plotter.view_vector(d, viewup=view_up(lattice, d))
        ix = " ".join(str(int(i)) for i in indices)
        self.statusBar().showMessage(f"Looking along [{ix}]" if kind == "uvw" else f"Looking straight at the plane ({ix})")

    def _set_perspective(self, on: bool):
        """Switch the projection, keeping the crystal the same size on screen: the picture's height at the
        focal point stays, and the perspective camera stands at the chosen distance from it."""
        self._perspective = on
        self._prefs.setValue("view/perspective", on)
        cam = self.plotter.renderer.GetActiveCamera()
        if on:
            height = 2 * cam.GetParallelScale()
            cam.ParallelProjectionOff()
            self._place_camera(height)
        else:
            height = 2 * cam.GetDistance() * np.tan(np.radians(cam.GetViewAngle()) / 2)
            cam.SetParallelScale(height / 2)
            cam.ParallelProjectionOn()
        self._show_distance_row()
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def _place_camera(self, height: float):
        """Give the perspective camera the lens of the chosen distance, and stand it where it sees `height`
        at the focal point, along the same line of sight."""
        cam = self.plotter.renderer.GetActiveCamera()
        cam.SetViewAngle(perspective_angle(self._persp_distance))
        focal = np.array(cam.GetFocalPoint())
        cam.SetPosition(*(focal - self._persp_distance * height * np.array(cam.GetDirectionOfProjection())))

    def _refit_lens(self):
        """After VTK fitted the crystal with its own 30 degree lens: the same fit with the chosen lens. VTK stands
        the camera where the crystal's bounding sphere just fills the lens, so do the same with our angle."""
        if not self._perspective:
            return
        cam = self.plotter.renderer.GetActiveCamera()
        radius = cam.GetDistance() * np.sin(np.radians(cam.GetViewAngle()) / 2)
        angle = perspective_angle(self._persp_distance)
        cam.SetViewAngle(angle)
        focal = np.array(cam.GetFocalPoint())
        cam.SetPosition(*(focal - radius / np.sin(np.radians(angle) / 2) * np.array(cam.GetDirectionOfProjection())))
        self.plotter.renderer.ResetCameraClippingRange()

    def _set_persp_distance(self, distance: float):
        distance = min(max(float(distance), MIN_DISTANCE), MAX_DISTANCE)
        if self._distance_widgets is not None:
            _, slider, box = self._distance_widgets
            for w, v in ((slider, _distance_to_slider(distance)), (box, distance)):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
        if abs(distance - self._persp_distance) < 1e-9:
            return
        self._persp_distance = distance
        self._prefs.setValue("view/perspective_distance", distance)
        cam = self.plotter.renderer.GetActiveCamera()
        if self._perspective:
            self._place_camera(2 * cam.GetDistance() * np.tan(np.radians(cam.GetViewAngle()) / 2))
            self.plotter.renderer.ResetCameraClippingRange()
            self.plotter.render()
        else:
            cam.SetViewAngle(perspective_angle(distance))     # ready for the switch to Perspective

    def _show_distance_row(self):
        """The Camera distance row only means something in Perspective, so it is hidden in Orthographic."""
        if self._distance_widgets is not None:
            for w in self._distance_widgets:
                w.setVisible(self._perspective)

    def _cell_card(self, st: Settings):
        cs, form = st.cell_style, self.forms["Scene"]
        c = self._card("Unit cell")
        show = Switch("Show unit cell")
        show.setToolTip("Outline one unit cell.")
        self._bind("cell", show)
        c.body.addWidget(show, 0, 0, 1, 2)
        shapes = QtWidgets.QHBoxLayout()
        shapes.setSpacing(6)
        group = QtWidgets.QButtonGroup(c)
        for shape, label in CELL_SHAPE_NAMES.items():
            b = QtWidgets.QToolButton(text=label, checkable=True)
            b.setChecked(cs.shape == shape)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            b.setToolTip({"line": "Thin lines, the same width at any zoom.",
                          "dashed": "Dashed lines, the same width at any zoom.",
                          "cylinder": "Round bars with depth and shading, joined by balls at the corners.",
                          "square": "Square bars along the cell faces, joined by cubes at the corners."}[shape])
            group.addButton(b)
            b.toggled.connect(lambda on, sh=shape: on and set_shape(sh))
            shapes.addWidget(b)
        c.body.addLayout(shapes, 1, 0, 1, 2)

        follow = Switch("Style colour")
        follow.setToolTip("On: the cell takes the line colour of the view style.\n"
                          "Off: it uses the colour on the right.")
        follow.setChecked(cs.color is None)
        swatch = ColorSwatch(cs.color or self._line_color())
        swatch.setEnabled(cs.color is not None)
        c.body.addWidget(follow, 2, 0)
        c.body.addWidget(swatch, 2, 1, Qt.AlignRight)

        width_label, thick_label = QtWidgets.QLabel("Width"), QtWidgets.QLabel("Thickness")
        width = spin(cs.width or STYLES[self._style].line_width, 0.5, 12, 0.5, 1, " px")
        width.setToolTip("Line width on screen, in pixels.")
        thick = spin(cs.radius * 2, 0.02, 1.0, 0.02, suffix=" Å")
        thick.setToolTip("Bar thickness in Å, so it scales with the crystal.")
        c.body.addWidget(width_label, 3, 0)
        c.body.addWidget(width, 3, 1, Qt.AlignRight)
        c.body.addWidget(thick_label, 4, 0)
        c.body.addWidget(thick, 4, 1, Qt.AlignRight)
        mat_label, mat_box = QtWidgets.QLabel("Material"), QtWidgets.QComboBox()
        mat_box.setToolTip("The bars' surface. “Same as atoms” follows the material chosen for all atoms\n"
                           "on the Materials card, and changes with it.")

        def fill_materials():
            mat_box.blockSignals(True)
            mat_box.clear()
            mat_box.addItem("Same as atoms", None)
            for m in (*MATERIALS.values(), *self._custom_materials):
                mat_box.addItem(m.name, m)
            if cs.material is not None and not any(m == cs.material for m in
                                                   (*MATERIALS.values(), *self._custom_materials)):
                mat_box.addItem(cs.material.name, cs.material)       # e.g. from a saved file
            mat_box.setCurrentIndex(next((i for i in range(mat_box.count()) if mat_box.itemData(i) == cs.material), 0))
            mat_box.blockSignals(False)

        fill_materials()
        mat_box.activated.connect(lambda i: (setattr(cs, "material", mat_box.itemData(i)), self.refresh()))
        self._cell_materials = fill_materials
        c.body.addWidget(mat_label, 5, 0)
        c.body.addWidget(mat_box, 5, 1, Qt.AlignRight)
        shadow = Switch("Casts shadows")
        shadow.setToolTip("In Blender: whether the cell casts shadows, on itself and on the atoms, bonds and floor.\n"
                          "Off (the default) keeps the cell out of every shadow; it is still lit and seen.\n"
                          "Needs Shadows on (Blender tab ▸ Blender lighting). The view draws no shadows.")
        shadow.setChecked(cs.shadows)
        shadow.toggled.connect(lambda on: setattr(cs, "shadows", on))
        shadow_row = QtWidgets.QHBoxLayout()
        shadow_row.setSpacing(6)
        shadow_row.addWidget(shadow)
        shadow_tag = blender_tag()
        shadow_row.addWidget(shadow_tag)
        shadow_row.addStretch(1)
        c.body.addLayout(shadow_row, 6, 0, 1, 2)
        controls = (*(group.buttons()), follow, swatch, width_label, width, thick_label, thick, mat_label, mat_box,
                    shadow)

        def update_rows():
            for w in (width_label, width):
                w.setVisible(not cs.solid)
            for w in (thick_label, thick, mat_label, mat_box):
                w.setVisible(cs.solid)
            for w in controls:
                w.setEnabled(st.show_cell and (w is not swatch or cs.color is not None))

        def set_shape(shape):
            cs.shape = shape
            update_rows()
            self.refresh()

        def set_follow(on):
            cs.color = None if on else swatch.color
            update_rows()
            self.refresh()

        show.toggled.connect(lambda v: update_rows())     # _view_toggle has set st.show_cell and redrawn
        follow.toggled.connect(set_follow)
        swatch.changed.connect(lambda col: (setattr(cs, "color", col), self.refresh()))
        width.valueChanged.connect(lambda v: (setattr(cs, "width", v), self.refresh()))
        thick.valueChanged.connect(lambda v: (setattr(cs, "radius", v / 2), self.refresh()))
        update_rows()
        form.addWidget(c)

    def _axes_card(self, st: Settings):
        """The a, b, c axes: a marker placed in the view, apart from the crystal."""
        ax = st.axes_style
        c = self._card("Axes")
        show = Switch("Show axes")
        show.setToolTip("A marker of the a, b and c directions in the view.\n"
                        "It turns with the crystal and is not part of it.")
        self._bind("axes", show)
        c.body.addWidget(show, 0, 0, 1, 4)

        x = spin(ax.x * 100, -50, 150, 1, 0, " %")
        y = spin(ax.y * 100, -50, 150, 1, 0, " %")
        x.setToolTip("Where the marker's centre is: from the left edge of the view.\nBeyond 0-100 % it goes off the view; bring it back here.")
        y.setToolTip("Where the marker's centre is: from the bottom edge of the view.\nBeyond 0-100 % it goes off the view; bring it back here.")
        c.body.addWidget(QtWidgets.QLabel("Position X"), 1, 0, 1, 2)
        c.body.addWidget(x, 1, 2, 1, 2, Qt.AlignRight)
        c.body.addWidget(QtWidgets.QLabel("Position Y"), 2, 0, 1, 2)
        c.body.addWidget(y, 2, 2, 1, 2, Qt.AlignRight)
        move = QtWidgets.QToolButton(text="Move with the mouse", checkable=True)
        move.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        move.setToolTip("While on, drag the marker to place it. Only a drag that starts on the marker moves it;\n"
                        "everywhere else the mouse still rotates and selects as usual.\n"
                        "Switch it off when you are done, so a click on the marker cannot move it by mistake.")
        reset = QtWidgets.QToolButton(text="Reset position")
        reset.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        reset.setToolTip("Send the marker back to its starting place.")
        both = QtWidgets.QHBoxLayout()
        both.setSpacing(6)
        both.addWidget(move)
        both.addWidget(reset)
        c.body.addLayout(both, 3, 0, 1, 4)
        size = spin(ax.size, 40, 800, 10, 0, " px")
        size.setToolTip("Size of the arrows in screen pixels. It is the same for every structure, in any window,\n"
                        "and on any screen (the display's own scaling is taken into account).")
        c.body.addWidget(QtWidgets.QLabel("Size"), 4, 0, 1, 2)
        c.body.addWidget(size, 4, 2, 1, 2, Qt.AlignRight)
        thick = spin(ax.thickness, 1, 60, 1, 0, " px")
        thick.setToolTip("Thickness of the arrows in screen pixels. It does not change with the size.")
        c.body.addWidget(QtWidgets.QLabel("Thickness"), 5, 0, 1, 2)
        c.body.addWidget(thick, 5, 2, 1, 2, Qt.AlignRight)

        heads = QtWidgets.QHBoxLayout()
        heads.setSpacing(6)
        head_group = QtWidgets.QButtonGroup(c)
        for head, label in (("none", "No head"), ("cone", "Arrowhead"), ("round", "Rounded")):
            b = QtWidgets.QToolButton(text=label, checkable=True)
            b.setChecked(ax.head == head)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            b.setToolTip("The end of the arrows: flat, an arrowhead, or rounded off with a half sphere.")
            head_group.addButton(b)
            b.toggled.connect(lambda on, h=head: on and (setattr(ax, "head", h), self.refresh()))
            heads.addWidget(b)
        c.body.addLayout(heads, 6, 0, 1, 4)

        labels = Switch("Labels <i>a</i>, <i>b</i>, <i>c</i>")
        labels.setToolTip("Write a, b and c beside the arrows.")
        labels.setChecked(ax.labels)
        c.body.addWidget(labels, 7, 0, 1, 4)
        font = QtWidgets.QToolButton()
        font.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        font.setToolTip("Font, bold, italic and size of the labels.")

        def font_text():
            style = ", ".join(n for n, on in (("bold", ax.bold), ("italic", ax.italic)) if on)
            font.setText(f"Label font: {ax.font_family}{', ' + style if style else ''}, {ax.label_size:g} px")

        def pick_font(family, bold, italic, size):
            ax.font_family, ax.bold, ax.italic, ax.label_size = family, bold, italic, size
            font_text()
            self.refresh()

        def open_font():
            pop = FontPopup(ax.font_family, ax.bold, ax.italic, ax.label_size, self)
            pop.changed.connect(pick_font)
            pop.adjustSize()
            pop.move(font.mapToGlobal(QtCore.QPoint(0, font.height() + 4)))
            pop.show()

        font_text()
        font.clicked.connect(open_font)
        c.body.addWidget(font, 8, 0, 1, 4)
        gap_label, gap = QtWidgets.QLabel("Label distance"), spin(ax.label_gap, -20, 80, 1, 0, " px")
        gap.setToolTip("How far the labels sit from the tips of the arrows, in screen pixels.\n"
                       "Lower it to bring them closer; negative values go over the tip.")
        c.body.addWidget(gap_label, 9, 0, 1, 2)
        c.body.addWidget(gap, 9, 2, 1, 2, Qt.AlignRight)
        same = Switch("Same colour and size")
        same.setToolTip("On: the three arrows share one colour and length.\n"
                        "Off: set each arrow's colour and length.")
        same.setChecked(ax.shared)
        c.body.addWidget(same, 10, 0, 1, 4)
        color_label, color = QtWidgets.QLabel("Colour"), ColorSwatch(ax.color)
        c.body.addWidget(color_label, 11, 0, 1, 2)
        c.body.addWidget(color, 11, 2, 1, 2, Qt.AlignRight)
        own = []                    # the rows that exist only when the axes are told apart
        for k, name in enumerate("abc"):
            lab = QtWidgets.QLabel(name)
            sw = ColorSwatch(ax.colors[k])
            sw.changed.connect(lambda col, k=k: (setattr(ax, "colors", tuple(col if i == k else v for i, v in enumerate(ax.colors))),
                                                 self.refresh()))
            ln = spin(ax.scales[k] * 100, 20, 150, 5, 0, " %")
            ln.setToolTip(f"Length of the {name} arrow, relative to the full size.")
            ln.valueChanged.connect(lambda v, k=k: (setattr(ax, "scales", tuple(v / 100 if i == k else s for i, s in enumerate(ax.scales))),
                                                    self.refresh()))
            c.body.addWidget(lab, 12 + k, 0)
            c.body.addWidget(sw, 12 + k, 1)
            c.body.addWidget(ln, 12 + k, 2, 1, 2, Qt.AlignRight)
            own += [lab, sw, ln]

        def update_rows():
            for w in (color_label, color):
                w.setVisible(ax.shared)
            for w in own:
                w.setVisible(not ax.shared)
            for w in (font, gap_label, gap):
                w.setVisible(ax.labels)
            for w in (x, y, move, reset, size, thick, *head_group.buttons(), labels, font, gap, same, color, *own):
                w.setEnabled(st.show_axes)
            if not st.show_axes:
                move.setChecked(False)

        def set_shared(on):
            ax.shared = on
            update_rows()
            self.refresh()

        def moved(nx, ny):
            """The marker was dragged: follow it in the boxes without feeding back."""
            for w, v in ((x, nx), (y, ny)):
                w.blockSignals(True)
                w.setValue(v * 100)
                w.blockSignals(False)

        def go_home():
            ax.x, ax.y = AXES_HOME
            moved(ax.x, ax.y)
            self.refresh()

        self._axes_moved = moved
        show.toggled.connect(lambda v: update_rows())     # _view_toggle has set st.show_axes and redrawn
        x.valueChanged.connect(lambda v: (setattr(ax, "x", v / 100), self.refresh()))
        y.valueChanged.connect(lambda v: (setattr(ax, "y", v / 100), self.refresh()))
        move.toggled.connect(self._set_axes_move)
        reset.clicked.connect(go_home)
        gap.valueChanged.connect(lambda v: (setattr(ax, "label_gap", v), self.refresh()))
        size.valueChanged.connect(lambda v: (setattr(ax, "size", v), self.refresh()))
        thick.valueChanged.connect(lambda v: (setattr(ax, "thickness", v), self.refresh()))
        labels.toggled.connect(lambda v: (setattr(ax, "labels", v), update_rows(), self.refresh()))
        same.toggled.connect(set_shared)
        color.changed.connect(lambda col: (setattr(ax, "color", col), self.refresh()))
        update_rows()
        self.forms["Scene"].addWidget(c)

    def _set_axes_move(self, on: bool):
        self._axes_move = on
        self._axes_drag = None
        if on:
            self.statusBar().showMessage("Drag the axes marker to place it. Switch 'Move with the mouse' off when done")

    def _axes_event(self, e) -> bool:
        """While moving is on, a drag that starts on the marker moves it and is not passed on: it cannot rotate
        the crystal or select an atom. Anything that starts elsewhere is left alone."""
        if not (self._axes_move and self.st is not None and self.st.show_axes):
            return False
        widget = self.plotter.interactor
        w, h = widget.width(), widget.height()
        kind = e.type()
        if kind == QtCore.QEvent.MouseButtonPress and e.button() == Qt.LeftButton:
            x0, y0, x1, y1 = render_.axes_viewport((w, h), self.st.axes_style)
            fx, fy = e.position().x() / w, 1 - e.position().y() / h
            if x0 <= fx <= x1 and y0 <= fy <= y1:
                self._axes_drag = (fx - self.st.axes_style.x, fy - self.st.axes_style.y)
                return True
        elif self._axes_drag is not None and kind == QtCore.QEvent.MouseMove:
            ax = self.st.axes_style
            ax.x = min(max(e.position().x() / w - self._axes_drag[0], -0.5), 1.5)
            ax.y = min(max(1 - e.position().y() / h - self._axes_drag[1], -0.5), 1.5)
            self._axes_moved(ax.x, ax.y)
            self.refresh()
            return True
        elif self._axes_drag is not None and kind == QtCore.QEvent.MouseButtonRelease:
            self._axes_drag = None
            return True
        return False

    def _legend_card(self, st: Settings):
        """The legend: each element's ball and symbol, placed in the view apart from the crystal."""
        lg = st.legend_style
        c = self._card("Legend")
        show = Switch("Show legend")
        show.setToolTip("Each element in the picture: a ball of its colour and its symbol.\n"
                        "It stays in its place on the screen and does not turn with the crystal.\n"
                        "Hidden elements are left out.")
        self._bind("legend", show)
        c.body.addWidget(show, 0, 0, 1, 4)
        layout = QtWidgets.QComboBox()
        layout.addItems(["Vertical", "Horizontal"])
        layout.setCurrentIndex(1 if lg.horizontal else 0)
        layout.setToolTip("Vertical: the elements in a column, one under the other.\n"
                          "Horizontal: the elements side by side in a row.")
        c.body.addWidget(QtWidgets.QLabel("Layout"), 1, 0, 1, 2)
        c.body.addWidget(layout, 1, 2, 1, 2, Qt.AlignRight)

        x = spin(lg.x * 100, -50, 150, 1, 0, " %")
        y = spin(lg.y * 100, -50, 150, 1, 0, " %")
        x.setToolTip("Where the legend's top left corner is: from the left edge of the view.\n"
                     "Beyond 0-100 % it goes off the view; bring it back here.")
        y.setToolTip("Where the legend's top left corner is: from the bottom edge of the view.\n"
                     "Beyond 0-100 % it goes off the view; bring it back here.")
        c.body.addWidget(QtWidgets.QLabel("Position X"), 2, 0, 1, 2)
        c.body.addWidget(x, 2, 2, 1, 2, Qt.AlignRight)
        c.body.addWidget(QtWidgets.QLabel("Position Y"), 3, 0, 1, 2)
        c.body.addWidget(y, 3, 2, 1, 2, Qt.AlignRight)
        move = QtWidgets.QToolButton(text="Move with the mouse", checkable=True)
        move.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        move.setToolTip("While on, drag the legend to place it. Only a drag that starts on the legend moves it;\n"
                        "everywhere else the mouse still rotates and selects as usual.\n"
                        "Switch it off when you are done, so a click on the legend cannot move it by mistake.")
        reset = QtWidgets.QToolButton(text="Reset position")
        reset.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        reset.setToolTip("Send the legend back to its starting place, at the upper right.")
        both = QtWidgets.QHBoxLayout()
        both.setSpacing(6)
        both.addWidget(move)
        both.addWidget(reset)
        c.body.addLayout(both, 4, 0, 1, 4)
        ball = spin(lg.ball_size, 6, 200, 2, 0, " px")
        ball.setToolTip("Diameter of the balls in screen pixels, the same in any window and on any screen.")
        c.body.addWidget(QtWidgets.QLabel("Ball size"), 5, 0, 1, 2)
        c.body.addWidget(ball, 5, 2, 1, 2, Qt.AlignRight)

        font = QtWidgets.QToolButton()
        font.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        font.setToolTip("Font, bold, italic and size of the element symbols.")

        def font_text():
            style = ", ".join(n for n, on in (("bold", lg.bold), ("italic", lg.italic)) if on)
            font.setText(f"Label font: {lg.font_family}{', ' + style if style else ''}, {lg.label_size:g} px")

        def pick_font(family, bold, italic, size):
            lg.font_family, lg.bold, lg.italic, lg.label_size = family, bold, italic, size
            font_text()
            self.refresh()

        def open_font():
            pop = FontPopup(lg.font_family, lg.bold, lg.italic, lg.label_size, self)
            pop.changed.connect(pick_font)
            pop.adjustSize()
            pop.move(font.mapToGlobal(QtCore.QPoint(0, font.height() + 4)))
            pop.show()

        font_text()
        font.clicked.connect(open_font)
        c.body.addWidget(font, 6, 0, 1, 4)
        gap = spin(lg.label_gap, -20, 80, 1, 0, " px")
        gap.setToolTip("How far each symbol sits from its ball, in screen pixels.")
        c.body.addWidget(QtWidgets.QLabel("Label distance"), 7, 0, 1, 2)
        c.body.addWidget(gap, 7, 2, 1, 2, Qt.AlignRight)
        spacing = spin(lg.spacing, -20, 100, 1, 0, " px")
        spacing.setToolTip("Space between two elements, in screen pixels.")
        c.body.addWidget(QtWidgets.QLabel("Spacing"), 8, 0, 1, 2)
        c.body.addWidget(spacing, 8, 2, 1, 2, Qt.AlignRight)
        color_label = QtWidgets.QLabel("Text colour")
        color = ColorSwatch(lg.text_color or getattr(self.plotter, "_legend_text", None) or "#000000")
        color.setToolTip("Colour of the element symbols. Click to choose one of your own.")
        c.body.addWidget(color_label, 9, 0, 1, 2)
        c.body.addWidget(color, 9, 2, 1, 2, Qt.AlignRight)
        auto = Switch("Text colour from the style")
        auto.setToolTip("On: the symbols take the view style's text colour (dark in Plain-shaded and\n"
                        "Pencil-hatched, light in Shaded). If another background makes it hard to read, black or white.\n"
                        "Off: the colour you chose above. Choosing a colour switches this off.")
        auto.setChecked(lg.text_color is None)
        c.body.addWidget(auto, 10, 0, 1, 4)

        def update_rows():
            for w in (layout, x, y, move, reset, ball, font, gap, spacing, auto, color, color_label):
                w.setEnabled(st.show_legend)
            if not st.show_legend:
                move.setChecked(False)

        def set_auto(on):
            lg.text_color = None if on else color.color
            update_rows()
            self.refresh()

        def pick_color(col):
            """A colour of your own: the style's colour is no longer used."""
            lg.text_color = col
            auto.blockSignals(True)
            auto.setChecked(False)
            auto.blockSignals(False)
            self.refresh()

        def shown(col):
            """After a redraw: while the style's colour is used, the swatch shows it."""
            if lg.text_color is None and col:
                color.set_color(col)

        def moved(nx, ny):
            """The legend was dragged: follow it in the boxes without feeding back."""
            for w, v in ((x, nx), (y, ny)):
                w.blockSignals(True)
                w.setValue(v * 100)
                w.blockSignals(False)

        def go_home():
            lg.x, lg.y = LEGEND_HOME
            moved(lg.x, lg.y)
            self.refresh()

        self._legend_moved = moved
        show.toggled.connect(lambda v: update_rows())     # _view_toggle has set st.show_legend and redrawn
        layout.currentIndexChanged.connect(lambda i: (setattr(lg, "horizontal", i == 1), self.refresh()))
        x.valueChanged.connect(lambda v: (setattr(lg, "x", v / 100), self.refresh()))
        y.valueChanged.connect(lambda v: (setattr(lg, "y", v / 100), self.refresh()))
        move.toggled.connect(self._set_legend_move)
        reset.clicked.connect(go_home)
        ball.valueChanged.connect(lambda v: (setattr(lg, "ball_size", v), self.refresh()))
        gap.valueChanged.connect(lambda v: (setattr(lg, "label_gap", v), self.refresh()))
        spacing.valueChanged.connect(lambda v: (setattr(lg, "spacing", v), self.refresh()))
        auto.toggled.connect(set_auto)
        color.changed.connect(pick_color)
        self._legend_text_shown = shown
        update_rows()
        self.forms["Scene"].addWidget(c)

    def _set_legend_move(self, on: bool):
        self._legend_move = on
        self._legend_drag = None
        if on:
            self.statusBar().showMessage("Drag the legend to place it. Switch 'Move with the mouse' off when done")

    def _legend_event(self, e) -> bool:
        """While moving is on, a drag that starts on the legend moves it and is not passed on, as for the axes."""
        if not (self._legend_move and self.st is not None and self.st.show_legend and self.scene is not None):
            return False
        widget = self.plotter.interactor
        w, h = widget.width(), widget.height()
        kind = e.type()
        lg = self.st.legend_style
        if kind == QtCore.QEvent.MouseButtonPress and e.button() == Qt.LeftButton:
            names = [el for el, _ in legend_entries(self.scene, self.st)]
            x0, y0, x1, y1 = render_.legend_box((w, h), lg, names)
            fx, fy = e.position().x() / w, 1 - e.position().y() / h
            if x0 <= fx <= x1 and y0 <= fy <= y1:
                self._legend_drag = (fx - lg.x, fy - lg.y)
                return True
        elif self._legend_drag is not None and kind == QtCore.QEvent.MouseMove:
            lg.x = min(max(e.position().x() / w - self._legend_drag[0], -0.5), 1.5)
            lg.y = min(max(1 - e.position().y() / h - self._legend_drag[1], -0.5), 1.5)
            self._legend_moved(lg.x, lg.y)
            self.refresh()
            return True
        elif self._legend_drag is not None and kind == QtCore.QEvent.MouseButtonRelease:
            self._legend_drag = None
            return True
        return False
