# SPDX-License-Identifier: MIT
"""The Style tab: how it is drawn. Style, background, ambient occlusion, contours, lighting and fog
(the Materials card is in look_materials.py).

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

from dataclasses import replace

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..view import render as render_
from ..view.styles import (CONTOUR_MODES, LIGHTING_PRESET_TIPS, LIGHTING_PRESETS, MAX_LIGHTS, MAX_OUTLINE,
                           STYLE_RENAMES, STYLES, Light, Lighting, ViewStyle, lightings_to_json, plate_text)
from .widgets import ColorSwatch, Switch, blender_tag, muted, spin
from .common import BACKGROUNDS, BG_COLORS, CUSTOM_BG, DEFAULT_BG_COLOR


class LookTab:
    def _set_background(self, name: str):
        self._bg = name
        self.bg_actions[name].setChecked(True)
        self._apply_look()
        if self.st:
            self.refresh()
        self._sync_sweep_to_bg()

    def _bg_colors(self) -> tuple[str, str] | None:
        """The background chosen over the style's own, as (bottom, top); None: the style's own."""
        if self._bg == CUSTOM_BG:
            return self._bg_color, self._bg_color
        return BACKGROUNDS[self._bg]

    def _set_bg_color(self, color: str):
        """A colour of the user's own: it is kept for later sessions and becomes the background."""
        self._bg_color = color
        self._prefs.setValue("view/background_color", color)
        swatch = self._sweep_w.get("bg_swatch")
        if swatch is not None:
            swatch.set_color(color)
        self._set_background(CUSTOM_BG)

    def _choose_bg_color(self):
        """Background ▸ Choose colour…: the system colour dialog, then that colour as the background."""
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self._bg_color), self, "Background colour")
        if c.isValid():
            self._set_bg_color(c.name())

    def _set_style(self, name: str):
        self._style = name
        self._prefs.setValue("view/style", name)
        self.style_actions[name].setChecked(True)
        if self.style_blurb is not None:
            self.style_blurb.setText(STYLES[name].blurb)
        if self.density_row is not None:
            self.density_row.setVisible(STYLES[name].shader == "pencil")
        if self.outline_row is not None:
            self.outline_row.setVisible(bool(STYLES[name].outline))
            self._show_outline_width()
        if self._occlusion_switch is not None:
            self._occlusion_switch.blockSignals(True)
            self._occlusion_switch.setChecked(self._occlusion())
            self._occlusion_switch.blockSignals(False)
        self._lighting = self._saved_lighting(name)
        self._material = self._load_material(name)
        self._fill_light_rows()
        self._fill_material_rows()      # each style keeps its own material for all atoms
        self._apply_look()
        if self.st:
            self.refresh()
        self._sync_sweep_to_bg()        # the style's own background may differ from the last one

    def _fog_colors(self) -> tuple[str, str]:
        """What the fog fades into: the background's bottom and top, or the fog's own colour."""
        if self._fog_own:
            return self._fog_color, self._fog_color
        return self._bg_colors() or STYLES[self._style].background

    def _set_fog_color(self, own: bool | None = None, color: str | None = None):
        """The fog's own colour on or off, or a new own colour. Only uniforms change: no redraw."""
        if own is not None:
            self._fog_own = own
            self._prefs.setValue("view/fog_own", own)
        if color is not None:
            self._fog_color = color
            self._prefs.setValue("view/fog_color", color)
        self._fog.colors = self._fog_colors()
        self._fog.update()
        self.plotter.render()

    def _line_color(self) -> str:
        """The cell's and polyhedron edges' colour: the style's own, or on another background light lines on a
        dark one and dark lines on a light one."""
        override = self._bg_colors()
        if override is None:
            return STYLES[self._style].line_color
        return "#cbd5e1" if replace(STYLES[self._style], background=override).dark else "#1f2937"

    def _occlusion(self, style: str | None = None) -> bool:
        """Whether ambient occlusion is on for a style, as last set on the Style card, or the style's own."""
        style = style or self._style
        return self._prefs.value(f"view/occlusion/{style}", STYLES[style].ssao, type=bool)

    def _set_occlusion(self, on: bool):
        """Ambient occlusion on or off, kept for the style. Only the view's look changes: no redraw."""
        if on == STYLES[self._style].ssao:
            self._prefs.remove(f"view/occlusion/{self._style}")
        else:
            self._prefs.setValue(f"view/occlusion/{self._style}", on)
        self._apply_look()

    def _scale_strokes(self, scale: int):
        """Pencil strokes keep their look in a screenshot that is `scale` times the window."""
        if STYLES[self._style].shader != "pencil":
            return
        dpi = self.plotter.render_window.GetDPI() / 72
        for key, actor in self._actors.items():
            if render_.is_pencil(key):
                render_.set_pencil_scale(actor, dpi * scale)
        for actor in render_.legend_pencil_balls(self.plotter):
            render_.set_pencil_scale(actor, dpi * scale)

    def _outline_width(self, style: str | None = None) -> float:
        """The contour's thickness in Å for a style, as last set on the Style card (0: no contour)."""
        style = style or self._style
        w = self._prefs.value(f"view/outline_width/{style}", STYLES[style].outline_width, type=float)
        return min(max(w, 0.0), MAX_OUTLINE)

    def _outline_changed(self, width: float):
        """The slider or the box moved: save the value, show it in both and redraw once they stop moving."""
        width = round(min(max(width, 0.0), MAX_OUTLINE), 3)
        if abs(width - self._outline_width()) < 1e-6:
            return
        self._prefs.setValue(f"view/outline_width/{self._style}", width)
        self._show_outline_width()
        self._outline_timer.start()

    def _show_outline_width(self):
        """Put the style's contour thickness in the slider and the box, and its default in the note below."""
        if self._outline_slider is None:
            return
        width, default = self._outline_width(), STYLES[self._style].outline_width
        for w, v in ((self._outline_slider, round(width * 1000)), (self._outline_value, width)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self._outline_note.setText(f"Default for {self._style}: {default:.3f} Å. 0 draws no contour.")
        if self._mode_box is None:
            return
        mode, shade = self._contour_colour()
        self._mode_box.blockSignals(True)
        self._mode_box.setCurrentIndex(max(self._mode_box.findData(mode), 0))
        self._mode_box.blockSignals(False)
        self._shade_slider.blockSignals(True)
        self._shade_slider.setValue(round(shade * 100))
        self._shade_slider.blockSignals(False)
        self._shade_value.setText(f"{round(shade * 100)} %")
        self._shade_row.setVisible(mode != "style")
        if mode == "gray":
            self._shade_label.setText("Grey")
            self._shade_slider.setToolTip("0 %: black. 100 %: white.")
        else:
            self._shade_label.setText("Shade")
            self._shade_slider.setToolTip("0 %: black. 100 %: the atom's or bond's own colour.\n"
                                          "In between, a darker shade of it.")

    def _contour_colour(self, style: str | None = None) -> tuple[str, float]:
        """The contour's colour mode and shade for a style, as last set on the Style card."""
        style = style or self._style
        mode = self._prefs.value(f"view/outline_mode/{style}", STYLES[style].outline_mode)
        shade = self._prefs.value(f"view/outline_shade/{style}", STYLES[style].outline_shade, type=float)
        return (mode if mode in CONTOUR_MODES else "style"), min(max(shade, 0.0), 1.0)

    def _contour_colour_changed(self, mode: str | None = None, shade: float | None = None):
        """The contour colour or its shade changed on the Style card: save it per style and redraw."""
        if mode is not None:
            self._prefs.setValue(f"view/outline_mode/{self._style}", mode)
        if shade is not None:
            self._prefs.setValue(f"view/outline_shade/{self._style}", round(shade, 2))
        self._show_outline_width()
        self._outline_timer.start()

    def _view_style(self) -> ViewStyle:
        """The chosen style with the ambient occlusion, contour thickness and colour set on the Style card."""
        style = replace(STYLES[self._style], ssao=self._occlusion())
        if not style.outline:
            return style
        mode, shade = self._contour_colour()
        return replace(style, outline_width=self._outline_width(), outline_mode=mode, outline_shade=shade)

    def _set_density(self, density: float):
        """Pencil density, from a light sketch (0) to fully coloured in (1). Only uniforms change: no redraw."""
        self._density = density
        self._prefs.setValue("view/pencil_density", density)
        for key, actor in self._actors.items():
            if render_.is_pencil(key) and STYLES[self._style].shader == "pencil":
                render_.set_pencil_density(actor, density)
        for actor in render_.legend_pencil_balls(self.plotter):
            render_.set_pencil_density(actor, density)
        self.plotter.render()

    def _set_fog(self, on: bool):
        """Fog on or off. Turning it on gives the actors the fog shader, so that redraws once."""
        was = self._fog.on
        self._fog_on = on
        self._prefs.setValue("view/fog", on)
        self._fog.strength = self._fog_strength if on else 0.0
        if was != self._fog.on:
            self.refresh()

    def _set_fog_param(self, name: str, value):
        """Strength, reference, offset or length of the fog. Only uniforms change: no redraw."""
        self._prefs.setValue(f"view/fog_{name}", value)
        if name == "strength":
            self._fog_strength = value
            if not self._fog_on:
                return
        setattr(self._fog, name, value)
        self._fog.update()
        self.plotter.render()

    def _carry_over_renamed_styles(self):
        """Settings saved under a style's old name (e.g. Retro) move to its new one (Pencil-hatched)."""
        for old, new in STYLE_RENAMES.items():
            if self._prefs.value("view/style") == old:
                self._prefs.setValue("view/style", new)
            saved = self._prefs.value(f"view/lights/{old}", "")
            if saved:
                if not self._prefs.value(f"view/lights/{new}", ""):
                    self._prefs.setValue(f"view/lights/{new}", saved)
                self._prefs.remove(f"view/lights/{old}")

    def _saved_lighting(self, style: str) -> Lighting:
        """The style's lights as last changed by hand, or its own."""
        saved = self._prefs.value(f"view/lights/{style}", "")
        return (Lighting.from_json(saved) if saved else None) or STYLES[style].lighting

    def _set_lighting(self, lighting: Lighting, rows: bool = False):
        """New lights or ambient. Only lights and material values change: no redraw. `rows` rebuilds the card."""
        self._lighting = lighting
        key = f"view/lights/{self._style}"
        if lighting == STYLES[self._style].lighting:
            self._prefs.remove(key)
        else:
            self._prefs.setValue(key, lighting.to_json())
        render_.set_lights(self.plotter, lighting)
        render_.set_ambient(self._actors, lighting)
        render_.set_legend_ambient(self.plotter, lighting)
        if self._reflect_on:
            self._env_timer.start()
        if STYLES[self._style].shader == "pencil":
            for k, actor in self._actors.items():
                if render_.is_pencil(k):
                    render_.set_pencil_light(actor, lighting)
            for actor in render_.legend_pencil_balls(self.plotter):
                render_.set_pencil_light(actor, lighting)
        for actor in self._actors.values():
            if render_.is_glass(actor):
                render_.set_glass_lights(actor, lighting)
        if rows:
            self._fill_light_rows()
        elif self._light_status is not None:
            self._light_status.setText(self._lighting_status())
        self.plotter.render()

    def _edit_light(self, i: int, **changes):
        lights = list(self._lighting.lights)
        lights[i] = replace(lights[i], **changes)
        self._set_lighting(replace(self._lighting, lights=tuple(lights)))

    def _aim_light(self, i: int, across: float, height: float):
        lights = list(self._lighting.lights)
        lights[i] = lights[i].aimed(across, height)
        self._set_lighting(replace(self._lighting, lights=tuple(lights)))

    def _add_light(self):
        if len(self._lighting.lights) < MAX_LIGHTS:
            new = Light((0.0, 0.0, 1.0), 0.5).aimed(-45.0, 30.0)
            self._set_lighting(replace(self._lighting, lights=self._lighting.lights + (new,)), rows=True)

    def _remove_light(self, i: int):
        lights = self._lighting.lights
        self._set_lighting(replace(self._lighting, lights=lights[:i] + lights[i + 1:]), rows=True)

    def _lighting_status(self) -> str:
        if self._lighting == STYLES[self._style].lighting:
            return f"The {self._style} style's own lights."
        for name, preset in LIGHTING_PRESETS.items():
            if self._lighting == preset:
                return f"The {name} lights, kept for the {self._style} style."
        for name, mine in self._custom_lights.items():
            if self._lighting == mine:
                return f"Your “{name}” lights, kept for the {self._style} style."
        return f"Changed by hand, kept for the {self._style} style."

    def _save_custom_lights(self):
        """Keep the lights and ambient as they are now as a button of the user's own, for later sessions."""
        name, ok = QtWidgets.QInputDialog.getText(self, "Save lights", "Name for these lights:")
        name = name.strip()
        if not ok or not name:
            return
        if name in LIGHTING_PRESETS:
            QtWidgets.QMessageBox.information(self, "Save lights", f"“{name}” is a ready-made name; pick another.")
            return
        self._custom_lights = {**{n: li for n, li in self._custom_lights.items() if n != name}, name: self._lighting}
        self._store_custom_lights()

    def _delete_custom_lights(self, name: str):
        self._custom_lights.pop(name, None)
        self._store_custom_lights()

    def _store_custom_lights(self):
        self._prefs.setValue("view/custom_lights", lightings_to_json(self._custom_lights))
        self._fill_light_rows()

    def _confirm_delete_lights(self, name: str, anchor: QtWidgets.QWidget):
        menu = QtWidgets.QMenu(anchor)
        menu.addAction(f"Delete “{name}”", lambda: self._delete_custom_lights(name))
        menu.exec(QtGui.QCursor.pos())

    def _light_presets(self) -> QtWidgets.QWidget:
        """The ready-made light arrangements and the user's own, as buttons; each replaces the lights and ambient."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        def grid(items):
            g = QtWidgets.QGridLayout()
            g.setSpacing(6)
            for k, (name, lighting, tip, mine) in enumerate(items):
                b = QtWidgets.QToolButton(text=name)
                b.setToolTip(tip + "\nReplaces the lights and the ambient; Reset brings back the style's own.")
                b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
                b.clicked.connect(lambda _=False, li=lighting: self._set_lighting(li, rows=True))
                if mine:
                    b.setContextMenuPolicy(Qt.CustomContextMenu)
                    b.customContextMenuRequested.connect(lambda _pos, n=name, b=b: self._confirm_delete_lights(n, b))
                g.addWidget(b, k // 3, k % 3)
            lay.addLayout(g)

        grid([(n, li, LIGHTING_PRESET_TIPS[n], False) for n, li in LIGHTING_PRESETS.items()])
        if self._custom_lights:
            lay.addWidget(muted("Your lights (right-click one to delete it)"))
            grid([(n, li, "Your saved lights. Right-click to delete them.", True)
                  for n, li in self._custom_lights.items()])
        return w

    def _draw_plate(self, scale: int = 1, hints: bool = True):
        """The style's overlay text, for a style that has some (only the retired Neon style does now)."""
        for a in self._plate:
            self.plotter.remove_actor(a, render=False)
        self._plate = []
        style = STYLES[self._style]
        if not (self.scene and style.plate) or self._bg_colors() is not None:
            return    # the captions are coloured for the style's own background
        s, sc = self.structure, self.scene
        texts = plate_text(style, s.name, s.symbols, s.spacegroup, len(sc.atoms.cart), len(sc.pairs), self.st.grid)
        self._plate = render_.add_plate(self.plotter, [t for t in texts if hints or not t.hint], scale)

    def _look_tab(self):
        """How everything is drawn: style, materials, lights, background and fog. Usable with no file open."""
        form = self.forms["Style"]
        c = self._card("Style")
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        for k, act in enumerate(self.style_actions.values()):
            b = QtWidgets.QToolButton()
            b.setDefaultAction(act)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            grid.addWidget(b, k // 3, k % 3)
        c.body.addLayout(grid, 0, 0)
        self.style_blurb = muted(STYLES[self._style].blurb)
        self.style_blurb.setWordWrap(True)
        c.body.addWidget(self.style_blurb, 1, 0)
        self.density_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.density_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QtWidgets.QLabel("Pencil density"))
        slider = QtWidgets.QSlider(Qt.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(round(self._density * 100))
        slider.setToolTip("How heavily the atoms, bonds and polyhedra are coloured in:\n"
                          "left a light sketch, right solid colour.")
        value = muted(f"{slider.value()} %")
        value.setMinimumWidth(40)
        slider.valueChanged.connect(lambda v, label=value: (label.setText(f"{v} %"), self._set_density(v / 100)))
        row.addWidget(slider, 1)
        row.addWidget(value)
        self.density_row.setVisible(STYLES[self._style].shader == "pencil")
        c.body.addWidget(self.density_row, 2, 0)
        # Contour thickness: a slider for a quick change and a box to type an exact value, kept in step.
        self.outline_row = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(self.outline_row)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Contour"))
        tip = ("How thick the dark line around the atoms and bonds is, in Å, in the view and in Blender.\n"
               "0: no contour. Each style keeps its own value.")
        slider = QtWidgets.QSlider(Qt.Horizontal)
        slider.setRange(0, round(MAX_OUTLINE * 1000))
        slider.setValue(round(self._outline_width() * 1000))
        slider.setToolTip(tip)
        width_box = spin(self._outline_width(), 0.0, MAX_OUTLINE, 0.005, 3, " Å")
        width_box.setToolTip(tip + "\nType a value, or use the arrows for steps of 0.005 Å.")
        slider.valueChanged.connect(lambda v: self._outline_changed(v / 1000))
        width_box.valueChanged.connect(self._outline_changed)
        self._outline_slider, self._outline_value = slider, width_box
        row.addWidget(slider, 1)
        row.addWidget(width_box)
        box.addLayout(row)
        self._outline_note = muted("")
        box.addWidget(self._outline_note)
        # Contour colour: the style's own, a grey, or a shade of the colour of each atom and bond
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Contour colour"))
        mode_box = QtWidgets.QComboBox()
        for key, label in CONTOUR_MODES.items():
            mode_box.addItem(label, key)
        mode_box.setToolTip("Style's colour: the style's own dark line.\n"
                            "Grey: one grey for every contour, from black to white.\n"
                            "Shade of the object: each atom and bond gets a darker shade of its own colour.")
        mode_box.currentIndexChanged.connect(lambda i: self._contour_colour_changed(mode=mode_box.itemData(i)))
        row.addWidget(mode_box, 1)
        box.addLayout(row)
        self._shade_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self._shade_row)
        row.setContentsMargins(0, 0, 0, 0)
        self._shade_label = QtWidgets.QLabel("Shade")
        row.addWidget(self._shade_label)
        shade = QtWidgets.QSlider(Qt.Horizontal)
        shade.setRange(0, 100)
        shade_value = muted("")
        shade_value.setMinimumWidth(40)
        shade.valueChanged.connect(lambda v: self._contour_colour_changed(shade=v / 100))
        row.addWidget(shade, 1)
        row.addWidget(shade_value)
        box.addWidget(self._shade_row)
        self._mode_box, self._shade_slider, self._shade_value = mode_box, shade, shade_value
        self._show_outline_width()
        self.outline_row.setVisible(bool(STYLES[self._style].outline))
        c.body.addWidget(self.outline_row, 3, 0)
        sw = Switch("Ambient occlusion")
        sw.setToolTip("Darken the crevices between atoms, where little light reaches, so the shape reads better.\n"
                      "In the view only: Blender works out its own. Each style keeps its own choice.\n"
                      "It adds a pass over the whole picture every frame, so turning the crystal can lag in a\n"
                      "large window or on built-in graphics, and Save image takes longer.")
        sw.setChecked(self._occlusion())
        sw.toggled.connect(self._set_occlusion)
        self._occlusion_switch = sw
        c.body.addWidget(sw, 4, 0, 1, 2)
        c.body.addWidget(muted("Makes the view slower and can make turning laggy; switch it off while you build "
                               "if needed. It doesn't affect Blender renders."), 5, 0, 1, 2)
        form.addWidget(c)
        self._material_card()      # the cards in the order they are reached for: finish, light, behind
        self._lighting_card()
        self._background_card()
        self._fog_card()

    def _background_card(self):
        """The background in two parts: what this view (and so Blender) shows behind the crystal, then the
        studio sweep, which Blender alone puts behind it instead and can take the same colour."""
        c = self._card("Background")
        c.body.setColumnStretch(0, 1)
        head = muted("IN THIS VIEW")
        head.setToolTip("What the view shows behind the crystal. Save image and Blender use it too.")
        c.body.addWidget(head, 0, 0, 1, 2)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        for name, act in self.bg_actions.items():
            if name == CUSTOM_BG:
                continue
            b = QtWidgets.QToolButton()
            b.setDefaultAction(act)
            row.addWidget(b)
        row.addStretch(1)
        c.body.addLayout(row, 1, 0, 1, 2)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        own = QtWidgets.QToolButton()
        own.setDefaultAction(self.bg_actions[CUSTOM_BG])
        row.addWidget(own)
        swatch = ColorSwatch(self._bg_color, BG_COLORS, DEFAULT_BG_COLOR)
        swatch.setToolTip("Your own background colour: picking one makes it the background.\n"
                          "The picker has suggested colours, your favourites and Reset.")
        swatch.changed.connect(self._set_bg_color)
        self._sweep_w["bg_swatch"] = swatch
        row.addWidget(swatch)
        row.addStretch(1)
        c.body.addLayout(row, 2, 0, 1, 2)
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(6)
        title = muted("STUDIO SWEEP")
        title.setToolTip("A floor that curves up into a back wall, which Blender puts behind the crystal\n"
                         "instead of the background above. This view doesn't show it.")
        head.addWidget(title)
        head.addWidget(blender_tag())
        head.addStretch(1)
        c.body.addLayout(head, 3, 0, 1, 2)
        on = Switch("Stand the crystal on a studio sweep")
        on.setToolTip("The same switch as on the Studio sweep card (Blender tab).")
        on.toggled.connect(self._set_sweep_on)
        self._sweep_w.setdefault("on", []).append(on)
        c.body.addWidget(on, 4, 0, 1, 2)
        link = Switch("Sweep in the background's colour")
        link.setToolTip("The sweep takes the colour of the background above, and follows it when it changes,\n"
                        "so the render keeps the colour you see here. Off: the sweep keeps a colour of its own.")
        link.toggled.connect(self._set_sweep_link)
        self._sweep_w.setdefault("link", []).append(link)
        c.body.addWidget(link, 5, 0, 1, 2)
        more = QtWidgets.QToolButton(text="Sweep settings…")
        more.setToolTip("The Studio sweep card on the Blender tab: its own colour, how matte it is, the camera's\n"
                        "angle and the gap to the wall.")
        more.clicked.connect(lambda: self._show_card("Studio sweep"))
        c.body.addWidget(more, 6, 0, 1, 2, Qt.AlignLeft)
        self.forms["Style"].addWidget(c)

    def _lighting_card(self):
        c = self._card("Lighting")
        self._light_status = muted("")
        c.body.addWidget(self._light_status, 0, 0)
        reset = QtWidgets.QToolButton(text="Reset")
        reset.setToolTip("Go back to the style's own lights and ambient.")
        reset.clicked.connect(lambda: self._set_lighting(STYLES[self._style].lighting, rows=True))
        c.body.addWidget(reset, 0, 1, Qt.AlignRight)
        box = QtWidgets.QWidget()
        self._light_box = QtWidgets.QVBoxLayout(box)      # the preset buttons, the ambient and one block per light
        self._light_box.setContentsMargins(0, 0, 0, 0)
        self._light_box.setSpacing(8)
        c.body.addWidget(box, 1, 0, 1, 2)
        row = QtWidgets.QHBoxLayout()
        self._add_light_btn = QtWidgets.QToolButton(text="Add light")
        self._add_light_btn.setToolTip(f"Up to {MAX_LIGHTS} lights.")
        self._add_light_btn.clicked.connect(self._add_light)
        row.addWidget(self._add_light_btn)
        save = QtWidgets.QToolButton(text="Save as my lights…")
        save.setToolTip("Keep these lights and the ambient as a button of your own, for this and later sessions.")
        save.clicked.connect(self._save_custom_lights)
        row.addWidget(save)
        row.addStretch(1)
        c.body.addLayout(row, 2, 0, 1, 2)
        c.body.addWidget(muted("The lights turn with the camera. The Blender script gets the same lights, ambient, "
                               "background and camera as this view. Blender works out light more like a real "
                               "camera, so its render can look a little different: softer, with darker gaps "
                               "between atoms. Shadows, Blender like this view and how bright Blender's "
                               "lights are: Blender tab ▸ Blender lighting."),
                         3, 0, 1, 2)
        self.forms["Style"].addWidget(c)
        self._fill_light_rows()

    def _fill_light_rows(self):
        """One block per light: colour, strength and the direction it comes from."""
        box = self._light_box
        if box is None:
            return
        while box.count():
            it = box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self._light_status.setText(self._lighting_status())
        self._add_light_btn.setEnabled(len(self._lighting.lights) < MAX_LIGHTS)
        box.addWidget(self._light_presets())
        box.addWidget(self._slider_row(
            "Ambient", 0, 100, round(self._lighting.ambient * 100),
            "Light from every side, so nothing is fully dark.\n"
            "In Blender it is the world's light, which also gives soft contact shadows.",
            lambda v: self._set_lighting(replace(self._lighting, ambient=v / 100))))
        if not self._lighting.lights:
            box.addWidget(muted("No lights: only the ambient lights the crystal."))
        for i, li in enumerate(self._lighting.lights):
            block = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(block)
            lay.setContentsMargins(0, 4, 0, 0)
            lay.setSpacing(4)
            head = QtWidgets.QHBoxLayout()
            head.addWidget(QtWidgets.QLabel(f"Light {i + 1}"))
            head.addStretch(1)
            sw = ColorSwatch(li.color)
            sw.setToolTip("The light's colour.")
            sw.changed.connect(lambda col, i=i: self._edit_light(i, color=col))
            head.addWidget(sw)
            rm = QtWidgets.QToolButton(text="Remove")
            rm.clicked.connect(lambda _=False, i=i: self._remove_light(i))
            head.addWidget(rm)
            lay.addLayout(head)
            lay.addWidget(self._slider_row(
                "Strength", 0, 200, round(li.intensity * 100), "How bright the light is. 100 % lights a surface "
                "facing it to its full colour.", lambda v, i=i: self._edit_light(i, intensity=v / 100)))
            across, height = li.angles
            rows = {}
            rows["across"] = self._slider_row(
                "Across", -180, 180, round(across),
                "Where the light comes from, around you: 0 from the viewer, +90 from the right,\n"
                "-90 from the left, ±180 from behind the crystal.",
                lambda v, i=i, rows=rows: self._aim_light(i, v, rows["height"].slider.value()), " °")
            rows["height"] = self._slider_row(
                "Height", -90, 90, round(height),
                "How high the light is: +90 from straight above, 0 level with the view, -90 from below.",
                lambda v, i=i, rows=rows: self._aim_light(i, rows["across"].slider.value(), v), " °")
            lay.addWidget(rows["across"])
            lay.addWidget(rows["height"])
            box.addWidget(block)

    def _fog_card(self):
        fog = self._fog
        c = self._card("Fog")
        sw = Switch("Depth fog")
        sw.setToolTip("Fade the far side of the crystal into the background, so the front stands out.")
        self._bind("fog", sw)
        c.body.addWidget(sw, 0, 0)

        params = QtWidgets.QWidget()
        grid = QtWidgets.QVBoxLayout(params)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        refs = QtWidgets.QHBoxLayout()
        refs.setSpacing(6)
        name = QtWidgets.QLabel("From")
        name.setMinimumWidth(64)
        refs.addWidget(name)
        group = QtWidgets.QButtonGroup(params)
        tips = {"front": "The fog is placed from the front of the crystal.",
                "centre": "The fog is placed from the middle of the crystal.",
                "selection": "The fog is placed from the selected atoms, bonds or polyhedra,\n"
                             "so you can keep them clear and fade what lies behind them.\n"
                             "With nothing selected, the middle of the crystal is used."}
        for ref in render_.FOG_REFERENCES:
            b = QtWidgets.QToolButton(text=ref.capitalize(), checkable=True)
            b.setChecked(fog.reference == ref)
            b.setToolTip(tips[ref])
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            b.toggled.connect(lambda on, r=ref: on and self._set_fog_param("reference", r))
            group.addButton(b)
            refs.addWidget(b)
        grid.addLayout(refs)
        grid.addWidget(self._slider_row(
            "Offset", -100, 100, round(fog.offset * 100),
            "Where the fog starts, from the reference point, in % of the crystal's depth.\n"
            "Left: towards the viewer, so more is fogged. Right: further back.",
            lambda v: self._set_fog_param("offset", v / 100)))
        grid.addWidget(self._slider_row(
            "Length", 5, 200, round(fog.length * 100),
            "How far the fog takes to thicken fully, in % of the crystal's depth.\n"
            "Short: a sharp wall. Long: a gentle fade.",
            lambda v: self._set_fog_param("length", v / 100)))
        grid.addWidget(self._slider_row(
            "Strength", 5, 100, round(self._fog_strength * 100),
            "How thick the fog gets. 100 %: things past its end disappear into the background.",
            lambda v: self._set_fog_param("strength", v / 100)))
        colors = QtWidgets.QHBoxLayout()
        colors.setSpacing(6)
        name = QtWidgets.QLabel("Colour")
        name.setMinimumWidth(64)
        colors.addWidget(name)
        swatch = ColorSwatch(self._fog_color)
        swatch.setToolTip("The fog's own colour. Click to change it.")
        group = QtWidgets.QButtonGroup(params)
        for own, text, tip in ((False, "Background", "The fog fades into the background, as if the far side "
                                                     "melted into it.\nIn Blender with a studio sweep, it fades "
                                                     "into the sweep's colour."),
                               (True, "Own colour", "The fog has a colour of its own, like haze or smoke.\n"
                                                    "Pick it with the swatch.")):
            b = QtWidgets.QToolButton(text=text, checkable=True)
            b.setChecked(self._fog_own == own)
            b.setToolTip(tip)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            b.toggled.connect(lambda on, o=own: on and (self._set_fog_color(own=o), swatch.setEnabled(o)))
            group.addButton(b)
            colors.addWidget(b)
        swatch.setEnabled(self._fog_own)
        swatch.changed.connect(lambda col: self._set_fog_color(color=col))
        colors.addWidget(swatch)
        grid.addLayout(colors)
        grid.addWidget(muted("The fog goes into the Blender render too."))
        params.setEnabled(self._fog_on)
        sw.toggled.connect(params.setEnabled)            # _view_toggle has switched the fog itself
        c.body.addWidget(params, 1, 0)
        self.forms["Style"].addWidget(c)
