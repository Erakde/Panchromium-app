# SPDX-License-Identifier: MIT
"""The Blender tab: rendering in Blender, its settings, Blender lighting and the studio sweep.

Part of the main window: MainWindow inherits these methods, so `self` is the window."""
from __future__ import annotations

import re
import sys
from dataclasses import asdict, replace
from pathlib import Path

from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from ..view.styles import STYLES
from ..export.blender import BlenderLook, FogLook, camera_of, export_bpy_script
from ..export.headless import DEVICES, ENGINES, FINAL, QUICK, RenderSettings, find_blender, preset_values
from .blender_render import BlenderJob, RenderViewer
from .widgets import ColorSwatch, Switch, muted
from .common import SWEEP_COLORS


class RenderTab:
    def _set_shadows(self, on: bool):
        self._shadows = on
        self._prefs.setValue("view/blender_shadows", on)

    def _set_match_view(self, on: bool):
        self._match_view = on
        self._prefs.setValue("view/blender_match_view", on)

    def _render_card(self):
        """The Blender tab: what to render with and the Render button on top, then the picture's output
        settings, how Blender lights the scene, and the studio sweep."""
        c = self._card("Render in Blender")
        self._blender_label = muted("")
        c.body.addWidget(self._blender_label, 0, 0)
        choose = QtWidgets.QToolButton(text="Choose…")
        choose.setToolTip("Point at Blender's program file if it isn't found, or to use another version.")
        choose.clicked.connect(self._choose_blender)
        c.body.addWidget(choose, 0, 1, Qt.AlignRight)
        self._blender_found_row = (self._blender_label, choose)

        # without Blender the tab says so and how to fix it, instead of a wall of settings nothing can use
        missing = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(missing)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        head = QtWidgets.QLabel("<b>Blender wasn't found</b>")
        lay.addWidget(head)
        why = muted("Panchromium renders its finest pictures with Blender, a free 3D program. Install it from "
                    "<a href='https://www.blender.org/download/'>blender.org</a> and it is found by itself, "
                    "or, if it is already installed somewhere else, choose its program file "
                    f"({'blender.exe' if sys.platform == 'win32' else 'blender'}).")
        why.setTextFormat(Qt.RichText)
        why.setOpenExternalLinks(True)
        lay.addWidget(why)
        lay.addWidget(muted("Everything else works without it: the view, File ▸ Save image, and "
                            "File ▸ Export ▸ Blender script to render on another computer."))
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(6)
        find = QtWidgets.QToolButton(text="Choose Blender…")
        find.setObjectName("primary")
        find.setToolTip("Point at Blender's program file.")
        find.clicked.connect(self._choose_blender)
        buttons.addWidget(find)
        anyway = QtWidgets.QToolButton(text="Show the settings anyway", checkable=True)
        anyway.setToolTip("The render settings also go into File ▸ Export ▸ Blender script, which you can run "
                          "in Blender elsewhere.")
        anyway.setChecked(self._prefs.value("render/settings_without_blender", False, type=bool))
        anyway.toggled.connect(lambda on: (self._prefs.setValue("render/settings_without_blender", on),
                                           self._update_render_state()))
        buttons.addWidget(anyway)
        buttons.addStretch(1)
        lay.addLayout(buttons)
        c.body.addWidget(missing, 1, 0, 1, 2)
        self._blender_missing = missing
        self._blender_anyway = anyway
        controls = QtWidgets.QWidget()       # what needs Blender: the engine, Render and Stop, the folder
        grid = QtWidgets.QGridLayout(controls)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        c.body.addWidget(controls, 2, 0, 1, 2)

        def choice(card, row: int, label: str, options: dict, current: str, tip: str, key: str):
            """A row of buttons to pick one of `options`; `card` is a card or a grid layout."""
            body = card if isinstance(card, QtWidgets.QGridLayout) else card.body
            box = QtWidgets.QHBoxLayout()
            box.setSpacing(6)
            group = QtWidgets.QButtonGroup(card)
            buttons = {}
            for value, text in options.items():
                b = QtWidgets.QToolButton(text=text, checkable=True)
                b.setChecked(value == current)
                b.setToolTip(tip)
                group.addButton(b)
                b.toggled.connect(lambda on, v=value: on and (self._set_render(**{key: v}), sync()))
                box.addWidget(b)
                buttons[value] = b
            lab = QtWidgets.QLabel(label)
            body.addWidget(lab, row, 0)
            body.addLayout(box, row, 1, Qt.AlignRight)
            return lab, buttons

        rs = self._render
        _, engine_btns = choice(grid, 0, "Engine", ENGINES, rs.engine,
                                "Eevee is fast; Cycles is path-traced, slower and more realistic.\n"
                                "The Render button and the exported Blender script both use this engine.",
                                "engine")
        go = QtWidgets.QHBoxLayout()
        go.setSpacing(6)
        render = QtWidgets.QToolButton()
        render.setObjectName("primary")
        render.setToolTip("Export the script and render it in Blender with the engine above, in the background,\n"
                          "then show the picture. The window stays usable meanwhile.")
        render.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        render.clicked.connect(lambda: self.render_in_blender())
        go.addWidget(render)
        self._render_buttons = [render]
        self._stop_btn = QtWidgets.QToolButton(text="Stop")
        self._stop_btn.setToolTip("Stop the render.")
        self._stop_btn.clicked.connect(lambda: self._job and self._job.stop())
        go.addWidget(self._stop_btn)
        grid.addLayout(go, 1, 0, 1, 2)
        self._render_status = muted("")
        self._render_status.hide()           # shown once a render has something to say
        grid.addWidget(self._render_status, 2, 0, 1, 2)
        self._folder_label = muted("")
        grid.addWidget(self._folder_label, 3, 0)
        folder = QtWidgets.QToolButton(text="Folder…")
        folder.setToolTip("Where rendered pictures are saved, as <structure>_eevee.png or <structure>_cycles.png.")
        folder.clicked.connect(self._choose_render_folder)
        grid.addWidget(folder, 3, 1, Qt.AlignRight)
        self.forms["Blender"].addWidget(c)

        out = self._card("Output")
        presets = QtWidgets.QHBoxLayout()
        presets.setSpacing(6)
        for label, preset, tip in (
                ("Quick test", QUICK, "Small and fast: 640 px, Eevee 16 samples, Cycles 32 with denoising."),
                ("Final quality", FINAL, "For real images: 1920 px, Eevee 64 samples, Cycles 256 with denoising.")):
            b = QtWidgets.QToolButton(text=label)
            b.setToolTip(tip + "\nThe engine, device, background and folder stay as they are.")
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            b.clicked.connect(lambda _=False, p=preset: (self._set_render(**asdict(preset_values(p, self._render))),
                                                         sync()))
            presets.addWidget(b)
        out.body.addLayout(presets, 0, 0, 1, 2)

        def ispin(row: int, label: str, v: int, lo: int, hi: int, step: int, suffix: str, tip: str, key: str):
            lab = QtWidgets.QLabel(label)
            w = QtWidgets.QSpinBox()
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setValue(v)
            w.setSuffix(suffix)
            w.setFixedWidth(84)
            w.setKeyboardTracking(False)
            w.setToolTip(tip)
            w.valueChanged.connect(lambda x: self._set_render(**{key: x}))
            out.body.addWidget(lab, row, 0)
            out.body.addWidget(w, row, 1, Qt.AlignRight)
            return lab, w

        _, size = ispin(1, "Image size, long side", rs.long_side, 16, 8192, 160, " px",
                        "The longer side of the picture. The other side follows this view's shape.", "long_side")
        ee_label, ee = ispin(2, "Eevee samples", rs.eevee_samples, 1, 4096, 8, "",
                             "More samples smooth edges, soft shadows and glass. 16 is enough for a test.",
                             "eevee_samples")
        cy_label, cy = ispin(3, "Cycles samples", rs.cycles_samples, 1, 16384, 16, "",
                             "More samples give less noise. With denoising, 32 is enough for a test.",
                             "cycles_samples")
        denoise = Switch("Denoising (Cycles)")
        denoise.setToolTip("Clean the remaining noise after rendering, so few samples still look smooth.")
        denoise.toggled.connect(lambda v: self._set_render(denoise=v))
        out.body.addWidget(denoise, 4, 0, 1, 2)
        dev_label, dev_btns = choice(out, 5, "Cycles device", {d: d for d in DEVICES}, rs.device,
                                     "GPU is much faster when Blender can use your graphics card.\n"
                                     "Without a usable GPU, Cycles renders on the CPU.", "device")
        transparent = Switch("Transparent background")
        transparent.setToolTip("Leave the background out: a PNG with transparency, to place on any page or slide.")
        transparent.toggled.connect(lambda v: self._set_render(transparent=v))
        out.body.addWidget(transparent, 6, 0, 1, 2)
        out.body.addWidget(muted("These settings, and those below, go into the exported script too, so running it "
                                 "by hand in Blender (F12) gives the same picture."), 7, 0, 1, 2)
        self.forms["Blender"].addWidget(out)

        lit = self._card("Blender lighting")
        lit.body.addWidget(muted("Only the render: this view keeps its own lights."), 0, 0, 1, 2)
        dim = self._slider_row(
            "Lights", 0, 100, round(rs.light_level * 100),
            "Dims the view's lights and ambient in the render, while this view keeps them as they are.\n"
            "Lamp atoms, glow and the background stay as bright, so lamps light up a darker scene.\n"
            "100 %: the render is lit like the view.",
            lambda v: self._set_render(light_level=v / 100))
        lit.body.addWidget(dim, 1, 0, 1, 2)
        shadows = Switch("Shadows")
        shadows.setToolTip("The view draws no cast shadows. On: the lights in Blender cast soft ones.\n"
                           "Off: the render shades like the view.")
        shadows.setChecked(self._shadows)
        shadows.setEnabled(not self._match_view)
        shadows.toggled.connect(self._set_shadows)
        lit.body.addWidget(shadows, 2, 0, 1, 2)
        match = Switch("Blender like this view")
        match.setToolTip("Off: Blender's full render. Light bounces between atoms, gaps and crevices get darker "
                         "and highlights look a little different.\n"
                         "On: closer to this view. The ambient lights every surface evenly, light doesn't bounce "
                         "and nothing casts shadows.\nMetals still reflect, and glass still lets light through.")
        match.setChecked(self._match_view)
        match.toggled.connect(lambda on: (self._set_match_view(on), shadows.setEnabled(not on)))
        lit.body.addWidget(match, 3, 0, 1, 2)
        bloom = Switch("Halo around lamps")
        bloom.setToolTip("A soft glow spilling past the edge of lamp atoms, as a camera sees a bright bulb.\n"
                         "Only when some atoms are lamps (Lamp on the Materials card).")
        bloom.setChecked(rs.bloom)
        bloom.toggled.connect(lambda v: self._set_render(bloom=v))
        lit.body.addWidget(bloom, 4, 0, 1, 2)
        self.forms["Blender"].addWidget(lit)
        self._blender_controls = (controls, out, lit)

        def sync():
            """Show the current settings; rows for the other engine grey out."""
            r = self._render
            for w, v in ((size, r.long_side), (ee, r.eevee_samples), (cy, r.cycles_samples)):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
            for w, v in ((denoise, r.denoise), (transparent, r.transparent)):
                w.blockSignals(True)
                w.setChecked(v)
                w.blockSignals(False)
            for btns, v in ((engine_btns, r.engine), (dev_btns, r.device)):
                for k, b in btns.items():
                    b.blockSignals(True)
                    b.setChecked(k == v)
                    b.blockSignals(False)
            cycles = r.engine == "cycles"
            for w in (ee_label, ee):
                w.setEnabled(not cycles)
            for w in (cy_label, cy, denoise, dev_label, *dev_btns.values()):
                w.setEnabled(cycles)
            render.setText(f"Render with {ENGINES[r.engine]}")

        self._render_sync = sync
        sync()
        self._sweep_card()
        self._update_render_state()

    def _sweep_card(self):
        """A studio sweep for the Blender render: a floor under the crystal that curves up into a back wall.
        On the Blender tab, since only Blender shows it; the Style tab is for what the view itself draws."""
        c = self._card("Studio sweep")
        rs = self._render
        sw = Switch("Stand the crystal on a studio sweep")
        sw.setToolTip("Blender only: a floor under the crystal that curves up into a back wall, as in a photo\n"
                      "studio. The crystal casts soft shadows on it, and glowing or glass parts light it.")
        sw.toggled.connect(self._set_sweep_on)
        self._sweep_w.setdefault("on", []).append(sw)
        c.body.addWidget(sw, 0, 0, 1, 2)
        params = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(params)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        row = QtWidgets.QHBoxLayout()
        name = QtWidgets.QLabel("Colour")
        name.setMinimumWidth(64)
        row.addWidget(name)
        row.addStretch(1)
        swatch = ColorSwatch(rs.sweep_color, SWEEP_COLORS, RenderSettings().sweep_color)
        swatch.setToolTip("The sweep's colour. A pale warm grey reads like studio paper.\n"
                          "The picker has suggested studio colours, your favourites and Reset.")
        swatch.changed.connect(lambda col: self._set_render(sweep_color=col))
        self._sweep_w["swatch"] = swatch
        row.addWidget(swatch)
        box.addLayout(row)
        link = Switch("Same colour as the background")
        link.setToolTip("The sweep takes the background's colour (Style tab ▸ Background) and follows it when it\n"
                        "changes. Off: the colour above, of its own.")
        link.toggled.connect(self._set_sweep_link)
        self._sweep_w.setdefault("link", []).append(link)
        box.addWidget(link)
        box.addWidget(self._slider_row(
            "Matte", 0, 100, round(rs.sweep_roughness * 100),
            "How dull the sweep is: 100 % like paper, lower values shine and mirror the crystal faintly.",
            lambda v: self._set_render(sweep_roughness=v / 100)))
        box.addWidget(self._slider_row(
            "Look down", 0, 60, round(rs.sweep_angle),
            "How steeply the camera looks down on the floor, in degrees. The crystal stays as in the view;\n"
            "the sweep is turned under it. 0: the floor is seen edge-on. In Orthographic at least 2° is used,\n"
            "since a floor seen edge-on can't fill a parallel view.",
            lambda v: self._set_render(sweep_angle=float(v)), unit="°"))
        box.addWidget(self._slider_row(
            "Wall gap", 0, 300, round(rs.sweep_gap * 100),
            "Room between the back of the crystal and the wall, in % of the crystal's size.\n"
            "Close: the shadows climb the wall. Far: the wall is a soft, even backdrop.",
            lambda v: self._set_render(sweep_gap=v / 100)))
        note = muted("Shadows on the floor need Shadows on and Blender like this view off (Blender lighting). "
                     "With a transparent background, Cycles keeps only the shadows; Eevee draws the whole sweep.")
        note.setWordWrap(True)
        box.addWidget(note)
        self._sweep_w["params"] = params
        c.body.addWidget(params, 1, 0, 1, 2)
        self.forms["Blender"].addWidget(c)
        self._sync_sweep_to_bg()
        self._show_sweep()
        self._blender_controls += (c,)

    def _set_sweep_on(self, on: bool):
        self._set_render(sweep=on)
        self._show_sweep()

    def _sweep_linked(self) -> bool:
        return self._prefs.value("render/sweep_follows_background", False, type=bool)

    def _set_sweep_link(self, on: bool):
        self._prefs.setValue("render/sweep_follows_background", on)
        self._sync_sweep_to_bg()
        self._show_sweep()

    def _sync_sweep_to_bg(self):
        """With the sweep linked to the background, give it the background's colour (the middle of its gradient)."""
        if not self._sweep_linked():
            return
        lo, hi = self._bg_colors() or STYLES[self._style].background
        color = "#" + "".join(f"{(int(lo[i:i + 2], 16) + int(hi[i:i + 2], 16)) // 2:02x}" for i in (1, 3, 5))
        if color != self._render.sweep_color:
            self._set_render(sweep_color=color)
            self._show_sweep()

    def _show_sweep(self):
        """Show the sweep's state on both places that switch it: the Studio sweep card and the Background card."""
        w, rs, linked = self._sweep_w, self._render, self._sweep_linked()
        for sw, value in ((s, rs.sweep) for s in w.get("on", ())):
            sw.blockSignals(True)
            sw.setChecked(value)
            sw.blockSignals(False)
        for sw in w.get("link", ()):
            sw.blockSignals(True)
            sw.setChecked(linked)
            sw.blockSignals(False)
            sw.setEnabled(rs.sweep)
        if "params" in w:
            w["params"].setEnabled(rs.sweep)
        if "swatch" in w:
            w["swatch"].set_color(rs.sweep_color)
            w["swatch"].setEnabled(not linked)

    def _set_render(self, **changes):
        self._render = replace(self._render, **changes).clamped()
        self._prefs.setValue("render/settings", replace(self._render, output="").to_json())

    def _blender_path(self) -> Path | None:
        return find_blender(self._prefs.value("render/blender", "") or None)

    def _choose_blender(self) -> Path | None:
        filt = "Blender (blender.exe)" if sys.platform == "win32" else "Blender (blender Blender)"
        start = str(self._blender_path() or "")
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Blender's program file", start, filt)
        if p:
            self._prefs.setValue("render/blender", p)
            self._update_render_state()
        return self._blender_path()

    def _choose_render_folder(self):
        p = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for rendered pictures", self._render_folder)
        if p:
            self._render_folder = p
            self._prefs.setValue("render/folder", p)
            self._update_render_state()

    def _update_render_state(self):
        """Blender's location, the folder, and which render buttons work right now."""
        if self._render_status is None:
            return
        exe = self._blender_path()
        chosen = self._prefs.value("render/blender", "")
        if exe is not None:
            how = "chosen by you" if chosen and Path(chosen) == exe else "found automatically"
            self._blender_label.setText(f"Blender: {exe} ({how})")
        self._blender_label.setToolTip(str(exe or ""))
        for w in self._blender_found_row:
            w.setVisible(exe is not None)
        self._blender_missing.setVisible(exe is None)
        shown = exe is not None or self._blender_anyway.isChecked()
        for w in self._blender_controls:
            w.setVisible(shown)
        self._folder_label.setText(f"Pictures go to {self._render_folder}")
        # a job is busy from before Blender starts until it reports back (asking the process whether it
        # runs said no right before job.start(), so Stop stayed greyed out for the whole render)
        busy = self._job is not None
        for b in self._render_buttons:
            b.setEnabled(not busy)
        self._stop_btn.setEnabled(busy)

    def _blender_look(self, long_side: int) -> BlenderLook:
        style = self._view_style()
        look = BlenderLook.from_style(style, self._lighting, self._bg_colors() or style.background,
                                      camera_of(self.plotter, long_side), self._shadows, self._material,
                                      self._match_view,
                                      (style.outline if style.shader == "pencil" and style.outline
                                       else self._line_color()))
        if self._fog.on and self.scene is not None:
            start, end, amount = self._fog.span()      # measured from the view's camera, which Blender takes
            look = replace(look, fog=FogLook(start, end, amount, self._fog_colors(), self._fog_own))
        return look

    def _render_file(self, engine: str) -> Path:
        name = re.sub(r"[^\w.-]+", "_", self.structure.name).strip("_") or "structure"
        return Path(self._render_folder) / f"{name}_{engine}.png"

    def render_in_blender(self, engine: str | None = None):
        """Export the script and let Blender render it in the background; the picture opens when done.
        With an engine (the menus' Render with …), it also becomes the engine of the Blender tab and the script."""
        if not self._need_scene():
            return
        if self._job is not None:
            self.statusBar().showMessage("A render is still running")
            return
        if engine is not None and engine != self._render.engine:
            self._set_render(engine=engine)
            if self._render_sync is not None:
                self._render_sync()
        engine = self._render.engine
        exe = self._blender_path()
        if exe is None:
            ask = QtWidgets.QMessageBox.question(
                self, "Blender not found", "Blender wasn't found in the usual places.\n"
                "Choose its program file (blender.exe)?")
            if ask != QtWidgets.QMessageBox.Yes or (exe := self._choose_blender()) is None:
                return
        rs = self._render
        sc, st, look = self.scene, self.st, self._blender_look(rs.long_side)
        job = BlenderJob(self, exe, engine, self._render_file(engine),
                         lambda p, out: export_bpy_script(sc, st, p, look, replace(rs, output=str(out))))
        job.status.connect(self._render_progress)
        job.finished.connect(self._render_done)
        self._job = job
        self._update_render_state()
        try:
            job.start()
        except Exception as e:  # noqa: BLE001
            self._job = None
            job.deleteLater()
            self._update_render_state()
            QtWidgets.QMessageBox.critical(self, "Could not render", f"{type(e).__name__}: {e}")

    def _render_progress(self, text: str):
        self.statusBar().showMessage(text)
        if self._render_status is not None:
            self._render_status.setText(text)
            self._render_status.setVisible(bool(text))

    def _render_done(self, ok: bool, png: str, message: str):
        job, self._job = self._job, None
        if job is not None:
            job.deleteLater()
        self._update_render_state()
        summary = f"Rendered {png} ({message})" if ok else message.split("\n", 1)[0]
        self._render_progress(summary)
        if ok:
            if self._viewer is None:
                self._viewer = RenderViewer(self)
            self._viewer.show_render(png, message)
        elif message != "Render stopped":
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "Render failed", summary,
                                        parent=self)
            if "\n" in message:
                box.setDetailedText(message.split("\n", 1)[1].strip())
            box.exec()
