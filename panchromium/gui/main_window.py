# SPDX-License-Identifier: MIT
"""Main window: menus, toolbar, the tabbed side panel and the PyVista view. Heavy rebuilds run in a worker
thread.

The window is one class, MainWindow, written in parts: each tab of the side panel and a few menus
have a file of their own (tab_*.py, look_materials.py, editing.py, saving.py, my_styles.py). This file keeps
what ties them together: starting up, the menus and toolbar, the panel's cards, opening a file, and the
rebuild and redraw of the picture."""
from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from pyvistaqt import QtInteractor

from ..core.structure import Structure, load_cif
from ..export.headless import ENGINES, RenderSettings
from ..view import render as render_
from ..view.model import EditHistory, ItemSet, Scene, Settings, box_keys, build_scene, default_settings
from ..core.directions import AXES, DEFAULT_DISTANCE, MAX_DISTANCE, MIN_DISTANCE, perspective_angle
from ..view.project import SUFFIX
from ..view.styles import DEFAULT_DENSITY, DEFAULT_STYLE, STYLES, lightings_from_json
from . import theme, looks
from .blender_render import BlenderJob, RenderViewer
from .picture_area import AreaView, PictureSize
from .widgets import Card, ColorSwatch, Switch, WheelGuard, blender_tag, muted
from .common import (ICON, BACKGROUNDS, CUSTOM_BG, DEFAULT_BG_COLOR, TABS, NEED_FILE, VIEW_TOGGLES, MODEL_NAMES,
                     MODEL_TIPS, MODEL_KEYS,
                     OPEN_ON_NEW_CIF, OPEN_AT_START, MOUSE_HINT, MOUSE_HELP, TAB_TIPS)

from .tab_structure import StructureTab
from .tab_atoms import AtomsTab
from .tab_bonds import BondsTab
from .tab_polyhedra import PolyhedraTab
from .tab_display import DisplayTab
from .tab_look import LookTab
from .look_materials import MaterialsCard
from .tab_render import RenderTab
from .editing import Editing
from .saving import Saving
from .my_styles import MyStyles


class _Signals(QtCore.QObject):
    done = QtCore.Signal(int, object)
    failed = QtCore.Signal(str)


class _Worker(QtCore.QRunnable):
    def __init__(self, gen, s, st):
        super().__init__()
        self.gen, self.s, self.st, self.sig = gen, s, st, _Signals()

    def run(self):
        try:
            self.sig.done.emit(self.gen, build_scene(self.s, self.st))
        except Exception as e:  # noqa: BLE001
            self.sig.failed.emit(f"{type(e).__name__}: {e}")


class MainWindow(StructureTab, AtomsTab, BondsTab, PolyhedraTab, DisplayTab, LookTab, MaterialsCard,
                 RenderTab, Editing, Saving, MyStyles, QtWidgets.QMainWindow):
    """The window. Its methods are spread over the parts listed above, one file each; Python joins
    them into this one class, so every part can call every other through `self`."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Panchromium")
        self.setWindowIcon(QtGui.QIcon(str(ICON)))
        self.resize(1440, 880)
        self.structure: Structure | None = None
        self.st: Settings | None = None
        self.scene: Scene | None = None
        self._gen = 0
        self._reset_cam = False
        self._fit_cam = False
        self._wanted_polys: frozenset = frozenset()
        self._pack_values = None
        self._actors: dict[str, object] = {}
        self._axes_move = False             # dragging the axes marker, see _axes_event
        self._axes_drag = None
        self._axes_moved = lambda x, y: None
        self._legend_move = False           # dragging the legend, see _legend_event
        self._legend_drag = None
        self._legend_moved = lambda x, y: None
        self._legend_text_shown = lambda color: None     # the legend card's swatch follows the style's colour
        self.selection = ItemSet()
        self.history = EditHistory()
        self._press: QtCore.QPointF | None = None
        self._band_start: QtCore.QPointF | None = None   # where a Shift+drag selection box began
        self._band: QtWidgets.QRubberBand | None = None
        self._pool = QtCore.QThreadPool.globalInstance()
        self._timer = QtCore.QTimer(self, singleShot=True, interval=80)
        self._timer.timeout.connect(self._rebuild)
        self._prefs = QtCore.QSettings("Panchromium", "Panchromium")
        self._carry_over_renamed_styles()
        style = self._prefs.value("view/style", DEFAULT_STYLE)
        self._style = style if style in STYLES else DEFAULT_STYLE
        self._bg = "From style"
        bg_color = str(self._prefs.value("view/background_color", DEFAULT_BG_COLOR))
        self._bg_color = bg_color if re.fullmatch(r"#[0-9a-fA-F]{6}", bg_color) else DEFAULT_BG_COLOR
        self._sweep_w: dict = {}         # the studio sweep's widgets on the Blender tab and the Background card
        self._lighting = self._saved_lighting(self._style)
        self._shadows = self._prefs.value("view/blender_shadows", True, type=bool)
        self._match_view = self._prefs.value("view/blender_match_view", False, type=bool)
        self._material = self._load_material(self._style)
        self._custom_materials = self._load_custom_materials()
        self._custom_lights = lightings_from_json(self._prefs.value("view/custom_lights", "") or "")
        self._custom_looks = looks.looks_from_json(self._prefs.value("view/custom_looks", "") or "")
        self._cif_text: str | None = None      # the open CIF as text, kept for File ▸ Save
        self._cif_name = ""
        self._picture_path: str | None = None  # the .pchr file the picture was last saved to or opened from
        self._pending_view: dict | None = None # a saved camera, put back once the opened picture is built
        self._cell_materials = lambda: None    # refills the Unit cell card's material list
        self._picture_size = PictureSize.from_text(self._prefs.value("image/area", ""))   # None: Fit window
        self._last_size = PictureSize.from_text(self._prefs.value("image/area_last", "")) or PictureSize(17, 12)
        self._mat_target = ""            # "" all atoms, or an element symbol
        self._mat_target_before = None   # the target before a selection switched it to the selected items
        self._mat_box: QtWidgets.QVBoxLayout | None = None
        self._mat_buttons: dict = {}
        self._mat_timer = QtCore.QTimer(self, singleShot=True, interval=60)   # slider drags redraw once
        self._mat_timer.timeout.connect(self.refresh)
        self._reflect_on = self._prefs.value("view/reflections", True, type=bool)
        self._env_timer = QtCore.QTimer(self, singleShot=True, interval=150)   # light drags rebuild the room once
        self._env_timer.timeout.connect(self._update_reflections)
        self._render = RenderSettings.from_json(self._prefs.value("render/settings", ""))
        self._render = replace(self._render, light_level=1.0)
        pictures = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.PicturesLocation)
        self._render_folder = self._prefs.value("render/folder", "") or str(Path(pictures or Path.home()) / "Panchromium")
        self._job: BlenderJob | None = None
        self._viewer: RenderViewer | None = None
        self._render_buttons: list[QtWidgets.QAbstractButton] = []
        self._stop_btn: QtWidgets.QToolButton | None = None
        self._render_status: QtWidgets.QLabel | None = None
        self._render_sync = None                     # shows the render settings on the Blender tab again
        self._light_box: QtWidgets.QVBoxLayout | None = None
        self._light_status: QtWidgets.QLabel | None = None
        self._density = min(max(self._prefs.value("view/pencil_density", DEFAULT_DENSITY, type=float), 0.0), 1.0)
        self.density_row: QtWidgets.QWidget | None = None
        self.outline_row: QtWidgets.QWidget | None = None
        self._occlusion_switch: Switch | None = None
        self._outline_slider: QtWidgets.QSlider | None = None
        self._outline_value: QtWidgets.QDoubleSpinBox | None = None
        self._outline_note: QtWidgets.QLabel | None = None
        self._mode_box: QtWidgets.QComboBox | None = None     # contour colour, with its shade slider
        self._outline_timer = QtCore.QTimer(self)      # redraw once the slider stops moving, not at every step
        self._outline_timer.setSingleShot(True)
        self._outline_timer.setInterval(120)
        self._outline_timer.timeout.connect(lambda: self.st and self.refresh())
        self._fog_on = self._prefs.value("view/fog", False, type=bool)
        self._fog_own = self._prefs.value("view/fog_own", False, type=bool)     # a colour of its own, not the background
        fog_color = str(self._prefs.value("view/fog_color", "#b8c2cc"))
        self._fog_color = fog_color if re.fullmatch(r"#[0-9a-fA-F]{6}", fog_color) else "#b8c2cc"
        self._perspective = self._prefs.value("view/perspective", False, type=bool)
        self._persp_distance = min(max(self._prefs.value("view/perspective_distance", DEFAULT_DISTANCE, type=float),
                                       MIN_DISTANCE), MAX_DISTANCE)
        self._distance_widgets = None    # the View direction card's Camera distance slider and box
        self._uvw = [1, 1, 0]            # the View direction card's indices, kept while files change
        self._hkl = [1, 1, 1]
        self._fog_strength = min(max(self._prefs.value("view/fog_strength", 0.7, type=float), 0.05), 1.0)
        fog_ref = self._prefs.value("view/fog_reference", "front")
        self._poly_swatches: dict[str, ColorSwatch] = {}
        self._pd: dict = {}              # the Polyhedron look card's widgets
        self._pd_target: str | None = None   # what that card edits: a rule, NEW polyhedra, SELECTED ones, or None
        self._pd_new: dict | None = None     # new polyhedra being shaped: their rule key and the rules before them
        self._pd_revert = None               # (rule, all rules) as they were when Edit was clicked, for Revert
        self._pd_before_sel = None           # what the card edited before polyhedra were selected
        self._pb: dict = {}              # the Coordination polyhedra card's widgets: the rule list
        self._pb_editing: str | None = None   # the rule open on the Polyhedron look card
        self._pb_applied: str | None = None   # the rule Apply just built, to say so if it draws nothing
        self._plate: list = []
        self.style_blurb: QtWidgets.QLabel | None = None
        self._mat_status: QtWidgets.QLabel | None = None
        self._look: dict = {}            # the Selected atoms card's widgets
        self._mat_target_box: QtWidgets.QComboBox | None = None
        self._cards: dict[str, Card] = {}            # the panel's cards by title, for the toolbar's "… settings"
        self._folded: dict[str, bool] = {}           # cards folded or unfolded this session; all start folded
        self._bound: dict[str, Switch] = {}          # panel switches that follow a VIEW_TOGGLES action
        self._model_rows = None                      # shows the Model card's rows for the chosen model
        self._wheel_guard = WheelGuard(self)         # scrolling the panel can't change values by accident
        QtWidgets.QApplication.instance().installEventFilter(self._wheel_guard)

        self.plotter = QtInteractor(self)
        self._area = AreaView(self.plotter.interactor)     # gives the view the picture's shape
        self.setCentralWidget(self._area)
        self.plotter.interactor.installEventFilter(self)
        self.plotter.enable_anti_aliasing("msaa", multi_samples=4)
        self.plotter.renderer.GetActiveCamera().SetViewAngle(perspective_angle(self._persp_distance))
        # VTK's ResetCamera (fitting the crystal to the window) puts the lens back to 30 degrees; put ours back.
        self.plotter.renderer.AddObserver("ResetCameraEvent", lambda *_: self._refit_lens())
        if not self._perspective:
            self.plotter.enable_parallel_projection()
        self._fog = render_.Fog(self.plotter, self._fog_strength if self._fog_on else 0.0,
                                fog_ref if fog_ref in render_.FOG_REFERENCES else "front",
                                min(max(self._prefs.value("view/fog_offset", 0.25, type=float), -1.0), 1.0),
                                min(max(self._prefs.value("view/fog_length", 0.75, type=float), 0.05), 2.0))
        self._reflections = render_.Reflections(self.plotter)
        self._build_actions()
        self.set_picture_size(self._picture_size, remember=False)     # the view's shape and the menu entry's text
        self._build_menus()
        self._build_toolbar()
        self.style_actions[self._style].setChecked(True)
        self.bg_actions[self._bg].setChecked(True)
        self._apply_look()

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setUsesScrollButtons(False)   # all seven tabs stay in sight
        self.forms: dict[str, QtWidgets.QVBoxLayout] = {}
        self._scrolls: dict[str, QtWidgets.QScrollArea] = {}
        for name in TABS:
            panel = QtWidgets.QWidget()
            form = QtWidgets.QVBoxLayout(panel)
            form.setContentsMargins(12, 12, 12, 12)
            form.setSpacing(12)
            self.forms[name] = form
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setWidget(panel)
            self._scrolls[name] = scroll
            self.tabs.addTab(scroll, name)
            self.tabs.setTabToolTip(self.tabs.count() - 1, TAB_TIPS[name])
        dock = QtWidgets.QDockWidget()
        dock.setTitleBarWidget(QtWidgets.QWidget())
        dock.setWidget(self.tabs)
        dock.setFeatures(QtWidgets.QDockWidget.NoDockWidgetFeatures)
        dock.setMinimumWidth(460)  # the bonds table has six columns and the panel does not scroll sideways
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self._empty_state()
        self._mouse_hint = muted(MOUSE_HINT)     # stays on the right of the status bar, beside its messages
        self._mouse_hint.setWordWrap(False)
        self._mouse_hint.setToolTip("Help ▸ Mouse and keyboard lists every control.")
        self._mouse_hint.setVisible(False)       # shown once there is a crystal to turn
        self.statusBar().addPermanentWidget(self._mouse_hint)
        self.statusBar().showMessage("Open a CIF file (Ctrl+O) or drop one onto the window")
        self.setAcceptDrops(True)

    def _action(self, text: str, slot=None, shortcut: str | None = None, tip: str | None = None,
                checkable: bool = False) -> QtGui.QAction:
        act = QtGui.QAction(text, self)
        act.setCheckable(checkable)
        if shortcut:
            act.setShortcut(shortcut)
        if tip:
            act.setToolTip(tip)
        if slot:
            act.triggered.connect(lambda *_: slot())
        return act

    def _build_actions(self):
        self.act_open = self._action("Open…", self.open_cif, "Ctrl+O",
                                     "Open a CIF file, or a picture saved with File ▸ Save (.pchr).")
        self.act_save = self._action("Save", lambda: self.save_picture_file(), "Ctrl+S",
                                     "Save the picture: the CIF, what you built, its colours and looks, the style\n"
                                     "and the view, in one .pchr file that File ▸ Open brings back.")
        self.act_save_as = self._action("Save as…", lambda: self.save_picture_file(ask=True), "Ctrl+Shift+S")
        self.act_picture_size = self._action("Picture size…", self.ask_picture_size, tip=
                                             "The picture's size: Fit window, or a width and height whose shape the\n"
                                             "view takes, so the view shows exactly what Save image and Blender give.")
        self._my_styles_menu = QtWidgets.QMenu("My styles", self)
        self._my_styles_menu.setToolTipsVisible(True)
        self._my_styles_menu.aboutToShow.connect(self._fill_my_styles_menu)
        self._restore_menu = QtWidgets.QMenu("Restore style", self)
        self._restore_menu.setToolTipsVisible(True)
        self._restore_menu.aboutToShow.connect(self._fill_restore_menu)
        self.act_connect = self._action("Connect Atoms", self.connect_bonds, "Ctrl+K",
                                        "Give atoms every bond the Bonds table allows that they don't have yet,\n"
                                        "including bonds you deleted: the selected atoms, or all if none is selected.")
        self.act_auto = self._action("Auto-connect", checkable=True,
                                     tip="On: atoms added by Build (unit cell, range of cells, asymmetric unit, Grow,\n"
                                         "Complete fragment) or Add atom come with their bonds.\n"
                                         "Off: they come in unbonded, and the bonds already drawn stay.\n"
                                         "Switching it never adds or removes bonds by itself.")
        self.act_auto.setChecked(True)
        self.act_auto.toggled.connect(lambda _: self._update_connect_state())
        self.act_fill_asym = self._action("Add asymmetric unit", self.fill_asymmetric,
                                          tip="Add the sites as the CIF lists them, which is the asymmetric unit.")
        self.act_fill_cell = self._action("Add unit cell", self.fill_cell, tip="Add every atom of one unit cell.")
        self.act_packing = self._action("Add range of cells…", self.show_packing,
                                        tip="Add a block of cells, from-to along a, b and c: the Range of cells card.")
        self.act_grow = self._action("Grow", self.grow, "Ctrl+G",
                                     "Add the atoms bonded to the selected atoms,\n"
                                     "or to every atom if no atom is selected.")
        self.act_complete = self._action("Complete fragment", self.complete, "Ctrl+Shift+G",
                                         "Keep adding bonded atoms until the fragment is whole:\n"
                                         "for the selected atoms, or every atom if no atom is selected.")
        self.act_add_atom = self._action("Add atom…", self.ask_add_atom, tip="Add a new site to the structure. The CIF file is not changed.")
        self.act_insert_bond = self._action("Insert bond", self.insert_bond, "Ctrl+B",
                                            "Join the two selected atoms, whatever the Bonds table says.")
        self.act_add_poly = self._action("Add polyhedron", self.add_polyhedra, "Ctrl+P",
                                         "Draw a polyhedron around each selected atom, from its bonded neighbours.")
        self.act_remove_poly = self._action("Remove polyhedron", self.remove_polyhedra, "Ctrl+Shift+P",
                                            "Remove the polyhedra around the selected atoms, or the selected polyhedra.")
        self.act_undo = self._action("Undo", self.undo, "Ctrl+Z", "Undo the last delete or restore.")
        self.act_redo = self._action("Redo", self.redo, "Ctrl+Y")
        self.act_select_all = self._action("Select all", self.select_all, "Ctrl+A")
        self.act_clear = self._action("Clear selection", lambda: self._select(ItemSet()), "Esc")
        self.act_delete = self._action("Delete", self.delete_selected, "Del", "Delete the selected items from the picture.")
        self.act_del_bonds = self._action("All bonds", lambda: self._delete_all("bonds"))
        self.act_del_polys = self._action("All polyhedra", lambda: self._delete_all("polyhedra"))
        self.act_del_atoms = self._action("All atoms", lambda: self._delete_all("atoms"))
        self.act_del_everything = self._action("Delete all", self.delete_everything, tip=
                                               "Delete every atom, bond and polyhedron from the picture.\n"
                                               "The unit cell, axes and legend stay as they are.")
        self.act_restore = self._action("Restore everything deleted", lambda: self._apply_edits(ItemSet()))
        group = QtGui.QActionGroup(self)
        self.bg_actions = {}
        for name in BACKGROUNDS:
            act = self._action(name, lambda n=name: self._set_background(n), checkable=True)
            group.addAction(act)
            self.bg_actions[name] = act
        self.bg_actions[CUSTOM_BG].setToolTip("The background in your own colour, chosen with Choose colour…")
        self.act_bg_color = self._action("Choose colour…", self._choose_bg_color,
                                         tip="Pick the background's colour: the background becomes that colour.")
        group = QtGui.QActionGroup(self)
        self.style_actions = {}
        for name, style in STYLES.items():
            act = self._action(name, lambda n=name: self._set_style(n), tip=style.blurb, checkable=True)
            group.addAction(act)
            self.style_actions[name] = act
        group = QtGui.QActionGroup(self)
        self.model_actions = {}
        for model, label in MODEL_NAMES.items():
            act = self._action(label, tip=MODEL_TIPS[model], checkable=True)
            act.toggled.connect(lambda on, m=model: on and self._set_model(m))
            group.addAction(act)
            self.model_actions[model] = act
        self.view_actions = {}
        for key, (text, tip) in VIEW_TOGGLES.items():
            act = self._action(text, tip=tip, checkable=True)
            self.view_actions[key] = act
        self.view_actions["fog"].setChecked(self._fog_on)
        self.along_actions = {}
        for name, uvw in AXES.items():
            self.along_actions[name] = self._action(
                f"Along {name}", lambda ix=uvw: self._look_along("uvw", ix),
                tip=f"Look straight down the {name} axis, which then points out of the screen towards you.")
        group = QtGui.QActionGroup(self)
        self.act_ortho = self._action("Orthographic", checkable=True,
                                      tip="No perspective: rows of atoms stay parallel and far atoms stay as big as near\n"
                                          "ones, as in a textbook projection.")
        self.act_persp = self._action("Perspective", checkable=True,
                                      tip="As a camera sees it: far atoms look smaller, so the depth of the crystal shows.")
        for act in (self.act_ortho, self.act_persp):
            group.addAction(act)
        (self.act_persp if self._perspective else self.act_ortho).setChecked(True)
        self.act_persp.toggled.connect(self._set_perspective)      # connected after the start value
        for key, act in self.view_actions.items():   # connected after the start values: no redraw at start
            act.toggled.connect(lambda on, k=key: self._view_toggle(k, on))

    def _build_menus(self):
        bar = self.menuBar()
        file = bar.addMenu("&File")
        file.setToolTipsVisible(True)
        file.addAction(self.act_open)
        file.addActions([self.act_save, self.act_save_as])
        file.addSeparator()
        file.addAction(self.act_picture_size)
        file.addAction("Save image (PNG)…", self.save_image)
        export = file.addMenu("Export")
        export.addAction("Blender script (.py)…", self.export_script)
        export.addAction("glTF (.gltf)…", self.export_gltf)
        blender = file.addMenu("Render in Blender")
        for engine, name in ENGINES.items():
            blender.addAction(f"Render with {name}", lambda e=engine: self.render_in_blender(e))
        file.addSeparator()
        file.addAction("Save style to file…", self.save_style_file)
        file.addAction("Load style from file…", self.load_style_file)
        file.addSeparator()
        file.addAction(self._action("Quit", self.close, "Ctrl+Q"))
        edit = bar.addMenu("&Edit")
        edit.addActions([self.act_undo, self.act_redo])
        edit.addSeparator()
        edit.addActions([self.act_select_all, self.act_clear])
        edit.addSeparator()
        edit.addActions([self.act_delete, self.act_del_everything])
        edit.addMenu(self._delete_all_menu())
        edit.addAction(self.act_restore)
        edit.addSeparator()
        edit.addMenu(self._restore_menu)
        build = bar.addMenu("&Build")
        build.addActions([self.act_fill_asym, self.act_fill_cell, self.act_packing])
        build.addSeparator()
        build.addActions([self.act_grow, self.act_complete])
        build.addSeparator()
        build.addActions([self.act_add_atom, self.act_insert_bond, self.act_add_poly, self.act_remove_poly])
        build.addSeparator()
        build.addAction(self.act_connect)
        build.addAction(self.act_auto)
        view = bar.addMenu("&View")
        view.setToolTipsVisible(True)
        model = view.addMenu("Model")
        model.addActions(list(self.model_actions.values()))
        model.setToolTipsVisible(True)
        style = view.addMenu("Style")
        style.addActions(list(self.style_actions.values()))
        style.setToolTipsVisible(True)
        style.addSeparator()
        style.addMenu(self._my_styles_menu)
        style.addAction("Save current look as my style…", self.save_my_style)
        style.addMenu(self._restore_menu)
        background = view.addMenu("Background")
        background.setToolTipsVisible(True)
        background.addActions(list(self.bg_actions.values()))
        background.addAction(self.act_bg_color)
        direction = view.addMenu("Direction")
        direction.setToolTipsVisible(True)
        direction.addActions(list(self.along_actions.values()))
        direction.addSeparator()
        direction.addAction("Along [uvw] or at a plane (hkl)…", lambda: self._show_card("View direction"))
        projection = view.addMenu("Projection")
        projection.setToolTipsVisible(True)
        projection.addActions([self.act_ortho, self.act_persp])
        view.addAction(self.act_picture_size)
        view.addSeparator()
        view.addActions(list(self.view_actions.values()))
        help_ = bar.addMenu("&Help")
        help_.addAction(self._action("Mouse and keyboard…", self.show_controls, "F1"))
        help_.addSeparator()
        help_.addAction("About Panchromium…", self.show_about)

    def _menu_button(self, text: str, tip: str, items) -> QtWidgets.QToolButton:
        """A toolbar button that opens a menu. `items`: actions, None for a separator,
        (text, slot) for a plain entry, or a QMenu for a submenu."""
        b = QtWidgets.QToolButton()
        b.setText(f"{text} ▾")
        b.setToolTip(tip)
        b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(b)
        menu.setToolTipsVisible(True)
        for item in items:
            if item is None:
                menu.addSeparator()
            elif isinstance(item, tuple):
                menu.addAction(item[0], item[1])
            elif isinstance(item, QtWidgets.QMenu):
                menu.addMenu(item)
            else:
                menu.addAction(item)
        b.setMenu(menu)
        return b

    def _delete_all_menu(self) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu("Delete all of one kind", self)
        menu.addActions([self.act_del_bonds, self.act_del_polys, self.act_del_atoms])
        return menu

    def _build_toolbar(self):
        """One short row: Open, then Build and Delete as drop-down menus, Undo, Redo and Connect Atoms as
        buttons, then the view's settings, also in drop-down menus. Auto-connect is a check item at the foot
        of Build (and a switch on the Bonds tab); the unit cell, axes, legend and fog are switched under View."""
        tb = self.addToolBar("Toolbar")
        tb.setMovable(False)
        op = QtWidgets.QToolButton()
        op.setObjectName("primary")
        op.setDefaultAction(self.act_open)
        tb.addWidget(op)
        tb.addSeparator()
        tb.addWidget(self._menu_button(
            "Build", "Add atoms from the crystal, grow the picture along its bonds, or add an atom, a bond or polyhedra.",
            [self.act_fill_asym, self.act_fill_cell, self.act_packing, None, self.act_grow, self.act_complete,
             None, self.act_add_atom, self.act_insert_bond, self.act_add_poly, self.act_remove_poly,
             None, self.act_auto]))
        tb.addWidget(self._menu_button(
            "Delete", "Delete the selection, everything, or everything of one kind, or bring it all back.",
            [self.act_delete, None, self.act_del_everything, self.act_del_bonds, self.act_del_polys,
             self.act_del_atoms, None, self.act_restore]))
        tb.addSeparator()
        for act in (self.act_undo, self.act_redo):
            b = QtWidgets.QToolButton()
            b.setDefaultAction(act)
            tb.addWidget(b)
        self.connect_btn = QtWidgets.QToolButton()
        self.connect_btn.setDefaultAction(self.act_connect)
        tb.addWidget(self.connect_btn)
        tb.addSeparator()
        tb.addWidget(self._menu_button("Model", "How atoms and bonds are drawn.",
                                       list(self.model_actions.values())))
        tb.addWidget(self._menu_button("Style", "The look of the whole picture.",
                                       [*self.style_actions.values(), None, self._my_styles_menu,
                                        ("Save current look as my style…", self.save_my_style),
                                        self._restore_menu]))
        tb.addWidget(self._menu_button(
            "Background", "The colour behind the crystal: the style's own, a ready-made one or your own colour.",
            [*self.bg_actions.values(), self.act_bg_color, None,
             ("Background settings…", lambda: self._show_card("Background"))]))
        tb.addWidget(self._menu_button(
            "View", "Switch the unit cell, axes, legend and fog on or off; which way you look at the crystal,\n"
                    "and with or without perspective.",
            [*self.view_actions.values(), None,
             *self.along_actions.values(), ("Along [uvw] or at a plane (hkl)…", lambda: self._show_card("View direction")),
             None, self.act_ortho, self.act_persp, None, self.act_picture_size]))
        tb.addWidget(self._menu_button(
            "Settings", "Open a card of the side panel: its tab is shown, the card unfolded and scrolled to the top.",
            [(f"{title}…", lambda t=title: self._show_card(t)) if title else None
             for title in ("Model", "View direction", "Unit cell", "Axes", "Legend", None, "Style", "Materials",
                           "Lighting", "Background", "Fog")]))
        tb.addWidget(self._menu_button(
            "Render", "Render a picture with Blender, in the background.",
            [*((f"Render with {name}", lambda e=engine: self.render_in_blender(e)) for engine, name in ENGINES.items()),
             None, ("Render settings…", lambda: self._show_card("Render in Blender"))]))
        self._update_connect_state()
        self._update_edit_actions()

    def _card(self, title: str) -> Card:
        """A card of the side panel. Every card starts folded when the program opens; after that each keeps
        whether it was folded or unfolded for the rest of the session, also when the panel is rebuilt (a new
        file). The cards in OPEN_AT_START, the first to reach for on each tab, start unfolded instead, and
        opening a CIF unfolds the cards in OPEN_ON_NEW_CIF."""
        c = Card(title, self._folded.get(title, title not in OPEN_AT_START))
        c.folded.connect(lambda on: self._folded.__setitem__(title, on))
        self._cards[title] = c
        return c

    def _show_card(self, title: str):
        """Open the tab that holds the card, unfold it and scroll it to the top."""
        card = self._cards.get(title)
        if card is None:
            self.statusBar().showMessage("Open a structure first")
            return
        for name, scroll in self._scrolls.items():
            if scroll.widget().isAncestorOf(card):
                self.tabs.setCurrentWidget(scroll)
                card.set_collapsed(False)
                QtCore.QTimer.singleShot(0, lambda s=scroll: s.verticalScrollBar().setValue(card.y() - 12))
                return

    def _bind(self, key: str, switch: Switch):
        """A panel switch that shows and sets the same thing as a VIEW_TOGGLES action."""
        switch.setChecked(self.view_actions[key].isChecked())
        switch.toggled.connect(self.view_actions[key].setChecked)
        self._bound[key] = switch

    def _view_toggle(self, key: str, on: bool):
        """Unit cell, axes, legend or fog switched on or off, from the toolbar, the View menu or the panel."""
        if key == "fog":
            self._set_fog(on)
        elif self.st is not None:
            attr = {"cell": "show_cell", "axes": "show_axes", "legend": "show_legend"}[key]
            if getattr(self.st, attr) != on:
                setattr(self.st, attr, on)
                self.refresh()
                if key == "cell":
                    self._recentre()      # the middle counts the cell when it is shown
        sw = self._bound.get(key)
        if sw is not None and sw.isChecked() != on:
            sw.setChecked(on)                 # its own handler greys out the rows that depend on it

    def _sync_view_actions(self):
        """The toolbar shows the open structure's model, cell, axes and legend; greyed out with no structure."""
        st = self.st
        for act in (*self.model_actions.values(), *(self.view_actions[k] for k in ("cell", "axes", "legend")),
                    *self.along_actions.values()):
            act.setEnabled(st is not None)
        if st is not None:
            self.model_actions[st.model].setChecked(True)          # no-ops: the values are already set
            self.view_actions["cell"].setChecked(st.show_cell)
            self.view_actions["axes"].setChecked(st.show_axes)
            self.view_actions["legend"].setChecked(st.show_legend)

    def _apply_look(self):
        """Lights, background and ambient occlusion; the meshes are redrawn by refresh()."""
        radius = render_.occlusion_radius(self.scene, self.st) if self.scene else 0.6
        render_.apply_look(self.plotter, self._view_style(), self._bg_colors(), radius, self._lighting)
        self._update_reflections(render=False)
        self._fog.colors = self._fog_colors()
        self.plotter.render()

    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):  # noqa: N802
        for u in e.mimeData().urls():
            if u.toLocalFile().lower().endswith((".cif", SUFFIX)):
                self.open_cif(u.toLocalFile())
                break

    def _clear_forms(self):
        self.style_blurb = None
        self._cell_materials = lambda: None
        self.density_row = None
        self._occlusion_switch = None
        self._light_box = None
        self._light_status = None
        self._mat_box = None
        self._mat_status = None
        self._mat_buttons = {}
        self._mat_target_box = None
        self._sweep_w = {}
        self._look = {}
        self._poly_swatches = {}
        self._pb = {}
        self._pd = {}
        self._cards = {}
        self._bound = {}
        self._model_rows = None
        self._bond_table = None      # the Bonds tab's table, fitted to the panel's height
        for form in self.forms.values():
            while form.count():
                it = form.takeAt(0)
                if it.widget():
                    it.widget().deleteLater()

    def _empty_state(self):
        self._clear_forms()
        c = self._card("Get started")
        c.body.addWidget(muted("Open or drop a .cif file, or a saved .pchr picture, to begin. "
                               "It opens showing one unit cell, with its bonds."), 0, 0)
        c.body.addWidget(muted("Then: grow the picture on this tab, pick a model on the Scene tab and "
                               "a style on the Style tab, and save it with File ▸ Save image or render it "
                               "in Blender."), 1, 0)
        c.body.addWidget(muted("In the view: " + MOUSE_HINT.replace(" · ", ", ") + "."), 2, 0)
        self.forms["Structure"].addWidget(c)
        self.forms["Structure"].addStretch(1)
        for i, name in enumerate(TABS):
            self.tabs.setTabEnabled(i, name not in NEED_FILE)   # the look can be chosen before a file is open
        self._sync_view_actions()
        self._look_tab()
        self._render_card()
        for name in ("Style", "Blender"):
            self.forms[name].addStretch(1)

    def _build_controls(self):
        if self.st and hasattr(self, "pack_spins") and self._pack_values is None:
            self._pack_values = [(a.value(), b.value()) for a, b in self.pack_spins]
        self._clear_forms()
        for i in range(self.tabs.count()):
            self.tabs.setTabEnabled(i, True)
        self._sync_view_actions()
        self._structure_tab()
        self._atoms_tab()
        self._bonds_tab()
        self._polyhedra_tab()
        self._model_card(self.st)
        self._direction_card()
        self._cell_card(self.st)
        self._axes_card(self.st)
        self._legend_card(self.st)
        self._look_tab()
        self._render_card()
        for form in self.forms.values():
            form.addStretch(1)

    def _slider_row(self, label: str, lo: int, hi: int, value: int, tip: str, changed,
                    unit: str = " %", blender: bool = False) -> QtWidgets.QWidget:
        """A label, a slider and its value; `changed` gets the slider value. `blender` adds the "Blender" tag,
        for a value only the Blender render shows."""
        row = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        name = QtWidgets.QLabel(label)
        name.setMinimumWidth(64)
        lay.addWidget(name)
        if blender:
            lay.addWidget(blender_tag())
        slider = QtWidgets.QSlider(Qt.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(value)
        slider.setToolTip(tip)
        shown = muted(f"{value:+d}{unit}" if lo < 0 else f"{value}{unit}")
        shown.setMinimumWidth(48)
        slider.valueChanged.connect(lambda v: (shown.setText(f"{v:+d}{unit}" if lo < 0 else f"{v}{unit}"), changed(v)))
        lay.addWidget(slider, 1)
        lay.addWidget(shown)
        row.slider = slider

        def set_value(v: int):
            slider.blockSignals(True)
            slider.setValue(v)
            slider.blockSignals(False)
            shown.setText(f"{v:+d}{unit}" if lo < 0 else f"{v}{unit}")

        row.set_value = set_value
        return row

    def closeEvent(self, e):  # noqa: N802
        if self._job is not None:
            self._job.finished.disconnect()
            self._job.stop()
        super().closeEvent(e)

    def open_cif(self, path: str | None = None):
        """Open a CIF, or a picture saved with File ▸ Save (.pchr)."""
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open", "", f"CIF or picture (*.cif *{SUFFIX});;CIF (*.cif);;Panchromium picture (*{SUFFIX})")
        if not path:
            return
        if path.lower().endswith(SUFFIX):
            self.open_picture_file(path)
            return
        try:
            self.structure = load_cif(path)
            raw = Path(path).read_bytes()
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "CIF error", str(e))
            return
        try:
            self._cif_text = raw.decode("utf-8")
        except UnicodeDecodeError:
            self._cif_text = raw.decode("latin-1")
        self._cif_name = Path(path).name
        self._picture_path = None
        self._render = replace(self._render, light_level=1.0)
        self._pending_view = None
        old, self.st = self.st, default_settings(self.structure)
        if old is not None:
            for k in MODEL_KEYS:
                setattr(self.st, k, getattr(old, k))
            for el, sty in self.st.atom_styles.items():     # an element keeps its own material
                if el in old.atom_styles:
                    sty.material = old.atom_styles[el].material
        # one whole unit cell, the picture most people expect; Build ▸ Add asymmetric unit or a range give others
        self.st.picture = box_keys(self.structure, (0, 0, 0), (1, 1, 1), self.st.boundary)
        self.st.complete = False       # no atoms outside the cell appear unasked
        self.history = EditHistory()
        self._reset_poly_editor()
        self.selection = ItemSet()
        self.scene = None
        self._pack_values = [(0, 1)] * 3
        self.setWindowTitle(f"Panchromium | {Path(path).name}")
        for title in OPEN_ON_NEW_CIF:     # a new CIF shows how to build the picture straight away
            self._folded[title] = False
        self._build_controls()
        self._pack_values = None
        self._update_connect_state()
        self._update_edit_actions()
        self._rebuild(reset_camera=True)
        self._mouse_hint.setVisible(True)

    def show_controls(self):
        """Help ▸ Mouse and keyboard: what the mouse does in the view, and every command's shortcut, read
        from the actions themselves so the list never falls behind."""
        rows = [f"<tr><td style='padding:2px 16px 2px 0'><b>{what}</b></td><td>{does}</td></tr>"
                for what, does in MOUSE_HELP]
        keys = {}
        for act in self.findChildren(QtGui.QAction):
            key = act.shortcut().toString(QtGui.QKeySequence.NativeText)
            if key and act.text():
                keys.setdefault(key, act.text().replace("&", "").rstrip("…"))
        shortcuts = [f"<tr><td style='padding:2px 16px 2px 0'><b>{k}</b></td><td>{t}</td></tr>"
                     for k, t in sorted(keys.items(), key=lambda kv: kv[1].lower())]
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Mouse and keyboard")
        box.setTextFormat(Qt.RichText)
        box.setText("<p style='font-size:14px;font-weight:600'>In the view</p>"
                    f"<table>{''.join(rows)}</table>"
                    "<p style='font-size:14px;font-weight:600'>Shortcuts</p>"
                    f"<table>{''.join(shortcuts)}</table>"
                    "<p>Hover over any button or switch to see what it does.</p>")
        box.exec()

    def show_about(self):
        lines = ("A crystal structure viewer for publication-quality figures in Blender.",
                 "MIT licence. If you use it in your work, please cite it (see CITATION.cff).")
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("About Panchromium")
        box.setIconPixmap(self.windowIcon().pixmap(64, 64))
        box.setTextFormat(Qt.RichText)
        box.setText(
            f"<p><span style='font-size:15px;font-weight:600'>Panchromium</span>&nbsp; {_version()}</p>"
            f"<p>{lines[0]}</p>"
            f"<p>Bugs, ideas and questions: <a href='mailto:{CONTACT}'>{CONTACT}</a></p>"
            f"<p>Source code: <a href='{REPOSITORY}'>{REPOSITORY.removeprefix('https://')}</a></p>"
            f"<p>{lines[1]}</p>")
        label = box.findChild(QtWidgets.QLabel, "qt_msgbox_label")
        if label is not None:       # wide enough that the longest lines don't wrap their last word
            label.setOpenExternalLinks(True)
            label.ensurePolished()           # the theme's font, which is larger than the default
            fm = label.fontMetrics()
            label.setMinimumWidth(max(fm.horizontalAdvance(t) for t in lines) + 24)
        box.exec()

    def request_rebuild(self):
        self._timer.start()

    def _rebuild(self, reset_camera: bool = False):
        if not self.structure:
            return
        self._gen += 1
        self._reset_cam = self._reset_cam or reset_camera is True
        w = _Worker(self._gen, self.structure, self.st)
        w.sig.done.connect(self._on_built)
        w.sig.failed.connect(lambda m: self.statusBar().showMessage("Error: " + m))
        self._keep = w   # keep signals alive
        self._pool.start(w)
        self.statusBar().showMessage("Building…")

    def _on_built(self, gen: int, scene: Scene):
        if gen != self._gen:
            return                      # stale result
        self.scene = scene
        self.selection = self.selection & scene.all_items()   # items a rebuild removed can't stay selected
        self._update_edit_actions()
        self._fill_poly_rules()
        self._fill_poly_details()
        self._fill_mat_targets()          # bond pairs come and go with the Bonds table and inserted bonds
        self._apply_look()     # ambient occlusion follows the atom size
        self.refresh()
        if self._pending_view is not None:
            self._put_view(self._pending_view)      # an opened picture's own view
            self._pending_view = None
            self._reset_cam = False
        elif self._reset_cam:
            self.plotter.view_vector((1, 0.1, 0.1), viewup=(0, 0, 1))  # a little off [100] to avoid atoms overlapping
            self._reset_cam = False
        elif self._fit_cam:
            self.plotter.reset_camera()     # keeps the direction of view, unlike opening a file
        else:
            self._recentre()
        self._fit_cam = False
        self._show_status()
        missing = self._wanted_polys - scene.all_items().polyhedra
        if missing:
            self.statusBar().showMessage("No polyhedron on some atoms: a centre needs at least 4 neighbours "
                                         "that the Bonds table allows, and not all in one plane")
        self._wanted_polys = frozenset()
        self._report_poly_rule()

    def refresh(self):
        """Cheap path: re-glyph from the existing scene (no neighbour search)."""
        if not self.scene:
            return
        pl, sc, st = self.plotter, self.scene, self.st
        pl.suppress_rendering = True
        for a in self._actors.values():
            pl.remove_actor(a, render=False)
        self._actors.clear()
        self._actors.update(render_.draw_scene(pl, sc, st, self._view_style(), self._line_color(), self._density,
                                               self._fog, self._lighting, self._material, self._reflect_on))
        self._draw_plate()
        self._draw_selection(render=False)
        self._legend_text_shown(getattr(pl, "_legend_text", None))
        pl.suppress_rendering = False
        pl.render()

    def _recentre(self):
        """Turn about the middle of what is drawn: when atoms come or go, the camera moves (without turning
        or zooming) so the middle of the atoms, and of the cell when it is shown, is at the centre again."""
        sc = self.scene
        if sc is None:
            return
        pts = sc.atoms.cart
        if self.st.show_cell:
            corners = render_.cell_corners(sc)
            pts = np.vstack([pts, corners]) if len(pts) else corners
        if not len(pts):
            return
        centre = (pts.min(0) + pts.max(0)) / 2
        cam = self.plotter.camera
        shift = centre - np.array(cam.focal_point)
        if np.linalg.norm(shift) < 1e-6:
            return
        position = np.array(cam.position) + shift
        cam.focal_point = tuple(centre)
        cam.position = tuple(position)
        self.plotter.render()

    def _view_state(self) -> dict:
        cam = self.plotter.camera
        return {"position": list(cam.position), "focal": list(cam.focal_point), "up": list(cam.up),
                "parallel_scale": cam.parallel_scale, "view_angle": cam.view_angle,
                "perspective": self._perspective, "distance": self._persp_distance,
                "auto_connect": self.act_auto.isChecked(), "light_level": self._render.light_level,
                "picture_size": self._picture_size.to_text() if self._picture_size else ""}

    def _put_view(self, view: dict):
        try:
            cam = self.plotter.camera
            cam.position = tuple(float(v) for v in view["position"])
            cam.focal_point = tuple(float(v) for v in view["focal"])
            cam.up = tuple(float(v) for v in view["up"])
            cam.parallel_scale = float(view["parallel_scale"])
            if self._perspective:
                cam.view_angle = float(view["view_angle"])
        except (KeyError, TypeError, ValueError):
            self.plotter.view_vector((1, 0.1, 0.1), viewup=(0, 0, 1))
        self.plotter.render()


CONTACT = "panchromium@proton.me"   # for bug reports, shown in Help ▸ About
REPOSITORY = "https://github.com/Erakde/panchromium"   # shown in Help ▸ About, as in CITATION.cff


def _version() -> str:
    """The version from the installed package, or from pyproject.toml when run from the source folder."""
    try:
        from importlib.metadata import version
        return version("panchromium")
    except Exception:  # noqa: BLE001
        pass
    try:
        import tomllib
        with open(Path(__file__).resolve().parents[2] / "pyproject.toml", "rb") as f:
            return tomllib.load(f)["project"]["version"]
    except Exception:  # noqa: BLE001
        return "unknown"


def _use_own_taskbar_icon():
    """On Windows the taskbar groups windows by the program that started them, which is python.exe, so
    it shows the Python icon. Giving Panchromium its own app ID makes Windows use our window icon instead."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Panchromium.Panchromium")
    except (AttributeError, OSError):
        pass


def main():
    _use_own_taskbar_icon()                    # must run before any window is made
    app = QtWidgets.QApplication(sys.argv)
    app.setWindowIcon(QtGui.QIcon(str(ICON)))  # every window and dialog gets the atom, not just the main one
    app.setStyle("Fusion")
    app.setStyleSheet(theme.QSS)
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1:
        w.open_cif(sys.argv[1])
    sys.exit(app.exec())
