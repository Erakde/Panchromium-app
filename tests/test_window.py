# SPDX-License-Identifier: MIT
"""The main window itself: the tabs, the Build card, quick polyhedra, Apply to, the background and studio sweep,
and the Blender tab without Blender. Each test opens rutile in a fresh window whose settings live in a
temporary folder, never in the user's own."""
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from panchromium.gui import looks  # noqa: E402
from panchromium.gui.common import CUSTOM_BG, RANGE_CARD, TABS  # noqa: E402
from panchromium.view.model import ItemSet  # noqa: E402

RUTILE = str(Path(__file__).parent / "rutile.cif")


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ini = str(tmp_path / "settings.ini")
    real = QtCore.QSettings

    class TestSettings(real):
        """QSettings("Panchromium", "Panchromium") goes to a file of this test, not the user's registry."""
        def __init__(self, *args, **kwargs):
            if args == ("Panchromium", "Panchromium"):
                super().__init__(ini, real.IniFormat)
            else:
                super().__init__(*args, **kwargs)

    monkeypatch.setattr(QtCore, "QSettings", TestSettings)
    from panchromium.gui.main_window import MainWindow
    w = MainWindow()
    assert Path(w._prefs.fileName()) == Path(ini)
    w.open_cif(RUTILE)
    _settle(w)
    yield w
    w.close()
    w.deleteLater()
    app.processEvents()


def _settle(w):
    """Run a rebuild that is waiting, and let its result reach the window."""
    if w._timer.isActive():
        w._timer.stop()
        w._rebuild()
    w._pool.waitForDone()
    for _ in range(5):
        QtWidgets.QApplication.processEvents()


def _buttons(layout) -> list[QtWidgets.QToolButton]:
    return [layout.itemAt(i).widget() for i in range(layout.count())
            if isinstance(layout.itemAt(i).widget(), QtWidgets.QToolButton)]


def _targets(w) -> list[str]:
    box = w._mat_target_box
    return [box.itemText(i) for i in range(box.count())]


def test_tabs_are_named_by_what_they_hold(window):
    tabs = window.tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == list(TABS)
    assert TABS[4:] == ("Scene", "Style", "Blender")
    assert all(tabs.tabToolTip(i) for i in range(tabs.count()))


def test_style_tab_cards_in_order(window):
    form = window.forms["Style"]
    titles = [form.itemAt(i).widget().title for i in range(form.count())
              if getattr(form.itemAt(i).widget(), "title", None)]
    assert titles == ["Style", "Materials", "Lighting", "Background", "Fog"]


def test_build_card_steps(window):
    card = window._cards["Build"]
    texts = [b.text() for b in card.findChildren(QtWidgets.QToolButton)]
    for t in ("Unit cell", "Range of cells…", "Asymmetric unit", "Grow", "Complete fragment", "Connect Atoms"):
        assert t in texts
    unit = [b for b in card.findChildren(QtWidgets.QToolButton) if b.text() == "Unit cell"][0]
    window.act_fill_cell.setEnabled(False)          # the short-named buttons still follow their action
    assert not unit.isEnabled() and unit.text() == "Unit cell"
    window.act_fill_cell.setEnabled(True)
    assert unit.isEnabled()
    edge = [s for s in card.findChildren(QtWidgets.QAbstractButton) if s.text() == "Finish bonds at the edge"]
    assert len(edge) == 1
    edge[0].setChecked(not window.st.complete)
    assert window.st.complete == edge[0].isChecked()
    whole = [s for s in window._cards[RANGE_CARD].findChildren(QtWidgets.QAbstractButton)
             if s.text() == "Whole molecules"]
    assert len(whole) == 1 and not whole[0].isChecked()
    whole[0].setChecked(True)
    assert window.st.whole_molecules
    window._cards[RANGE_CARD].set_collapsed(True)
    window.act_packing.trigger()
    assert window.tabs.tabText(window.tabs.currentIndex()) == "Structure"
    assert not window._cards[RANGE_CARD].collapsed


def test_remove_polyhedra_shortcut_and_no_clashes(window):
    assert window.act_remove_poly.shortcut().toString() == "Ctrl+Shift+P"
    keys = {}
    for act in window.findChildren(QtGui.QAction):
        k = act.shortcut().toString()
        if k:
            keys.setdefault(k, []).append(act.text())
    assert {k: v for k, v in keys.items() if len(v) > 1} == {}


def _add_ti_o(w):
    w._pb["new"].click()
    w._pd["add"].click()
    _settle(w)


def test_new_polyhedra_show_as_a_preview_until_added(window):
    w, pd = window, window._pd
    assert w._pb["new"].objectName() == "primary"                # no rules yet: New polyhedra stands out
    assert pd["look"].isHidden()                                 # the look card edits nothing yet
    w._pb["new"].click()
    _settle(w)
    assert [btn.text() for btn in _buttons(pd["quick"])] == ["Ti – 6 O"]   # O has only 3 Ti: no button
    assert list(w.st.poly_styles) == ["Ti-O"] and len(w.scene.polyhedra["Ti-O"].centers) > 0   # the preview
    assert w._listed_rules() == []                               # not a rule until Add
    assert not pd["add"].isHidden() and not pd["cancel"].isHidden() and pd["revert"].isHidden()
    pd["opacity"].setValue(40)
    assert w.st.poly_styles["Ti-O"].opacity == 0.4               # the preview follows at once
    pd["cancel"].click()
    _settle(w)
    assert w.st.poly_styles == {} and not w.scene.polyhedra.get("Ti-O")
    assert pd["look"].isHidden()

    w._pb["new"].click()
    pd["shape"].setCurrentIndex(1)
    pd["shape"].activated.emit(1)                                # lines
    pd["width"].setValue(3)
    pd["show_center"].setChecked(False)
    pd["bonds"].setChecked(False)
    pd["corner"].setValue(50)
    pd["tolerance"].setValue(10)
    assert pd["radius"].isHidden() and not pd["material"].isEnabled()   # lines: no tube size, no material
    pd["add"].click()
    _settle(w)
    ps = w.st.poly_styles["Ti-O"]
    assert (ps.edge_shape, ps.edge_width, ps.show_center, ps.hide_bonds, ps.corner_scale, ps.face_tolerance,
            ps.ligands, ps.center) == ("line", 3, False, True, 0.5, 10, {"O"}, "Ti")
    assert [k for k, _ in w._listed_rules()] == ["Ti-O"] and w._pd_target == "Ti-O"
    assert pd["add"].isHidden() and not pd["revert"].isHidden() and not pd["revert"].isEnabled()


def test_editing_a_rule_is_live_and_can_be_reverted(window):
    w, pd = window, window._pd
    _add_ti_o(w)
    w._close_poly_editor()
    assert pd["look"].isHidden()
    w._edit_poly_rule("Ti-O")
    pd["opacity"].setValue(80)
    assert w.st.poly_styles["Ti-O"].opacity == 0.8 and pd["revert"].isEnabled()
    pd["revert"].click()
    assert w.st.poly_styles["Ti-O"].opacity == 0.6 and not pd["revert"].isEnabled()
    pd["done"].click()
    assert w._pd_target is None and pd["look"].isHidden()


def test_selected_polyhedra_get_a_look_of_their_own(window):
    w, pd = window, window._pd
    _add_ti_o(w)
    sc = w.scene
    centre = sc.atom_key(sc.polyhedra["Ti-O"].centers[0])
    w._select(ItemSet(polyhedra=frozenset({centre})))
    assert w._pd_target == "*selected*" and not pd["reset"].isHidden()
    pd["opacity"].setValue(30)
    assert w.st.poly_looks[centre].opacity == 0.3 and w.st.poly_styles["Ti-O"].opacity == 0.6
    w._select(ItemSet())
    assert w._pd_target == "Ti-O"                                # back to what the card edited before


def test_apply_to_lists_used_bond_pairs_only(window):
    w = window
    on = {f"{r.a}–{r.b}" for r in w.st.bond_rules if r.enabled}
    off = {f"{r.a}–{r.b}" for r in w.st.bond_rules if not r.enabled}
    assert on == {"O–Ti"} and "Ti–Ti" in off
    assert [t for t in _targets(w) if "–" in t] == ["O–Ti bonds"]
    sc = w.scene
    ti = [sc.atom_key(i) for i in range(len(sc.atoms.cart)) if str(sc.atoms.symbols[i]) == "Ti"][:2]
    w._select(ItemSet(frozenset(ti)))
    w.insert_bond()
    _settle(w)
    assert "Ti–Ti bonds (added by hand)" in _targets(w)


def test_custom_background_and_saved_look(window):
    w = window
    w._set_bg_color("#336699")
    assert w._bg == CUSTOM_BG and w.bg_actions[CUSTOM_BG].isChecked()
    assert w._bg_colors() == ("#336699", "#336699")
    look = w._current_look()
    assert look["background"] == CUSTOM_BG and look["background_color"] == "#336699"
    assert looks.clean(look)["background_color"] == "#336699"
    assert "background_color" not in looks.clean({**look, "background_color": "blue"})
    w._set_background("White")
    assert w._bg_colors() == ("#ffffff", "#ffffff")
    assert "background_color" not in w._current_look()


def test_sweep_follows_the_background(window):
    w = window
    sw = w._sweep_w
    assert len(sw["on"]) == 2 and len(sw["link"]) == 2           # Background card and Studio sweep card
    sw["on"][0].setChecked(not w._render.sweep)
    assert sw["on"][1].isChecked() == w._render.sweep            # both switches show the same
    sw["on"][0].setChecked(True)
    w._set_bg_color("#336699")
    sw["link"][0].setChecked(True)
    assert w._render.sweep_color == "#336699"
    assert sw["link"][1].isChecked() and not sw["swatch"].isEnabled()
    w._set_background("Midnight")                                # #0e1116 and #1b2433: the middle
    assert w._render.sweep_color == "#141a24"
    sw["link"][1].setChecked(False)
    w._set_background("White")
    assert w._render.sweep_color == "#141a24" and sw["swatch"].isEnabled()


def test_blender_tab_without_blender(window, monkeypatch):
    w = window
    monkeypatch.setattr(w, "_blender_path", lambda: None)
    w._update_render_state()
    assert not w._blender_missing.isHidden()
    assert all(c.isHidden() for c in w._blender_controls)
    w._blender_anyway.setChecked(True)
    assert not any(c.isHidden() for c in w._blender_controls)
    monkeypatch.setattr(w, "_blender_path", lambda: Path("blender.exe"))
    w._update_render_state()
    assert w._blender_missing.isHidden()


def test_picture_size_shapes_the_view_and_goes_in_the_picture_file(window, tmp_path):
    from panchromium.gui.picture_area import PictureSize
    window.resize(1400, 900)
    _settle(window)
    window.set_picture_size(PictureSize(10, 10, "cm"))
    _settle(window)
    view = window.plotter.interactor
    assert abs(view.width() - view.height()) <= 1             # the view is square
    assert window._prefs.value("image/area") == "10 10 cm"
    p = tmp_path / "x.pchr"
    window._picture_path = str(p)
    window.save_picture_file()
    window.set_picture_size(None)
    _settle(window)
    assert view.width() == window._area.width()               # Fit window: the view fills the space again
    window.open_picture_file(str(p))
    _settle(window)
    assert window._picture_size == PictureSize(10, 10, "cm")
