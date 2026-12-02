# SPDX-License-Identifier: MIT
"""The colour popup: suggested colours, favourites kept between popups, and Reset."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtWidgets  # noqa: E402

from panchromium.gui import widgets  # noqa: E402


@pytest.fixture
def app(tmp_path, monkeypatch):
    ini = str(tmp_path / "settings.ini")                  # never the user's real favourites
    monkeypatch.setattr(widgets, "_settings", lambda: QtCore.QSettings(ini, QtCore.QSettings.IniFormat))
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_favourites_are_kept_and_shared_between_popups(app):
    pop = widgets.ColorPopup("#123456")
    pop._add_favorite()
    pop.set_color("#abcdef")
    pop._add_favorite()
    pop._add_favorite()                                   # no duplicates
    assert widgets.favorite_colors() == ["#abcdef", "#123456"]
    assert len(widgets.ColorPopup("#000000")._favs.findChildren(QtWidgets.QPushButton)) == 2
    pop._remove_favorite("#123456")
    assert widgets.favorite_colors() == ["#abcdef"]
    for i in range(30):
        pop.set_color(f"#0000{i:02x}")
        pop._add_favorite()
    assert len(widgets.favorite_colors()) == widgets.MAX_FAVORITES


def test_reset_and_suggested_colours(app):
    got = []
    pop = widgets.ColorPopup("#ff0000", presets=[("Matte black", "#141414")], default="#d8d4cc")
    pop.changed.connect(got.append)
    reset = [b for b in pop.findChildren(QtWidgets.QToolButton) if b.text() == "Reset"]
    assert len(reset) == 1
    reset[0].click()
    assert got[-1] == "#d8d4cc"
    [b for b in pop.findChildren(QtWidgets.QPushButton) if b.toolTip() == "Matte black"][0].click()
    assert got[-1] == "#141414"
    assert not [b for b in widgets.ColorPopup("#ff0000").findChildren(QtWidgets.QToolButton) if b.text() == "Reset"]
