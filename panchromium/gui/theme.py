# SPDX-License-Identifier: MIT
"""Dark, flat, rounded theme (QSS). Palette inspired by modern web dashboards."""

BG = "#0e1116"
SURFACE = "#161b22"
SURFACE2 = "#1d2430"
BORDER = "#2a3342"
TEXT = "#e6edf3"
MUTED = "#8b98a9"
ACCENT = "#7c5cff"
ACCENT_HOVER = "#8f74ff"
BLENDER = "#f0a35e"      # the "Blender" tag on controls that only the Blender render shows

QSS = f"""
* {{ font-family: "Segoe UI Variable", "Segoe UI", "Inter", sans-serif; font-size: 13px; color: {TEXT}; }}
QMainWindow, QDialog {{ background: {BG}; }}
QDockWidget {{ border: none; }}
QTabWidget, QStackedWidget {{ background: {BG}; }}
QTabWidget::pane {{ border: none; }}
QTabBar {{ background: {BG}; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 9px; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}
QTabBar::tab:disabled {{ color: {BORDER}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {MUTED}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}

QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
QLabel#cardTitle, QPushButton#cardTitle {{ color: {MUTED}; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
QPushButton#cardTitle {{ background: transparent; border: none; padding: 0; text-align: left; }}
QPushButton#cardTitle:hover {{ color: {TEXT}; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#blenderTag {{ color: {BLENDER}; border: 1px solid {BLENDER}; border-radius: 6px; padding: 0 5px;
    font-size: 10px; font-weight: 600; }}
QToolButton#foldHead {{ background: transparent; border: none; padding: 2px 0; color: {MUTED}; }}
QToolButton#foldHead:hover {{ color: {TEXT}; }}
QLabel#h1 {{ font-size: 16px; font-weight: 600; }}
QLabel {{ background: transparent; }}
QLabel:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: {MUTED}; }}

QPushButton, QToolButton {{ background: {SURFACE2}; border: 1px solid {BORDER}; border-radius: 8px;
    padding: 6px 12px; }}
QPushButton:hover, QToolButton:hover {{ border-color: {ACCENT}; }}
QToolButton:disabled {{ color: {MUTED}; border-color: {SURFACE2}; }}
QToolButton:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QToolButton#primary, QToolButton[pending="true"] {{ background: {ACCENT}; border-color: {ACCENT}; font-weight: 600; }}
QToolButton#primary:hover, QToolButton[pending="true"]:hover {{ background: {ACCENT_HOVER}; }}
QToolButton::menu-indicator {{ image: none; }}

QSpinBox, QDoubleSpinBox, QLineEdit {{ background: {SURFACE2}; border: 1px solid {BORDER};
    border-radius: 8px; padding: 4px 8px; selection-background-color: {ACCENT}; }}
QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border-color: {ACCENT}; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; }}
QComboBox {{ background: {SURFACE2}; border: 1px solid {BORDER}; border-radius: 8px; padding: 4px 8px; }}
QComboBox:hover, QComboBox:focus, QComboBox:on {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {SURFACE}; border: 1px solid {BORDER}; outline: none;
    selection-background-color: {ACCENT}; }}

QMenuBar {{ background: {BG}; padding: 2px 6px; }}
QMenuBar::item {{ background: transparent; padding: 4px 10px; border-radius: 6px; }}
QMenuBar::item:selected {{ background: {SURFACE2}; }}
QToolBar {{ background: {BG}; border: none; spacing: 8px; padding: 8px 12px; }}
QToolBar::separator {{ background: {BORDER}; width: 1px; margin: 4px 4px; }}
QStatusBar {{ background: {BG}; color: {MUTED}; }}
QToolTip {{ background: {SURFACE2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px 8px; }}
QMenu {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px; }}
QMenu::item {{ padding: 6px 18px 6px 26px; border-radius: 6px; }}
QMenu::item:selected {{ background: {ACCENT}; }}
QMenu::item:disabled {{ color: {MUTED}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 8px; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
QFrame#popup {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
"""
