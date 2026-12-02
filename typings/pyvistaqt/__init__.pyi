# Type stub for the editor only; Python never loads this file.
#
# pyvistaqt imports BasePlotter with a try/except fallback to an old pyvista
# path that no longer exists. Pylance then treats the base class as unknown and
# offers none of the plotter's methods (camera, rendering...) on QtInteractor.
# This stub states the real parents directly. It covers only what Panchromium
# imports from pyvistaqt; add names here if more get imported.

from typing import Any

from pyvista.plotting.plotter import BasePlotter
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

class QtInteractor(QOpenGLWidget, BasePlotter):
    interactor: QtInteractor
    def __init__(
        self,
        parent: QWidget | None = None,
        title: str | None = None,
        off_screen: bool | None = None,
        multi_samples: int | None = None,
        line_smoothing: bool = False,
        point_smoothing: bool = False,
        polygon_smoothing: bool = False,
        auto_update: float | bool = 5.0,
        **kwargs: Any,
    ) -> None: ...
