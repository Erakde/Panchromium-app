# SPDX-License-Identifier: MIT
"""Run Blender in the background on an exported script, and show the finished picture."""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..export.headless import ENGINES, progress, render_command
from .widgets import muted


class BlenderJob(QtCore.QObject):
    """One background render. Blender runs as a separate process, so the window stays responsive."""
    status = QtCore.Signal(str)                      # a short progress text for the status bar
    finished = QtCore.Signal(bool, str, str)         # ok, PNG path, message

    def __init__(self, parent: QtCore.QObject, blender: Path, engine: str, png: Path, write_script):
        """`write_script(script, out)` writes the Blender script that renders to `out`. Blender writes into a
        temporary folder and the picture is moved to `png` only when the render succeeds, so a stopped or
        failed render leaves an earlier picture of the same name alone."""
        super().__init__(parent)
        self.engine, self.png, self._write = engine, png, write_script
        self._blender = blender
        self._tmp = Path(tempfile.mkdtemp(prefix="panchromium_render_"))
        self._log: list[str] = []
        self._device = ""
        self._samples = ""
        self._stopped = False
        self._t0 = 0.0
        self._proc = QtCore.QProcess(self)
        self._proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self._proc.readyReadStandardOutput.connect(self._read)
        self._proc.finished.connect(self._done)
        self._proc.errorOccurred.connect(self._error)
        self._tick = QtCore.QTimer(self, interval=500)
        self._tick.timeout.connect(self._report)

    @property
    def running(self) -> bool:
        return self._proc.state() != QtCore.QProcess.NotRunning

    def start(self):
        script, self._out = self._tmp / "render.py", self._tmp / "render.png"
        self._write(script, self._out)
        self.png.parent.mkdir(parents=True, exist_ok=True)
        cmd = render_command(self._blender, script)
        self._t0 = time.monotonic()
        self._tick.start()
        self._report()
        self._proc.start(cmd[0], cmd[1:])      # a failure to start reports through `finished` at once

    def stop(self):
        if self.running:
            self._stopped = True
            self._proc.kill()
            self._proc.waitForFinished(3000)

    def _elapsed(self) -> str:
        s = time.monotonic() - self._t0
        return f"{s:.0f} s" if s < 60 else f"{int(s // 60)} min {int(s % 60):02d} s"

    def _report(self):
        extra = f", sample {self._samples}" if self._samples else ""
        self.status.emit(f"Rendering with {ENGINES[self.engine]}{self._device}… {self._elapsed()}{extra}")

    def _read(self):
        text = bytes(self._proc.readAllStandardOutput()).decode("utf-8", "replace")
        for line in text.splitlines():
            self._log.append(line)
            if "Panchromium: Cycles on" in line:
                self._device = " on the " + line.rsplit(" ", 1)[-1]
            p = progress(line)
            if p:
                self._samples = f"{p[0]} / {p[1]}"
        del self._log[:-200]

    def _finish(self, ok: bool, message: str):
        self._tick.stop()
        shutil.rmtree(self._tmp, ignore_errors=True)
        self.finished.emit(ok, str(self.png), message)

    def _done(self, code: int, _status=None):
        if self._stopped:
            self._finish(False, "Render stopped")
        elif code == 0 and self._out.is_file():
            try:
                shutil.move(self._out, self.png)
            except OSError as e:
                self._finish(False, f"The render finished but couldn't be saved as {self.png}.\n\n{e}")
            else:
                self._finish(True, f"{ENGINES[self.engine]}{self._device}, {self._elapsed()}")
        else:
            tail = "\n".join(self._log[-25:]) or "(Blender printed nothing)"
            self._finish(False, f"Blender stopped with exit code {code} and wrote no picture.\n\n{tail}")

    def _error(self, err):
        if err == QtCore.QProcess.FailedToStart:
            self._finish(False, f"Could not start Blender.\n\nIt was looked for at {self._blender}")


def show_in_folder(path: str):
    if sys.platform == "win32":
        QtCore.QProcess.startDetached("explorer", ["/select,", str(Path(path))])
    else:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(Path(path).parent)))


class RenderViewer(QtWidgets.QDialog):
    """The finished render, fitted to the window, with buttons to open it or its folder."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Blender render")
        self.resize(900, 700)
        self._path = ""
        self._pixmap = QtGui.QPixmap()
        lay = QtWidgets.QVBoxLayout(self)
        self.picture = QtWidgets.QLabel(alignment=Qt.AlignCenter)
        self.picture.setMinimumSize(200, 150)
        self.picture.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        # a neutral grey behind the picture, so a transparent background shows as such
        self.picture.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #3a3a3a, "
                                   "stop:1 #2a2a2a); border-radius: 8px;")
        lay.addWidget(self.picture, 1)
        row = QtWidgets.QHBoxLayout()
        self.info = muted("")
        row.addWidget(self.info, 1)
        for text, slot in (("Open", lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self._path))),
                           ("Show in folder", lambda: show_in_folder(self._path)), ("Close", self.close)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)

    def show_render(self, path: str, message: str):
        self._path = path
        self._pixmap = QtGui.QPixmap(path)
        self.info.setText(f"{path}\n{self._pixmap.width()} × {self._pixmap.height()} px · {message}")
        self._fit()
        self.show()
        self.raise_()
        self.activateWindow()

    def _fit(self):
        if not self._pixmap.isNull():
            size = self.picture.size()
            if self._pixmap.width() <= size.width() and self._pixmap.height() <= size.height():
                self.picture.setPixmap(self._pixmap)     # small test renders are shown 1:1, not blown up
            else:
                self.picture.setPixmap(self._pixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self._fit()
