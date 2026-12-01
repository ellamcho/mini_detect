"""The Choose sweeps tab: tick the sweeps of a cell folder that should be analysed,
and set some apart as a separate recording of the same cell (before and after a
drug, say). Nothing is copied or moved; the choice is remembered by the app."""
from __future__ import annotations

import os
import re
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QMenu, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .. import detection as det
from .state import Job

COLUMNS = ["Sweep", "Goes into", "Recorded at", "Epoch", "Length (s)", "Rs (MΩ)",
           "Holding (pA)"]
NO_CELL = "Add a folder, then pick a cell."
NOT_USED = "not used"
PREVIEW_CACHE = 30
_BAD_LABEL = re.compile(r'[\\/:*?"<>|\s]+')


def clean_label(text: str) -> str:
    """A label that is safe in a cell name and in file names: 'with picro' -> 'with_picro'."""
    return _BAD_LABEL.sub("_", text.strip()).strip("_")


class _Item(QTableWidgetItem):
    """A table cell that sorts by its value: AD0_2 before AD0_10, 9.5 before 10.0,
    and empty cells last."""

    def __init__(self, text=""):
        super().__init__(text)
        self.value = None

    def show(self, text, value=None):
        self.setText(text)
        self.value = value

    def __lt__(self, other):
        mine, theirs = self.value, getattr(other, "value", None)
        if mine is None or theirs is None:
            return mine is not None and theirs is None
        return mine < theirs


def _details(path):
    try:
        return det.sweep_details(path)
    except Exception as exc:  # an unreadable file: say so in its row
        return exc


class ChoosePanel(QWidget):
    status = Signal(str)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self._cell = None        # the detection.Cell picked in the list
        self._path = None        # its folder; the table shows every sweep in it
        self._names = None       # the folder's sweep file names, once listed
        self._assign = {}        # file name -> None (not used), "" (the cell), or a label
        self._listings = {}      # folder -> sweep file names
        self._details = {}       # folder -> {file name: details dict, or the error}
        self._job = None         # the job reading details
        self._job_token = 0
        self._filling = False
        self._preview_token = 0
        self._previews = OrderedDict()  # file path -> (raw, fs, header)
        self._build()
        self._set_enabled(False)

    # ------------------------------------------------------------------ layout

    def _build(self):
        layout = QVBoxLayout(self)
        self.header = QLabel(NO_CELL)
        self.header.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.header)

        row = QHBoxLayout()
        self.tick_all = QPushButton("Tick all")
        self.tick_none = QPushButton("Untick all")
        self.tick_these = QPushButton("Tick highlighted")
        self.untick_these = QPushButton("Untick highlighted")
        self.move_these = QPushButton("Move highlighted to")
        self.move_these.setToolTip(
            "Set the highlighted sweeps apart as a separate recording of this cell, "
            "for example the sweeps recorded after a drug went on. It gets the "
            "cell's name plus an underscore and a label (EC123-1_picro), its own "
            "parameters and its own row in the results, and Plot results can "
            "compare it with the cell as before and after.")
        self.move_menu = QMenu(self.move_these)
        self.move_these.setMenu(self.move_menu)
        self.move_menu.aboutToShow.connect(self._fill_move_menu)
        for button in (self.tick_all, self.tick_none, self.tick_these, self.untick_these,
                       self.move_these):
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)

        splitter = QSplitter(Qt.Vertical)
        layout.addWidget(splitter, 1)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.horizontalHeaderItem(1).setToolTip(
            "The cell, or the separate recording, this sweep is analysed as.")
        self.table.horizontalHeaderItem(5).setToolTip(
            "Series resistance, from the RC-check pulse at the start of the sweep.")
        self.table.horizontalHeaderItem(6).setToolTip("Median current over the sweep.")
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionsClickable(True)
        header.setToolTip("Click a column's heading to sort by it; click again to reverse.")
        header.sectionClicked.connect(self._sort)
        splitter.addWidget(self.table)

        self.plot = pg.PlotWidget()
        self.plot.setAcceptDrops(False)  # let folders dropped here reach the window
        self.plot.setLabel("left", "pA")
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.showGrid(x=False, y=True, alpha=0.15)
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        splitter.addWidget(self.plot)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([440, 300])

        hint = QLabel(
            "Tick the sweeps to analyse; the others are ignored when tuning and "
            "detecting. Click a sweep to see it below. Shift-click or drag to "
            "highlight several, then use the buttons; click a column's heading to "
            "sort by it. Your files are not touched.")
        hint.setWordWrap(True)
        hint.setEnabled(False)
        layout.addWidget(hint)

        self.table.itemChanged.connect(self._item_changed)
        self.table.currentCellChanged.connect(self._row_changed)
        self.table.itemSelectionChanged.connect(self._refresh_buttons)
        self.tick_all.clicked.connect(lambda: self._set(self._names or [], ""))
        self.tick_none.clicked.connect(lambda: self._set(self._names or [], None))
        self.tick_these.clicked.connect(lambda: self._set(self.highlighted(), ""))
        self.untick_these.clicked.connect(lambda: self._set(self.highlighted(), None))

    def _set_enabled(self, enabled):
        for widget in (self.tick_all, self.tick_none, self.table):
            widget.setEnabled(enabled)
        self._refresh_buttons()

    def _refresh_buttons(self):
        any_rows = bool(self._names) and bool(self.highlighted())
        for button in (self.tick_these, self.untick_these, self.move_these):
            button.setEnabled(any_rows)

    # ------------------------------------------------------------ choosing cell

    def current_cell(self):
        return self._cell

    def set_cell(self, cell):
        self._cell = cell
        if cell is None:
            self._path = self._names = None
            self._cancel_job()
            self._filling = True
            self.table.setRowCount(0)
            self._filling = False
            self.plot.clear()
            self.plot.setTitle("")
            self.header.setText(NO_CELL)
            self._set_enabled(False)
            return
        if cell.path != self._path:
            self._path = cell.path
            self._names = None
            self._cancel_job()
            self._filling = True
            self.table.setRowCount(0)
            self._filling = False
            self.plot.clear()
            self.plot.setTitle("")
            self._set_enabled(False)
            self.header.setText(f"<b>{self._base_name()}</b> &nbsp; listing sweeps…")
            if self.isVisible():
                self._load()
        elif self._names is not None:
            self._refresh_assignments()

    def showEvent(self, event):
        super().showEvent(event)
        if self._path is not None and self._names is None:
            self._load()
        elif self._path is not None and self._path not in self._details and self._job is None:
            self._read_details()

    def _base_name(self) -> str:
        """The name of the cell itself, whichever of its recordings is picked."""
        return det.cell_name(self._cell.folder, self._cell.path, self.session.name_with_folder)

    def _name_of(self, assigned) -> str:
        if assigned is None:
            return NOT_USED
        return f"{self._base_name()}_{assigned}" if assigned else self._base_name()

    def _load(self):
        """List the folder's sweeps, off the UI thread: the drive may be slow."""
        path = self._path
        if path in self._listings:
            self._listed(path, (path, self._listings[path]))
            return

        def work(job):
            return path, [os.path.basename(f) for f in det.list_sweeps(path)]

        job = Job(self, work, token=path)
        job.done.connect(self._listed)
        job.failed.connect(self._list_failed)
        job.start()

    def _list_failed(self, path, text):
        if path == self._path:
            self.header.setText("Could not list the sweeps in this folder.")
            self.status.emit(text.strip().splitlines()[-1])

    def _listed(self, _token, result):
        path, names = result
        self._listings[path] = names
        if path != self._path:
            return
        self._names = names
        self._filling = True
        self.table.horizontalHeader().setSortIndicatorShown(False)
        self.table.setRowCount(len(names))
        for row, name in enumerate(names):
            item = _Item()
            item.show(name, det.natural_key(name))
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            self.table.setItem(row, 0, item)
            for column in range(1, len(COLUMNS)):
                cell = _Item()
                cell.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                if column >= 3:
                    cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, column, cell)
        self._filling = False
        self._set_enabled(True)
        self._refresh_assignments()
        self._fill_details()
        if names:
            self.table.setCurrentCell(0, 0)
        if path not in self._details and self.isVisible():
            self._read_details()

    # -------------------------------------------------------------- the choice

    def _refresh_assignments(self):
        """Show the choice the session holds for this folder."""
        skip, split = self.session.choice(self._path)
        apart = {name: label for label, names in split.items() for name in names}
        self._assign = {name: (None if name in skip else apart.get(name, ""))
                        for name in self._names}
        faint = self.palette().brush(QPalette.Disabled, QPalette.Text)
        normal = self.palette().brush(QPalette.Active, QPalette.Text)
        self._filling = True
        for row in range(self.table.rowCount()):
            assigned = self._assign[self.table.item(row, 0).text()]
            self.table.item(row, 0).setCheckState(
                Qt.Unchecked if assigned is None else Qt.Checked)
            target = self.table.item(row, 1)
            target.show(self._name_of(assigned),
                        None if assigned is None else det.natural_key(self._name_of(assigned)))
            target.setForeground(faint if assigned is None else normal)
        self._filling = False
        self._refresh_header()

    def _refresh_header(self):
        used = [a for a in self._assign.values() if a is not None]
        text = (f"<b>{self._base_name()}</b> &nbsp; in "
                f"{os.path.basename(self._cell.folder)} &nbsp; · &nbsp; "
                f"{len(used)} of {len(self._assign)} sweeps ticked")
        for label in sorted({a for a in used if a}, key=det.natural_key):
            text += (f" &nbsp; · &nbsp; {sum(1 for a in used if a == label)} in "
                     f"{self._name_of(label)}")
        if self._job is not None:
            text += " &nbsp; · &nbsp; reading sweep details…"
        self.header.setText(text)

    def highlighted(self) -> list:
        """File names of the highlighted rows, in the order they are shown."""
        rows = sorted({index.row() for index in self.table.selectedIndexes()})
        return [self.table.item(row, 0).text() for row in rows] if self._names else []

    def _sort(self, column):
        """Sort once by a column. The rows then stay put while they are ticked."""
        header = self.table.horizontalHeader()
        again = header.isSortIndicatorShown() and header.sortIndicatorSection() == column
        order = (Qt.DescendingOrder
                 if again and header.sortIndicatorOrder() == Qt.AscendingOrder
                 else Qt.AscendingOrder)
        self._filling = True
        self.table.sortItems(column, order)
        self._filling = False
        header.setSortIndicator(column, order)
        header.setSortIndicatorShown(True)

    def _item_changed(self, item):
        if self._filling or item.column() != 0:
            return
        name = item.text()
        if item.checkState() == Qt.Checked:
            if self._assign.get(name) is None:
                self._set([name], "")
        else:
            self._set([name], None)

    def _set(self, names, assigned):
        """Assign sweeps: None leaves them out, "" gives them to the cell and a
        label to that separate recording. Ticking keeps a sweep where it already is."""
        if not names or self._names is None:
            return
        for name in names:
            if assigned == "" and self._assign.get(name):
                continue
            self._assign[name] = assigned
        self._commit()

    def move_highlighted(self, label: str):
        """Give the highlighted sweeps to the cell itself ("") or to the separate
        recording called `label`."""
        names = self.highlighted()
        if not names or self._names is None:
            return
        for name in names:
            self._assign[name] = label
        self._commit()
        if label:
            self.status.emit(
                f"{len(names)} sweeps now go into {self._name_of(label)}. It has its own "
                "row in the cell list and needs its own parameters.")

    def _commit(self):
        skip = [name for name, assigned in self._assign.items() if assigned is None]
        split = {}
        for name, assigned in self._assign.items():
            if assigned:
                split.setdefault(assigned, []).append(name)
        # The session tells the window, which hands the cell back to set_cell().
        self.session.set_choice(self._path, skip, split)

    def _fill_move_menu(self):
        self.move_menu.clear()
        if self._names is None:
            return
        base = self.move_menu.addAction(f"{self._base_name()}  (the cell itself)")
        base.triggered.connect(lambda: self.move_highlighted(""))
        for label in sorted({a for a in self._assign.values() if a}, key=det.natural_key):
            action = self.move_menu.addAction(self._name_of(label))
            action.triggered.connect(lambda _=False, label=label: self.move_highlighted(label))
        self.move_menu.addSeparator()
        new = self.move_menu.addAction("A new separate recording…")
        new.triggered.connect(self._move_to_new)

    def _move_to_new(self):
        text, ok = QInputDialog.getText(
            self, "Separate recording",
            f"The highlighted sweeps become a separate recording of this cell,\n"
            f"named {self._base_name()}_ followed by a label.\n\n"
            "Label (for example picro):")
        label = clean_label(text) if ok else ""
        if label:
            self.move_highlighted(label)

    # ------------------------------------------------------------ sweep details

    def _cancel_job(self):
        if self._job is not None:
            self._job.cancel()
            self._job = None

    def _read_details(self):
        """Read every sweep in the folder once, to fill in the columns."""
        path, names = self._path, list(self._names or [])
        if not names:
            return
        self._cancel_job()

        def work(job):
            found = {}
            pool = ThreadPoolExecutor(max_workers=8)
            try:
                files = [os.path.join(path, name) for name in names]
                for name, details in zip(names, pool.map(_details, files)):
                    if job.cancelled():
                        return None
                    found[name] = details
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            return path, found

        self._job_token += 1
        job = Job(self, work, token=self._job_token)
        job.done.connect(self._details_read)
        job.failed.connect(self._details_failed)
        self._job = job
        self._refresh_header()
        job.start()

    def _details_failed(self, token, text):
        if token == self._job_token:
            self._job = None
            if self._names is not None:
                self._refresh_header()
            self.status.emit(text.strip().splitlines()[-1])

    def _details_read(self, token, result):
        if token == self._job_token:
            self._job = None
        if result is None:   # stopped because another cell was picked
            return
        path, found = result
        self._details[path] = found
        if path == self._path and self._names is not None:
            self._fill_details()
            self._refresh_header()

    def _fill_details(self):
        found = self._details.get(self._path)
        if not found:
            return
        self._filling = True
        for row in range(self.table.rowCount()):
            details = found.get(self.table.item(row, 0).text())
            if details is None:
                continue
            if isinstance(details, Exception):
                shown = [("could not be read", None)] + [("", None)] * 4
            else:
                shown = [(details["time"] or "", details["time"]),
                         (_text(details["epoch"], 0), details["epoch"]),
                         (_text(details["length_s"], 1), details["length_s"]),
                         (_text(details["rs"], 1), details["rs"]),
                         (_text(details["holding"], 0), details["holding"])]
            for column, (text, value) in enumerate(shown, start=2):
                self.table.item(row, column).show(text, value)
        self._filling = False

    # ----------------------------------------------------------------- preview

    def _row_changed(self, row, _column=0, _old_row=0, _old_column=0):
        if self._names is None or not 0 <= row < self.table.rowCount():
            return
        file = os.path.join(self._path, self.table.item(row, 0).text())
        if file in self._previews:
            self._draw(file)
            return
        self._preview_token += 1

        def work(job):
            raw, header = det.read_mat(file)
            return file, raw, det.sampling_rate(header), header

        job = Job(self, work, token=self._preview_token)
        job.done.connect(self._preview_read)
        job.failed.connect(self._preview_failed)
        job.start()

    def _preview_failed(self, token, text):
        if token == self._preview_token:
            self.plot.clear()
            self.plot.setTitle("This sweep could not be read.")
            self.status.emit(text.strip().splitlines()[-1])

    def _preview_read(self, token, result):
        file, raw, fs, header = result
        self._previews[file] = (raw, fs, header)
        while len(self._previews) > PREVIEW_CACHE:
            self._previews.popitem(last=False)
        if token == self._preview_token:
            self._draw(file)

    def _draw(self, file):
        raw, fs, header = self._previews[file]
        self._previews.move_to_end(file)
        self.plot.clear()
        self.plot.setTitle(os.path.basename(file), size="10pt")
        if not len(raw):
            return
        dark = self.palette().window().color().lightness() < 128
        self.plot.plot(np.arange(len(raw)) / fs, raw,
                       pen=pg.mkPen("#74a9f7" if dark else "#1c5fb8", width=1))
        lo, hi = det.control_pulse_window(header, fs) or det.fallback_pulse_window("early", fs)
        region = pg.LinearRegionItem(values=(lo / fs, hi / fs), movable=False,
                                     brush=(128, 128, 128, 70), pen=pg.mkPen(None))
        region.setZValue(-10)
        self.plot.addItem(region)
        # Scale to the trace outside the RC-check pulse, so the recording shows.
        keep = np.ones(len(raw), dtype=bool)
        keep[max(lo - int(0.002 * fs), 0):hi + int(0.03 * fs)] = False
        if keep.any():
            low, high = float(np.nanmin(raw[keep])), float(np.nanmax(raw[keep]))
            if high > low:
                pad = 0.05 * (high - low)
                self.plot.setYRange(low - pad, high + pad, padding=0)
        self.plot.setXRange(0, len(raw) / fs, padding=0.01)


def _text(value, decimals):
    return "" if value is None else f"{value:.{decimals}f}"
