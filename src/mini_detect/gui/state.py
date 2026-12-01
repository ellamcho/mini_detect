"""Shared state for the window: the open data folder and the per-cell parameters,
plus a small helper for running slow work off the UI thread."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import threading
import traceback

from PySide6.QtCore import QObject, QStandardPaths, Signal

from .. import analysis
from .. import detection as det


class _CollectorPause(QObject):
    """Keeps Python's cyclic garbage collector off while background jobs run.

    The collector runs in whichever thread happens to allocate memory. If that is
    a background thread, it can free window objects there, and Qt objects must
    only be destroyed on the UI thread: doing it elsewhere crashes the app now
    and then. Background threads only exist while a job runs, so pausing the
    collector for that time leaves all collection to the UI thread.
    """

    job_finished = Signal()   # emitted by a job's thread as its last act

    def __init__(self):
        super().__init__()
        self._running = 0
        self._was_enabled = True
        # Emitted from another thread, so this runs later, on the UI thread.
        self.job_finished.connect(self._end)

    def begin(self):   # on the UI thread, before the job's thread starts
        if self._running == 0:
            self._was_enabled = gc.isenabled()
            gc.disable()
        self._running += 1

    def _end(self):
        self._running = max(self._running - 1, 0)
        if self._running == 0 and self._was_enabled:
            gc.enable()


_collector = _CollectorPause()


class Job(QObject):
    """Run `fn(job)` on a background thread and report back on the UI thread."""

    done = Signal(object, object)    # token, result
    failed = Signal(object, str)     # token, traceback text
    progress = Signal(int, int, str)
    message = Signal(str)

    def __init__(self, parent, fn, token=None):
        super().__init__(parent)
        self._fn = fn
        self.token = token
        self._cancel = threading.Event()

    def start(self):
        _collector.begin()
        threading.Thread(target=self._run, daemon=True).start()

    def cancel(self):
        self._cancel.set()

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def _run(self):
        try:
            result = self._fn(self)
        except Exception:
            self._emit(self.failed, self.token, traceback.format_exc())
        else:
            self._emit(self.done, self.token, result)
        # Tidy up only now that the result has been handed over in full. Deleting
        # the job from a slot on `done` could run while this thread was still
        # delivering `done` to the other slots, and they then never got it.
        try:
            self.deleteLater()
        except RuntimeError:
            pass
        _collector.job_finished.emit()

    @staticmethod
    def _emit(signal, *args):
        try:
            signal.emit(*args)
        except RuntimeError:  # the window was closed while the job was running
            pass


class Session(QObject):
    cells_changed = Signal()
    parameters_changed = Signal()

    def __init__(self):
        super().__init__()
        self.sessions = []     # [(session folder, [Cell, ...])] in the order added
        self.missing = []      # folders from last time that could not be opened
        self.cells = []        # every loaded Cell, across all session folders
        self.skipped = {}      # {session folder: [cell names left out as duplicates]}
        self.parameters = {}   # {cell name: [param set, ...]}
        # Which sweeps of a cell folder to analyse, where that is not all of them:
        # {cell folder: {"skip": [file names], "split": {label: [file names]}}}.
        # "split" sets sweeps apart as a separate recording, named cell_label.
        self.choices = {}
        self._partial = set()  # session folders of which only some cells were added
        # Name cells sessionfolder-cellfolder (EC123-1) rather than cellfolder alone.
        self.name_with_folder = True
        self._rename_after_restore = False

    # -- session folders

    @property
    def folders(self) -> list:
        return [folder for folder, _ in self.sessions]

    @property
    def start_dir(self) -> str:
        """Where file dialogs open: next to the first session folder."""
        return os.path.dirname(self.sessions[0][0]) if self.sessions else ""

    def restore(self) -> list:
        """Load the parameters autosaved last time. Returns the session folders
        that were open then, for the caller to scan and add again."""
        data = self._read_autosave()
        if data is None:
            return []
        self.parameters = analysis.normalize_parameters(data.get("parameters"))
        self.choices = _clean_choices(data.get("sweeps"))
        if "name_with_folder" in data:
            self.name_with_folder = bool(data["name_with_folder"])
        else:
            # Saved before cells were named after their session folder: open it
            # the way it was saved, then rename once the folders are back.
            self.name_with_folder = False
            self._rename_after_restore = True
        self.parameters_changed.emit()
        return [f for f in data.get("folders", []) if isinstance(f, str)]

    def finish_restore(self) -> None:
        """Call once the folders returned by restore() have been added again."""
        if self._rename_after_restore:
            self._rename_after_restore = False
            self.set_name_with_folder(True)

    def set_name_with_folder(self, on: bool) -> None:
        """Switch between naming cells sessionfolder-cellfolder and cellfolder
        alone. Saved parameters of the open cells are renamed to match."""
        before = {cell.key: cell.name for cell in self.cells}
        self.name_with_folder = bool(on)
        self.cells, self.skipped = det.merge_sessions(self._recordings(),
                                                      self.name_with_folder)
        for cell in self.cells:
            old = before.get(cell.key)
            if old in self.parameters and cell.name not in self.parameters:
                self.parameters[cell.name] = self.parameters.pop(old)
        self._write_autosave()
        self.cells_changed.emit()
        self.parameters_changed.emit()

    def match_naming(self, names=None) -> bool:
        """Cell names in saved parameters only mean something under the naming
        they were saved with. If none of `names` (default: every cell with saved
        parameters) is an open cell, but some would be under the other naming,
        switch to that naming. Returns whether it switched."""
        names = set(self.parameters if names is None else names)
        if not names or names.intersection(cell.name for cell in self.cells):
            return False
        other = not self.name_with_folder
        if not names.intersection(det.cell_name(cell.folder, cell.path, other, cell.label)
                                  for cell in self.cells):
            return False
        self.set_name_with_folder(other)
        return True

    def add_sessions(self, found, missing=(), partial=()) -> list:
        """Add scanned session folders, as [(folder, cells)]; a folder that is
        already open is refreshed. `partial` names the folders in `found` whose
        cells were added one by one, not as the whole folder: those cells join
        the ones already open from that folder. Returns the folders that are new."""
        known = dict(self.sessions)
        added = list(dict.fromkeys(folder for folder, _ in found if folder not in known))
        for folder, cells in found:
            if folder not in partial:
                known[folder] = cells
                self._partial.discard(folder)
            elif folder not in known or folder in self._partial:
                merged = {cell.path: cell for cell in known.get(folder, [])}
                merged.update((cell.path, cell) for cell in cells)
                known[folder] = sorted(merged.values(),
                                       key=lambda cell: det.natural_key(cell.name))
                self._partial.add(folder)
            # else: the whole folder is open already, and this cell with it
        self.sessions = list(known.items())
        opened = set(known).union(cell.path for cells in known.values() for cell in cells)
        self.missing = [f for f in dict.fromkeys([*self.missing, *missing])
                        if f not in opened]
        adopted = any([self._adopt_old_autosave(folder) for folder in added])
        self._folders_changed()
        if adopted:
            self.parameters_changed.emit()
        return added

    def remove_folder(self, folder: str) -> None:
        """Take a session folder off the list. Saved parameters are kept."""
        self.sessions = [(f, cells) for f, cells in self.sessions if f != folder]
        self.missing = [f for f in self.missing if f != folder]
        self._partial.discard(folder)
        self._folders_changed()

    def _folders_changed(self):
        self.cells, self.skipped = det.merge_sessions(self._recordings(),
                                                      self.name_with_folder)
        self._write_autosave()
        self.cells_changed.emit()

    # -- which sweeps of a cell folder are analysed

    def choice(self, cell_folder: str) -> tuple:
        """(file names left out, {label: file names set apart}) for a cell folder."""
        entry = self.choices.get(cell_folder, {})
        return set(entry.get("skip", [])), {label: list(names) for label, names
                                            in entry.get("split", {}).items()}

    def set_choice(self, cell_folder: str, skip, split) -> None:
        """Leave the sweeps named in `skip` out of a cell folder's analysis, and set
        those in `split` ({label: file names}) apart as separate recordings."""
        split = {label: sorted(names, key=det.natural_key)
                 for label, names in split.items() if label and names}
        skip = sorted(set(skip), key=det.natural_key)
        if skip or split:
            self.choices[cell_folder] = {"skip": skip, "split": split}
        else:
            self.choices.pop(cell_folder, None)
        self._folders_changed()

    def _recordings(self) -> list:
        """The open session folders with the sweep choices applied: a cell with
        sweeps set apart is followed by one more cell for each such recording."""
        out = []
        for folder, cells in self.sessions:
            expanded = []
            for cell in cells:
                skip, split = self.choice(cell.path)
                apart = {name for names in split.values() for name in names}
                not_used = frozenset(skip | apart)
                expanded.append(cell._replace(
                    n_sweeps=max(cell.n_sweeps - len(not_used), 0), skip=not_used))
                for label, names in split.items():
                    expanded.append(cell._replace(
                        n_sweeps=len(names), label=label, only=tuple(names)))
            out.append((folder, expanded))
        return out

    def n_tuned(self) -> int:
        return sum(1 for cell in self.cells if self.parameters.get(cell.name))

    # -- parameters

    def save_set(self, cell: str, param_set: dict) -> None:
        """Store a parameter set for a cell, replacing any set with the same event type."""
        sets = self.parameters.setdefault(cell, [])
        for i, existing in enumerate(sets):
            if existing["mode"] == param_set["mode"]:
                sets[i] = param_set
                break
        else:
            sets.append(param_set)
        self._changed()

    def remove_set(self, cell: str, index: int) -> None:
        sets = self.parameters.get(cell, [])
        if 0 <= index < len(sets):
            del sets[index]
            if not sets:
                del self.parameters[cell]
            self._changed()

    def replace_parameters(self, parameters: dict, merge: bool = False) -> None:
        self.parameters = {**self.parameters, **parameters} if merge else dict(parameters)
        self._changed()

    def _changed(self):
        self._write_autosave()
        self.parameters_changed.emit()

    # -- autosave, so tuning work survives closing the window

    def _autosave_path(self):
        base = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
        return os.path.join(base, "workspace.json")

    def _read_autosave(self):
        """What was saved when the app last closed, or None if there is nothing."""
        try:
            with open(self._autosave_path(), "r") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _write_autosave(self):
        # A session folder is remembered by its own path, or, when only some of
        # its cells were added, by theirs.
        opened = []
        for folder, cells in self.sessions:
            opened.extend([cell.path for cell in cells] if folder in self._partial
                          else [folder])
        data = {"folders": opened + self.missing,
                "name_with_folder": self.name_with_folder,
                "parameters": self.parameters,
                "sweeps": self.choices}
        try:
            path = self._autosave_path()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
        except OSError:
            pass

    def _adopt_old_autosave(self, folder: str) -> bool:
        """Version 0.1 autosaved parameters per data folder. Move any such file
        for `folder` into the current parameters, without overwriting anything."""
        base = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
        key = hashlib.sha1(os.path.abspath(folder).encode()).hexdigest()[:16]
        path = os.path.join(base, "sessions", f"{key}.json")
        try:
            with open(path, "r") as f:
                old = analysis.normalize_parameters(json.load(f))
            os.remove(path)
        except (OSError, ValueError):
            return False
        # That version named each cell by its own folder alone.
        renamed = {det.cell_name(folder, cell, self.name_with_folder): sets
                   for cell, sets in old.items()}
        new = {cell: sets for cell, sets in renamed.items() if cell not in self.parameters}
        self.parameters.update(new)
        return bool(new)


def _clean_choices(raw) -> dict:
    """The sweep choices from an autosave file, dropping anything malformed."""
    out = {}
    if not isinstance(raw, dict):
        return out
    for folder, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        skip = [n for n in entry.get("skip") or [] if isinstance(n, str)]
        split = {}
        if isinstance(entry.get("split"), dict):
            for label, names in entry["split"].items():
                names = [n for n in names or [] if isinstance(n, str)]
                if label and names:
                    split[str(label)] = names
        if skip or split:
            out[str(folder)] = {"skip": skip, "split": split}
    return out
