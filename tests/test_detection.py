"""Checks that the fast detection gives exactly what the original notebook's
sample-by-sample scan gave, and that a folder of sweeps runs end to end."""
import os
import pickle

import numpy as np
import pytest
from conftest import FS, synthetic_trace

from mini_detect import analysis
from mini_detect import detection as det

def reference_decay_windows(trace, window_size, sample_step, mode):
    """The notebook's original loop, kept here as the reference."""
    inward = det.is_inward(mode)
    found = []
    i = 0
    while i <= len(trace) - window_size:
        sampled = trace[i:i + window_size][::sample_step]
        if len(sampled) > 1:
            steps = np.diff(sampled)
            if np.all(steps > 0) if inward else np.all(steps < 0):
                found.append(i)
                i += window_size
                continue
        i += 1
    return found


@pytest.mark.parametrize("mode", det.MODES)
@pytest.mark.parametrize("params", [(60, 15, 5), (100, 25, 15), (130, 35, 20), (61, 7, 3)])
def test_decay_windows_match_reference(mode, params):
    sign = -1.0 if det.is_inward(mode) else 1.0
    trace = synthetic_trace(seed=params[0], sign=sign)
    window_size, sample_step, _ = params
    expected = reference_decay_windows(trace, window_size, sample_step, mode)
    assert expected, "the synthetic trace should contain detectable decays"
    assert det.decay_windows(trace, window_size, sample_step, mode) == expected


def test_decay_windows_edge_cases():
    trace = np.arange(50.0)
    assert det.decay_windows(trace, 100, 10, "EPSC") == []  # window longer than trace
    assert det.decay_windows(trace, 10, 10, "EPSC") == []   # only one sampled point
    assert det.decay_windows(trace, 20, 5, "EPSC") == [0, 20]
    assert det.decay_windows(trace, 20, 5, "IPSC") == []


def test_load_and_detect(data_folder):
    sweep = det.load_sweep(str(data_folder / "cellA" / "AD0_1.mat"))
    assert sweep.fs == FS
    assert sweep.control_window == (2000, 2500)
    values, indices = det.detect_events(sweep, 60, 15, 5, "EPSC")
    assert len(values) >= 15  # 25 events were added to the trace
    assert all(v < -det.MIN_AMPLITUDE_PA for v in values)
    assert not any(2000 <= i <= 2500 for i in indices)
    assert det.detect_events(sweep, 60, 15, 5, "IPSC")[0] == []


def test_run_and_export(data_folder, tmp_path):
    parameters = {
        "cellA": [analysis.make_param_set(60, 15, 5, "EPSC"),
                  analysis.make_param_set(60, 15, 5, "IPSC")],
        "cellB": [analysis.make_param_set(100, 25, 15, "EPSC")],
    }
    results = analysis.run_detection(str(data_folder), parameters, log=lambda _: None)
    assert [(r.cell, r.mode, len(r.sweeps)) for r in results] == [
        ("cellA", "EPSC", 2), ("cellA", "IPSC", 2), ("cellB", "EPSC", 1)]
    cell_a = results[0]
    assert cell_a.frequency_hz == pytest.approx(cell_a.n_events / 12.0)
    assert len(cell_a.amplitudes) == cell_a.n_events

    out = tmp_path / "out"
    written = analysis.export_results(
        results, str(out), "test", conditions={"cellA": "control"}, log=lambda _: None)
    names = {p.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for p in written}
    assert {"Amplitude_combined_test.csv", "Frequency_combined_test.csv",
            "Rs_Rm_Cm_all_cells_test.csv", "control_IPI_by_cell_test.csv",
            "Unknown_ampls_by_cell_test.csv"} <= names

    import pandas as pd
    combined = pd.read_csv(out / "Amplitude_combined_test.csv")
    assert list(combined["Condition"]) == ["control", "control", "Unknown"]
    per_event = pd.read_csv(out / "control_ampls_by_cell_test.csv")
    assert list(per_event.columns) == ["Amplitude_Number", "cellA (EPSC)", "cellA (IPSC)"]


def test_parameter_files_round_trip(tmp_path):
    old_style = {"cell1": {"window_size": 60, "sample_step": 15, "interval": 5},
                 "cell2": [{"window_size": 130, "sample_step": 35, "interval": 20,
                            "mode": "ipsc_high_cl", "control_pulse_timing": "late"}]}
    normal = analysis.normalize_parameters(old_style)
    assert normal["cell1"][0]["mode"] == "EPSC"
    assert normal["cell2"][0]["mode"] == "IPSC_high_Cl"
    path = tmp_path / "p.json"
    analysis.save_parameters(str(path), normal)
    assert analysis.load_parameters(str(path)) == normal


def test_several_session_folders(session_folders):
    day1 = os.path.normpath(str(session_folders / "day1"))
    day2 = os.path.normpath(str(session_folders / "day2"))

    # A folder of session folders opens as each of them; a session folder as itself.
    sessions = det.find_sessions(str(session_folders))
    assert [folder for folder, _ in sessions] == [day1, day2]
    assert [folder for folder, _ in det.find_sessions(day2)] == [day2]
    assert det.find_sessions(str(session_folders / "figures")) == []

    # A cell name is used once: the first folder keeps it.
    cells, skipped = det.merge_sessions(sessions)
    assert [(c.name, c.folder) for c in cells] == [("cellC", day1), ("cellD", day2)]
    assert skipped == {day2: ["cellC"]}

    # Named folder-cell, the two cellC folders are different cells.
    cells, skipped = det.merge_sessions(sessions, name_with_folder=True)
    assert [c.name for c in cells] == ["day1-cellC", "day2-cellC", "day2-cellD"]
    assert skipped == {}
    one_set = [analysis.make_param_set(60, 15, 5, "EPSC")]
    results = analysis.run_detection(
        [day1, day2], {"day2-cellC": one_set}, log=lambda _: None, name_with_folder=True)
    assert [r.cell for r in results] == ["day2-cellC"]
    assert os.path.dirname(os.path.dirname(results[0].sweeps[0].path)) == day2

    parameters = {name: [analysis.make_param_set(60, 15, 5, "EPSC")]
                  for name in ("cellC", "cellD")}
    log = []
    results = analysis.run_detection([day1, day2], parameters, log=log.append)
    assert [r.cell for r in results] == ["cellC", "cellD"]
    assert os.path.dirname(os.path.dirname(results[0].sweeps[0].path)) == day1
    assert any("Left out of day2" in line and "cellC" in line for line in log)


def test_results_round_trip(data_folder, tmp_path):
    parameters = {"cellA": [analysis.make_param_set(60, 15, 5, "EPSC"),
                            analysis.make_param_set(60, 15, 5, "IPSC")],
                  "cellB": [analysis.make_param_set(100, 25, 15, "EPSC")]}
    results = analysis.run_detection(str(data_folder), parameters, log=lambda _: None)
    path = tmp_path / "saved_detection_results.json"
    analysis.save_results(str(path), results)
    loaded, saved = analysis.load_results(str(path))
    assert saved
    assert len(loaded) == len(results) == 3
    for before, after in zip(results, loaded):
        assert (after.cell, after.mode, after.set_index, after.n_sets, after.session) == (
            before.cell, before.mode, before.set_index, before.n_sets, before.session)
        assert after.params == before.params
        assert after.amplitudes == before.amplitudes
        assert after.intervals_ms() == before.intervals_ms()
        for name in ("n_events", "frequency_hz", "mean_amplitude", "mean_rs", "mean_rm",
                     "mean_cm"):
            assert getattr(after, name) == pytest.approx(getattr(before, name), nan_ok=True)

    # Exports made from loaded results are the same as from the original run.
    for folder, source in (("a", results), ("b", loaded)):
        analysis.export_results(source, str(tmp_path / folder), "t", log=lambda _: None)
    for name in sorted(os.listdir(tmp_path / "a")):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text(), name

    other = tmp_path / "other.json"
    other.write_text("{}")
    with pytest.raises(ValueError):
        analysis.load_results(str(other))



def test_results_pkl_without_a_results_file(session_folders, tmp_path):
    """A .pkl from an older version, or from the notebook, holds only the events.
    Loading it gives back the same results without detecting again."""
    folders = [str(session_folders / "day1"), str(session_folders / "day2")]
    parameters = {"day1-cellC": [analysis.make_param_set(60, 15, 5, "EPSC"),
                                 analysis.make_param_set(60, 15, 5, "IPSC")],
                  "day2-cellC": [analysis.make_param_set(100, 25, 15, "EPSC")],
                  "day2-cellD": [analysis.make_param_set(60, 15, 5, "EPSC")]}
    results = analysis.run_detection(folders, parameters, log=lambda _: None,
                                     name_with_folder=True)
    pkl = tmp_path / "old_optimized_results.pkl"
    analysis.save_legacy_results(str(pkl), results)

    def same(loaded):
        assert len(loaded) == len(results) == 4
        for before, after in zip(results, loaded):
            assert (after.cell, after.mode, after.set_index, after.n_sets, after.session) == (
                before.cell, before.mode, before.set_index, before.n_sets, before.session)
            assert after.params == before.params
            assert after.amplitudes == before.amplitudes
            assert after.intervals_ms() == before.intervals_ms()
            for name in ("n_events", "frequency_hz", "mean_amplitude", "mean_rs",
                         "mean_rm", "mean_cm"):
                assert getattr(after, name) == pytest.approx(getattr(before, name),
                                                             nan_ok=True), name

    seen = []
    same(analysis.load_legacy_results(str(pkl), parameters, log=lambda _: None,
                                      progress=lambda *args: seen.append(args)))
    assert [done for done, _, _ in seen] == [1, 2, 3] and seen[0][1] == 3

    # The notebook kept the events as NumPy arrays.
    as_arrays = [(files, [(np.array(values), np.array(indices)) for values, indices in sweeps])
                 for files, sweeps in pickle.loads(pkl.read_bytes())]
    notebook = tmp_path / "optimized_results.pkl"
    notebook.write_bytes(pickle.dumps(as_arrays, protocol=pickle.HIGHEST_PROTOCOL))
    same(analysis.load_legacy_results(str(notebook), parameters, log=lambda _: None))

    # Cells are named the way the parameters name them, here by their own folder.
    own = {"cellC": parameters["day1-cellC"], "cellD": parameters["day2-cellD"]}
    loaded = analysis.load_legacy_results(str(pkl), own, log=lambda _: None)
    assert [r.cell for r in loaded] == ["cellC", "cellC", "cellC", "cellD"]

    # Without parameters the event type comes from the direction of the events.
    entries = pickle.loads(pkl.read_bytes())
    entries[1] = (entries[1][0], [([12.5, 20.0], [5000, 9000])])  # outward events
    bare = tmp_path / "bare.pkl"
    bare.write_bytes(pickle.dumps(entries))
    log = []
    loaded = analysis.load_legacy_results(str(bare), log=log.append)
    assert [(r.cell, r.mode) for r in loaded] == [
        ("day1-cellC", "EPSC"), ("day1-cellC", "IPSC"), ("day2-cellC", "EPSC"),
        ("day2-cellD", "EPSC")]
    assert loaded[0].params == {"mode": "EPSC"} and "day2-cellD" in log[0]
    assert loaded[0].frequency_hz == pytest.approx(results[0].frequency_hz)

    # The events are only useful with their recordings; say so if they are gone.
    os.rename(session_folders / "day2", session_folders / "moved")
    with pytest.raises(ValueError, match="could not open the recording"):
        analysis.load_legacy_results(str(pkl), parameters, log=lambda _: None)

    # Anything else in a .pkl is refused, and nothing in it is run.
    for content in ({"a": 1}, [1, 2, 3], os.getcwd, analysis.SweepResult("x")):
        other = tmp_path / "other.pkl"
        other.write_bytes(pickle.dumps(content))
        with pytest.raises(ValueError, match="does not hold"):
            analysis.load_legacy_results(str(other))


def test_raw_data_folder(raw_folder):
    """In a raw data folder only the sweeps count, and a cell can be made of some
    of them."""
    cells = det.scan_cells(str(raw_folder))
    assert [(c.name, c.n_sweeps) for c in cells] == [("1", 6), ("2", 2), ("3", 1)]
    names = lambda files: [os.path.basename(f) for f in files]  # noqa: E731
    assert names(det.list_sweeps(cells[0].path)) == [f"AD0_{n}.mat" for n in range(1, 7)]

    # The folder with the sweeps in it can be given directly.
    alone = det.scan_cell(str(raw_folder / "2"))
    assert (alone.name, alone.n_sweeps, alone.folder) == ("2", 2, str(raw_folder))
    assert det.scan_cell(str(raw_folder)) is None and det.find_sessions(alone.path) == []

    # A folder of .mat files with other names is still read whole.
    os.rename(raw_folder / "3" / "AD0_9.mat", raw_folder / "3" / "sweep.mat")
    assert sorted(names(det.list_sweeps(str(raw_folder / "3")))) == [
        "AD0_e1p1avg.mat", "autonotes.mat", "physCellRs0.mat", "sweep.mat"]

    base = cells[0]._replace(skip=frozenset({"AD0_3.mat", "AD0_5.mat", "AD0_6.mat"}))
    apart = cells[0]._replace(label="picro", only=("AD0_5.mat", "AD0_6.mat"))
    assert names(det.cell_sweeps(base)) == ["AD0_1.mat", "AD0_2.mat", "AD0_4.mat"]
    assert names(det.cell_sweeps(apart)) == ["AD0_5.mat", "AD0_6.mat"]
    assert base.key != apart.key
    merged, _ = det.merge_sessions([(str(raw_folder), [base, apart])], True)
    assert [c.name for c in merged] == ["20260101-1", "20260101-1_picro"]

    one_set = [analysis.make_param_set(60, 15, 5, "EPSC")]
    log = []
    results = analysis.detect_cells(
        merged + [cells[1]._replace(name="none", skip=frozenset({"AD0_7.mat", "AD0_8.mat"}))],
        {"20260101-1": one_set, "20260101-1_picro": one_set, "none": one_set},
        log=log.append)
    assert [(r.cell, names(s.path for s in r.sweeps)) for r in results] == [
        ("20260101-1", ["AD0_1.mat", "AD0_2.mat", "AD0_4.mat"]),
        ("20260101-1_picro", ["AD0_5.mat", "AD0_6.mat"])]
    assert any(line.startswith("none:") for line in log)

    details = det.sweep_details(str(raw_folder / "1" / "AD0_1.mat"))
    assert details["length_s"] == pytest.approx(3.0) and details["rs"] > 0
    assert details["holding"] == pytest.approx(0, abs=1) and details["epoch"] is None
