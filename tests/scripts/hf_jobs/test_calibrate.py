"""The calibration unit (refit spec section 8 b): the 19 units of the reference job, run by the pinned
commit's code on 8 workers, give a host ratio (wall time / 288 s) at the start and at the end of a measurement job."""

from __future__ import annotations

import json
import pathlib

import pytest

from scripts.hf_jobs import calibrate as C

_REFERENCE_UNITS = "D:/Temp/xshot187/refit144/calib/xshot_extract_3ec4b79_units.json"


def _source(root: pathlib.Path, stems) -> pathlib.Path:
    """A mounted flat dataset: ``shards/<gen>/<stem>.parquet``, ``_actions/<stem>.parquet`` and ``home_teams.json``,
    with one extra unit the calibration does not run."""
    (root / "shards" / "g1").mkdir(parents=True)
    (root / "_actions").mkdir()
    for stem in (*stems, "skillcorner__skillcorner-999"):
        (root / "shards" / "g1" / f"{stem}.parquet").write_bytes(f"frames {stem}".encode())
        (root / "_actions" / f"{stem}.parquet").write_bytes(f"actions {stem}".encode())
    (root / "home_teams.json").write_text("{}", encoding="utf-8")
    return root


class _Recorder:
    """Records the git and run calls; the run prints the old executor's job line."""

    def __init__(self, seconds: float = 316.8):
        self.git: list[list[str]] = []
        self.runs: list[dict] = []
        self.seconds = seconds

    def git_call(self, args, cwd=None):
        self.git.append([*args, f"cwd={cwd}"])

    def run(self, argv, *, cwd, env):
        self.runs.append({"argv": list(argv), "cwd": pathlib.Path(cwd), "env": dict(env)})
        return f"[unit] extract/x done in 1.0 s\n[job] 19/19 done, 0 failed, exit 0, {self.seconds:g} s\n"


def test_calibration_pin_is_complete():
    pin = C.load_pin()
    assert pin.commit == "6eee84cedaa55b086173c3ca72f8e9bdc129847d"
    assert (pin.reference_run, pin.reference_job) == ("tf46_refit-3ec4b79", "6afcdb31884144d2f44f95de")
    assert (pin.job, pin.stage, pin.workers, pin.reference_s) == ("xshot_occurrence", "extract", 8, 288.0)
    assert (pin.dataset, pin.revision) == ("karstenskyt/hf-refit-xshot187", "b6013d0f0749fb511379724d2e276f1dc29135e4")
    assert len(pin.units) == len(set(pin.units)) == 19
    if pathlib.Path(_REFERENCE_UNITS).exists():  # the fetched logs of the reference run (the owner's machine)
        ref = json.loads(pathlib.Path(_REFERENCE_UNITS).read_text(encoding="utf-8"))[pin.reference_job]["units"]
        assert sorted(pin.units) == sorted(k.removeprefix("extract/") for k in ref)


def test_calibration_runs_the_pinned_commit_not_the_new_code(tmp_path, monkeypatch):
    pin = C.load_pin()
    monkeypatch.setenv("SILLY_KICKS_IN_HF_JOB", "1")
    rec = _Recorder()
    C.run_calibration(tmp_path / "w", source_root=_source(tmp_path / "src", pin.units), git=rec.git_call, run=rec.run)
    checkout = tmp_path / "w" / "calib"
    assert any(call[:2] == ["checkout", pin.commit] and call[-1] == f"cwd={checkout}" for call in rec.git)
    (run,) = rec.runs
    assert run["cwd"] == checkout  # `python -m` puts the old checkout first on sys.path
    assert "SILLY_KICKS_IN_HF_JOB" not in run["env"]  # the old code then scans the local root, not its lock


def test_calibration_runs_19_units_on_8_workers(tmp_path):
    pin = C.load_pin()
    rec = _Recorder()
    C.run_calibration(tmp_path / "w", source_root=_source(tmp_path / "src", pin.units), git=rec.git_call, run=rec.run)
    argv = rec.runs[0]["argv"]
    assert argv[argv.index("--stages") + 1] == "extract" and argv[argv.index("--workers") + 1] == "8"
    data_root = pathlib.Path(argv[argv.index("--data-root") + 1])
    staged = data_root / argv[argv.index("--dataset") + 1]
    assert sorted(p.stem for p in (staged / "shards" / "g1").glob("*.parquet")) == sorted(pin.units)
    assert sorted(p.stem for p in (staged / "_actions").glob("*.parquet")) == sorted(pin.units)
    assert (staged / "shards" / "g1" / f"{pin.units[0]}.parquet").read_bytes() == f"frames {pin.units[0]}".encode()


def test_the_reading_is_the_job_wall_time_over_the_reference(tmp_path):
    pin = C.load_pin()
    rec = _Recorder(seconds=316.8)
    reading = C.run_calibration(
        tmp_path / "w", source_root=_source(tmp_path / "src", pin.units), git=rec.git_call, run=rec.run
    )
    assert reading.wall_s == 316.8 and reading.host_ratio == pytest.approx(1.1)
    with pytest.raises(ValueError, match="job line"):
        C.parse_job_seconds("[unit] extract/x done in 1.0 s\n")


def test_host_ratio_is_the_mean_of_start_and_end():
    start, end = C.CalibrationReading(288.0, 1.0), C.CalibrationReading(345.6, 1.2)
    assert C.host_ratio(start, end) == pytest.approx(1.1)


def test_calibration_repeat_limit():
    """Review Focus 5: two readings of one job more than 1.25x apart repeat the job; after 2 repeats, the third such
    pair is a report to the owner with the three readings, and the stage gets no entry."""
    ok, wide = (1.0, 1.2), (1.0, 1.3)
    assert C.calibration_verdict([ok]).action == "use"
    assert C.calibration_verdict([wide]).action == "repeat"
    assert C.calibration_verdict([wide, wide]).action == "repeat"
    third = C.calibration_verdict([wide, wide, wide])
    assert third.action == "report" and third.readings == (wide, wide, wide)
    assert C.calibration_verdict([wide, ok]).action == "use" and C.calibration_verdict([wide, ok]).ratio == 1.1


def test_a_measurement_job_calibrates_at_its_start_and_its_end():
    """The executor wraps a measurement job: one calibration before its stages, one after, and the record of both."""
    from scripts.hf_jobs.executor import run_measured

    order: list[str] = []
    readings = iter([C.CalibrationReading(288.0, 1.0), C.CalibrationReading(345.6, 1.2)])

    def calibrate():
        order.append("calibrate")
        return next(readings)

    def body():
        order.append("stages")
        return 0

    rc, record = run_measured(body, calibrate=calibrate)
    assert rc == 0 and order == ["calibrate", "stages", "calibrate"]
    assert record["start"]["host_ratio"] == 1.0 and record["end"]["host_ratio"] == 1.2
    assert record["host_ratio"] == pytest.approx(1.1) and record["verdict"] == "use"


def test_a_measurement_job_reports_its_start_reading_before_its_stages():
    """A job cancelled during its stages (the HPO, after its first trial) still leaves its start reading."""
    from scripts.hf_jobs.executor import run_measured

    order: list[str] = []
    readings = iter([C.CalibrationReading(288.0, 1.0), C.CalibrationReading(345.6, 1.2)])
    run_measured(
        lambda: order.append("stages") or 0,
        calibrate=lambda: next(readings),
        on_start=lambda reading: order.append(f"start {reading.host_ratio}"),
    )
    assert order == ["start 1.0", "stages"]


def test_calibration_spread_of_exactly_1_25_is_used():
    """Spec 8 b repeats a pair "more than 1.25x" apart; exactly 1.25x is used."""
    from scripts.hf_jobs.calibrate import calibration_verdict

    assert calibration_verdict([(1.0, 1.25)]).action == "use"
    assert calibration_verdict([(1.0, 1.2501)]).action == "repeat"


def test_calibration_fetches_only_the_pinned_commit(tmp_path):
    """Each reading fetches the pinned commit alone at depth 1, never a clone of the whole history (98
    jobs x 2 readings would pull about 41 GB from GitHub)."""
    pin = C.load_pin()
    rec = _Recorder()
    C.run_calibration(tmp_path / "w", source_root=_source(tmp_path / "src", pin.units), git=rec.git_call, run=rec.run)
    assert not any(call[0] == "clone" for call in rec.git)
    assert any(call[:4] == ["fetch", "--depth", "1", C.REPO_URL] and pin.commit in call for call in rec.git)
