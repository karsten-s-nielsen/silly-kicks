"""The materialized corpus must contain everything the trainer needs, not just the frames.

Two halves. `assert_frames_parity` protects the WRITE path: if the parquet round-trip drifts a
schema, dtype or value, the trainer fits on different data than the established pipeline produces.
(It cannot protect the PARSE -- this driver and `_loader_pining_to_cache.py` share one
`load_matches`, so the design note claiming "the established input comes from a different pipeline"
was wrong.)

`collect_home_team_map` protects the INPUT SET: `train_ghost_gk.py` needs a home-team mapping and
per-game actions, neither of which a `for_each` generation carries -- flat shards have no `meta.json`
sibling. Missing them, the trainer either exits 1 or silently fits on a shorter corpus.
"""

from __future__ import annotations

import json
import sys

import pandas as pd
import pytest

import scripts.materialize_tc3_frames as M
from scripts import _loader_pining as LP
from scripts._driver import shard_path
from scripts._driver_sources import stems_sha256
from scripts._item_outcome import ItemExcluded, Load
from scripts.materialize_tc3_frames import assert_frames_parity, collect_home_team_map


def _frame(**over) -> pd.DataFrame:
    base = pd.DataFrame(
        {
            "game_id": [1, 1],
            "period_id": [1, 1],
            "frame_id": [1, 2],
            "player_id": ["a", "b"],
            "x": [1.0, 2.0],
            "y": [3.0, 4.0],
            "team_id": ["H", "A"],
            "vx": [0.5, 0.6],
        }
    )
    for k, v in over.items():
        base[k] = v
    return base


def test_identical_frames_pass():
    assert_frames_parity(_frame(), _frame(), match_id="m1")


def test_missing_column_is_rejected():
    with pytest.raises(AssertionError, match="column"):
        assert_frames_parity(_frame().drop(columns=["team_id"]), _frame(), match_id="m1")


def test_row_count_mismatch_is_rejected():
    with pytest.raises(AssertionError, match="row count"):
        assert_frames_parity(_frame().iloc[:1], _frame(), match_id="m1")


def test_dtype_drift_is_rejected():
    with pytest.raises(AssertionError, match="dtype"):
        assert_frames_parity(_frame(x=[1, 2]), _frame(), match_id="m1")


def test_value_drift_is_rejected():
    """Compare CONTENT, not just shape -- a schema-equal frame with different coordinates is
    exactly the silent-skew case."""
    with pytest.raises(AssertionError, match="checksum"):
        assert_frames_parity(_frame(x=[1.5, 2.0]), _frame(), match_id="m1")


def test_NON_KEY_value_drift_is_also_rejected():
    """Measured defect in the first draft: hashing only the identity columns let `vx` drift from
    0.5 to 99.0 undetected. Ghost's extractor consumes velocity and so does `infer_ball_carrier`,
    so a positions-right / velocities-wrong parse is precisely the silent skew this gate names."""
    with pytest.raises(AssertionError, match="checksum"):
        assert_frames_parity(_frame(vx=[99.0, 0.6]), _frame(), match_id="m1")


def test_negative_zero_does_not_trip_a_spurious_failure():
    """`-0.0` and `0.0` hash differently unless normalised. Negative zero is reachable via the
    velocity NEGATION (`-vx` where `vx == 0.0`), and the corpus driver treats a parity failure as
    STOP -- so this would cost a corpus pass to diagnose."""
    assert_frames_parity(_frame(x=[-0.0, 2.0]), _frame(x=[0.0, 2.0]), match_id="m1")


def _sidecar(home_dir, stem: str, *, home: str, game_ids: list[str]) -> None:
    home_dir.mkdir(parents=True, exist_ok=True)
    (home_dir / f"{stem}.json").write_text(json.dumps({"home_team_id": home, "game_ids": game_ids}))


def test_home_map_is_keyed_by_game_id_not_match_id(tmp_path):
    """SkillCorner's `game_id` is a kloppy hash unrelated to its match id, and the trainer looks up
    `home_team_map.get(str(game_id))`. Keying by the match id would miss every SkillCorner game
    while looking populated."""
    home = tmp_path / "_home"
    _sidecar(home, "skillcorner__1886347", home="55", game_ids=["a1b2c3hash"])
    assert collect_home_team_map(home, [("skillcorner", "1886347")]) == {"a1b2c3hash": "55"}


def test_a_match_contributing_several_game_ids_maps_all_of_them(tmp_path):
    home = tmp_path / "_home"
    _sidecar(home, "gradientsports__10502", home="7", game_ids=["g1", "g2"])
    assert collect_home_team_map(home, [("gradientsports", "10502")]) == {"g1": "7", "g2": "7"}


def test_a_missing_sidecar_RAISES_rather_than_yielding_a_short_map(tmp_path):
    """The failure this prevents is quiet: `for_each` resumes by skipping items whose SHARD exists,
    so a generation written before the side artifacts has shards and no sidecars. Returning the
    partial map would let the trainer print `SKIP game <id>` per game and fit on a SHORTER corpus
    while reporting success."""
    home = tmp_path / "_home"
    _sidecar(home, "skillcorner__1", home="55", game_ids=["g1"])
    with pytest.raises(SystemExit, match="no home-team sidecar"):
        collect_home_team_map(home, [("skillcorner", "1"), ("skillcorner", "2")])


def test_the_missing_sidecar_guard_is_not_vacuous(tmp_path):
    """Companion to the test above: the same two keys pass once BOTH sidecars exist, so the raise
    is caused by absence and not by the shape of the call."""
    home = tmp_path / "_home"
    _sidecar(home, "skillcorner__1", home="55", game_ids=["g1"])
    _sidecar(home, "skillcorner__2", home="66", game_ids=["g2"])
    assert collect_home_team_map(home, [("skillcorner", "1"), ("skillcorner", "2")]) == {"g1": "55", "g2": "66"}


def test_duplicate_identity_rows_are_order_insensitive():
    """Two rows tying on every identity column but differing on `vx` must hash the same regardless
    of order. They did not, until the sort key was widened to ALL columns -- and GS duplicate frames
    make this reachable, at the same spurious-STOP cost as negative zero."""
    dup = _frame()
    dup["frame_id"] = [1, 1]
    dup["player_id"] = ["a", "a"]
    dup["x"] = [1.0, 1.0]
    dup["y"] = [3.0, 3.0]
    dup["team_id"] = ["H", "H"]
    dup["vx"] = [0.5, 9.9]
    assert_frames_parity(dup, dup.iloc[::-1].reset_index(drop=True), match_id="m1")


def test_the_missing_sidecar_message_reports_the_real_corpus_size(tmp_path):
    """Regression: `keys` was consumed by the loop and then re-listed for the message, so a
    GENERATOR reported "N of 0 shards" -- a diagnostic that misstates the corpus size at exactly the
    moment someone is working out what went missing."""
    home = tmp_path / "_home"
    _sidecar(home, "skillcorner__1", home="55", game_ids=["g1"])
    keys = iter([("skillcorner", "1"), ("skillcorner", "2"), ("skillcorner", "3")])
    with pytest.raises(SystemExit, match="2 of 3 shards"):
        collect_home_team_map(home, keys)


def test_match_ids_json_constrains_corpus_and_keys_generation(tmp_path, monkeypatch):
    """TF-65 C2: --match-ids-json loads a {provider:[ids]} roster, threads it to pining_source
    (constraining the corpus to the F1b 179), and keys a distinct generation via a roster_sha in
    token_inputs. Without the flag, no roster_sha (the full-catalog generation)."""
    captured: dict = {}

    def fake_pining_source(providers, *, match_ids=None, max_per_provider=None, cache_dir=None, **kw):
        captured["match_ids"] = match_ids
        return [], Load(lambda ref: None, LP.FRAMES_FORM)

    class _StopError(Exception):
        pass

    def fake_for_each(refs, **kw):
        captured["token_inputs"] = kw.get("token_inputs")
        raise _StopError

    monkeypatch.setattr(LP, "pining_source", fake_pining_source)
    monkeypatch.setattr(LP, "resolve_cache_dir", lambda d: d)
    monkeypatch.setattr(M, "for_each", fake_for_each)
    monkeypatch.setattr(M, "git_provenance", lambda: {"commit": "deadbeef", "tree_dirty": False})
    monkeypatch.setattr(M, "require_clean_tree", lambda prov, allow_dirty=False: None)

    roster = {"gradientsports": ["10502"], "skillcorner": ["1021404"]}
    rp = tmp_path / "roster.json"
    rp.write_text(json.dumps(roster))

    base = [
        "materialize_tc3_frames.py",
        "--cache-dir",
        str(tmp_path),
        "--out",
        str(tmp_path / "o"),
        "--providers",
        "gradientsports",
        "skillcorner",
    ]
    monkeypatch.setattr(sys, "argv", [*base, "--match-ids-json", str(rp)])
    with pytest.raises(_StopError):
        M.main()
    assert captured["match_ids"] == roster
    assert "roster_sha" in captured["token_inputs"]
    sha_with = captured["token_inputs"]["roster_sha"]

    captured.clear()
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(_StopError):
        M.main()
    assert captured["match_ids"] is None
    assert "roster_sha" not in captured["token_inputs"]

    # a different roster -> a different generation key
    roster2 = {"gradientsports": ["10503"]}
    rp2 = tmp_path / "roster2.json"
    rp2.write_text(json.dumps(roster2))
    captured.clear()
    monkeypatch.setattr(sys, "argv", [*base, "--match-ids-json", str(rp2)])
    with pytest.raises(_StopError):
        M.main()
    assert captured["token_inputs"]["roster_sha"] != sha_with


# ---- a named data set, and the work in parts --------------------------------------------------------------------

GIB = 1024**3
LISTED = {"alpha": ["1", "2"], "beta": ["1"]}  # two providers share a match id
KEYS = {("alpha", "1"), ("alpha", "2"), ("beta", "1")}


def _lock_entry(*stems):
    return {"units": [{"stem": s} for s in stems]}


@pytest.fixture
def writer(tmp_path, monkeypatch):
    """The writer over three made matches. A call runs it and gives the keys that it loaded."""
    from scripts.hf_jobs import datasets

    lock = {
        "a": _lock_entry("alpha__1", "beta__1"),
        "b": _lock_entry("alpha__2", "alpha__1"),
        "old": _lock_entry("beta-1"),
    }
    state = {"commit": "c" * 40, "dirty": False, "left_out": set(), "loaded": [], "token": [], "match_ids": []}

    def load(ref):
        state["loaded"].append(ref.key)
        if ref.key in state["left_out"]:
            raise ItemExcluded("a gate", details={})
        game = f"{ref.provider}-{ref.match_id}"
        frames = pd.DataFrame({"game_id": [game], "x": [1.0]})
        return LP.LoadedMatch(ref.provider, ref.match_id, pd.DataFrame({"game_id": [game]}), frames, "home", None, None)

    def source(providers, *, match_ids=None, max_per_provider=None, cache_dir=None):
        state["match_ids"].append(match_ids)
        refs = [LP.MatchRef(p, m) for p in providers for m in (match_ids or LISTED)[p]]
        return refs, Load(load, LP.FRAMES_FORM)

    real = M.for_each

    def for_each(refs, **kw):
        state["token"].append(kw["token_inputs"])
        return real(refs, **kw)

    monkeypatch.setattr(datasets, "locked", lambda name: lock[name])
    monkeypatch.setattr(LP, "pining_source", source)
    monkeypatch.setattr(M, "for_each", for_each)
    monkeypatch.setattr(M, "git_provenance", lambda: {"commit": state["commit"], "dirty": state["dirty"]})
    monkeypatch.setattr(M, "require_clean_tree", lambda prov, allow_dirty=False: None)

    def run(*args):
        state["loaded"].clear()
        M.main(["--cache-dir", str(tmp_path / "raw"), "--out", str(tmp_path / "out"), *args])
        return list(state["loaded"])

    run.out, run.state = tmp_path / "out", state
    return run


def _roster(tmp_path, ids):
    p = tmp_path / "roster.json"
    p.write_text(json.dumps(ids), encoding="utf-8")
    return ["--match-ids-json", str(p), "--providers", *ids]


def test_a_dataset_gives_the_list_and_the_generation_of_the_same_roster(writer, tmp_path):
    assert M.dataset_match_ids(["a", "b"]) == {"alpha": ["1", "2"], "beta": ["1"]}
    assert M.dataset_match_ids(["old"]) == {"beta": ["1"]}  # a staged name with one dash
    writer("--dataset", "a", "b")
    writer(*_roster(tmp_path, {"beta": ["1"], "alpha": ["2", "1"]}))
    by_name, by_file = writer.state["token"]
    assert by_name == by_file and "roster_sha" in by_name
    lists = [{p: sorted(ids) for p, ids in m.items()} for m in writer.state["match_ids"]]
    assert lists[0] == lists[1] == {"alpha": ["1", "2"], "beta": ["1"]}


def test_the_parts_take_each_match_once_and_fill_one_generation(writer):
    parts = [writer("--dataset", "a", "b", "--worker", f"{i}of2") for i in range(2)]
    assert sorted([*parts[0], *parts[1]]) == sorted(KEYS) and all(parts)
    assert writer("--dataset", "a", "b") == []  # the last pass finds each of them
    first, second, last = writer.state["token"]
    assert first == second == last
    assert len(list((writer.out / "shards").iterdir())) == 1


def test_a_worker_writes_no_home_map_and_no_manifest(writer):
    writer("--dataset", "a", "b", "--worker", "0of1")
    assert not (writer.out / "home_teams.json").exists() and not (writer.out / "manifest_all.json").exists()


def test_the_last_pass_makes_a_match_that_a_worker_missed(writer):
    done = writer("--dataset", "a", "b", "--worker", "0of2")
    assert set(writer("--dataset", "a", "b")) == KEYS - set(done) != set()
    assert len(json.loads((writer.out / "home_teams.json").read_text(encoding="utf-8"))) == 3
    manifest = json.loads((writer.out / "manifest_all.json").read_text(encoding="utf-8"))
    assert manifest["stems_sha256"] == stems_sha256(["beta__1", "alpha__2", "alpha__1"])


@pytest.mark.parametrize("by", ["name", "file"])
@pytest.mark.parametrize("why", ["left out by the reader", "not listed"])
def test_the_last_pass_refuses_a_match_with_no_files(writer, tmp_path, monkeypatch, why, by):
    if why == "not listed":
        listed = LP.pining_source

        def one_less(*args, **kwargs):
            refs, load = listed(*args, **kwargs)
            return refs[1:], load

        monkeypatch.setattr(LP, "pining_source", one_less)
    else:
        writer.state["left_out"] = {("alpha", "1")}
    with pytest.raises(SystemExit, match="1 of 3 matches") as stop:
        writer(*(["--dataset", "a", "b"] if by == "name" else _roster(tmp_path, LISTED)))
    assert "alpha" not in str(stop.value)  # counts, and no match
    assert not (writer.out / "home_teams.json").exists() and not (writer.out / "manifest_all.json").exists()


@pytest.mark.parametrize("field, value", [("commit", "f" * 40), ("dirty", True)])
def test_a_folder_of_two_commits_or_of_an_unclean_tree_is_refused(writer, field, value):
    now, writer.state[field] = writer.state[field], value
    writer("--dataset", "a", "b", "--worker", "0of2")
    writer.state[field] = now
    with pytest.raises(SystemExit, match="another commit or another state of the tree"):
        writer("--dataset", "a", "b")
    assert not (writer.out / "home_teams.json").exists() and not (writer.out / "manifest_all.json").exists()


def test_two_matches_with_one_home_key_are_refused(tmp_path):
    home = tmp_path / "_home"
    _sidecar(home, "alpha__1", home="55", game_ids=["g1"])
    _sidecar(home, "beta__1", home="55", game_ids=["g1"])
    with pytest.raises(SystemExit, match="one home key"):
        collect_home_team_map(home, [("alpha", "1"), ("beta", "1")])


@pytest.mark.parametrize("bad", ["3of3", "-1of3", "1", "aofb", "0of0"])
def test_a_bad_part_is_refused(writer, bad):
    with pytest.raises(SystemExit):
        writer("--dataset", "a", f"--worker={bad}")
    assert writer.state["token"] == []


@pytest.mark.parametrize(
    "other",
    [
        ["--match-ids-json", "r.json"],
        ["--max-per-provider", "1"],
        ["--providers", "alpha"],
        ["--workers", "2", "--worker", "0of2"],
        ["--workers", "0"],
    ],
)
def test_options_that_do_not_go_together_are_refused(writer, other):
    with pytest.raises(SystemExit):
        writer("--dataset", "a", *other)
    assert writer.state["token"] == []


def test_without_a_dataset_the_providers_are_needed(writer):
    with pytest.raises(SystemExit):
        writer()
    assert writer.state["token"] == []


@pytest.mark.parametrize("free_gib, parts", [(114.2, 10), (110, 10), (109.9, 9), (31, 2), (12, 1)])
def test_the_number_of_parts_is_the_number_of_workers_that_run_at_a_time(free_gib, parts, tmp_path, monkeypatch):
    from scripts import _parallel_launch as launcher

    free, alive, most = int(free_gib * GIB), set(), []
    assert M.parts_that_fit(10, available=free, nproc=20) == parts

    class Process:
        returncode = 0

        def __init__(self, argv, **_kw):
            self.name = argv[-1]
            alive.add(self.name)
            most.append(len(alive))

        def poll(self):
            alive.discard(self.name)
            return 0

    monkeypatch.setattr(launcher.subprocess, "Popen", Process)
    monkeypatch.setattr(launcher, "available_ram_bytes", lambda: free - GIB)  # other programs took some since then
    subsets = {f"{i}of{parts}": [str(i)] for i in range(parts)}
    M.run_parts(subsets, ["x", "{worker}"], tmp_path, lambda i: tmp_path / i, "none")
    assert max(most) == parts


def test_workers_start_each_part_and_one_last_pass(writer, monkeypatch):
    started = []
    monkeypatch.setattr("scripts._parallel_launch.available_ram_bytes", lambda: 45 * GIB)  # of three
    monkeypatch.setattr("scripts._parallel_launch.available_cpus", lambda: 20)
    monkeypatch.setattr(M, "detect_backend", lambda: "none")

    def run_parts(subsets, command, shard_root, done_marker, backend):
        started.extend(subsets)
        assert sorted(k for part in subsets.values() for k in part) == sorted("__".join(k) for k in KEYS)

    monkeypatch.setattr(M, "run_parts", run_parts)
    assert sorted(writer("--dataset", "a", "b", "--workers", "10")) == sorted(KEYS)
    assert started == ["0of3", "1of3", "2of3"] and len(writer.state["token"]) == 1  # one pass in this process


#: A worker in a process of its own, on made matches. The first start of one part writes the small file of a match
#: and dies before the frames.
_WORKER = """
import json, pathlib, sys
import pandas as pd
import scripts.materialize_tc3_frames as M
from scripts import _loader_pining as LP
from scripts._item_outcome import Load
M.git_provenance = lambda: {"commit": "c" * 40, "dirty": False}
M.require_clean_tree = lambda prov, allow_dirty=False: None
part, out, args = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3:]
died = out / f"died_{part}"
def load(ref):
    game = f"{ref.provider}-{ref.match_id}"
    if part == "0of2" and not died.exists():
        (out / "_home").mkdir(parents=True, exist_ok=True)
        (out / "_home" / f"{ref.provider}__{ref.match_id}.json").write_text("{}")
        died.write_text("")
        sys.exit(1)
    actions, frames = pd.DataFrame({"game_id": [game]}), pd.DataFrame({"game_id": [game], "x": [1.0]})
    return LP.LoadedMatch(ref.provider, ref.match_id, actions, frames, "home", None, None)
def source(providers, *, match_ids=None, **_kw):
    return [LP.MatchRef(p, m) for p in providers for m in match_ids[p]], Load(load, LP.FRAMES_FORM)
LP.pining_source = source
M.main([*args, "--worker", part])
"""


@pytest.mark.slow  # three starts of Python with the library
def test_a_worker_that_died_starts_again_and_loses_no_match(writer, tmp_path, monkeypatch):
    script = tmp_path / "worker.py"
    script.write_text(_WORKER, encoding="utf-8")
    roster = _roster(tmp_path, LISTED)
    command = [sys.executable, str(script), "{worker}", str(writer.out)]
    command += ["--cache-dir", str(tmp_path / "raw"), "--out", str(writer.out), *roster]
    monkeypatch.setattr(M, "parts_that_fit", lambda most, **_kw: 2)
    monkeypatch.setattr(M, "detect_backend", lambda: "none")
    monkeypatch.setattr(M, "worker_command", lambda _args: command)
    monkeypatch.setenv("PYTHONPATH", str(M.pathlib.Path(M.__file__).resolve().parents[1]))
    monkeypatch.setattr("scripts._parallel_launch.available_ram_bytes", lambda: 60 * GIB)
    assert writer(*roster, "--workers", "2") == []  # the workers made all of them: the last pass loads none
    assert (writer.out / "died_0of2").exists()
    (gen,) = (writer.out / "shards").iterdir()
    assert all(shard_path(gen, k).is_file() for k in KEYS)
    assert len(json.loads((writer.out / "home_teams.json").read_text(encoding="utf-8"))) == 3


def test_the_command_of_a_worker_is_the_writer_itself():
    """The parser takes what a worker gets, and gives the same list and the same folder."""
    base = ["--cache-dir", "raw", "--out", "o", "--workers", "4"]
    for own in (
        ["--dataset", "a", "b"],
        ["--match-ids-json", "r.json", "--providers", "alpha", "beta", "--max-per-provider", "2", "--allow-dirty"],
    ):
        args = M.build_parser().parse_args([*base, *own])
        command = M.worker_command(args)
        assert command[:3] == [sys.executable, "-m", "scripts.materialize_tc3_frames"]
        again = M.build_parser().parse_args([a.replace("{worker}", "1of4") for a in command[3:]])
        assert again.worker == (1, 4) and again.workers is None
        same = ("cache_dir", "out", "dataset", "match_ids_json", "providers", "max_per_provider", "allow_dirty")
        assert [getattr(again, f) for f in same] == [getattr(args, f) for f in same]
