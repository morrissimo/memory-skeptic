"""Ledger engine, Task 1.1: state files, schema round trips and file versions."""

import hashlib
import os

import pytest

import memory_check
from ledger_helpers import boom
from memory_check import (
    LEDGER_SCHEMA,
    Claim,
    CorruptState,
    Ev,
    ExemptRec,
    FileEntry,
    JudgedRec,
    Ledger,
    SessionRec,
    StoredFinding,
    TouchedFolder,
    VersionRec,
    file_version,
    hash8,
    ledger_path,
    list_folder,
    load_state,
    lock_for,
    quarantine,
    save_state,
    session_path,
)


def test_ledger_round_trip(tmp_path):
    f = StoredFinding(key="k", hash="h", source="haiku", body={"file": "a.md", "problem": "p"},
                      delivery="pending", owner_session="s1", owner_agent="main", raised_at=1.0)
    led = Ledger(folder="/m", files={"a.md": FileEntry(
        judged=JudgedRec(hash="h", mtime=1.0, size=3, at=2.0, no_excerpt=True, partial=False),
        findings=[f], evidence=[Ev("/t.jsonl", 5.0)])})
    save_state(tmp_path / "l.json", led.to_json())
    assert Ledger.from_json(load_state(tmp_path / "l.json")) == led


def test_full_ledger_round_trip_every_field(tmp_path):
    f = StoredFinding(key="k", hash="h", source="hook", body={"file": "a.md"}, delivery="issued",
                      owner_session="s1", owner_agent="ag1", raised_at=1.0, id="abcd",
                      issued_at=2.0, via_subagent="ag1")
    entry = FileEntry(
        baseline=VersionRec("h0", 1.0, 2),
        exempt=ExemptRec(hash="h1", mtime=2.0, size=3, agent="ag1"),
        judged=JudgedRec(hash="h", mtime=3.0, size=4, at=5.0, no_excerpt=False, partial=True),
        findings=[f],
        claim=Claim(hash="h", nonce="n", pid=42, session="s1", agent="main", expires=9.5),
        evidence=[Ev("/t.jsonl", 5.0, "ag1")],
        fails=2, fails_hash="h", unclaimed_logged="h", deferred_logged="h0",
    )
    led = Ledger(folder="/m", files={"a.md": entry, "b.md": FileEntry()})
    save_state(tmp_path / "l.json", led.to_json())
    assert Ledger.from_json(load_state(tmp_path / "l.json")) == led
    assert led.schema == LEDGER_SCHEMA


def test_session_record_round_trip(tmp_path):
    rec = SessionRec(session="s1", agent="main", wakes=3, offset=120, anchor="abc", first_ts=7.0,
                     touched={"/m": TouchedFolder(folder_ev=[Ev("/t.jsonl", 1.0)],
                                                  file_ev={"a.md": [Ev("/t.jsonl", 2.0, "ag1")]})})
    save_state(tmp_path / "s.json", rec.to_json())
    assert SessionRec.from_json(load_state(tmp_path / "s.json")) == rec


def test_mutable_defaults_are_not_shared():
    a, b = FileEntry(), FileEntry()
    a.findings.append("x")  # type: ignore[arg-type]
    assert b.findings == [] and TouchedFolder().file_ev == {} and SessionRec("s", "main").touched == {}


def test_int_written_where_float_expected_is_accepted():
    assert VersionRec.from_json({"hash": "h", "mtime": 5, "size": 1}) == VersionRec("h", 5.0, 1)


@pytest.mark.parametrize("bad", [
    {"hash": "h", "mtime": "5", "size": 1},          # wrong type
    {"hash": "h", "mtime": 5.0},                       # missing field
    {"hash": "h", "mtime": 5.0, "size": True},         # bool is not an int
    [],                                                # not a dict
])
def test_wrong_shape_raises_corrupt_state(bad):
    with pytest.raises(CorruptState):
        VersionRec.from_json(bad)


@pytest.mark.parametrize("field,value", [("source", "other"), ("delivery", "sent"), ("body", {"a": 1})])
def test_finding_enums_and_body_checked(field, value):
    d = StoredFinding(key="k", hash="h", source="haiku", body={}, delivery="pending",
                      owner_session="s", owner_agent="main", raised_at=1.0).to_json()
    d[field] = value
    with pytest.raises(CorruptState):
        StoredFinding.from_json(d)


def test_nested_corruption_raises():
    with pytest.raises(CorruptState):
        Ledger.from_json({"schema": LEDGER_SCHEMA, "folder": "/m", "files": {"a.md": {"fails": "x"}}})


def test_state_file_is_owner_only(tmp_path):
    save_state(tmp_path / "x.json", {"a": 1})
    assert (tmp_path / "x.json").stat().st_mode & 0o777 == 0o600


def test_state_folder_created_owner_only(tmp_path):
    save_state(tmp_path / "state" / "x.json", {"a": 1})
    assert (tmp_path / "state").stat().st_mode & 0o777 == 0o700


def test_existing_state_folder_tightened_to_owner_only(tmp_path):  # review nit N3
    state = tmp_path / "state"
    state.mkdir(mode=0o755)
    state.chmod(0o755)
    save_state(state / "x.json", {"a": 1})
    assert state.stat().st_mode & 0o777 == 0o700


def test_deeply_nested_json_is_corrupt(tmp_path):  # review nit N5
    p = tmp_path / "ledger-x.json"
    p.write_text("[" * 100_000 + "]" * 100_000)
    with pytest.raises(CorruptState):
        load_state(p)


def test_failed_save_leaves_old_file_and_no_temp(tmp_path, monkeypatch):
    p = tmp_path / "x.json"
    save_state(p, {"v": 1})
    monkeypatch.setattr(memory_check.json, "dump", boom)
    with pytest.raises(RuntimeError):
        save_state(p, {"v": 2})
    assert load_state(p) == {"v": 1} and [q.name for q in tmp_path.iterdir()] == ["x.json"]


def test_missing_state_is_none(tmp_path):
    assert load_state(tmp_path / "nope.json") is None


@pytest.mark.parametrize("text", ["{not json", "[]", '{"schema": 99, "folder": "/m", "files": {}}'])
def test_corrupt_state_raises_and_quarantines(tmp_path, text):
    p = tmp_path / "ledger-x.json"
    p.write_text(text)
    with pytest.raises(CorruptState):
        Ledger.from_json(load_state(p) or {})
    moved = quarantine(p, 5.9)
    assert moved.name == "ledger-x.json.corrupt-5" and not p.exists()


def test_ledger_path_same_through_symlink(tmp_path):  # Review Focus 2
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    assert ledger_path(tmp_path, real) == ledger_path(tmp_path, tmp_path / "link")


def test_ledger_path_shape(tmp_path):
    p = ledger_path(tmp_path, tmp_path)
    assert p.parent == tmp_path and p.name.startswith("ledger-") and len(p.name) == len("ledger-.json") + 16


def test_session_path_is_safe(tmp_path):
    assert session_path(tmp_path, "a/b", None).name == "session-a_b-main.json"
    assert session_path(tmp_path, "s", "ag.1").name == "session-s-ag_1.json"


def test_lock_for_and_hash8(tmp_path):
    assert lock_for(tmp_path / "ledger-ab.json") == tmp_path / "ledger-ab.lock"
    assert hash8("0123456789abcdef") == "01234567"


def test_file_version_hashes_bytes(tmp_path):
    f = tmp_path / "a.md"
    f.write_bytes(b"\xff\xfeok")
    v = file_version(f)
    assert v.hash == hashlib.sha256(b"\xff\xfeok").hexdigest() and v.size == 4 and v.name == "a.md"


def test_shortcut_reused_only_when_mtime_and_size_match(tmp_path):
    f = tmp_path / "a.md"
    f.write_text("abc")
    st = f.stat()
    assert file_version(f, VersionRec("cached", st.st_mtime, 3)).hash == "cached"
    assert file_version(f, VersionRec("cached", st.st_mtime, 4)).hash != "cached"
    assert file_version(f, VersionRec("cached", st.st_mtime + 1, 3)).hash != "cached"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can read mode-0 files")
def test_unreadable_file_has_no_hash(tmp_path):
    f = tmp_path / "a.md"
    f.write_text("x")
    f.chmod(0)
    try:
        assert file_version(f).hash is None
    finally:
        f.chmod(0o600)


def test_missing_file_has_no_hash(tmp_path):
    assert file_version(tmp_path / "gone.md").hash is None


def test_list_folder_direct_md_only(tmp_path):
    (tmp_path / "a.md").write_text("x")
    (tmp_path / "b.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.md").write_text("x")
    (tmp_path / "dir.md").mkdir()
    assert set(list_folder(tmp_path)) == {"a.md"}


def test_list_folder_looping_symlink_is_unreadable_and_others_listed(tmp_path):  # review S1
    (tmp_path / "a.md").write_text("x")
    (tmp_path / "loop.md").symlink_to(tmp_path / "loop.md")
    files = list_folder(tmp_path)
    assert set(files) == {"a.md", "loop.md"}
    assert files["loop.md"].hash is None and files["a.md"].hash is not None


def test_list_folder_missing_folder_is_empty(tmp_path):
    assert list_folder(tmp_path / "nope") == {}


def test_list_folder_uses_shortcuts(tmp_path):
    (tmp_path / "a.md").write_text("abc")
    st = (tmp_path / "a.md").stat()
    assert list_folder(tmp_path, {"a.md": VersionRec("cached", st.st_mtime, 3)})["a.md"].hash == "cached"
