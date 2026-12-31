"""Ledger engine, Task 2.2: claims with nonces and the nonce-guarded commit (§8 cases 4, 5)."""

import hashlib

import pytest

from ledger_helpers import df, dinput, finding, ledger_with, view
from memory_check import (
    EPSILON,
    Claim,
    CorruptState,
    FileEntry,
    Holder,
    Ledger,
    Runtime,
    _pid_exists,
    claim_fresh,
    claim_live,
    claim_owed,
    commit_judged,
    decide,
    ledger_path,
    load_state,
    place_claim,
    release_claim,
)

H1, H2 = Holder(101, "s1", "main", 1000.0), Holder(202, "s1", "main", 1050.0)
alive = lambda pid: True  # noqa: E731
dead = lambda pid: False  # noqa: E731


def test_second_claim_on_same_hash_refused_while_live():
    e = FileEntry()
    assert place_claim(e, "h1", H1, 10.0, alive) and place_claim(e, "h1", H2, 10.0, alive) is None
    assert e.claim.pid == 101


def test_claim_records_holder_and_fresh_nonce():
    e = FileEntry()
    c = place_claim(e, "h1", H1, 10.0, alive, nonce=lambda: "n1")
    assert c == Claim("h1", "n1", 101, "s1", "main", 1000.0) and e.claim == c


def test_nonces_differ_between_claims():
    e = FileEntry()
    c1 = place_claim(e, "h1", H1, 10.0, alive)
    c2 = place_claim(e, "h1", H1, 11.0, alive)
    assert c1.nonce != c2.nonce and e.claim == c2


def test_claim_dies_with_pid_and_by_expiry_on_pid_reuse():
    e = FileEntry()
    place_claim(e, "h1", H1, 10.0, alive)
    assert place_claim(e, "h1", H2, 10.0, lambda pid: pid != 101)  # pid gone
    e2 = FileEntry()
    place_claim(e2, "h1", H1, 10.0, alive)
    assert place_claim(e2, "h1", H2, 1000.0 + EPSILON + 0.1, alive)  # pid reused, expired


def test_claim_live_boundaries():
    c = Claim("h1", "n", 101, "s1", "main", 1000.0)
    assert claim_live(c, 1000.0 + EPSILON - 0.01, alive)
    assert not claim_live(c, 1000.0 + EPSILON, alive)
    assert not claim_live(c, 10.0, dead)


def test_reclaim_by_same_process_keeps_expires():
    e = FileEntry()
    place_claim(e, "h1", H1, 10.0, alive)
    later = Holder(101, "s1", "main", 9999.0)
    assert place_claim(e, "h2", later, 20.0, alive).expires == 1000.0


def test_reclaim_same_hash_by_same_process_keeps_expires():
    e = FileEntry()
    place_claim(e, "h1", H1, 10.0, alive)
    assert place_claim(e, "h1", Holder(101, "s1", "main", 9999.0), 20.0, alive).expires == 1000.0


def test_reused_pid_after_expiry_gets_its_own_expires():
    # Same pid, but the old claim expired: a different process now has that pid, so
    # inheriting the old (past) expiry would make its fresh claim dead on arrival.
    e = FileEntry()
    place_claim(e, "h1", H1, 10.0, alive)
    new = Holder(101, "s9", "main", 5000.0)
    assert place_claim(e, "h1", new, 1000.0 + EPSILON + 1.0, alive).expires == 5000.0


def test_claim_on_other_hash_is_replaced():
    e = FileEntry()
    place_claim(e, "h1", H1, 10.0, alive)
    assert place_claim(e, "h2", H2, 10.0, alive).hash == "h2"


def test_release_needs_matching_nonce():
    e = FileEntry()
    c = place_claim(e, "h1", H1, 10.0, alive)
    release_claim(e, "not-mine")
    assert e.claim == c
    release_claim(e, c.nonce)
    assert e.claim is None
    release_claim(e, c.nonce)  # releasing again is harmless
    assert e.claim is None


def test_commit_only_with_own_nonce_on_claimed_hash():  # F2
    e = FileEntry()
    c1 = place_claim(e, "h1", H1, 10.0, alive)
    c2 = place_claim(e, "h2", H2, 11.0, alive)  # file moved to h2
    assert not commit_judged(e, c1.nonce, df("a.md", "h1"), 12.0, False, False, [])
    assert commit_judged(e, c2.nonce, df("a.md", "h2"), 12.0, False, False, []) and e.claim is None


def test_commit_refused_when_bytes_hash_differs_from_claim():
    e = FileEntry()
    c = place_claim(e, "h1", H1, 10.0, alive)
    assert not commit_judged(e, c.nonce, df("a.md", "h2"), 12.0, False, False, [])
    assert e.judged is None and e.claim == c  # the caller decides what to do with its claim


def test_commit_refused_after_release():
    e = FileEntry()
    c = place_claim(e, "h1", H1, 10.0, alive)
    release_claim(e, c.nonce)
    assert not commit_judged(e, c.nonce, df("a.md", "h1"), 12.0, False, False, [])
    assert e.judged is None


def test_commit_records_judged_and_findings():
    e = FileEntry(fails=2, fails_hash="h1")
    c = place_claim(e, "h1", H1, 10.0, alive)
    f = finding("k1", "h1")
    assert commit_judged(e, c.nonce, df("a.md", "h1", mtime=7.0, size=3), 12.0, True, False, [f])
    assert (e.judged.hash, e.judged.at, e.judged.no_excerpt, e.findings, e.fails) == ("h1", 12.0, True, [f], 0)


def test_decide_routes_live_foreign_claim_to_claimed_elsewhere():
    led = Ledger("/m", {"a.md": FileEntry(claim=Claim("h1", "n", 999, "s2", "main", 1e12))})
    d = decide(dinput(view("touched", [df("a.md", "h1")], led), pid_exists=alive))
    assert d.owed == [] and [o.name for o in d.claimed_elsewhere] == ["a.md"]


@pytest.mark.parametrize("claim,pid_exists,kwargs", [
    (Claim("h1", "n", 999, "s2", "main", 1e12), dead, {}),                     # holder gone
    (Claim("h1", "n", 999, "s2", "main", 10.0), alive, {"now": 1000.0}),      # expired
    (Claim("h0", "n", 999, "s2", "main", 1e12), alive, {}),                   # other hash
    (Claim("h1", "n", 999, "s2", "main", 1e12), alive, {"pid": 999}),         # this process's own
])
def test_decide_owes_file_when_claim_does_not_cover_it(claim, pid_exists, kwargs):
    led = Ledger("/m", {"a.md": FileEntry(claim=claim)})
    d = decide(dinput(view("touched", [df("a.md", "h1")], led), pid_exists=pid_exists, **kwargs))
    assert [o.name for o in d.owed] == ["a.md"] and d.claimed_elsewhere == []


def test_claim_does_not_change_an_untouched_folder_s_unclaimed_log():
    claim = Claim("h1", "n", 999, "s2", "main", 1e12)
    led = Ledger("/m", {"a.md": FileEntry(claim=claim)})
    d = decide(dinput(view("home", [df("a.md", "h1")], led), pid_exists=alive))
    assert d.claimed_elsewhere == [] and d.unclaimed == [("/m", "a.md", "h1")]


def test_claimed_elsewhere_alone_is_noop_but_listed():
    led = Ledger("/m", {"a.md": FileEntry(claim=Claim("h1", "n", 999, "s2", "main", 1e12))})
    d = decide(dinput(view("touched", [df("a.md", "h1")], led), pid_exists=alive))
    assert d.is_noop and d.claimed_elsewhere


def test_commit_refused_with_right_hash_but_wrong_nonce():  # review of PR 2, N1
    # A's claim expired, B took over the same version; A's late result must not land.
    e = FileEntry()
    a = place_claim(e, "h1", H1, 10.0, alive)
    b = place_claim(e, "h1", H2, 1000.0 + EPSILON, alive)
    assert b is not None and a.nonce != b.nonce
    assert not commit_judged(e, a.nonce, df("a.md", "h1"), 1003.0, False, False, [])
    assert e.judged is None and e.claim == b


@pytest.mark.parametrize("pid", [0, -5, 2**31, 2**40])
def test_claim_with_impossible_pid_is_corrupt(pid):  # review of PR 2, S3
    d = Claim("h1", "n", 101, "s1", "main", 1000.0).to_json()
    d["pid"] = pid
    with pytest.raises(CorruptState):
        Claim.from_json(d)


def test_corrupt_claim_is_read_as_no_claim():  # review of PR 2, S3
    d = FileEntry(claim=Claim("h1", "n", 101, "s1", "main", 1000.0), fails=1).to_json()
    d["claim"]["pid"] = 2**31
    e = FileEntry.from_json(d)
    assert e.claim is None and e.fails == 1


def test_claim_live_with_out_of_range_pid_is_false():  # review of PR 2, S3
    assert not claim_live(Claim("h1", "n", 2**31, "s1", "main", 1e12), 10.0, _pid_exists)


# ---- claim_fresh: claiming the version on disk, under the lock (review of PR 2, S1) ----

def mem_file(tmp_path, text="v1"):
    """A memory folder holding a.md with ``text``; returns (folder, hash)."""
    (tmp_path / "a.md").write_text(text)
    return tmp_path, hashlib.sha256(text.encode()).hexdigest()


def test_claim_fresh_does_not_evict_live_claim_on_current_version(tmp_path):
    folder, h2 = mem_file(tmp_path, "v2")
    led = Ledger(str(folder), {})
    b = place_claim(led.files.setdefault("a.md", FileEntry()), h2, H2, 10.0, alive)
    # A's lock-free pass saw an older version; claim_fresh ignores that and hashes now.
    out = claim_fresh(led, folder, "a.md", H1, 11.0, alive)
    assert (out.status, out.disk.hash, out.claim) == ("claimed_elsewhere", h2, None)
    assert led.files["a.md"].claim == b


def test_claim_fresh_claims_disk_hash(tmp_path):
    folder, h1 = mem_file(tmp_path)
    led = Ledger(str(folder), {})
    out = claim_fresh(led, folder, "a.md", H1, 10.0, alive)
    assert out.status == "claimed" and out.claim.hash == h1 and led.files["a.md"].claim == out.claim


def test_claim_fresh_replaces_claim_on_old_version(tmp_path):
    folder, h2 = mem_file(tmp_path, "v2")
    led = Ledger(str(folder), {"a.md": FileEntry(claim=Claim("h-old", "n", 202, "s2", "main", 1e12))})
    out = claim_fresh(led, folder, "a.md", H1, 10.0, alive)
    assert out.status == "claimed" and led.files["a.md"].claim.hash == h2


def test_claim_fresh_settled_version_not_claimed(tmp_path):
    folder, h1 = mem_file(tmp_path)
    led = ledger_with("a.md", "judged", h1, folder=str(folder))
    out = claim_fresh(led, folder, "a.md", H1, 10.0, alive)
    assert out.status == "settled" and led.files["a.md"].claim is None


def test_claim_fresh_uses_the_callers_settled_rule(tmp_path):
    folder, h1 = mem_file(tmp_path)
    led = ledger_with("a.md", "baseline", h1, folder=str(folder))
    # e.g. the binding rule (Task 3.3): this session may have written it, so the baseline doesn't bind.
    out = claim_fresh(led, folder, "a.md", H1, 10.0, alive, settled=lambda e, d: False)
    assert out.status == "claimed"


def test_claim_fresh_gone_and_unreadable_create_nothing(tmp_path):
    led = Ledger(str(tmp_path), {})
    assert claim_fresh(led, tmp_path, "a.md", H1, 10.0, alive).status == "gone"
    (tmp_path / "loop.md").symlink_to(tmp_path / "loop.md")
    assert claim_fresh(led, tmp_path, "loop.md", H1, 10.0, alive).status == "unreadable"
    assert led.files == {}


def test_claim_owed_one_lock_hold_saves_claims(tmp_path):
    folder = tmp_path / "mem"
    folder.mkdir()
    (folder / "a.md").write_text("a")
    (folder / "b.md").write_text("b")
    out = claim_owed(tmp_path / "state", folder, ["a.md", "b.md", "c.md"], H1, Runtime())
    assert {n: o.status for n, o in out.items()} == {"a.md": "claimed", "b.md": "claimed", "c.md": "gone"}
    saved = Ledger.from_json(load_state(ledger_path(tmp_path / "state", folder)))
    assert {n: e.claim.nonce for n, e in saved.files.items()} == {n: out[n].claim.nonce for n in ("a.md", "b.md")}
