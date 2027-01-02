"""Ledger engine, Task 1.2: the pure decision function."""

import pytest

import memory_check

from ledger_helpers import df, dinput, finding, ledger_with, view
from memory_check import (
    Decision,
    FileEntry,
    Ledger,
    OwedItem,
    StoredFinding,
    VersionRec,
    decide,
    is_settled,
    record_judged,
)


def test_unrecorded_file_in_touched_folder_is_owed():
    d = decide(dinput(view("touched", [df("a.md", "h1")], Ledger("/m", {}))))
    assert [(o.name, o.hash) for o in d.owed] == [("a.md", "h1")]


def test_owed_item_carries_version_and_no_excerpt_yet():
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=5.0, size=7)], Ledger("/m", {}))))
    assert d.owed == [OwedItem(folder="/m", name="a.md", hash="h1", mtime=5.0, size=7, excerpt=None)]
    assert not d.is_noop


@pytest.mark.parametrize("field", ["judged", "baseline", "exempt"])
def test_record_at_current_hash_settles(field):
    d = decide(dinput(view("touched", [df("a.md", "h1")], ledger_with("a.md", field, "h1"))))
    assert d.owed == [] and d.is_noop


def test_judged_old_hash_is_owed():
    d = decide(dinput(view("touched", [df("a.md", "h2")], ledger_with("a.md", "judged", "h1"))))
    assert [o.hash for o in d.owed] == ["h2"]


def test_first_sight_baselines_every_file():
    d = decide(dinput(view("touched", [df("a.md", "h1"), df("b.md", "h2")], None)))
    assert {n for _, n, _ in d.baseline_new} == {"a.md", "b.md"} and d.owed == []


def test_first_sight_baseline_records_version():
    d = decide(dinput(view("home", [df("a.md", "h1", mtime=3.0, size=9)], None)))
    assert d.baseline_new == [("/m", "a.md", VersionRec("h1", 3.0, 9))] and d.unclaimed == []


@pytest.mark.parametrize("role", ["home", "stat"])
def test_unsettled_in_untouched_folder_is_unclaimed_once(role):
    led = Ledger("/m", {"a.md": FileEntry(unclaimed_logged="h0")})
    assert decide(dinput(view(role, [df("a.md", "h1")], led))).unclaimed == [("/m", "a.md", "h1")]
    led.files["a.md"].unclaimed_logged = "h1"
    d = decide(dinput(view(role, [df("a.md", "h1")], led)))
    assert d.unclaimed == [] and d.owed == [] and d.is_noop


@pytest.mark.parametrize("role", ["home", "stat"])
def test_new_file_in_untouched_folder_is_unclaimed_not_owed(role):
    d = decide(dinput(view(role, [df("a.md", "h1")], Ledger("/m", {}))))
    assert d.unclaimed == [("/m", "a.md", "h1")] and d.owed == []


def test_entry_without_file_is_gone():
    assert decide(dinput(view("touched", [], ledger_with("a.md", "judged", "h1")))).gone == [("/m", "a.md")]


def test_unreadable_file_listed():
    assert decide(dinput(view("touched", [df("a.md", None)], Ledger("/m", {})))).unreadable == [("/m", "a.md")]


def test_unreadable_file_is_not_gone_and_its_findings_not_stale():
    led = ledger_with("a.md", "judged", "h1", findings=[finding("k1", "h1")])
    d = decide(dinput(view("touched", [df("a.md", None)], led)))
    assert d.gone == [] and d.stale_findings == [] and d.deliverable == [] and d.owed == []


def test_pending_finding_deliverable_only_for_owner_and_current_hash():
    led = ledger_with("a.md", "judged", "h1", findings=[finding("k1", "h1", owner=("s1", "main"))])
    assert decide(dinput(view("touched", [df("a.md", "h1")], led), session="s1")).deliverable == [("/m", "a.md", "k1")]
    assert decide(dinput(view("touched", [df("a.md", "h1")], led), session="s2")).deliverable == []
    d = decide(dinput(view("touched", [df("a.md", "h2")], led), session="s1"))
    assert d.deliverable == [] and d.stale_findings == [("/m", "a.md", "k1")]


def test_deliverable_needs_matching_agent_and_pending():
    led = ledger_with("a.md", "judged", "h1", findings=[
        finding("k1", "h1", owner=("s1", "ag1")),
        finding("k2", "h1", delivery="issued"),
        finding("k3", "h1", delivery="unresolved"),
    ])
    # At the wake cap (PR 4: below it, ``unresolved`` is deliverable again; see test_ledger_delivery).
    capped = {"wakes": memory_check.MAX_ROUNDS}
    assert decide(dinput(view("touched", [df("a.md", "h1")], led), agent="ag2", **capped)).deliverable == []
    assert decide(dinput(view("touched", [df("a.md", "h1")], led), agent="ag1", **capped)).deliverable == [
        ("/m", "a.md", "k1")
    ]
    # PR 5: the main session delivers what its subagents left (§4 "Hand-off"); another session does not.
    assert decide(dinput(view("touched", [df("a.md", "h1")], led), **capped)).deliverable == [("/m", "a.md", "k1")]
    assert decide(dinput(view("touched", [df("a.md", "h1")], led), session="s2", **capped)).deliverable == []


@pytest.mark.parametrize("delivery", ["pending", "unresolved"])
def test_every_undelivered_state_goes_stale_when_hash_moves(delivery):
    led = ledger_with("a.md", "judged", "h1", findings=[finding("k1", "h1", delivery=delivery)])
    d = decide(dinput(view("touched", [df("a.md", "h2")], led), session="other"))
    assert d.stale_findings == [("/m", "a.md", "k1")]


def test_shown_findings_of_the_judged_version_are_kept_until_replaced():  # PR 4 review S2
    # They are the next audit's PREVIOUS FINDINGS; record_judged replaces them.
    led = ledger_with("a.md", "judged", "h1", findings=[finding("k1", "h1", delivery="issued"),
                                                         finding("k0", "h0", delivery="issued")])
    d = decide(dinput(view("touched", [df("a.md", "h2")], led), session="other"))
    assert d.stale_findings == [("/m", "a.md", "k0")]  # a shown finding on another version still drops


def test_pending_findings_make_decision_not_noop():
    led = ledger_with("a.md", "judged", "h1", findings=[finding("k1", "h1")])
    assert not decide(dinput(view("touched", [df("a.md", "h1")], led))).is_noop


def test_claimed_elsewhere_does_not_block_noop():
    item = OwedItem("/m", "a.md", "h1", 1.0, 1, None)
    assert Decision(claimed_elsewhere=[item]).is_noop
    assert not Decision(gone=[("/m", "a.md")]).is_noop


def test_output_order_is_folder_input_order_then_file_name():
    v1 = view("touched", [df("b.md", "h2"), df("a.md", "h1")], Ledger("/z", {}), folder="/z")
    v2 = view("touched", [df("c.md", "h3")], Ledger("/a", {}), folder="/a")
    assert [(o.folder, o.name) for o in decide(dinput(v1, v2)).owed] == [("/z", "a.md"), ("/z", "b.md"), ("/a", "c.md")]


def test_decide_does_not_mutate_its_input():
    led = Ledger("/m", {"a.md": FileEntry(unclaimed_logged="h0"), "gone.md": FileEntry()})
    before = led.to_json()
    decide(dinput(view("home", [df("a.md", "h1")], led)))
    assert led.to_json() == before


def test_is_settled():
    e = FileEntry(baseline=VersionRec("h0", 1.0, 1))
    assert is_settled(e, df("a.md", "h0")) and not is_settled(e, df("a.md", "h1"))
    assert not is_settled(e, df("a.md", None)) and not is_settled(FileEntry(), df("a.md", "h0"))


def test_record_judged_resets_fails_and_replaces_findings():
    e = FileEntry(fails=2, fails_hash="h1", findings=[finding("old", "h0")])
    record_judged(e, df("a.md", "h1"), at=9.0, no_excerpt=False, partial=False, findings=[finding("new", "h1")])
    assert e.judged.hash == "h1" and e.fails == 0 and [f.key for f in e.findings] == ["new"]


def test_record_judged_stores_the_disk_version():
    e = FileEntry()
    record_judged(e, df("a.md", "h1", mtime=4.0, size=8), at=9.0, no_excerpt=True, partial=True, findings=[])
    assert (e.judged.mtime, e.judged.size, e.judged.at, e.judged.no_excerpt, e.judged.partial) == (4.0, 8, 9.0, True, True)
    assert e.fails_hash is None


def test_record_judged_refuses_unreadable_version():
    with pytest.raises(ValueError):
        record_judged(FileEntry(), df("a.md", None), at=1.0, no_excerpt=False, partial=False, findings=[])


def test_record_judged_refuses_findings_about_another_version():  # review nit N1
    e = FileEntry()
    with pytest.raises(ValueError):
        record_judged(e, df("a.md", "h1"), at=1.0, no_excerpt=False, partial=False, findings=[finding("k", "h0")])
    assert e.judged is None and e.findings == []


def test_hook_finding_without_judged_is_deliverable_and_file_stays_owed():  # review S4
    # Task 4.2's "could not be audited" finding is stored with no judged record.
    hook = StoredFinding(key="na", hash="h2", source="hook", body={"file": "a.md", "category": "not-audited"},
                         delivery="pending", owner_session="s1", owner_agent="main", raised_at=1.0)
    led = Ledger("/m", {"a.md": FileEntry(findings=[hook], fails=3, fails_hash="h2")})
    d = decide(dinput(view("touched", [df("a.md", "h2")], led)))
    assert d.deliverable == [("/m", "a.md", "na")]
    assert [(o.name, o.hash) for o in d.owed] == [("a.md", "h2")] and d.stale_findings == []


def test_hook_finding_without_judged_goes_stale_when_file_moves():  # review S4
    hook = StoredFinding(key="na", hash="h2", source="hook", body={}, delivery="pending",
                         owner_session="s1", owner_agent="main", raised_at=1.0)
    led = Ledger("/m", {"a.md": FileEntry(findings=[hook], fails=3, fails_hash="h2")})
    d = decide(dinput(view("touched", [df("a.md", "h3")], led)))
    assert d.deliverable == [] and d.stale_findings == [("/m", "a.md", "na")]


@pytest.mark.parametrize("role", ["home", "stat"])
def test_unreadable_file_in_untouched_folder_is_skipped(role):  # review nit N11
    led = ledger_with("a.md", "judged", "h1", findings=[finding("k1", "h1")])
    d = decide(dinput(view(role, [df("a.md", None)], led)))
    assert d == Decision()


# ---- Task 3.3: cover roles, binding rule, excerpt selection, first sight ----

from pathlib import Path  # noqa: E402

from ledger_helpers import ev, tf  # noqa: E402
from memory_check import EPSILON, WRITE_LAG, Ev, choose_excerpt, folder_roles, record_binds  # noqa: E402


def test_first_sight_owes_files_this_session_may_have_written():
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=100), df("old.md", "h0", mtime=10)], None),
                      touched={"/m": tf(file_ev={"a.md": [ev(100.5)]})}, first_ts=50.0))
    assert [o.name for o in d.owed] == ["a.md"]  # old.md stays baseline (G11)
    assert {n for _, n, _ in d.baseline_new} == {"a.md", "old.md"} and d.owed[0].excerpt == ev(100.5)


def test_first_sight_in_home_folder_owes_nothing():
    d = decide(dinput(view("home", [df("a.md", "h1", mtime=100)], None),
                      touched={"/m": tf(file_ev={"a.md": [ev(100.5)]})}, first_ts=50.0))
    assert d.owed == [] and len(d.baseline_new) == 1 and d.unclaimed == []


def test_baseline_by_other_session_does_not_bind_writer_with_folder_evidence():  # F3, Bash
    led = ledger_with("a.md", "baseline", "h1", mtime=100.0)
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=100.0)], led),
                      touched={"/m": tf(folder_ev=[ev(99.0)])}, first_ts=90.0))
    assert [o.name for o in d.owed] == ["a.md"] and d.owed[0].excerpt == ev(99.0)


def test_folder_evidence_does_not_unbind_if_session_started_after_mtime():
    led = ledger_with("a.md", "baseline", "h1", mtime=100.0)
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=100.0)], led),
                      touched={"/m": tf(folder_ev=[ev(99.0)])}, first_ts=150.0))
    assert d.owed == []


def test_folder_evidence_does_not_unbind_without_first_ts():
    led = ledger_with("a.md", "baseline", "h1", mtime=100.0)
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=100.0)], led), touched={"/m": tf(folder_ev=[ev(99.0)])}))
    assert d.owed == []


def test_baseline_by_other_session_does_not_bind_writer_with_file_evidence():  # F3, Write
    led = ledger_with("a.md", "baseline", "h1", mtime=100.0)
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=100.0)], led),
                      touched={"/m": tf(file_ev={"a.md": [ev(98.5)]})}, first_ts=150.0))
    assert [o.name for o in d.owed] == ["a.md"]


@pytest.mark.parametrize("gap", [EPSILON + 0.5, 3.0, 10.0, 60.0])
def test_file_evidence_long_before_the_write_still_unbinds_a_baseline(gap):  # review B1
    # The record is written when the tool is called; the file lands when it runs.
    led = ledger_with("a.md", "baseline", "h1", mtime=100.0)
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=100.0)], led),
                      touched={"/m": tf(file_ev={"a.md": [ev(100.0 - gap)]})}, first_ts=1.0))
    assert [o.name for o in d.owed] == ["a.md"] and d.owed[0].excerpt == ev(100.0 - gap)


def test_old_file_evidence_does_not_unbind_a_baseline_older_than_the_session():
    led = ledger_with("a.md", "baseline", "h1", mtime=100.0)
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=100.0)], led),
                      touched={"/m": tf(file_ev={"a.md": [ev(100.0 - WRITE_LAG - 0.5)]})}, first_ts=150.0))
    assert d.owed == []


def test_file_evidence_for_another_name_unbinds_by_folder():  # review S1: {a,b}.md, case variants
    led = ledger_with("MEMORY.md", "baseline", "h1", mtime=100.0)
    d = decide(dinput(view("touched", [df("MEMORY.md", "h1", mtime=100.0)], led),
                      touched={"/m": tf(file_ev={"memory.md": [ev(99.0)]})}, first_ts=1.0))
    # Owed, but with no excerpt: a record about memory.md is no conversation about MEMORY.md.
    assert [o.name for o in d.owed] == ["MEMORY.md"] and d.owed[0].excerpt is None


def test_no_excerpt_verdict_rechecked_once_by_writer():  # F8
    led = ledger_with("a.md", "judged", "h1", mtime=100.0, no_excerpt=True)
    touched = {"/m": tf(file_ev={"a.md": [ev(101.0)]})}
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=100.0)], led), touched=touched))
    assert [o.name for o in d.owed] == ["a.md"]
    led.files["a.md"].judged.no_excerpt = False
    assert decide(dinput(view("touched", [df("a.md", "h1", mtime=100.0)], led), touched=touched)).owed == []


def test_no_excerpt_verdict_not_unbound_by_folder_evidence():
    led = ledger_with("a.md", "judged", "h1", mtime=100.0, no_excerpt=True)
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=100.0)], led),
                      touched={"/m": tf(folder_ev=[ev(99.0)])}, first_ts=1.0))
    assert d.owed == []


def test_binding_only_applies_in_touched_folders():
    led = ledger_with("a.md", "baseline", "h1", mtime=100.0)
    d = decide(dinput(view("home", [df("a.md", "h1", mtime=100.0)], led),
                      touched={"/m": tf(file_ev={"a.md": [ev(101.0)]})}, first_ts=1.0))
    assert d.owed == [] and d.unclaimed == [] and d.is_noop


@pytest.mark.parametrize("kind", ["baseline", "exempt"])
def test_record_binds_rules(kind):
    rec = VersionRec("h1", 100.0, 1)
    assert record_binds(kind, rec, False, [], [], None)
    assert not record_binds(kind, rec, False, [ev(100.0 - WRITE_LAG)], [], None)  # (a), at the edge
    assert record_binds(kind, rec, False, [ev(100.0 - WRITE_LAG - 0.01)], [], None)
    assert not record_binds(kind, rec, False, [], [ev(100.0 + EPSILON)], 100.0)  # (b), at the edges
    assert record_binds(kind, rec, False, [], [ev(100.0 + EPSILON + 0.01)], 100.0)
    assert record_binds(kind, rec, False, [], [ev(100.0)], 100.01)


def test_record_binds_judged():
    rec = VersionRec("h1", 100.0, 1)
    assert record_binds("judged", rec, False, [ev(200.0)], [ev(50.0)], 1.0)  # with an excerpt: always binds
    assert not record_binds("judged", rec, True, [ev(200.0)], [], None)
    assert record_binds("judged", rec, True, [], [ev(50.0)], 1.0)  # (b) is for baseline/exempt only


def test_excerpt_file_level_beats_folder_level():
    assert choose_excerpt([ev(5.0, "/f")], [ev(9.0, "/g")], mtime=10.0) == ev(5.0, "/f")
    assert choose_excerpt([ev(5.0, "/f"), ev(7.0, "/h"), ev(6.0, "/i")], [], mtime=10.0) == ev(7.0, "/h")


def test_excerpt_latest_folder_evidence_up_to_mtime_plus_epsilon():
    assert choose_excerpt([], [ev(90.0, "/a"), ev(101.0, "/b"), ev(103.0, "/c")], mtime=100.0) == ev(101.0, "/b")


def test_excerpt_ignores_folder_evidence_after_mtime_plus_epsilon():
    assert choose_excerpt([], [ev(103.0)], mtime=100.0) is None


def test_no_evidence_gives_no_excerpt():
    assert choose_excerpt([], [], 1.0) is None


def test_owed_item_gets_excerpt_from_touched_evidence():
    d = decide(dinput(view("touched", [df("a.md", "h1", mtime=10.0)], Ledger("/m", {})),
                      touched={"/m": tf(file_ev={"a.md": [ev(10.0, "/x.jsonl")]})}))
    assert d.owed[0].excerpt == Ev("/x.jsonl", 10.0)


def test_roles():
    assert folder_roles(Path("/h"), None, ["/t"], ["/h", "/t", "/o"]) == {"/t": "touched", "/h": "home", "/o": "stat"}


def test_roles_extra_is_home_and_touched_wins():
    got = folder_roles(Path("/h"), Path("/x"), ["/h"], ["/o"])
    assert got == {"/h": "touched", "/x": "home", "/o": "stat"}
    assert folder_roles(None, None, [], []) == {}
