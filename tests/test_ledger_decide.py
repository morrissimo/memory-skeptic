"""Ledger engine, Task 1.2: the pure decision function."""

import pytest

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
    assert decide(dinput(view("touched", [df("a.md", "h1")], led))).deliverable == []
    assert decide(dinput(view("touched", [df("a.md", "h1")], led), agent="ag1")).deliverable == [("/m", "a.md", "k1")]


@pytest.mark.parametrize("delivery", ["pending", "issued", "unresolved"])
def test_every_delivery_state_goes_stale_when_hash_moves(delivery):
    led = ledger_with("a.md", "judged", "h1", findings=[finding("k1", "h1", delivery=delivery)])
    d = decide(dinput(view("touched", [df("a.md", "h2")], led), session="other"))
    assert d.stale_findings == [("/m", "a.md", "k1")]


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
