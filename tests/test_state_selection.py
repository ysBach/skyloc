"""Tests for select_states_by_desig (exact matching, identity preservation, and gap reporting)."""

from __future__ import annotations

from typing import NamedTuple

from skyloc.keteutils.statevec import select_states_by_desig


class DummyState(NamedTuple):
    """Minimal state representation exposing desig attribute."""

    desig: str
    val: int = 0


def test_select_states_by_desig_empty_inputs() -> None:
    """Empty states or empty desigs yield empty list and appropriate gaps."""
    # 1. Both empty
    sel, missing, dups = select_states_by_desig([], [])
    assert sel == []
    assert missing == set()
    assert dups == set()

    # 2. States empty, required non-empty
    sel, missing, dups = select_states_by_desig([], ["a", "b"])
    assert sel == []
    assert missing == {"a", "b"}
    assert dups == set()

    # 3. States non-empty, required empty
    s1 = DummyState("a", 1)
    sel, missing, dups = select_states_by_desig([s1], [])
    assert sel == []
    assert missing == set()
    assert dups == set()


def test_select_states_by_desig_generator_input() -> None:
    """Accepts generator / iterable inputs without requiring a pre-allocated list."""
    states_gen = (DummyState(d, i) for i, d in enumerate(["c1", "c2", "c3"]))
    desigs_gen = (d for d in ["c1", "c3"])

    sel, missing, dups = select_states_by_desig(states_gen, desigs_gen)
    assert [s.desig for s in sel] == ["c1", "c3"]
    assert missing == set()
    assert dups == set()


def test_select_states_by_desig_order_and_reference_preservation() -> None:
    """Returns matching objects by reference in their original input state order."""
    s1 = DummyState("b", 10)
    s2 = DummyState("stale", 20)
    s3 = DummyState("a", 30)

    # Required desigs is set-like ['a', 'b'], but input order is [s1 ('b'), s2, s3 ('a')]
    sel, missing, dups = select_states_by_desig([s1, s2, s3], ["a", "b"])

    assert len(sel) == 2
    assert sel[0] is s1
    assert sel[1] is s3
    assert [s.desig for s in sel] == ["b", "a"]
    assert missing == set()
    assert dups == set()


def test_select_states_by_desig_exact_matching_no_coercion_no_aliases() -> None:
    """Matching is strictly exact string equality: '4' != 'vesta' != '20000004'."""
    s_num = DummyState("4")
    s_name = DummyState("vesta")
    s_spkid = DummyState("20000004")

    # Only '4' requested: 'vesta' and '20000004' must not match
    sel, missing, dups = select_states_by_desig([s_num, s_name, s_spkid], ["4"])
    assert sel == [s_num]
    assert missing == set()
    assert dups == set()

    # If 'vesta' requested, '4' is missing
    sel_v, missing_v, _ = select_states_by_desig([s_num], ["vesta"])
    assert sel_v == []
    assert missing_v == {"vesta"}


def test_select_states_by_desig_selected_duplicates_vs_stale_duplicates() -> None:
    """Duplicates among required items are reported and kept; stale duplicates are ignored."""
    s_a1 = DummyState("a", 1)
    s_a2 = DummyState("a", 2)
    s_stale1 = DummyState("stale", 10)
    s_stale2 = DummyState("stale", 20)
    s_b = DummyState("b", 3)

    states = [s_a1, s_stale1, s_b, s_stale2, s_a2]
    sel, missing, dups = select_states_by_desig(states, ["a", "b", "missing_c"])

    # Both s_a1 and s_a2 are kept in selected list so caller inspects them
    assert sel == [s_a1, s_b, s_a2]
    # Duplicates set only reports 'a' (stale is not in required, so not reported)
    assert dups == {"a"}
    assert missing == {"missing_c"}
