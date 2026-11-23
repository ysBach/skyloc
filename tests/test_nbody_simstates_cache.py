"""Tests for full-catalog n-body state cache identity and rebuilds."""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path
from typing import Any

import kete
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import skyloc.keteutils.propagate as propagate_module
from skyloc.keteutils.propagate import CachedOrbPropagator, nongrav_parameters


def _state(
    desig: str,
    jd: float,
    pos: tuple[float, float, float] = (2.0, 1.0, 0.5),
) -> kete.State:
    """Build a finite Kete state in the ecliptic frame."""
    return kete.State(
        desig=desig,
        jd=jd,
        pos=kete.Vector(pos, frame=kete.Frames.Ecliptic),
        vel=kete.Vector([0.01, 0.02, 0.005], frame=kete.Frames.Ecliptic),
        center_id=10,
    )


def _orbit(desigs: list[str]) -> pd.DataFrame:
    """Build the minimal orbit identity table accepted by the cache API."""
    elements = {
        "epoch": 2451545.0,
        "ecc": 0.1,
        "incl": 5.0,
        "peri_dist": 2.0,
        "peri_arg": 10.0,
        "peri_time": 2451500.0,
        "lon_node": 20.0,
    }
    return pd.DataFrame(
        {
            "desig": desigs,
            "is_comet": True,
            "A1": 1e-8,
            "A2": 0.0,
            "A3": 0.0,
            "DT": 0.0,
            **elements,
        }
    )


@pytest.fixture(autouse=True)
def source_conversion(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Supply real Kete states while counting source conversion calls."""
    calls = []

    def convert(rows: pd.DataFrame) -> list[kete.State]:
        calls.append(len(rows))
        return [
            _state(row.desig, row.epoch, (row.peri_dist, 1.0, 0.5))
            for row in rows.itertuples()
        ]

    monkeypatch.setattr(propagate_module, "table_to_states", convert)
    return calls


@pytest.fixture
def propagation_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    """Replace n-body integration with deterministic epoch-tagged states."""
    calls: list[dict[str, Any]] = []

    def fake_propagate(
        states: list[kete.State],
        *,
        jd: float,
        include_asteroids: bool,
        non_gravs: list[kete.propagation.NonGravModel | None] | None,
        suppress_errors: bool,
    ) -> list[kete.State]:
        states = list(states)
        calls.append(
            {
                "desigs": [state.desig for state in states],
                "input_jds": [float(state.jd) for state in states],
                "input_positions": [
                    tuple(float(state.pos[i]) for i in range(3)) for state in states
                ],
                "jd": jd,
                "include_asteroids": include_asteroids,
                "non_gravs": non_gravs,
                "suppress_errors": suppress_errors,
            }
        )
        return [
            _state(
                state.desig,
                jd,
                pos=tuple(float(state.pos[i]) for i in range(3)),
            )
            for state in states
        ]

    monkeypatch.setattr(propagate_module.kete, "propagate_n_body", fake_propagate)
    return calls


def test_prepare_once_cache_hit_and_reordered_force_alignment(
    tmp_path: Path,
    propagation_calls: list[dict[str, Any]],
    source_conversion: list[int],
) -> None:
    orb = _orbit(["a", "b"])
    orb.loc[1, "A1"] = 2e-8
    catalog = CachedOrbPropagator(orb)
    output = tmp_path / "first.parq"
    start = [_state("b", 2451599.0), _state("a", 2451599.0)]
    first = catalog.propagate(2451600.0, output=output, initial_states=start)
    second = catalog.propagate(2451600.0, output=output)
    assert first is not None and second is not None
    assert source_conversion == []
    assert len(propagation_calls) == 1
    assert propagation_calls[0]["desigs"] == ["b", "a"]
    params = nongrav_parameters(orb)
    expected = [kete.propagation.NonGravModel.new_comet(**params[i]) for i in [1, 0]]
    assert [repr(m) for m in propagation_calls[0]["non_gravs"]] == [
        repr(m) for m in expected
    ]
    catalog.propagate(
        2451700.0, output=tmp_path / "second.parq", initial_states=first.states
    )
    assert source_conversion == []
    assert propagation_calls[-1]["input_jds"] == [2451600.0, 2451600.0]
    catalog.propagate(2451800.0, output=tmp_path / "third.parq")
    catalog.propagate(2451800.0, output=tmp_path / "third.parq", overwrite=True)
    assert source_conversion == [2]


def test_default_catalog_accepts_orbits_without_force_columns(
    tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    """Orbit tables without comet-force columns use gravitational propagation."""
    orb = _orbit(["a"]).drop(columns=["A1", "A2", "A3", "DT"])
    before = orb.copy(deep=True)
    catalog = CachedOrbPropagator(orb)
    output = tmp_path / "cache.parq"

    assert catalog.propagate(2451600.0, output=output) is not None
    assert catalog.load_cache(output, jd=2451600.0) is not None
    assert propagation_calls[0]["non_gravs"] == [None]
    pd.testing.assert_frame_equal(orb, before)


@pytest.mark.parametrize("force_values", [[None, 2e-8], ["0", "2e-8"], ["bad", 2e-8]])
def test_inferred_models_use_available_normalized_force_columns(
    force_values: list[float | str | None],
) -> None:
    """Only a nonzero normalized coefficient selects a comet model."""
    orb = pd.DataFrame({"desig": ["a", "b"], "is_comet": True, "A2": force_values})
    before = orb.copy(deep=True)

    parameters = nongrav_parameters(orb)

    assert parameters[0] is None
    assert parameters[1]["a1"] == 0.0
    assert parameters[1]["a2"] == 2e-8
    assert parameters[1]["a3"] == 0.0
    assert parameters[1]["dt"] == 0.0
    pd.testing.assert_frame_equal(orb, before)


@pytest.mark.parametrize(
    "desig,sbdb_desig",
    [("ceres", "1"), ("CERES", "1"), ("20000001", "1"), ("vesta", "4")],
)
def test_reserved_spice_aliases_require_sbdb_designations(
    desig: str, sbdb_desig: str
) -> None:
    """Reject reserved aliases before they can disappear in locator output."""
    with pytest.raises(
        ValueError, match=f"alias {desig!r}; use SBDB designation {sbdb_desig!r}"
    ):
        CachedOrbPropagator(_orbit([desig]))


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes do not apply on Windows.")
@pytest.mark.parametrize("umask", [0o022, 0o002])
def test_published_cache_matches_native_kete_file_permissions(
    umask: int, tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    """Publishing a cache respects the process umask, like a normal Kete save."""
    catalog = CachedOrbPropagator(_orbit(["a"]))
    output = tmp_path / "cache.parq"
    reference = tmp_path / "native.parq"
    previous_umask = os.umask(umask)
    try:
        kete.SimultaneousStates([_state("a", 2451600.0)]).save_parquet(str(reference))
        assert catalog.propagate(2451600.0, output=output) is not None
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(output.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "cache.parq",
        "native.parq",
    ]


@pytest.mark.parametrize(
    "column,value",
    [
        ("A1", 2e-8),
        ("DT", 1.0),
        ("alpha", 0.5),
        ("peri_dist", 3.0),
        ("epoch", 2451546.0),
    ],
)
def test_changed_source_or_force_rejects_disk_cache(
    column: str, value: float, tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    orb = _orbit(["a"])
    output = tmp_path / "start.parq"
    catalog = CachedOrbPropagator(orb)
    catalog.propagate(2451600.0, output=output)
    assert catalog.load_cache(output) is not None
    assert catalog.load_cache(output, jd=2451700.0) is None
    if column == "alpha":
        # Radial-law columns are given all together; only alpha changes.
        orb[["r_0", "m", "n", "k"]] = [2.808, 2.15, 5.093, 4.6142]
    orb[column] = value
    changed = CachedOrbPropagator(orb)
    assert changed.load_cache(output) is None
    changed.propagate(2451600.0, output=output)
    assert len(propagation_calls) == 2


def test_code_change_rejects_previous_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    propagation_calls: list[dict[str, Any]],
) -> None:
    output = tmp_path / "start.parq"
    CachedOrbPropagator(_orbit(["a"])).propagate(2451600.0, output=output)
    metadata = pq.read_schema(output).metadata
    assert b"skyloc.version" in metadata and b"kete.version" in metadata
    monkeypatch.setattr(propagate_module, "_cache_code_digest", lambda: "edited")
    assert CachedOrbPropagator(_orbit(["a"])).load_cache(output) is None


def test_row_reordering_keeps_compatible_fingerprint(
    tmp_path: Path,
    propagation_calls: list[dict[str, Any]],
    source_conversion: list[int],
) -> None:
    orb = _orbit(["a", "b"])
    output = tmp_path / "start.parq"
    CachedOrbPropagator(orb).propagate(2451600.0, output=output)
    reordered = CachedOrbPropagator(orb.iloc[::-1])
    assert reordered.load_cache(output) is not None
    assert reordered.propagate(2451600.0, output=output) is not None
    assert len(propagation_calls) == 1
    assert source_conversion == [2]


@pytest.mark.parametrize(
    "include_asteroids,suppress_errors", [(False, True), (True, False)]
)
def test_force_settings_reject_previous_cache(
    include_asteroids: bool,
    suppress_errors: bool,
    tmp_path: Path,
    propagation_calls: list[dict[str, Any]],
) -> None:
    orb = _orbit(["a"])
    output = tmp_path / "start.parq"
    CachedOrbPropagator(orb).propagate(2451600.0, output=output)
    changed = CachedOrbPropagator(
        orb, include_asteroids=include_asteroids, suppress_errors=suppress_errors
    )
    assert changed.load_cache(output) is None


@pytest.mark.parametrize(
    "bad_states",
    [
        [_state("a", 2451600.0)],
        [_state("a", 2451590.0), _state("b", 2451590.0)],
    ],
)
def test_invalid_cache_coverage_or_epoch_rebuilds(
    bad_states: list[kete.State],
    tmp_path: Path,
    propagation_calls: list[dict[str, Any]],
) -> None:
    catalog = CachedOrbPropagator(_orbit(["a", "b"]))
    output = tmp_path / "cache.parq"
    catalog.propagate(2451600.0, output=output)
    metadata = pq.read_schema(output).metadata
    kete.SimultaneousStates(bad_states).save_parquet(str(output))
    table = pq.read_table(output).replace_schema_metadata(metadata)
    pq.write_table(table, output)
    assert catalog.load_cache(output) is None
    # A loose reuse tolerance must not weaken footer-vs-state validation.
    assert catalog.load_cache(output, jd=2451600.0, jd_tol=100.0) is None
    assert catalog.load_cache(output, jd=2451590.0, jd_tol=100.0) is None
    result = catalog.propagate(2451600.0, output=output)
    assert {s.desig for s in result.states} == {"a", "b"}
    assert len(propagation_calls) == 2


def test_invalid_initial_states_raise_even_with_valid_output(
    tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    catalog = CachedOrbPropagator(_orbit(["a", "b"]))
    output = tmp_path / "cache.parq"
    catalog.propagate(2451600.0, output=output)
    with pytest.raises(ValueError, match="missing required"):
        catalog.propagate(
            2451600.0, output=output, initial_states=[_state("a", 2451599.0)]
        )
    assert len(propagation_calls) == 1


@pytest.mark.parametrize("failure", ["exception", "incomplete", "wrong_epoch"])
def test_failed_rebuild_preserves_old_cache(
    failure: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    propagation_calls: list[dict[str, Any]],
) -> None:
    catalog = CachedOrbPropagator(_orbit(["a"]))
    output = tmp_path / "cache.parq"
    catalog.propagate(2451600.0, output=output)
    before = output.read_bytes()

    def fail(*args: Any, **kwargs: Any) -> list[kete.State]:
        if failure == "exception":
            raise RuntimeError("integration failed")
        return [] if failure == "incomplete" else [_state("a", 2451500.0)]

    monkeypatch.setattr(propagate_module.kete, "propagate_n_body", fail)
    with pytest.raises((RuntimeError, ValueError)):
        catalog.propagate(2451600.0, output=output, overwrite=True)
    assert output.read_bytes() == before


@pytest.mark.parametrize("desigs", [[], ["1", "2", "4", "10", "704"]])
def test_no_ordinary_objects_needs_no_cache(
    desigs: list[str], tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    catalog = CachedOrbPropagator(_orbit(desigs))
    output = tmp_path / "cache.parq"
    assert catalog.propagate(2451600.0, output=output) is None
    assert not output.exists()
    assert not propagation_calls


def test_permission_failure_is_not_a_cache_miss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    propagation_calls: list[dict[str, Any]],
) -> None:
    catalog = CachedOrbPropagator(_orbit(["a"]))
    output = tmp_path / "cache.parq"
    catalog.propagate(2451600.0, output=output)
    original = Path.open

    def denied(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == output:
            raise PermissionError("access denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied)
    with pytest.raises(PermissionError):
        catalog.load_cache(output)
    assert len(propagation_calls) == 1


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_failed_publication_preserves_complete_previous_cache(
    failure: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    propagation_calls: list[dict[str, Any]],
) -> None:
    """A failed write or replacement preserves the previous cache's bytes."""
    catalog = CachedOrbPropagator(_orbit(["a"]))
    output = tmp_path / "cache.parq"
    catalog.propagate(2451600.0, output=output)
    before = output.read_bytes()

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("publication interrupted")

    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(propagate_module.pq, "write_table", fail)
        else:
            patch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="publication interrupted"):
            catalog.propagate(2451700.0, output=output)

    assert output.read_bytes() == before
    assert catalog.load_cache(output, jd=2451600.0) is not None
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cache.parq"]
    result = catalog.propagate(2451700.0, output=output)
    assert result is not None
    assert catalog.load_cache(output, jd=2451700.0) is not None
    assert len(propagation_calls) == 3


def test_abandoned_staging_directory_does_not_affect_cache_loading(
    tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    """A staging directory left by a forced kill cannot replace valid output."""
    catalog = CachedOrbPropagator(_orbit(["a"]))
    output = tmp_path / "cache.parq"
    catalog.propagate(2451600.0, output=output)
    abandoned = tmp_path / ".cache.parq.interrupted.tmp"
    abandoned.mkdir()
    fragment = abandoned / "cache.parq"
    fragment.write_bytes(b"incomplete parquet")
    result = catalog.propagate(2451600.0, output=output)
    assert result is not None
    assert len(propagation_calls) == 1
    assert fragment.read_bytes() == b"incomplete parquet"


def test_cache_can_be_moved_and_read_directly_by_kete(
    tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    """Moving one Parquet preserves provenance and Kete's numerical values."""
    catalog = CachedOrbPropagator(_orbit(["a"]))
    source_dir = tmp_path / "catalog=source"
    source_dir.mkdir()
    output = source_dir / "cache.parq"
    result = catalog.propagate(2451600.0, output=output)
    assert list(source_dir.iterdir()) == [output]
    assert "catalog" not in pq.read_schema(output).names
    destination = tmp_path / "moved"
    destination.mkdir()
    moved = output.replace(destination / "renamed.parq")
    restored = catalog.load_cache(moved, jd=2451600.0)
    assert restored is not None
    raw = kete.SimultaneousStates.load_parquet(str(moved))
    for loaded in (restored.states[0], raw.states[0]):
        expected = result.states[0]
        assert loaded.desig == expected.desig
        assert loaded.jd == expected.jd
        assert loaded.center_id == expected.center_id
        assert loaded.frame == expected.frame
        np.testing.assert_array_equal(loaded.pos, expected.pos)
        np.testing.assert_array_equal(loaded.vel, expected.vel)
    assert len(propagation_calls) == 1


def test_replacement_during_load_cannot_mix_provenance_and_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    propagation_calls: list[dict[str, Any]],
) -> None:
    catalog = CachedOrbPropagator(_orbit(["a"]))
    output = tmp_path / "cache.parq"
    catalog.propagate(2451600.0, output=output)
    changed_orbit = _orbit(["a"])
    changed_orbit["peri_dist"] = 3.0
    replacement = tmp_path / "replacement.parq"
    CachedOrbPropagator(changed_orbit).propagate(2451600.0, output=replacement)
    parquet_file = pq.ParquetFile

    def replace_after_metadata(*args: Any, **kwargs: Any) -> Any:
        source = parquet_file(*args, **kwargs)
        replacement.replace(output)
        return source

    monkeypatch.setattr(pq, "ParquetFile", replace_after_metadata)
    assert catalog.load_cache(output) is None


@pytest.mark.parametrize("contents", [b"", b"incomplete parquet"])
def test_corrupt_parquet_is_a_cache_miss(tmp_path: Path, contents: bytes) -> None:
    output = tmp_path / "cache.parq"
    output.write_bytes(contents)
    assert CachedOrbPropagator(_orbit(["a"])).load_cache(output) is None


def test_normalization_handles_missing_dt_without_mutating_input() -> None:
    orb = _orbit(["a"])
    orb["DT"] = np.nan
    params = nongrav_parameters(orb)
    assert params[0]["dt"] == 0.0
    assert np.isnan(orb.loc[0, "DT"])


def test_suppressed_nan_states_survive_cache_chain(
    tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    catalog = CachedOrbPropagator(_orbit(["a", "b"]))
    result = catalog.propagate(
        2451600.0,
        output=tmp_path / "first.parq",
        initial_states=[
            _state("a", 2451599.0, (np.nan, np.nan, np.nan)),
            _state("b", 2451599.0),
        ],
    )
    start = catalog.load_cache(tmp_path / "first.parq")
    assert result is not None and start is not None
    next_result = catalog.propagate(
        2451700.0, output=tmp_path / "second.parq", initial_states=start.states
    )
    states = {state.desig: state for state in next_result.states}
    assert np.isnan(states["a"].pos).all()
    assert np.isfinite(states["b"].pos).all()


def test_partial_nan_result_logs_count_and_designations(
    tmp_path: Path,
    propagation_calls: list[dict[str, Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    catalog = CachedOrbPropagator(_orbit(["a", "b"]))
    start = [_state("a", 2451599.0, (np.nan, np.nan, np.nan)), _state("b", 2451599.0)]
    with caplog.at_level(logging.DEBUG, logger=propagate_module.__name__):
        catalog.propagate(
            2451600.0, output=tmp_path / "cache.parq", initial_states=start
        )
    records = {r.levelno: r.getMessage() for r in caplog.records}
    assert "1 of 2 states are NaN" in records[logging.INFO]
    assert records[logging.DEBUG].endswith("['a']")


def test_all_nan_result_raises_and_preserves_old_cache(
    tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    catalog = CachedOrbPropagator(_orbit(["a", "b"]))
    output = tmp_path / "cache.parq"
    catalog.propagate(2451600.0, output=output)
    before = output.read_bytes()
    nan_start = [
        _state(desig, 2451599.0, (np.nan, np.nan, np.nan)) for desig in ("a", "b")
    ]
    with pytest.raises(RuntimeError, match="All 2 states are NaN"):
        catalog.propagate(
            2451600.0, output=output, initial_states=nan_start, overwrite=True
        )
    assert output.read_bytes() == before
    assert not list(tmp_path.glob(".cache.parq.*"))


# Binary-exact epoch gaps: 2451600 + 2**-10 is representable (spacing 2**-31).
_EPOCH = 2451600.0
_GAP = 2.0**-10


def test_jd_tol_controls_cache_reuse_and_keeps_cached_epoch(
    tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    """A looser tolerance reuses an older cache; a tighter one does not."""
    catalog = CachedOrbPropagator(_orbit(["a", "b"]))
    output = tmp_path / "cache.parq"
    catalog.propagate(_EPOCH, output=output)
    before = output.read_bytes()

    assert catalog.load_cache(output, jd=_EPOCH + _GAP) is None
    assert catalog.load_cache(output, jd=_EPOCH + _GAP, jd_tol=_GAP / 2) is None
    loaded = catalog.load_cache(output, jd=_EPOCH + _GAP, jd_tol=1e-2)
    reused = catalog.propagate(_EPOCH + _GAP, output=output, jd_tol=1e-2)

    assert loaded is not None and reused is not None
    assert [state.jd for state in loaded.states] == [_EPOCH, _EPOCH]
    assert [state.jd for state in reused.states] == [_EPOCH, _EPOCH]
    assert len(propagation_calls) == 1
    assert output.read_bytes() == before
    assert catalog.load_cache(output, jd=_EPOCH) is not None


def test_jd_tol_boundary_is_excluded(
    tmp_path: Path, propagation_calls: list[dict[str, Any]]
) -> None:
    """A gap equal to `jd_tol` is rejected; a larger tolerance accepts it."""
    catalog = CachedOrbPropagator(_orbit(["a"]))
    output = tmp_path / "cache.parq"
    catalog.propagate(_EPOCH, output=output)

    assert catalog.load_cache(output, jd=_EPOCH + _GAP, jd_tol=_GAP) is None
    assert catalog.load_cache(output, jd=_EPOCH + _GAP, jd_tol=2 * _GAP) is not None


def test_jd_tol_does_not_accept_wrong_epoch_integration_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reuse tolerance never loosens the check on fresh integration output."""
    catalog = CachedOrbPropagator(_orbit(["a"]))
    output = tmp_path / "cache.parq"
    calls = []

    def off_epoch(states: list[kete.State], *, jd: float, **kwargs: Any) -> Any:
        calls.append(jd)
        return [_state(state.desig, jd + _GAP) for state in states]

    monkeypatch.setattr(propagate_module.kete, "propagate_n_body", off_epoch)
    with pytest.raises(ValueError, match="expected"):
        catalog.propagate(_EPOCH, output=output, jd_tol=1.0)
    assert len(calls) == 1
    assert not output.exists()
