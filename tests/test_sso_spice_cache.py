"""Regression tests for SSO state-cache and loaded-asteroid handling."""

from pathlib import Path

import kete
import numpy as np
import pandas as pd
import pytest

import skyloc.core as core_mod
from skyloc.core import SSOLocator, locator_twice
from skyloc.keteutils import KETE_ASTEROIDS_PHYSICS
from skyloc.keteutils.fov import FOVCollection
from skyloc.ssoflux import iau_hg_mag


def _state(
    desig: str, jd: float, pos: tuple[float, float, float] = (2.0, 1.0, 0.5)
) -> kete.State:
    """Build a finite or NaN cache state with a stable test designation."""
    return kete.State(
        desig=desig,
        jd=jd,
        pos=kete.Vector(pos, frame=kete.Frames.Ecliptic),
        vel=kete.Vector([0.01, 0.02, 0.005], frame=kete.Frames.Ecliptic),
        center_id=10,
    )


def _nan_state(desig: str, jd: float) -> kete.State:
    """Build a legacy cache state containing the self-impact NaN values."""
    return kete.State(
        desig=desig,
        jd=jd,
        pos=kete.Vector([np.nan, np.nan, np.nan], frame=kete.Frames.Ecliptic),
        vel=kete.Vector([np.nan, np.nan, np.nan], frame=kete.Frames.Ecliptic),
        center_id=10,
    )


def _five_major_orbits(sample_orb_vesta: pd.DataFrame) -> pd.DataFrame:
    """Make valid orbit rows for all five kete-loaded asteroids."""
    row = sample_orb_vesta.iloc[0].to_dict()
    rows = []
    for desig, physics in KETE_ASTEROIDS_PHYSICS.items():
        asteroid_row = row.copy()
        asteroid_row.update(desig=desig, H=physics["H"], G=physics["G"])
        rows.append(asteroid_row)
    return pd.DataFrame(rows)


def _all_sky_fov(jd: float) -> kete.fov.ConeFOV:
    """Build an all-sky FOV at an SPICE Earth state."""
    observer = kete.spice.get_state("earth", jd)
    return kete.fov.ConeFOV(
        observer=observer,
        pointing=kete.Vector.from_lat_lon(0.0, 0.0),
        angle=180.0,
    )


def test_constructor_filters_legacy_cache_to_nbody_orbit(
    sample_orb_asteroid, sample_fov, sample_jd_tdb, sample_orb_vesta
) -> None:
    """Constructor cache loading drops five major and stale second-pass states."""
    orb = pd.concat([sample_orb_vesta, sample_orb_asteroid], ignore_index=True)
    states = kete.SimultaneousStates(
        [
            *(_nan_state(desig, sample_jd_tdb) for desig in KETE_ASTEROIDS_PHYSICS),
            _state("15 Eunomia", sample_jd_tdb),
            _state("second-pass-only", sample_jd_tdb),
        ]
    )

    locator = SSOLocator(
        sample_fov,
        orb,
        simstates=states,
        non_gravs=False,
        drop_major_asteroids=True,
    )

    assert [state.desig for state in locator.states_propagated_jd0] == ["15 Eunomia"]


def test_output_cache_accepts_partial_selected_orbit_coverage(
    sample_orb_multi, sample_fov, sample_jd_tdb, tmp_path
) -> None:
    """Parquet cache loads accept one matching state from a larger orbit table."""
    cache_path = tmp_path / "simstates.parq"
    kete.SimultaneousStates(
        [
            _state("15 Eunomia", sample_jd_tdb),
            _state("second-pass-only", sample_jd_tdb),
        ]
    ).save_parquet(str(cache_path))

    locator = SSOLocator(
        sample_fov,
        sample_orb_multi,
        non_gravs=False,
        drop_major_asteroids=True,
    )
    locator.propagate_n_body(jd0=sample_jd_tdb, output=cache_path)

    assert [state.desig for state in locator.states_propagated_jd0] == ["15 Eunomia"]


def test_cache_duplicate_orbit_designations_raise(
    sample_orb_asteroid, sample_fov, sample_jd_tdb
) -> None:
    """Duplicate matching cache states are rejected instead of silently discarded."""
    states = kete.SimultaneousStates(
        [
            _state("15 Eunomia", sample_jd_tdb),
            _state("15 Eunomia", sample_jd_tdb, pos=(2.1, 1.1, 0.6)),
        ]
    )

    with pytest.raises(ValueError, match="duplicate"):
        SSOLocator(
            sample_fov,
            sample_orb_asteroid,
            simstates=states,
            non_gravs=False,
            drop_major_asteroids=True,
        )


@pytest.mark.integration
@pytest.mark.parametrize("use_legacy_cache", [False, True])
def test_all_five_loaded_asteroids_reach_locator_twice_ephemeris(
    sample_orb_vesta: pd.DataFrame,
    sample_jd_tdb: float,
    use_legacy_cache: bool,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """SPICE supplies finite coordinates and H/G magnitudes for legacy and fresh runs."""
    orb = _five_major_orbits(sample_orb_vesta)
    simstates = None
    if use_legacy_cache:
        cache_path = tmp_path / "legacy_major_nan.parq"
        kete.SimultaneousStates(
            [_nan_state(desig, sample_jd_tdb) for desig in KETE_ASTEROIDS_PHYSICS]
        ).save_parquet(str(cache_path))
        simstates = str(cache_path)

    sl1, sl2 = locator_twice(
        FOVCollection([_all_sky_fov(sample_jd_tdb)]),
        orb,
        simstates=simstates,
        jd0=(sample_jd_tdb, sample_jd_tdb),
        non_gravs=(False, False),
        drop_major_asteroids=True,
        include_asteroids=(False, True),
        use_spice_for_loaded=(True, True),
        add_obsid=False,
    )

    assert len(sl1.orb) == 0
    assert sl2.eph is not None
    assert len(sl2.eph) == len(KETE_ASTEROIDS_PHYSICS) == 5
    assert sl2.eph["desig"].is_unique
    assert set(sl2.eph["desig"]) == set(KETE_ASTEROIDS_PHYSICS)
    assert np.isfinite(sl2.eph[["ra", "dec"]].to_numpy()).all()

    expected_vmag = np.array(
        [
            iau_hg_mag(
                KETE_ASTEROIDS_PHYSICS[row.desig]["H"],
                row.alpha,
                gpar=KETE_ASTEROIDS_PHYSICS[row.desig]["G"],
                robs=row.r_obs,
                rhel=row.r_hel,
            )
            for row in sl2.eph.itertuples()
        ]
    )
    np.testing.assert_allclose(sl2.eph["vmag"].to_numpy(), expected_vmag)
    captured = capfd.readouterr()
    assert "Impact detected" not in (captured.out + captured.err)


@pytest.mark.integration
def test_locator_twice_no_hit_returns_empty_second_locator(
    sample_orb_vesta, sample_jd_tdb
) -> None:
    """A no-hit run returns a normal empty locator with no ephemeris table."""
    observer = kete.spice.get_state("earth", sample_jd_tdb)
    ceres = kete.spice.get_state("ceres", sample_jd_tdb)
    away_from_ceres = kete.Vector(
        np.asarray(observer.pos) - np.asarray(ceres.pos), frame=kete.Frames.Ecliptic
    )
    fov = kete.fov.ConeFOV(observer=observer, pointing=away_from_ceres, angle=0.01)

    _, sl2 = locator_twice(
        FOVCollection([fov]),
        _five_major_orbits(sample_orb_vesta),
        jd0=(sample_jd_tdb, sample_jd_tdb),
        non_gravs=(False, False),
        drop_major_asteroids=True,
        use_spice_for_loaded=(True, True),
        add_obsid=False,
    )

    assert sl2.eph is None
    assert isinstance(sl2.fovc, FOVCollection)


def test_drop_major_false_keeps_raw_nbody_state(
    sample_orb_vesta, sample_fov, sample_jd_tdb
) -> None:
    """Raw mode keeps the n-body result instead of replacing it with SPICE."""
    locator = SSOLocator(
        sample_fov,
        sample_orb_vesta,
        non_gravs=False,
        drop_major_asteroids=False,
    )
    locator.propagate_n_body(
        jd0=sample_jd_tdb,
        include_asteroids=True,
        suppress_errors=True,
    )

    assert len(locator.states_propagated_jd0) == 1
    assert locator.states_propagated_jd0[0].desig == "4"


def test_fov_state_check_skips_empty_spice_target_call(
    sample_orb_asteroid, sample_fov, monkeypatch
) -> None:
    """No loaded targets means no empty-target SPICE call."""
    calls = []

    def fail_if_called(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("empty SPICE target call")

    monkeypatch.setattr(core_mod.kete.fov, "fov_spice_check", fail_if_called)
    locator = SSOLocator(
        sample_fov,
        sample_orb_asteroid,
        non_gravs=False,
        drop_major_asteroids=True,
    )
    locator.states_propagated_jd0 = []
    locator.fov_state_check(use_spice_for_loaded=True)

    assert calls == []


def test_spice_failure_is_chained_as_runtime_error(
    sample_orb_asteroid, sample_fov, monkeypatch
) -> None:
    """Thrown SPICE errors remain observable with their original cause."""
    cause = ValueError("SPICE coverage failure")

    def raise_spice(*args, **kwargs):
        raise cause

    monkeypatch.setattr(core_mod.kete.fov, "fov_spice_check", raise_spice)
    locator = SSOLocator(
        sample_fov,
        sample_orb_asteroid,
        non_gravs=False,
        drop_major_asteroids=True,
        spice_asteroid_orb=sample_orb_asteroid.iloc[0:0].copy(),
    )
    locator.states_propagated_jd0 = []

    with pytest.raises(RuntimeError, match="SPICE") as exc_info:
        locator.fov_state_check(spice_targets=["invalid-target"])

    assert exc_info.value.__cause__ is cause


def test_propagation_failure_is_not_suppressed_when_requested(
    sample_orb_asteroid, sample_fov, monkeypatch, sample_jd_tdb
) -> None:
    """The explicit non-suppressing propagation mode exposes backend failures."""
    cause = ValueError("propagation failure")

    def raise_propagation(*args, **kwargs):
        raise cause

    monkeypatch.setattr(core_mod.kete, "propagate_n_body", raise_propagation)
    locator = SSOLocator(
        sample_fov,
        sample_orb_asteroid,
        non_gravs=False,
        drop_major_asteroids=True,
    )

    with pytest.raises(ValueError, match="propagation failure") as exc_info:
        locator.propagate_n_body(jd0=sample_jd_tdb, suppress_errors=False)

    assert exc_info.value is cause
