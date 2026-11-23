"""Tests for SpiceLocator spin plumbing."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from skyloc.core import SpiceLocator
from skyloc.geometry import IAU_ASTEROID_SPINS, Pole, wrap360
from skyloc.ioutils.ephemeris import load_compact_parq_ephem
from skyloc.keteutils._kete_import import kete


def _make_spice_simulstate(
    fov: kete.fov.ConeFOV,
    states_info: list[tuple[str, float, list[float]]],
) -> kete.SimultaneousStates:
    """Construct simultaneous SPICE states from target tuples and an observer FOV.

    Parameters
    ----------
    fov : kete.fov.ConeFOV
        Field of view with observer.
    states_info : list of tuple
        Each element is (desig, jd, pos_xyz).
    """
    states = [
        kete.State(
            desig=desig,
            jd=jd,
            pos=kete.Vector(pos, frame=kete.Frames.Ecliptic),
            vel=kete.Vector([0.0, 0.0, 0.0], frame=kete.Frames.Ecliptic),
            center_id=10,
        )
        for desig, jd, pos in states_info
    ]
    return kete.SimultaneousStates(states, fov=fov)


class TestSpiceLocatorSpins:
    """Test SpiceLocator spin support in calc_ephems."""

    def test_full_spin_and_unmatched_targets(
        self, sample_fov: kete.fov.ConeFOV
    ) -> None:
        """Full spin models populate spin columns; unmatched targets get NaNs."""
        sl = SpiceLocator(sample_fov, targets=["ceres", "mars"])
        ceres_spin = IAU_ASTEROID_SPINS["ceres"]
        obs_jd = sample_fov.observer.jd
        simul = _make_spice_simulstate(
            sample_fov,
            [
                ("ceres", obs_jd - 0.01, [2.5, 0.1, 0.0]),
                ("mars barycenter", obs_jd - 0.005, [1.5, 0.2, 0.0]),
            ],
        )
        sl.fov_check_simstates = [simul]

        sl.calc_ephems(compact=False, spins={"ceres": ceres_spin})

        assert sl.eph is not None
        by_desig = sl.eph.set_index("desig")
        for col in [
            "subsol_lat",
            "subobs_lat",
            "subsol_lon",
            "subobs_lon",
            "dhour_obs",
        ]:
            assert col in by_desig.columns
            assert np.isfinite(by_desig.loc["ceres", col])
            assert np.isnan(by_desig.loc["mars barycenter", col])

    def test_full_spin_and_pole_in_same_mapping(
        self, sample_fov: kete.fov.ConeFOV
    ) -> None:
        """Pole-only inputs populate latitudes but set longitudes/dhour_obs to NaN."""
        sl = SpiceLocator(sample_fov, targets=["ceres", "vesta"])
        ceres_spin = IAU_ASTEROID_SPINS["ceres"]
        vesta_pole = Pole(309.031, 42.235, frame="equatorial")
        obs_jd = sample_fov.observer.jd
        simul = _make_spice_simulstate(
            sample_fov,
            [
                ("ceres", obs_jd - 0.01, [2.5, 0.1, 0.0]),
                ("vesta", obs_jd - 0.008, [2.2, 0.3, 0.1]),
            ],
        )
        sl.fov_check_simstates = [simul]

        sl.calc_ephems(compact=False, spins={"ceres": ceres_spin, "vesta": vesta_pole})

        by_desig = sl.eph.set_index("desig")
        # Ceres: all finite
        assert np.isfinite(by_desig.loc["ceres", "subsol_lat"])
        assert np.isfinite(by_desig.loc["ceres", "subobs_lon"])
        assert np.isfinite(by_desig.loc["ceres", "dhour_obs"])

        # Vesta: latitudes finite, longitudes/dhour_obs NaN
        assert np.isfinite(by_desig.loc["vesta", "subsol_lat"])
        assert np.isfinite(by_desig.loc["vesta", "subobs_lat"])
        assert np.isnan(by_desig.loc["vesta", "subsol_lon"])
        assert np.isnan(by_desig.loc["vesta", "subobs_lon"])
        assert np.isnan(by_desig.loc["vesta", "dhour_obs"])

    def test_exact_key_semantics_ignored_unmatched(
        self, sample_fov: kete.fov.ConeFOV
    ) -> None:
        """Numeric or unmatched keys do not match emitted string designations."""
        sl = SpiceLocator(sample_fov, targets=["ceres"])
        obs_jd = sample_fov.observer.jd
        simul = _make_spice_simulstate(
            sample_fov, [("ceres", obs_jd - 0.01, [2.5, 0.1, 0.0])]
        )
        sl.fov_check_simstates = [simul]

        # Numeric designation "1" must not alias to emitted "ceres"
        sl.calc_ephems(compact=False, spins={"1": IAU_ASTEROID_SPINS["ceres"]})

        for col in [
            "subsol_lat",
            "subobs_lat",
            "subsol_lon",
            "subobs_lon",
            "dhour_obs",
        ]:
            assert col not in sl.eph.columns

    def test_light_time_retarded_emission_epoch_preserved(
        self, sample_fov: kete.fov.ConeFOV
    ) -> None:
        """Spin orientation is evaluated at the retarded target epoch, not obs epoch."""
        sl = SpiceLocator(sample_fov, targets=["ceres"])
        ceres_spin = IAU_ASTEROID_SPINS["ceres"]
        obs_jd = float(sample_fov.observer.jd)
        light_time_days = 0.0125  # ~18 minutes
        retarded_jd = obs_jd - light_time_days
        actual_dt_days = obs_jd - retarded_jd

        # Case 1: Target state has retarded JD
        simul_retarded = _make_spice_simulstate(
            sample_fov, [("ceres", retarded_jd, [2.5, 0.1, 0.0])]
        )
        sl.fov_check_simstates = [simul_retarded]
        sl.calc_ephems(compact=False, spins={"ceres": ceres_spin})
        lon_retarded = sl.eph.loc[0, "subsol_lon"]

        # Case 2: Target state at unretarded observation JD
        simul_obs = _make_spice_simulstate(
            sample_fov, [("ceres", obs_jd, [2.5, 0.1, 0.0])]
        )
        sl.fov_check_simstates = [simul_obs]
        sl.calc_ephems(compact=False, spins={"ceres": ceres_spin})
        lon_obs = sl.eph.loc[0, "subsol_lon"]

        # Expected shift in W(t) using actual floating JD difference
        expected_shift_deg = wrap360(float(ceres_spin.wdot) * actual_dt_days)
        actual_shift_deg = wrap360(lon_retarded - lon_obs)
        np.testing.assert_allclose(
            actual_shift_deg, expected_shift_deg, rtol=0, atol=1e-8
        )

    def test_multiple_fovs_with_unspun_only_fov(self, sample_fovlist) -> None:
        """Multiple FOVs concatenate cleanly when one FOV has only unspun targets."""
        sl = SpiceLocator(sample_fovlist, targets=["ceres", "mars"])
        ceres_spin = IAU_ASTEROID_SPINS["ceres"]
        fovs = list(sample_fovlist)

        # FOV 0: both ceres and mars
        # FOV 1: unspun mars ONLY (concatenation must fill missing spin columns with NaN)
        # FOV 2: ceres only
        simstates = [
            _make_spice_simulstate(
                fovs[0],
                [
                    ("ceres", fovs[0].observer.jd - 0.01, [2.5, 0.1, 0.0]),
                    ("mars barycenter", fovs[0].observer.jd - 0.005, [1.5, 0.2, 0.0]),
                ],
            ),
            _make_spice_simulstate(
                fovs[1],
                [("mars barycenter", fovs[1].observer.jd - 0.005, [1.5, 0.2, 0.0])],
            ),
            _make_spice_simulstate(
                fovs[2],
                [("ceres", fovs[2].observer.jd - 0.01, [2.5, 0.1, 0.0])],
            ),
        ]
        sl.fov_check_simstates = simstates

        sl.calc_ephems(compact=False, spins={"ceres": ceres_spin})

        assert len(sl.eph) == 4
        ceres_mask = sl.eph["desig"] == "ceres"
        mars_mask = sl.eph["desig"] == "mars barycenter"

        assert np.all(np.isfinite(sl.eph.loc[ceres_mask, "dhour_obs"]))
        assert np.all(np.isnan(sl.eph.loc[mars_mask, "dhour_obs"]))

    def test_mapping_proxy_accepted(self, sample_fov: kete.fov.ConeFOV) -> None:
        """MappingProxyType (read-only mapping) is accepted without error."""
        sl = SpiceLocator(sample_fov, targets=["ceres"])
        simul = _make_spice_simulstate(
            sample_fov, [("ceres", sample_fov.observer.jd - 0.01, [2.5, 0.1, 0.0])]
        )
        sl.fov_check_simstates = [simul]

        proxy_spins = MappingProxyType({"ceres": IAU_ASTEROID_SPINS["ceres"]})
        sl.calc_ephems(compact=False, spins=proxy_spins)

        assert "subsol_lat" in sl.eph.columns
        assert np.isfinite(sl.eph.loc[0, "subsol_lat"])

    def test_invalid_sequence_spins_raises_typeerror(
        self, sample_fov: kete.fov.ConeFOV
    ) -> None:
        """Non-Mapping spin sequences raise TypeError before state inspection."""
        sl = SpiceLocator(sample_fov, targets=["ceres"])
        ceres_spin = IAU_ASTEROID_SPINS["ceres"]

        # Validate non-mapping fails even before fov_spice_check is run
        assert sl.fov_check_simstates is None
        with pytest.raises(TypeError, match="spins must be a Mapping or None"):
            sl.calc_ephems(spins=[ceres_spin])

        # Validate non-mapping fails when fov_check_simstates is populated
        simul = _make_spice_simulstate(
            sample_fov, [("ceres", sample_fov.observer.jd - 0.01, [2.5, 0.1, 0.0])]
        )
        sl.fov_check_simstates = [simul]
        with pytest.raises(TypeError, match="spins must be a Mapping or None"):
            sl.calc_ephems(spins=("ceres", ceres_spin))

    def test_no_spins_preserves_default_output(
        self, sample_fov: kete.fov.ConeFOV
    ) -> None:
        """When spins is None, no subpoint columns are created."""
        sl = SpiceLocator(sample_fov, targets=["ceres"])
        simul = _make_spice_simulstate(
            sample_fov, [("ceres", sample_fov.observer.jd - 0.01, [2.5, 0.1, 0.0])]
        )
        sl.fov_check_simstates = [simul]

        sl.calc_ephems(compact=False, spins=None)

        for col in [
            "subsol_lat",
            "subobs_lat",
            "subsol_lon",
            "subobs_lon",
            "dhour_obs",
        ]:
            assert col not in sl.eph.columns

    def test_saved_compact_parquet_preserves_spin_columns(
        self, sample_fov: kete.fov.ConeFOV, tmp_path: Path
    ) -> None:
        """Saving compact parquet preserves new spin columns."""
        sl = SpiceLocator(sample_fov, targets=["ceres"])
        simul = _make_spice_simulstate(
            sample_fov, [("ceres", sample_fov.observer.jd - 0.01, [2.5, 0.1, 0.0])]
        )
        sl.fov_check_simstates = [simul]

        out_pq = tmp_path / "spice_spin_test.parquet"
        sl.calc_ephems(
            compact=True,
            output=out_pq,
            spins={"ceres": IAU_ASTEROID_SPINS["ceres"]},
        )

        assert out_pq.exists()
        loaded = load_compact_parq_ephem(out_pq)
        for col in [
            "subsol_lat",
            "subobs_lat",
            "subsol_lon",
            "subobs_lon",
            "dhour_obs",
        ]:
            assert col in loaded.columns
            np.testing.assert_allclose(loaded[col], sl.eph[col], rtol=1e-12)
