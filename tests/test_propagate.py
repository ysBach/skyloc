"""Tests for kete-backed propagation and ephemeris restoration."""

import logging

import kete
import numpy as np
import pandas as pd
import pytest

from skyloc.core import calc_ephems
from skyloc.keteutils._kete_compat import propagate_n_body
from skyloc.keteutils._kete_import import KETE_GE_3_3
from skyloc.configs import KETE_SBDB2KETECOLS
from skyloc.geometry import ecl2eq, wrap180
from skyloc.keteutils.propagate import (
    calc_geometries,
    make_nongravs_models,
    nongrav_parameters,
)
from tests.ephemeris_reference import (
    DIST_ATOL_AU,
    QUERY_ANGLE_ATOL_DEG,
    REFERENCE_TIMES_UTC,
    SMALL_BODY_ORBITS,
    TARGET_KEYS,
    _angle_delta_deg,
    _sun_observer,
    _to_tdb_jd,
    _wide_fov,
    reference_horizons_ephemeris,
    reference_state,
    reference_tdb_jd,
)

PROPAGATION_EPHEM_TARGETS = (
    "earth",
    "4",
    "15",
    "433",
    "saturn_barycenter",
)


class TestMakeNonGravModels:
    """Test non-gravitational model creation."""

    def test_asteroids_have_no_nongrav_models(self):
        """Asteroid rows with zero A1/A2/A3 should have no nongrav model."""
        rows = SMALL_BODY_ORBITS[SMALL_BODY_ORBITS["desig"].isin(["4", "15", "433"])]
        assert all(model is None for model in make_nongravs_models(rows))

    def test_comet_row_can_make_nongrav_model(self):
        """A comet row with nonzero A terms should receive a nongrav model."""
        row = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "C/2025 A6"].copy()
        row.loc[:, "A1"] = 1e-8

        models = make_nongravs_models(row)

        assert len(models) == 1
        assert models[0] is not None
        assert isinstance(models[0], kete.propagation.NonGravModel)

    def test_fitted_comet_law_is_forwarded_to_kete(self, monkeypatch):
        """A complete fitted JPL law reaches Kete without default replacement."""
        captured = {}

        def fake_new_comet(**kwargs):
            captured.update(kwargs)
            return object()

        monkeypatch.setattr(kete.propagation.NonGravModel, "new_comet", fake_new_comet)
        fitted = {
            "A1": 1.1e-8,
            "A2": -2.2e-8,
            "A3": 3.3e-8,
            "DT": 4.5,
            "alpha": 1.0,
            "r_0": 1.0,
            "m": 2.0,
            "n": 0.0,
            "k": 0.0,
        }

        models = make_nongravs_models(pd.DataFrame([fitted]))

        assert models[0] is not None
        expected = {
            "a1": fitted["A1"],
            "a2": fitted["A2"],
            "a3": fitted["A3"],
            "dt": fitted["DT"],
            "alpha": fitted["alpha"],
            "r_0": fitted["r_0"],
            "m": fitted["m"],
            "n": fitted["n"],
            "k": fitted["k"],
        }
        assert captured == expected

    def test_array_law_defaults_align_to_original_orbit_rows(self, monkeypatch):
        """Array defaults replace fitted-law values at matching orbit rows."""
        captured = []

        def fake_new_comet(**kwargs):
            captured.append(kwargs)
            return object()

        monkeypatch.setattr(kete.propagation.NonGravModel, "new_comet", fake_new_comet)
        orb = pd.DataFrame(
            {
                "is_comet": [True, True, True, True],
                "A1": [1.0, 0.0, 3.0, 0.0],
                "A2": [0.0, 0.0, 0.0, 0.0],
                "A3": [0.0, 0.0, 0.0, 0.0],
                "DT": [0.0, 0.0, 0.0, 0.0],
                "alpha": [np.nan, 9.0, 0.9, 8.0],
                "m": [np.nan, 7.0, 0.7, 6.0],
            }
        )

        models = make_nongravs_models(
            orb,
            m_ng=[True, False, True, False],
            alpha=[10.0, 20.0, 30.0, 40.0],
            r_0=[100.0, 200.0, 300.0, 400.0],
            m=[1000.0, 2000.0, 3000.0, 4000.0],
            n=[10000.0, 20000.0, 30000.0, 40000.0],
            k=[100000.0, 200000.0, 300000.0, 400000.0],
        )

        assert models[1] is None
        assert models[3] is None
        assert captured == [
            {
                "a1": 1.0,
                "a2": 0.0,
                "a3": 0.0,
                "dt": 0.0,
                "alpha": 10.0,
                "r_0": 100.0,
                "m": 1000.0,
                "n": 10000.0,
                "k": 100000.0,
            },
            {
                "a1": 3.0,
                "a2": 0.0,
                "a3": 0.0,
                "dt": 0.0,
                "alpha": 30.0,
                "r_0": 300.0,
                "m": 3000.0,
                "n": 30000.0,
                "k": 300000.0,
            },
        ]

    def test_array_law_defaults_reject_incompatible_length(self):
        """Array defaults must provide one value for every original orbit row."""
        orb = pd.DataFrame(
            {
                "is_comet": [True, True, True],
                "A1": [1.0, 0.0, 3.0],
                "A2": [0.0, 0.0, 0.0],
                "A3": [0.0, 0.0, 0.0],
                "DT": [0.0, 0.0, 0.0],
            }
        )

        with pytest.raises(ValueError, match="alpha.*length.*3"):
            make_nongravs_models(orb, alpha=[1.0, 2.0])

    def test_sbdb_mean_motion_is_not_read_as_radial_law_n(self):
        """SBDB mean motion never becomes the radial-law exponent n."""
        comet = {"is_comet": True, "A1": 1e-8, "A2": 1e-9, "A3": 0.0, "DT": 0.0}

        # An SBDB table saved before the rename has the mean motion as "n".
        with pytest.raises(ValueError, match="mean motion"):
            nongrav_parameters(pd.DataFrame([{**comet, "n": 0.119}]))

        # fetch_orb now names it "mean_motion", so the default n is used.
        renamed = pd.DataFrame([{**comet, "mean_motion": 0.119}])
        assert nongrav_parameters(renamed)[0]["n"] == 5.093
        assert KETE_SBDB2KETECOLS["n"] == "mean_motion"

    def test_asteroid_rows_default_to_inverse_square_law(self):
        """Asteroids get g(r) = (1 au / r)**2 unless the table gives values."""
        orb = pd.DataFrame(
            {
                "desig": ["C/2025 A6", "457175", "1999 RQ36"],
                "is_comet": [True, False, False],
                "A2": [1e-9, 1e-14, 1e-14],
                "alpha": [np.nan, np.nan, 0.5],
                "r_0": np.nan,
                "m": np.nan,
                "n": np.nan,
                "k": np.nan,
            }
        )
        comet, asteroid, given = nongrav_parameters(orb)
        law = ["alpha", "r_0", "m", "n", "k"]
        assert [comet[c] for c in law] == [0.1112620426, 2.808, 2.15, 5.093, 4.6142]
        assert [asteroid[c] for c in law] == [1.0, 1.0, 2.0, 0.0, 0.0]
        assert [given[c] for c in law] == [0.5, 1.0, 2.0, 0.0, 0.0]

    def test_sbdb_kind_selects_law_when_is_comet_is_absent(self):
        orb = pd.DataFrame({"desig": ["c", "a"], "kind": ["cu", "an"], "A2": 1e-9})
        comet, asteroid = nongrav_parameters(orb)
        assert (comet["r_0"], asteroid["r_0"]) == (2.808, 1.0)

    def test_prefix_selects_law_when_kind_columns_are_absent(self):
        orb = pd.DataFrame(
            {"desig": ["2001 OG108", "2017 U1"], "prefix": ["C", "A"], "A2": 1e-9}
        )
        comet, asteroid = nongrav_parameters(orb)
        assert (comet["r_0"], asteroid["r_0"]) == (2.808, 1.0)

    def test_designation_selects_law_as_last_resort(self, caplog):
        desigs = ["C/2025 A6", "73P-B", "1993 F2-P1", "433", "2000 SN17", "2040 P-L"]
        orb = pd.DataFrame({"desig": desigs, "A2": 1e-9})
        with caplog.at_level(logging.WARNING):
            parameters = nongrav_parameters(orb)
        assert [p["r_0"] for p in parameters] == [2.808] * 3 + [1.0] * 3
        assert "inferred from the designation for 6 rows" in caplog.text

    def test_no_type_column_raises(self):
        with pytest.raises(ValueError, match="tell asteroids from comets"):
            nongrav_parameters(pd.DataFrame({"A2": [1e-9]}))


class TestPropagateOutsideKernels:
    """Epochs outside the loaded planet kernels give NaN states on both versions."""

    @staticmethod
    def _state(desig, jd):
        return kete.State(
            desig=desig,
            jd=jd,
            pos=kete.Vector([1.5, 0.2, 0.1], frame=kete.Frames.Ecliptic),
            vel=kete.Vector([0.0, 0.015, 0.0], frame=kete.Frames.Ecliptic),
            center_id=10,
        )

    def test_old_epoch_is_nan_and_logged(self, caplog):
        states = [self._state("old", 1809031.5), self._state("new", 2460000.5)]
        with caplog.at_level(logging.ERROR):
            old, new = propagate_n_body(states, jd=2460100.5)
        assert old.desig == "old" and np.isnan(list(old.pos)).all()
        assert new.desig == "new" and np.isfinite(list(new.pos)).all()
        assert "1 of 2 states have epochs outside" in caplog.text
        assert "['old']" in caplog.text

    def test_old_epoch_raises_without_suppression(self):
        with pytest.raises(ValueError, match="outside the loaded SPICE"):
            propagate_n_body(
                [self._state("old", 1809031.5)], jd=2460100.5, suppress_errors=False
            )

    def test_target_outside_kernels_raises(self):
        with pytest.raises(ValueError, match="Target JD"):
            propagate_n_body([self._state("new", 2460000.5)], jd=1809031.5)


def _state_from_reference(utc_iso, target_key, desig=None):
    ref = reference_state(utc_iso, target_key)
    return kete.State(
        desig=target_key.replace("_", " ") if desig is None else desig,
        jd=_to_tdb_jd(utc_iso),
        pos=kete.Vector(ref["pos"], frame=kete.Frames.Ecliptic),
        vel=kete.Vector(ref["vel"], frame=kete.Frames.Ecliptic),
        center_id=10,
    )


def _ephemerides_from_reference_vectors(utc_iso):
    """Calculate light-delay-aware ephemerides from hard-coded Horizons vectors."""
    rows = {}

    if KETE_GE_3_3:
        sun_obs = _sun_observer(_to_tdb_jd(utc_iso))
        sun_fov = kete.fov.OmniDirectionalFOV(observer=sun_obs)
        earth_ss = kete.fov.fov_spice_check(["399"], [sun_fov])[0]
        eph, _ = calc_ephems(
            SMALL_BODY_ORBITS,
            [earth_ss],
            output=None,
            sort_by=None,
            add_jds=True,
            compact=False,
        )
        rows["earth"] = eph.iloc[0]

        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        geo_fov_omni = kete.fov.OmniDirectionalFOV(observer=observer_state)
        saturn_ss = kete.fov.fov_spice_check(["6"], [geo_fov_omni])[0]
        eph, _ = calc_ephems(
            SMALL_BODY_ORBITS,
            [saturn_ss],
            output=None,
            sort_by=None,
            add_jds=True,
            compact=False,
        )
        rows["saturn_barycenter"] = eph.iloc[0]

        geo_fov = _wide_fov(observer_state)
        states = [
            _state_from_reference(utc_iso, key)
            for key in ("4", "15", "433", "C/2025 A6")
        ]
        geo_ss0 = kete.SimultaneousStates(states, fov=geo_fov)
        geo_ss = kete.fov.fov_state_check(geo_ss0, [geo_fov])[0]
        eph, _ = calc_ephems(
            SMALL_BODY_ORBITS,
            [geo_ss],
            output=None,
            sort_by=None,
            add_jds=True,
            compact=False,
        )
        for _, row in eph.iterrows():
            key = (
                "saturn_barycenter"
                if row["desig"] == "saturn barycenter"
                else row["desig"]
            )
            rows[key] = row
    else:
        sun_fov = _wide_fov(_sun_observer(_to_tdb_jd(utc_iso)))
        earth_state = _state_from_reference(utc_iso, "earth", desig="earth")
        earth_ss0 = kete.SimultaneousStates([earth_state], fov=sun_fov)
        earth_ss = kete.fov.fov_state_check(earth_ss0, [sun_fov], dt_limit=3.0)[0]
        eph, _ = calc_ephems(
            SMALL_BODY_ORBITS,
            [earth_ss],
            output=None,
            sort_by=None,
            add_jds=True,
            compact=False,
        )
        rows["earth"] = eph.iloc[0]

        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        geo_fov = _wide_fov(observer_state)
        states = [
            _state_from_reference(utc_iso, key)
            for key in ("4", "15", "433", "C/2025 A6", "saturn_barycenter")
        ]
        geo_ss0 = kete.SimultaneousStates(states, fov=geo_fov)
        geo_ss = kete.fov.fov_state_check(geo_ss0, [geo_fov], dt_limit=3.0)[0]
        eph, _ = calc_ephems(
            SMALL_BODY_ORBITS,
            [geo_ss],
            output=None,
            sort_by=None,
            add_jds=True,
            compact=False,
        )

        for _, row in eph.iterrows():
            key = (
                "saturn_barycenter"
                if row["desig"] == "saturn barycenter"
                else row["desig"]
            )
            rows[key] = row

    return rows


def _assert_angle(got, expected, atol, label):
    assert _angle_delta_deg(got, expected) <= atol, (
        f"{label}: got {got}, expected {expected}"
    )


class TestReferenceVectorEphemerisRestoration:
    """Restore Horizons ephemerides from hard-coded Horizons vectors via kete."""

    def test_reference_times_are_utc_inputs(self):
        for utc_iso in REFERENCE_TIMES_UTC:
            expected = reference_tdb_jd(utc_iso)
            assert np.isclose(_to_tdb_jd(utc_iso), expected, atol=1e-10)

    @pytest.mark.parametrize("target_key", TARGET_KEYS)
    def test_reference_vectors_are_finite(self, target_key):
        for utc_iso in REFERENCE_TIMES_UTC:
            state = _state_from_reference(utc_iso, target_key)
            pos = np.array([state.pos[0], state.pos[1], state.pos[2]], dtype=float)
            vel = np.array([state.vel[0], state.vel[1], state.vel[2]], dtype=float)
            assert np.all(np.isfinite(pos))
            assert np.all(np.isfinite(vel))

    @pytest.mark.parametrize("target_key", PROPAGATION_EPHEM_TARGETS)
    def test_light_delay_ra_dec_matches_horizons_ephemerides(self, target_key):
        """Kete light-delay-aware RA/Dec matches Horizons to milli-arcsec scale."""
        for utc_iso in REFERENCE_TIMES_UTC:
            row = _ephemerides_from_reference_vectors(utc_iso)[target_key]
            ref = reference_horizons_ephemeris(target_key, utc_iso)

            _assert_angle(
                row["ra"],
                ref["ra"],
                QUERY_ANGLE_ATOL_DEG,
                f"{utc_iso} {target_key} ra",
            )
            _assert_angle(
                row["dec"],
                ref["dec"],
                QUERY_ANGLE_ATOL_DEG,
                f"{utc_iso} {target_key} dec",
            )

    @pytest.mark.parametrize("target_key", PROPAGATION_EPHEM_TARGETS)
    def test_light_delay_distances_match(self, target_key):
        """Kete light-delay-aware distances match Horizons references."""
        for utc_iso in REFERENCE_TIMES_UTC:
            row = _ephemerides_from_reference_vectors(utc_iso)[target_key]
            ref = reference_horizons_ephemeris(target_key, utc_iso)

            for col in ("r_hel", "r_obs"):
                assert np.isclose(row[col], ref[col], atol=DIST_ATOL_AU, rtol=1e-10), (
                    f"{utc_iso} {target_key} {col}: got {row[col]}, expected {ref[col]}"
                )

    @pytest.mark.xfail(
        raises=AssertionError,
        reason=(
            "Kete fov_state_check light-time correction from an observation-epoch "
            "vector leaves C/2025 A6 with a 0.01-0.03 arcsec residual against Horizons."
        ),
        strict=True,
    )
    def test_comet_light_delay_restoration_is_sub_001_arcsec(self):
        """Guard the remaining comet light-delay restoration residual."""
        for utc_iso in REFERENCE_TIMES_UTC:
            row = _ephemerides_from_reference_vectors(utc_iso)["C/2025 A6"]
            ref = reference_horizons_ephemeris("C/2025 A6", utc_iso)
            _assert_angle(
                row["ra"],
                ref["ra"],
                QUERY_ANGLE_ATOL_DEG,
                f"{utc_iso} C/2025 A6 ra",
            )
            _assert_angle(
                row["dec"],
                ref["dec"],
                QUERY_ANGLE_ATOL_DEG,
                f"{utc_iso} C/2025 A6 dec",
            )


class TestCalcGeometriesInvariants:
    """Basic local invariants for calc_geometries."""

    @pytest.mark.parametrize("equatorial_target", [False, True])
    def test_equatorial_fov_preserves_ecliptic_geometry(self, equatorial_target):
        """Equivalent frames give the same geometry, including lunar elongation."""
        utc_iso = REFERENCE_TIMES_UTC[0]
        observer = _state_from_reference(utc_iso, "earth", desig="geocenter")
        target = _state_from_reference(utc_iso, "15")
        base = calc_geometries(
            kete.SimultaneousStates([target], fov=_wide_fov(observer))
        )
        fov = kete.fov.ConeFOV(
            observer=observer.as_equatorial,
            pointing=kete.Vector([1, 0, 0], frame=kete.Frames.Equatorial),
            angle=180.0,
        )
        state = target.as_equatorial if equatorial_target else target
        actual = calc_geometries(kete.SimultaneousStates([state], fov=fov))

        assert actual.keys() == base.keys()
        for key in base:
            if key in ("desig", "elong_lead"):
                np.testing.assert_array_equal(actual[key], base[key], err_msg=key)
            else:
                np.testing.assert_allclose(
                    actual[key], base[key], rtol=0, atol=1e-10, err_msg=key
                )

    def test_elongation_and_leading_flag_use_target_observer_sun_geometry(self):
        """Elongation is unsigned and the flag identifies the leading side."""
        utc_iso = REFERENCE_TIMES_UTC[0]
        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        target_state = _state_from_reference(utc_iso, "15", desig="15")
        fov = _wide_fov(observer_state)
        ss = kete.SimultaneousStates([target_state], fov=fov)

        geoms = calc_geometries(ss)
        sun2obs = np.array(observer_state.pos, dtype=float)
        sun2target = np.array(target_state.pos, dtype=float)
        obs2target = sun2target - sun2obs
        cos_elong = np.dot(obs2target, -sun2obs) / (
            np.linalg.norm(obs2target) * np.linalg.norm(sun2obs)
        )
        expected = np.rad2deg(np.arccos(np.clip(cos_elong, -1.0, 1.0)))

        elong = geoms["elong"]
        elong_lead = geoms["elong_lead"]
        sun_eq = ecl2eq(-sun2obs)
        ra_sun = np.rad2deg(np.arctan2(sun_eq[1], sun_eq[0]))

        np.testing.assert_allclose(elong, expected, rtol=1e-12)
        np.testing.assert_array_equal(elong_lead, wrap180(geoms["ra"] - ra_sun) < 0)
        assert elong_lead.dtype == np.bool_

    def test_elong_lead_identifies_leading_and_trailing(self):
        """True means the target is west of the Sun in RA (Horizons "/L")."""
        jd = 2460000.5
        observer_state = kete.State(
            desig="geocenter",
            jd=jd,
            pos=kete.Vector([1.0, 0.0, 0.0], frame=kete.Frames.Ecliptic),
            vel=kete.Vector([0.0, 0.0, 0.0], frame=kete.Frames.Ecliptic),
            center_id=10,
        )
        target_states = [
            kete.State(
                desig="trailing",
                jd=jd,
                pos=kete.Vector([2.0, -1.0, 0.0], frame=kete.Frames.Ecliptic),
                vel=kete.Vector([0.0, 0.0, 0.0], frame=kete.Frames.Ecliptic),
                center_id=10,
            ),
            kete.State(
                desig="leading",
                jd=jd,
                pos=kete.Vector([2.0, 1.0, 0.0], frame=kete.Frames.Ecliptic),
                vel=kete.Vector([0.0, 0.0, 0.0], frame=kete.Frames.Ecliptic),
                center_id=10,
            ),
            kete.State(
                desig="opposition",
                jd=jd,
                pos=kete.Vector([2.0, 0.0, 0.0], frame=kete.Frames.Ecliptic),
                vel=kete.Vector([0.0, 0.0, 0.0], frame=kete.Frames.Ecliptic),
                center_id=10,
            ),
        ]
        ss = kete.SimultaneousStates(target_states, fov=_wide_fov(observer_state))

        geoms = calc_geometries(ss)

        np.testing.assert_allclose(geoms["elong"], [135.0, 135.0, 180.0])
        # Opposition: wrap180 maps the RA difference -180 to -180, so True.
        np.testing.assert_array_equal(geoms["elong_lead"], [False, True, True])

    def test_lunar_elong_is_default_and_uses_light_time_moon(self):
        """lunar_elong uses the Moon at the emission epoch, like the targets."""
        utc_iso = REFERENCE_TIMES_UTC[0]
        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        jd = observer_state.jd
        sun2obs = np.array(list(observer_state.pos), dtype=float)

        # Independent reference: iterate the Moon light time to convergence.
        ltime = 0.0
        for _ in range(5):
            moon = kete.spice.get_state("moon", jd - ltime)
            obs2moon = np.array(list(moon.pos), dtype=float) - sun2obs
            ltime = np.linalg.norm(obs2moon) / kete.constants.SPEED_OF_LIGHT_AUDAY
        moon_dir = obs2moon / np.linalg.norm(obs2moon)

        def _state(desig, pos):
            return kete.State(
                desig=desig,
                jd=jd,
                pos=kete.Vector(list(pos), frame=kete.Frames.Ecliptic),
                vel=kete.Vector([0.0, 0.0, 0.0], frame=kete.Frames.Ecliptic),
                center_id=10,
            )

        target_state = _state_from_reference(utc_iso, "15", desig="15")
        states = [
            target_state,
            _state("toward_moon", sun2obs + 3.0 * moon_dir),
            _state("away_from_moon", sun2obs - 3.0 * moon_dir),
        ]
        ss = kete.SimultaneousStates(states, fov=_wide_fov(observer_state))

        base = calc_geometries(ss, do_lunar_elong=False)
        assert "lunar_elong" not in base
        geoms = calc_geometries(ss)
        assert set(geoms) - set(base) == {"lunar_elong"}
        for key in base:
            np.testing.assert_array_equal(geoms[key], base[key])

        obs2target = np.array(list(target_state.pos), dtype=float) - sun2obs
        cos_le = obs2target @ moon_dir / np.linalg.norm(obs2target)
        expected = np.rad2deg(np.arccos(np.clip(cos_le, -1.0, 1.0)))
        # atol 1e-8 deg is the arccos round-off scale of the reference formula.
        np.testing.assert_allclose(
            geoms["lunar_elong"], [expected, 0.0, 180.0], atol=1e-8
        )

    def test_sky_motion_is_rate_norm(self):
        utc_iso = REFERENCE_TIMES_UTC[0]
        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        target_state = _state_from_reference(utc_iso, "15", desig="15")
        fov = _wide_fov(observer_state)
        ss = kete.SimultaneousStates([target_state], fov=fov)

        geoms = calc_geometries(ss, rates_in_arcsec_per_min=True)
        expected = np.hypot(geoms["racosdec_rate"], geoms["dec_rate"])

        np.testing.assert_allclose(geoms["sky_motion"], expected, rtol=1e-12)

    def test_galactic_coords_present_and_correct(self):
        import astropy.units as u
        from astropy.coordinates import SkyCoord

        utc_iso = REFERENCE_TIMES_UTC[0]
        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        target_state = _state_from_reference(utc_iso, "15", desig="15")
        fov = _wide_fov(observer_state)
        ss = kete.SimultaneousStates([target_state], fov=fov)

        geoms = calc_geometries(ss)
        assert "glx_lon" in geoms
        assert "glx_lat" in geoms

        c = SkyCoord(ra=geoms["ra"] * u.deg, dec=geoms["dec"] * u.deg, frame="icrs")
        # galactic longitude uses [0, 360); handle wrap when comparing
        l_astropy = c.galactic.l.deg
        diff_lon = np.mod(geoms["glx_lon"] - l_astropy + 180, 360) - 180
        # atol=1e-5 (~0.04 arcsec) covers the systematic from ecl2eq using a
        # fixed IAU 1976 mean obliquity rather than astropy's full frame chain.
        np.testing.assert_allclose(diff_lon, 0.0, atol=1e-5)
        np.testing.assert_allclose(geoms["glx_lat"], c.galactic.b.deg, atol=1e-5)

    def test_subpoints_are_pole_gated_and_latitudes_match_vectors(self):
        """calc_geometries adds subpoints only when a pole/spin is supplied."""
        from skyloc.geometry import Pole

        utc_iso = REFERENCE_TIMES_UTC[0]
        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        target_state = _state_from_reference(utc_iso, "15", desig="15")
        fov = _wide_fov(observer_state)
        ss = kete.SimultaneousStates([target_state], fov=fov)

        base = calc_geometries(ss)
        assert "subsol_lat" not in base
        assert "subobs_lat" not in base

        pole = Pole(0.0, 90.0, frame="ecliptic")
        geoms = calc_geometries(ss, pole=pole)

        sun2obj = np.array(
            [[target_state.pos[0], target_state.pos[1], target_state.pos[2]]],
            dtype=float,
        )
        sun2obs = np.array(
            [observer_state.pos[0], observer_state.pos[1], observer_state.pos[2]],
            dtype=float,
        )
        obs2obj = sun2obj - sun2obs
        expected_subsol_lat = np.rad2deg(
            np.arcsin((-sun2obj[:, 2]) / np.linalg.norm(sun2obj, axis=1))
        )
        expected_subobs_lat = np.rad2deg(
            np.arcsin((-obs2obj[:, 2]) / np.linalg.norm(obs2obj, axis=1))
        )

        np.testing.assert_allclose(geoms["subsol_lat"], expected_subsol_lat)
        np.testing.assert_allclose(geoms["subobs_lat"], expected_subobs_lat)
        assert "subsol_lon" not in geoms
        assert "subobs_lon" not in geoms

    def test_complete_spin_adds_subpoint_longitudes(self):
        """calc_geometries adds subpoint longitudes for complete IAU spin."""
        from skyloc.geometry import IAUSpin, Pole

        utc_iso = REFERENCE_TIMES_UTC[0]
        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        target_state = _state_from_reference(utc_iso, "15", desig="15")
        fov = _wide_fov(observer_state)
        ss = kete.SimultaneousStates([target_state], fov=fov)
        spin = IAUSpin(
            pole=Pole(0.0, 90.0, frame="ecliptic"),
            w0=0.0,
            wdot=360.0,
            t0=target_state.jd,
        )

        geoms = calc_geometries(ss, spin=spin)

        assert "subsol_lon" in geoms
        assert "subobs_lon" in geoms
        assert np.all((0.0 <= geoms["subsol_lon"]) & (geoms["subsol_lon"] < 360.0))
        assert np.all((0.0 <= geoms["subobs_lon"]) & (geoms["subobs_lon"] < 360.0))

    def test_spin_mapping_applies_subpoints_by_designation(self):
        """calc_geometries applies mapped spins only to matching designations."""
        from skyloc.geometry import IAUSpin, Pole

        utc_iso = REFERENCE_TIMES_UTC[0]
        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        target_state = _state_from_reference(utc_iso, "15", desig="15")
        other_state = _state_from_reference(utc_iso, "433", desig="433")
        fov = _wide_fov(observer_state)
        ss = kete.SimultaneousStates([target_state, other_state], fov=fov)
        spin = IAUSpin(
            pole=Pole(0.0, 90.0, frame="ecliptic"),
            w0=0.0,
            wdot=360.0,
            t0=target_state.jd,
        )

        geoms = calc_geometries(ss, spin={"15": spin})

        assert np.isfinite(geoms["subsol_lat"][0])
        assert np.isfinite(geoms["subobs_lat"][0])
        assert np.isfinite(geoms["subsol_lon"][0])
        assert np.isfinite(geoms["subobs_lon"][0])
        assert np.isnan(geoms["subsol_lat"][1])
        assert np.isnan(geoms["subobs_lat"][1])
        assert np.isnan(geoms["subsol_lon"][1])
        assert np.isnan(geoms["subobs_lon"][1])

    def test_spin_mapping_with_pole_emits_latitudes_only(self):
        """Mapped pole models emit latitude columns without longitude columns."""
        from skyloc.geometry import Pole

        utc_iso = REFERENCE_TIMES_UTC[0]
        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        target_state = _state_from_reference(utc_iso, "15", desig="15")
        other_state = _state_from_reference(utc_iso, "433", desig="433")
        fov = _wide_fov(observer_state)
        ss = kete.SimultaneousStates([target_state, other_state], fov=fov)

        geoms = calc_geometries(ss, spin={"15": Pole(0.0, 90.0, frame="ecliptic")})

        assert "subsol_lat" in geoms
        assert "subobs_lat" in geoms
        assert "subsol_lon" not in geoms
        assert "subobs_lon" not in geoms
        assert np.isfinite(geoms["subsol_lat"][0])
        assert np.isnan(geoms["subsol_lat"][1])

    def test_unknown_only_spin_mapping_emits_no_subpoint_columns(self):
        """Unknown-only spin mappings leave calc_geometries output minimal."""
        from skyloc.geometry import Pole

        utc_iso = REFERENCE_TIMES_UTC[0]
        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        target_state = _state_from_reference(utc_iso, "15", desig="15")
        fov = _wide_fov(observer_state)
        ss = kete.SimultaneousStates([target_state], fov=fov)

        geoms = calc_geometries(ss, spin={"missing": Pole(0.0, 90.0, frame="ecliptic")})

        assert "subsol_lat" not in geoms
        assert "subobs_lat" not in geoms
        assert "subsol_lon" not in geoms
        assert "subobs_lon" not in geoms

    def test_spin_mapping_rejects_global_pole(self):
        """Mapped spin models cannot be combined with a global pole."""
        from skyloc.geometry import Pole

        utc_iso = REFERENCE_TIMES_UTC[0]
        observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
        target_state = _state_from_reference(utc_iso, "15", desig="15")
        fov = _wide_fov(observer_state)
        ss = kete.SimultaneousStates([target_state], fov=fov)

        with pytest.raises(ValueError, match="pole.*spin|spin.*pole"):
            calc_geometries(
                ss,
                pole=Pole(0.0, 90.0, frame="ecliptic"),
                spin={"15": Pole(0.0, 90.0, frame="ecliptic")},
            )


def test_calc_ephems_lunar_elong_column_is_default():
    """calc_ephems adds lunar_elong unless lunar_elong=False."""
    utc_iso = REFERENCE_TIMES_UTC[0]
    observer_state = _state_from_reference(utc_iso, "earth", desig="geocenter")
    geo_fov = _wide_fov(observer_state)
    states = [_state_from_reference(utc_iso, key) for key in ("4", "15", "433")]
    geo_ss0 = kete.SimultaneousStates(states, fov=geo_fov)
    if KETE_GE_3_3:
        geo_ss = kete.fov.fov_state_check(geo_ss0, [geo_fov])[0]
    else:
        geo_ss = kete.fov.fov_state_check(geo_ss0, [geo_fov], dt_limit=3.0)[0]
    kwargs = dict(output=None, sort_by=None, compact=False)

    eph, _ = calc_ephems(SMALL_BODY_ORBITS, [geo_ss], lunar_elong=False, **kwargs)
    assert "lunar_elong" not in eph.columns
    eph, _ = calc_ephems(SMALL_BODY_ORBITS, [geo_ss], **kwargs)
    direct = calc_geometries(geo_ss)
    lunar_by_desig = dict(zip(direct["desig"], direct["lunar_elong"]))
    np.testing.assert_allclose(
        eph["lunar_elong"].to_numpy(),
        [lunar_by_desig[d] for d in eph["desig"]],
        rtol=0,
        atol=0,
    )
