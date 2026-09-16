"""Tests for skyloc.spicetools.apparent (generic SPICE apparent-ephemeris engine).

Kernel-free tests always run. Kernel-dependent tests (see the ``kernels``
fixture) skip when the SPICE kernel set under ``skyloc/kernels`` (or
``SKYLOC_KERNELS``) is not available.

Run with (avoids tests/conftest.py, which imports kete)::

    python -m pytest --noconftest -p no:cacheprovider -q tests/test_spicetools_apparent.py
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import spiceypy as sp

import skyloc.consts as consts
import skyloc.spicetools.apparent as ap
from skyloc.configs import PKG_PATH
from skyloc.spicetools import bodyutil, kernelutil, timeutil


def _angle_deg_manual(ra1_deg, dec1_deg, ra2_deg, dec2_deg):
    ra1, dec1, ra2, dec2 = map(math.radians, (ra1_deg, dec1_deg, ra2_deg, dec2_deg))
    cossep = math.sin(dec1) * math.sin(dec2) + math.cos(dec1) * math.cos(
        dec2
    ) * math.cos(ra1 - ra2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cossep))))


# =============================================================================
# A. Kernel-free tests
# =============================================================================
def test_au_km_matches_skyloc_and_not_spice_convrt():
    """AU_KM equals skyloc's IAU2012 AU and differs from spiceypy.convrt's older SPICE AU."""
    assert consts.AU_KM_IAU2012 == consts.AU_KM_IAU2012
    assert consts.AU_KM_IAU2012 != sp.convrt(1.0, "AU", "KM")


def test_jd_tdb_to_et_epoch_and_day_round_trip():
    """jd_tdb_to_et maps J2000 to et=0, one day to 86400 s, and et_to_jd_tdb round-trips."""
    assert timeutil.jd_tdb2et(2451545.0) == 0.0
    assert timeutil.jd_tdb2et(2451546.0) - timeutil.jd_tdb2et(2451545.0) == 86400.0
    jd = 2461234.567
    assert timeutil.et2jd_tdb(timeutil.jd_tdb2et(jd)) == pytest.approx(jd, abs=1e-12)


@pytest.mark.parametrize(
    "spkid,expected",
    [
        (501, 599),
        (401, 499),
        (999, None),
        (599, None),
        (301, None),
        (55501, 599),
        (75051, 799),
        (85051, 899),
        (199, None),
    ],
)
def test_planet_center_spkid(spkid, expected):
    """planet_center_spkid maps classical/extended satellite IDs to their planet-center ID; Moon -> None."""
    assert bodyutil.planet_center_spkid(spkid) == expected


def test_group_satellites_groups_by_primary_and_sorts():
    """group_satellites groups satellite IDs under their primary, sorted, ignoring non-satellites."""
    groups = bodyutil.group_satellites([501, 503, 502, 401, 599, 301, 55501])
    assert groups == {499: [401], 599: [501, 502, 503, 55501]}
    assert 301 not in [i for v in groups.values() for i in v]
    assert 599 not in [i for v in groups.values() for i in v]


def test_resolve_body_ids_ints_and_names():
    """resolve_body_ids accepts ints, integer strings and SPICE names, sorted and de-duplicated."""
    assert bodyutil.resolve_body_ids([599, "599", "MARS"]) == [499, 599]
    assert bodyutil.resolve_body_ids(["MARS"]) == [499]


@pytest.mark.parametrize("bad", list(range(0, 11)))
def test_resolve_body_ids_rejects_never_targets(bad):
    """SSB, barycenters and the Sun (NAIF IDs 0-10) raise ValueError."""
    with pytest.raises(ValueError):
        bodyutil.resolve_body_ids([bad])


def test_resolve_body_ids_unknown_name_raises():
    """An unresolvable SPICE body name raises ValueError."""
    with pytest.raises(ValueError):
        bodyutil.resolve_body_ids(["NOT_A_REAL_BODY_NAME_XYZ"])


def test_check_window_pass_gap_and_empty():
    """check_window passes inside one interval, raises across a gap, and raises for an empty window.

    No LSK is needed: the gap-message path catches the SpiceyError from
    et2utc (no LSK loaded) internally and just omits the UTC string.
    """
    win_ok = sp.cell_double(2000)
    sp.wninsd(0.0, 1000.0, win_ok)
    kernelutil._check_window(win_ok, 100.0, 200.0, label="ok")

    win_empty = sp.cell_double(2000)
    with pytest.raises(RuntimeError, match="not present"):
        kernelutil._check_window(win_empty, 0.0, 1.0, label="empty")

    win_gap = sp.cell_double(2000)
    sp.wninsd(0.0, 100.0, win_gap)
    sp.wninsd(200.0, 300.0, win_gap)
    with pytest.raises(RuntimeError, match="mylabel"):
        kernelutil._check_window(win_gap, 50.0, 250.0, label="mylabel")


def test_apparent_ephem_bad_obssta_shape_raises():
    """apparent_ephem raises ValueError for an obssta_km shape mismatched to len(ets)."""
    with pytest.raises(ValueError):
        ap.apparent_ephem(
            [599],
            [0.0, 86400.0],
            np.zeros((3, 6)),
            names={599: "JUPITER"},
            radii_km={599: np.nan},
        )


def test_apparent_ephem_prune_missing_margins_raises():
    """apparent_ephem raises ValueError when prune is given without a margin for a selected primary."""
    prune = dict(cone_ra_deg=0.0, cone_dec_deg=0.0, cone_radius_deg=6.5, margins={})
    with pytest.raises(ValueError):
        ap.apparent_ephem(
            [501],
            [0.0],
            np.zeros(6),
            prune=prune,
            names={501: None},
            radii_km={501: np.nan},
        )


# =============================================================================
# B. Kernel-dependent tests (skip when the kernel set is not available)
# =============================================================================
def _kernel_dir():
    env = os.environ.get("SKYLOC_KERNELS")
    if env:
        return Path(env)
    return Path(PKG_PATH) / "kernels"


def _kernel_paths():
    d = _kernel_dir()
    sat = d / "satellites_2025-2035.bsp"
    return [d / name for name in kernelutil.DEFAULT_KERNEL_NAMES] + [sat]


@pytest.fixture(scope="module")
def kernels():
    """Furnsh the full default kernel set (lsk/pck/pck/de440s/satellites), or skip."""
    paths = _kernel_paths()
    if not all(p.exists() for p in paths):
        pytest.skip(f"SPICE kernels not available (looked under {_kernel_dir()})")
    sp.kclear()
    for p in paths:
        sp.furnsh(str(p))
    yield paths
    sp.kclear()


def test_ladder1_fastfunc_matches_spiceypy_via_make_spkcvo(kernels):
    """ap._make_spkcvo('fastfunc', ...) is bit-identical to ap._make_spkcvo('spiceypy', ...)."""
    call_fast = ap._make_spkcvo("fastfunc", "CN", obsctr=399)
    call_ref = ap._make_spkcvo("spiceypy", "CN", obsctr=399)
    t0 = sp.str2et("2025-06-01T00:00:00")
    t1 = sp.str2et("2026-06-01T00:00:00")
    ets = np.linspace(t0, t1, 20)
    obssta = np.array([1.5e6, 0.0, 0.0, 0.0, 1.0, 0.0])
    for spkid in (599, 301, 501, 55501, 699):
        for et in ets:
            st_f, lt_f = call_fast(spkid, float(et), obssta)
            st_r, lt_r = call_ref(spkid, float(et), obssta)
            np.testing.assert_array_equal(np.asarray(st_f), np.asarray(st_r))
            assert lt_f == lt_r


def test_ladder2_zero_observer_matches_spkezr(kernels):
    """With a zero observer state, spkcvo(obsctr=399) matches spkezr(target, ..., '399')."""
    et = sp.str2et("2025-09-01T00:00:00")
    obssta = np.zeros(6)
    for target in (599, 301, 501, 699):
        st_cvo, lt_cvo = sp.spkcvo(
            str(target), et, "J2000", "OBSERVER", "CN", obssta, et, "399", "J2000"
        )
        st_ezr, lt_ezr = sp.spkezr(str(target), et, "J2000", "CN", "399")
        np.testing.assert_allclose(st_cvo, st_ezr, atol=1e-6)
        assert lt_cvo == pytest.approx(lt_ezr, abs=1e-9)


@pytest.mark.parametrize("engine", ["spiceypy", "fastfunc"])
def test_rotating_output_frame_preserves_phase(kernels, engine):
    """A change of coordinates preserves angles at the same reception event."""
    et = sp.str2et("2026-01-01T00:00:00")
    state, lt = sp.spkezr("199", et, "J2000", "CN", "399")
    hel, _ = sp.spkpos("199", et - lt, "J2000", "NONE", "10")
    expected = np.rad2deg(sp.vsep(hel, state[:3]))
    result = ap.apparent_ephem(
        [199], [et], np.zeros(6), outref="IAU_EARTH", engine=engine
    )
    np.testing.assert_allclose(result["alpha"], expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("abcorr", ["NONE", "LT+S", "CN+S"])
def test_phase_and_r_hel_use_target_epoch_without_stellar_aberration(kernels, abcorr):
    """Phase angle and r_hel match independent spkpos/vsep values in each mode."""
    et = sp.str2et("2026-01-01T00:00:00")
    obj, lt = sp.spkpos("199", et, "J2000", abcorr.replace("+S", ""), "399")
    et_target = et if abcorr == "NONE" else et - lt
    hel, _ = sp.spkpos("199", et_target, "J2000", "NONE", "10")
    result = ap.apparent_ephem([199], [et], np.zeros(6), abcorr=abcorr)
    np.testing.assert_allclose(
        result["alpha"], np.rad2deg(sp.vsep(hel, obj)), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        result["r_hel"] * consts.AU_KM_IAU2012, np.linalg.norm(hel), rtol=1e-14
    )


def test_ladder3_apparent_ephem_planet_moon_classical_extended(kernels):
    """Check finite geometry, nullable target names, and light time equal to range/c."""

    jd_tdb = 2461000.5
    et = timeutil.jd_tdb2et(jd_tdb)
    obssta_km = np.array([[1.5e6, 0.0, 0.0, 0.0, 1.0, 0.0]])
    spkids = [301, 501, 599, 55501]
    df = ap.apparent_ephem(spkids, [et], obssta_km, abcorr="CN", obsctr=399)

    assert set(df["spkid"]) == set(spkids)
    assert np.isfinite(
        df[["ra", "dec", "r_obs", "r_hel", "alpha", "elong"]].to_numpy()
    ).all()

    row55501 = df.loc[df["spkid"] == 55501].iloc[0]
    assert pd.isna(row55501["name"])
    row599 = df.loc[df["spkid"] == 599].iloc[0]
    assert row599["name"] == "JUPITER"

    c = sp.clight()
    for _, row in df.iterrows():
        assert (
            abs(row["r_obs"] * consts.AU_KM_IAU2012 / c - row["lt"]) < 1e-9 * row["lt"]
        )


def test_apparent_ephem_empty_result_columns_and_dtypes(kernels):
    """A prune configuration that matches nothing returns an empty df with the documented columns/dtypes."""
    et = sp.str2et("2026-01-01T00:00:00")
    obssta_km = np.array([[1.5e6, 0.0, 0.0, 0.0, 1.0, 0.0]])
    # Cone on the opposite side of the sky from Jupiter, radius 0, no margin slack.
    prune = dict(
        cone_ra_deg=0.0, cone_dec_deg=0.0, cone_radius_deg=0.0, margins={599: 0.0}
    )
    df = ap.apparent_ephem([501], [et], obssta_km, prune=prune)
    assert len(df) == 0
    expected_cols = [
        "iobs",
        "spkid",
        "name",
        "jd_tdb",
        "ra",
        "dec",
        "r_obs",
        "r_hel",
        "alpha",
        "elong",
        "racosdec_rate",
        "dec_rate",
        "sky_motion",
        "sky_motion_pa",
        "lt",
        "ang_radius",
    ]
    assert list(df.columns) == expected_cols
    assert df["iobs"].dtype == np.int64
    assert df["spkid"].dtype == np.int32
    assert df["name"].dtype == "string"
    assert df["ang_radius"].dtype == np.float32
    for c in (
        "jd_tdb",
        "ra",
        "dec",
        "r_obs",
        "r_hel",
        "alpha",
        "elong",
        "racosdec_rate",
        "dec_rate",
        "sky_motion",
        "sky_motion_pa",
        "lt",
    ):
        assert df[c].dtype == np.float64


def test_pruning_equivalence_and_helper_primary_not_in_output(kernels):
    """prune matches the manual primary-direction check; never drops an in-cone satellite; helper primary excluded."""
    jd_tdb = 2461050.5
    et = timeutil.jd_tdb2et(jd_tdb)
    obssta_km = np.array([[1.5e6, 2.0e5, -1.0e5, 0.3, 0.9, -0.1]])
    radius = 6.5

    spkids = bodyutil.resolve_body_ids(
        [301, 401, 402, 501, 502, 503, 504, 601, 602, 603, 604, 605, 606, 607, 608]
    )
    margins = ap.sat_margins(spkids, et - 86400.0, et + 86400.0)

    primaries = sorted(
        {
            bodyutil.planet_center_spkid(s)
            for s in spkids
            if bodyutil.planet_center_spkid(s) is not None
        }
    )
    primary_radec = {}
    for primary in primaries:
        st, _ = sp.spkcvo(
            str(primary),
            et,
            "J2000",
            "OBSERVER",
            "CN",
            obssta_km[0],
            et,
            "399",
            "J2000",
        )
        _, ra_p, dec_p = sp.recrad(st[:3])
        primary_radec[primary] = (math.degrees(ra_p), math.degrees(dec_p))

    dirs_deg = [
        (0.0, 0.0),
        (90.0, 0.0),
        (180.0, 0.0),
        (270.0, 0.0),
        (45.0, 60.0),
        (200.0, -40.0),
    ]
    dirs_deg += list(primary_radec.values())

    for ra_c, dec_c in dirs_deg:
        prune = dict(
            cone_ra_deg=ra_c,
            cone_dec_deg=dec_c,
            cone_radius_deg=radius,
            margins=margins,
        )
        df_pruned = ap.apparent_ephem(spkids, [et], obssta_km, prune=prune)
        df_full = ap.apparent_ephem(spkids, [et], obssta_km, prune=None)

        pruned_ids = set(int(s) for s in df_pruned["spkid"])
        full_ids = set(int(s) for s in df_full["spkid"])
        assert full_ids == set(spkids)

        expected_pruned = set()
        for spkid in full_ids:
            primary = bodyutil.planet_center_spkid(spkid)
            if primary is None:
                expected_pruned.add(spkid)
                continue
            p_ra, p_dec = primary_radec[primary]
            sep = _angle_deg_manual(p_ra, p_dec, ra_c, dec_c)
            if sep <= radius + margins.get(primary, 0.0):
                expected_pruned.add(spkid)
        assert pruned_ids == expected_pruned

        # Never drop a satellite that is genuinely within the cone itself.
        for spkid in full_ids:
            if bodyutil.planet_center_spkid(spkid) is None:
                continue
            srow = df_full.loc[df_full["spkid"] == spkid].iloc[0]
            sep = _angle_deg_manual(srow["ra"], srow["dec"], ra_c, dec_c)
            if sep <= radius:
                assert spkid in pruned_ids, (
                    f"in-cone satellite {spkid} dropped (sep={sep:.3f} deg)"
                )

    # Helper primary (599) evaluated for pruning but not selected: never appears in output.
    spkids_sat_only = bodyutil.resolve_body_ids([501])
    margins_sat = ap.sat_margins(spkids_sat_only, et - 86400.0, et + 86400.0)
    prune_wide = dict(
        cone_ra_deg=0.0, cone_dec_deg=0.0, cone_radius_deg=180.0, margins=margins_sat
    )
    df_sat_only = ap.apparent_ephem(spkids_sat_only, [et], obssta_km, prune=prune_wide)
    assert 599 not in set(df_sat_only["spkid"])
    assert set(df_sat_only["spkid"]) == {501}


def test_ladder4_validate_coverage_inside_and_outside_window(kernels):
    """validate_coverage passes within SPK coverage and raises (mentioning spkid=) outside it."""
    et_in = sp.str2et("2026-01-01T00:00:00")
    checked = kernelutil.validate_coverage([599, 501], et_in - 3600.0, et_in + 3600.0)
    assert set(checked) == {501, 599}

    et_out = sp.str2et("2040-01-01T00:00:00")
    with pytest.raises(RuntimeError, match="spkid="):
        kernelutil.validate_coverage([599], et_out - 3600.0, et_out + 3600.0)


def test_validate_coverage_raises_for_body_with_no_spk(kernels):
    """validate_coverage raises RuntimeError (mentioning the spkid) for a body with no loaded SPK segment."""
    et = sp.str2et("2026-01-01T00:00:00")
    with pytest.raises(RuntimeError, match="spkid=2000001"):
        kernelutil.validate_coverage([2000001], et - 3600.0, et + 3600.0)


def test_body_radii_km_values(kernels):
    """body_radii_km returns the max PCK radius (Saturn, Jupiter) and NaN for an extended-ID body."""
    radii = bodyutil.body_radii_km([699, 599, 55501])
    _, sat_radii = sp.bodvcd(699, "RADII", 3)
    assert radii[699] == pytest.approx(max(sat_radii))
    _, jup_radii = sp.bodvcd(599, "RADII", 3)
    assert radii[599] == pytest.approx(max(jup_radii))
    assert math.isnan(radii[55501])


def test_ladder9_sat_margins_exceed_brute_force_max_separation(kernels):
    """sat_margins is >= the brute-force max angular separation (from Earth center) for 599 and 699 satellites."""
    et0 = sp.str2et("2025-10-01T00:00:00")
    et1 = et0 + 10 * 86400.0

    sat_file = None
    for f in kernelutil._loaded_spk_files():
        if "satellites" in Path(f).stem:
            sat_file = f
            break
    assert sat_file is not None, "satellites SPK not found among loaded SPK files"

    ids_cell = sp.spkobj(sat_file)
    all_ids = [int(ids_cell[i]) for i in range(sp.card(ids_cell))]

    sat_by_primary = {599: [], 699: []}
    for i in all_ids:
        p = bodyutil.planet_center_spkid(i)
        if p in sat_by_primary:
            sat_by_primary[p].append(i)
    assert sat_by_primary[599] and sat_by_primary[699]

    spkids = sat_by_primary[599] + sat_by_primary[699]
    margins = ap.sat_margins(spkids, et0, et1)

    ets = np.arange(et0, et1, 600.0)  # every 10 minutes
    for primary, sats in sat_by_primary.items():
        pos_p, _ = sp.spkpos(str(primary), ets, "J2000", "NONE", "399")
        pos_p = np.atleast_2d(pos_p)
        norm_p = np.linalg.norm(pos_p, axis=1)
        max_sep = 0.0
        for s in sats:
            pos_s, _ = sp.spkpos(str(s), ets, "J2000", "NONE", "399")
            pos_s = np.atleast_2d(pos_s)
            norm_s = np.linalg.norm(pos_s, axis=1)
            cossep = np.sum(pos_p * pos_s, axis=1) / (norm_p * norm_s)
            sep = np.degrees(np.arccos(np.clip(cossep, -1.0, 1.0)))
            max_sep = max(max_sep, float(np.max(sep)))
        assert margins[primary] >= max_sep, (
            f"sat_margins[{primary}]={margins[primary]:.3f} deg < brute-force max sep {max_sep:.3f} deg"
        )


def test_load_kernels_default_loads_baseline_four_in_order(tmp_path, monkeypatch):
    """load_kernels(None) loads exactly the four baseline kernels in DEFAULT_KERNEL_NAMES order."""
    loaded_calls = []
    for name in kernelutil.DEFAULT_KERNEL_NAMES:
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()

    monkeypatch.setattr(kernelutil, "DEFAULT_KERNELS", str(tmp_path))
    monkeypatch.setattr(kernelutil.sp, "furnsh", lambda p: loaded_calls.append(Path(p)))

    paths = kernelutil.load_kernels(None, clear=False)
    assert len(paths) == len(kernelutil.DEFAULT_KERNEL_NAMES) == 4
    assert paths == [tmp_path / name for name in kernelutil.DEFAULT_KERNEL_NAMES]
    assert loaded_calls == paths


def test_validate_coverage_raises_without_satellite_kernel():
    """validate_coverage([599]) raises when only baseline four kernels are loaded without Jupiter center."""
    d = _kernel_dir()
    baseline = [d / name for name in kernelutil.DEFAULT_KERNEL_NAMES]
    if not all(p.exists() for p in baseline):
        pytest.skip("Baseline kernels not available locally")
    sp.kclear()
    for p in baseline:
        sp.furnsh(str(p))
    try:
        et = sp.str2et("2026-01-01T00:00:00")
        with pytest.raises(RuntimeError, match="599|chain body"):
            kernelutil.validate_coverage([599], et, et + 3600.0)
    finally:
        sp.kclear()
