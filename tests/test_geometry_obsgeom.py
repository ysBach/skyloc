"""Numerical contracts and calc_geometries parity for skyloc.geometry.obsgeom."""

import numpy as np
import pytest

from skyloc.geometry.obsgeom import (
    ang_radius_deg,
    observer_geometry,
    radec_rates,
    sky_motion_pa,
)


def _frozen_calc_geometries_core(sun2obj_xyz, sun2obs_xyz):
    """Verbatim NumPy math of calc_geometries before the core extraction."""
    obs2obj_xyz = sun2obj_xyz - sun2obs_xyz
    r_obs = np.linalg.norm(obs2obj_xyz, axis=1)
    sun2obs_dist = np.linalg.norm(sun2obs_xyz)
    r_hel = np.linalg.norm(sun2obj_xyz, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_elong = -np.sum(obs2obj_xyz * sun2obs_xyz, axis=1) / (r_obs * sun2obs_dist)
        cos_alpha = np.sum(obs2obj_xyz * sun2obj_xyz, axis=1) / (r_obs * r_hel)
    elong = np.rad2deg(np.arccos(np.clip(cos_elong, -1.0, 1.0)))
    cos_alpha = np.clip(cos_alpha, -1, 1)
    return {
        "r_obs": r_obs,
        "r_hel": r_hel,
        "alpha": np.rad2deg(np.arccos(cos_alpha)),
        "elong": elong,
    }


@pytest.fixture
def random_geometry():
    rng = np.random.default_rng(42)
    sun2obs = np.array([0.98, 0.21, -0.0001])
    sun2obj = rng.normal(size=(2000, 3)) * rng.uniform(0.3, 40, size=(2000, 1))
    return sun2obj, sun2obs


def test_parity_with_frozen_calc_geometries(random_geometry):
    """Kete adapter inputs reproduce the old calc_geometries numbers."""
    sun2obj, sun2obs = random_geometry
    ref = _frozen_calc_geometries_core(sun2obj, sun2obs)
    new = observer_geometry(sun2obj - sun2obs, sun2obj, -sun2obs)
    np.testing.assert_array_equal(new["r_obs"], ref["r_obs"])
    np.testing.assert_array_equal(new["r_hel"], ref["r_hel"])
    # atan2 vs clipped arccos: identical except arccos round-off near 0/180 deg.
    np.testing.assert_allclose(new["alpha"], ref["alpha"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(new["elong"], ref["elong"], rtol=0, atol=1e-6)


def test_parity_frozen_sky_motion(random_geometry):
    """sky_motion_pa matches the old hypot/arctan2 expressions exactly."""
    rng = np.random.default_rng(1)
    ra_r, dec_r = rng.normal(size=(2, 500))
    motion, pa = sky_motion_pa(ra_r, dec_r)
    np.testing.assert_array_equal(motion, np.hypot(ra_r, dec_r))
    np.testing.assert_array_equal(pa, np.rad2deg(np.arctan2(ra_r, dec_r)))


def test_small_angles_are_accurate():
    """atan2 keeps alpha precise near 0 deg where arccos loses ~1e-6 deg."""
    sun2obj = np.array([[5.0, 0.0, 0.0]])
    eps = 1e-9
    obs2obj = np.array([[4.0, 4.0 * np.tan(eps), 0.0]])
    g = observer_geometry(obs2obj, sun2obj, -(sun2obj - obs2obj))
    np.testing.assert_allclose(g["alpha"], np.rad2deg(eps), rtol=1e-6)


def test_orthogonal_and_opposition():
    """alpha = elong = 90 for an orthogonal triangle; alpha = 0 at opposition."""
    g = observer_geometry([[0.0, 1.0, 0.0]], [[1.0, 1.0, 0.0]], [1.0, 0.0, 0.0])
    np.testing.assert_allclose([g["alpha"][0], g["elong"][0]], [45.0, 90.0])
    g = observer_geometry([[2.0, 0, 0]], [[3.0, 0, 0]], [-1.0, 0, 0])
    np.testing.assert_allclose([g["alpha"][0], g["elong"][0]], [0.0, 180.0], atol=1e-12)


def test_zero_length_vector_gives_nan_like_arccos_form():
    """Observer at the object (obs2obj = 0) has no phase angle or elongation: NaN, as before."""
    sun2obj = np.array([[2.0, 0.0, 0.0], [3.0, 1.0, 0.0]])
    sun2obs = np.array([2.0, 0.0, 0.0])
    ref = _frozen_calc_geometries_core(sun2obj, sun2obs)
    new = observer_geometry(sun2obj - sun2obs, sun2obj, -sun2obs)
    assert np.isnan(new["alpha"][0]) and np.isnan(new["elong"][0])
    assert np.isnan(ref["alpha"][0]) and np.isnan(ref["elong"][0])
    np.testing.assert_allclose(new["alpha"][1], ref["alpha"][1], atol=1e-6)
    np.testing.assert_allclose(new["elong"][1], ref["elong"][1], atol=1e-6)


def test_alpha_and_dists_flags_only_omit_keys(random_geometry):
    """alpha/dists=False omit their keys; every remaining value is bit-identical."""
    sun2obj, sun2obs = random_geometry
    full = observer_geometry(sun2obj - sun2obs, sun2obj, -sun2obs)
    assert set(full) == {"elong", "alpha", "r_obs", "r_hel"}
    no_alpha = observer_geometry(sun2obj - sun2obs, sun2obj, -sun2obs, alpha=False)
    assert set(no_alpha) == {"elong", "r_obs", "r_hel"}
    no_dists = observer_geometry(sun2obj - sun2obs, sun2obj, -sun2obs, dists=False)
    assert set(no_dists) == {"elong", "alpha"}
    lean = observer_geometry(
        sun2obj - sun2obs, sun2obj, -sun2obs, alpha=False, dists=False
    )
    assert set(lean) == {"elong"}
    for sub in (no_alpha, no_dists, lean):
        for key in sub:
            np.testing.assert_array_equal(sub[key], full[key])


def test_lunar_elong_is_object_observer_moon_angle():
    """obs2moon adds only lunar_elong; the other values are bit-identical."""
    obs2obj = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, -3.0, 0.0]])
    obs2sun = np.array([-1.0, 0.0, 0.0])
    sun2obj = obs2obj - obs2sun
    base = observer_geometry(obs2obj, sun2obj, obs2sun)
    geom = observer_geometry(obs2obj, sun2obj, obs2sun, obs2moon=[0.0, 0.0026, 0.0])
    np.testing.assert_allclose(geom["lunar_elong"], [90.0, 0.0, 180.0], atol=1e-12)
    assert set(geom) - set(base) == {"lunar_elong"}
    for key in base:
        np.testing.assert_array_equal(geom[key], base[key])


@pytest.mark.parametrize(
    "pos",
    [[1.0, 0.3, 0.2], [1.0, -1e-7, 0.1], [0.01, 0.002, 5.0], [-2.0, 0.5, -3.0]],
)
def test_radec_rates_finite_difference(pos):
    """Rates equal central finite differences of RA*cos(Dec) and Dec."""
    pos = np.array([pos])
    vel = np.array([[0.013, -0.021, 0.008]])
    dt = 1e-4
    g = radec_rates(pos, vel)
    gp = radec_rates(pos + vel * dt, vel)
    gm = radec_rates(pos - vel * dt, vel)
    dra = (np.mod(gp["ra"] - gm["ra"] + 180.0, 360.0) - 180.0) / (2 * dt)
    ddec = (gp["dec"] - gm["dec"]) / (2 * dt)
    np.testing.assert_allclose(
        np.rad2deg(g["racosdec_rate"]), dra * np.cos(np.deg2rad(g["dec"])), rtol=1e-6
    )
    np.testing.assert_allclose(np.rad2deg(g["dec_rate"]), ddec, rtol=1e-6)


def test_radec_matches_spice_recrad():
    """ra/dec agree with spiceypy.recrad."""
    sp = pytest.importorskip("spiceypy")
    rng = np.random.default_rng(3)
    pos = rng.normal(size=(50, 3))
    g = radec_rates(pos, np.zeros_like(pos))
    for i in range(50):
        _, ra, dec = sp.recrad(pos[i])
        np.testing.assert_allclose(
            [g["ra"][i], g["dec"][i]], np.rad2deg([ra, dec]), atol=1e-10
        )


def test_pa_convention():
    """PA = 90 for pure eastward motion and 0 for pure northward motion."""
    assert sky_motion_pa(1.0, 0.0)[1] == pytest.approx(90.0)
    assert sky_motion_pa(0.0, 1.0)[1] == pytest.approx(0.0)


def test_ang_radius():
    """asin(R/d), clipped to 90 deg when R >= d."""
    np.testing.assert_allclose(ang_radius_deg(1.0, 2.0), 30.0)
    assert ang_radius_deg(3.0, 2.0) == 90.0
