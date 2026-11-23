"""Tests for skyloc.keteutils.fov module - FOVCollection.

Tests verify specific behaviors with known values.
"""

from collections.abc import Callable

import kete
import numpy as np
import pyarrow.parquet as pq
import pytest

import skyloc as sloc
from skyloc.keteutils.fov import (
    FOVCollection,
    make_cone_fov,
    make_omni_fov,
    make_rect_fov,
)
from skyloc.keteutils.statevec import make_kete_state


@pytest.mark.parametrize(
    ("factory", "geometry"),
    [
        (
            make_rect_fov,
            dict(
                center_ra_deg=30,
                center_dec_deg=20,
                rotation_deg=0,
                lon_width_deg=5,
                lat_width_deg=4,
            ),
        ),
        (make_cone_fov, dict(center_ra_deg=30, center_dec_deg=20, radius_deg=5)),
        (make_omni_fov, {}),
    ],
)
@pytest.mark.parametrize("frame", [None, "Equatorial", kete.Frames.Ecliptic])
@pytest.mark.parametrize("fov_to_sun", [False, True])
def test_fov_factories_preserve_observer_coordinates(
    factory, geometry: dict, frame, fov_to_sun: bool, sample_jd_tdb: float
) -> None:
    """Every geometry uses the requested frame and observer center."""
    inputs = dict(
        state_desig="observer",
        jd_tdb=sample_jd_tdb,
        pos_au=[0.001, 0.002, 0.003],
        vel_aupd=[0.0001, 0.0002, 0.0003],
        pos_frame=frame,
        vel_frame=frame,
        center_id=399,
    )
    expected = make_kete_state(**inputs)
    if fov_to_sun:
        expected = expected.change_center(10)

    observer, fov = factory(**inputs, **geometry, fov_to_sun=fov_to_sun)

    # Factory state preserves requested frame contract and exact coordinates
    assert observer.center_id == (10 if fov_to_sun else 399)
    assert observer.jd == expected.jd
    assert observer.desig == expected.desig
    assert observer.pos.frame == expected.pos.frame
    assert observer.vel.frame == expected.vel.frame
    np.testing.assert_array_equal(observer.pos, expected.pos)
    np.testing.assert_array_equal(observer.vel, expected.vel)

    # With kete (>=3.3), the FOV observer accessor can show the same
    # physical vector in the ecliptic frame.
    assert fov.observer.center_id == (10 if fov_to_sun else 399)
    assert fov.observer.jd == expected.jd
    assert fov.observer.desig == expected.desig
    if fov.observer.pos.frame == expected.pos.frame:
        np.testing.assert_array_equal(fov.observer.pos, expected.pos)
        np.testing.assert_array_equal(fov.observer.vel, expected.vel)
    else:
        fov_obs_pos = fov.observer.pos.change_frame(expected.pos.frame)
        fov_obs_vel = fov.observer.vel.change_frame(expected.vel.frame)
        np.testing.assert_allclose(fov_obs_pos, expected.pos, atol=1e-15, rtol=1e-15)
        np.testing.assert_allclose(fov_obs_vel, expected.vel, atol=1e-15, rtol=1e-15)


POS_VEL = dict(pos_au=[0.001, 0.002, 0.003], vel_aupd=[0.0001, 0.0002, 0.0003])
EQ_POS = kete.Vector([0.004, 0.005, 0.006], kete.Frames.Equatorial)
EQ_VEL = kete.Vector([0.0004, 0.0005, 0.0006], kete.Frames.Equatorial)


@pytest.mark.parametrize(
    ("factory", "geometry"),
    [
        (
            sloc.make_rect_fov,
            dict(center_ra_deg=30, center_dec_deg=20, rotation_deg=15),
        ),
        (sloc.make_cone_fov, dict(center_ra_deg=30, center_dec_deg=20)),
        (sloc.make_omni_fov, {}),
    ],
)
@pytest.mark.parametrize(
    "supplied",
    [
        pytest.param({}, id="no-pos-no-vel"),
        pytest.param(dict(pos_au=POS_VEL["pos_au"]), id="pos-only"),
        pytest.param(dict(vel_aupd=POS_VEL["vel_aupd"]), id="vel-only"),
        pytest.param(dict(pos_au=EQ_POS), id="pos-vector-only"),
        pytest.param(dict(vel_aupd=EQ_VEL), id="vel-vector-only"),
    ],
)
@pytest.mark.parametrize("explicit_none", [False, True])
@pytest.mark.parametrize("fov_to_sun", [False, True])
def test_fov_factories_default_missing_state_vectors_to_zero(
    factory: Callable,
    geometry: dict,
    supplied: dict,
    explicit_none: bool,
    fov_to_sun: bool,
    sample_jd_tdb: float,
) -> None:
    """Omitted or `None` position/velocity independently become zero vectors."""
    kwargs = dict(supplied, pos_frame="Ecliptic", vel_frame="Ecliptic")
    if explicit_none:
        kwargs |= {k: None for k in POS_VEL if k not in supplied}
    expected = sloc.make_kete_state(
        "observer",
        sample_jd_tdb,
        **{k: supplied.get(k, (0.0, 0.0, 0.0)) for k in POS_VEL},
        pos_frame="Ecliptic",
        vel_frame="Ecliptic",
        center_id=399,
    )
    if fov_to_sun:
        expected = expected.change_center(10)

    observer, fov = factory(
        "observer", sample_jd_tdb, **geometry, **kwargs, fov_to_sun=fov_to_sun
    )

    # Factory state preserves requested frame contract and exact coordinates
    assert observer.center_id == (10 if fov_to_sun else 399)
    assert observer.jd == expected.jd
    assert observer.desig == expected.desig
    assert observer.pos.frame == expected.pos.frame
    assert observer.vel.frame == expected.vel.frame
    np.testing.assert_array_equal(observer.pos, expected.pos)
    np.testing.assert_array_equal(observer.vel, expected.vel)

    # With kete (>=3.3), the FOV observer accessor can show the same
    # physical vector in the ecliptic frame.
    assert fov.observer.center_id == (10 if fov_to_sun else 399)
    assert fov.observer.jd == expected.jd
    assert fov.observer.desig == expected.desig
    if fov.observer.pos.frame == expected.pos.frame:
        np.testing.assert_array_equal(fov.observer.pos, expected.pos)
        np.testing.assert_array_equal(fov.observer.vel, expected.vel)
    else:
        fov_obs_pos = fov.observer.pos.change_frame(expected.pos.frame)
        fov_obs_vel = fov.observer.vel.change_frame(expected.vel.frame)
        np.testing.assert_allclose(fov_obs_pos, expected.pos, atol=1e-15, rtol=1e-15)
        np.testing.assert_allclose(fov_obs_vel, expected.vel, atol=1e-15, rtol=1e-15)


@pytest.mark.parametrize(
    ("factory", "geometry_args", "keywords", "options", "attrs"),
    [
        (
            sloc.make_rect_fov,
            (30, 20, 15),
            dict(
                center_ra_deg=30,
                center_dec_deg=20,
                rotation_deg=15,
                lon_width_deg=5,
                lat_width_deg=4,
            ),
            dict(lon_width_deg=5, lat_width_deg=4),
            ("lon_width", "lat_width"),
        ),
        (
            sloc.make_cone_fov,
            (30, 20),
            dict(center_ra_deg=30, center_dec_deg=20, radius_deg=5),
            dict(radius_deg=5),
            ("angle",),
        ),
        (sloc.make_omni_fov, (), {}, {}, ()),
    ],
)
def test_fov_factories_positional_order(
    factory: Callable,
    geometry_args: tuple,
    keywords: dict,
    options: dict,
    attrs: tuple,
    sample_jd_tdb: float,
) -> None:
    """Supported positional calls give the same field as named calls."""
    keyword_tail = dict(
        pos_frame="Equatorial",
        vel_frame=kete.Frames.Ecliptic,
        center_id=0,
        fov_to_sun=False,
    )
    if factory is sloc.make_omni_fov:
        obs_a, fov_a = factory(
            "observer",
            sample_jd_tdb,
            POS_VEL["pos_au"],
            POS_VEL["vel_aupd"],
            "Equatorial",
            kete.Frames.Ecliptic,
            0,
            False,
        )
    else:
        obs_a, fov_a = factory(
            "observer",
            sample_jd_tdb,
            *geometry_args,
            **POS_VEL,
            **options,
            **keyword_tail,
        )
    obs_b, fov_b = factory(
        state_desig="observer",
        jd_tdb=sample_jd_tdb,
        **POS_VEL,
        **keywords,
        **keyword_tail,
    )

    for state_a, state_b in [(obs_a, obs_b), (fov_a.observer, fov_b.observer)]:
        assert state_a.center_id == state_b.center_id == 0
        assert state_a.desig == state_b.desig
        np.testing.assert_array_equal(state_a.pos, state_b.pos)
        np.testing.assert_array_equal(state_a.vel, state_b.vel)
    for attr in attrs:
        assert getattr(fov_a, attr) == getattr(fov_b, attr)
    if hasattr(fov_a, "pointing"):
        np.testing.assert_array_equal(list(fov_a.pointing), list(fov_b.pointing))
    if hasattr(fov_a, "corners"):
        np.testing.assert_array_equal(
            [list(c) for c in fov_a.corners], [list(c) for c in fov_b.corners]
        )


@pytest.mark.parametrize(
    ("factory", "geometry_args", "expected_fov"),
    [
        (
            sloc.make_rect_fov,
            (30, 20, 15),
            lambda obs: kete.RectangleFOV(
                kete.Vector.from_ra_dec(30, 20), 15, obs, 0.1, 0.1
            ),
        ),
        (
            sloc.make_cone_fov,
            (30, 20),
            lambda obs: kete.ConeFOV(kete.Vector.from_ra_dec(30, 20), 0.1, obs),
        ),
    ],
)
def test_fov_factories_minimal_positional_geometry(
    factory: Callable,
    geometry_args: tuple,
    expected_fov: Callable[[kete.State], object],
    sample_jd_tdb: float,
) -> None:
    """Required geometry alone uses Earth's geocenter and 0.1 deg dimensions."""
    observer, fov = factory("observer", sample_jd_tdb, *geometry_args)
    expected_obs = sloc.make_kete_state(
        "observer",
        sample_jd_tdb,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        pos_frame=kete.Frames.Ecliptic,
        vel_frame=kete.Frames.Ecliptic,
        center_id=399,
    ).change_center(10)
    expected = expected_fov(expected_obs)

    for state in (observer, fov.observer):
        assert state.center_id == 10
        np.testing.assert_array_equal(state.pos, expected_obs.pos)
        np.testing.assert_array_equal(state.vel, expected_obs.vel)
    for attr in ("lon_width", "lat_width", "angle"):
        if hasattr(expected, attr):
            assert getattr(fov, attr) == getattr(expected, attr)
    np.testing.assert_array_equal(list(fov.pointing), list(expected.pointing))
    if hasattr(expected, "corners"):
        np.testing.assert_array_equal(
            [list(c) for c in fov.corners], [list(c) for c in expected.corners]
        )


@pytest.mark.parametrize(
    ("factory", "geometry_args"),
    [
        (sloc.make_rect_fov, (30, 20, 15)),
        (sloc.make_cone_fov, (30, 20)),
    ],
)
def test_fov_optional_arguments_require_keywords(
    factory: Callable, geometry_args: tuple, sample_jd_tdb: float
) -> None:
    """Field size and observer settings must be named after required pointing."""
    with pytest.raises(TypeError, match="positional"):
        factory("observer", sample_jd_tdb, *geometry_args, 0.2)


@pytest.mark.parametrize(
    ("factory", "required"),
    [
        (sloc.make_rect_fov, ("center_ra_deg", "center_dec_deg", "rotation_deg")),
        (sloc.make_cone_fov, ("center_ra_deg", "center_dec_deg")),
    ],
)
def test_fov_factories_require_pointing_geometry(
    factory: Callable,
    required: tuple,
    sample_jd_tdb: float,
) -> None:
    """Missing required pointing arguments produce an error naming the parameter."""
    geometry = dict.fromkeys(required, 1.0)
    for name in required:
        kwargs = {k: v for k, v in geometry.items() if k != name}
        with pytest.raises(TypeError, match=name):
            factory("observer", sample_jd_tdb, **kwargs)


class TestFOVCollection:
    """Test FOVCollection wrapper class."""

    def test_init_from_fovlist(self, sample_fovlist):
        """Can initialize from FOVList."""
        fovc = FOVCollection(sample_fovlist)
        assert len(fovc) == len(sample_fovlist)
        assert len(fovc) == 3

    def test_init_from_single_fov(self, sample_fov):
        """Can initialize from a single FOV (wrapped in list)."""
        fovc = FOVCollection([sample_fov])
        assert len(fovc) == 1

    def test_indexing_returns_correct_fov(self, sample_fovlist, sample_jd_tdb):
        """Integer indexing returns correct FOV."""
        fovc = FOVCollection(sample_fovlist)
        fov0 = fovc[0]
        # First FOV should have JD = sample_jd_tdb
        assert np.isclose(fov0.observer.jd, sample_jd_tdb, atol=1e-6)

    def test_slicing_returns_fovcollection(self, sample_fovlist):
        """Slice indexing returns new FOVCollection."""
        fovc = FOVCollection(sample_fovlist)
        sliced = fovc[0:2]
        assert isinstance(sliced, (list, np.ndarray))
        assert len(sliced) == 2

    def test_mask_indexing_values(self, sample_fovlist, sample_jd_tdb):
        """Boolean mask indexing returns correct FOVs."""
        fovc = FOVCollection(sample_fovlist)
        mask = np.array([True, False, True])
        masked = fovc[mask]
        assert len(masked) == 2
        # Should have first (jd=sample_jd_tdb) and third (jd=sample_jd_tdb+2)
        jds = [fov.observer.jd for fov in masked]
        assert np.isclose(jds[0], sample_jd_tdb, atol=1e-6)
        assert np.isclose(jds[1], sample_jd_tdb + 2, atol=1e-6)

    def test_fov_jds_values(self, sample_fovlist, sample_jd_tdb):
        """JDs are correct and in order."""
        fovc = FOVCollection(sample_fovlist)
        jds = fovc.fov_jds
        assert len(jds) == 3
        expected_jds = [sample_jd_tdb, sample_jd_tdb + 1, sample_jd_tdb + 2]
        np.testing.assert_allclose(jds, expected_jds, atol=1e-6)

    def test_fov_desigs_values(self, sample_fovlist):
        """Designations match expected pattern."""
        fovc = FOVCollection(sample_fovlist)
        desigs = fovc.fov_desigs
        assert len(desigs) == 3
        assert desigs[0] == "test_obs_0"
        assert desigs[1] == "test_obs_1"
        assert desigs[2] == "test_obs_2"

    def test_mask_by_desig_single(self, sample_fovlist):
        """mask_by_desig with single designation."""
        fovc = FOVCollection(sample_fovlist)
        mask = fovc.mask_by_desig(["test_obs_1"])
        assert np.sum(mask) == 1
        assert mask[1]
        assert not mask[0]
        assert not mask[2]

    def test_mask_by_desig_multiple(self, sample_fovlist):
        """mask_by_desig with multiple designations."""
        fovc = FOVCollection(sample_fovlist)
        mask = fovc.mask_by_desig(["test_obs_0", "test_obs_2"])
        expected = np.array([True, False, True])
        np.testing.assert_array_equal(mask, expected)

    def test_mask_by_desig_nonexistent(self, sample_fovlist):
        """mask_by_desig with nonexistent designation returns all False."""
        fovc = FOVCollection(sample_fovlist)
        mask = fovc.mask_by_desig(["nonexistent"])
        assert np.sum(mask) == 0

    def test_fov_jds_by_desig(self, sample_fovlist, sample_jd_tdb):
        """fov_jds_by_desig returns correct JDs for given designations."""
        fovc = FOVCollection(sample_fovlist)
        jds = fovc.fov_jds_by_desig(["test_obs_0", "test_obs_2"])
        assert len(jds) == 2
        np.testing.assert_allclose(jds, [sample_jd_tdb, sample_jd_tdb + 2], atol=1e-6)

    def test_persistence_save_load(self, tmp_path):
        """FOVCollection round-trips cone, rectangle, and omni FOVs via Parquet."""
        ecl = kete.Frames.Ecliptic
        observers = [
            kete.State(
                f"obs{i}",
                2461200.5 + 0.1 * i,
                kete.Vector([1.0, 0.01 * i, 0.001], ecl),
                kete.Vector([-0.001, 0.017, 1e-5], ecl),
                center_id=10,
            )
            for i in range(3)
        ]
        corners = [
            kete.Vector.from_lat_lon(lat, lon)
            for lat, lon in [(-1, -1), (-1, 1), (1, 1), (1, -1)]
        ]
        fovs = [
            kete.ConeFOV(kete.Vector([0.0, 1.0, 0.0], ecl), 1.97, observers[0]),
            kete.RectangleFOV.from_corners(corners, observers[1]),
            kete.OmniDirectionalFOV(observers[2]),
        ]
        fovc = FOVCollection(fovs, fov_desigs=["a", "b", "c"])
        out_file = tmp_path / "fovs.parq"
        fovc.save(out_file)
        with pytest.raises(FileExistsError):
            fovc.save(out_file)
        fovc.save(out_file, overwrite=True)

        assert {"desig", "fov_type", "obs_jd", "obs_x", "angle", "corner3_z"} <= set(
            pq.read_schema(out_file).names
        )
        loaded = FOVCollection.load(out_file)
        assert list(loaded.fov_desigs) == ["a", "b", "c"]
        assert [type(f) for f in loaded.fovarr] == [type(f) for f in fovs]
        for got, want in zip(loaded.fovarr, fovs):
            assert got.observer.desig == want.observer.desig
            assert got.observer.jd == want.observer.jd
            for attr in ["pos", "vel"]:
                np.testing.assert_allclose(
                    list(getattr(got.observer, attr)),
                    list(getattr(want.observer, attr)),
                    rtol=0,
                    atol=1e-15,
                )
        np.testing.assert_allclose(loaded.fovarr[0].angle, 1.97, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            list(loaded.fovarr[0].pointing), [0.0, 1.0, 0.0], rtol=0, atol=1e-15
        )
        # kete_ipac (v1.x) can list the same corners from a different first corner.
        np.testing.assert_allclose(
            sorted(tuple(c) for c in loaded.fovarr[1].corners),
            sorted(tuple(c) for c in fovs[1].corners),
            rtol=0,
            atol=1e-12,
        )
        subset = FOVCollection.load(out_file, filters="obs_jd > 2461200.65")
        assert list(subset.fov_desigs) == ["c"]

    def test_load_rejects_other_parquet(self, tmp_path):
        """FOVCollection.load raises for a file without its columns or frame."""
        observer = kete.State(
            "obs",
            2461200.5,
            kete.Vector([1.0, 0.0, 0.0], kete.Frames.Ecliptic),
            kete.Vector([0.0, 0.017, 0.0], kete.Frames.Ecliptic),
            center_id=10,
        )
        out_file = tmp_path / "fovs.parq"
        FOVCollection([kete.OmniDirectionalFOV(observer)]).save(out_file)
        table = pq.read_table(out_file)

        no_frame = tmp_path / "no_frame.parq"
        pq.write_table(table.replace_schema_metadata(None), no_frame)
        with pytest.raises(ValueError, match="skyloc.fov.frame"):
            FOVCollection.load(no_frame)

        no_angle = tmp_path / "no_angle.parq"
        pq.write_table(table.drop_columns(["angle"]), no_angle)
        with pytest.raises(ValueError, match=r"missing columns \['angle'\]"):
            FOVCollection.load(no_angle)
