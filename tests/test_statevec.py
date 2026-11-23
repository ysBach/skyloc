"""Direct tests for Kete state and observer canonicalization helpers."""

import kete
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from skyloc.keteutils.fov import FOVCollection
from skyloc.keteutils.statevec import (
    _broadcast_or_validate_length,
    _resolve_obs_pos,
    _state_as_hel_ecl,
    load_simstates,
    make_kete_state,
    make_kete_states,
    save_simstates,
)


def _state_components(state):
    """Return position and velocity components as NumPy arrays."""
    return (
        np.array([state.pos[0], state.pos[1], state.pos[2]], dtype=float),
        np.array([state.vel[0], state.vel[1], state.vel[2]], dtype=float),
    )


def test_state_as_hel_ecl_converts_earth_centered_state():
    """An Earth-centred state is converted to the Sun-centred ecliptic frame."""
    state = kete.State(
        desig="test",
        jd=2460676.5,
        pos=kete.Vector([0.001, 0.002, 0.003], frame=kete.Frames.Equatorial),
        vel=kete.Vector([0.0001, 0.0002, 0.0003], frame=kete.Frames.Equatorial),
        center_id=399,
    )

    converted = _state_as_hel_ecl(state)

    assert converted.center_id == 10
    assert converted.frame == kete.Frames.Ecliptic


def test_state_as_hel_ecl_preserves_heliocentric_ecliptic_state():
    """A heliocentric ecliptic state retains identical components."""
    state = kete.State(
        desig="test",
        jd=2460676.5,
        pos=kete.Vector([1.0, 2.0, 3.0], frame=kete.Frames.Ecliptic),
        vel=kete.Vector([0.01, 0.02, 0.03], frame=kete.Frames.Ecliptic),
        center_id=10,
    )

    converted = _state_as_hel_ecl(state)

    assert converted.center_id == 10
    assert converted.frame == kete.Frames.Ecliptic
    for actual, expected in zip(_state_components(converted), _state_components(state)):
        np.testing.assert_array_equal(actual, expected)


def test_state_as_hel_ecl_rejects_non_state():
    """Only Kete states can be converted to the dust coordinate convention."""
    with pytest.raises(TypeError, match="Expected kete.State"):
        _state_as_hel_ecl(object())


def test_resolve_obs_pos_converts_equatorial_vector():
    """An equatorial vector is returned in the ecliptic frame."""
    observer = kete.Vector([0.1, 0.2, 0.3], frame=kete.Frames.Equatorial)

    xyz, vector = _resolve_obs_pos(observer, 2460676.5)

    expected = observer.as_ecliptic
    np.testing.assert_allclose(xyz, [expected[0], expected[1], expected[2]])
    np.testing.assert_allclose(vector, expected)
    assert vector.frame == kete.Frames.Ecliptic


def test_resolve_obs_pos_converts_framed_array_like():
    """An equatorial raw array matches the equivalent Kete vector input."""
    components = [0.1, 0.2, 0.3]

    array_xyz, array_vector = _resolve_obs_pos(
        components, 2460676.5, frame="equatorial"
    )
    vector_xyz, vector = _resolve_obs_pos(
        kete.Vector(components, frame=kete.Frames.Equatorial), 2460676.5
    )

    np.testing.assert_allclose(array_xyz, vector_xyz)
    np.testing.assert_allclose(array_vector, vector)
    assert array_vector.frame == kete.Frames.Ecliptic


@pytest.mark.parametrize("observer", ([np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0]))
def test_resolve_obs_pos_rejects_nonfinite_input(observer):
    """Observer coordinates must be finite."""
    with pytest.raises(ValueError, match="finite"):
        _resolve_obs_pos(observer, 2460676.5)


def test_resolve_obs_pos_ignores_frame_for_state(caplog):
    """A state input retains its own frame when `frame` is provided."""
    observer = kete.State(
        desig="test",
        jd=2460676.5,
        pos=kete.Vector([1.0, 2.0, 3.0], frame=kete.Frames.Ecliptic),
        vel=kete.Vector([0.01, 0.02, 0.03], frame=kete.Frames.Ecliptic),
        center_id=10,
    )

    xyz, vector = _resolve_obs_pos(observer, 2460676.5, frame=kete.Frames.Equatorial)

    np.testing.assert_allclose(xyz, [1.0, 2.0, 3.0])
    assert vector.frame == kete.Frames.Ecliptic
    assert any("frame is ignored" in record.getMessage() for record in caplog.records)


def test_resolve_obs_pos_dispatches_fovcollection_before_generic_fov(
    sample_fovlist, sample_jd_tdb
):
    """FOVCollection inputs must be dispatched before the generic FOV branch.

    A crafted `FOVCollection` instance is given its own `.observer` attribute
    (satisfying the generic ``hasattr(observer, "observer")`` duck-typed
    branch too) that carries a different epoch and position than the
    collection's first FOV. If the generic branch fired instead of the
    `isinstance(observer, FOVCollection)` branch, this would either raise an
    epoch-mismatch `ValueError` or return the impostor's position.
    """
    fovc = FOVCollection(sample_fovlist)
    impostor = kete.State(
        desig="impostor",
        jd=sample_jd_tdb + 100.0,
        pos=kete.Vector([9.0, 9.0, 9.0], frame=kete.Frames.Ecliptic),
        vel=kete.Vector([0.0, 0.0, 0.0], frame=kete.Frames.Ecliptic),
        center_id=10,
    )
    fovc.observer = impostor

    xyz, vector = _resolve_obs_pos(fovc, sample_jd_tdb)
    expected_xyz, expected_vector = _resolve_obs_pos(fovc[0].observer, sample_jd_tdb)

    np.testing.assert_allclose(xyz, expected_xyz)
    np.testing.assert_allclose(vector, expected_vector)


def test_resolve_obs_pos_rejects_empty_fovcollection(sample_fovlist, sample_jd_tdb):
    """An empty FOVCollection has no observer to resolve."""
    empty = FOVCollection([fov for fov in sample_fovlist][:0])
    with pytest.raises(ValueError, match="FOVCollection is empty"):
        _resolve_obs_pos(empty, sample_jd_tdb)


class TestMakeKeteState:
    """Tests for `make_kete_state`."""

    def test_scalar_construction_from_lists(self):
        """A state is built from plain Python lists with default frames."""
        state = make_kete_state("test", 2460676.5, [1.0, 2.0, 3.0], [0.01, 0.02, 0.03])

        assert state.desig == "test"
        assert state.jd == 2460676.5
        assert state.center_id == 399
        assert state.frame == kete.Frames.Ecliptic
        np.testing.assert_allclose(
            [state.pos[0], state.pos[1], state.pos[2]], [1.0, 2.0, 3.0]
        )
        np.testing.assert_allclose(
            [state.vel[0], state.vel[1], state.vel[2]], [0.01, 0.02, 0.03]
        )

    def test_string_frame_inputs_are_parsed(self):
        """String `pos_frame`/`vel_frame` values are parsed like `parse_frame`."""
        pos = [1.0, 2.0, 3.0]
        vel = [0.01, 0.02, 0.03]

        state = make_kete_state(
            "test", 2460676.5, pos, vel, pos_frame="equatorial", vel_frame="equatorial"
        )
        expected_pos = kete.Vector(pos, frame=kete.Frames.Equatorial)
        expected_vel = kete.Vector(vel, frame=kete.Frames.Equatorial)

        np.testing.assert_allclose(state.pos, expected_pos)
        np.testing.assert_allclose(state.vel, expected_vel)

    def test_existing_kete_vector_inputs_pass_through(self):
        """Existing `kete.Vector` position/velocity inputs are used unchanged."""
        pos = kete.Vector([1.0, 2.0, 3.0], frame=kete.Frames.Equatorial)
        vel = kete.Vector([0.01, 0.02, 0.03], frame=kete.Frames.Equatorial)

        state = make_kete_state("test", 2460676.5, pos, vel, pos_frame="galactic")

        np.testing.assert_allclose(state.pos, pos)
        np.testing.assert_allclose(state.vel, vel)


class TestMakeKeteStates:
    """Tests for `make_kete_states`."""

    def test_scalar_jd_returns_single_state(self):
        """A scalar `jd_tdb` returns a single `kete.State`, not a list."""
        state = make_kete_states("test", 2460676.5, [1.0, 2.0, 3.0], [0.01, 0.02, 0.03])
        assert isinstance(state, kete.State)

    def test_python_list_jd_returns_list_of_states(self):
        """Array-like `jd_tdb` built from plain Python lists returns a list."""
        jd_tdb = [2460676.5, 2460677.5, 2460678.5]
        pos_au = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        vel_aupd = [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]]

        states = make_kete_states("test", jd_tdb, pos_au, vel_aupd)

        assert isinstance(states, list)
        assert len(states) == 3
        for state, jd, pos in zip(states, jd_tdb, pos_au):
            assert state.jd == jd
            np.testing.assert_allclose([state.pos[0], state.pos[1], state.pos[2]], pos)

    def test_scalar_desig_broadcasts_across_epochs(self):
        """A single `state_desig` string is broadcast to every epoch."""
        jd_tdb = [2460676.5, 2460677.5, 2460678.5]
        pos_au = [[1.0, 0.0, 0.0]] * 3
        vel_aupd = [[0.01, 0.0, 0.0]] * 3

        states = make_kete_states("shared", jd_tdb, pos_au, vel_aupd)

        assert [state.desig for state in states] == ["shared", "shared", "shared"]

    def test_per_state_desig_array(self):
        """Each designation in an array-like `state_desig` maps to its own state."""
        jd_tdb = [2460676.5, 2460677.5, 2460678.5]
        pos_au = [[1.0, 0.0, 0.0]] * 3
        vel_aupd = [[0.01, 0.0, 0.0]] * 3
        desigs = ["a", "b", "c"]

        states = make_kete_states(desigs, jd_tdb, pos_au, vel_aupd)

        assert [state.desig for state in states] == desigs

    def test_scalar_and_per_state_center_id(self):
        """`center_id` may be a scalar (broadcast) or per-epoch array-like."""
        jd_tdb = [2460676.5, 2460677.5]
        pos_au = [[1.0, 0.0, 0.0]] * 2
        vel_aupd = [[0.01, 0.0, 0.0]] * 2

        scalar_states = make_kete_states("test", jd_tdb, pos_au, vel_aupd, center_id=10)
        assert [state.center_id for state in scalar_states] == [10, 10]

        per_state_states = make_kete_states(
            "test", jd_tdb, pos_au, vel_aupd, center_id=[10, 399]
        )
        assert [state.center_id for state in per_state_states] == [10, 399]

    def test_scalar_and_per_state_string_frame(self):
        """`pos_frame`/`vel_frame` may be a scalar string or per-epoch array-like."""
        jd_tdb = [2460676.5, 2460677.5]
        pos_au = [[1.0, 2.0, 3.0]] * 2
        vel_aupd = [[0.01, 0.02, 0.03]] * 2

        scalar_states = make_kete_states(
            "test",
            jd_tdb,
            pos_au,
            vel_aupd,
            pos_frame="equatorial",
            vel_frame="equatorial",
        )
        assert all(state.frame == kete.Frames.Equatorial for state in scalar_states)

        per_state_states = make_kete_states(
            "test",
            jd_tdb,
            pos_au,
            vel_aupd,
            pos_frame=["equatorial", "galactic"],
            vel_frame=["equatorial", "galactic"],
        )
        assert per_state_states[0].frame == kete.Frames.Equatorial
        assert per_state_states[1].frame == kete.Frames.Galactic

    def test_existing_kete_vector_inputs_per_epoch(self):
        """A list of existing `kete.Vector` position/velocity inputs is used as-is."""
        jd_tdb = [2460676.5, 2460677.5]
        pos_au = [
            kete.Vector([1.0, 0.0, 0.0], frame=kete.Frames.Equatorial),
            kete.Vector([0.0, 1.0, 0.0], frame=kete.Frames.Galactic),
        ]
        vel_aupd = [
            kete.Vector([0.01, 0.0, 0.0], frame=kete.Frames.Equatorial),
            kete.Vector([0.0, 0.01, 0.0], frame=kete.Frames.Galactic),
        ]

        states = make_kete_states("test", jd_tdb, pos_au, vel_aupd)

        for state, pos, vel in zip(states, pos_au, vel_aupd):
            np.testing.assert_allclose(state.pos, pos)
            np.testing.assert_allclose(state.vel, vel)

    def test_invalid_pos_length_raises(self):
        """`pos_au` must have the same length as `jd_tdb`."""
        with pytest.raises(ValueError, match="pos_au.*jd_tdb"):
            make_kete_states(
                "test",
                [2460676.5, 2460677.5],
                [[1.0, 0.0, 0.0]],
                [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0]],
            )

    def test_invalid_vel_length_raises(self):
        """`vel_aupd` must have the same length as `jd_tdb`."""
        with pytest.raises(ValueError, match="vel_aupd.*jd_tdb"):
            make_kete_states(
                "test",
                [2460676.5, 2460677.5],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.01, 0.0, 0.0]],
            )

    def test_invalid_desig_broadcast_length_raises(self):
        """A per-epoch `state_desig` array must match the number of epochs."""
        with pytest.raises(ValueError, match="state_desig"):
            make_kete_states(
                ["a", "b"],
                [2460676.5, 2460677.5, 2460678.5],
                [[1.0, 0.0, 0.0]] * 3,
                [[0.01, 0.0, 0.0]] * 3,
            )

    def test_invalid_center_id_broadcast_length_raises(self):
        """A per-epoch `center_id` array must match the number of epochs."""
        with pytest.raises(ValueError, match="center_id"):
            make_kete_states(
                "test",
                [2460676.5, 2460677.5, 2460678.5],
                [[1.0, 0.0, 0.0]] * 3,
                [[0.01, 0.0, 0.0]] * 3,
                center_id=[10, 399],
            )


class TestBroadcastOrValidateLength:
    """Tests for the `_broadcast_or_validate_length` helper."""

    def test_scalar_is_broadcast(self):
        assert list(_broadcast_or_validate_length(5, 3, "x")) == [5, 5, 5]

    def test_string_scalar_is_broadcast_not_iterated(self):
        assert list(_broadcast_or_validate_length("equatorial", 3, "x")) == [
            "equatorial",
            "equatorial",
            "equatorial",
        ]

    def test_matching_length_array_passes_through(self):
        assert list(_broadcast_or_validate_length([1, 2, 3], 3, "x")) == [1, 2, 3]

    def test_mismatched_length_array_raises(self):
        with pytest.raises(ValueError, match="x.*jd_tdb"):
            _broadcast_or_validate_length([1, 2], 3, "x")


def _sample_states():
    """Return three Sun-centered states at one epoch."""
    ecl = kete.Frames.Ecliptic
    return [
        kete.State(
            desig,
            2461200.5,
            kete.Vector([1.0 + i, 0.5, -0.1 * i], ecl),
            kete.Vector([0.001, 0.01 + 1e-4 * i, -2e-4], ecl),
            center_id=10,
        )
        for i, desig in enumerate(["1", "433", "2000 SN17"])
    ]


def _assert_same_states(got, expected):
    """Assert equal designations, epochs, centers, and ecliptic vectors."""
    assert [s.desig for s in got] == [s.desig for s in expected]
    for g, e in zip(got, expected):
        assert float(g.jd) == float(e.jd)
        assert g.center_id == e.center_id
        for a, b in ((g.pos, e.pos), (g.vel, e.vel)):
            np.testing.assert_allclose(
                list(a.as_ecliptic), list(b.as_ecliptic), rtol=0, atol=1e-15
            )


def test_save_load_simstates_round_trip(tmp_path):
    """States saved by skyloc load back, in full or filtered."""
    states = _sample_states()
    path = tmp_path / "states.parquet"
    save_simstates(states, path)

    table = pq.read_table(path)
    assert table.column_names == [
        "desig",
        "jd",
        "x",
        "y",
        "z",
        "vx",
        "vy",
        "vz",
        "center",
    ]
    assert table.schema.metadata[b"skyloc.states.frame"] == b"ecliptic"
    with pytest.raises(FileExistsError):
        save_simstates(states, path)

    _assert_same_states(load_simstates(path).states, states)
    # Unquoted numbers are compared with ``desig`` as strings.
    subset = load_simstates(path, filters="desig in 1,433")
    _assert_same_states(subset.states, states[:2])
    with pytest.raises(ValueError, match="No states"):
        load_simstates(path, filters="jd < 0")


@pytest.mark.parametrize("layout", ["kete1", "kete3", "installed"])
def test_load_simstates_reads_kete_layouts(tmp_path, layout):
    """Files of either kete layout load with the installed kete."""
    states = _sample_states()
    path = tmp_path / "states.parquet"
    if layout == "installed":
        kete.SimultaneousStates(states).save_parquet(str(path))
    else:
        if layout == "kete1":
            # Row 0 equatorial (frame code 1), the others ecliptic (code 2).
            frame = [1, 2, 2]
            extra = {
                "frame": pa.array(frame, pa.int32()),
                "center": pa.array([10, 10, 10], pa.int64()),
            }
        else:
            frame = [1, 1, 1]
            extra = {"center": pa.array([10, 10, 10], pa.int32())}
        pos = [
            list(s.pos.as_equatorial if f == 1 else s.pos.as_ecliptic)
            for s, f in zip(states, frame)
        ]
        vel = [
            list(s.vel.as_equatorial if f == 1 else s.vel.as_ecliptic)
            for s, f in zip(states, frame)
        ]
        columns = {"desig": [s.desig for s in states], "jd": [2461200.5] * 3}
        for i, axis in enumerate("xyz"):
            columns[axis] = [p[i] for p in pos]
            columns[f"v{axis}"] = [v[i] for v in vel]
        pq.write_table(pa.table({**columns, **extra}), path)

    _assert_same_states(load_simstates(path).states, states)
