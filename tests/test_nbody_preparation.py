"""Tests for prepare_nbody_orbits (partitioning, validation, and non-grav mapping)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skyloc.keteutils.propagate import make_nongravs_models, prepare_nbody_orbits
from tests.ephemeris_reference import SMALL_BODY_ORBITS


def _make_comet_rows() -> pd.DataFrame:
    """Create two comet rows with distinct nonzero A1 values."""
    c1 = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "C/2025 A6"].copy()
    c1.loc[:, "desig"] = "comet-1"
    c1.loc[:, "A1"] = 1.2e-8

    c2 = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "C/2025 A6"].copy()
    c2.loc[:, "desig"] = "comet-2"
    c2.loc[:, "A1"] = 3.4e-8
    return pd.concat([c1, c2], ignore_index=True)


def test_prepare_nbody_orbits_strict_validation() -> None:
    """Missing, null, non-string, or duplicate designations raise ValueError."""
    with pytest.raises(ValueError, match="'desig' column"):
        prepare_nbody_orbits(pd.DataFrame({"x": [1]}))

    with pytest.raises(ValueError, match="missing values"):
        prepare_nbody_orbits(pd.DataFrame({"desig": ["comet-1", None]}))

    with pytest.raises(ValueError, match="only str designations"):
        prepare_nbody_orbits(pd.DataFrame({"desig": [1, 2, 4]}))

    with pytest.raises(ValueError, match="Duplicate orbit designation"):
        prepare_nbody_orbits(pd.DataFrame({"desig": ["comet-1", "comet-1"]}))


@pytest.mark.parametrize(
    "series_factory",
    [
        lambda d: pd.Series(d, dtype=object),
        lambda d: pd.Series(d, dtype="string[python]"),
        lambda d: pd.Series(d, dtype="string[pyarrow]"),
        lambda d: pd.Series(d, dtype="category"),
        lambda d: pd.Series(
            d, dtype=pd.CategoricalDtype(categories=[1, 2, "comet-1", "comet-2"])
        ),
    ],
)
def test_prepare_nbody_orbits_supported_string_series_dtypes(series_factory) -> None:
    """Accepts object, string[python], string[pyarrow], and categorical string series."""
    comets = _make_comet_rows()
    target_desigs = ["comet-1", "comet-2"]
    comets["desig"] = series_factory(target_desigs)
    orig_dtype = comets["desig"].dtype

    nbody_orb, _, _ = prepare_nbody_orbits(comets, use_nongravs=False)

    assert list(nbody_orb["desig"]) == target_desigs
    assert nbody_orb["desig"].dtype == orig_dtype


def test_prepare_nbody_orbits_rejects_numeric_category() -> None:
    """Rejects categorical series containing actual numeric values."""
    comets = _make_comet_rows()
    comets["desig"] = pd.Series([101, 102], dtype="category")

    with pytest.raises(ValueError, match="only str designations"):
        prepare_nbody_orbits(comets, use_nongravs=False)


def test_prepare_nbody_orbits_invalid_mask_length() -> None:
    """Non-matching m_ng length raises ValueError from underlying model builder."""
    comets = _make_comet_rows()
    with pytest.raises(ValueError, match="does not match number of objects"):
        prepare_nbody_orbits(comets, m_ng=[True])


def test_prepare_nbody_orbits_nonrange_index_and_no_mutation() -> None:
    """Preserves non-range index, row order, and guarantees no in-place mutation."""
    comets = _make_comet_rows()
    vesta = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "4"].copy()
    vesta.loc[:, "desig"] = "4"

    orb = pd.concat([comets.iloc[[0]], vesta, comets.iloc[[1]]])
    orb.index = [105, 42, 999]
    orig_orb = orb.copy(deep=True)

    m_ng = np.array([True, False, True])
    orig_m_ng = m_ng.copy()

    nbody_orb, spice_orb, models = prepare_nbody_orbits(
        orb, m_ng=m_ng, use_nongravs=True, drop_major_asteroids=True
    )

    pd.testing.assert_frame_equal(orb, orig_orb)
    np.testing.assert_array_equal(m_ng, orig_m_ng)

    assert list(nbody_orb.index) == [105, 999]
    assert list(nbody_orb["desig"]) == ["comet-1", "comet-2"]
    assert list(spice_orb.index) == [42]
    assert list(spice_orb["desig"]) == ["4"]

    assert models is not None
    assert set(models.keys()) == {"comet-1", "4", "comet-2"}
    assert models["4"] is None


def test_prepare_nbody_orbits_model_parameter_identity_and_mask() -> None:
    """Assert serialized model parameters match make_nongravs_models baseline and detect swaps."""
    comets = _make_comet_rows()
    vesta = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "4"].copy()
    vesta.loc[:, "desig"] = "4"

    orb = pd.concat([comets.iloc[[0]], vesta, comets.iloc[[1]]], ignore_index=True)
    baseline_models = make_nongravs_models(orb)

    assert baseline_models[0] is not None
    assert baseline_models[2] is not None
    assert repr(baseline_models[0]) != repr(baseline_models[2])

    m_ng = np.array([True, False, True])
    _, _, models = prepare_nbody_orbits(orb, m_ng=m_ng, use_nongravs=True)

    assert models is not None
    assert repr(models["comet-1"]) == repr(baseline_models[0])
    assert repr(models["comet-2"]) == repr(baseline_models[2])
    assert repr(models["comet-1"]) != repr(models["comet-2"])
    assert models["4"] is None

    # Selective masking: disable comet-1
    m_ng_selective = [False, False, True]
    _, _, models_sel = prepare_nbody_orbits(orb, m_ng=m_ng_selective, use_nongravs=True)
    assert models_sel is not None
    assert models_sel["comet-1"] is None
    assert repr(models_sel["comet-2"]) == repr(baseline_models[2])


def test_prepare_nbody_orbits_m_ng_false_vs_use_nongravs_false() -> None:
    """m_ng=False returns a dict of None values; use_nongravs=False returns None."""
    comets = _make_comet_rows()

    # 1. m_ng = False (all disabled via mask): dict mapping each desig to None
    _, _, models_mng_false = prepare_nbody_orbits(comets, m_ng=False, use_nongravs=True)
    assert models_mng_false == {"comet-1": None, "comet-2": None}

    # 2. use_nongravs = False: returns None entirely
    _, _, models_disabled = prepare_nbody_orbits(comets, use_nongravs=False)
    assert models_disabled is None


def test_prepare_nbody_orbits_excluded_asteroid_invalid_nongrav_uninspected() -> None:
    """Asteroid rows excluded from nbody can hold invalid NG terms if masked False."""
    comets = _make_comet_rows()
    vesta = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "4"].copy()
    vesta.loc[:, "desig"] = "4"
    vesta.loc[:, "A1"] = np.nan
    vesta.loc[:, "A2"] = np.nan

    orb = pd.concat([comets.iloc[[0]], vesta], ignore_index=True)
    m_ng = [True, False]

    nbody_orb, spice_orb, models = prepare_nbody_orbits(
        orb, m_ng=m_ng, use_nongravs=True
    )
    assert len(nbody_orb) == 1
    assert len(spice_orb) == 1
    assert models is not None
    assert models["4"] is None
    assert models["comet-1"] is not None


def test_prepare_nbody_orbits_drop_major_false() -> None:
    """drop_major_asteroids=False retains full catalog in nbody_orb while returning spice_orb."""
    comets = _make_comet_rows()
    vesta = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "4"].copy()
    vesta.loc[:, "desig"] = "4"
    orb = pd.concat([comets.iloc[[0]], vesta], ignore_index=True)

    nbody_orb, spice_orb, _ = prepare_nbody_orbits(
        orb, use_nongravs=True, drop_major_asteroids=False
    )

    assert len(nbody_orb) == 2
    assert list(nbody_orb["desig"]) == ["comet-1", "4"]
    assert len(spice_orb) == 1
    assert list(spice_orb["desig"]) == ["4"]


def test_prepare_nbody_orbits_all_major_asteroids() -> None:
    """A catalog with only major asteroids yields empty nbody_orb and None for models."""
    vesta = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "4"].copy()
    ceres = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "4"].copy()
    vesta.loc[:, "desig"] = "4"
    ceres.loc[:, "desig"] = "1"
    orb = pd.concat([vesta, ceres], ignore_index=True)

    nbody_orb, spice_orb, models = prepare_nbody_orbits(
        orb, use_nongravs=True, drop_major_asteroids=True
    )

    assert len(nbody_orb) == 0
    assert len(spice_orb) == 2
    assert set(spice_orb["desig"]) == {"1", "4"}
    assert models is None


def test_prepare_nbody_orbits_empty_catalog() -> None:
    """Empty DataFrame input returns empty partitions and None for models."""
    empty_orb = pd.DataFrame(columns=["desig", "a", "ecc", "inc"])
    nbody_orb, spice_orb, models = prepare_nbody_orbits(empty_orb, use_nongravs=True)

    assert len(nbody_orb) == 0
    assert len(spice_orb) == 0
    assert models is None


def test_core_ssolocator_postfilter_nongravs_and_removed_asteroid_safety(
    monkeypatch: pytest.MonkeyPatch, sample_fovlist
) -> None:
    """SSOLocator(non_gravs=True) passes filtered nbody rows to make_nongravs_models."""
    import skyloc.core as core_mod
    from skyloc.core import SSOLocator

    comets = _make_comet_rows()
    vesta = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "4"].copy()
    vesta = vesta.assign(desig="4", A1=["invalid-string-value"])

    orb = pd.concat([comets.iloc[[0]], vesta, comets.iloc[[1]]], ignore_index=True)

    received_orbs: list[pd.DataFrame] = []

    def spy_make_nongravs(o, m=None):
        received_orbs.append(o.copy(deep=True))
        return [f"model-{d}" for d in o["desig"]]

    monkeypatch.setattr(core_mod, "make_nongravs_models", spy_make_nongravs)

    loc = SSOLocator(sample_fovlist, orb, non_gravs=True, drop_major_asteroids=True)

    assert len(received_orbs) == 1
    assert list(received_orbs[0]["desig"]) == ["comet-1", "comet-2"]
    assert loc.non_gravs == ["model-comet-1", "model-comet-2"]
    assert len(loc.orb) == 2

    # Second locator: explicit sequence input with mixed catalog (including Vesta)
    # asserts non_gravs list matches the postfiltered nbody rows (2 comets)
    sentinel_1, sentinel_2 = object(), object()
    loc_seq = SSOLocator(
        sample_fovlist,
        orb,
        non_gravs=[sentinel_1, sentinel_2],
        drop_major_asteroids=True,
    )
    assert len(loc_seq.orb) == 2
    assert list(loc_seq.orb["desig"]) == ["comet-1", "comet-2"]
    assert loc_seq.non_gravs == [sentinel_1, sentinel_2]
    assert loc_seq.non_gravs[0] is sentinel_1
    assert loc_seq.non_gravs[1] is sentinel_2


def test_core_ssolocator_spin_mapping_original_desig(sample_fovlist) -> None:
    """Sequence spin models normalize by original row designations including major asteroids."""
    from skyloc.core import SSOLocator

    comets = _make_comet_rows()
    vesta = SMALL_BODY_ORBITS.loc[SMALL_BODY_ORBITS["desig"] == "4"].copy()
    vesta.loc[:, "desig"] = "4"
    orb = pd.concat([comets.iloc[[0]], vesta], ignore_index=True)

    spin_obj_comet = (10.0, 20.0, 5.0)
    spin_obj_vesta = (30.0, 40.0, 6.0)
    spins_seq = [spin_obj_comet, spin_obj_vesta]

    loc = SSOLocator(
        sample_fovlist, orb, spins=spins_seq, non_gravs=False, drop_major_asteroids=True
    )

    assert loc.spins is not None
    assert loc.spins["comet-1"] is spin_obj_comet
    assert loc.spins["4"] is spin_obj_vesta
