# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking

- `make_rect_fov` and `make_cone_fov`: pointing (RA/Dec, rotation) now comes
  right after `state_desig, jd_tdb`. Observer vectors are keyword-only
  (`pos_au=`, `vel_aupd=`) and default to Earth's geocenter.
- Solar spectra: use `sloc.get_solspect()` and `sloc.solspect_addcols()`.
  `SOLSPECT`, `solspect_wlcut()`, and `update_solspects()` are removed.
  The default reference is now `source="tsis_full"`. Use `source="astm"`
  for the previous one.
- Orbit designations must be unique SBDB strings (`"1"`, not `1`).
- `make_nongravs_models` parameter overrides are keyword-only.
- `DEFAULT_KERNEL_NAMES` no longer includes `satellites_2025-2035.bsp`.
  Pass explicit kernel paths to use natural satellites.

### Added

- `CachedOrbPropagator(orb, m_ng)`: prepare n-body states once and reuse validated
  single-file Parquet caches.
- `jd_tol` and `jd0_tol`: tunable epoch reuse for catalog propagation and
  `locator_twice`.
- `keteutils.table_to_states`: corrects Kete's near-parabolic orbit
  conversion (0.999 <= e <= 1.001). Skyloc applies it automatically when the
  installed Kete needs it.
- Asteroid spins: `SpiceLocator.calc_ephems(spins=...)`, `dhour_obs` from
  `IAUSpin`, and opt-in Ceres/Vesta models in `geometry.IAU_ASTEROID_SPINS`.
- `spicetools.apparent.apparent_ephem` for planets and natural satellites,
  with new `kernelutil`, `bodyutil`, and `timeutil` helpers and
  `geometry.obsgeom` primitives.
- TSIS-1 HSRS solar references (`tsis_full`, `tsis`) with `dflam`
  uncertainty propagation.
- Lunar elongation: `calc_ephems`, the locators, and `locator_twice` add
  the Target-Observer-Moon angle `lunar_elong` by default. Pass
  `lunar_elong=False` to omit it.
- Ephemeris Plotly plots: extra y-axes for numeric columns and an in-browser
  axis editor. `query-horizons` adds `--quantities`.
- Documentation site at <https://ysbach.github.io/skyloc/> (Quarto), with
  the API reference and tutorials.

### Changed

- `pqfilt>=0.4.0` is required.
- Time-scale conversion uses Astropy/ERFA instead of a SPICE leap-seconds
  kernel. At J2000 noon UTC, ET changes from 64.183927 s to 64.183901 s.
- Regenerate these files: floating-point compact ephemerides that stored
  missing values as numeric sentinels, and state caches of near-parabolic
  orbits made with an affected Kete version.

### Fixed

- Ephemeris filtering keeps missing values through compaction and filters.
  Filters run before column selection. Grouped CLI expressions with `&`,
  `|`, and `~` work.
- `SBDBQuery`: valid options no longer raise, invalid limits raise before the
  query, and converted flags stay boolean.
- `times2et(..., scale="tdb")` returns 0 at J2000 and keeps sub-millisecond
  precision. Fast SPICE lookups without kernels now raise instead of
  returning zero vectors.
- `SSOLocator`: empty FOVs return early, caches use only the selected orbit
  rows, and `fov_state_check` raises on SPICE failures instead of logging them.
- Solar interpolation uses both neighboring samples and raises outside the
  source range. Image normalization no longer overflows at the float32 maximum.

## [0.3.1] - 2026-06-15

### Fixed
- Fixed `ImportError` by consuming public `pqfilt` v0.2.1 APIs (`to_pyarrow_expr` and `filter_df`).

## [0.3] - 2026-06-15

### Added
- Galactic coordinate (`glx_lon`, `glx_lat`) support in final ephemeris.
- `sun_target_pa` support for Horizons queries.
- Automated package publication and release workflows.

## [0.2]

### Added
- `utils.py`: `au2km`, `km2au`, `kmps2aupd`, `aupd2kmps`
