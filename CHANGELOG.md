# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4] - 2026-11-29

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
- `query_orb_by_desig`: `max_workers` is removed. Queries run one at a time,
  as the JPL API fair-use policy asks. They also skip the astroquery reply
  cache, so each query returns the current SBDB orbit.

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
- `locator_twice(vmag_max=..., keep_comets=True)` and
  `SSOLocator.drop_faint`: after the 1st-stage FOV check, drop the objects
  whose V is larger than `vmag_max` in every FOV where they are found.
  Comets (by default) and objects without magnitude parameters are kept.
- `keteutils.check_kete_kernels`: check that kete can give the planet, Moon,
  and major-asteroid states and the Earth orientation at given epochs. One
  error lists every failure.

### Changed

- `pqfilt>=0.4.0` is required.
- Python >= 3.10 is required.
- The `kete_ipac` extra requires kete_ipac >= 1.1.3. Older kete_ipac (v1.x)
  is rejected at import.
- `locator_twice` and `SSOLocator.propagate_n_body` default to `jd0=None`
  (was `np.mean`). `None` reuses existing states at their own epoch.
  Without states, the start epoch is the earliest FOV epoch with kete
  (>=3.3), and `(min + max) / 2` of the FOV epochs with kete_ipac (v1.x).
  `calc-ephem` uses the same rule.
- Time-scale conversion uses Astropy/ERFA instead of a SPICE leap-seconds
  kernel. At J2000 noon UTC, ET changes from 64.183927 s to 64.183901 s.
- Regenerate these files: floating-point compact ephemerides that stored
  missing values as numeric sentinels, and state caches of near-parabolic
  orbits made with an affected Kete version.
- `elong_lead` now means that the target is west of the Sun in RA (morning
  sky), the same as the Horizons "/L" flag. Before, it was True for a target
  east of the Sun in ecliptic longitude. No tagged release had that meaning.
- `fetch_orb` also writes the radial law `g(r)` (`alpha`, `r_0`, `m`, `n`,
  `k`) of each object with non-gravitational terms. The bulk SBDB API does not
  give it, so `fetch_orb` queries the single-object API, one request at a time
  (about 1000 objects, several minutes). Before, every comet got the default
  water-ice law and every asteroid `(1 au / r)**2`. That is wrong for 25
  comets (CO-driven ones, 2I, 3I) and 9 asteroids (as of 2026 November).
  Run `fetch_orb(update_output=True)` once to add the law to an existing file.
- `query_orb_by_desig` adds `id_type` (`"search"`, `"desig"`, `"spk"`).
- `KETE_SBDB_MINIMUM_FIELDS` includes `soln_date`.

### Removed

- `Locator.fov_static_check`, a stub that did nothing. `StarLocator` keeps
  its own `fov_static_check`.
- `keteutils.horizonscov2elems`, an empty function.
- `keteutils.DEFAULT_SPICE_PLANETS`, an unused list.
- `filter_stderr_kete_loaded_asteroids`, which could not filter Kete's
  native stderr messages.
- `make_fovlist(output=..., overwrite=...)`. `output` only raised
  `NotImplementedError`; use `FOVCollection.save`.
- `KETE_PLANETS` fields `spkid` and `barycenter`. The new field
  `spice_target` holds the default SPICE target of each planet.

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
- `SSOLocator.propagate_n_body(output=...)`: states loaded from an existing
  file keep the file epoch. An explicit `jd0` that differs from it by
  `jd0_tol` or more raises `ValueError`.
- Solar interpolation uses both neighboring samples and raises outside the
  source range. Image normalization no longer overflows at the float32 maximum.
- `calc-ephem` with kete_ipac (v1.x): every epoch used one 2-body step from
  the middle epoch, with errors of 22,730 km for 433 Eros over ±180 days.
  The FOV check now uses the kete_ipac default `dt_limit` (3 days).
- `calc-ephem` ranges with short steps lost the last epoch: 10 s with
  `--step 1s` gave 10 epochs, not 11.
- Default SPICE planets: Mars to Pluto were missing with kete (>=3.3),
  because the loaded kernels have no 499-999. They are now the barycenters
  4-9.
- Numbered asteroids 199, 299, ..., 999 were renamed to planets (e.g., "499"
  to "mars"), so the locators dropped them. `map_spice_name_to_desig` no
  longer maps bare planet NAIF IDs.
- `horizons_vector(try_spice=True)`: a bare `location="399"` (an observatory
  site in Horizons) returned the geocenter. Only `None`, `"@..."`, and
  `"500@..."` use the local kernels now.
- `fetch_orb(update_output=...)`: a changed object that fails the reliability
  filter no longer keeps its old row. The file is replaced only after a
  complete write. SBDB queries are no longer cached in memory.
- `fetch_orb` without `A1`, `A2`, `A3`, or `DT` fields raised `KeyError`.
  Absent columns now count as zero in `m_ng`.
- Compact ephemerides round angles to the nearest stored step, so `alpha`,
  `elong`, and `lunar_elong` keep ±5" and the position angles ±10".
  The integer cast truncated them before.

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
