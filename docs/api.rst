API Reference
=============

.. autosummary::
   :toctree: _autosummary
   :recursive:

   skyloc
   skyloc.solspect

.. _repeated-nbody-propagation:

Repeated n-body propagation (optional)
--------------------------------------

Keep using ``orb, m_ng = sloc.fetch_orb(...)`` with ``sloc.SSOLocator`` or
``sloc.locator_twice``. Add ``sloc.CachedOrbPropagator`` only when preparing the same full
catalog repeatedly or sharing propagated-state caches across runs. It
reuses source states and force models and checks cache compatibility;
it does not replace fetching or the DataFrame.

Fetch the usual inputs, then prepare one catalog::

   import skyloc as sloc

   orb, m_ng = sloc.fetch_orb(output="orb_sbdb.parq")
   catalog = sloc.CachedOrbPropagator(orb, m_ng)
   states = catalog.propagate(target_jd, output="current.parq")

``orb_sbdb.parq`` holds orbital elements; ``current.parq`` holds propagated
states. The result is a Kete ``SimultaneousStates`` or ``None`` for an empty
n-body catalog, not another orbital-element DataFrame.

``target_jd`` is your selected TDB Julian date. Reuse ``catalog`` for
subsequent epochs. A compatible cache at ``current.parq`` skips integration;
a missing or incompatible cache is recomputed.

Set the allowed epoch difference per call: ``catalog.propagate(...,
jd_tol=tol_days)`` or ``catalog.load_cache(..., jd=target_jd,
jd_tol=tol_days)``. The default remains ``1e-5`` days (0.864 seconds), and
``jd_tol`` must be finite and positive. Reused states keep their stored epoch.
This tolerance controls reuse, not a bound on position error.

Locators still take the same ``orb``. Pass the returned object using
``simstates=states``, not an unchecked file path. ``locator_twice`` reuses
states only at matching epochs; other epochs start from orbital elements.
Set ``jd0_tol=tol_days`` on ``locator_twice`` or
``SSOLocator.propagate_n_body``. The two-pass wrapper uses that value for
both stages; ``jd0_tol=0`` disables epoch-based reuse. Catalog calls use
``overwrite=True`` to force recomputation.
Keep the catalog's default force settings, the fetched ``m_ng``, and the
locator defaults when following this example. A reused first stage then
includes asteroid perturbations too. Custom force masks/settings need
matching locator configuration. The
:download:`complete optional workflow guide <quarto/guides/cached-orb-propagator.qmd>`
shows the FOV epoch and handoff explicitly.

Epochs are Julian dates in TDB. The constructor prepares source states and
comet-force parameters once. Construct a new catalog when these inputs or
the propagation settings change. The major asteroids (the five asteroid
perturbers of kete) are excluded by their exact SBDB numbers. The catalog rejects names and SPICE IDs
for those five bodies; use SBDB numbers such as ``"1"`` for Ceres. Keep the
full orbit table when passing
these states to ``locator_twice``, which handles those asteroids separately.
An empty n-body catalog returns ``None`` without writing a cache.

``load_cache`` checks source identity, force settings, Kete version, object
coverage, and epoch. It returns ``None`` for missing or incompatible caches;
permission and other I/O errors raise. Pass ``jd=target_jd`` to require that
epoch, or omit it to load a compatible cache at its stored epoch. In-memory
``initial_states`` must come
from the same catalog; their provenance cannot be inferred from vectors alone.
Suppressed NaN states remain failed through chained propagation.

Each generated cache is one Parquet file. Its footer contains the catalog
fingerprint and TDB epoch. Moving or renaming that file preserves the cache;
no JSON companion or cache directory is needed. Missing or incompatible
embedded metadata causes recomputation. Earlier sidecars are ignored.

Writes use a private temporary directory beside the output. Kete creates the
new file there with normal process-umask permissions. One replacement publishes
the file after states and metadata have been written; earlier failures preserve
the old cache. Normal completion and Python exceptions remove the temporary
directory. A forced kill may leave it behind, but readers ignore it. Delete an
abandoned temporary directory only after its writer has stopped.

Kete defines the table layout. PyArrow preserves that table while adding the
metadata; saving costs one additional table read/write. Atomic replacement
does not guarantee power-loss durability. Concurrent writers to the same
path are unsupported. Changing SPICE kernels or an unversioned local Kete
build requires manually regenerating caches.

Thermal spin geometry
---------------------

Pass spin models to ``SpiceLocator.calc_ephems`` to obtain sub-solar and
sub-observer latitudes/longitudes plus the observer local hour angle::

   import skyloc as sloc

   locator = sloc.SpiceLocator(fovs, targets=["ceres", "vesta"])
   locator.fov_spice_check()
   locator.calc_ephems(spins=sloc.geometry.IAU_ASTEROID_SPINS)
   eph = locator.eph

Keys must match emitted state designations exactly. Kete's default SPICE
asteroid states use lowercase names (``"ceres"``, ``"vesta"``). A spin table
may contain targets absent from a FOV; unmatched entries are ignored. For
``SSOLocator`` or the module-level ``calc_ephems``, use the orbit designation
instead, for example ``spins={"1": sloc.geometry.IAU_ASTEROID_SPINS["ceres"]}`` when the
orbit row uses ``"1"``. Pole-only models return latitudes without hour angles.

``dhour_obs`` is in degrees in ``[-180, 180)`` and equals
``wrap180(sign(wdot) * (subobs_lon - subsol_lon))``. Zero means noon;
positive values mean the afternoon side when the Sun is held fixed during
rotation. It is not a predicted thermal lag. With negative ``wdot``, latitudes
also need their signs reversed when a thermal model measures them from the
angular-momentum axis. Zero rotation or zero transverse Sun/observer projection
returns ``NaN``; near-pole angles can be numerically ill-conditioned.

Spin orientation uses the target state epoch, which Kete's normal FOV checks
already correct for observer light time. The observer remains at the FOV
epoch. No additional light-time iteration is applied. Compact Parquet keeps
the new spin columns as floating-point values without extra quantization.

``IAU_ASTEROID_SPINS`` follows NAIF's
`pck00011.tpc <https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc>`_
and the WGCCRE 2015 report (Archinal et al. 2018,
`doi:10.1007/s10569-017-9805-5 <https://doi.org/10.1007/s10569-017-9805-5>`_).
It contains fixed equatorial J2000 poles and linear prime-meridian models
from TDB JD 2451545.0. These are explicit historical models, independent of
loaded kernels; they do not select a mission-specific coordinate solution.

The registry is a plain dictionary of frozen ``IAUSpin`` values. Copy it before
replacing entries for your own model set.

``elong_lead`` remains a spin-independent leading/trailing flag. It does not
identify the body's afternoon side or a universal pre/post-opposition time.

Kernel paths without loading
----------------------------

``spicetools.kernelutil.load_kernels()`` loads the baseline kernels directly.
Use ``default_kernel_paths(kernel_dir=None)`` only when you need their ordered
paths without modifying the SPICE kernel pool, for example to fingerprint a
configuration or select a different kernel directory. Both operations use
the same ``DEFAULT_KERNEL_NAMES`` list.

Kete eccpara compatibility
-------------------------

Some Kete versions round an eccentricity close to 1.0 to exactly 1.0 when they
turn an orbit table into states, so a slightly elliptic or slightly hyperbolic
comet silently becomes a parabola.

Skyloc never modifies Kete. Instead, call Skyloc's own converter::

   import skyloc as sloc

   states = sloc.keteutils.table_to_states(orb)                     # corrected
   states = sloc.keteutils.table_to_states(orb, eccpara_fix=False)  # plain Kete

With ``eccpara_fix=True`` (the default) and an affected Kete version, only the
rows with ``0.999 <= ecc <= 1.001`` are rebuilt, keeping the eccentricity you
supplied. Every other row and every other case goes straight to
``kete.mpc.table_to_states``, which keeps its own behavior at all times.
Skyloc's own orbit ingestion (``SSOLocator.states_from_orb`` and
``orb2state_propagate``) uses the corrected path.

Those rows are rebuilt by placing the object at the perihelion of the
osculating (two-body) orbit its elements describe, then moving it to the
element epoch with SPICE ``prop2b``:

.. code-block:: text

   orbital elements (defined at epoch)
       |
       v
   artificial Keplerian perihelion state
       |
       |  2-body propagation (prop2b)
       v
   state vector at epoch
       |
       |  N-body propagation (optionally non-grav terms)
       v
   predicted future/past trajectory under the chosen force model

That perihelion is the one implied by the elements, not necessarily the real
object's perihelion passage. The ``prop2b`` step recovers the position and
velocity stored in the elements; it does not track the real comet between
those dates. The physics comes afterwards, in Kete's unchanged N-body
propagation with planets and any non-gravitational terms you supply. Supply a
consistent set of elements from one orbit solution.

Inspect the detection result with::

   sloc.keteutils.KETE_ECCPARA_FIX_NEEDED  # True, False, or None without Kete
   sloc.keteutils.KETE_ECCPARA_FIX_REASON  # one-sentence explanation

The check runs once, when ``skyloc.keteutils`` is first imported. When it does
not find the bug, every call is forwarded to Kete; the converter still costs
one branch and one Python call per table, but performs no row scan and no
repeated probing. The check only catches this one known bug; it does not
certify a Kete version as correct in general, and it does not add support for
other Kete API versions. If the check cannot run, it raises ``RuntimeError``
instead of quietly skipping the repair. When Kete is absent,
``sloc.keteutils.KETE_ECCPARA_FIX_NEEDED`` is ``None`` and calling the converter raises
``ImportError``.

Things the correction cannot reach:

* Direct ``kete.mpc.table_to_states`` calls in your own code. Use
  ``sloc.keteutils.table_to_states`` instead.
* States already saved in files or held by locator instances. Regenerate those
  caches if they involve eccentricity near 1.0.
* ``CometElements.state``, element conversion in reverse, and Rust-internal
  covariance sampling.
