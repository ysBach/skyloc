Quickstart
==========

This page provides a brief overview of the most common skyloc workflows.

Locating objects in a field of view
-----------------------------------

The core workflow uses :class:`~skyloc.core.SSOLocator` to find Solar System
objects in prepared fields of view. Here ``fovs`` is a
:class:`~skyloc.keteutils.fov.FOVCollection` or a collection of Kete FOVs;
prepare the observer, epochs, and required kernels first.

.. code-block:: python

   import skyloc as sloc

   orb, m_ng = sloc.fetch_orb(output="orb_sbdb.parq")
   loc = sloc.SSOLocator(fovs, orb)
   loc.propagate_n_body()
   loc.fov_state_check()
   loc.calc_ephems()
   eph = loc.eph

Querying JPL SBDB
-----------------

Fetch orbital elements for small bodies using
:func:`~skyloc.query.fetch_orb`:

.. code-block:: python

   import skyloc as sloc

   orb, m_ng = sloc.fetch_orb(output="orb_sbdb.parq")

``orb`` is the orbital-element DataFrame; ``m_ng`` is its aligned boolean
mask for non-gravitational terms. This remains the normal input workflow.

Reusing full-catalog states
-------------------------

For repeated propagation or shared state caches, optionally construct
``catalog = sloc.CachedOrbPropagator(orb, m_ng)`` after fetching. It prepares source
states and force models once, then loads or computes a validated Parquet
cache at each requested epoch. Keep passing ``orb`` to the locator;
``simstates=...`` supplies the cached states alongside it. See
:ref:`repeated-nbody-propagation` for the complete example and cache limits.

Querying JPL Horizons
---------------------

Generate ephemerides via the Horizons system:

.. code-block:: python

   import skyloc as sloc

   eph_raw, eph_df = sloc.horizons_quick(
       objid="Ceres",
       epochs={"start": "2025-01-01", "stop": "2026-01-01", "step": "1d"},
       location="500@399",
   )

Interactive ephemeris plots
--------------------------

Export an HTML plot with a searchable **Quantities** panel. Each checkbox
controls one curve. Coordinates and additional numeric fields start hidden
when you supply your own axes. Your axis ranges, colors, and line styles
remain in effect.

Plot the raw Horizons table to make its returned quantities available::

   from astropy.time import Time
   from skyloc.plotutils import plot_ephemeris_plotly

   times = Time(eph_raw["datetime_jd"], format="jd", scale="utc")
   fig = plot_ephemeris_plotly(
       times,
       eph_raw,
       axis_configs={
           "distance": dict(
               cols=("r", "delta"),
               title="Distance [au]",
               unit="au",
               color=("#2ca02c", "#ff7f0e"),
               dash=("solid", "dot"),
           ),
       },
       output_html="ceres.html",
   )

Search for ``RA``, ``DEC``, ``Ecl``, or a column name in **Quantities**.
Use **Axes** for ranges and grids, **Style** for line appearance, and
**Restore defaults** to restore the initial curve selection.
Set ``include_extra_columns=False`` to export only your configured columns.
Omit ``axis_configs`` to use automatic quantity selection.

Move or share axes in the exported HTML:

1. Enable **Arrange axes** above the plot. Drag an axis line, tick label,
   title, or handle horizontally to move it. Arrow keys move a focused
   handle. Open an axis card in **Axes** for precise position and range controls.
2. Drag directly onto another visible axis to share its scale. Compatible
   targets turn green. The preview snaps to the target and says **Release to
   merge**. Release elsewhere to move the source axis. **Escape** cancels.
   The source axis disappears after a merge. Its curves and quantity controls
   move to the destination axis together.
3. Use **Separate** to give a grouped quantity its own axis. **Undo axis
   change** restores the previous arrangement. **Reset arrangement** restores
   the original assignments and positions while retaining visibility and zoom.

For a keyboard alternative, open an axis card in **Axes** and use **Share all
with**. A quantity's **Axis for** selector moves that quantity alone.

Sharing requires known matching units, the same numeric unit scale, and the
same axis type and direction. For example, ``au`` and ``AU`` can share an
axis. Degrees and radians cannot share one without converting the input
values first. Missing units disable sharing. Supply ``unit`` in an axis
configuration when the input does not identify its units.

The destination keeps its range settings. A fixed range can hide part of a
newly assigned curve. Use **auto range** or enter new limits when needed.
Sharing changes the display assignment, not the values or coordinate frame.
Arrangement changes apply to the open HTML session. Reloading restores the
exported arrangement.

Each y-axis selects its own readable tick spacing. Tick locations do not
follow the tick positions on another scale. Integer and fractional steps
adapt to the displayed range. Explicit tick settings on a supplied Plotly
figure remain in effect. Moving an axis horizontally changes its placement
without changing curve assignments, ranges, or tick settings on other axes.

The plot preserves returned values and coordinate conventions. It does not
transform between astrometric and apparent coordinates. Masked values remain
gaps. Unknown numeric fields receive separate axes. Their units appear only
when the input supplies them. Time, identifier, text, and boolean columns
do not become automatic curves.

The command-line workflow also preserves additional Horizons columns and
their units in the Parquet file::

   query-horizons Ceres -o ceres.parq --start 2026-10-20 --stop 2026-11-20 --plot ceres.html
   ephem2plotly ceres.parq -o ceres-reopened.html

.. rubric:: Manual tutorial: C/2026 S1

Query daily ephemerides for the comet from 2025-05-01 to 2030-12-31:

.. code-block:: console

   query-horizons "C/2026 S1" --start 2025-05-01 --stop 2030-12-31 --step 1d -o C2026S1.parq --plot C2026S1.html

The query requires access to JPL Horizons. It uses the default observer,
Earth's geocenter (``500@399``), and UTC epochs. It writes
``C2026S1.parq`` and ``C2026S1.html`` in the current directory.

Open ``C2026S1.html`` in a browser to check the plot:

1. Search for ``RA``, ``DEC``, or ``ecl`` in **Quantities**. Enable coordinate
   curves and check that their axes appear.
2. Drag the left scale vertically. The right scales should retain their
   ranges and tick labels. Zoom an angle scale to check that tick spacing
   remains readable at smaller ranges.
3. Enable **Arrange axes**. Drag a compatible axis onto another axis and
   release when **Release to merge** appears. Its curves should use the
   destination scale, and the empty source axis should disappear. Use
   **Undo axis change** to restore the separate axes.

Use ``query-horizons --quantities "1,2,3,20,31"`` to select Horizons quantity
codes. Without this option, the query uses the installed astroquery defaults.
Available fields depend on the target, observer, and selected quantities.
An older file cannot supply columns that were discarded before it was saved.
``horizons_quick`` still returns its existing comparison DataFrame as
``eph_df``. Use ``eph_raw`` for fields outside that comparison schema.

The default HTML contains Plotly and all curve data, including hidden curves.
It works without a network connection. More columns and epochs increase the
file size. Existing compact-file coordinate precision remains unchanged.

Compacting ephemeris files
--------------------------

Store ephemeris DataFrames efficiently using scaled-integer Parquet
compression:

.. code-block:: python

   import skyloc as sloc

   compact_df = sloc.compact_ephem_parq_cols(eph_df)
   compact_df.to_parquet("eph_compact.parq")

Fast WCS transformations
-------------------------

Use :class:`~skyloc.ioutils.wcs.FastTanSipWCS` for Numba-accelerated
WCS when processing many headers:

.. code-block:: python

   import skyloc as sloc

   wcs = sloc.FastTanSipWCS(header_dict)
   ra, dec = wcs.all_pix2world(x, y, 0)
