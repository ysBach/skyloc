Command-Line Tools
==================

skyloc provides three CLI tools registered as console-script entry points.

.. contents:: Tools
   :local:
   :depth: 1

query-horizons
--------------

Query JPL Horizons for a target and save the ephemeris as a Parquet file.

.. code-block:: bash

   # Basic usage: Ceres ephemeris for one year
   query-horizons "Ceres" -o ceres.parq \
       --start 2025-01-01 --stop 2026-01-01

   # With interactive HTML plot
   query-horizons "3200" -o phaethon.parq \
       --start 2025-01-01 --stop 2026-01-01 \
       --plot phaethon.html

   # Discrete epochs (TDB)
   query-horizons "Ceres" -o ceres.parq \
       --epochs "2460600.5,2460601.5" --in-tdb

Options
^^^^^^^

``--start``
   Start time (ISO format). Defaults to now.

``--stop``
   Stop time (ISO format). Defaults to now.

``--step``
   Step size (Horizons syntax, e.g. ``1d``, ``6h``). Default: ``1d``.

``--epochs``
   Comma-separated JD values for discrete-epoch mode.

``--location``
   Observer location code. Default: ``500@399`` (geocentre).

``--compact / --no-compact``
   Compact output using scaled integers + HEALPix. Default: ``--compact``.

``--plot PATH``
   Also save an interactive HTML plot.

``--in-tdb``
   Interpret epoch times as TDB instead of UTC.

filter-ephem
------------

Filter compacted ephemeris Parquet files using ``pqfilt`` expression syntax.

.. code-block:: bash

   # Filter by magnitude
   filter-ephem data/*.parquet -f "vmag < 20" -o filtered.parquet

   # Both bounds on the same column (multiple flags are AND-ed)
   filter-ephem data/*.parquet \
       -f "vmag > 10" -f "vmag < 20" -o out.parquet

   # Parentheses, OR, and NOT use PQfilt syntax
   filter-ephem data/*.parquet \
       -f "(vmag > 10 & vmag < 20) | ~(alpha <= 100)" -o out.parquet

   # Decode HEALPix coordinates before filtering on declination
   filter-ephem data/*.parquet --no-per-file \
       -f "vmag < 20 & dec > 30" -o out.parquet

   # Select specific columns
   filter-ephem data/*.parquet \
       -f "vmag < 20" --columns desig,ra,dec,vmag -o out.parquet

Options
^^^^^^^

``-f / --filter EXPR``
   Filter expression (repeatable; multiple are AND-combined).
   Supports repeated columns, ``&``, ``|``, ``~``, parentheses, membership,
   and ``is null`` / ``is not null`` through PQfilt's parser.
   Values use original units: ``alpha > 100`` means degrees, even when
   ``alpha`` is stored as a scaled integer.

``-o / --output PATH``
   Output file path (required).

``--overwrite``
   Overwrite output if it already exists.

``--columns COLS``
   Comma-separated list of columns to include.

``--per-file / --no-per-file``
   Filter each file separately (default) or load all first.
   Coordinate filters (such as ``dec > 30``) require ``--no-per-file``
   because the compact files store coordinates as HEALPix indices.

The Python APIs accept the same expression syntax::

   filter_ephem(files, filters="vmag > 10 & vmag < 20")
   load_compact_parq_ephem(path, filters="vmag < 10 | alpha > 100")

Parsed PQfilt expression objects, tuple lists, and OR groups of tuple lists
are also accepted. Existing keyword filters remain supported and combine
with ``filters=`` using AND.

Skyloc adapts PQfilt expressions for compact column names, scaling, and
missing-value encoding. Nulls, NaNs, and compact integer sentinels do not
satisfy comparisons, including negated comparisons. Use ``vmag is null``
to select missing values. A row with missing ``vmag`` can still match
``vmag < 10 | alpha > 100`` through the ``alpha`` branch. These logical
missing-value rules are specific to Skyloc's ephemeris adapter.

For exact comparisons at quantization boundaries, use ``--no-per-file`` to
compare decoded values. The existing pushdown path scales thresholds, which
can round differently: a stored integer ``-99`` with factor ``360`` decodes
to ``-0.275``, but multiplying that float by ``360`` gives
``-99.00000000000001``. Equality may therefore miss the row in per-file mode.

ephem2plotly
------------

Render an ephemeris Parquet file as an interactive HTML plot.

.. code-block:: bash

   ephem2plotly eph.parq -o eph.html
   ephem2plotly eph.parq -o eph.html --width 1600 --height 900
   ephem2plotly eph.parq -o eph.html --title "3200 Phaethon"

Options
^^^^^^^

``-o / --output PATH``
   Output HTML file path (required).

``--width / --height``
   Figure dimensions in pixels.

``--title TEXT``
   HTML document title.

``--no-webgl``
   Use standard SVG traces instead of WebGL.
