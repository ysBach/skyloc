Installation
============

Requirements
------------

skyloc requires Python ≥ 3.10 and the following core dependencies:

- ``numpy``
- ``numba``
- ``pandas``
- ``astropy``
- ``spiceypy``
- ``requests``
- ``astroquery``
- ``healpy``
- ``pyarrow``
- ``click``
- ``pqfilt``

Install from PyPI
-----------------

.. code-block:: bash

   pip install skyloc

Install from source
-------------------

.. code-block:: bash

   git clone https://github.com/ysBach/skyloc.git
   cd skyloc
   pip install -e ".[dev]"

Optional Extras
---------------

**kete** — the default extra for N-body orbit propagation. It installs
kete (>=3.3) and is also included in ``skyloc[full]``.

.. code-block:: bash

   pip install 'skyloc[kete]'

**kete_ipac** — the Caltech-IPAC fork at v1.1.4 when using uv from a Skyloc
checkout. This fork requires Python 3.9–3.13 and a Rust toolchain.

.. code-block:: bash

   UV_PROJECT_ENVIRONMENT=.venv-ipac uv sync --python 3.13 --extra kete_ipac

For pip, specify the Git source explicitly. The published extra alone
selects the kete_ipac (v1.x) package from PyPI.
Set the build backend to use PyO3 for the Git install. The uv command above
sets this option automatically.

.. code-block:: bash

   pip install --config-settings='build-args=--bindings pyo3 --features kete_core/pyo3' 'kete @ git+https://github.com/Caltech-IPAC/kete.git@v1.1.4'
   pip install 'skyloc[kete_ipac]'

Both branches install and import as ``kete``. Use separate environments for
the upstream and legacy branches.

**plotly** — interactive HTML ephemeris plots:

.. code-block:: bash

   pip install plotly

Documentation build
-------------------

To build the documentation locally:

.. code-block:: bash

   pip install sphinx sphinx_rtd_theme sphinx-copybutton numpydoc
   cd docs
   make html

The built pages will be in ``docs/_build/html/``.
