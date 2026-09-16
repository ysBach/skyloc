"""Stderr filtering utilities for Python-level stderr streams.

These utilities wrap and temporarily redirect Python's ``sys.stderr`` stream
to filter messages matching given string prefixes.

Note that swapping ``sys.stderr`` in Python only intercepts calls to
``sys.stderr.write()``. It cannot intercept direct writes to operating-system
file descriptor 2, such as messages emitted by compiled C libraries or Rust's
``eprintln!`` macro.
"""

import sys
from contextlib import contextmanager

from ._util import get_kete_loaded_objects

__all__ = [
    "filter_stderr",
    "filter_stderr_kete_loaded_asteroids",
]


class FilteredStderr:
    """File-like stderr wrapper that suppresses lines matching given prefixes.

    Parameters
    ----------
    filter_startswith : str or list of str
        Prefix(es) of stderr lines to suppress.
    original_stderr : file-like
        The original ``sys.stderr`` to delegate non-suppressed writes to.
    """

    def __init__(self, filter_startswith, original_stderr):
        self.filter_startswith = (
            filter_startswith
            if isinstance(filter_startswith, (list, tuple))
            else [filter_startswith]
        )
        self.original_stderr = original_stderr

    def write(self, text):
        if not any(text.startswith(s) for s in self.filter_startswith):
            self.original_stderr.write(text)

    def flush(self):
        self.original_stderr.flush()


@contextmanager
def filter_stderr(filter_startswith):
    r"""Redirect stderr to filter out specific strings.

    Parameters
    ----------
    filter_startswith : list
        List of strings to filter out from stderr.

    Returns
    -------
    None

    Notes
    -----
    This context manager only filters calls made through Python's
    `sys.stderr` object. It does not intercept direct operating-system
    file descriptor 2 writes (e.g. from C or Rust native code).

    Examples
    --------
    ::

        with filter_stderr(["[WARN]"]):
            sys.stderr.write("[WARN] Suppressed warning\n")
            sys.stderr.write("[INFO] Visible message\n")
    """
    original_stderr = sys.stderr
    filtered_stderr = FilteredStderr(filter_startswith, original_stderr)
    sys.stderr = filtered_stderr
    try:
        yield
    finally:
        sys.stderr = original_stderr


def filter_stderr_kete_loaded_asteroids():
    """Return a :func:`filter_stderr` context manager for loaded asteroids.

    Builds filter prefixes from the 5 loaded asteroid designations so that
    kete's Rust-level ``"Impact detected between ..."`` warnings for
    self-colliding perturber asteroids are silently suppressed.

    Returns
    -------
    contextmanager
        A context manager that filters asteroid-impact stderr messages.
    """
    cache = get_kete_loaded_objects()
    filter_startswith = []
    for astnum_str in cache['asteroids']:
        filter_startswith.append(f'Impact detected between (Name("{astnum_str}"))  ')
    return filter_stderr(filter_startswith)
