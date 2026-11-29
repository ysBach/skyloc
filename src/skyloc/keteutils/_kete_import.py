"""
Centralized lazy import handling for kete.

Two kete are supported. They install under the same distribution name ``kete``:

- kete_ipac (v1.x), the Caltech-IPAC version (``skyloc[kete_ipac]``), 1.1.3 or
  later.
- kete (>=3.3), the separated kete (``skyloc[kete]``).

skyloc rejects kete 3.0-3.2, because kete 3.3 changed ``fov_state_check``.

"""

from __future__ import annotations

import inspect
import re
from functools import wraps
from importlib.metadata import PackageNotFoundError, version

__all__ = [
    "kete",
    "KETE_AVAILABLE",
    "KETE_VERSION",
    "KETE_GE_3_3",
    "require_kete",
]

#: `True` if a supported kete version is importable.
KETE_AVAILABLE = False
#: Installed kete distribution version string, or `None` if unavailable.
KETE_VERSION: str | None = None
#: `True` for kete (>=3.3). `False` for kete_ipac (v1.x), or when kete is
#: unavailable. kete 4.x and later are rejected at import.
KETE_GE_3_3 = False
kete = None
msg = (
    "kete is required but not installed."
    "\n\nFor kete (>=3.3): pip install 'skyloc[kete]'"
    "\nFor kete_ipac (v1.x): pip install 'skyloc[kete_ipac]'"
)

try:
    import kete

    KETE_VERSION = version("kete")
except (ImportError, PackageNotFoundError):
    kete = None
else:
    # Leading release numbers only, so "3.3" or "1.1.4rc1" also parse.
    _release = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", KETE_VERSION)
    _major, _minor, _patch = (
        (int(part or 0) for part in _release.groups()) if _release else (0, 0, 0)
    )
    # kete 3.3 changed fov_state_check, so kete 3.0-3.2 are rejected.
    if (_major == 1 and (_minor, _patch) >= (1, 3)) or (_major == 3 and _minor >= 3):
        KETE_AVAILABLE = True
        KETE_GE_3_3 = _major == 3
    else:
        kete = None
        msg = (
            f"kete {KETE_VERSION} is installed, but skyloc supports only "
            "kete_ipac 1.1.3 or later (v1.x) and kete 3.3 or later."
            "\n\nFor kete (>=3.3): pip install 'skyloc[kete]'"
            "\nFor kete_ipac (v1.x): pip install 'skyloc[kete_ipac]'"
        )


def require_kete(func=None):
    """Decorator or function to ensure kete is available.

    Can be used as:

    1. Decorator: @require_kete
    2. Function call: require_kete() (auto-detects function name)

    Parameters
    ----------
    func : callable, optional
        Function to decorate. If None, acts as a function call and auto-detects
        the calling function name from the call stack.

    Examples
    --------
    As a decorator:

    .. code-block:: python

        @require_kete
        def my_function():
            return kete.State(...)

    As a function call (auto-detects name):

    .. code-block:: python

        def my_function():
            require_kete()  # Auto-detects "my_function"
            return kete.State(...)
    """

    if callable(func):
        if KETE_AVAILABLE:
            # Avoid extra call overhead when kete is installed.
            return func

        func_name = func.__name__

        @wraps(func)
        def wrapper(*args, **kwargs):
            if not KETE_AVAILABLE:
                raise ImportError(
                    f"{func_name} requires kete, but it is not installed.\n\n{msg}"
                )
            return func(*args, **kwargs)

        return wrapper

    if not KETE_AVAILABLE:
        frame = inspect.currentframe()
        if frame and frame.f_back:
            func_name = frame.f_back.f_code.co_name
        else:
            func_name = None

        if func_name:
            raise ImportError(
                f"{func_name} requires kete, but it is not installed.\n\n{msg}"
            )
        raise ImportError(msg)

    return None
