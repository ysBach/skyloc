"""SPICE kernel utilities: meta-files, ordered loading, coverage validation.

Provides :func:`make_meta` for creating SPICE kernel meta-files from a
list of kernel paths (with path symbols and automatic line splitting),
:func:`load_kernels` for plain ordered ``furnsh``, and
:func:`validate_coverage` for gap-free SPK coverage checks before long runs.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import spiceypy as sp
from spiceypy.utils.exceptions import SpiceyError

from ..configs import PKG_PATH
from ..consts import S_PER_DAY

__all__ = [
    "make_meta",
    "DEFAULT_KERNEL_NAMES",
    "default_kernel_paths",
    "load_kernels",
    "validate_coverage",
]


# Path to spicetools/kernels:
DEFAULT_KERNELS = str(PKG_PATH / "kernels")

#: Ordered baseline kernel set (relative to `DEFAULT_KERNELS`): LSK, two PCKs and
#: DE440s. This is a baseline, not complete planet-center or natural-satellite
#: coverage. ``de440s.bsp`` is not packaged; fetch it once with
#: `skyloc.jplhorizons.download_jpl_de` (default target is this directory).
#: Planet-center and satellite SPKs are supplied explicitly to `load_kernels`.
DEFAULT_KERNEL_NAMES = (
    "lsk/naif0012.tls",
    "pck/pck00011.tpc",
    "pck/gm_de440.tpc",
    "de440s.bsp",
)


def default_kernel_paths(kernel_dir: str | Path | None = None) -> list[Path]:
    """Return the baseline kernel paths in load order.

    Use this to inspect or fingerprint the paths without loading kernels.
    Call `load_kernels` directly when only loading is needed.

    Parameters
    ----------
    kernel_dir : str or pathlib.Path, optional
        Directory containing the baseline kernels. Defaults to the packaged
        kernel directory.

    Returns
    -------
    list of pathlib.Path
        Paths corresponding to `DEFAULT_KERNEL_NAMES`, in their declared
        order.
    """
    root = Path(DEFAULT_KERNELS if kernel_dir is None else kernel_dir)
    return [root / name for name in DEFAULT_KERNEL_NAMES]


# Basic template for the meta file:
META_TEMPLATE = r"""\begintext
This meta file contains the paths to needed SPICE kernels.

\begindata
PATH_VALUES     = (
    {}
)
PATH_SYMBOLS    = (
    {}
)

KERNELS_TO_LOAD = (
    {}
)
"""


def make_meta(
    *args,
    path_values="",
    path_symbols="",
    autoreplace=False,
    output="kernel_meta",
    load=False,
):
    """Create a kernel meta file from a list of kernel paths.

    Parameters
    ----------
    *args : str
        List of kernel paths. Some files that are avaliable within this package
        can be specified by using ``$KERNELS``. For example,

        ::

        make_meta(
            "$KERNELS/lsk/naif0012.tls",
            "$KERNELS/pck/gm_de440.tpc",
            "$KERNELS/pck/pck00011.tpc"
        )

    path_values, path_symbols : str, path-like, or list of those, optional
        PATH_VALUES and corresponding PATH_SYMBOLS to be included in the meta
        file. Can be provided as a single string or a list of strings. They
        must have the same length. Whatever is provided, the first entry will
        be the default kernel path of SPICEtools (``kernels/`` directory) and
        the symbol ``"KERNELS"`` (which should be used with dollar sign
        as``"$KERNELS"`` when the user uses it in `args`).

    autoreplace : bool, optional
        If `True`, replace occurrences of `path_values` in `args` with
        corresponding `path_symbols`. Default is `False`.

    output : str, path-like, optional
        Name of the output kernel meta file.
        Default is ``kernel_meta`` and this file without further extension will
        be created in the current working directory.

    load : bool, optional
        If `True`, load the kernels after creating the meta file and return the
        handle.
        Default is `False`.

    Returns
    -------
    None
    """
    pv = [str(DEFAULT_KERNELS)]
    if path_values:
        if isinstance(path_values, str):
            path_values = [path_values]
        path_values = [str(p) for p in path_values]

    pv.extend(path_values)

    ps = ["KERNELS"]
    if path_symbols:
        if isinstance(path_symbols, str):
            path_symbols = [path_symbols]
        path_symbols = [str(s) for s in path_symbols]
    ps.extend(path_symbols)

    if len(path_values) != len(path_symbols):
        raise ValueError("`path_values` and `path_symbols` must have the same length.")

    pv_str = ",\n    ".join(f"'{str(p)}'" for p in pv)
    ps_str = ",\n    ".join(f"'{str(s)}'" for s in ps)

    if autoreplace:
        _args = []
        for i, _arg in enumerate(args):
            for val, sym in zip(pv, ps):
                _args.append(_arg.replace(val, sym))
        args = _args

    kernstrs = make_kernels_to_load(*args)  # create the list of kernels to load
    kerns = ",\n    ".join(kernstrs)

    with open(output, "w") as f:
        f.write(META_TEMPLATE.format(pv_str, ps_str, kerns))

    if load:
        import spiceypy as sp

        return sp.furnsh(str(output))


def make_kernels_to_load(*args, linemax=79):
    """Create a list of kernels to load from the given arguments.

    Parameters
    ----------
    *args : str
        List of kernel paths. If a kernel path is longer than `linemax` characters,
        it will be split into multiple strings following the SPICE format.
        https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/kernel.html#Additional%20Meta-kernel%20Specifications

    linemax : int, optional
        Maximum number of characters in a line. Default is 79 for safety.

    Returns
    -------
    list
        List of kernel paths.
    """
    kernstrs = []
    if not args:
        raise ValueError("No kernel paths provided.")
    for arg in args:
        arg = str(arg)
        if len(arg) < linemax:
            kernstrs.append(f"'{arg}'")
        else:
            arg_spl = arg.split("/")
            _part = arg_spl[0]
            for part in arg_spl[1:]:
                if len(_part) + len(part) + 1 <= (linemax - 1):
                    _part += "/" + part
                else:
                    kernstrs.append(f"'{_part}/+'")
                    _part = part
            kernstrs.append(f"'{_part}'")

    return kernstrs


def load_kernels(
    paths: Sequence[str | Path] | None = None, clear: bool = False
) -> list[Path]:
    """``furnsh`` kernels in the given order; never clears unless ``clear``.

    Parameters
    ----------
    paths : sequence of path-like, optional
        Kernel files in load order. Default: `DEFAULT_KERNEL_NAMES` under
        `DEFAULT_KERNELS`. Locally supplied kernels, including planet-center
        and natural-satellite SPKs, must be listed here in full; this function
        performs no automatic discovery.
    clear : bool, optional
        If `True`, ``kclear`` the CSPICE pool first.

    Returns
    -------
    list of Path
        The kernels loaded, in order.
    """
    if paths is None:
        paths = default_kernel_paths()
    paths = [Path(p) for p in paths]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Kernel(s) not found: {missing}")
    if clear:
        sp.kclear()
    for p in paths:
        sp.furnsh(str(p))
    return paths


# =============================================================================
# SPK coverage validation
# =============================================================================
def _loaded_spk_files() -> list[str]:
    """Paths of all SPK files currently in the CSPICE pool (load order)."""
    out = []
    for i in range(sp.ktotal("SPK")):
        with sp.no_found_check():
            fname, _ftype, _src, _handle, found = sp.kdata(i, "SPK")
        if found:
            out.append(fname)
    return out


def _body_coverage(
    body: int, spk_files: Sequence[str] | None = None, size: int = 200_000
):
    """Union SPK coverage window of ``body`` over all loaded SPK files."""
    if spk_files is None:
        spk_files = _loaded_spk_files()
    cover = sp.cell_double(size)
    for fname in spk_files:
        ids = sp.spkobj(fname)
        if int(body) in {ids[i] for i in range(sp.card(ids))}:
            sp.spkcov(fname, int(body), cover)  # spkcov unions into `cover`
    return cover


def _window_intervals(win) -> list[tuple[float, float]]:
    return [tuple(sp.wnfetd(win, i)) for i in range(sp.wncard(win))]


def _check_window(win, et_start: float, et_end: float, *, label: str) -> None:
    """Raise if ``[et_start, et_end]`` is not inside a single window interval."""
    if sp.wncard(win) == 0:
        raise RuntimeError(f"{label}: not present in any loaded SPK kernel")
    if not sp.wnincd(float(et_start), float(et_end), win):
        try:
            utc = f" ({sp.et2utc(et_start, 'ISOC', 0)} .. {sp.et2utc(et_end, 'ISOC', 0)} UTC)"
        except SpiceyError:  # no LSK loaded
            utc = ""
        raise RuntimeError(
            f"{label}: required interval ET [{et_start:.3f}, {et_end:.3f}]{utc} "
            f"is not covered without gaps; coverage intervals: "
            f"{_window_intervals(win)[:10]}"
        )


def validate_coverage(
    bodies: Iterable[int],
    et_min: float,
    et_max: float,
    pad_s: float = S_PER_DAY,
) -> dict[int, list[tuple[float, float]]]:
    """Require gap-free SPK coverage of every body in `bodies`.

    Coverage is the union of the ``spkcov`` windows over all loaded SPK
    files; ``[et_min - pad_s, et_max + pad_s]`` must lie inside one interval
    of it (``wnincd``), so mid-range gaps are rejected. Only the listed
    bodies are checked: pass every body the run evaluates (targets, satellite
    primaries, observer center, Sun). SPK center chains are not walked; a
    missing intermediate center raises a ``SpiceyError`` at the first state
    evaluation instead.

    Parameters
    ----------
    bodies : iterable of int
        NAIF IDs to check.
    et_min, et_max : float
        Range of evaluation epochs, TDB seconds past J2000.
    pad_s : float, optional
        Padding on both sides [s]: light time below, margin sampling above.
        Default is one day.

    Returns
    -------
    dict
        ``{body: [(et_start, et_end), ...]}`` coverage intervals per body.

    Raises
    ------
    RuntimeError
        No SPK loaded, a body without any SPK segment, or a coverage gap
        inside the padded range.
    """
    spk_files = _loaded_spk_files()
    if not spk_files:
        raise RuntimeError("No SPK kernels loaded")
    et_lo = float(et_min) - float(pad_s)
    et_hi = float(et_max) + float(pad_s)
    checked: dict[int, list[tuple[float, float]]] = {}
    for body in sorted({int(b) for b in bodies}):
        win = _body_coverage(body, spk_files)
        _check_window(win, et_lo, et_hi, label=f"spkid={body}; kernels={spk_files}")
        checked[body] = _window_intervals(win)
    return checked
