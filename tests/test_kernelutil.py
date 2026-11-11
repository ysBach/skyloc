"""Tests for default SPICE kernel path selection."""

from pathlib import Path

import skyloc.spicetools.kernelutil as kernelutil


def test_default_kernel_paths_uses_requested_directory(tmp_path: Path) -> None:
    """Default kernel names are joined to the caller's directory in order."""
    expected = [tmp_path / name for name in kernelutil.DEFAULT_KERNEL_NAMES]

    assert kernelutil.default_kernel_paths(tmp_path) == expected


def test_load_kernels_uses_default_kernel_paths(tmp_path: Path, monkeypatch) -> None:
    """Loading without explicit paths uses the reusable path helper."""
    paths = [tmp_path / name for name in kernelutil.DEFAULT_KERNEL_NAMES]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    calls = []
    monkeypatch.setattr(kernelutil, "DEFAULT_KERNELS", str(tmp_path))
    monkeypatch.setattr(kernelutil.sp, "kclear", lambda: calls.append("clear"))
    monkeypatch.setattr(kernelutil.sp, "furnsh", lambda path: calls.append(path))

    loaded = kernelutil.load_kernels(clear=True)

    assert loaded == paths
    assert calls == ["clear", *(str(path) for path in paths)]
