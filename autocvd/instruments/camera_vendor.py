"""Immutable Toupcam vendor wrapper.

This module intentionally delegates to the original top-level `toupcam.py`
without modifying it. That keeps the vendor file untouched while still giving
the package a stable import location.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def _find_vendor_path() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / "toupcam.py"
        if candidate.is_file():
            return candidate
    raise ImportError(f"Unable to locate toupcam.py starting from {current}")


_VENDOR_PATH = _find_vendor_path()
_SPEC = spec_from_file_location("autocvd_vendor_toupcam", _VENDOR_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load Toupcam vendor module from {_VENDOR_PATH}")
_MODULE = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def __getattr__(name):
    return getattr(_MODULE, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_MODULE)))
