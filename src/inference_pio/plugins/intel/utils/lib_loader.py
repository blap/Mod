"""
Intel Plugin - Library Loader

Re-exports load_backend_lib from cpu/utils for shared library loading.
"""

import sys
from pathlib import Path

# Import from cpu/utils/lib_loader
_cpu_utils_path = Path(__file__).parent.parent / "cpu" / "utils"
sys.path.insert(0, str(_cpu_utils_path))

try:
    from lib_loader import load_backend_lib  # noqa: F401
finally:
    sys.path.pop(0)

__all__ = ["load_backend_lib"]
