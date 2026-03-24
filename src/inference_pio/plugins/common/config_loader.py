"""
Config Loader - Python Wrapper

Provides fast JSON-like configurestion parsing.

Usage:
    from inference_pio.plugins.common import config_loader

    # Parse integer
    hidden_size = config_loader.parse_config_int(json_str, "hidden_size")

    # Parse float
    lr = config_loader.parse_config_float(json_str, "learning_rate")

    # Parse string
    model_type = config_loader.parse_config_string(json_str, "model_type")
"""

import ctypes
from pathlib import Path
from typing import Optional

_lib: Optional[ctypes.CDLL] = None


def _load_library() -> Optional[ctypes.CDLL]:
    global _lib
    if _lib is not None:
        return _lib

    possible_names = [
        "libconfig_loader.dll",
        "libconfig_loader.so",
        "config_loader.dll",
        "config_loader.so",
    ]
    search_paths = [Path(__file__).parent]

    for base_path in search_paths:
        for name in possible_names:
            lib_path = base_path / name
            if lib_path.exists():
                try:
                    _lib = ctypes.CDLL(str(lib_path))
                    _setup_function_signatures(_lib)
                    return _lib
                except OSError:
                    pass
    return None


def _get_library() -> Optional[ctypes.CDLL]:
    return _load_library()


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    lib.parse_config_int.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.parse_config_int.restype = ctypes.c_int
    lib.parse_config_float.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.parse_config_float.restype = ctypes.c_float
    lib.parse_config_string.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.parse_config_string.restype = ctypes.c_int
    lib.parse_config_bool.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.parse_config_bool.restype = ctypes.c_int
    lib.config_has_key.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.config_has_key.restype = ctypes.c_int
    lib.get_config_loader_version.argtypes = []
    lib.get_config_loader_version.restype = ctypes.c_char_p


def parse_config_int(json_str: str, key: str) -> int:
    """Parse an integer value from JSON-like string by key."""
    lib = _get_library()
    if lib is not None:
        json_bytes = json_str.encode("utf-8")
        key_bytes = key.encode("utf-8")
        return lib.parse_config_int(json_bytes, key_bytes)
    return _parse_config_int_python(json_str, key)


def parse_config_float(json_str: str, key: str) -> float:
    """Parse a float value from JSON-like string by key."""
    lib = _get_library()
    if lib is not None:
        json_bytes = json_str.encode("utf-8")
        key_bytes = key.encode("utf-8")
        return lib.parse_config_float(json_bytes, key_bytes)
    return _parse_config_float_python(json_str, key)


def parse_config_string(json_str: str, key: str) -> Optional[str]:
    """Parse a string value from JSON-like string by key."""
    lib = _get_library()
    if lib is not None:
        json_bytes = json_str.encode("utf-8")
        key_bytes = key.encode("utf-8")
        output_size = 1024
        output = ctypes.create_string_buffer(output_size)
        result = lib.parse_config_string(json_bytes, key_bytes, output, output_size)
        if result == 0:
            return output.value.decode("utf-8")
        return None
    return _parse_config_string_python(json_str, key)


def parse_config_bool(json_str: str, key: str) -> Optional[bool]:
    """Parse a boolean value from JSON-like string by key."""
    lib = _get_library()
    if lib is not None:
        json_bytes = json_str.encode("utf-8")
        key_bytes = key.encode("utf-8")
        result = lib.parse_config_bool(json_bytes, key_bytes)
        if result == -1:
            return None
        return result == 1
    return _parse_config_bool_python(json_str, key)


def config_has_key(json_str: str, key: str) -> bool:
    """Check if a key exists in JSON."""
    lib = _get_library()
    if lib is not None:
        json_bytes = json_str.encode("utf-8")
        key_bytes = key.encode("utf-8")
        return lib.config_has_key(json_bytes, key_bytes) == 1
    return key in json_str


def _parse_config_int_python(json_str: str, key: str) -> int:
    """Pure Python integer parsing."""
    import re

    pattern = f'"{key}"\\s*:\\s*(-?\\d+)'
    match = re.search(pattern, json_str)
    if match:
        return int(match.group(1))
    return -1


def _parse_config_float_python(json_str: str, key: str) -> float:
    """Pure Python float parsing."""
    import re

    pattern = f'"{key}"\\s*:\\s*(-?[\\d.]+(?:[eE][+-]?\\d+)?)'
    match = re.search(pattern, json_str)
    if match:
        return float(match.group(1))
    return 0.0


def _parse_config_string_python(json_str: str, key: str) -> Optional[str]:
    """Pure Python string parsing."""
    import re

    pattern = f'"{key}"\\s*:\\s*"([^"]*)"'
    match = re.search(pattern, json_str)
    if match:
        return match.group(1)
    return None


def _parse_config_bool_python(json_str: str, key: str) -> Optional[bool]:
    """Pure Python boolean parsing."""
    import re

    pattern = f'"{key}"\\s*:\\s*(true|false)'
    match = re.search(pattern, json_str, re.IGNORECASE)
    if match:
        return match.group(1).lower() == "true"
    return None


def get_version() -> str:
    lib = _get_library()
    if lib is None:
        return "N/A (using Python fallback)"
    version = lib.get_config_loader_version()
    return version.decode("utf-8") if version else "Unknown"


__all__ = [
    "parse_config_int",
    "parse_config_float",
    "parse_config_string",
    "parse_config_bool",
    "config_has_key",
    "get_version",
]
