"""
OpenCL Base Package

Base classes and utilities for OpenCL plugins.
Zero external dependencies - uses only Python stdlib and system OpenCL libraries.
"""

from .base_plugin import (
    OpenCLContextManager,
    OpenCLMemoryManager,
    OpenCLKernelManager,
    OpenCLAPI,
    OpenCLLibraryLoader,
    OpenCLError,
    CL_SUCCESS,
    CL_DEVICE_TYPE_GPU,
    CL_DEVICE_TYPE_CPU,
    CL_MEM_READ_WRITE,
    CL_MEM_READ_ONLY,
    CL_MEM_WRITE_ONLY,
)

__all__ = [
    "OpenCLContextManager",
    "OpenCLMemoryManager",
    "OpenCLKernelManager",
    "OpenCLAPI",
    "OpenCLLibraryLoader",
    "OpenCLError",
    "CL_SUCCESS",
    "CL_DEVICE_TYPE_GPU",
    "CL_DEVICE_TYPE_CPU",
    "CL_MEM_READ_WRITE",
    "CL_MEM_READ_ONLY",
    "CL_MEM_WRITE_ONLY",
]
