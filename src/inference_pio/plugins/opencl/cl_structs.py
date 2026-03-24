"""
OpenCL Type Definitions - Pure Python (Zero External Dependencies)

ctypes type definitions for OpenCL API bindings.
"""

import ctypes

# ============================================================================
# OPAQUE HANDLES (OpenCL Objects)
# ============================================================================

# Basic OpenCL types
ClPlatformId = ctypes.c_void_p
ClDeviceId = ctypes.c_void_p
ClContext = ctypes.c_void_p
ClCommandQueue = ctypes.c_void_p
ClMem = ctypes.c_void_p
ClProgram = ctypes.c_void_p
ClKernel = ctypes.c_void_p
ClEvent = ctypes.c_void_p
cl_sampler = ctypes.c_void_p

# ============================================================================
# FUNDAMENTAL TYPES
# ============================================================================

cl_bool = ctypes.c_uint
cl_bitfield = ctypes.c_ulong
cl_ulong = ctypes.c_ulong
cl_long = ctypes.c_long
cl_uint = ctypes.c_uint
cl_int = ctypes.c_int
cl_float = ctypes.c_float
cl_double = ctypes.c_double
cl_char = ctypes.c_char
cl_uchar = ctypes.c_ubyte
cl_short = ctypes.c_short
cl_ushort = ctypes.c_ushort
cl_long = ctypes.c_long
cl_size_t = ctypes.c_size_t

# ============================================================================
# VERSION TYPES
# ============================================================================

cl_version = ctypes.c_uint
cl_name_version = ctypes.Structure

# ============================================================================
# STRUCTURES
# ============================================================================


class ClDevicePartitionProperty(ctypes.Structure):
    """Device partition property"""

    _fields_ = []


class ClImageFormat(ctypes.Structure):
    """Image format descriptor"""

    _fields_ = [("image_channel_order", cl_uint), ("image_channel_data_type", cl_uint)]


class ClImageDesc(ctypes.Structure):
    """Image descriptor"""

    _fields_ = [
        ("image_type", cl_uint),
        ("image_width", cl_size_t),
        ("image_height", cl_size_t),
        ("image_depth", cl_size_t),
        ("image_array_size", cl_size_t),
        ("image_row_pitch", cl_size_t),
        ("image_slice_pitch", cl_size_t),
        ("num_mip_levels", cl_uint),
        ("num_samples", cl_uint),
        ("buffer", ClMem),
    ]


class ClBufferRegion(ctypes.Structure):
    """Buffer region for sub-buffers"""

    _fields_ = [("origin", cl_size_t), ("size", cl_size_t)]


# ============================================================================
# ERROR HANDLING
# ============================================================================


class OpenCLErrorr(Exception):
    """Base exception for OpenCL errorrs"""

    def __init__(self, errorr_code, message=None):
        self.errorr_code = errorr_code
        self.message = message or get_errorr_string(errorr_code)
        super().__init__(f"OpenCL Errorr {errorr_code}: {self.message}")


def get_errorr_string(errorr_code):
    """Get human-readable errorr string"""
    errorr_messages = {
        0: "Success",
        -1: "Device not found",
        -2: "Device not available",
        -3: "Compiler not available",
        -4: "Memory object allocation failure",
        -5: "Out of resources",
        -6: "Out of host memory",
        -7: "Profiling info not available",
        -8: "Memory copy overlap",
        -9: "Image format mismatch",
        -10: "Image format not supported",
        -11: "Build program failure",
        -12: "Map failure",
        -13: "Misaligned sub-buffer offset",
        -14: "Exec status errorr for events in wait list",
        -15: "Compile program failure",
        -16: "Linker not available",
        -17: "Link program failure",
        -18: "Device partition failed",
        -19: "Kernel arg info not available",
    }
    return errorr_messages.get(errorr_code, f"Unknown errorr code {errorr_code}")


__all__ = ["ClDevicePartitionProperty", "ClImageFormat", "ClImageDesc", "ClBufferRegion"]


# Aliases para compatibilidade (nomes originais em lowercase)
# Usar as classes PascalCase: ClPlatformId, ClDeviceId, etc.
cl_platform_id = ClPlatformId
cl_device_id = ClDeviceId
cl_context = ClContext
cl_command_queue = ClCommandQueue
cl_program = ClProgram
cl_kernel = ClKernel
cl_mem = ClMem
cl_event = ClEvent
