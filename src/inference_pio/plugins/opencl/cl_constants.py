"""
OpenCL Constants - Pure Python (Zero External Dependencies)

OpenCL specification constants for ctypes bindings.
"""

# ============================================================================
# BOOLEAN CONSTANTS
# ============================================================================
CL_TRUE = 1
CL_FALSE = 0

# ============================================================================
# ERROR CODES
# ============================================================================
CL_SUCCESS = 0
CL_DEVICE_NOT_FOUND = -1
CL_DEVICE_NOT_AVAILABLE = -2
CL_COMPILER_NOT_AVAILABLE = -3
CL_MEM_OBJECT_ALLOCATION_FAILURE = -4
CL_OUT_OF_RESOURCES = -5
CL_OUT_OF_HOST_MEMORY = -6
CL_PROFILING_INFO_NOT_AVAILABLE = -7
CL_MEM_COPY_OVERLAP = -8
CL_IMAGE_FORMAT_MISMATCH = -9
CL_IMAGE_FORMAT_NOT_SUPPORTED = -10
CL_BUILD_PROGRAM_FAILURE = -11
CL_MAP_FAILURE = -12
CL_MISALIGNED_SUB_BUFFER_OFFSET = -13
CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST = -14
CL_COMPILE_PROGRAM_FAILURE = -15
CL_LINKER_NOT_AVAILABLE = -16
CL_LINK_PROGRAM_FAILURE = -17
CL_DEVICE_PARTITION_FAILED = -18
CL_KERNEL_ARG_INFO_NOT_AVAILABLE = -19

# ============================================================================
# DEVICE TYPES
# ============================================================================
CL_DEVICE_TYPE_DEFAULT = 1 << 0
CL_DEVICE_TYPE_CPU = 1 << 1
CL_DEVICE_TYPE_GPU = 1 << 2
CL_DEVICE_TYPE_ACCELERATOR = 1 << 3
CL_DEVICE_TYPE_CUSTOM = 1 << 4
CL_DEVICE_TYPE_ALL = 0xFFFFFFFF

# ============================================================================
# MEMORY FLAGS
# ============================================================================
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_WRITE_ONLY = 1 << 1
CL_MEM_READ_ONLY = 1 << 2
CL_MEM_USE_HOST_PTR = 1 << 3
CL_MEM_ALLOC_HOST_PTR = 1 << 4
CL_MEM_COPY_HOST_PTR = 1 << 5
CL_MEM_HOST_WRITE_ONLY = 1 << 7
CL_MEM_HOST_READ_ONLY = 1 << 8
CL_MEM_HOST_NO_ACCESS = 1 << 9

# ============================================================================
# KERNEL ARG INFO
# ============================================================================
CL_KERNEL_ARG_ADDRESS_GLOBAL = 0x1194
CL_KERNEL_ARG_ADDRESS_LOCAL = 0x1195
CL_KERNEL_ARG_ADDRESS_CONSTANT = 0x1196
CL_KERNEL_ARG_ADDRESS_PRIVATE = 0x1197

CL_KERNEL_ARG_ACCESS_READ_ONLY = 0x11A0
CL_KERNEL_ARG_ACCESS_WRITE_ONLY = 0x11A1
CL_KERNEL_ARG_ACCESS_READ_WRITE = 0x11A2
CL_KERNEL_ARG_ACCESS_NONE = 0x11A3

# ============================================================================
# PROGRAM BUILD INFO
# ============================================================================
CL_PROGRAM_BUILD_STATUS = 0x1181
CL_PROGRAM_BUILD_OPTIONS = 0x1182
CL_PROGRAM_BUILD_LOG = 0x1183

# ============================================================================
# COMMAND QUEUE FLAGS
# ============================================================================
CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE = 1 << 0
CL_QUEUE_PROFILING_ENABLE = 1 << 1

# ============================================================================
# MEM OBJECT TYPE
# ============================================================================
CL_MEM_OBJECT_BUFFER = 0x10F0
CL_MEM_OBJECT_IMAGE2D = 0x10F1
CL_MEM_OBJECT_IMAGE3D = 0x10F2

# ============================================================================
# PROFILING INFO
# ============================================================================
CL_PROFILING_COMMAND_QUEUED = 0x1280
CL_PROFILING_COMMAND_SUBMIT = 0x1281
CL_PROFILING_COMMAND_START = 0x1282
CL_PROFILING_COMMAND_END = 0x1283

# ============================================================================
# DEVICE INFO
# ============================================================================
CL_DEVICE_TYPE = 0x1000
CL_DEVICE_NAME = 0x102B
CL_DEVICE_VENDOR = 0x102C
CL_DEVICE_VERSION = 0x102F
CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_DEVICE_LOCAL_MEM_SIZE = 0x1023

# ============================================================================
# KERNEL INFO
# ============================================================================
CL_KERNEL_FUNCTION_NAME = 0x1190
CL_KERNEL_NUM_ARGS = 0x1191
CL_KERNEL_REFERENCE_COUNT = 0x1192
CL_KERNEL_CONTEXT = 0x1193
