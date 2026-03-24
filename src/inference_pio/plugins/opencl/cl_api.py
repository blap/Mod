"""
OpenCL API Wrappers - Pure Python (Zero External Dependencies)

Python wrappers for OpenCL API functions using ctypes.
"""

import ctypes

from .cl_constants import (
    CL_DEVICE_TYPE_GPU,
    CL_SUCCESS,
)
from .cl_structs import (
    OpenCLErrorr,
    cl_bitfield,
    cl_bool,
    cl_command_queue,
    cl_context,
    cl_device_id,
    cl_event,
    cl_int,
    cl_kernel,
    cl_long,
    cl_mem,
    cl_platform_id,
    cl_program,
    cl_size_t,
    cl_uint,
)


class OpenCLAPI:
    """
    Python wrapper for OpenCL API via ctypes.

    Provides type-safe access to OpenCL functions.
    """

    def __init__(self, lib):
        self.lib = lib
        self._setup_signatures()

    def _setup_signatures(self):
        """Setup ctypes signatures for OpenCL functions"""

        # =====================================================================
        # PLATFORM APIs
        # =====================================================================
        self.lib.clGetPlatformIDs.argtypes = [
            cl_uint,
            ctypes.POINTER(cl_platform_id),
            ctypes.POINTER(cl_uint),
        ]
        self.lib.clGetPlatformIDs.restype = cl_int

        self.lib.clGetPlatformInfo.argtypes = [
            cl_platform_id,
            cl_uint,
            cl_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(cl_size_t),
        ]
        self.lib.clGetPlatformInfo.restype = cl_int

        # =====================================================================
        # DEVICE APIs
        # =====================================================================
        self.lib.clGetDeviceIDs.argtypes = [
            cl_platform_id,
            cl_bitfield,
            cl_uint,
            ctypes.POINTER(cl_device_id),
            ctypes.POINTER(cl_uint),
        ]
        self.lib.clGetDeviceIDs.restype = cl_int

        self.lib.clGetDeviceInfo.argtypes = [
            cl_device_id,
            cl_uint,
            cl_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(cl_size_t),
        ]
        self.lib.clGetDeviceInfo.restype = cl_int

        # =====================================================================
        # CONTEXT APIs
        # =====================================================================
        self.lib.clCreateContext.argtypes = [
            ctypes.POINTER(cl_long),
            cl_uint,
            ctypes.POINTER(cl_device_id),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateContext.restype = cl_context

        self.lib.clCreateContextFromType.argtypes = [
            ctypes.POINTER(cl_long),
            cl_bitfield,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateContextFromType.restype = cl_context

        self.lib.clRetainContext.argtypes = [cl_context]
        self.lib.clRetainContext.restype = cl_int

        self.lib.clReleaseContext.argtypes = [cl_context]
        self.lib.clReleaseContext.restype = cl_int

        # =====================================================================
        # COMMAND QUEUE APIs
        # =====================================================================
        self.lib.clCreateCommandQueue.argtypes = [
            cl_context,
            cl_device_id,
            cl_bitfield,
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateCommandQueue.restype = cl_command_queue

        self.lib.clReleaseCommandQueue.argtypes = [cl_command_queue]
        self.lib.clReleaseCommandQueue.restype = cl_int

        # =====================================================================
        # MEMORY OBJECT APIs
        # =====================================================================
        self.lib.clCreateBuffer.argtypes = [
            cl_context,
            cl_bitfield,
            cl_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateBuffer.restype = cl_mem

        self.lib.clRetainMemObject.argtypes = [cl_mem]
        self.lib.clRetainMemObject.restype = cl_int

        self.lib.clReleaseMemObject.argtypes = [cl_mem]
        self.lib.clReleaseMemObject.restype = cl_int

        self.lib.clEnqueueReadBuffer.argtypes = [
            cl_command_queue,
            cl_mem,
            cl_bool,
            cl_size_t,
            cl_size_t,
            ctypes.c_void_p,
            cl_uint,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueReadBuffer.restype = cl_int

        self.lib.clEnqueueWriteBuffer.argtypes = [
            cl_command_queue,
            cl_mem,
            cl_bool,
            cl_size_t,
            cl_size_t,
            ctypes.c_void_p,
            cl_uint,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueWriteBuffer.restype = cl_int

        # =====================================================================
        # PROGRAM OBJECT APIs
        # =====================================================================
        self.lib.clCreateProgramWithSource.argtypes = [
            cl_context,
            cl_uint,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(cl_size_t),
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateProgramWithSource.restype = cl_program

        self.lib.clCreateProgramWithBinary.argtypes = [
            cl_context,
            cl_uint,
            ctypes.POINTER(cl_device_id),
            ctypes.POINTER(cl_size_t),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),
            ctypes.POINTER(cl_int),
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateProgramWithBinary.restype = cl_program

        self.lib.clRetainProgram.argtypes = [cl_program]
        self.lib.clRetainProgram.restype = cl_int

        self.lib.clReleaseProgram.argtypes = [cl_program]
        self.lib.clReleaseProgram.restype = cl_int

        self.lib.clBuildProgram.argtypes = [
            cl_program,
            cl_uint,
            ctypes.POINTER(cl_device_id),
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.lib.clBuildProgram.restype = cl_int

        self.lib.clGetProgramBuildInfo.argtypes = [
            cl_program,
            cl_device_id,
            cl_uint,
            cl_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(cl_size_t),
        ]
        self.lib.clGetProgramBuildInfo.restype = cl_int

        # =====================================================================
        # KERNEL APIs
        # =====================================================================
        self.lib.clCreateKernel.argtypes = [cl_program, ctypes.c_char_p, ctypes.POINTER(cl_int)]
        self.lib.clCreateKernel.restype = cl_kernel

        self.lib.clCreateKernelsInProgram.argtypes = [
            cl_program,
            cl_uint,
            ctypes.POINTER(cl_kernel),
            ctypes.POINTER(cl_uint),
        ]
        self.lib.clCreateKernelsInProgram.restype = cl_int

        self.lib.clRetainKernel.argtypes = [cl_kernel]
        self.lib.clRetainKernel.restype = cl_int

        self.lib.clReleaseKernel.argtypes = [cl_kernel]
        self.lib.clReleaseKernel.restype = cl_int

        self.lib.clSetKernelArg.argtypes = [cl_kernel, cl_uint, cl_size_t, ctypes.c_void_p]
        self.lib.clSetKernelArg.restype = cl_int

        # =====================================================================
        # COMMAND EXECUTION APIs
        # =====================================================================
        self.lib.clEnqueueNDRangeKernel.argtypes = [
            cl_command_queue,
            cl_kernel,
            cl_uint,
            ctypes.POINTER(cl_size_t),
            ctypes.POINTER(cl_size_t),
            ctypes.POINTER(cl_size_t),
            cl_uint,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueNDRangeKernel.restype = cl_int

        self.lib.clEnqueueTask.argtypes = [
            cl_command_queue,
            cl_kernel,
            cl_uint,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueTask.restype = cl_int

        self.lib.clFinish.argtypes = [cl_command_queue]
        self.lib.clFinish.restype = cl_int

        self.lib.clFlush.argtypes = [cl_command_queue]
        self.lib.clFlush.restype = cl_int

        # =====================================================================
        # EVENT APIs
        # =====================================================================
        self.lib.clWaitForEvents.argtypes = [cl_uint, ctypes.POINTER(cl_event)]
        self.lib.clWaitForEvents.restype = cl_int

        self.lib.clGetEventInfo.argtypes = [
            cl_event,
            cl_uint,
            cl_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(cl_size_t),
        ]
        self.lib.clGetEventInfo.restype = cl_int

        self.lib.clReleaseEvent.argtypes = [cl_event]
        self.lib.clReleaseEvent.restype = cl_int

        # =====================================================================
        # ERROR APIs (OpenCL 3.0+)
        # =====================================================================
        # Note: clGetErrorrString só disponível em OpenCL 3.0+
        # Para OpenCL 1.2, usar get_errorr_string() do cl_structs

    # =========================================================================
    # HELPER METHODS
    # =========================================================================

    def check_errorr(self, errorr_code, message="OpenCL operation failed"):
        """Check OpenCL errorr code and raise exception if failed"""
        if errorr_code != CL_SUCCESS:
            raise OpenCLErrorr(errorr_code, message)

    def get_platform_ids(self):
        """Get list of available platforms"""
        num_platforms = cl_uint()
        self.check_errorr(
            self.lib.clGetPlatformIDs(0, None, ctypes.byref(num_platforms)),
            "Failed to get platform count",
        )

        if num_platforms.value == 0:
            return []

        platforms = (cl_platform_id * num_platforms.value)()
        self.check_errorr(
            self.lib.clGetPlatformIDs(num_platforms.value, platforms, None),
            "Failed to get platforms",
        )

        return list(platforms)

    def get_device_ids(self, platform, device_type=CL_DEVICE_TYPE_GPU):
        """Get list of devices for a platform"""
        num_devices = cl_uint()
        errorr = self.lib.clGetDeviceIDs(platform, device_type, 0, None, ctypes.byref(num_devices))

        if errorr != CL_SUCCESS or num_devices.value == 0:
            return []

        devices = (cl_device_id * num_devices.value)()
        self.check_errorr(
            self.lib.clGetDeviceIDs(platform, device_type, num_devices.value, devices, None),
            "Failed to get devices",
        )

        return list(devices)
