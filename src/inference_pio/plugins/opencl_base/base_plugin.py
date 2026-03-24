"""
OpenCL Base Plugin - Base Class for All OpenCL Plugins

Provides common OpenCL functionality via ctypes without pyopencl dependency.
Used by generic, Intel, and AMD OpenCL plugins.

Zero external dependencies - uses only Python stdlib and system OpenCL libraries.
"""

import ctypes
import logging
import os
import platform
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# OpenCL Constants
# ============================================================================

CL_SUCCESS = 0
CL_DEVICE_TYPE_GPU = 1 << 2
CL_DEVICE_TYPE_CPU = 1 << 1
CL_DEVICE_TYPE_ACCELERATOR = 1 << 3
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_WRITE_ONLY = 1 << 1
CL_MEM_READ_ONLY = 1 << 2
CL_MEM_COPY_HOST_PTR = 1 << 3


# ============================================================================
# OpenCL Type Definitions
# ============================================================================

cl_int = ctypes.c_int
cl_uint = ctypes.c_uint
cl_long = ctypes.c_long
cl_bitfield = ctypes.c_ulonglong
cl_size_t = ctypes.c_size_t
cl_bool = ctypes.c_uint

# Opaque handles
cl_platform_id = ctypes.c_void_p
cl_device_id = ctypes.c_void_p
cl_context = ctypes.c_void_p
cl_command_queue = ctypes.c_void_p
cl_mem = ctypes.c_void_p
cl_program = ctypes.c_void_p
cl_kernel = ctypes.c_void_p
cl_event = ctypes.c_void_p


# ============================================================================
# OpenCL Error Exception
# ============================================================================

class OpenCLError(Exception):
    """OpenCL error exception."""
    
    def __init__(self, error_code: int, message: str = ""):
        self.error_code = error_code
        self.message = message
        super().__init__(f"OpenCL Error {error_code}: {message}")


# ============================================================================
# OpenCL Library Loader
# ============================================================================

class OpenCLLibraryLoader:
    """Dynamic loader for OpenCL runtime library."""
    
    def __init__(self):
        self.lib = None
        self._load_library()
    
    def _load_library(self):
        """Load OpenCL runtime library from system paths."""
        system = platform.system()
        search_paths = self._get_search_paths(system)
        
        for path in search_paths:
            if os.path.exists(path):
                try:
                    self.lib = ctypes.CDLL(path)
                    logger.info(f"Loaded OpenCL runtime: {path}")
                    return
                except OSError as e:
                    logger.warning(f"Failed to load {path}: {e}")
        
        # Fallback: try generic name
        try:
            lib_name = "OpenCL.dll" if system == "Windows" else "libOpenCL.so"
            self.lib = ctypes.CDLL(lib_name)
            logger.info(f"Loaded OpenCL from PATH: {lib_name}")
            return
        except OSError as e:
            logger.warning(f"Failed to load from PATH: {e}")
        
        raise RuntimeError(
            "OpenCL runtime not found. Please install GPU drivers."
        )
    
    def _get_search_paths(self, system: str) -> List[str]:
        """Get list of standard OpenCL library paths."""
        if system == "Windows":
            return [
                # NVIDIA CUDA
                f"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v{v}\\bin\\OpenCL.dll"
                for v in ["12.9", "12.8", "12.7", "12.6", "12.5", "12.4", "12.3", "12.2", "12.1", "12.0", "11.8"]
            ] + [
                # AMD
                "C:\\Program Files\\AMD\\ROCm\\6.0\\bin\\OpenCL.dll",
                "C:\\Program Files\\AMD\\ROCm\\5.7\\bin\\OpenCL.dll",
                # Intel
                "C:\\Program Files\\Intel\\oneAPI\\Compiler\\latest\\bin\\OpenCL.dll",
                # System
                "C:\\Windows\\System32\\OpenCL.dll",
            ]
        elif system == "Linux":
            return [
                "/usr/lib/x86_64-linux-gnu/libOpenCL.so",
                "/usr/lib64/libOpenCL.so",
                "/usr/lib/libOpenCL.so",
                "/usr/local/cuda/lib64/libOpenCL.so",
                "/opt/rocm/lib/libOpenCL.so",
            ]
        elif system == "Darwin":
            return [
                "/System/Library/Frameworks/OpenCL.framework/OpenCL",
            ]
        else:
            raise RuntimeError(f"OpenCL not supported on {system}")
    
    def is_loaded(self) -> bool:
        """Check if library was successfully loaded."""
        return self.lib is not None


# ============================================================================
# OpenCL API Wrapper
# ============================================================================

class OpenCLAPI:
    """Python wrapper for OpenCL API via ctypes."""
    
    def __init__(self, lib):
        self.lib = lib
        self._setup_signatures()
    
    def _setup_signatures(self):
        """Setup ctypes signatures for OpenCL functions."""
        
        # Platform APIs
        self.lib.clGetPlatformIDs.argtypes = [
            cl_uint, ctypes.POINTER(cl_platform_id), ctypes.POINTER(cl_uint)
        ]
        self.lib.clGetPlatformIDs.restype = cl_int
        
        self.lib.clGetPlatformInfo.argtypes = [
            cl_platform_id, cl_uint, cl_size_t, ctypes.c_void_p, ctypes.POINTER(cl_size_t)
        ]
        self.lib.clGetPlatformInfo.restype = cl_int
        
        # Device APIs
        self.lib.clGetDeviceIDs.argtypes = [
            cl_platform_id, cl_bitfield, cl_uint,
            ctypes.POINTER(cl_device_id), ctypes.POINTER(cl_uint)
        ]
        self.lib.clGetDeviceIDs.restype = cl_int
        
        self.lib.clGetDeviceInfo.argtypes = [
            cl_device_id, cl_uint, cl_size_t, ctypes.c_void_p, ctypes.POINTER(cl_size_t)
        ]
        self.lib.clGetDeviceInfo.restype = cl_int
        
        # Context APIs
        self.lib.clCreateContext.argtypes = [
            ctypes.POINTER(cl_long), cl_uint, ctypes.POINTER(cl_device_id),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(cl_int)
        ]
        self.lib.clCreateContext.restype = cl_context
        
        self.lib.clReleaseContext.argtypes = [cl_context]
        self.lib.clReleaseContext.restype = cl_int
        
        # Command Queue APIs
        self.lib.clCreateCommandQueue.argtypes = [
            cl_context, cl_device_id, cl_bitfield, ctypes.POINTER(cl_int)
        ]
        self.lib.clCreateCommandQueue.restype = cl_command_queue
        
        self.lib.clReleaseCommandQueue.argtypes = [cl_command_queue]
        self.lib.clReleaseCommandQueue.restype = cl_int
        
        # Memory APIs
        self.lib.clCreateBuffer.argtypes = [
            cl_context, cl_bitfield, cl_size_t, ctypes.c_void_p, ctypes.POINTER(cl_int)
        ]
        self.lib.clCreateBuffer.restype = cl_mem
        
        self.lib.clReleaseMemObject.argtypes = [cl_mem]
        self.lib.clReleaseMemObject.restype = cl_int
        
        self.lib.clEnqueueReadBuffer.argtypes = [
            cl_command_queue, cl_mem, cl_bool, cl_size_t, cl_size_t,
            ctypes.c_void_p, cl_uint, ctypes.POINTER(cl_event), ctypes.POINTER(cl_event)
        ]
        self.lib.clEnqueueReadBuffer.restype = cl_int
        
        self.lib.clEnqueueWriteBuffer.argtypes = [
            cl_command_queue, cl_mem, cl_bool, cl_size_t, cl_size_t,
            ctypes.c_void_p, cl_uint, ctypes.POINTER(cl_event), ctypes.POINTER(cl_event)
        ]
        self.lib.clEnqueueWriteBuffer.restype = cl_int
        
        # Program APIs
        self.lib.clCreateProgramWithSource.argtypes = [
            cl_context, cl_uint,
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(cl_size_t),
            ctypes.POINTER(cl_int)
        ]
        self.lib.clCreateProgramWithSource.restype = cl_program
        
        self.lib.clBuildProgram.argtypes = [
            cl_program, cl_uint, ctypes.POINTER(cl_device_id),
            ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p
        ]
        self.lib.clBuildProgram.restype = cl_int
        
        self.lib.clReleaseProgram.argtypes = [cl_program]
        self.lib.clReleaseProgram.restype = cl_int
        
        # Kernel APIs
        self.lib.clCreateKernel.argtypes = [
            cl_program, ctypes.c_char_p, ctypes.POINTER(cl_int)
        ]
        self.lib.clCreateKernel.restype = cl_kernel
        
        self.lib.clSetKernelArg.argtypes = [cl_kernel, cl_uint, cl_size_t, ctypes.c_void_p]
        self.lib.clSetKernelArg.restype = cl_int
        
        self.lib.clReleaseKernel.argtypes = [cl_kernel]
        self.lib.clReleaseKernel.restype = cl_int
        
        # Command Execution APIs
        self.lib.clEnqueueNDRangeKernel.argtypes = [
            cl_command_queue, cl_kernel, cl_uint,
            ctypes.POINTER(cl_size_t), ctypes.POINTER(cl_size_t),
            ctypes.POINTER(cl_size_t), cl_uint,
            ctypes.POINTER(cl_event), ctypes.POINTER(cl_event)
        ]
        self.lib.clEnqueueNDRangeKernel.restype = cl_int
        
        self.lib.clFinish.argtypes = [cl_command_queue]
        self.lib.clFinish.restype = cl_int
    
    def check_error(self, error_code: int, message: str = ""):
        """Check OpenCL error code and raise exception if failed."""
        if error_code != CL_SUCCESS:
            raise OpenCLError(error_code, message)


# ============================================================================
# OpenCL Context Manager
# ============================================================================

class OpenCLContextManager:
    """
    Manages OpenCL context, command queue, and device.
    
    Provides device enumeration, context creation, and resource management.
    """
    
    def __init__(self):
        self.loader: Optional[OpenCLLibraryLoader] = None
        self.api: Optional[OpenCLAPI] = None
        self.platform: Optional[cl_platform_id] = None
        self.device: Optional[cl_device_id] = None
        self.context: Optional[cl_context] = None
        self.queue: Optional[cl_command_queue] = None
        self._initialized = False
        self.device_info: Dict[str, Any] = {}
    
    def initialize(self, prefer_gpu: bool = True) -> bool:
        """
        Initialize OpenCL context.
        
        Args:
            prefer_gpu: Prefer GPU over CPU if available.
        
        Returns:
            True if initialization succeeded.
        """
        try:
            # Load OpenCL library
            self.loader = OpenCLLibraryLoader()
            if not self.loader.is_loaded():
                return False
            
            self.api = OpenCLAPI(self.loader.lib)
            
            # Get platforms
            num_platforms = cl_uint()
            err = self.api.lib.clGetPlatformIDs(0, None, ctypes.byref(num_platforms))
            
            if err != CL_SUCCESS or num_platforms.value == 0:
                logger.warning("No OpenCL platforms found")
                return False
            
            platforms = (cl_platform_id * num_platforms.value)()
            err = self.api.lib.clGetPlatformIDs(num_platforms.value, platforms, None)
            
            if err != CL_SUCCESS:
                return False
            
            # Find device
            device_type = CL_DEVICE_TYPE_GPU if prefer_gpu else CL_DEVICE_TYPE_CPU
            
            for platform in platforms:
                num_devices = cl_uint()
                err = self.api.lib.clGetDeviceIDs(
                    platform, device_type, 0, None, ctypes.byref(num_devices)
                )
                
                if err == CL_SUCCESS and num_devices.value > 0:
                    devices = (cl_device_id * num_devices.value)()
                    err = self.api.lib.clGetDeviceIDs(
                        platform, device_type, num_devices.value, devices, None
                    )
                    
                    if err == CL_SUCCESS:
                        self.platform = platform
                        self.device = devices[0]
                        break
            
            if self.device is None:
                # Try any device type
                for platform in platforms:
                    num_devices = cl_uint()
                    err = self.api.lib.clGetDeviceIDs(
                        platform,
                        CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR,
                        0, None, ctypes.byref(num_devices)
                    )
                    
                    if err == CL_SUCCESS and num_devices.value > 0:
                        devices = (cl_device_id * num_devices.value)()
                        err = self.api.lib.clGetDeviceIDs(
                            platform,
                            CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR,
                            num_devices.value, devices, None
                        )
                        
                        if err == CL_SUCCESS:
                            self.platform = platform
                            self.device = devices[0]
                            break
            
            if self.device is None:
                logger.warning("No OpenCL devices found")
                return False
            
            # Create context
            err_code = cl_int()
            self.context = self.api.lib.clCreateContext(
                None, 1, ctypes.byref(self.device),
                None, None, ctypes.byref(err_code)
            )
            
            if err_code.value != CL_SUCCESS or self.context is None:
                return False
            
            # Create command queue
            err_code = cl_int()
            self.queue = self.api.lib.clCreateCommandQueue(
                self.context, self.device, 0, ctypes.byref(err_code)
            )
            
            if err_code.value != CL_SUCCESS or self.queue is None:
                return False
            
            # Get device info
            self._populate_device_info()
            
            self._initialized = True
            logger.info(f"OpenCL initialized: {self.device_info.get('name', 'Unknown')}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize OpenCL: {e}")
            return False
    
    def _populate_device_info(self):
        """Populate device information dictionary."""
        if not self.api or not self.device:
            return
        
        # Get device name
        name_buffer = (ctypes.c_char * 256)()
        err = self.api.lib.clGetDeviceInfo(
            self.device, 0x102B, 256, name_buffer, None  # CL_DEVICE_NAME
        )
        
        if err == CL_SUCCESS:
            self.device_info["name"] = name_buffer.value.decode("utf-8")
        
        # Get vendor
        vendor_buffer = (ctypes.c_char * 256)()
        err = self.api.lib.clGetDeviceInfo(
            self.device, 0x102C, 256, vendor_buffer, None  # CL_DEVICE_VENDOR
        )
        
        if err == CL_SUCCESS:
            self.device_info["vendor"] = vendor_buffer.value.decode("utf-8")
        
        # Get device type
        device_type = cl_bitfield()
        err = self.api.lib.clGetDeviceInfo(
            self.device, 0x1000, ctypes.sizeof(cl_bitfield), ctypes.byref(device_type), None
        )
        
        if err == CL_SUCCESS:
            if device_type.value & CL_DEVICE_TYPE_GPU:
                self.device_info["device_type"] = "GPU"
            elif device_type.value & CL_DEVICE_TYPE_CPU:
                self.device_info["device_type"] = "CPU"
            else:
                self.device_info["device_type"] = "Accelerator"
        
        # Get global memory size
        mem_size = cl_long()
        err = self.api.lib.clGetDeviceInfo(
            self.device, 0x101F, ctypes.sizeof(cl_long), ctypes.byref(mem_size), None
        )
        
        if err == CL_SUCCESS:
            self.device_info["memory_mb"] = mem_size.value // (1024 * 1024)
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get device information."""
        return self.device_info.copy()
    
    def is_available(self) -> bool:
        """Check if OpenCL is available."""
        return self._initialized
    
    def cleanup(self):
        """Release OpenCL resources."""
        try:
            if self.queue and self.api:
                self.api.lib.clReleaseCommandQueue(self.queue)
            if self.context and self.api:
                self.api.lib.clReleaseContext(self.context)
        except Exception:
            pass
        
        self._initialized = False
        self.queue = None
        self.context = None
        self.device = None
        self.platform = None


# ============================================================================
# OpenCL Memory Operations
# ============================================================================

class OpenCLMemoryManager:
    """
    Manages OpenCL memory operations.
    
    Provides buffer allocation, deallocation, and memory transfers.
    """
    
    def __init__(self, context: cl_context, queue: cl_command_queue, api: OpenCLAPI):
        self.context = context
        self.queue = queue
        self.api = api
        self._buffers: Dict[int, cl_mem] = {}
        self._next_id = 0
    
    def allocate(self, size_bytes: int, flags: int = CL_MEM_READ_WRITE) -> Optional[int]:
        """
        Allocate OpenCL buffer.
        
        Args:
            size_bytes: Size in bytes
            flags: Memory flags
        
        Returns:
            Buffer ID or None if allocation failed.
        """
        if not self.api or not self.context:
            return None
        
        err_code = cl_int()
        buffer = self.api.lib.clCreateBuffer(
            self.context, flags, size_bytes, None, ctypes.byref(err_code)
        )
        
        if err_code.value != CL_SUCCESS or buffer is None:
            return None
        
        buffer_id = self._next_id
        self._next_id += 1
        self._buffers[buffer_id] = buffer
        
        return buffer_id
    
    def free(self, buffer_id: int) -> bool:
        """
        Free OpenCL buffer.
        
        Args:
            buffer_id: Buffer ID to free.
        
        Returns:
            True if freed successfully.
        """
        if buffer_id not in self._buffers:
            return False
        
        buffer = self._buffers[buffer_id]
        
        if self.api and buffer:
            try:
                self.api.lib.clReleaseMemObject(buffer)
            except Exception:
                pass
        
        del self._buffers[buffer_id]
        return True
    
    def write(self, buffer_id: int, host_data: bytes) -> bool:
        """
        Write data from host to device buffer.
        
        Args:
            buffer_id: Buffer ID
            host_data: Host data as bytes
        
        Returns:
            True if write succeeded.
        """
        if buffer_id not in self._buffers or not self.queue:
            return False
        
        buffer = self._buffers[buffer_id]
        size = len(host_data)
        
        data_array = (ctypes.c_ubyte * size)(*host_data)
        
        err = self.api.lib.clEnqueueWriteBuffer(
            self.queue, buffer, 1, 0, size,
            ctypes.byref(data_array), 0, None, None
        )
        
        return err == CL_SUCCESS
    
    def read(self, buffer_id: int, size_bytes: int) -> Optional[bytes]:
        """
        Read data from device buffer to host.
        
        Args:
            buffer_id: Buffer ID
            size_bytes: Size to read in bytes
        
        Returns:
            Bytes data or None if read failed.
        """
        if buffer_id not in self._buffers or not self.queue:
            return None
        
        buffer = self._buffers[buffer_id]
        
        data_array = (ctypes.c_ubyte * size_bytes)()
        
        err = self.api.lib.clEnqueueReadBuffer(
            self.queue, buffer, 1, 0, size_bytes,
            ctypes.byref(data_array), 0, None, None
        )
        
        if err != CL_SUCCESS:
            return None
        
        return bytes(data_array)
    
    def get_buffer(self, buffer_id: int) -> Optional[cl_mem]:
        """Get raw buffer handle."""
        return self._buffers.get(buffer_id)
    
    def cleanup(self):
        """Free all buffers."""
        for buffer_id in list(self._buffers.keys()):
            self.free(buffer_id)


# ============================================================================
# OpenCL Kernel Manager
# ============================================================================

class OpenCLKernelManager:
    """
    Manages OpenCL kernel compilation and execution.
    """
    
    def __init__(self, context: cl_context, device: cl_device_id, queue: cl_command_queue, api: OpenCLAPI):
        self.context = context
        self.device = device
        self.queue = queue
        self.api = api
        self._programs: Dict[str, cl_program] = {}
        self._kernels: Dict[str, cl_kernel] = {}
    
    def compile_source(self, source: str, name: str = "default") -> bool:
        """
        Compile OpenCL source code.
        
        Args:
            source: OpenCL source code
            name: Program name
        
        Returns:
            True if compilation succeeded.
        """
        if not self.api or not self.context:
            return False
        
        source_bytes = source.encode("utf-8")
        source_ptr = ctypes.c_char_p(source_bytes)
        source_len = cl_size_t(len(source_bytes))
        
        err_code = cl_int()
        program = self.api.lib.clCreateProgramWithSource(
            self.context, 1, ctypes.byref(source_ptr),
            ctypes.byref(source_len), ctypes.byref(err_code)
        )
        
        if err_code.value != CL_SUCCESS or program is None:
            return False
        
        # Build program
        build_opts = b"-cl-fast-relaxed-math"
        err = self.api.lib.clBuildProgram(
            program, 1, ctypes.byref(self.device),
            build_opts, None, None
        )
        
        if err != CL_SUCCESS:
            # Get build log
            log_size = cl_size_t()
            self.api.lib.clGetProgramBuildInfo(
                program, self.device, 0x1183, 0, None, ctypes.byref(log_size)
            )
            
            if log_size.value > 0:
                log_buffer = (ctypes.c_char * log_size.value)()
                self.api.lib.clGetProgramBuildInfo(
                    program, self.device, 0x1183, log_size, ctypes.byref(log_buffer), None
                )
                logger.error(f"Build error: {log_buffer.value.decode('utf-8')}")
            
            self.api.lib.clReleaseProgram(program)
            return False
        
        self._programs[name] = program
        
        # Create kernels from program
        num_kernels = cl_uint()
        err = self.api.lib.clCreateKernelsInProgram(
            program, 0, None, ctypes.byref(num_kernels)
        )
        
        if err == CL_SUCCESS and num_kernels.value > 0:
            kernels = (cl_kernel * num_kernels.value)()
            self.api.lib.clCreateKernelsInProgram(
                program, num_kernels.value, kernels, None
            )
            
            # Get kernel names and store
            for kernel in kernels:
                name_size = cl_size_t()
                self.api.lib.clGetKernelInfo(
                    kernel, 0x1190, 0, None, ctypes.byref(name_size)
                )
                
                if name_size.value > 0:
                    name_buffer = (ctypes.c_char * name_size.value)()
                    self.api.lib.clGetKernelInfo(
                        kernel, 0x1190, name_size, ctypes.byref(name_buffer), None
                    )
                    kernel_name = name_buffer.value.decode("utf-8")
                    self._kernels[kernel_name] = kernel
        
        return True
    
    def get_kernel(self, name: str) -> Optional[cl_kernel]:
        """Get kernel by name."""
        return self._kernels.get(name)
    
    def set_kernel_arg(self, kernel: cl_kernel, arg_idx: int, arg_value: Any, is_ptr: bool = False):
        """Set kernel argument."""
        if is_ptr:
            self.api.lib.clSetKernelArg(
                kernel, arg_idx,
                ctypes.sizeof(ctypes.c_void_p),
                ctypes.byref(ctypes.c_void_p(arg_value))
            )
        elif isinstance(arg_value, int):
            self.api.lib.clSetKernelArg(
                kernel, arg_idx,
                ctypes.sizeof(cl_int),
                ctypes.byref(cl_int(arg_value))
            )
        elif isinstance(arg_value, float):
            self.api.lib.clSetKernelArg(
                kernel, arg_idx,
                ctypes.sizeof(ctypes.c_float),
                ctypes.byref(ctypes.c_float(arg_value))
            )
    
    def execute(self, kernel: cl_kernel, global_size: Tuple[int, ...], local_size: Optional[Tuple[int, ...]] = None) -> bool:
        """
        Execute kernel.
        
        Args:
            kernel: Kernel to execute
            global_size: Global work size
            local_size: Local work size (optional)
        
        Returns:
            True if execution succeeded.
        """
        if not self.queue:
            return False
        
        dims = len(global_size)
        gs = (cl_size_t * dims)(*global_size)
        ls = (cl_size_t * dims)(*local_size) if local_size else None
        
        err = self.api.lib.clEnqueueNDRangeKernel(
            self.queue, kernel, dims,
            None, ctypes.byref(gs), ctypes.byref(ls) if ls else None,
            0, None, None
        )
        
        if err != CL_SUCCESS:
            return False
        
        # Finish to ensure completion
        self.api.lib.clFinish(self.queue)
        
        return True
    
    def finish(self):
        """Wait for all commands to complete."""
        if self.queue and self.api:
            self.api.lib.clFinish(self.queue)
    
    def cleanup(self):
        """Release all kernels and programs."""
        for kernel in self._kernels.values():
            if kernel and self.api:
                try:
                    self.api.lib.clReleaseKernel(kernel)
                except Exception:
                    pass
        
        for program in self._programs.values():
            if program and self.api:
                try:
                    self.api.lib.clReleaseProgram(program)
                except Exception:
                    pass
        
        self._kernels.clear()
        self._programs.clear()
