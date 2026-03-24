"""
OpenCL CTypes Wrapper - Zero Dependency OpenCL Access

Provides OpenCL functionality via ctypes without pyopencl dependency.
Uses system OpenCL libraries (OpenCL.dll on Windows, libOpenCL.so on Linux).

This module defines:
- OpenCL C API bindings via ctypes
- Platform and device enumeration
- Context, command queue, and buffer management
- Kernel compilation and execution

Usage:
    from inference_pio.plugins.intel.opencl_ctypes import OpenCLWrapper
    
    cl = OpenCLWrapper()
    if cl.initialize():
        print(f"Found {cl.num_platforms} platform(s)")
        # Use cl.context, cl.queue, etc.
"""

import ctypes
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# OpenCL Error Codes
CL_SUCCESS = 0
CL_BUILD_PROGRAM_FAILURE = -11
CL_OUT_OF_RESOURCES = -5

# OpenCL Memory Flags
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_WRITE_ONLY = 1 << 1
CL_MEM_READ_ONLY = 1 << 2
CL_MEM_COPY_HOST_PTR = 1 << 3

# OpenCL Device Types
CL_DEVICE_TYPE_DEFAULT = 1 << 0
CL_DEVICE_TYPE_CPU = 1 << 1
CL_DEVICE_TYPE_GPU = 1 << 2
CL_DEVICE_TYPE_ACCELERATOR = 1 << 3
CL_DEVICE_TYPE_CUSTOM = 1 << 4

# OpenCL Command Queue Properties
CL_QUEUE_PROFILING_ENABLE = 1 << 0


class OpenCLWrapper:
    """
    OpenCL wrapper using ctypes (no pyopencl dependency).
    
    Provides basic OpenCL functionality for Intel GPU acceleration.
    """
    
    def __init__(self):
        self.lib = None
        self.platform = None
        self.device = None
        self.context = None
        self.queue = None
        self._initialized = False
        self._platforms = []
        self._devices = []
    
    def load_library(self) -> bool:
        """Load OpenCL library via ctypes.
        
        Returns:
            True if library loaded successfully, False otherwise
        """
        # Determine library name based on OS
        if os.name == 'nt':
            # Windows
            lib_names = ['OpenCL.dll']
        elif os.name == 'posix':
            # Linux/Mac
            lib_names = ['libOpenCL.so', 'libOpenCL.so.1', 'libOpenCL.dylib']
        else:
            logger.error(f"Unsupported OS: {os.name}")
            return False
        
        # Try to load library
        for lib_name in lib_names:
            try:
                self.lib = ctypes.CDLL(lib_name)
                logger.info(f"Loaded OpenCL library: {lib_name}")
                return True
            except (OSError, FileNotFoundError) as e:
                logger.debug(f"Failed to load {lib_name}: {e}")
                continue
        
        logger.warning("OpenCL library not found")
        return False
    
    def get_platforms(self) -> List[Any]:
        """Get list of OpenCL platforms.
        
        Returns:
            List of platform IDs (ctypes void pointers)
        """
        if not self.lib:
            return []
        
        try:
            # clGetPlatformIDs
            num_platforms = ctypes.c_uint(0)
            self.lib.clGetPlatformIDs(0, None, ctypes.byref(num_platforms))
            
            if num_platforms.value == 0:
                return []
            
            PlatformArray = ctypes.c_void_p * num_platforms.value
            platforms = PlatformArray()
            
            err = self.lib.clGetPlatformIDs(
                num_platforms,
                platforms,
                None
            )
            
            if err != CL_SUCCESS:
                logger.error(f"clGetPlatformIDs failed with error {err}")
                return []
            
            self._platforms = list(platforms)
            return self._platforms
            
        except Exception as e:
            logger.error(f"Failed to get platforms: {e}")
            return []
    
    def get_devices(self, platform: Any, device_type: int = CL_DEVICE_TYPE_GPU) -> List[Any]:
        """Get list of devices for a platform.
        
        Args:
            platform: Platform ID
            device_type: Type of devices to return (GPU, CPU, etc.)
            
        Returns:
            List of device IDs (ctypes void pointers)
        """
        if not self.lib or not platform:
            return []
        
        try:
            # clGetDeviceIDs
            num_devices = ctypes.c_uint(0)
            err = self.lib.clGetDeviceIDs(
                platform,
                device_type,
                0,
                None,
                ctypes.byref(num_devices)
            )
            
            if err != CL_SUCCESS or num_devices.value == 0:
                # Try fallback to any device type
                err = self.lib.clGetDeviceIDs(
                    platform,
                    CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR,
                    0,
                    None,
                    ctypes.byref(num_devices)
                )
                
                if err != CL_SUCCESS or num_devices.value == 0:
                    return []
            
            DeviceArray = ctypes.c_void_p * num_devices.value
            devices = DeviceArray()
            
            err = self.lib.clGetDeviceIDs(
                platform,
                CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_ACCELERATOR,
                num_devices,
                devices,
                None
            )
            
            if err != CL_SUCCESS:
                logger.error(f"clGetDeviceIDs failed with error {err}")
                return []
            
            return list(devices)
            
        except Exception as e:
            logger.error(f"Failed to get devices: {e}")
            return []
    
    def create_context(self, device: Any) -> Optional[Any]:
        """Create OpenCL context.
        
        Args:
            device: Device ID
            
        Returns:
            Context ID or None if failed
        """
        if not self.lib or not device:
            return None
        
        try:
            err = ctypes.c_int(0)
            context = self.lib.clCreateContext(
                None,  # properties
                1,
                ctypes.byref(device),
                None,  # pfn_notify
                None,  # userdata
                ctypes.byref(err)
            )
            
            if err.value != CL_SUCCESS:
                logger.error(f"clCreateContext failed with error {err.value}")
                return None
            
            return context
            
        except Exception as e:
            logger.error(f"Failed to create context: {e}")
            return None
    
    def create_command_queue(self, context: Any, device: Any) -> Optional[Any]:
        """Create command queue.
        
        Args:
            context: Context ID
            device: Device ID
            
        Returns:
            Command queue ID or None if failed
        """
        if not self.lib or not context or not device:
            return None
        
        try:
            err = ctypes.c_int(0)
            queue = self.lib.clCreateCommandQueue(
                context,
                device,
                0,  # properties
                ctypes.byref(err)
            )
            
            if err.value != CL_SUCCESS:
                logger.error(f"clCreateCommandQueue failed with error {err.value}")
                return None
            
            return queue
            
        except Exception as e:
            logger.error(f"Failed to create command queue: {e}")
            return None
    
    def create_buffer(self, context: Any, size: int, 
                     flags: int = CL_MEM_READ_WRITE) -> Optional[Any]:
        """Create buffer.
        
        Args:
            context: Context ID
            size: Size in bytes
            flags: Memory flags
            
        Returns:
            Buffer ID or None if failed
        """
        if not self.lib or not context:
            return None
        
        try:
            err = ctypes.c_int(0)
            buffer = self.lib.clCreateBuffer(
                context,
                flags,
                size,
                None,  # host_ptr
                ctypes.byref(err)
            )
            
            if err.value != CL_SUCCESS:
                logger.error(f"clCreateBuffer failed with error {err.value}")
                return None
            
            return buffer
            
        except Exception as e:
            logger.error(f"Failed to create buffer: {e}")
            return None
    
    def initialize(self) -> bool:
        """Initialize OpenCL.
        
        Returns:
            True if initialization succeeded, False otherwise
        """
        # Load library
        if not self.load_library():
            return False
        
        # Get platforms
        platforms = self.get_platforms()
        if not platforms:
            logger.warning("No OpenCL platforms found")
            return False
        
        logger.info(f"Found {len(platforms)} OpenCL platform(s)")
        
        # Find Intel platform or any GPU platform
        intel_platform = None
        selected_device = None
        
        for platform in platforms:
            devices = self.get_devices(platform, CL_DEVICE_TYPE_GPU)
            
            if devices:
                # Check if this is Intel platform
                # (would need clGetPlatformInfo for full check)
                if intel_platform is None:
                    intel_platform = platform
                
                selected_device = devices[0]
                break
        
        if not selected_device:
            logger.warning("No suitable OpenCL device found")
            return False
        
        self.platform = intel_platform or platforms[0]
        self.device = selected_device
        
        # Create context
        self.context = self.create_context(self.device)
        if not self.context:
            return False
        
        # Create command queue
        self.queue = self.create_command_queue(self.context, self.device)
        if not self.queue:
            return False
        
        self._initialized = True
        logger.info("OpenCL initialized successfully")
        return True
    
    @property
    def is_initialized(self) -> bool:
        """Check if OpenCL is initialized."""
        return self._initialized


# Global instance for convenience
_opencl_instance: Optional[OpenCLWrapper] = None


def get_opencl() -> OpenCLWrapper:
    """Get or create global OpenCL wrapper instance.
    
    Returns:
        OpenCLWrapper instance
    """
    global _opencl_instance
    if _opencl_instance is None:
        _opencl_instance = OpenCLWrapper()
    return _opencl_instance


def opencl_available() -> bool:
    """Check if OpenCL is available.
    
    Returns:
        True if OpenCL can be initialized, False otherwise
    """
    cl = get_opencl()
    return cl.initialize()
