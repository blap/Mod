#!/usr/bin/env python3
"""
OpenCL Diagnostic Script

This script checks the OpenCL installation and reports any issues.
It helps diagnose why OpenCL might not be working on your system.

Usage:
    python scripts/check_opencl.py

Requirements:
    - OpenCL runtime installed (from GPU drivers)
    - No Python dependencies required (uses ctypes only)
"""

import ctypes
import os
import platform
import sys
from typing import List, Tuple, Optional, Dict, Any

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


# ============================================================================
# OpenCL Constants
# ============================================================================

CL_SUCCESS = 0
CL_DEVICE_TYPE_GPU = 0x04  # CL_DEVICE_TYPE_GPU
CL_DEVICE_TYPE_CPU = 0x02  # CL_DEVICE_TYPE_CPU
CL_DEVICE_TYPE_ALL = 0xFFFFFFFF

# OpenCL API function types
clGetPlatformIDs_type = ctypes.CFUNCTYPE(
    ctypes.c_int,  # cl_int
    ctypes.c_uint,  # cl_uint num_entries
    ctypes.POINTER(ctypes.c_void_p),  # cl_platform_id* platforms
    ctypes.POINTER(ctypes.c_uint),  # cl_uint* num_platforms
)

clGetPlatformInfo_type = ctypes.CFUNCTYPE(
    ctypes.c_int,  # cl_int
    ctypes.c_void_p,  # cl_platform_id platform
    ctypes.c_uint,  # cl_uint param_name
    ctypes.c_size_t,  # size_t param_value_size
    ctypes.c_void_p,  # void* param_value
    ctypes.POINTER(ctypes.c_size_t),  # size_t* param_value_size_ret
)

clGetDeviceIDs_type = ctypes.CFUNCTYPE(
    ctypes.c_int,  # cl_int
    ctypes.c_void_p,  # cl_platform_id platform
    ctypes.c_uint,  # cl_bitfield device_type
    ctypes.c_uint,  # cl_uint num_entries
    ctypes.POINTER(ctypes.c_void_p),  # cl_device_id* devices
    ctypes.POINTER(ctypes.c_uint),  # cl_uint* num_devices
)

clGetDeviceInfo_type = ctypes.CFUNCTYPE(
    ctypes.c_int,  # cl_int
    ctypes.c_void_p,  # cl_device_id device
    ctypes.c_uint,  # cl_device_info param_name
    ctypes.c_size_t,  # size_t param_value_size
    ctypes.c_void_p,  # void* param_value
    ctypes.POINTER(ctypes.c_size_t),  # size_t* param_value_size_ret
)

clReleaseContext_type = ctypes.CFUNCTYPE(
    ctypes.c_int,  # cl_int
    ctypes.c_void_p,  # cl_context context
)

clReleaseCommandQueue_type = ctypes.CFUNCTYPE(
    ctypes.c_int,  # cl_int
    ctypes.c_void_p,  # cl_command_queue command_queue
)

clReleaseMemObject_type = ctypes.CFUNCTYPE(
    ctypes.c_int,  # cl_int
    ctypes.c_void_p,  # cl_mem memobj
)

clReleaseProgram_type = ctypes.CFUNCTYPE(
    ctypes.c_int,  # cl_int
    ctypes.c_void_p,  # cl_program program
)

clReleaseKernel_type = ctypes.CFUNCTYPE(
    ctypes.c_int,  # cl_int
    ctypes.c_void_p,  # cl_kernel kernel
)


# ============================================================================
# OpenCL Loader
# ============================================================================

class OpenCLDiagnostic:
    """Diagnostic tool for OpenCL installation."""
    
    def __init__(self):
        self.lib = None
        self.lib_path = None
        self.error_message = None
        self.platforms: List[ctypes.c_void_p] = []
        self.devices: List[Dict[str, Any]] = []
        
    def find_opencl_library(self) -> Optional[str]:
        """Find OpenCL runtime library."""
        system = platform.system()
        
        # Common OpenCL library paths
        if system == 'Windows':
            search_paths = [
                # NVIDIA CUDA
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\OpenCL.dll',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\OpenCL.dll',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.7\bin\OpenCL.dll',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\OpenCL.dll',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin\OpenCL.dll',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\OpenCL.dll',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin\OpenCL.dll',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin\OpenCL.dll',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin\OpenCL.dll',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\OpenCL.dll',
                r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\OpenCL.dll',
                # AMD ROCm
                r'C:\Program Files\AMD\ROCm\6.0\bin\OpenCL.dll',
                r'C:\Program Files\AMD\ROCm\5.7\bin\OpenCL.dll',
                r'C:\Program Files\AMD\ROCm\5.6\bin\OpenCL.dll',
                # Intel
                r'C:\Program Files\Intel\oneAPI\Compiler\latest\bin\OpenCL.dll',
                # System
                r'C:\Windows\System32\OpenCL.dll',
            ]
        elif system == 'Linux':
            search_paths = [
                '/usr/lib/x86_64-linux-gnu/libOpenCL.so',
                '/usr/lib64/libOpenCL.so',
                '/usr/lib/libOpenCL.so',
                '/usr/local/cuda/lib64/libOpenCL.so',
                '/usr/local/cuda-12.9/lib64/libOpenCL.so',
                '/usr/local/cuda-12.8/lib64/libOpenCL.so',
                '/opt/rocm/lib/libOpenCL.so',
                '/opt/rocm-6.0.0/lib/libOpenCL.so',
            ]
        elif system == 'Darwin':
            search_paths = [
                '/System/Library/Frameworks/OpenCL.framework/OpenCL',
                '/Library/Frameworks/OpenCL.framework/OpenCL',
            ]
        else:
            return None
        
        # Search for library
        for path in search_paths:
            if os.path.exists(path):
                return path
        
        # Try system PATH
        lib_name = 'OpenCL.dll' if system == 'Windows' else 'libOpenCL.so'
        try:
            ctypes.CDLL(lib_name)
            return lib_name
        except OSError:
            pass
        
        return None
    
    def load_opencl(self) -> bool:
        """Load OpenCL library."""
        lib_path = self.find_opencl_library()
        
        if lib_path is None:
            self.error_message = "OpenCL runtime library not found"
            return False
        
        try:
            self.lib = ctypes.CDLL(lib_path)
            self.lib_path = lib_path
            return True
        except OSError as e:
            self.error_message = f"Failed to load OpenCL library: {e}"
            return False
    
    def get_platforms(self) -> bool:
        """Get OpenCL platforms."""
        if self.lib is None:
            return False
        
        try:
            # clGetPlatformIDs
            func = self.lib.clGetPlatformIDs
            func.argtypes = [
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint),
            ]
            func.restype = ctypes.c_int
            
            num_platforms = ctypes.c_uint(0)
            err = func(0, None, ctypes.byref(num_platforms))
            
            if err != CL_SUCCESS or num_platforms.value == 0:
                self.error_message = "No OpenCL platforms found"
                return False
            
            platforms = (ctypes.c_void_p * num_platforms.value)()
            err = func(num_platforms.value, platforms, ctypes.byref(num_platforms))
            
            if err != CL_SUCCESS:
                self.error_message = f"clGetPlatformIDs failed with error {err}"
                return False
            
            self.platforms = list(platforms)
            return True
            
        except Exception as e:
            self.error_message = f"Error getting platforms: {e}"
            return False
    
    def get_device_info(self, device_id) -> Dict[str, Any]:
        """Get device information."""
        info = {}

        if self.lib is None:
            return info

        try:
            # clGetDeviceInfo for CL_DEVICE_NAME (0x102B)
            func = self.lib.clGetDeviceInfo
            func.argtypes = [
                ctypes.c_ulonglong,  # cl_device_id
                ctypes.c_uint,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            func.restype = ctypes.c_int

            # Get name
            name_buffer = ctypes.create_string_buffer(256)
            err = func(
                device_id,
                0x102B,  # CL_DEVICE_NAME
                256,
                name_buffer,
                None
            )

            if err == CL_SUCCESS:
                info['name'] = name_buffer.value.decode('utf-8')

            # Get device type
            device_type = ctypes.c_ulonglong(0)
            err = func(
                device_id,
                0x1000,  # CL_DEVICE_TYPE
                ctypes.sizeof(ctypes.c_ulonglong),
                ctypes.byref(device_type),
                None
            )

            if err == CL_SUCCESS:
                type_val = device_type.value
                if type_val & CL_DEVICE_TYPE_GPU:
                    info['type'] = 'GPU'
                elif type_val & CL_DEVICE_TYPE_CPU:
                    info['type'] = 'CPU'
                else:
                    info['type'] = 'Other'

            # Get max compute units
            max_units = ctypes.c_uint(0)
            err = func(
                device_id,
                0x1003,  # CL_DEVICE_MAX_COMPUTE_UNITS
                ctypes.sizeof(ctypes.c_uint),
                ctypes.byref(max_units),
                None
            )

            if err == CL_SUCCESS:
                info['max_compute_units'] = max_units.value

            # Get max clock frequency
            max_freq = ctypes.c_uint(0)
            err = func(
                device_id,
                0x102C,  # CL_DEVICE_MAX_CLOCK_FREQUENCY
                ctypes.sizeof(ctypes.c_uint),
                ctypes.byref(max_freq),
                None
            )

            if err == CL_SUCCESS:
                info['max_clock_frequency_mhz'] = max_freq.value

            # Get global memory size
            global_mem = ctypes.c_ulonglong(0)
            err = func(
                device_id,
                0x101F,  # CL_DEVICE_GLOBAL_MEM_SIZE
                ctypes.sizeof(ctypes.c_ulonglong),
                ctypes.byref(global_mem),
                None
            )

            if err == CL_SUCCESS:
                info['global_memory_mb'] = global_mem.value // (1024 * 1024)

        except Exception as e:
            info['error'] = str(e)

        return info
    
    def get_devices(self) -> bool:
        """Get devices for all platforms."""
        if not self.platforms:
            return False

        try:
            # clGetDeviceIDs
            func = self.lib.clGetDeviceIDs
            func.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_ulonglong),
                ctypes.POINTER(ctypes.c_uint),
            ]
            func.restype = ctypes.c_int

            for platform in self.platforms:
                # Get GPU devices
                num_devices = ctypes.c_uint(0)
                err = func(
                    platform,
                    CL_DEVICE_TYPE_GPU,
                    0,
                    None,
                    ctypes.byref(num_devices)
                )

                if err == CL_SUCCESS and num_devices.value > 0:
                    devices = (ctypes.c_ulonglong * num_devices.value)()
                    err = func(
                        platform,
                        CL_DEVICE_TYPE_GPU,
                        num_devices.value,
                        devices,
                        ctypes.byref(num_devices)
                    )

                    if err == CL_SUCCESS:
                        for device in devices:
                            device_info = self.get_device_info(device)
                            device_info['device_id'] = device
                            self.devices.append(device_info)

                # Also check for CPU devices
                num_devices = ctypes.c_uint(0)
                err = func(
                    platform,
                    CL_DEVICE_TYPE_CPU,
                    0,
                    None,
                    ctypes.byref(num_devices)
                )

                if err == CL_SUCCESS and num_devices.value > 0:
                    devices = (ctypes.c_ulonglong * num_devices.value)()
                    err = func(
                        platform,
                        CL_DEVICE_TYPE_CPU,
                        num_devices.value,
                        devices,
                        ctypes.byref(num_devices)
                    )

                    if err == CL_SUCCESS:
                        for device in devices:
                            device_info = self.get_device_info(device)
                            device_info['device_id'] = device
                            self.devices.append(device_info)

            return True

        except Exception as e:
            self.error_message = f"Error getting devices: {e}"
            return False
    
    def run_diagnostics(self) -> Dict[str, Any]:
        """Run full diagnostics."""
        result = {
            'success': False,
            'platform': platform.system(),
            'platform_release': platform.release(),
            'platform_version': platform.version(),
            'architecture': platform.machine(),
            'python_version': sys.version,
            'opencl_available': False,
            'opencl_library': None,
            'error': None,
            'platforms_count': 0,
            'devices': [],
            'recommendations': []
        }
        
        # Try to load OpenCL
        if self.load_opencl():
            result['opencl_available'] = True
            result['opencl_library'] = self.lib_path
        else:
            result['error'] = self.error_message
            result['recommendations'] = self._get_recommendations()
            return result
        
        # Get platforms
        if self.get_platforms():
            result['platforms_count'] = len(self.platforms)
        else:
            result['error'] = self.error_message
            result['recommendations'] = self._get_recommendations()
            return result
        
        # Get devices
        if self.get_devices():
            result['devices'] = self.devices
        else:
            result['warning'] = self.error_message
        
        result['success'] = True
        result['recommendations'] = self._get_recommendations()
        
        return result
    
    def _get_recommendations(self) -> List[str]:
        """Get recommendations based on diagnostic results."""
        recommendations = []
        
        if self.lib is None:
            recommendations.append(
                "OpenCL runtime not found. Please install GPU drivers:\n"
                "  - NVIDIA: https://www.nvidia.com/Download/index.aspx\n"
                "  - AMD: https://www.amd.com/en/support\n"
                "  - Intel: https://www.intel.com/content/www/us/en/download-center/home.html"
            )
        
        if not self.platforms:
            recommendations.append(
                "No OpenCL platforms found. This may indicate:\n"
                "  - OpenCL runtime is not properly installed\n"
                "  - GPU drivers need to be updated\n"
                "  - System restart required after driver installation"
            )
        
        if not self.devices:
            recommendations.append(
                "No OpenCL devices found. Check if:\n"
                "  - Your GPU supports OpenCL\n"
                "  - OpenCL is enabled in BIOS/UEFI\n"
                "  - GPU is properly connected and detected"
            )
        
        return recommendations


def print_report(report: Dict[str, Any]):
    """Print diagnostic report."""
    print("=" * 80)
    print("OpenCL Diagnostic Report")
    print("=" * 80)
    print()
    
    print(f"Platform: {report['platform']} {report['platform_release']}")
    print(f"Architecture: {report['architecture']}")
    print(f"Python: {report['python_version'].split()[0]}")
    print()

    if report['success']:
        print("[OK] OpenCL Status: AVAILABLE")
        print(f"  Library: {report['opencl_library']}")
        print(f"  Platforms: {report['platforms_count']}")
        print()

        if report['devices']:
            print("OpenCL Devices:")
            for i, device in enumerate(report['devices'], 1):
                print(f"  [{i}] {device.get('name', 'Unknown')}")
                print(f"      Type: {device.get('type', 'Unknown')}")
                print(f"      Compute Units: {device.get('max_compute_units', 'N/A')}")
                print(f"      Clock: {device.get('max_clock_frequency_mhz', 'N/A')} MHz")
                print(f"      Memory: {device.get('global_memory_mb', 'N/A')} MB")
                print()
        else:
            print("[WARN] No OpenCL devices found")
            print()

        if report.get('warning'):
            print(f"Warning: {report['warning']}")
            print()
    else:
        print("[FAIL] OpenCL Status: NOT AVAILABLE")
        print(f"Error: {report['error']}")
        print()

    if report.get('recommendations'):
        print("Recommendations:")
        for rec in report['recommendations']:
            print(f"  - {rec}")
            print()

    print("=" * 80)


def main():
    """Main entry point."""
    print("Running OpenCL diagnostics...\n")
    
    diagnostic = OpenCLDiagnostic()
    report = diagnostic.run_diagnostics()
    
    print_report(report)
    
    # Return exit code
    sys.exit(0 if report['success'] else 1)


if __name__ == '__main__':
    main()
