"""
=============================================================================
OPENCL WRAPPERS - WRAPPERS PYTHON PARA API OPENCL VIA CTYPES
=============================================================================

Wrappers Python para a API OpenCL 1.2/2.x usando ctypes.
Chama funções nativas diretamente da DLL/.so do sistema.

100% código próprio - ZERO dependências externas.

Autor: Custom Implementation
=============================================================================
"""

import ctypes
import logging
from typing import Any, List, Optional

from .cl_constants import (
    CL_DEVICE_ADDRESS_BITS,
    CL_DEVICE_AVAILABLE,
    CL_DEVICE_COMPILER_AVAILABLE,
    CL_DEVICE_EXTENSIONS,
    CL_DEVICE_GLOBAL_MEM_SIZE,
    CL_DEVICE_LOCAL_MEM_SIZE,
    CL_DEVICE_MAX_CLOCK_FREQUENCY,
    CL_DEVICE_MAX_COMPUTE_UNITS,
    CL_DEVICE_MAX_WORK_GROUP_SIZE,
    CL_DEVICE_MAX_WORK_ITEM_SIZES,
    CL_DEVICE_NAME,
    CL_DEVICE_TYPE,
    CL_DEVICE_TYPE_ALL,
    CL_DEVICE_VENDOR,
    CL_DEVICE_VERSION,
    CL_DRIVER_VERSION,
    CL_FALSE,
    CL_PLATFORM_EXTENSIONS,
    CL_PLATFORM_NAME,
    CL_PLATFORM_VENDOR,
    CL_PLATFORM_VERSION,
    CL_SUCCESS,
    CL_TRUE,
)
from .cl_loader import get_opencl_library, load_opencl
from .cl_structs import (
    cl_bool,
    cl_command_queue,
    cl_command_queue_properties,
    cl_context,
    cl_context_properties,
    cl_device_id,
    cl_device_type,
    cl_event,
    cl_int,
    cl_kernel,
    cl_mem,
    cl_mem_flags,
    cl_platform_id,
    cl_program,
    cl_sampler,
    cl_uint,
    cl_ulong,
)

logger = logging.getLogger(__name__)


# =============================================================================
# OPENCL API - WRAPPERS CTYPES
# =============================================================================


class OpenCLAPI:
    """
    Wrappers Python para API OpenCL via ctypes.

    Fornece interface Python para todas as funções OpenCL necessárias.
    Configures automaticamente as assinaturas das funções.

    Usage:
        api = OpenCLAPI()
        if api.is_available:
            platforms = api.get_platform_ids()
    """

    def __init__(self):
        self.lib = None
        self._is_available = False
        self._initialize()

    def _initialize(self):
        """Initializesr API carregando biblioteca OpenCL."""
        if not load_opencl():
            logger.warning("OpenCL runtime not available")
            return

        self.lib = get_opencl_library()
        if self.lib is None:
            return

        self._setup_signatures()
        self._is_available = True
        logger.info("OpenCL API initialized")

    def _setup_signatures(self):
        """Configuresr assinaturas ctypes para funções OpenCL."""
        if self.lib is None:
            return

        # =====================================================================
        # PLATFORM APIs
        # =====================================================================

        # clGetPlatformIDs
        self.lib.clGetPlatformIDs.argtypes = [
            cl_uint,
            ctypes.POINTER(cl_platform_id),
            ctypes.POINTER(cl_uint),
        ]
        self.lib.clGetPlatformIDs.restype = cl_int

        # clGetPlatformInfo
        self.lib.clGetPlatformInfo.argtypes = [
            cl_platform_id,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetPlatformInfo.restype = cl_int

        # =====================================================================
        # DEVICE APIs
        # =====================================================================

        # clGetDeviceIDs
        self.lib.clGetDeviceIDs.argtypes = [
            cl_platform_id,
            cl_device_type,
            cl_uint,
            ctypes.POINTER(cl_device_id),
            ctypes.POINTER(cl_uint),
        ]
        self.lib.clGetDeviceIDs.restype = cl_int

        # clGetDeviceInfo
        self.lib.clGetDeviceInfo.argtypes = [
            cl_device_id,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetDeviceInfo.restype = cl_int

        # =====================================================================
        # CONTEXT APIs
        # =====================================================================

        # clCreateContext
        self.lib.clCreateContext.argtypes = [
            ctypes.POINTER(cl_context_properties),
            cl_uint,
            ctypes.POINTER(cl_device_id),
            ctypes.c_void_p,  # pfn_notify
            ctypes.c_void_p,  # user_data
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateContext.restype = cl_context

        # clCreateContextFromType
        self.lib.clCreateContextFromType.argtypes = [
            ctypes.POINTER(cl_context_properties),
            cl_device_type,
            ctypes.c_void_p,  # pfn_notify
            ctypes.c_void_p,  # user_data
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateContextFromType.restype = cl_context

        # clRetainContext
        self.lib.clRetainContext.argtypes = [cl_context]
        self.lib.clRetainContext.restype = cl_int

        # clReleaseContext
        self.lib.clReleaseContext.argtypes = [cl_context]
        self.lib.clReleaseContext.restype = cl_int

        # clGetContextInfo
        self.lib.clGetContextInfo.argtypes = [
            cl_context,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetContextInfo.restype = cl_int

        # =====================================================================
        # COMMAND QUEUE APIs
        # =====================================================================

        # clCreateCommandQueue
        self.lib.clCreateCommandQueue.argtypes = [
            cl_context,
            cl_device_id,
            cl_command_queue_properties,
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateCommandQueue.restype = cl_command_queue

        # clRetainCommandQueue
        self.lib.clRetainCommandQueue.argtypes = [cl_command_queue]
        self.lib.clRetainCommandQueue.restype = cl_int

        # clReleaseCommandQueue
        self.lib.clReleaseCommandQueue.argtypes = [cl_command_queue]
        self.lib.clReleaseCommandQueue.restype = cl_int

        # clGetCommandQueueInfo
        self.lib.clGetCommandQueueInfo.argtypes = [
            cl_command_queue,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetCommandQueueInfo.restype = cl_int

        # =====================================================================
        # MEMORY OBJECT APIs
        # =====================================================================

        # clCreateBuffer
        self.lib.clCreateBuffer.argtypes = [
            cl_context,
            cl_mem_flags,
            ctypes.c_size_t,
            ctypes.c_void_p,  # host_ptr
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateBuffer.restype = cl_mem

        # clRetainMemObject
        self.lib.clRetainMemObject.argtypes = [cl_mem]
        self.lib.clRetainMemObject.restype = cl_int

        # clReleaseMemObject
        self.lib.clReleaseMemObject.argtypes = [cl_mem]
        self.lib.clReleaseMemObject.restype = cl_int

        # clGetMemObjectInfo
        self.lib.clGetMemObjectInfo.argtypes = [
            cl_mem,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetMemObjectInfo.restype = cl_int

        # =====================================================================
        # PROGRAM APIs
        # =====================================================================

        # clCreateProgramWithSource
        self.lib.clCreateProgramWithSource.argtypes = [
            cl_context,
            cl_uint,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateProgramWithSource.restype = cl_program

        # clCreateProgramWithBinary
        self.lib.clCreateProgramWithBinary.argtypes = [
            cl_context,
            cl_uint,
            ctypes.POINTER(cl_device_id),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),
            ctypes.POINTER(cl_int),
            ctypes.POINTER(cl_int),
        ]
        self.lib.clCreateProgramWithBinary.restype = cl_program

        # clRetainProgram
        self.lib.clRetainProgram.argtypes = [cl_program]
        self.lib.clRetainProgram.restype = cl_int

        # clReleaseProgram
        self.lib.clReleaseProgram.argtypes = [cl_program]
        self.lib.clReleaseProgram.restype = cl_int

        # clBuildProgram
        self.lib.clBuildProgram.argtypes = [
            cl_program,
            cl_uint,
            ctypes.POINTER(cl_device_id),
            ctypes.c_char_p,  # options
            ctypes.c_void_p,  # pfn_notify
            ctypes.c_void_p,  # user_data
        ]
        self.lib.clBuildProgram.restype = cl_int

        # clGetProgramInfo
        self.lib.clGetProgramInfo.argtypes = [
            cl_program,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetProgramInfo.restype = cl_int

        # clGetProgramBuildInfo
        self.lib.clGetProgramBuildInfo.argtypes = [
            cl_program,
            cl_device_id,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetProgramBuildInfo.restype = cl_int

        # =====================================================================
        # KERNEL APIs
        # =====================================================================

        # clCreateKernel
        self.lib.clCreateKernel.argtypes = [cl_program, ctypes.c_char_p, ctypes.POINTER(cl_int)]
        self.lib.clCreateKernel.restype = cl_kernel

        # clCreateKernelsInProgram
        self.lib.clCreateKernelsInProgram.argtypes = [
            cl_program,
            cl_uint,
            ctypes.POINTER(cl_kernel),
            ctypes.POINTER(cl_uint),
        ]
        self.lib.clCreateKernelsInProgram.restype = cl_int

        # clRetainKernel
        self.lib.clRetainKernel.argtypes = [cl_kernel]
        self.lib.clRetainKernel.restype = cl_int

        # clReleaseKernel
        self.lib.clReleaseKernel.argtypes = [cl_kernel]
        self.lib.clReleaseKernel.restype = cl_int

        # clSetKernelArg
        self.lib.clSetKernelArg.argtypes = [cl_kernel, cl_uint, ctypes.c_size_t, ctypes.c_void_p]
        self.lib.clSetKernelArg.restype = cl_int

        # clGetKernelInfo
        self.lib.clGetKernelInfo.argtypes = [
            cl_kernel,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetKernelInfo.restype = cl_int

        # clGetKernelWorkGroupInfo
        self.lib.clGetKernelWorkGroupInfo.argtypes = [
            cl_kernel,
            cl_device_id,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetKernelWorkGroupInfo.restype = cl_int

        # =====================================================================
        # EVENT APIs
        # =====================================================================

        # clWaitForEvents
        self.lib.clWaitForEvents.argtypes = [cl_uint, ctypes.POINTER(cl_event)]
        self.lib.clWaitForEvents.restype = cl_int

        # clGetEventInfo
        self.lib.clGetEventInfo.argtypes = [
            cl_event,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetEventInfo.restype = cl_int

        # clRetainEvent
        self.lib.clRetainEvent.argtypes = [cl_event]
        self.lib.clRetainEvent.restype = cl_int

        # clReleaseEvent
        self.lib.clReleaseEvent.argtypes = [cl_event]
        self.lib.clReleaseEvent.restype = cl_int

        # clGetEventProfilingInfo
        self.lib.clGetEventProfilingInfo.argtypes = [
            cl_event,
            cl_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.clGetEventProfilingInfo.restype = cl_int

        # =====================================================================
        # COMMAND ENQUEUE APIs
        # =====================================================================

        # clEnqueueReadBuffer
        self.lib.clEnqueueReadBuffer.argtypes = [
            cl_command_queue,
            cl_mem,
            cl_bool,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            cl_uint,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueReadBuffer.restype = cl_int

        # clEnqueueWriteBuffer
        self.lib.clEnqueueWriteBuffer.argtypes = [
            cl_command_queue,
            cl_mem,
            cl_bool,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            cl_uint,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueWriteBuffer.restype = cl_int

        # clEnqueueFillBuffer
        self.lib.clEnqueueFillBuffer.argtypes = [
            cl_command_queue,
            cl_mem,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            cl_uint,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueFillBuffer.restype = cl_int

        # clEnqueueCopyBuffer
        self.lib.clEnqueueCopyBuffer.argtypes = [
            cl_command_queue,
            cl_mem,
            cl_mem,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            cl_uint,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueCopyBuffer.restype = cl_int

        # clEnqueueNDRangeKernel
        self.lib.clEnqueueNDRangeKernel.argtypes = [
            cl_command_queue,
            cl_kernel,
            cl_uint,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            cl_uint,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueNDRangeKernel.restype = cl_int

        # clEnqueueTask
        self.lib.clEnqueueTask.argtypes = [
            cl_command_queue,
            cl_kernel,
            cl_uint,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueTask.restype = cl_int

        # clEnqueueBarrierWithWaitList
        self.lib.clEnqueueBarrierWithWaitList.argtypes = [
            cl_command_queue,
            ctypes.POINTER(cl_event),
            ctypes.POINTER(cl_event),
        ]
        self.lib.clEnqueueBarrierWithWaitList.restype = cl_int

        # clFlush
        self.lib.clFlush.argtypes = [cl_command_queue]
        self.lib.clFlush.restype = cl_int

        # clFinish
        self.lib.clFinish.argtypes = [cl_command_queue]
        self.lib.clFinish.restype = cl_int

    @property
    def is_available(self) -> bool:
        """Checksr se API OpenCL está disponível."""
        return self._is_available

    # =====================================================================
    # PLATFORM METHODS
    # =====================================================================

    def get_platform_ids(self) -> List[cl_platform_id]:
        """
        Obter lista de plataformas OpenCL disponíveis.

        Returns:
            Lista de platform IDs
        """
        if not self.is_available:
            return []

        num_platforms = cl_uint(0)
        err = self.lib.clGetPlatformIDs(0, None, ctypes.byref(num_platforms))

        if err != CL_SUCCESS:
            logger.errorr(f"clGetPlatformIDs failed: {err}")
            return []

        if num_platforms.value == 0:
            return []

        platforms = (cl_platform_id * num_platforms.value)()
        err = self.lib.clGetPlatformIDs(num_platforms.value, platforms, None)

        if err != CL_SUCCESS:
            logger.errorr(f"clGetPlatformIDs failed: {err}")
            return []

        return list(platforms)

    def get_platform_info(self, platform: cl_platform_id, param_name: cl_uint) -> Any:
        """
        Obter informações de uma plataforma.

        Args:
            platform: Platform ID
            param_name: Nome do parameter (ex: CL_PLATFORM_NAME)

        Returns:
            Valor do parameter ou None
        """
        if not self.is_available:
            return None

        # Primeiro, obter tamanho required
        param_size = ctypes.c_size_t(0)
        err = self.lib.clGetPlatformInfo(platform, param_name, 0, None, ctypes.byref(param_size))

        if err != CL_SUCCESS or param_size.value == 0:
            return None

        # Allocatesr buffer e obter valor
        if param_name in [
            CL_PLATFORM_NAME,
            CL_PLATFORM_VENDOR,
            CL_PLATFORM_VERSION,
            CL_PLATFORM_EXTENSIONS,
        ]:
            # String
            buffer = ctypes.create_string_buffer(param_size.value)
            err = self.lib.clGetPlatformInfo(platform, param_name, param_size.value, buffer, None)
            return buffer.value.decode("utf-8") if err == CL_SUCCESS else None
        else:
            # Outros tipos
            buffer = (ctypes.c_ubyte * param_size.value)()
            err = self.lib.clGetPlatformInfo(platform, param_name, param_size.value, buffer, None)
            return buffer if err == CL_SUCCESS else None

    # =====================================================================
    # DEVICE METHODS
    # =====================================================================

    def get_device_ids(
        self, platform: cl_platform_id, device_type: cl_device_type = CL_DEVICE_TYPE_ALL
    ) -> List[cl_device_id]:
        """
        Obter lista de dispositivos de uma plataforma.

        Args:
            platform: Platform ID
            device_type: Tipo de dispositivo (GPU, CPU, ALL)

        Returns:
            Lista de device IDs
        """
        if not self.is_available:
            return []

        num_devices = cl_uint(0)
        err = self.lib.clGetDeviceIDs(platform, device_type, 0, None, ctypes.byref(num_devices))

        if err != CL_SUCCESS or num_devices.value == 0:
            return []

        devices = (cl_device_id * num_devices.value)()
        err = self.lib.clGetDeviceIDs(platform, device_type, num_devices.value, devices, None)

        if err != CL_SUCCESS:
            logger.errorr(f"clGetDeviceIDs failed: {err}")
            return []

        return list(devices)

    def get_device_info(self, device: cl_device_id, param_name: cl_uint) -> Any:
        """
        Obter informações de um dispositivo.

        Args:
            device: Device ID
            param_name: Nome do parameter

        Returns:
            Valor do parameter ou None
        """
        if not self.is_available:
            return None

        # Primeiro, obter tamanho required
        param_size = ctypes.c_size_t(0)
        err = self.lib.clGetDeviceInfo(device, param_name, 0, None, ctypes.byref(param_size))

        if err != CL_SUCCESS or param_size.value == 0:
            return None

        # Allocatesr buffer e obter valor
        if param_name in [
            CL_DEVICE_NAME,
            CL_DEVICE_VENDOR,
            CL_DEVICE_VERSION,
            CL_DRIVER_VERSION,
            CL_DEVICE_EXTENSIONS,
        ]:
            # String
            buffer = ctypes.create_string_buffer(param_size.value)
            err = self.lib.clGetDeviceInfo(device, param_name, param_size.value, buffer, None)
            return buffer.value.decode("utf-8") if err == CL_SUCCESS else None

        elif param_name == CL_DEVICE_TYPE:
            buffer = (cl_device_type * 1)()
            err = self.lib.clGetDeviceInfo(
                device, param_name, ctypes.sizeof(cl_device_type), buffer, None
            )
            return buffer[0] if err == CL_SUCCESS else None

        elif param_name in [
            CL_DEVICE_MAX_COMPUTE_UNITS,
            CL_DEVICE_MAX_WORK_GROUP_SIZE,
            CL_DEVICE_ADDRESS_BITS,
            CL_DEVICE_MAX_CLOCK_FREQUENCY,
        ]:
            buffer = (cl_uint * 1)()
            err = self.lib.clGetDeviceInfo(device, param_name, ctypes.sizeof(cl_uint), buffer, None)
            return buffer[0] if err == CL_SUCCESS else None

        elif param_name in [CL_DEVICE_GLOBAL_MEM_SIZE, CL_DEVICE_LOCAL_MEM_SIZE]:
            buffer = (cl_ulong * 1)()
            err = self.lib.clGetDeviceInfo(
                device, param_name, ctypes.sizeof(cl_ulong), buffer, None
            )
            return buffer[0] if err == CL_SUCCESS else None

        elif param_name == CL_DEVICE_MAX_WORK_ITEM_SIZES:
            buffer = (ctypes.c_size_t * 3)()
            err = self.lib.clGetDeviceInfo(
                device, param_name, 3 * ctypes.sizeof(ctypes.c_size_t), buffer, None
            )
            return tuple(buffer) if err == CL_SUCCESS else None

        elif param_name == CL_DEVICE_AVAILABLE:
            buffer = (cl_bool * 1)()
            err = self.lib.clGetDeviceInfo(device, param_name, ctypes.sizeof(cl_bool), buffer, None)
            return bool(buffer[0]) if err == CL_SUCCESS else None

        elif param_name == CL_DEVICE_COMPILER_AVAILABLE:
            buffer = (cl_bool * 1)()
            err = self.lib.clGetDeviceInfo(device, param_name, ctypes.sizeof(cl_bool), buffer, None)
            return bool(buffer[0]) if err == CL_SUCCESS else None

        else:
            # Generic fallback
            buffer = (ctypes.c_ubyte * param_size.value)()
            err = self.lib.clGetDeviceInfo(device, param_name, param_size.value, buffer, None)
            return buffer if err == CL_SUCCESS else None

    # =====================================================================
    # CONTEXT METHODS
    # =====================================================================

    def create_context(
        self, devices: List[cl_device_id], properties: Optional[List[int]] = None
    ) -> Optional[cl_context]:
        """
        Createsr contexto OpenCL.

        Args:
            devices: Lista de device IDs
            properties: Propriedades do contexto (optional)

        Returns:
            Context ID ou None em caso de error
        """
        if not self.is_available:
            return None

        if not devices:
            logger.errorr("No devices provided for context creation")
            return None

        num_devices = len(devices)
        device_array = (cl_device_id * num_devices)(*devices)

        err = cl_int(0)

        if properties:
            # Addsr terminator 0
            props = (cl_context_properties * (len(properties) + 1))(*properties, 0)
            context = self.lib.clCreateContext(
                props, num_devices, device_array, None, None, ctypes.byref(err)
            )
        else:
            context = self.lib.clCreateContext(
                None, num_devices, device_array, None, None, ctypes.byref(err)
            )

        if err.value != CL_SUCCESS:
            logger.errorr(f"clCreateContext failed: {err.value}")
            return None

        return context

    def create_context_from_type(
        self, device_type: cl_device_type, properties: Optional[List[int]] = None
    ) -> Optional[cl_context]:
        """
        Createsr contexto a partir de tipo de dispositivo.

        Args:
            device_type: Tipo de dispositivo (GPU, CPU)
            properties: Propriedades do contexto

        Returns:
            Context ID ou None
        """
        if not self.is_available:
            return None

        err = cl_int(0)

        if properties:
            props = (cl_context_properties * (len(properties) + 1))(*properties, 0)
            context = self.lib.clCreateContextFromType(
                props, device_type, None, None, ctypes.byref(err)
            )
        else:
            context = self.lib.clCreateContextFromType(
                None, device_type, None, None, ctypes.byref(err)
            )

        if err.value != CL_SUCCESS:
            logger.errorr(f"clCreateContextFromType failed: {err.value}")
            return None

        return context

    def release_context(self, context: cl_context) -> cl_int:
        """Freesr contexto."""
        if not self.is_available or not context:
            return cl_int(-1)
        return self.lib.clReleaseContext(context)

    # =====================================================================
    # COMMAND QUEUE METHODS
    # =====================================================================

    def create_command_queue(
        self, context: cl_context, device: cl_device_id, properties: cl_command_queue_properties = 0
    ) -> Optional[cl_command_queue]:
        """
        Createsr command queue.

        Args:
            context: Context ID
            device: Device ID
            properties: Propriedades da queue

        Returns:
            Command queue ID ou None
        """
        if not self.is_available:
            return None

        err = cl_int(0)
        queue = self.lib.clCreateCommandQueue(context, device, properties, ctypes.byref(err))

        if err.value != CL_SUCCESS:
            logger.errorr(f"clCreateCommandQueue failed: {err.value}")
            return None

        return queue

    def release_command_queue(self, queue: cl_command_queue) -> cl_int:
        """Freesr command queue."""
        if not self.is_available or not queue:
            return cl_int(-1)
        return self.lib.clReleaseCommandQueue(queue)

    def finish(self, queue: cl_command_queue) -> cl_int:
        """Aguardar conclusão de todos os comandos na queue."""
        if not self.is_available or not queue:
            return cl_int(-1)
        return self.lib.clFinish(queue)

    def flush(self, queue: cl_command_queue) -> cl_int:
        """Enviar comandos da queue para execução."""
        if not self.is_available or not queue:
            return cl_int(-1)
        return self.lib.clFlush(queue)

    # =====================================================================
    # MEMORY METHODS
    # =====================================================================

    def create_buffer(
        self,
        context: cl_context,
        flags: cl_mem_flags,
        size: int,
        host_ptr: Optional[ctypes.c_void_p] = None,
    ) -> Optional[cl_mem]:
        """
        Createsr buffer de memory.

        Args:
            context: Context ID
            flags: Flags de memory
            size: Tamanho em bytes
            host_ptr: Ponteiro para dados host (optional)

        Returns:
            Memory object ID ou None
        """
        if not self.is_available:
            return None

        err = cl_int(0)
        buffer = self.lib.clCreateBuffer(
            context, flags, ctypes.c_size_t(size), host_ptr, ctypes.byref(err)
        )

        if err.value != CL_SUCCESS:
            logger.errorr(f"clCreateBuffer failed: {err.value}")
            return None

        return buffer

    def release_mem_object(self, mem: cl_mem) -> cl_int:
        """Freesr objeto de memory."""
        if not self.is_available or not mem:
            return cl_int(-1)
        return self.lib.clReleaseMemObject(mem)

    # =====================================================================
    # PROGRAM METHODS
    # =====================================================================

    def create_program_with_source(self, context: cl_context, source: str) -> Optional[cl_program]:
        """
        Createsr programa a partir de código fonte.

        Args:
            context: Context ID
            source: Código fonte OpenCL C

        Returns:
            Program ID ou None
        """
        if not self.is_available:
            return None

        source_bytes = source.encode("utf-8")
        source_len = ctypes.c_size_t(len(source_bytes))
        source_ptr = ctypes.c_char_p(source_bytes)

        err = cl_int(0)
        program = self.lib.clCreateProgramWithSource(
            context, 1, ctypes.byref(source_ptr), ctypes.byref(source_len), ctypes.byref(err)
        )

        if err.value != CL_SUCCESS:
            logger.errorr(f"clCreateProgramWithSource failed: {err.value}")
            return None

        return program

    def build_program(self, program: cl_program, device: cl_device_id, options: str = "") -> cl_int:
        """
        Compilar programa OpenCL.

        Args:
            program: Program ID
            device: Device ID
            options: Opções de compilação

        Returns:
            CL_SUCCESS ou código de error
        """
        if not self.is_available or not program:
            return -1

        options_bytes = options.encode("utf-8") if options else None

        err = self.lib.clBuildProgram(program, 1, ctypes.byref(device), options_bytes, None, None)

        return err

    def get_program_build_log(self, program: cl_program, device: cl_device_id) -> str:
        """
        Obter log de compilação do programa.

        Args:
            program: Program ID
            device: Device ID

        Returns:
            Log de compilação
        """
        if not self.is_available:
            return ""

        # Obter tamanho do log
        log_size = ctypes.c_size_t(0)
        self.lib.clGetProgramBuildInfo(program, device, 0x1183, 0, None, ctypes.byref(log_size))

        if log_size.value == 0:
            return ""

        # Obter log
        buffer = ctypes.create_string_buffer(log_size.value)
        self.lib.clGetProgramBuildInfo(program, device, 0x1183, buffer, None)

        return buffer.value.decode("utf-8")

    def release_program(self, program: cl_program) -> cl_int:
        """Freesr programa."""
        if not self.is_available or not program:
            return cl_int(-1)
        return self.lib.clReleaseProgram(program)

    # =====================================================================
    # KERNEL METHODS
    # =====================================================================

    def create_kernel(self, program: cl_program, name: str) -> Optional[cl_kernel]:
        """
        Createsr kernel a partir de programa.

        Args:
            program: Program ID
            name: Nome do kernel

        Returns:
            Kernel ID ou None
        """
        if not self.is_available or not program:
            return None

        name_bytes = name.encode("utf-8")
        err = cl_int(0)
        kernel = self.lib.clCreateKernel(program, name_bytes, ctypes.byref(err))

        if err.value != CL_SUCCESS:
            logger.errorr(f"clCreateKernel failed for '{name}': {err.value}")
            return None

        return kernel

    def set_kernel_arg(
        self, kernel: cl_kernel, arg_index: int, arg_size: int, arg_value: Any
    ) -> cl_int:
        """
        Definir argumento de kernel.

        Args:
            kernel: Kernel ID
            arg_index: Índice do argumento
            arg_size: Tamanho do argumento em bytes
            arg_value: Valor do argumento

        Returns:
            CL_SUCCESS ou código de error
        """
        if not self.is_available or not kernel:
            return -1

        # Converter valor para buffer
        if isinstance(
            arg_value,
            (cl_mem, cl_context, cl_command_queue, cl_program, cl_kernel, cl_event, cl_sampler),
        ):
            # Handle OpenCL
            arg_buffer = ctypes.byref(ctypes.c_void_p(arg_value))
        elif isinstance(arg_value, int):
            arg_buffer = ctypes.byref(ctypes.c_int(arg_value))
        elif isinstance(arg_value, float):
            arg_buffer = ctypes.byref(ctypes.c_float(arg_value))
        elif isinstance(arg_value, ctypes.c_void_p):
            arg_buffer = ctypes.byref(arg_value)
        else:
            # Fallback genérico
            arg_buffer = ctypes.byref(arg_value)

        return self.lib.clSetKernelArg(kernel, arg_index, arg_size, arg_buffer)

    def release_kernel(self, kernel: cl_kernel) -> cl_int:
        """Freesr kernel."""
        if not self.is_available or not kernel:
            return cl_int(-1)
        return self.lib.clReleaseKernel(kernel)

    # =====================================================================
    # EVENT METHODS
    # =====================================================================

    def wait_for_events(self, events: List[cl_event]) -> cl_int:
        """Aguardar conclusão de eventos."""
        if not self.is_available or not events:
            return cl_int(-1)

        num_events = len(events)
        event_array = (cl_event * num_events)(*events)

        return self.lib.clWaitForEvents(num_events, event_array)

    def release_event(self, event: cl_event) -> cl_int:
        """Freesr evento."""
        if not self.is_available or not event:
            return cl_int(-1)
        return self.lib.clReleaseEvent(event)

    def get_event_profiling_info(self, event: cl_event, param_name: cl_uint) -> int:
        """
        Obter informações de profiling de evento.

        Args:
            event: Event ID
            param_name: Nome do parameter

        Returns:
            Valor do parameter (timestamp em nanossegundos)
        """
        if not self.is_available or not event:
            return 0

        value = cl_ulong(0)
        err = self.lib.clGetEventProfilingInfo(
            event, param_name, ctypes.sizeof(cl_ulong), ctypes.byref(value), None
        )

        return value.value if err == CL_SUCCESS else 0

    # =====================================================================
    # COMMAND ENQUEUE METHODS
    # =====================================================================

    def enqueue_read_buffer(
        self,
        queue: cl_command_queue,
        buffer: cl_mem,
        blocking: bool,
        offset: int,
        size: int,
        ptr: ctypes.c_void_p,
    ) -> cl_int:
        """
        Ler dados de buffer OpenCL para host.

        Args:
            queue: Command queue
            buffer: Buffer ID
            blocking: Se True, bloqueia até conclusão
            offset: Offset em bytes
            size: Tamanho em bytes
            ptr: Ponteiro para buffer host

        Returns:
            CL_SUCCESS ou código de error
        """
        if not self.is_available:
            return -1

        return self.lib.clEnqueueReadBuffer(
            queue, buffer, CL_TRUE if blocking else CL_FALSE, offset, size, ptr, 0, None, None
        )

    def enqueue_write_buffer(
        self,
        queue: cl_command_queue,
        buffer: cl_mem,
        blocking: bool,
        offset: int,
        size: int,
        ptr: ctypes.c_void_p,
    ) -> cl_int:
        """
        Writesr dados do host para buffer OpenCL.

        Args:
            queue: Command queue
            buffer: Buffer ID
            blocking: Se True, bloqueia até conclusão
            offset: Offset em bytes
            size: Tamanho em bytes
            ptr: Ponteiro para buffer host

        Returns:
            CL_SUCCESS ou código de error
        """
        if not self.is_available:
            return -1

        return self.lib.clEnqueueWriteBuffer(
            queue, buffer, CL_TRUE if blocking else CL_FALSE, offset, size, ptr, 0, None, None
        )

    def enqueue_fill_buffer(
        self,
        queue: cl_command_queue,
        buffer: cl_mem,
        pattern: Any,
        pattern_size: int,
        offset: int,
        size: int,
    ) -> cl_int:
        """
        Preencher buffer com default.

        Args:
            queue: Command queue
            buffer: Buffer ID
            pattern: Default para preenchimento
            pattern_size: Tamanho do default em bytes
            offset: Offset em bytes
            size: Tamanho a preencher em bytes

        Returns:
            CL_SUCCESS ou código de error
        """
        if not self.is_available:
            return -1

        pattern_ptr = (
            ctypes.byref(pattern) if hasattr(pattern, "_type_") else ctypes.c_void_p(pattern)
        )

        return self.lib.clEnqueueFillBuffer(
            queue, buffer, pattern_ptr, pattern_size, offset, size, 0, None, None
        )

    def enqueue_nd_range_kernel(
        self,
        queue: cl_command_queue,
        kernel: cl_kernel,
        work_dim: int,
        global_work_offset: Optional[List[int]],
        global_work_size: List[int],
        local_work_size: Optional[List[int]] = None,
    ) -> cl_int:
        """
        Executesr kernel em NDRange.

        Args:
            queue: Command queue
            kernel: Kernel ID
            work_dim: Dimensão do work (1, 2, ou 3)
            global_work_offset: Offset global (None para 0)
            global_work_size: Tamanho global do work
            local_work_size: Tamanho local do work (None para auto)

        Returns:
            CL_SUCCESS ou código de error
        """
        if not self.is_available:
            return -1

        # Converter listas para arrays ctypes
        gws = (ctypes.c_size_t * work_dim)(*global_work_size)

        gwo = None
        if global_work_offset:
            gwo = (ctypes.c_size_t * work_dim)(*global_work_offset)

        lws = None
        if local_work_size:
            lws = (ctypes.c_size_t * work_dim)(*local_work_size)

        return self.lib.clEnqueueNDRangeKernel(
            queue, kernel, work_dim, gwo, gws, lws, 0, None, None
        )

    def enqueue_task(self, queue: cl_command_queue, kernel: cl_kernel) -> cl_int:
        """
        Executesr kernel como task (single work-item).

        Args:
            queue: Command queue
            kernel: Kernel ID

        Returns:
            CL_SUCCESS ou código de error
        """
        if not self.is_available:
            return -1

        return self.lib.clEnqueueTask(queue, kernel, 0, None, None)


# =============================================================================
# INSTÂNCIA GLOBAL
# =============================================================================

_global_api: Optional[OpenCLAPI] = None


def get_opencl_api() -> OpenCLAPI:
    """
    Obter instância global da API OpenCL.

    Returns:
        Instância singleton do OpenCLAPI
    """
    global _global_api
    if _global_api is None:
        _global_api = OpenCLAPI()
    return _global_api


def is_opencl_available() -> bool:
    """
    Checksr se OpenCL está disponível.

    Returns:
        True se API OpenCL está disponível
    """
    api = get_opencl_api()
    return api.is_available
