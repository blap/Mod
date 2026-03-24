"""
=============================================================================
OPENCL KERNELS - PYTHON WRAPPERS (ZERO DEPENDÊNCIAS)
=============================================================================

Wrappers Python para kernels OpenCL usando ctypes (sem pyopencl).
100% código próprio - Zero dependências externas.

Compatível com:
- NVIDIA CUDA OpenCL
- AMD ROCm OpenCL
- Intel OpenCL

Autor: Custom Implementation
=============================================================================
"""

from inference_pio.plugins.opencl.cl_structs import (
    OpenCLErrorr,
    cl_kernel,
    cl_mem,
    cl_program,
)
from inference_pio.plugins.opencl.cl_loader import OpenCLLoader
from inference_pio.plugins.opencl.cl_constants import (
    CL_MEM_READ_ONLY,
    CL_MEM_READ_WRITE,
    CL_MEM_WRITE_ONLY,
    CL_SUCCESS,
)
from inference_pio.plugins.opencl.cl_api import OpenCLAPI
import ctypes
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

# Importar módulos OpenCL via ctypes
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# =============================================================================
# CONSTANTES E CONFIGURAÇÕES
# =============================================================================

OPTIMAL_WORK_GROUP_SIZES = {
    "nvidia": {"mx330": 128, "mx350": 128, "default": 128},
    "amd": {"default": 256},
    "intel": {"default": 256},
    "default": 128,
}

BLOCK_SIZE = 256  # Default block size para kernels
TILE_SIZE = 16  # Default tile size para matmul


# =============================================================================
# OPENCL BACKEND WRAPPER
# =============================================================================


class OpenCLBackend:
    """
    Backend OpenCL via ctypes (sem pyopencl).

    Fornece interface unificada para executesr kernels OpenCL
    com gerenciamento automático de contexto, buffers e kernels.
    """

    def __init__(self, device_type: str = "gpu"):
        """
        Initializesr backend OpenCL.

        Args:
            device_type: 'gpu' ou 'cpu'
        """
        self.loader = None
        self.api = None
        self.platform = None
        self.device = None
        self.context = None
        self.queue = None
        self.programs: Dict[str, cl_program] = {}
        self.kernels: Dict[str, cl_kernel] = {}
        self.buffers: Dict[str, cl_mem] = {}
        self.device_type = device_type
        self.optimal_work_group_size = OPTIMAL_WORK_GROUP_SIZES["default"]

        self._initialize()

    def _initialize(self):
        """Initializesr contexto OpenCL"""
        try:
            # Carregar biblioteca OpenCL
            self.loader = OpenCLLoader()
            self.api = OpenCLAPI(self.loader.lib)

            # Obter platforms
            platforms = self.api.get_platform_ids()
            if not platforms:
                raise OpenCLErrorr(-1, "No OpenCL platforms found")

            self.platform = platforms[0]

            # Obter devices
            device_type_flag = CL_MEM_READ_WRITE  # Placeholder
            if self.device_type == "gpu":
                from ..cl_constants import CL_DEVICE_TYPE_GPU

                device_type_flag = CL_DEVICE_TYPE_GPU
            else:
                from ..cl_constants import CL_DEVICE_TYPE_CPU

                device_type_flag = CL_DEVICE_TYPE_CPU

            devices = self.api.get_device_ids(self.platform, device_type_flag)
            if not devices:
                # Fallback para CPU
                from ..cl_constants import CL_DEVICE_TYPE_CPU

                devices = self.api.get_device_ids(self.platform, CL_DEVICE_TYPE_CPU)

            if not devices:
                raise OpenCLErrorr(-1, "No OpenCL devices found")

            self.device = devices[0]
            self.optimal_work_group_size = self._detect_optimal_work_group_size()

            # Createsr contexto
            self.context = self.api.lib.clCreateContext(
                None, 1, ctypes.byref(self.device), None, None, None
            )

            # Createsr command queue
            self.queue = self.api.lib.clCreateCommandQueue(self.context, self.device, 0, None)

        except Exception as e:
            print(f"OpenCL initialization failed: {e}")
            raise

    def _detect_optimal_work_group_size(self) -> int:
        """Detectar optimal work group size baseado no device"""
        # Implementation simplificada - pode ser estendida
        return OPTIMAL_WORK_GROUP_SIZES["default"]

    def is_available(self) -> bool:
        """Checksr se OpenCL está disponível"""
        return self.loader is not None and self.loader.is_loaded()

    def load_kernel(self, kernel_path: str, kernel_name: str) -> bool:
        """
        Carregar kernel OpenCL de arquivo .cl

        Args:
            kernel_path: Caminho para arquivo .cl
            kernel_name: Nome do kernel

        Returns:
            True se success
        """
        try:
            # Ler código fonte
            with open(kernel_path, "r", encoding="utf-8") as f:
                source = f.read().encode("utf-8")

            # Createsr programa
            err = ctypes.c_int()
            program = self.api.lib.clCreateProgramWithSource(
                self.context, 1, ctypes.byref(ctypes.c_char_p(source)), None, ctypes.byref(err)
            )

            self.api.check_errorr(err, "Failed to create program")

            # Build programa
            build_opts = b"-cl-fast-relaxed-math"
            err = self.api.lib.clBuildProgram(
                program, 1, ctypes.byref(self.device), build_opts, None, None
            )

            # Check build log se falhar
            if err != CL_SUCCESS:
                log_size = ctypes.c_size_t()
                self.api.lib.clGetProgramBuildInfo(
                    program,
                    self.device,
                    0x1183,  # CL_PROGRAM_BUILD_LOG
                    0,
                    None,
                    ctypes.byref(log_size),
                )

                log = ctypes.create_string_buffer(log_size.value)
                self.api.lib.clGetProgramBuildInfo(
                    program, self.device, 0x1183, log_size.value, log, None
                )
                print(f"Build errorr: {log.value.decode()}")

            self.api.check_errorr(err, "Failed to build program")

            # Createsr kernel
            kernel_err = ctypes.c_int()
            kernel = self.api.lib.clCreateKernel(
                program, kernel_name.encode(), ctypes.byref(kernel_err)
            )

            self.api.check_errorr(kernel_err, f"Failed to create kernel {kernel_name}")

            # Armazenar
            self.programs[kernel_name] = program
            self.kernels[kernel_name] = kernel

            return True

        except Exception as e:
            print(f"Failed to load kernel {kernel_name}: {e}")
            return False

    def create_buffer(
        self, size: int, flags: int = CL_MEM_READ_WRITE, host_ptr: Optional[bytes] = None
    ) -> cl_mem:
        """
        Createsr buffer OpenCL.

        Args:
            size: Tamanho em bytes
            flags: Memory flags
            host_ptr: Ponteiro para dados iniciais (optional)

        Returns:
            cl_mem buffer
        """
        err = ctypes.c_int()

        host_ptr_void = None
        if host_ptr is not None:
            host_ptr_void = ctypes.c_void_p(ctypes.cast(host_ptr, ctypes.c_void_p).value)

        buffer = self.api.lib.clCreateBuffer(
            self.context, flags, size, host_ptr_void, ctypes.byref(err)
        )

        self.api.check_errorr(err, "Failed to create buffer")
        return buffer

    def write_buffer(self, buffer: cl_mem, data: bytes, blocking: bool = True):
        """
        Writesr dados em buffer.

        Args:
            buffer: Buffer destino
            data: Dados para writesr
            blocking: Se True, espera completar
        """
        size = len(data)
        data_ptr = ctypes.c_void_p(ctypes.cast(data, ctypes.c_void_p).value)

        err = self.api.lib.clEnqueueWriteBuffer(
            self.queue, buffer, 1 if blocking else 0, 0, size, data_ptr, 0, None, None  # blocking
        )

        self.api.check_errorr(err, "Failed to write buffer")

    def read_buffer(self, buffer: cl_mem, size: int, blocking: bool = True) -> bytes:
        """
        Ler dados de buffer.

        Args:
            buffer: Buffer origem
            size: Tamanho em bytes
            blocking: Se True, espera completar

        Returns:
            Dados lidos
        """
        data = ctypes.create_string_buffer(size)
        data_ptr = ctypes.c_void_p(ctypes.addressof(data))

        err = self.api.lib.clEnqueueReadBuffer(
            self.queue, buffer, 1 if blocking else 0, 0, size, data_ptr, 0, None, None
        )

        self.api.check_errorr(err, "Failed to read buffer")
        return data.raw

    def execute_kernel(
        self,
        kernel_name: str,
        args: List[Any],
        global_size: Tuple[int, ...],
        local_size: Optional[Tuple[int, ...]] = None,
    ):
        """
        Executesr kernel OpenCL.

        Args:
            kernel_name: Nome do kernel
            args: Lista de argumentos
            global_size: Global work size
            local_size: Local work size (optional)
        """
        if kernel_name not in self.kernels:
            raise ValueError(f"Kernel {kernel_name} not loaded")

        kernel = self.kernels[kernel_name]

        # Set kernel arguments
        for i, arg in enumerate(args):
            if isinstance(arg, cl_mem):
                # Buffer argument
                err = self.api.lib.clSetKernelArg(
                    kernel, i, ctypes.sizeof(cl_mem), ctypes.byref(arg)
                )
            elif isinstance(arg, int):
                # Integer argument
                err = self.api.lib.clSetKernelArg(
                    kernel, i, ctypes.sizeof(ctypes.c_int), ctypes.byref(ctypes.c_int(arg))
                )
            elif isinstance(arg, float):
                # Float argument
                err = self.api.lib.clSetKernelArg(
                    kernel, i, ctypes.sizeof(ctypes.c_float), ctypes.byref(ctypes.c_float(arg))
                )
            else:
                raise ValueError(f"Unsupported argument type: {type(arg)}")

            self.api.check_errorr(err, f"Failed to set kernel arg {i}")

        # Enqueue kernel
        global_size_arr = (ctypes.c_size_t * len(global_size))(*global_size)

        local_size_arr = None
        if local_size is not None:
            local_size_arr = (ctypes.c_size_t * len(local_size))(*local_size)

        err = self.api.lib.clEnqueueNDRangeKernel(
            self.queue,
            kernel,
            len(global_size),
            None,
            global_size_arr,
            local_size_arr,
            0,
            None,
            None,
        )

        self.api.check_errorr(err, "Failed to enqueue kernel")

    def finish(self):
        """Aguardar conclusão de todos os comandos"""
        err = self.api.lib.clFinish(self.queue)
        self.api.check_errorr(err, "Failed to finish queue")

    def release(self):
        """Freesr recursos"""
        # Release kernels
        for kernel in self.kernels.values():
            self.api.lib.clReleaseKernel(kernel)

        # Release programs
        for program in self.programs.values():
            self.api.lib.clReleaseProgram(program)

        # Release buffers
        for buffer in self.buffers.values():
            self.api.lib.clReleaseMemObject(buffer)

        # Release queue
        if self.queue:
            self.api.lib.clReleaseCommandQueue(self.queue)

        # Release context
        if self.context:
            self.api.lib.clReleaseContext(self.context)


# =============================================================================
# WRAPPERS DE KERNELS ESPECÍFICOS
# =============================================================================


class MatMulOpenCL:
    """Wrapper para kernels de matriz multiplicação"""

    def __init__(self, backend: OpenCLBackend):
        self.backend = backend
        self._load_kernels()

    def _load_kernels(self):
        """Carregar kernels matmul"""
        kernel_path = os.path.join(os.path.dirname(__file__), "..", "kernels", "matmul.cl")

        kernels = ["matmul_naive", "matmul_tiled", "matmul_vectorized"]
        for kernel_name in kernels:
            self.backend.load_kernel(kernel_path, kernel_name)

    def matmul(
        self, A: List[float], B: List[float], M: int, K: int, N: int, use_tiled: bool = True
    ) -> List[float]:
        """
        Multiplicação de matrizes.

        Args:
            A: Matriz A [M, K]
            B: Matriz B [K, N]
            M, K, N: Dimensões
            use_tiled: Usar kernel tiled (mais rápido)

        Returns:
            Matriz C [M, N]
        """
        kernel_name = "matmul_tiled" if use_tiled else "matmul_naive"

        # Createsr buffers
        A_buf = self.backend.create_buffer(
            len(A) * 4,
            CL_MEM_READ_ONLY,
            ctypes.cast((ctypes.c_float * len(A))(*A), ctypes.c_void_p),
        )
        B_buf = self.backend.create_buffer(
            len(B) * 4,
            CL_MEM_READ_ONLY,
            ctypes.cast((ctypes.c_float * len(B))(*B), ctypes.c_void_p),
        )
        C_buf = self.backend.create_buffer(len(A) * 4, CL_MEM_WRITE_ONLY)

        # Executesr kernel
        self.backend.execute_kernel(
            kernel_name, [A_buf, B_buf, C_buf, M, N, K], (M, N), (16, 16) if use_tiled else None
        )

        # Ler resultado
        result = self.backend.read_buffer(C_buf, M * N * 4)
        C = (ctypes.c_float * (M * N))()
        ctypes.memmove(C, result, M * N * 4)

        return list(C)


class SoftmaxOpenCL:
    """Wrapper para kernels de softmax"""

    def __init__(self, backend: OpenCLBackend):
        self.backend = backend
        self._load_kernels()

    def _load_kernels(self):
        """Carregar kernels softmax"""
        kernel_path = os.path.join(os.path.dirname(__file__), "..", "kernels", "softmax.cl")

        kernels = ["softmax_naive", "softmax_stable", "softmax_masked"]
        for kernel_name in kernels:
            self.backend.load_kernel(kernel_path, kernel_name)

    def softmax(self, x: List[float], rows: int, cols: int, use_stable: bool = True) -> List[float]:
        """
        Calculatesr softmax.

        Args:
            x: Input tensor [rows, cols]
            rows: Número de rows
            cols: Número de cols
            use_stable: Usar softmax estável

        Returns:
            Softmax output
        """
        kernel_name = "softmax_stable" if use_stable else "softmax_naive"

        # Createsr buffers
        x_buf = self.backend.create_buffer(
            len(x) * 4,
            CL_MEM_READ_ONLY,
            ctypes.cast((ctypes.c_float * len(x))(*x), ctypes.c_void_p),
        )
        out_buf = self.backend.create_buffer(len(x) * 4, CL_MEM_WRITE_ONLY)

        # Executesr kernel
        self.backend.execute_kernel(
            kernel_name, [x_buf, out_buf, rows, cols], (rows,), (BLOCK_SIZE,)
        )

        # Ler resultado
        result = self.backend.read_buffer(out_buf, rows * cols * 4)
        out = (ctypes.c_float * (rows * cols))()
        ctypes.memmove(out, result, rows * cols * 4)

        return list(out)
