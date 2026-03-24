"""
Kernel Registry - Gerenciamento Central de Kernels OpenCL

Fornece:
- Descoberta automática de kernels .cl
- Cache de kernels compilados
- Interface unificada para execução
"""

import ctypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .cl_structs import OpenCLErrorr


class KernelRegistry:
    """
    Registro central de kernels OpenCL.

    Singleton que gerencia:
    - Descoberta automática de kernels .cl
    - Cache de programas compilados
    - Execução otimizada
    """

    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._kernels: Dict[str, str] = {}  # name -> source
        self._programs: Dict[str, Any] = {}  # name -> program
        self._kernels_compiled: Dict[str, Any] = {}  # name -> kernel
        self._cache_dir: Optional[Path] = None

        self._discover_kernels()
        self._initialized = True

    def _discover_kernels(self):
        """Descobrir kernels automaticamente"""
        kernel_dir = Path(__file__).parent / "kernels"

        if not kernel_dir.exists():
            return

        for filename in kernel_dir.glob("*.cl"):
            kernel_name = filename.stem  # Removes .cl

            with open(filename, "r", encoding="utf-8") as f:
                source = f.read()

            self._kernels[kernel_name] = source

    def get_kernel_source(self, name: str) -> Optional[str]:
        """
        Obter source code de kernel.

        Args:
            name: Nome do kernel (sem .cl)

        Returns:
            Source code ou None
        """
        return self._kernels.get(name)

    def get_all_kernels(self) -> List[str]:
        """
        Lista de todos kernels disponíveis.

        Returns:
            Lista de nomes de kernels
        """
        return list(self._kernels.keys())

    def compile_kernel(self, name: str, api, context, device, options: str = "") -> Tuple[Any, Any]:
        """
        Compilar kernel e cachear resultado.

        Args:
            name: Nome do kernel
            api: OpenCLAPI instance
            context: OpenCL context
            device: OpenCL device
            options: Build options

        Returns:
            (program, kernel) tuple
        """
        # Check cache
        cache_key = f"{name}_{options}"
        if cache_key in self._kernels_compiled:
            return self._programs[cache_key], self._kernels_compiled[cache_key]

        # Get source
        source = self.get_kernel_source(name)
        if not source:
            raise ValueError(f"Kernel '{name}' not found")

        # Create program
        err = ctypes.c_int()
        program = api.lib.clCreateProgramWithSource(
            context, 1, ctypes.byref(ctypes.c_char_p(source.encode())), None, ctypes.byref(err)
        )

        if err.value != 0:
            raise OpenCLErrorr(err.value, f"Failed to create program for {name}")

        # Build program
        err = ctypes.c_int()
        api.lib.clBuildProgram(
            program,
            1,
            ctypes.byref(device),
            options.encode() if options else None,
            None,
            None,
            ctypes.byref(err),
        )

        if err.value != 0:
            # Get build log
            log_size = ctypes.c_size_t()
            api.lib.clGetProgramBuildInfo(program, device, 0x1183, 0, None, ctypes.byref(log_size))
            log = ctypes.create_string_buffer(log_size.value)
            api.lib.clGetProgramBuildInfo(program, device, 0x1183, log_size.value, log, None)
            raise OpenCLErrorr(err.value, f"Build failed: {log.value.decode()}")

        # Create kernel (assume kernel name == file name)
        kernel_err = ctypes.c_int()
        kernel = api.lib.clCreateKernel(program, name.encode(), ctypes.byref(kernel_err))

        if kernel_err.value != 0:
            # Try to find first kernel in program
            num_kernels = ctypes.c_uint()
            api.lib.clCreateKernelsInProgram(program, 0, None, ctypes.byref(num_kernels))

            if num_kernels.value > 0:
                kernels = (ctypes.c_void_p * num_kernels.value)()
                api.lib.clCreateKernelsInProgram(program, num_kernels.value, kernels, None)
                kernel = kernels[0]
            else:
                raise OpenCLErrorr(kernel_err.value, f"Failed to create kernel for {name}")

        # Cache
        self._programs[cache_key] = program
        self._kernels_compiled[cache_key] = kernel

        return program, kernel

    def execute_kernel(
        self,
        name: str,
        api,
        context,
        queue,
        device,
        args: List[Any],
        global_size: Tuple[int, ...],
        local_size: Optional[Tuple[int, ...]] = None,
        options: str = "",
    ) -> ctypes.c_void_p:
        """
        Executesr kernel com argumentos.

        Args:
            name: Nome do kernel
            api: OpenCLAPI instance
            context: OpenCL context
            queue: Command queue
            device: OpenCL device
            args: Lista de argumentos
            global_size: Global work size
            local_size: Local work size (optional)
            options: Build options

        Returns:
            Event ou None
        """
        # Compile (ou usar cache)
        program, kernel = self.compile_kernel(name, api, context, device, options)

        # Set arguments
        for i, arg in enumerate(args):
            if hasattr(arg, "buffer"):  # OpenCLTensor
                arg_ptr = ctypes.c_void_p(arg.buffer)
            elif isinstance(arg, ctypes.c_void_p):
                arg_ptr = arg
            elif isinstance(arg, int):
                arg_ptr = ctypes.byref(ctypes.c_int(arg))
            elif isinstance(arg, float):
                arg_ptr = ctypes.byref(ctypes.c_float(arg))
            else:
                arg_ptr = ctypes.byref(arg)

            arg_size = (
                ctypes.sizeof(ctypes.c_void_p)
                if hasattr(arg, "buffer") or isinstance(arg, ctypes.c_void_p)
                else ctypes.sizeof(type(arg))
            )

            err = api.lib.clSetKernelArg(kernel, i, arg_size, arg_ptr, None)

            if err.value != 0:
                raise OpenCLErrorr(err.value, f"Failed to set arg {i} for {name}")

        # Enqueue
        gs = (ctypes.c_size_t * len(global_size))(*global_size)
        ls = None
        if local_size:
            ls = (ctypes.c_size_t * len(local_size))(*local_size)

        event = ctypes.c_void_p()
        err = api.lib.clEnqueueNDRangeKernel(
            queue, kernel, len(global_size), None, gs, ls, 0, None, ctypes.byref(event)
        )

        if err.value != 0:
            raise OpenCLErrorr(err.value, f"Failed to enqueue {name}")

        return event

    def clear_cache(self):
        """Limpar cache de kernels compilados"""
        self._programs.clear()
        self._kernels_compiled.clear()

    def cleanup(self, api):
        """
        Limpar todos recursos.

        Args:
            api: OpenCLAPI instance
        """
        for program in self._programs.values():
            if program:
                api.lib.clReleaseProgram(program)

        for kernel in self._kernels_compiled.values():
            if kernel:
                api.lib.clReleaseKernel(kernel)

        self.clear_cache()


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def get_kernel_registry() -> KernelRegistry:
    """
    Obter instância singleton do KernelRegistry.

    Returns:
        KernelRegistry instance
    """
    return KernelRegistry()


def compile_kernel(name: str, api, context, device, options: str = "") -> Tuple[Any, Any]:
    """
    Helper para compilar kernel.

    Args:
        name: Nome do kernel
        api: OpenCLAPI instance
        context: OpenCL context
        device: OpenCL device
        options: Build options

    Returns:
        (program, kernel) tuple
    """
    registry = get_kernel_registry()
    return registry.compile_kernel(name, api, context, device, options)


def execute_kernel(
    name: str,
    api,
    context,
    queue,
    device,
    args: List[Any],
    global_size: Tuple[int, ...],
    local_size: Optional[Tuple[int, ...]] = None,
) -> ctypes.c_void_p:
    """
    Helper para executesr kernel.

    Args:
        name: Nome do kernel
        api: OpenCLAPI instance
        context: OpenCL context
        queue: Command queue
        device: OpenCL device
        args: Lista de argumentos
        global_size: Global work size
        local_size: Local work size

    Returns:
        Event
    """
    registry = get_kernel_registry()
    return registry.execute_kernel(name, api, context, queue, device, args, global_size, local_size)


# ============================================================================
# EXPORTS
# ============================================================================

__all__ = [
    "KernelRegistry",
    "get_kernel_registry",
    "compile_kernel",
    "execute_kernel",
]
