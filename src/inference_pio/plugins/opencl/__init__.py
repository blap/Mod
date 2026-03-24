"""
OpenCL Backend - Zero Dependencies (ctypes only)

Este módulo fornece acesso completo ao backend OpenCL via ctypes,
sem dependências externas (pyopencl NÃO required).

Funcionalidades:
- Infraestrutura básica (cl_loader, cl_api, cl_structs, cl_constants)
- Wrappers (opencl_wrappers.py)
- Backend unificado (opencl_backend.py)
- Kernels otimizados (opencl_kernels.py)
- Kernels (matmul, softmax, rms_norm, rope)

Uso:
    from inference_pio.plugins.opencl import (
        OpenCLBackend,
        OpenCLTensor,
        FusedKernels,
        AutoTuner,
        MultiGPUManager,
        MixedPrecision
    )

    # Initializesr
    backend = OpenCLBackend(prefer_gpu=True)

    # Createsr tensor
    tensor = OpenCLTensor(backend, (32, 32), data=[1.0]*1024)

    # Executesr kernel fusionado
    fused = FusedKernels(backend.api, backend.context, backend.device)
    # ...
"""

# ============================================================================
# INFRAESTRUTURA BÁSICA
# ============================================================================

from .cl_api import OpenCLAPI
from .cl_constants import (
    CL_DEVICE_NOT_FOUND,
    CL_DEVICE_TYPE_ALL,
    CL_DEVICE_TYPE_CPU,
    CL_DEVICE_TYPE_GPU,
    CL_MEM_ALLOC_HOST_PTR,
    CL_MEM_COPY_HOST_PTR,
    CL_MEM_READ_ONLY,
    CL_MEM_READ_WRITE,
    CL_MEM_USE_HOST_PTR,
    CL_MEM_WRITE_ONLY,
    CL_SUCCESS,
)
from .cl_loader import OpenCLLoader
from .cl_structs import (
    OpenCLErrorr,
    cl_command_queue,
    cl_context,
    cl_device_id,
    cl_event,
    cl_kernel,
    cl_mem,
    cl_platform_id,
    cl_program,
    cl_sampler,
    get_errorr_string,
)
from .kernel_registry import KernelRegistry
from .native_src.opencl_wrappers import (
    MatMulOpenCL,
)
from .native_src.opencl_wrappers import OpenCLBackend as OpenCLBackendWrapper
from .native_src.opencl_wrappers import (
    SoftmaxOpenCL,
)
from .opencl_backend import (
    AutoTuner,
    FusedKernels,
    MixedPrecision,
    MultiGPUManager,
)
from .opencl_kernels import (
    CPUFallback,
    OpenCLAsyncExecutor,
    OpenCLBatchExecutor,
    OpenCLPluginManager,
    OpenCLTensor,
    PinnedMemory,
)

# ============================================================================
# WRAPPERS
# ============================================================================


# ============================================================================
# OTIMIZAÇÕES AVANÇADAS
# ============================================================================


# ============================================================================
# OTIMIZAÇÕES ULTRA
# ============================================================================
# OTIMIZAÇÕES ULTRA (agora em opencl_backend.py)
# ============================================================================


# ============================================================================
# KERNEL REGISTRY
# ============================================================================


# ============================================================================
# BACKEND UNIFICADO
# ============================================================================


class OpenCLBackend:
    """
    Backend OpenCL unificado via ctypes.

    Fornece interface simples para todas funcionalidades OpenCL.

    Example:
        backend = OpenCLBackend(prefer_gpu=True)
        print(f"Devices: {backend.get_device_info()}")

        tensor = OpenCLTensor(backend, (32, 32), data=[1.0]*1024)
        result = tensor.to_cpu()
    """

    def __init__(self, prefer_gpu: bool = True):
        """
        Initializesr backend OpenCL.

        Args:
            prefer_gpu: Preferir GPU sobre CPU
        """
        self.manager = OpenCLPluginManager()
        self.initialized = self.manager.initialize(prefer_gpu)

        self.api = self.manager.api if self.initialized else None
        self.context = self.manager.context if self.initialized else None
        self.queue = self.manager.queue if self.initialized else None
        self.device = self.manager.devices[0][1] if self.initialized else None

        # Componentes
        self._pinned_memory = None
        self._batch_executor = None
        self._async_executor = None
        self._fused_kernels = None
        self._auto_tuner = None
        self._multi_gpu = None
        self._mixed_precision = None

    def is_available(self) -> bool:
        """Checksr se OpenCL está disponível"""
        return self.initialized

    def get_device_info(self) -> dict:
        """Obter informações do device"""
        if not self.initialized:
            return {}
        return self.manager.get_device_info()

    def create_tensor(self, shape: tuple, data: list = None) -> OpenCLTensor:
        """
        Createsr tensor OpenCL.

        Args:
            shape: Shape do tensor
            data: Dados iniciais (optional)

        Returns:
            OpenCLTensor
        """
        if not self.initialized:
            raise RuntimeError("OpenCL not initialized")
        return OpenCLTensor(self.api, self.context, self.queue, shape, data)

    def create_pinned_memory(self, size: int) -> PinnedMemory:
        """Createsr pinned memory"""
        self._pinned_memory = PinnedMemory(size)
        return self._pinned_memory

    def create_batch_executor(self) -> OpenCLBatchExecutor:
        """Createsr batch executor"""
        if not self.initialized:
            raise RuntimeError("OpenCL not initialized")
        self._batch_executor = OpenCLBatchExecutor(self.api, self.context, self.queue)
        return self._batch_executor

    def create_async_executor(self) -> OpenCLAsyncExecutor:
        """Createsr async executor"""
        if not self.initialized:
            raise RuntimeError("OpenCL not initialized")
        self._async_executor = OpenCLAsyncExecutor(self.api, self.context, self.device)
        return self._async_executor

    def create_fused_kernels(self) -> FusedKernels:
        """Createsr fused kernels"""
        if not self.initialized:
            raise RuntimeError("OpenCL not initialized")
        self._fused_kernels = FusedKernels(self.api, self.context, self.device)
        return self._fused_kernels

    def create_auto_tuner(self) -> AutoTuner:
        """Createsr auto tuner"""
        if not self.initialized:
            raise RuntimeError("OpenCL not initialized")
        self._auto_tuner = AutoTuner(self.api, self.context, self.queue, self.device)
        return self._auto_tuner

    def create_multi_gpu(self) -> MultiGPUManager:
        """Createsr multi-GPU manager"""
        if not self.initialized:
            raise RuntimeError("OpenCL not initialized")
        self._multi_gpu = MultiGPUManager(self.api)
        return self._multi_gpu

    def create_mixed_precision(self) -> MixedPrecision:
        """Createsr mixed precision"""
        if not self.initialized:
            raise RuntimeError("OpenCL not initialized")
        self._mixed_precision = MixedPrecision(self.api, self.context, self.device)
        return self._mixed_precision

    def cleanup(self):
        """Limpar recursos"""
        if self.manager:
            self.manager.cleanup()
        self.initialized = False


# ============================================================================
# REGISTRO NO PLUGIN MANAGER
# ============================================================================


def register_with_plugin_manager():
    """
    Registrar backend OpenCL no PluginManager global.

    Retorna:
        dict com backends registrados
    """
    backends = {}

    try:
        # Tentar initializesr
        backend = OpenCLBackend(prefer_gpu=True)

        if backend.is_available():
            info = backend.get_device_info()

            # Registrar backend main
            backends["opencl:ctypes"] = backend

            # Registrar componentes
            if info.get("gpus", 0) > 1:
                backends["opencl:multigpu"] = backend.create_multi_gpu()

            backends["opencl:fused"] = backend.create_fused_kernels()
            backends["opencl:tuning"] = backend.create_auto_tuner()
            backends["opencl:fp16"] = backend.create_mixed_precision()

    except Exception:
        pass  # OpenCL não disponível

    return backends


# ============================================================================
# EXPORTS
# ============================================================================

__all__ = [
    # Constantes
    "CL_SUCCESS",
    "CL_DEVICE_NOT_FOUND",
    "CL_DEVICE_TYPE_GPU",
    "CL_DEVICE_TYPE_CPU",
    "CL_DEVICE_TYPE_ALL",
    "CL_MEM_READ_WRITE",
    "CL_MEM_READ_ONLY",
    "CL_MEM_WRITE_ONLY",
    "CL_MEM_COPY_HOST_PTR",
    "CL_MEM_USE_HOST_PTR",
    "CL_MEM_ALLOC_HOST_PTR",
    # Tipos
    "cl_platform_id",
    "cl_device_id",
    "cl_context",
    "cl_command_queue",
    "cl_mem",
    "cl_program",
    "cl_kernel",
    "cl_event",
    "cl_sampler",
    "OpenCLErrorr",
    "get_errorr_string",
    # Classes básicas
    "OpenCLLoader",
    "OpenCLAPI",
    # Wrappers
    "OpenCLBackendWrapper",
    "MatMulOpenCL",
    "SoftmaxOpenCL",
    # Advanced
    "PinnedMemory",
    "OpenCLTensor",
    "OpenCLBatchExecutor",
    "OpenCLAsyncExecutor",
    "OpenCLPluginManager",
    "CPUFallback",
    # Ultra
    "FusedKernels",
    "AutoTuner",
    "MultiGPUManager",
    "MixedPrecision",
    # Registry
    "KernelRegistry",
    # Backend unificado
    "OpenCLBackend",
    "register_with_plugin_manager",
]
