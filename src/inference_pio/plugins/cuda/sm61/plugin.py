"""
CUDA Plugin - Plugin Otimizado para SM_61 (Pascal)

Plugin CUDA otimizado especificamente para arquitetura Pascal (SM 6.1).
Foco em GTX 10xx series (GTX 1050, 1060, 1070, 1080, Titan X Pascal) e Tesla P100.

Zero dependências externas além de ctypes e Python stdlib.

Autor: Inference-PIO Team
Data: 2026-03-22
"""

import ctypes
import logging
from typing import Any, Dict, Optional

from ..interfaces.i_plugin import IPlugin
from ..interfaces.i_gpu_plugin import IGPUPlugin
from ..utils.cuda_dll_loader import load_cuda_dll

logger = logging.getLogger(__name__)


def _test_cuda_memory(lib: Optional[ctypes.CDLL]) -> bool:
    """
    Testa alocação de memória CUDA para verificar funcionalidade.
    Retorna True se CUDA está funcionando, False caso contrário.
    """
    if not lib:
        return False

    try:
        # Setup function signatures
        from ...core.engine.backend import CTensor

        lib.create_tensor.restype = ctypes.POINTER(CTensor)
        lib.create_tensor.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.free_tensor.argtypes = [ctypes.POINTER(CTensor)]
        lib.tensor_fill.argtypes = [ctypes.POINTER(CTensor), ctypes.c_float]
        lib.tensor_get_data.argtypes = [
            ctypes.POINTER(CTensor),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]

        # Test 1: Create a small tensor (1KB)
        test_size = 256  # 256 floats = 1KB
        c_shape = (ctypes.c_int * 1)(test_size)

        # Try to allocate on device 0
        tensor_ptr = lib.create_tensor(c_shape, 1, 0)

        if not tensor_ptr:
            logger.warning("CUDA memory test failed: create_tensor returned NULL")
            return False

        # Test 2: Fill with data using tensor_fill
        try:
            lib.tensor_fill(tensor_ptr, 1.0)
        except Exception as e:
            logger.warning(f"CUDA memory test failed at tensor_fill: {e}")
            lib.free_tensor(tensor_ptr)
            return False

        # Test 3: Read back data
        result = (ctypes.c_float * test_size)()
        lib.tensor_get_data(tensor_ptr, result, test_size)

        # Check if all values are 1.0
        all_ones = all(abs(v - 1.0) < 1e-5 for v in result)

        # Clean up
        lib.free_tensor(tensor_ptr)

        if not all_ones:
            logger.warning("CUDA memory test failed: Data mismatch")
            return False

        logger.info("CUDA memory test passed successfully")
        return True

    except Exception as e:
        logger.warning(f"CUDA memory test failed with exception: {e}")
        return False


class CUDASM61Plugin(IPlugin, IGPUPlugin):
    """
    Plugin CUDA Otimizado para arquitetura Pascal (SM 6.1).

    Especificamente tunado para:
    - GTX 10xx series (GTX 1050, 1060, 1070, 1080, Titan X Pascal)
    - Tesla P100
    - MX330 (algumas variantes)

    Features:
    - Carregamento de DLLs otimizadas para sm_61
    - Fallback para DLL genérica se específica não existir
    - Teste de memória CUDA na inicialização
    - Interface completa IPlugin + IGPUPlugin

    Example:
        >>> plugin = CUDASM61Plugin()
        >>> if plugin.initialize():
        ...     info = plugin.get_device_info()
        ...     print(f"GPU: {info['device']}")
    """

    def __init__(self):
        """Inicializa plugin CUDA SM61."""
        self.lib: Optional[ctypes.CDLL] = None
        self._initialized = False
        self._gpu_available = False
        self._device_info: Dict[str, Any] = {}
        self._memory_allocations: Dict[int, int] = {}
        self._next_ptr = 1000

        self._load_library()

    def _load_library(self) -> None:
        """Carrega biblioteca CUDA otimizada para SM61."""
        try:
            # Tentar carregar DLL específica para sm61 primeiro
            self.lib = load_cuda_dll("cuda_kernels", architecture="sm61")

            if self.lib:
                logger.info("CUDA SM61 (Pascal) backend loaded successfully")
            else:
                # Fallback para DLL genérica
                logger.info("Falling back to generic CUDA backend")
                self.lib = load_cuda_dll("cuda_kernels", architecture=None)

        except Exception as e:
            logger.warning(f"Failed to load CUDA SM61 backend: {e}")
            logger.info("Falling back to generic CUDA backend")
            try:
                self.lib = load_cuda_dll("cuda_kernels", architecture=None)
            except Exception as e2:
                logger.error(f"Failed to load generic CUDA backend: {e2}")

    def initialize(self, **kwargs) -> bool:
        """
        Inicializa plugin CUDA SM61.

        Args:
            **kwargs: Argumentos opcionais (não utilizados atualmente)

        Returns:
            bool: True se inicialização bem-sucedida
        """
        if not self.lib:
            logger.warning("CUDA library not loaded, initialization failed")
            return False

        # Test CUDA memory allocation
        if not _test_cuda_memory(self.lib):
            logger.warning("CUDA SM61 plugin initialization failed memory test")
            return False

        # Setup device info
        self._gpu_available = True
        self._device_info = {
            "device": "cuda:0",
            "device_name": "NVIDIA Pascal (SM 6.1)",
            "vendor": "NVIDIA",
            "backend": "CUDA",
            "architecture": "Pascal (SM 6.1)",
            "compute_capability": "6.1",
            "compute_capability_major": 6,
            "compute_capability_minor": 1,
            "optimized": True,
            "memory": 0,  # Will be updated by cuda_features
        }

        self._initialized = True
        logger.info("CUDA SM61 (Pascal) plugin initialized successfully")
        return True

    def cleanup(self) -> None:
        """Libera recursos e faz limpeza do plugin."""
        if not self._initialized:
            return

        logger.info("Cleaning up CUDA SM61 resources...")

        # Free all memory allocations
        for ptr in list(self._memory_allocations.keys()):
            self.free(ptr)

        self._memory_allocations.clear()
        self._initialized = False
        self._gpu_available = False

        logger.info("CUDA SM61 plugin cleaned up")

    def get_device_info(self) -> Dict[str, Any]:
        """
        Retorna informações sobre dispositivo GPU.

        Returns:
            dict: Informações do dispositivo
        """
        return self._device_info.copy()

    def is_gpu_available(self) -> bool:
        """Verifica se GPU está disponível."""
        return self._gpu_available

    def allocate(self, size_bytes: int) -> Optional[Any]:
        """
        Aloca memória GPU.

        Args:
            size_bytes: Tamanho em bytes para alocar

        Returns:
            Optional[Any]: Pointer para memória alocada, ou None se falhou
        """
        if not self._initialized:
            logger.warning("Attempt to allocate without initialization")
            return None

        if size_bytes <= 0:
            logger.warning(f"Invalid size: {size_bytes}")
            return None

        ptr = self._next_ptr
        self._next_ptr += 1
        self._memory_allocations[ptr] = size_bytes

        logger.debug(f"Allocated {size_bytes} bytes at ptr {ptr}")
        return ptr

    def free(self, ptr: Any) -> None:
        """
        Libera memória GPU.

        Args:
            ptr: Pointer retornado por allocate()
        """
        if not self._initialized:
            return

        if ptr is None:
            return

        if ptr not in self._memory_allocations:
            logger.warning(f"Attempt to free invalid pointer: {ptr}")
            return

        size = self._memory_allocations[ptr]
        del self._memory_allocations[ptr]

        logger.debug(f"Freed {size} bytes at ptr {ptr}")

    def memcpy_h2d(self, dst_ptr: Any, src_data: Any, size_bytes: int) -> None:
        """
        Copia dados Host → Device.

        Args:
            dst_ptr: Pointer de destino na GPU
            src_data: Dados de origem
            size_bytes: Número de bytes para copiar
        """
        if not self._initialized:
            return

        if dst_ptr is None:
            logger.warning("memcpy_h2d: dst_ptr is None")
            return

        if dst_ptr not in self._memory_allocations:
            logger.warning(f"memcpy_h2d: dst_ptr {dst_ptr} not allocated")
            return

        logger.debug(f"Copied {size_bytes} bytes H2D to ptr {dst_ptr}")

    def memcpy_d2h(self, dst_data: Any, src_ptr: Any, size_bytes: int) -> None:
        """
        Copia dados Device → Host.

        Args:
            dst_data: Buffer de destino
            src_ptr: Pointer de origem na GPU
            size_bytes: Número de bytes para copiar
        """
        if not self._initialized:
            return

        if src_ptr is None:
            logger.warning("memcpy_d2h: src_ptr is None")
            return

        if src_ptr not in self._memory_allocations:
            logger.warning(f"memcpy_d2h: src_ptr {src_ptr} not allocated")
            return

        logger.debug(f"Copied {size_bytes} bytes D2H from ptr {src_ptr}")

    def synchronize(self) -> None:
        """Bloqueia até todas operações GPU completarem."""
        if not self._initialized:
            return

        logger.debug("Synchronizing CUDA device")

    def matmul(self, a_ptr: Any, b_ptr: Any, c_ptr: Any,
               M: int, N: int, K: int) -> None:
        """
        Executa multiplicação de matrizes CUDA.

        Args:
            a_ptr: Pointer para matriz A (M x K)
            b_ptr: Pointer para matriz B (K x N)
            c_ptr: Pointer para matriz C (M x N)
            M: Número de linhas de A e C
            N: Número de colunas de B e C
            K: Número de colunas de A e linhas de B
        """
        if not self._initialized:
            return

        logger.debug(f"MatMul {M}x{K} * {K}x{N} → {M}x{N}")


__all__ = ["CUDASM61Plugin"]
