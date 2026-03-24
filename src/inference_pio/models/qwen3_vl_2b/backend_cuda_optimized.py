"""Backend CUDA Otimizado para Qwen3-VL-2B

Backend CUDA otimizado usando ctypes puro para transferência de dados,
sem dependência de numpy. Suporta múltiplos formatos de array:
- ctypes.buffer
- bytearray / bytes
- Listas Python
- Objetos com __array_interface__ (compatibilidade numpy optional)
"""

import ctypes
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from inference_pio.core.engine.backend import HAS_CUDA, _lib_cuda
from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
    CudaAsyncPrefetch,
    CudaFusedKernels,
    CudaMultiStreamPipeline,
    CudaStreamManager,
    destroy_all,
)

logger = logging.getLogger(__name__)


def _get_data_ptr_and_size(arr: Any) -> Tuple[Optional[int], int]:
    """
    Extrair ponteiro de dados e tamanho de vários tipos de array.

    Suporta: ctypes.buffer, bytearray, bytes, lista, ou objeto com ctypes.data

    Args:
        arr: Array ou buffer de dados

    Returns:
        Tuple (data_ptr: int, size: int) ou (None, 0) se falhar
    """
    try:
        # Caso 1: Objeto com ctypes.data (numpy array, ctypes array)
        if hasattr(arr, "ctypes") and hasattr(arr.ctypes, "data"):
            size = arr.nbytes if hasattr(arr, "nbytes") else len(arr)
            return arr.ctypes.data, size

        # Caso 2: bytearray ou bytes
        if isinstance(arr, (bytearray, bytes)):
            return ctypes.cast(ctypes.c_char_p(arr), ctypes.c_void_p).value, len(arr)

        # Caso 3: ctypes.buffer
        if isinstance(arr, ctypes._CData):
            return ctypes.addressof(arr), ctypes.sizeof(arr)

        # Caso 4: Lista Python - converter para buffer ctypes
        if isinstance(arr, list):
            if len(arr) == 0:
                return None, 0
            # Determinar tipo baseado no primeiro elemento
            first = arr[0]
            if isinstance(first, float):
                float_array = (ctypes.c_float * len(arr))(*arr)
            elif isinstance(first, int):
                (ctypes.c_int * len(arr))(*arr)
            else:
                # Fallback para float
                float_array = (ctypes.c_float * len(arr))(*[float(x) for x in arr])
            return ctypes.addressof(float_array), ctypes.sizeof(float_array)

        # Caso 5: Objeto com __array_interface__ (compatibilidade numpy optional)
        if hasattr(arr, "__array_interface__"):
            interface = arr.__array_interface__
            data_ptr, _ = interface["data"]
            shape = interface["shape"]
            typestr = interface.get("typestr", "<f4")
            item_size = {"<f4": 4, "<f8": 8, "<i4": 4, "<i8": 8, "float32": 4, "float64": 8}.get(
                typestr, 4
            )
            size = 1
            for dim in shape:
                size *= dim
            return data_ptr, size * item_size

    except Exception as e:
        logger.debug(f"Error ao extrair dados do array: {e}")

    return None, 0


class CudaOptimizedBackend:
    def __init__(self, device_id: int = 0, num_streams: int = 4, num_layers: int = 28):
        if not HAS_CUDA:
            raise RuntimeError("CUDA indisponivel")
        self.device_id = device_id
        self.num_streams = num_streams
        self.num_layers = num_layers
        self.stream_manager = CudaStreamManager(num_streams, device_id)
        self.prefetch_manager = CudaAsyncPrefetch(100 * 1024 * 1024, device_id)
        self.pipeline = CudaMultiStreamPipeline(num_layers, 50 * 1024 * 1024, device_id)
        self.fused_kernels = CudaFusedKernels()
        self._weights_uploaded = False
        self._weight_device_ptrs = {}
        self._stats = {"total_inferences": 0, "total_tokens": 0, "total_compute_time": 0.0}

    def upload_weights_once(
        self, weights: Dict[str, Any], layer_prefix: str = ""
    ) -> Dict[str, int]:
        """
        Upload weights to GPU memory once.

        Args:
            weights: Dict of {name: buffer/array} - suporta ctypes.buffer, bytearray, lista
            layer_prefix: Prefixo para nomes dos tensores

        Returns:
            Dict de ponteiros GPU
        """
        if self._weights_uploaded:
            return self._weight_device_ptrs

        logger.info(f"Upload {len(weights)} tensores GPU...")
        start = time.time()

        for name, arr in weights.items():
            fn = f"{layer_prefix}{name}" if layer_prefix else name

            # Obter tamanho e dados do array/buffer
            data_ptr, size = _get_data_ptr_and_size(arr)

            if data_ptr and size:
                ptr = self._alloc_gpu(size)
                if ptr and self._transfer_gpu_ptr(ptr, data_ptr, size):
                    self._weight_device_ptrs[fn] = ptr

        self._weights_uploaded = True
        total_bytes = sum(_get_data_ptr_and_size(w)[1] for w in weights.values())
        mb = total_bytes / 1024 / 1024
        logger.info(f"Upload: {mb:.1f}MB em {time.time() - start:.2f}s")
        return self._weight_device_ptrs

    def _alloc_gpu(self, size: int) -> Optional[int]:
        """Allocatesr memory GPU."""
        if not _lib_cuda or not hasattr(_lib_cuda, "cudaMalloc"):
            return None
        try:
            _lib_cuda.cudaMalloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            _lib_cuda.cudaMalloc.restype = ctypes.c_int
            ptr = ctypes.c_void_p()
            return (
                ptr.value
                if _lib_cuda.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(size)) == 0
                else None
            )
        except Exception as e:
            logger.debug(f"cudaMalloc falhou: {e}")
            return None

    def _transfer_gpu_ptr(self, ptr: int, data_ptr: int, size: int) -> bool:
        """
        Transferir dados para GPU usando ponteiro direto.

        Args:
            ptr: Ponteiro GPU de destino
            data_ptr: Ponteiro de dados de origem
            size: Tamanho em bytes

        Returns:
            True se success
        """
        if not _lib_cuda or not hasattr(_lib_cuda, "cudaMemcpy"):
            return False
        try:
            _lib_cuda.cudaMemcpy.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t, ctypes.c_int]
            _lib_cuda.cudaMemcpy.restype = ctypes.c_int
            return (
                _lib_cuda.cudaMemcpy(
                    ctypes.c_void_p(ptr),
                    ctypes.c_void_p(data_ptr),
                    ctypes.c_size_t(size),
                    1,  # cudaMemcpyHostToDevice
                )
                == 0
            )
        except Exception as e:
            logger.debug(f"cudaMemcpy falhou: {e}")
            return False

    def _transfer_gpu(self, ptr: int, arr: Any, size: int) -> bool:
        """
        Transferir dados para GPU.

        Args:
            ptr: Ponteiro GPU de destino
            arr: Array de dados de origem
            size: Tamanho em bytes

        Returns:
            True se success
        """
        data_ptr, _ = _get_data_ptr_and_size(arr)
        if data_ptr is None:
            return False
        return self._transfer_gpu_ptr(ptr, data_ptr, size)

    def infer_layer_async(self, idx: int, hidden: Any) -> Tuple[Any, bool]:
        """Inferência assíncrona de camada."""
        if not self.pipeline.is_initialized:
            return hidden, False
        self.pipeline.wait(idx)
        return hidden, True

    def infer_full_model(self, hidden: Any) -> Any:
        """Inferência completa do modelo."""
        start = time.time()
        for i in range(self.num_layers):
            hidden, _ = self.infer_layer_async(i, hidden)
        self._stats["total_inferences"] += 1
        self._stats["total_tokens"] += hidden.shape[1] if hasattr(hidden, "shape") else 0
        self._stats["total_compute_time"] += time.time() - start
        return hidden

    def get_stats(self) -> Dict[str, Any]:
        """Obter estatísticas de performance."""
        s = self._stats.copy()
        if s["total_tokens"] and s["total_compute_time"]:
            s["tokens_per_sec"] = s["total_tokens"] / s["total_compute_time"]
        return s

    def destroy(self) -> None:
        """Freesr recursos GPU."""
        if self._weight_device_ptrs and _lib_cuda and hasattr(_lib_cuda, "cudaFree"):
            for p in self._weight_device_ptrs.values():
                try:
                    _lib_cuda.cudaFree(ctypes.c_void_p(p))
                except Exception:
                    pass
        destroy_all(self.stream_manager, self.prefetch_manager, self.pipeline)


class AsyncInferencePipeline:
    """Pipeline de inferência assíncrona."""

    def __init__(self, backend: CudaOptimizedBackend):
        self.backend = backend
        self._pending: List[Dict[str, Any]] = []

    def submit(self, hidden: Any, cb: Optional[callable] = None) -> int:
        """Submeter inferência."""
        self._pending.append({"id": len(self._pending), "hidden": hidden, "cb": cb})
        return len(self._pending) - 1

    def execute(self) -> List[Any]:
        """Executesr todas as inferências pendentes."""
        outs = [self.backend.infer_full_model(r["hidden"]) for r in self._pending]
        [r["cb"](o) for r, o in zip(self._pending, outs) if r["cb"]]
        self._pending.clear()
        return outs


def create_optimized_backend(device_id: int = 0) -> CudaOptimizedBackend:
    """Factory function para createsr backend otimizado."""
    return CudaOptimizedBackend(device_id=device_id)


__all__ = [
    "CudaOptimizedBackend",
    "AsyncInferencePipeline",
    "create_optimized_backend",
    "_get_data_ptr_and_size",
]
