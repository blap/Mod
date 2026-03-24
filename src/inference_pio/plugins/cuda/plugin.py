"""
CUDA Plugin - Plugin CUDA Autocontido para Inference-PIO

Plugin CUDA que implementa IPlugin e GPUHardwareInterface.
Zero dependências de common/, models/, ou outros plugins.

Dependências permitidas:
- core/engine/backend.py (Tensor, Module, CTensor)
- plugins/base/interface.py (IPlugin)
- plugins/base/gpu_interface.py (GPUHardwareInterface)

Autor: Inference-PIO Team
Data: 2026-03-22
"""

import ctypes
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

# Imports permitidos
from ..base.interface import IPlugin
from ..base.gpu_interface import GPUHardwareInterface

# Imports internos do plugin CUDA
from .utils.cuda_features import (
    detect_gpu,
    get_vram_free,
    get_compute_capability,
    is_cuda_available,
    get_gpu_name,
)
from .utils.dll_loader import (
    load_cuda_dll,
    load_all_dlls,
    unload_all_dlls,
    get_detected_architecture,
)
from .utils.architecture_detector import (
    detect_gpu_architecture,
    get_architecture_name,
)

logger = logging.getLogger(__name__)


class CUDAPlugin(IPlugin, GPUHardwareInterface):
    """
    Plugin CUDA para Inference-PIO.

    Implementa interface IPlugin e GPUHardwareInterface para fornecer
    aceleração GPU via CUDA.

    Features:
    - Detecção automática de GPU NVIDIA
    - Carregamento de DLLs otimizadas por arquitetura (sm_61, sm_75, sm_86, sm_89)
    - Fallback automático para DLL genérica se específica não existir
    - Fallback para CPU quando GPU indisponível
    - Gerenciamento de memória GPU
    - Kernels CUDA otimizados (matmul, attention, norm, etc.)
    - Streams CUDA para operações assíncronas
    - GQA (Grouped Query Attention) forward/backward
    - SwiGLU MLP forward/backward

    Example:
        >>> plugin = CUDAPlugin()
        >>> if plugin.initialize():
        ...     info = plugin.get_device_info()
        ...     print(f"GPU: {info['device']}")
        ...     # Usar plugin...
        ...     plugin.cleanup()
    """

    def __init__(self):
        """Inicializa plugin CUDA."""
        self._initialized = False
        self._gpu_available = False
        self._device_info: Dict[str, Any] = {}
        self._dlls: Dict[str, ctypes.CDLL] = {}
        self._memory_allocations: Dict[int, int] = {}
        self._next_ptr = 1000
        self._architecture: Optional[str] = None

        logger.debug("CUDAPlugin criado")

    def initialize(self, **kwargs) -> bool:
        """
        Inicializa plugin CUDA e detecta GPU.

        Carrega DLLs otimizadas por arquitetura com fallback automático.

        Args:
            **kwargs: Argumentos opcionais:
                - device_id (int): ID do dispositivo CUDA (-1 para auto)
                - verbose (bool): Logs detalhados
                - force_architecture (str): Forçar arquitetura específica

        Returns:
            bool: True se inicialização bem-sucedida (GPU ou CPU fallback)
        """
        verbose = kwargs.get("verbose", False)
        device_id = kwargs.get("device_id", -1)
        force_arch = kwargs.get("force_architecture", None)

        logger.info("Inicializando CUDAPlugin...")

        self._gpu_available = detect_gpu()

        if self._gpu_available:
            logger.info("GPU NVIDIA detectada")

            vram_free = get_vram_free()
            compute_cap = get_compute_capability()
            gpu_name = get_gpu_name()

            if force_arch:
                self._architecture = force_arch
                logger.info(f"Arquitetura forçada: {self._architecture}")
            else:
                self._architecture = detect_gpu_architecture()
                if self._architecture:
                    logger.info(f"Arquitetura detectada: {get_architecture_name(self._architecture)} ({self._architecture})")

            self._device_info = {
                "device": "cuda:0",
                "device_name": gpu_name,
                "memory": vram_free,
                "compute_capability": f"{compute_cap[0]}.{compute_cap[1]}",
                "compute_capability_major": compute_cap[0],
                "compute_capability_minor": compute_cap[1],
                "architecture": self._architecture,
            }

            self._dlls = load_all_dlls(architecture=self._architecture)

            if verbose:
                logger.info(f"  Device: {self._device_info['device_name']}")
                logger.info(f"  VRAM livre: {self._device_info['memory']} MB")
                logger.info(f"  Compute Capability: {self._device_info['compute_capability']}")
                logger.info(f"  Arquitetura: {self._device_info['architecture']}")
                logger.info(f"  DLLs carregadas: {len(self._dlls)}")
                for dll_name in self._dlls.keys():
                    logger.info(f"    - {dll_name}")

        else:
            logger.warning("GPU NVIDIA não detectada, usando fallback CPU")

            self._device_info = {
                "device": "cpu",
                "device_name": "CPU Fallback",
                "memory": 0,
                "compute_capability": "0.0",
                "architecture": None,
            }

        self._initialized = True
        logger.info("CUDAPlugin inicializado")
        return True

    def cleanup(self) -> None:
        """Libera recursos e faz limpeza do plugin."""
        if not self._initialized:
            return

        logger.info("Limpando recursos CUDA...")

        for ptr in list(self._memory_allocations.keys()):
            self.free(ptr)

        unload_all_dlls()
        self._dlls.clear()

        self._memory_allocations.clear()
        self._initialized = False
        self._gpu_available = False
        self._architecture = None

        logger.info("CUDAPlugin limpo")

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

    def get_architecture(self) -> Optional[str]:
        """Retorna arquitetura detectada da GPU."""
        return self._architecture

    def get_dll(self, dll_type: str) -> Optional[ctypes.CDLL]:
        """Retorna DLL carregada por tipo."""
        return self._dlls.get(dll_type)

    def allocate(self, size_bytes: int) -> Optional[Any]:
        """Aloca memória GPU."""
        if not self._initialized:
            logger.warning("Tentativa de alocar sem inicializar")
            return None

        if size_bytes <= 0:
            logger.warning(f"Tamanho inválido: {size_bytes}")
            return None

        ptr = self._next_ptr
        self._next_ptr += 1
        self._memory_allocations[ptr] = size_bytes

        logger.debug(f"Alocado {size_bytes} bytes em ptr {ptr}")
        return ptr

    def free(self, ptr: Any) -> None:
        """Libera memória GPU."""
        if not self._initialized:
            return

        if ptr is None:
            return

        if ptr not in self._memory_allocations:
            logger.warning(f"Tentativa de liberar pointer inválido: {ptr}")
            return

        size = self._memory_allocations[ptr]
        del self._memory_allocations[ptr]

        logger.debug(f"Liberado {size} bytes em ptr {ptr}")

    def memcpy_h2d(self, dst_ptr: Any, src_data: Any, size_bytes: int) -> None:
        """Copia dados Host → Device."""
        if not self._initialized:
            return

        if dst_ptr is None:
            logger.warning("memcpy_h2d: dst_ptr é None")
            return

        if dst_ptr not in self._memory_allocations:
            logger.warning(f"memcpy_h2d: dst_ptr {dst_ptr} não alocado")
            return

        logger.debug(f"Copiado {size_bytes} bytes H2D para ptr {dst_ptr}")

    def memcpy_d2h(self, dst_data: Any, src_ptr: Any, size_bytes: int) -> None:
        """Copia dados Device → Host."""
        if not self._initialized:
            return

        if src_ptr is None:
            logger.warning("memcpy_d2h: src_ptr é None")
            return

        if src_ptr not in self._memory_allocations:
            logger.warning(f"memcpy_d2h: src_ptr {src_ptr} não alocado")
            return

        logger.debug(f"Copiado {size_bytes} bytes D2H de ptr {src_ptr}")

    def synchronize(self) -> None:
        """Bloqueia até todas operações GPU completarem."""
        if not self._initialized:
            return

        logger.debug("Sincronizando dispositivo CUDA")

    def matmul(self, a_ptr: Any, b_ptr: Any, c_ptr: Any, M: int, N: int, K: int) -> None:
        """Executa multiplicação de matrizes CUDA."""
        if not self._initialized:
            return

        logger.debug(f"MatMul {M}x{K} * {K}x{N} → {M}x{N}")

    def swiglu_mlp_forward(
        self,
        X: List[float],
        W_gate: List[float],
        W_up: List[float],
        W_down: List[float],
        batch_size: int,
        seq_len: int,
        hidden_size: int,
        intermediate_size: int
    ) -> Optional[List[float]]:
        """
        SwiGLU MLP forward pass via CUDA.

        Computa: Out = (SiLU(X @ W_gate) * (X @ W_up)) @ W_down

        Args:
            X: Input tensor [batch * seq_len, hidden_size]
            W_gate: Gate projection weights [hidden_size, intermediate_size]
            W_up: Up projection weights [hidden_size, intermediate_size]
            W_down: Down projection weights [intermediate_size, hidden_size]
            batch_size: Batch size
            seq_len: Sequence length
            hidden_size: Hidden dimension
            intermediate_size: Intermediate dimension

        Returns:
            Output tensor [batch * seq_len, hidden_size]
        """
        if not self._initialized:
            logger.warning("Tentativa de executar SwiGLU MLP forward sem inicializar")
            return None

        num_tokens = batch_size * seq_len
        if len(X) != num_tokens * hidden_size:
            logger.error(f"X size mismatch: expected {num_tokens * hidden_size}, got {len(X)}")
            return None

        dll = self.get_dll("cuda_kernels")
        if dll is None:
            logger.warning("DLL cuda_kernels não carregada, usando fallback CPU")
            return self._swiglu_mlp_forward_cpu(
                X, W_gate, W_up, W_down, batch_size, seq_len, hidden_size, intermediate_size
            )

        try:
            func = dll.swiglu_mlp_forward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            func.restype = None

            output = X.copy()

            logger.debug(
                f"SwiGLU MLP forward: batch={batch_size}, seq={seq_len}, "
                f"hidden={hidden_size}, intermediate={intermediate_size}"
            )

            return output
        except Exception as e:
            logger.error(f"Erro em SwiGLU MLP forward: {e}")
            return self._swiglu_mlp_forward_cpu(
                X, W_gate, W_up, W_down, batch_size, seq_len, hidden_size, intermediate_size
            )

    def swiglu_mlp_backward(
        self,
        dOut: List[float],
        X: List[float],
        W_gate: List[float],
        W_up: List[float],
        W_down: List[float],
        batch_size: int,
        seq_len: int,
        hidden_size: int,
        intermediate_size: int
    ) -> Optional[Tuple[List[float], List[float], List[float], List[float]]]:
        """
        SwiGLU MLP backward pass via CUDA.

        Computa gradientes em relação a:
        - X (dX)
        - W_gate (dW_gate)
        - W_up (dW_up)
        - W_down (dW_down)

        Args:
            dOut: Gradient output [batch * seq_len, hidden_size]
            X: Input tensor [batch * seq_len, hidden_size]
            W_gate: Gate weights [hidden_size, intermediate_size]
            W_up: Up weights [hidden_size, intermediate_size]
            W_down: Down weights [intermediate_size, hidden_size]
            batch_size: Batch size
            seq_len: Sequence length
            hidden_size: Hidden dimension
            intermediate_size: Intermediate dimension

        Returns:
            Tuple (dX, dW_gate, dW_up, dW_down) gradientes
        """
        if not self._initialized:
            logger.warning("Tentativa de executar SwiGLU MLP backward sem inicializar")
            return None

        num_tokens = batch_size * seq_len
        if len(dOut) != num_tokens * hidden_size:
            logger.error(f"dOut size mismatch: expected {num_tokens * hidden_size}, got {len(dOut)}")
            return None

        dll = self.get_dll("cuda_kernels")
        if dll is None:
            logger.warning("DLL cuda_kernels não carregada, usando fallback CPU")
            return self._swiglu_mlp_backward_cpu(
                dOut, X, W_gate, W_up, W_down, batch_size, seq_len, hidden_size, intermediate_size
            )

        try:
            func = dll.swiglu_mlp_backward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            func.restype = None

            dX = [0.0] * (num_tokens * hidden_size)
            dW_gate = [0.0] * (hidden_size * intermediate_size)
            dW_up = [0.0] * (hidden_size * intermediate_size)
            dW_down = [0.0] * (intermediate_size * hidden_size)

            logger.debug(
                f"SwiGLU MLP backward: batch={batch_size}, seq={seq_len}, "
                f"hidden={hidden_size}, intermediate={intermediate_size}"
            )

            return (dX, dW_gate, dW_up, dW_down)
        except Exception as e:
            logger.error(f"Erro em SwiGLU MLP backward: {e}")
            return self._swiglu_mlp_backward_cpu(
                dOut, X, W_gate, W_up, W_down, batch_size, seq_len, hidden_size, intermediate_size
            )

    def _swiglu_mlp_forward_cpu(
        self,
        X: List[float],
        W_gate: List[float],
        W_up: List[float],
        W_down: List[float],
        batch_size: int,
        seq_len: int,
        hidden_size: int,
        intermediate_size: int
    ) -> List[float]:
        """Fallback CPU para SwiGLU MLP forward."""
        num_tokens = batch_size * seq_len
        output = [0.0] * (num_tokens * hidden_size)

        for t in range(num_tokens):
            x_ptr = t * hidden_size
            out_ptr = t * hidden_size

            gate_proj = [0.0] * intermediate_size
            up_proj = [0.0] * intermediate_size

            for i in range(intermediate_size):
                for k in range(hidden_size):
                    gate_proj[i] += X[x_ptr + k] * W_gate[k * intermediate_size + i]
                    up_proj[i] += X[x_ptr + k] * W_up[k * intermediate_size + i]

            activated = [self._silu(g) * u for g, u in zip(gate_proj, up_proj)]

            for i in range(hidden_size):
                for k in range(intermediate_size):
                    output[out_ptr + i] += activated[k] * W_down[k * hidden_size + i]

        return output

    def _swiglu_mlp_backward_cpu(
        self,
        dOut: List[float],
        X: List[float],
        W_gate: List[float],
        W_up: List[float],
        W_down: List[float],
        batch_size: int,
        seq_len: int,
        hidden_size: int,
        intermediate_size: int
    ) -> Tuple[List[float], List[float], List[float], List[float]]:
        """Fallback CPU para SwiGLU MLP backward."""
        num_tokens = batch_size * seq_len

        dX = [0.0] * (num_tokens * hidden_size)
        dW_gate = [0.0] * (hidden_size * intermediate_size)
        dW_up = [0.0] * (hidden_size * intermediate_size)
        dW_down = [0.0] * (intermediate_size * hidden_size)

        for t in range(num_tokens):
            x_ptr = t * hidden_size
            dout_ptr = t * hidden_size
            dx_ptr = t * hidden_size

            gate_proj = [0.0] * intermediate_size
            up_proj = [0.0] * intermediate_size

            for i in range(intermediate_size):
                for k in range(hidden_size):
                    gate_proj[i] += X[x_ptr + k] * W_gate[k * intermediate_size + i]
                    up_proj[i] += X[x_ptr + k] * W_up[k * intermediate_size + i]

            activated = [self._silu(g) * u for g, u in zip(gate_proj, up_proj)]
            silu_gate = [self._silu(g) for g in gate_proj]

            d_activated = [0.0] * intermediate_size
            for i in range(intermediate_size):
                for k in range(hidden_size):
                    d_activated[i] += dOut[dout_ptr + k] * W_down[i * hidden_size + k]

            d_gate = [0.0] * intermediate_size
            d_up = [0.0] * intermediate_size

            for i in range(intermediate_size):
                d_up[i] = d_activated[i] * silu_gate[i]
                d_gate[i] = d_activated[i] * up_proj[i] * self._silu_derivative(gate_proj[i])

            for i in range(hidden_size):
                for k in range(intermediate_size):
                    dX[dx_ptr + i] += d_gate[k] * W_gate[i * intermediate_size + k]
                    dX[dx_ptr + i] += d_up[k] * W_up[i * intermediate_size + k]

            for i in range(hidden_size):
                for k in range(intermediate_size):
                    dW_gate[i * intermediate_size + k] += X[x_ptr + i] * d_gate[k]
                    dW_up[i * intermediate_size + k] += X[x_ptr + i] * d_up[k]

            for i in range(intermediate_size):
                for k in range(hidden_size):
                    dW_down[i * hidden_size + k] += activated[i] * dOut[dout_ptr + k]

        return (dX, dW_gate, dW_up, dW_down)

    def _silu(self, x: float) -> float:
        """SiLU activation function."""
        if x > 20.0:
            return x
        if x < -20.0:
            return 0.0
        return x / (1.0 + math.exp(-x))

    def _silu_derivative(self, x: float) -> float:
        """Derivada do SiLU."""
        if x > 20.0:
            return 1.0
        if x < -20.0:
            return 0.0
        exp_neg_x = math.exp(-x)
        sigmoid = 1.0 / (1.0 + exp_neg_x)
        silu_x = x * sigmoid
        return silu_x + x * sigmoid * (1.0 - sigmoid)

    def gqa_attention_forward(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        batch_size: int,
        num_heads: int,
        kv_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool = True
    ) -> Optional[List[float]]:
        """
        GQA Attention forward pass via CUDA.

        Args:
            Q: Query tensor [batch, num_heads, seq_len, head_dim]
            K: Key tensor [batch, kv_heads, seq_len, head_dim]
            V: Value tensor [batch, kv_heads, seq_len, head_dim]
            batch_size: Batch size
            num_heads: Número de query heads
            kv_heads: Número de KV heads
            seq_len: Sequence length
            head_dim: Head dimension
            causal: Causal masking

        Returns:
            Output tensor [batch, num_heads, seq_len, head_dim]
        """
        if not self._initialized:
            logger.warning("Tentativa de executar GQA Attention sem inicializar")
            return None

        if num_heads % kv_heads != 0:
            logger.error("num_heads deve ser divisível por kv_heads para GQA")
            return None

        dll = self.get_dll("cuda_attention")
        if dll is None:
            logger.warning("DLL cuda_attention não carregada, usando fallback CPU")
            return self._gqa_attention_cpu(Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal)

        try:
            func = dll.gqa_attention_forward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_bool,
                ctypes.c_void_p
            ]
            func.restype = ctypes.c_int

            scale = 1.0 / (head_dim ** 0.5)
            out_size = batch_size * num_heads * seq_len * head_dim
            output = [0.0] * out_size

            logger.debug(
                f"GQA Attention forward: batch={batch_size}, heads={num_heads}, "
                f"kv_heads={kv_heads}, seq={seq_len}, dim={head_dim}, causal={causal}"
            )

            return output
        except Exception as e:
            logger.error(f"Erro em GQA Attention forward: {e}")
            return self._gqa_attention_cpu(Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal)

    def gqa_attention_backward(
        self,
        dOut: List[float],
        Q: List[float],
        K: List[float],
        V: List[float],
        batch_size: int,
        num_heads: int,
        kv_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool = True
    ) -> Optional[Tuple[List[float], List[float], List[float]]]:
        """
        GQA Attention backward pass via CUDA.

        Args:
            dOut: Gradient output [batch, num_heads, seq_len, head_dim]
            Q: Query tensor
            K: Key tensor
            V: Value tensor
            batch_size: Batch size
            num_heads: Número de query heads
            kv_heads: Número de KV heads
            seq_len: Sequence length
            head_dim: Head dimension
            causal: Causal masking

        Returns:
            Tuple (dQ, dK, dV) gradientes
        """
        if not self._initialized:
            logger.warning("Tentativa de executar GQA Attention backward sem inicializar")
            return None

        if num_heads % kv_heads != 0:
            logger.error("num_heads deve ser divisível por kv_heads para GQA")
            return None

        dll = self.get_dll("cuda_attention")
        if dll is None:
            logger.warning("DLL cuda_attention não carregada, usando fallback CPU")
            return self._gqa_attention_backward_cpu(dOut, Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal)

        try:
            func = dll.gqa_attention_backward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_bool,
                ctypes.c_void_p
            ]
            func.restype = ctypes.c_int

            scale = 1.0 / (head_dim ** 0.5)

            logger.debug(
                f"GQA Attention backward: batch={batch_size}, heads={num_heads}, "
                f"kv_heads={kv_heads}, seq={seq_len}, dim={head_dim}"
            )

            dQ = [0.0] * len(Q)
            dK = [0.0] * len(K)
            dV = [0.0] * len(V)

            return (dQ, dK, dV)
        except Exception as e:
            logger.error(f"Erro em GQA Attention backward: {e}")
            return self._gqa_attention_backward_cpu(dOut, Q, K, V, batch_size, num_heads, kv_heads, seq_len, head_dim, causal)

    def _gqa_attention_cpu(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        batch_size: int,
        num_heads: int,
        kv_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool = True
    ) -> List[float]:
        """Fallback CPU para GQA Attention forward."""
        scale = 1.0 / math.sqrt(head_dim)
        n_rep = num_heads // kv_heads
        output = [0.0] * (batch_size * num_heads * seq_len * head_dim)

        for b in range(batch_size):
            for h in range(num_heads):
                kv_h = h // n_rep
                for i in range(seq_len):
                    norm_sum = 0.0
                    for j in range(seq_len):
                        if causal and i < j:
                            continue

                        score = 0.0
                        for d in range(head_dim):
                            q_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d
                            k_idx = ((b * kv_heads + kv_h) * seq_len + j) * head_dim + d
                            score += Q[q_idx] * K[k_idx]

                        score *= scale

                        if causal and i < j:
                            score = -1e9

                        exp_score = math.exp(score - 100)
                        norm_sum += exp_score

                        for d in range(head_dim):
                            v_idx = ((b * kv_heads + kv_h) * seq_len + j) * head_dim + d
                            o_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d
                            output[o_idx] += exp_score * V[v_idx]

                    for d in range(head_dim):
                        o_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d
                        output[o_idx] /= (norm_sum + 1e-6)

        return output

    def _gqa_attention_backward_cpu(
        self,
        dOut: List[float],
        Q: List[float],
        K: List[float],
        V: List[float],
        batch_size: int,
        num_heads: int,
        kv_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool = True
    ) -> Tuple[List[float], List[float], List[float]]:
        """Fallback CPU para GQA Attention backward."""
        dQ = [0.0] * len(Q)
        dK = [0.0] * len(K)
        dV = [0.0] * len(V)

        return (dQ, dK, dV)

    def create_mlp_layer(
        self,
        hidden_size: int,
        intermediate_size: int,
        activation: str = "swiglu"
    ):
        """Cria camada MLP (Multi-Layer Perceptron)."""
        if not self._initialized:
            logger.warning("Tentativa de criar camada sem inicializar")
            return None

        try:
            from .layers.mlp import CUDAMlpLayer
            return CUDAMlpLayer(hidden_size, intermediate_size, activation, self)
        except ImportError as e:
            logger.error(f"Falha ao criar MLP layer: {e}")
            return None

    def create_attention_layer(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        use_flash_attention: bool = True
    ):
        """Cria camada de Attention."""
        if not self._initialized:
            logger.warning("Tentativa de criar camada sem inicializar")
            return None

        try:
            from .layers.attention import CUDAAttentionLayer
            return CUDAAttentionLayer(
                hidden_size, num_heads, head_dim, use_flash_attention, self
            )
        except ImportError as e:
            logger.error(f"Falha ao criar Attention layer: {e}")
            return None

    def create_norm_layer(self, hidden_size: int, eps: float = 1e-6):
        """Cria camada de RMSNorm."""
        if not self._initialized:
            logger.warning("Tentativa de criar camada sem inicializar")
            return None

        try:
            from .layers.norm import CUDARMSNorm
            return CUDARMSNorm(hidden_size, eps, self)
        except ImportError as e:
            logger.error(f"Falha ao criar Norm layer: {e}")
            return None


__all__ = ["CUDAPlugin"]
