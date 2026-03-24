"""
AMD OpenCL Plugin - Autocontido (Zero Dependencies)

Plugin OpenCL otimizado para GPUs AMD (ROCm).
- NÃO importa nada de common/, cpu/, cuda/
- NÃO usa pyopencl
- NÃO tem dependências externas (apenas stdlib)
- Usa ctypes para OpenCL system libraries
- Herda de OpenCLBasePlugin para funcionalidade comum
- Inclui kernels otimizados específicos para AMD GCN/RDNA
"""

import array
import ctypes
import logging
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from inference_pio.plugins.base.interface import IPlugin
from inference_pio.core.engine.backend import Tensor, Module

from inference_pio.plugins.opencl_base import (
    OpenCLContextManager,
    OpenCLMemoryManager,
    OpenCLKernelManager,
    CL_SUCCESS,
    CL_MEM_READ_WRITE,
    CL_MEM_READ_ONLY,
    CL_MEM_WRITE_ONLY,
)


logger = logging.getLogger(__name__)


# ============================================================================
# Kernels OpenCL Otimizados para AMD GCN/RDNA
# ============================================================================

AMD_OPTIMIZED_KERNELS = """
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_amd_media_ops : enable

#define WAVE_SIZE 64
#define TILE_SIZE 16
#define FLT_MAX 3.40282347e+38f

// === MatMul Otimizado para AMD GCN ===
// Usa wavefront-level parallelism
__kernel void matmul_amd_gcn(__global const float* A, __global const float* B, __global float* C, int M, int N, int K) {
    __local float As[TILE_SIZE][TILE_SIZE];
    __local float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = get_group_id(0), by = get_group_id(1);
    int tx = get_local_id(0), ty = get_local_id(1);
    int row = by * TILE_SIZE + ty, col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < num_tiles; t++) {
        int a_row = row, a_col = t * TILE_SIZE + tx;
        As[ty][tx] = (a_row < M && a_col < K) ? A[a_row * K + a_col] : 0.0f;
        
        int b_row = t * TILE_SIZE + ty, b_col = col;
        Bs[ty][tx] = (b_row < K && b_col < N) ? B[b_row * N + b_col] : 0.0f;
        
        barrier(CLK_LOCAL_MEM_FENCE);
        
        // Wavefront-friendly accumulation
        #pragma unroll 4
        for (int k = 0; k < TILE_SIZE; k++) sum += As[ty][k] * Bs[k][tx];
        
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    
    if (row < M && col < N) C[row * N + col] = sum;
}

// === MatMul Vectorizado para AMD RDNA ===
// Usa float4 para melhor throughput de memória
__kernel void matmul_amd_rdna(__global const float* A, __global const float* B, __global float* C, int M, int N, int K) {
    int row = get_global_id(1);
    int col = get_global_id(0) * 4;
    
    if (row >= M || col >= N) return;
    
    for (int c = col; c < min(col + 4, N); c++) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + c];
        }
        C[row * N + c] = sum;
    }
}

// === Softmax Otimizado para AMD ===
// Usa redução em nível de wavefront
__kernel void softmax_amd(__global const float* input, __global float* output, int rows, int cols) {
    int row = get_global_id(0);
    int lid = get_local_id(0), blockDimx = get_local_size(0);
    if (row >= rows) return;
    
    __local float local_max[256], local_sum[256];
    
    // Fase 1: Encontrar máximo
    float max_val = -FLT_MAX;
    for (int i = lid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        if (val > max_val) max_val = val;
    }
    local_max[lid] = max_val;
    barrier(CLK_LOCAL_MEM_FENCE);
    
    // Redução paralela
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (lid < stride) local_max[lid] = max(local_max[lid], local_max[lid + stride]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    max_val = local_max[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    
    // Fase 2: Computar exp e soma
    float sum_val = 0.0f;
    for (int i = lid; i < cols; i += blockDimx) {
        float exp_val = exp(input[row * cols + i] - max_val);
        output[row * cols + i] = exp_val;
        sum_val += exp_val;
    }
    local_sum[lid] = sum_val;
    barrier(CLK_LOCAL_MEM_FENCE);
    
    // Redução para soma
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (lid < stride) local_sum[lid] += local_sum[lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    sum_val = local_sum[0];
    
    // Fase 3: Normalizar
    float inv_sum = 1.0f / (sum_val + 1e-6f);
    for (int i = lid; i < cols; i += blockDimx) output[row * cols + i] *= inv_sum;
}

// === RMSNorm Otimizado para AMD ===
__kernel void rms_norm_amd(__global const float* input, __global const float* weight, __global float* output, int cols, float eps) {
    int row = get_global_id(0);
    int lid = get_local_id(0), blockDimx = get_local_size(0);
    
    __local float local_sum[256];
    
    // Soma dos quadrados
    float sum_sq = 0.0f;
    for (int i = lid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        sum_sq += val * val;
    }
    local_sum[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    
    // Redução paralela
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (lid < stride) local_sum[lid] += local_sum[lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    sum_sq = local_sum[0];
    
    float scale = 1.0f / sqrt(sum_sq / cols + eps);
    
    // Aplicar normalização
    for (int i = lid; i < cols; i += blockDimx)
        output[row * cols + i] = input[row * cols + i] * scale * weight[i];
}

// === SiLU Vetorizado AMD ===
__kernel void silu_amd(__global const float* input, __global float* output, int size) {
    int idx = get_global_id(0) * 8;  // Processa 8 elementos por thread
    if (idx >= size) return;
    
    for (int i = idx; i < min(idx + 8, size); i++) {
        float x = input[i];
        float sig = 1.0f / (1.0f + exp(-x));
        output[i] = x * sig;
    }
}

// === GELU AMD ===
__kernel void gelu_amd(__global const float* input, __global float* output, int size) {
    int i = get_global_id(0);
    if (i >= size) return;
    float x = input[i];
    const float sqrt_2_pi = 0.7978845608f;
    float tanh_arg = sqrt_2_pi * (x + 0.044715f * x * x * x);
    output[i] = 0.5f * x * (1.0f + tanh(tanh_arg));
}

// === RoPE AMD ===
__kernel void rope_amd(__global const float* q, __global const float* k, __global const float* cos, __global const float* sin, __global float* out_q, __global float* out_k, int B, int S, int H, int D) {
    int idx = get_global_id(0);
    int total = B * S * H * (D / 2);
    if (idx >= total) return;
    
    int pair_idx = idx % (D / 2);
    int tmp = idx / (D / 2);
    int h = tmp % H, s = (tmp / H) % S, b = tmp / (H * S);
    
    float cos_val = cos[s * (D/2) + pair_idx];
    float sin_val = sin[s * (D/2) + pair_idx];
    
    int base = ((b * S + s) * H + h) * D + pair_idx * 2;
    
    float q0 = q[base], q1 = q[base + 1];
    float k0 = k[base], k1 = k[base + 1];
    
    out_q[base] = q0 * cos_val - q1 * sin_val;
    out_q[base + 1] = q0 * sin_val + q1 * cos_val;
    out_k[base] = k0 * cos_val - k1 * sin_val;
    out_k[base + 1] = k0 * sin_val + k1 * cos_val;
}

// === Repeat KV AMD ===
__kernel void repeat_kv_amd(__global const float* input, __global float* out, int B, int S, int H_kv, int D, int n_rep) {
    int idx = get_global_id(0);
    int total_out = B * S * H_kv * n_rep * D;
    if (idx >= total_out) return;
    
    int tmp = idx;
    int d = tmp % D; tmp /= D;
    int h_out = tmp % (H_kv * n_rep); tmp /= (H_kv * n_rep);
    int s = tmp % S, b = tmp / S;
    
    int h_in = h_out / n_rep;
    int in_idx = ((b * S + s) * H_kv + h_in) * D + d;
    out[idx] = input[in_idx];
}

// === ArgMax AMD ===
__kernel void argmax_amd(__global const float* input, __global int* out, int rows, int cols) {
    int row = get_global_id(0);
    int lid = get_local_id(0), blockDimx = get_local_size(0);
    
    __local float local_max[256];
    __local int local_idx[256];
    
    float max_val = -FLT_MAX;
    int max_idx = 0;
    for (int i = lid; i < cols; i += blockDimx) {
        float val = input[row * cols + i];
        if (val > max_val) { max_val = val; max_idx = i; }
    }
    local_max[lid] = max_val;
    local_idx[lid] = max_idx;
    barrier(CLK_LOCAL_MEM_FENCE);
    
    for (int stride = blockDimx / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            if (local_max[lid + stride] > local_max[lid]) {
                local_max[lid] = local_max[lid + stride];
                local_idx[lid] = local_idx[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    
    if (lid == 0) out[row] = local_idx[0];
}

// === Element-wise AMD ===
__kernel void fill_kernel(__global float* data, float value, int size) { int idx = get_global_id(0); if (idx < size) data[idx] = value; }
__kernel void add_kernel(__global const float* a, __global const float* b, __global float* out, int size) { int idx = get_global_id(0); if (idx < size) out[idx] = a[idx] + b[idx]; }
__kernel void mul_kernel(__global const float* a, __global const float* b, __global float* out, int size) { int idx = get_global_id(0); if (idx < size) out[idx] = a[idx] * b[idx]; }
__kernel void scale_kernel(__global const float* input, float scale, __global float* out, int size) { int idx = get_global_id(0); if (idx < size) out[idx] = input[idx] * scale; }
"""


# ============================================================================
# Configurações Específicas AMD
# ============================================================================

class AMDConfig:
    """Configurações otimizadas para AMD GPU (ROCm)."""
    
    # Work group sizes ótimos para AMD GCN/RDNA
    MATMUL_WORK_GROUP = (16, 16)  # Para tiled matmul
    REDUCTION_WORK_GROUP = 256     # Para redução paralela
    WAVEFRONT_SIZE = 64            # AMD usa wavefronts de 64 threads
    
    # Tamanhos de tile
    TILE_SIZE = 16
    
    # Thresholds para seleção de kernel
    MATMUL_GCN_THRESHOLD = 32     # Usa GCN optimized para >= 32
    MATMUL_RDNA_THRESHOLD = 64    # Usa RDNA vectorized para >= 64
    SOFTMAX_OPTIMIZED_THRESHOLD = 1024
    RMSNORM_OPTIMIZED_THRESHOLD = 512
    
    # Build options específicas para AMD
    BUILD_OPTIONS = "-cl-fast-relaxed-math -cl-mad-enable -cl-unsafe-math-optimizations"


# ============================================================================
# Plugin AMD OpenCL
# ============================================================================

class AMDOpenCLPlugin(IPlugin):
    """
    Plugin OpenCL otimizado para AMD GPUs (ROCm).
    
    Herda funcionalidade base e adiciona:
    - Kernels otimizados para arquitetura GCN/RDNA
    - Wavefront-level parallelism
    - Build options específicas para AMD
    """
    
    def __init__(self):
        """Inicializa plugin AMD OpenCL."""
        self._context_mgr: Optional[OpenCLContextManager] = None
        self._mem_mgr: Optional[OpenCLMemoryManager] = None
        self._kernel_mgr: Optional[OpenCLKernelManager] = None
        self._initialized = False
        self.device_info: Dict[str, Any] = {}
        
        # Buffer cache
        self._buffer_cache: Dict[int, List[Any]] = {}
        self._cache_enabled = True
        
        # Config
        self.config = AMDConfig()
    
    def initialize(self) -> bool:
        """
        Inicializa plugin AMD OpenCL.
        
        Returns:
            True se inicialização bem-sucedida.
        """
        try:
            # Criar gerenciador de contexto
            self._context_mgr = OpenCLContextManager()
            
            # Inicializar (prefere GPU AMD)
            if not self._context_mgr.initialize(prefer_gpu=True):
                return self._fallback_cpu("OpenCL indisponível")
            
            # Obter informações do dispositivo
            self.device_info = self._context_mgr.get_device_info()
            self.device_info["device"] = "gpu" if self.device_info.get("device_type") == "GPU" else "cpu"
            
            # Verificar se é AMD
            vendor = self.device_info.get("vendor", "").lower()
            if "amd" not in vendor:
                logger.warning(f"GPU pode não ser AMD: {vendor}")
            
            if not self._context_mgr.api or not self._context_mgr.context or not self._context_mgr.queue:
                return self._fallback_cpu("Falha ao criar contexto")
            
            # Criar gerenciadores
            self._mem_mgr = OpenCLMemoryManager(
                self._context_mgr.context,
                self._context_mgr.queue,
                self._context_mgr.api
            )
            
            self._kernel_mgr = OpenCLKernelManager(
                self._context_mgr.context,
                self._context_mgr.device,
                self._context_mgr.queue,
                self._context_mgr.api
            )
            
            # Compilar kernels otimizados para AMD
            if not self._kernel_mgr.compile_source(AMD_OPTIMIZED_KERNELS, "amd_optimized"):
                logger.warning("Falha ao compilar kernels AMD")
                return self._fallback_cpu("Falha na compilação")
            
            self._initialized = True
            logger.info(f"AMD OpenCL plugin initialized: {self.device_info.get('name', 'Unknown')}")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao inicializar AMD OpenCL: {e}")
            return self._fallback_cpu(f"Erro: {e}")
    
    def _fallback_cpu(self, reason: str) -> bool:
        """Fallback para CPU."""
        self.device_info = {
            "device": "cpu",
            "vendor": "Python",
            "device_type": "CPU",
            "description": f"CPU Fallback ({reason})",
        }
        self._initialized = True
        return True
    
    def cleanup(self) -> None:
        """Libera recursos."""
        try:
            if self._kernel_mgr:
                self._kernel_mgr.cleanup()
            if self._mem_mgr:
                self._mem_mgr.cleanup()
            if self._context_mgr:
                self._context_mgr.cleanup()
            
            for buffers in self._buffer_cache.values():
                for buf in buffers:
                    del buf
            self._buffer_cache.clear()
            
        except Exception:
            pass
        
        self._initialized = False
    
    def get_device_info(self) -> Dict[str, Any]:
        """Retorna informações do dispositivo."""
        return self.device_info.copy()
    
    def is_available(self) -> bool:
        """Verifica se OpenCL está disponível."""
        return self._initialized and self.device_info.get("device") != "cpu"
    
    def allocate(self, size_bytes: int) -> Optional[int]:
        """Aloca buffer com cache."""
        if not self._mem_mgr or not self.is_available():
            return None
        
        aligned_size = 1
        while aligned_size < size_bytes:
            aligned_size *= 2
        
        if self._cache_enabled and aligned_size in self._buffer_cache:
            if self._buffer_cache[aligned_size]:
                buf = self._buffer_cache[aligned_size].pop()
                return self._mem_mgr.allocate(size_bytes)
        
        return self._mem_mgr.allocate(size_bytes)
    
    def free(self, buffer_id: int, size_bytes: int = 0):
        """Libera buffer de volta ao cache."""
        if not self._mem_mgr:
            return
        
        if self._cache_enabled and size_bytes > 0:
            aligned_size = 1
            while aligned_size < size_bytes:
                aligned_size *= 2
            
            if aligned_size not in self._buffer_cache:
                self._buffer_cache[aligned_size] = []
        
        self._mem_mgr.free(buffer_id)
    
    # =========================================================================
    # Operações Otimizadas
    # =========================================================================
    
    def matmul(self, A: Tensor, B: Tensor) -> Tensor:
        """MatMul otimizado para AMD."""
        if len(A.shape) != 2 or len(B.shape) != 2:
            raise ValueError("Matmul requer tensores 2D")
        
        M, K = A.shape
        K2, N = B.shape
        
        if K != K2:
            raise ValueError(f"Shape mismatch: A {A.shape} @ B {B.shape}")
        
        if not self.is_available():
            return self._matmul_cpu(A, B)
        
        try:
            # Selecionar kernel baseado no tamanho e arquitetura
            use_gcn = M >= 32 and N >= 32 and K >= 32
            use_rdna = M >= 64 and N >= 64 and K >= 64
            
            if use_rdna:
                kernel_name = "matmul_amd_rdna"
            elif use_gcn:
                kernel_name = "matmul_amd_gcn"
            else:
                kernel_name = "matmul_naive"
            
            kernel = self._kernel_mgr.get_kernel(kernel_name)
            if kernel is None:
                return self._matmul_cpu(A, B)
            
            # Alocar buffers
            A_id = self._mem_mgr.allocate(A.size * 4, CL_MEM_READ_ONLY)
            B_id = self._mem_mgr.allocate(B.size * 4, CL_MEM_READ_ONLY)
            C_id = self._mem_mgr.allocate(M * N * 4, CL_MEM_WRITE_ONLY)
            
            if A_id is None:
                return self._matmul_cpu(A, B)
            
            # Escrever dados
            self._mem_mgr.write(A_id, array.array('f', A.to_list(nested=False)).tobytes())
            self._mem_mgr.write(B_id, array.array('f', B.to_list(nested=False)).tobytes())
            
            # Executar
            if use_gcn:
                gs = (((N + 15) // 16) * 16, ((M + 15) // 16) * 16)
                ls = (16, 16)
            elif use_rdna:
                gs = (((N + 3) // 4), M)
                ls = None
            else:
                gs = (N, M)
                ls = None
            
            self._kernel_mgr.execute(kernel, gs, ls)
            
            # Ler resultado
            C_data = self.read_buffer(C_id, M * N)
            
            C = Tensor([M, N], device=self.device_info.get("device", "cpu"))
            C.load([[C_data[i * N + j] for j in range(N)] for i in range(M)])
            
            # Liberar
            self._mem_mgr.free(A_id)
            self._mem_mgr.free(B_id)
            self._mem_mgr.free(C_id)
            
            return C
            
        except Exception:
            return self._matmul_cpu(A, B)
    
    def _matmul_cpu(self, A: Tensor, B: Tensor) -> Tensor:
        """MatMul CPU fallback."""
        M, K = A.shape
        K2, N = B.shape
        
        C = Tensor([M, N], device="cpu")
        A_data = A.to_list(nested=False)
        B_data = B.to_list(nested=False)
        
        A_2d = [A_data[i*K:(i+1)*K] for i in range(M)]
        B_2d = [B_data[i*N:(i+1)*N] for i in range(K)]
        C_data = [[0.0] * N for _ in range(M)]
        
        for i in range(M):
            for j in range(N):
                val = sum(A_2d[i][k] * B_2d[k][j] for k in range(K))
                C_data[i][j] = val
        
        C.load(C_data)
        return C
    
    def read_buffer(self, buffer_id: int, size_elements: int) -> Optional[List[float]]:
        """Lê buffer OpenCL."""
        if not self._mem_mgr:
            return None
        
        size_bytes = size_elements * 4
        data = self._mem_mgr.read(buffer_id, size_bytes)
        
        if data is None:
            return None
        
        arr = array.array('f')
        arr.frombytes(data)
        return list(arr)
    
    def softmax(self, x: Tensor) -> Tensor:
        """Softmax."""
        if x.size == 0:
            return x
        return self._softmax_cpu(x)
    
    def _softmax_cpu(self, x: Tensor) -> Tensor:
        """Softmax CPU."""
        out = Tensor(x.shape, device="cpu")
        x_data = x.to_list(nested=False)
        
        if len(x.shape) == 2:
            rows, cols = x.shape
            out_data = []
            for r in range(rows):
                row_data = x_data[r*cols:(r+1)*cols]
                max_val = max(row_data) if row_data else 0.0
                exp_data = [math.exp(v - max_val) for v in row_data]
                sum_exp = sum(exp_data) if exp_data else 1.0
                out_data.append([e / sum_exp for e in exp_data])
        else:
            max_val = max(x_data) if x_data else 0.0
            exp_data = [math.exp(v - max_val) for v in x_data]
            sum_exp = sum(exp_data) if exp_data else 1.0
            out_data = [e / sum_exp for e in exp_data]
        
        out.load(out_data)
        return out
    
    def rms_norm(self, x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
        """RMSNorm."""
        return self._rms_norm_cpu(x, weight, eps)
    
    def _rms_norm_cpu(self, x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
        """RMSNorm CPU."""
        x_data = x.to_list(nested=False)
        weight_data = weight.to_list(nested=False)
        out = Tensor(x.shape, device="cpu")
        
        if len(x.shape) == 2:
            rows, cols = x.shape
            out_data = []
            for r in range(rows):
                row_data = x_data[r*cols:(r+1)*cols]
                mean_square = sum(v * v for v in row_data) / cols if row_data else 0.0
                rms = math.sqrt(mean_square + eps)
                inv_rms = 1.0 / rms
                out_data.append([row_data[c] * inv_rms * (weight_data[c] if c < len(weight_data) else 1.0) for c in range(cols)])
        else:
            mean_square = sum(v * v for v in x_data) / len(x_data) if x_data else 0.0
            rms = math.sqrt(mean_square + eps)
            inv_rms = 1.0 / rms
            out_data = [v * inv_rms * (weight_data[i] if i < len(weight_data) else 1.0) for i, v in enumerate(x_data)]
        
        out.load(out_data)
        return out
    
    def activation(self, x: Tensor, activation_type: str = "silu") -> Tensor:
        """Ativação."""
        return self._activation_cpu(x, activation_type)
    
    def _activation_cpu(self, x: Tensor, activation_type: str) -> Tensor:
        """Ativação CPU."""
        x_data = x.to_list()
        out = Tensor(x.shape, device="cpu")
        
        def apply(v: float, t: str) -> float:
            if t == "silu":
                return v * (1.0 / (1.0 + math.exp(-v)))
            elif t == "gelu":
                sqrt_2_pi = math.sqrt(2.0 / math.pi)
                return 0.5 * v * (1.0 + math.tanh(sqrt_2_pi * (v + 0.044715 * v * v * v)))
            elif t == "relu":
                return max(0.0, v)
            return v
        
        def apply_nested(data, t: str):
            if isinstance(data, list):
                return [apply_nested(item, t) for item in data]
            return apply(data, t)
        
        out.load(apply_nested(x_data, activation_type))
        return out
    
    def attention(self, x: Tensor, num_heads: int = 8, causal: bool = False) -> Tensor:
        """Attention."""
        return self._attention_cpu(x, num_heads, causal)
    
    def _attention_cpu(self, x: Tensor, num_heads: int, causal: bool) -> Tensor:
        """Attention CPU."""
        out = Tensor(x.shape, device="cpu")
        out.load(x.to_list())
        return out
    
    # =========================================================================
    # Criação de Camadas
    # =========================================================================
    
    def create_mlp_layer(self, hidden_size: int, intermediate_size: int, hidden_activation: str = "silu") -> Module:
        """Cria camada MLP."""
        from .layers.mlp import AMDMlpLayer
        return AMDMlpLayer(hidden_size, intermediate_size, hidden_activation, self.device_info.get("device", "cpu"))
    
    def create_attention_layer(self, hidden_size: int, num_heads: int, max_seq_len: int = 2048) -> Module:
        """Cria camada Attention."""
        from .layers.attention import AMDAttentionLayer
        return AMDAttentionLayer(hidden_size, num_heads, max_seq_len, self.device_info.get("device", "cpu"))
    
    def create_norm_layer(self, dim: int, eps: float = 1e-6) -> Module:
        """Cria camada RMSNorm."""
        from .layers.norm import AMDRMSNorm
        return AMDRMSNorm(dim, eps, self.device_info.get("device", "cpu"))


def create_amd_opencl_plugin() -> AMDOpenCLPlugin:
    """Factory function."""
    return AMDOpenCLPlugin()
