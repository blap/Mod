"""
=============================================================================
CUSTOM CUDA KERNELS - PYTHON WRAPPERS
=============================================================================

Wrappers Python para os kernels CUDA customizados usando ctypes.
100% código próprio - ZERO dependências externas além de ctypes.

Wrappers implementados:
1. flash_attention() - Auto-detect V1/V2/V3
2. tiled_matmul() - Com opção de tensor cores
3. conv2d_optimized() - Auto-detect direto vs im2col
4. rms_norm_optimized() - RMSNorm acelerado

Autor: Custom Implementation

Note: Usa ctypes para array operations em CUDA wrappers.
=============================================================================
"""

import ctypes
import os
from typing import List, Optional, Tuple

# =============================================================================
# ARRAY UTILITIES (NUMPY-FREE)
# =============================================================================


def array_to_ctypes_array(arr, dtype=ctypes.c_float):
    """Converter lista ou array para ctypes array."""
    if hasattr(arr, "ctypes"):
        # Já é um array numpy
        return arr.ctypes.data_as(ctypes.POINTER(dtype))
    elif isinstance(arr, list):
        # Lista flat
        flat = arr
        return (dtype * len(flat))(*flat)
    elif hasattr(arr, "to_list"):
        # Tensor customizado
        flat = arr.to_list()
        return (dtype * len(flat))(*flat)
    else:
        raise ValueError(f"Unsupported array type: {type(arr)}")


def get_shape(arr) -> Tuple[int, ...]:
    """Obter shape de lista ou array."""
    if hasattr(arr, "shape"):
        return tuple(arr.shape)
    elif isinstance(arr, list):
        shape = []
        current = arr
        while isinstance(current, list):
            shape.append(len(current))
            current = current[0] if current else 0
        return tuple(shape)
    else:
        raise ValueError(f"Cannot get shape of {type(arr)}")


def zeros_flat(size: int) -> List[float]:
    """Createsr lista de zeros."""
    return [0.0] * size


# =============================================================================
# CONFIGURAÇÕES GERAIS
# =============================================================================

# Caminho para as DLLs compiladas
DLL_DIR = os.path.dirname(os.path.abspath(__file__))
CUDA_PLUGIN_DIR = os.path.dirname(DLL_DIR)

# Nomes das DLLs
DLL_NAMES = {
    "tiled_matmul": "libtiled_matmul_custom.dll",
    "flash_attention_v1": "libflash_attention_v1.dll",
    "flash_attention_v2": "libflash_attention_v2.dll",
    "flash_attention_v3": "libflash_attention_v3.dll",
    # DLLs integradas otimizadas (prioridade)
    "flash_attention_v1_integrated": "flash_attention_v1_integrated.dll",
    "flash_attention_v2_integrated": "flash_attention_v2_integrated.dll",
    "flash_attention_v3_integrated": "flash_attention_v3_integrated.dll",
    "conv2d": "libconv2d_custom.dll",
    "normalization": "libnormalization_custom.dll",
}


# =============================================================================
# CLASSE BASE PARA CARREGAMENTO DE DLLS
# =============================================================================


class CudaLibrary:
    """Classe base para carregar e gerenciar bibliotecas CUDA."""

    def __init__(self, dll_name: str):
        self.dll_path = self._find_dll(dll_name)
        self.dll = None
        self.loaded = False

    def _find_dll(self, dll_name: str) -> Optional[str]:
        """Procurar DLL em vários diretórios."""
        search_paths = [
            DLL_DIR,
            CUDA_PLUGIN_DIR,
            os.path.join(CUDA_PLUGIN_DIR, "bin"),
            os.path.join(CUDA_PLUGIN_DIR, "build"),
            os.getcwd(),
        ]

        for path in search_paths:
            full_path = os.path.join(path, dll_name)
            if os.path.exists(full_path):
                return full_path

        return None

    def load(self) -> bool:
        """Carregar a DLL."""
        if self.dll_path is None:
            return False

        try:
            self.dll = ctypes.CDLL(self.dll_path)
            self.loaded = True
            return True
        except OSError as e:
            print(f"Failed to load {self.dll_path}: {e}")
            return False

    def is_available(self) -> bool:
        """Checksr se a biblioteca está disponível."""
        return self.loaded and self.dll is not None


# =============================================================================
# WRAPPER PARA TILED MATRIX MULTIPLICATION
# =============================================================================


class TiledMatMulWrapper:
    """Wrapper para kernels de Tiled Matrix Multiplication."""

    def __init__(self):
        self.lib = CudaLibrary(DLL_NAMES["tiled_matmul"])
        self.lib.load()
        self._setup_functions()

    def _setup_functions(self):
        """Configuresr funções da DLL."""
        if not self.lib.is_available():
            return

        # tiled_matmul
        self.lib.tiled_matmul.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.tiled_matmul.restype = ctypes.c_int

        # tiled_matmul_transposed
        self.lib.tiled_matmul_transposed.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.tiled_matmul_transposed.restype = ctypes.c_int

        # tensor_core_matmul
        self.lib.tensor_core_matmul.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.tensor_core_matmul.restype = ctypes.c_int

        # batched_tiled_matmul
        self.lib.batched_tiled_matmul.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.batched_tiled_matmul.restype = ctypes.c_int

        # Funções auxiliares
        self.lib.cuda_matrix_alloc.argtypes = [ctypes.c_int, ctypes.c_int]
        self.lib.cuda_matrix_alloc.restype = ctypes.POINTER(ctypes.c_float)

        self.lib.cuda_matrix_free.argtypes = [ctypes.POINTER(ctypes.c_float)]
        self.lib.cuda_matrix_free.restype = None

        self.lib.cuda_sync.argtypes = []
        self.lib.cuda_sync.restype = ctypes.c_int

    def matmul(self, A, B, use_tensor_cores: bool = False, transposed: bool = False):
        """
        Executesr multiplicação de matrizes.

        Args:
            A: Matriz A [M, K] - lista, array ou tensor
            B: Matriz B [K, N] ou [N, K] se transposed=True
            use_tensor_cores: Usar Tensor Cores se disponível
            transposed: B já está transposto

        Returns:
            Matriz C [M, N] como lista flat
        """
        if not self.lib.is_available():
            raise RuntimeError("Tiled MatMul library not available")

        # Obter dimensões
        shape_A = get_shape(A)
        shape_B = get_shape(B)

        if len(shape_A) != 2 or len(shape_B) != 2:
            raise ValueError("A and B must be 2D matrices")

        M, K = shape_A
        K2, N = shape_B if not transposed else (shape_B[1], shape_B[0])

        if K != K2:
            raise ValueError(f"Dimension mismatch: A has {K} cols, B has {K2} rows")

        # Allocatesr output como lista flat
        C = zeros_flat(M * N)
        C_ptr = array_to_ctypes_array(C)
        A_ptr = array_to_ctypes_array(A)
        B_ptr = array_to_ctypes_array(B)

        # Escolher kernel
        if use_tensor_cores:
            result = self.lib.tensor_core_matmul(A_ptr, B_ptr, C_ptr, M, K, N, None)
        elif transposed:
            result = self.lib.tiled_matmul_transposed(A_ptr, B_ptr, C_ptr, M, K, N, None)
        else:
            result = self.lib.tiled_matmul(A_ptr, B_ptr, C_ptr, M, K, N, None)

        if result != 0:
            raise RuntimeError("MatMul kernel failed")

        self.lib.cuda_sync()

        return C

    def batched_matmul(self, A, B):
        """
        Executesr multiplicação de matrizes em batch.

        Args:
            A: Batch de matrizes [batch, M, K]
            B: Batch de matrizes [batch, K, N]

        Returns:
            Batch de matrizes [batch, M, N] como lista flat
        """
        if not self.lib.is_available():
            raise RuntimeError("Tiled MatMul library not available")

        shape_A = get_shape(A)
        shape_B = get_shape(B)

        if len(shape_A) != 3 or len(shape_B) != 3:
            raise ValueError("A and B must be 3D tensors [batch, M, K/N]")

        batch, M, K = shape_A
        batch2, K2, N = shape_B

        if batch != batch2 or K != K2:
            raise ValueError("Batch dimensions mismatch")

        # Allocatesr output como lista flat
        C = zeros_flat(batch * M * N)
        C_ptr = array_to_ctypes_array(C)
        A_ptr = array_to_ctypes_array(A)
        B_ptr = array_to_ctypes_array(B)

        result = self.lib.batched_tiled_matmul(A_ptr, B_ptr, C_ptr, batch, M, K, N, None)

        if result != 0:
            raise RuntimeError("Batched MatMul kernel failed")

        self.lib.cuda_sync()

        return C


# =============================================================================
# WRAPPER PARA FLASH ATTENTION
# =============================================================================


class FlashAttentionWrapper:
    """Wrapper para kernels de Flash Attention com auto-detect de versão."""

    def __init__(self):
        self.libs = {}
        self._load_libraries()
        self._setup_functions()
        self._detect_version()

    def _load_libraries(self):
        """Carregar todas as bibliotecas de Flash Attention."""
        # Carregar DLLs integradas primeiro (prioridade)
        for version in ["v1_integrated", "v2_integrated", "v3_integrated"]:
            key = f"flash_attention_{version}"
            if key in DLL_NAMES:
                lib = CudaLibrary(DLL_NAMES[key])
                lib.load()
                self.libs[version] = lib
        
        # Carregar DLLs legacy
        for version in ["v1", "v2", "v3"]:
            dll_name = DLL_NAMES[f"flash_attention_{version}"]
            lib = CudaLibrary(dll_name)
            lib.load()
            self.libs[version] = lib

    def _setup_functions(self):
        """Configuresr funções das DLLs."""
        # Configurar funções para DLLs integradas
        for version in ["v1_integrated", "v2_integrated", "v3_integrated"]:
            if version not in self.libs or not self.libs[version].is_available():
                continue

            lib = self.libs[version]
            # Função forward das DLLs integradas
            func_name = f"flash_attention_{version.replace('_integrated', '')}_integrated_forward"
            try:
                getattr(lib.dll, func_name).argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_bool,
                    ctypes.c_void_p,
                ]
                getattr(lib.dll, func_name).restype = ctypes.c_int
            except AttributeError:
                # Fallback para nome antigo
                pass
        
        # Configurar funções para DLLs legacy
        for version, lib in self.libs.items():
            if not lib.is_available() or '_integrated' in version:
                continue

            # flash_attention_{version}
            func_name = f"flash_attention_{version}"
            getattr(lib.dll, func_name).argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_void_p,
            ]
            getattr(lib.dll, func_name).restype = ctypes.c_int

    def _detect_version(self) -> str:
        """Detectar melhor versão disponível."""
        # Prioridade: integrated > V3 > V2 > V1
        for version in ["v3_integrated", "v2_integrated", "v1_integrated", "v3", "v2", "v1"]:
            if version in self.libs and self.libs[version].is_available():
                self.best_version = version
                return version

        raise RuntimeError("No Flash Attention library available")

    def attention(self, Q, K, V, causal: bool = True, version: Optional[str] = None):
        """
        Executesr Flash Attention.

        Args:
            Q: Query tensor [batch, heads, seq_len, head_dim]
            K: Key tensor [batch, heads, seq_len, head_dim]
            V: Value tensor [batch, heads, seq_len, head_dim]
            causal: Aplicar máscara causal
            version: Versão específica ('v1', 'v2', 'v3', 'v1_integrated', etc.) ou None para auto

        Returns:
            Output tensor [batch, heads, seq_len, head_dim] como lista flat
        """
        if version is None:
            version = getattr(self, "best_version", "v1")

        lib = self.libs.get(version)
        if lib is None or not lib.is_available():
            version = self._detect_version()
            lib = self.libs[version]

        shape_Q = get_shape(Q)
        if len(shape_Q) != 4:
            raise ValueError("Q must be 4D tensor [batch, heads, seq_len, head_dim]")

        batch, num_heads, seq_len, head_dim = shape_Q

        # Allocate output as flat list
        O = zeros_flat(batch * num_heads * seq_len * head_dim)  # noqa: E741 (standard linear algebra notation)
        O_ptr = array_to_ctypes_array(O)
        Q_ptr = array_to_ctypes_array(Q)
        K_ptr = array_to_ctypes_array(K)
        V_ptr = array_to_ctypes_array(V)

        # Determinar nome da função baseado na versão
        if '_integrated' in version:
            base_version = version.replace('_integrated', '')
            func_name = f"flash_attention_{base_version}_integrated_forward"
        else:
            func_name = f"flash_attention_{version}"
        
        result = getattr(lib.dll, func_name)(
            Q_ptr, K_ptr, V_ptr, O_ptr, batch, num_heads, seq_len, head_dim, causal, None
        )

        if result != 0:
            raise RuntimeError(f"Flash Attention {version} kernel failed")

        return O


# =============================================================================
# WRAPPER PARA CONV2D OTIMIZADO
# =============================================================================


class Conv2DWrapper:
    """Wrapper para kernels de Conv2D com auto-detect de método."""

    def __init__(self):
        self.lib = CudaLibrary(DLL_NAMES["conv2d"])
        self.lib.load()
        self._setup_functions()

    def _setup_functions(self):
        """Configuresr funções da DLL."""
        if not self.lib.is_available():
            return

        # im2col
        self.lib.im2col.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.im2col.restype = ctypes.c_int

        # Setup conv2d_im2col_gemm
        self.lib.conv2d_im2col_gemm.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.conv2d_im2col_gemm.restype = ctypes.c_int
        self.lib.col2im.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.col2im.restype = ctypes.c_int

        # conv2d_direct
        self.lib.conv2d_direct.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.conv2d_direct.restype = ctypes.c_int

        # depthwise_conv2d
        self.lib.depthwise_conv2d.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.depthwise_conv2d.restype = ctypes.c_int

        # pointwise_conv2d
        self.lib.pointwise_conv2d.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.pointwise_conv2d.restype = ctypes.c_int

    def conv2d(
        self,
        input,
        weight,
        bias=None,
        stride: int = 1,
        padding: int = 0,
        use_im2col: Optional[bool] = None,
    ):
        """
        Executesr convolução 2D.

        Args:
            input: Input tensor [N, C_in, H_in, W_in]
            weight: Weight tensor [C_out, C_in, KH, KW]
            bias: Bias tensor [C_out] ou None
            stride: Stride da convolução
            padding: Padding da convolução
            use_im2col: Forçar uso de im2col+GEMM (None para auto-detect)

        Returns:
            Output tensor [N, C_out, H_out, W_out] como lista flat
        """
        if not self.lib.is_available():
            raise RuntimeError("Conv2D library not available")

        shape_in = get_shape(input)
        shape_w = get_shape(weight)

        if len(shape_in) != 4:
            raise ValueError("Input must be 4D tensor [N, C_in, H_in, W_in]")

        N, C_in, H_in, W_in = shape_in
        C_out, C_in2, KH, KW = shape_w

        if C_in != C_in2:
            raise ValueError(f"Channel mismatch: input has {C_in}, weight expects {C_in2}")

        # Calculatesr dimensões de output
        H_out = (H_in + 2 * padding - KH) // stride + 1
        W_out = (W_in + 2 * padding - KW) // stride + 1

        # Auto-detect método
        if use_im2col is None:
            use_im2col = KH * KW > 9  # > 3x3

        # Allocatesr output como lista flat
        output_size = N * C_out * H_out * W_out
        output = zeros_flat(output_size)
        output_ptr = array_to_ctypes_array(output)
        input_ptr = array_to_ctypes_array(input)
        weight_ptr = array_to_ctypes_array(weight)
        bias_ptr = array_to_ctypes_array(bias) if bias is not None else None

        if use_im2col:
            # Usar im2col+GEMM para kernels grandes
            result = self.lib.conv2d_im2col_gemm(
                input_ptr,
                weight_ptr,
                bias_ptr,
                output_ptr,
                N,
                C_in,
                H_in,
                W_in,
                C_out,
                KH,
                KW,
                stride,
                padding,
                H_out,
                W_out,
                None,
            )
        else:
            # Usar conv2d_direct para kernels pequenos
            result = self.lib.conv2d_direct(
                input_ptr,
                weight_ptr,
                bias_ptr,
                output_ptr,
                N,
                C_in,
                H_in,
                W_in,
                C_out,
                KH,
                KW,
                stride,
                padding,
                H_out,
                W_out,
                None,
            )

        if result != 0:
            raise RuntimeError("Conv2D kernel failed")

        return output

    def depthwise_conv2d(self, input, weight, bias=None, stride: int = 1, padding: int = 0):
        """
        Executesr depthwise convolution.

        Args:
            input: Input tensor [N, C, H_in, W_in]
            weight: Weight tensor [C, KH, KW]
            bias: Bias tensor [C] ou None
            stride: Stride
            padding: Padding

        Returns:
            Output tensor [N, C, H_out, W_out] como lista flat
        """
        if not self.lib.is_available():
            raise RuntimeError("Conv2D library not available")

        shape_in = get_shape(input)
        shape_w = get_shape(weight)

        N, C, H_in, W_in = shape_in
        C2, KH, KW = shape_w

        if C != C2:
            raise ValueError(f"Channel mismatch: input has {C}, weight expects {C2}")

        H_out = (H_in + 2 * padding - KH) // stride + 1
        W_out = (W_in + 2 * padding - KW) // stride + 1

        # Allocatesr output como lista flat
        output_size = N * C * H_out * W_out
        output = zeros_flat(output_size)
        output_ptr = array_to_ctypes_array(output)
        input_ptr = array_to_ctypes_array(input)
        weight_ptr = array_to_ctypes_array(weight)
        bias_ptr = array_to_ctypes_array(bias) if bias is not None else None

        result = self.lib.depthwise_conv2d(
            input_ptr,
            weight_ptr,
            bias_ptr,
            output_ptr,
            N,
            C,
            H_in,
            W_in,
            KH,
            KW,
            stride,
            padding,
            H_out,
            W_out,
            None,
        )

        if result != 0:
            raise RuntimeError("Depthwise Conv2D kernel failed")

        return output

    def pointwise_conv2d(self, input, weight, bias=None):
        """
        Executesr pointwise convolution (1x1 conv).

        Args:
            input: Input tensor [N, C_in, H, W]
            weight: Weight tensor [C_out, C_in]
            bias: Bias tensor [C_out] ou None

        Returns:
            Output tensor [N, C_out, H, W] como lista flat
        """
        if not self.lib.is_available():
            raise RuntimeError("Conv2D library not available")

        shape_in = get_shape(input)
        shape_w = get_shape(weight)

        N, C_in, H, W = shape_in
        C_out, C_in2 = shape_w

        if C_in != C_in2:
            raise ValueError("Channel mismatch")

        # Allocatesr output como lista flat
        output_size = N * C_out * H * W
        output = zeros_flat(output_size)
        output_ptr = array_to_ctypes_array(output)
        input_ptr = array_to_ctypes_array(input)
        weight_ptr = array_to_ctypes_array(weight)
        bias_ptr = array_to_ctypes_array(bias) if bias is not None else None

        result = self.lib.pointwise_conv2d(
            input_ptr, weight_ptr, bias_ptr, output_ptr, N, C_in, H, W, C_out, None
        )

        if result != 0:
            raise RuntimeError("Pointwise Conv2D kernel failed")

        return output


# =============================================================================
# WRAPPER PARA NORMALIZATION OTIMIZADO
# =============================================================================


class NormalizationWrapper:
    """Wrapper para kernels de Normalization."""

    def __init__(self):
        self.lib = CudaLibrary(DLL_NAMES["normalization"])
        self.lib.load()
        self._setup_functions()

    def _setup_functions(self):
        """Configuresr funções da DLL."""
        if not self.lib.is_available():
            return

        # rms_norm_shared
        self.lib.rms_norm_shared.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        self.lib.rms_norm_shared.restype = ctypes.c_int

        # layer_norm_shared
        self.lib.layer_norm_shared.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        self.lib.layer_norm_shared.restype = ctypes.c_int

        # fused_add_rms_norm
        self.lib.fused_add_rms_norm.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        self.lib.fused_add_rms_norm.restype = ctypes.c_int

        # fused_add_layer_norm
        self.lib.fused_add_layer_norm.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        self.lib.fused_add_layer_norm.restype = ctypes.c_int

    def rms_norm(self, input, weight, eps: float = 1e-6):
        """
        Executesr RMSNorm.

        Args:
            input: Input tensor [rows, hidden]
            weight: Weight tensor [hidden]
            eps: Epsilon para estabilidade numérica

        Returns:
            Output tensor [rows, hidden] como lista flat
        """
        if not self.lib.is_available():
            # Fallback para implementation Python puro
            return self._rms_norm_python(input, weight, eps)

        shape_in = get_shape(input)
        if len(shape_in) != 2:
            raise ValueError("Input must be 2D tensor [rows, hidden]")

        rows, hidden = shape_in
        weight_shape = get_shape(weight)
        if weight_shape[0] != hidden:
            raise ValueError(f"Weight size {weight_shape[0]} != hidden {hidden}")

        # Allocatesr output como lista flat
        output = zeros_flat(rows * hidden)
        output_ptr = array_to_ctypes_array(output)
        input_ptr = array_to_ctypes_array(input)
        weight_ptr = array_to_ctypes_array(weight)

        result = self.lib.rms_norm_shared(
            input_ptr, weight_ptr, output_ptr, rows, hidden, ctypes.c_float(eps), None
        )

        if result != 0:
            raise RuntimeError("RMSNorm kernel failed")

        return output

    def _rms_norm_python(self, input, weight, eps: float = 1e-6):
        """Fallback Python puro para RMSNorm."""
        # Assumir input como lista flat [rows*hidden]
        if isinstance(input, list):
            flat = input
        elif hasattr(input, "to_list"):
            flat = input.to_list()
        else:
            flat = list(input)

        if isinstance(weight, list):
            w = weight
        elif hasattr(weight, "to_list"):
            w = weight.to_list()
        else:
            w = list(weight)

        # Calculatesr RMSNorm em Python puro
        shape_in = get_shape(input)
        rows, hidden = shape_in if len(shape_in) == 2 else (1, len(flat))

        output = []
        for row in range(rows):
            row_start = row * hidden
            row_data = flat[row_start : row_start + hidden]
            # Calculatesr mean(x^2)
            mean_sq = sum(x * x for x in row_data) / hidden
            rms = (mean_sq + eps) ** 0.5
            # Normalizar
            for i, x in enumerate(row_data):
                output.append((x / rms) * w[i])

        return output

    def layer_norm(self, input, weight, bias, eps: float = 1e-6):
        """
        Executesr LayerNorm.

        Args:
            input: Input tensor [rows, hidden]
            weight: Weight tensor [hidden]
            bias: Bias tensor [hidden]
            eps: Epsilon

        Returns:
            Output tensor [rows, hidden] como lista flat
        """
        if not self.lib.is_available():
            return self._layer_norm_python(input, weight, bias, eps)

        shape_in = get_shape(input)
        rows, hidden = (
            shape_in if len(shape_in) == 2 else (1, len(input) if hasattr(input, "__len__") else 1)
        )

        # Allocatesr output como lista flat
        output = zeros_flat(rows * hidden)
        output_ptr = array_to_ctypes_array(output)
        input_ptr = array_to_ctypes_array(input)
        weight_ptr = array_to_ctypes_array(weight)
        bias_ptr = array_to_ctypes_array(bias)

        result = self.lib.layer_norm_shared(
            input_ptr, weight_ptr, bias_ptr, output_ptr, rows, hidden, ctypes.c_float(eps), None
        )

        if result != 0:
            raise RuntimeError("LayerNorm kernel failed")

        return output

    def _layer_norm_python(self, input, weight, bias, eps: float = 1e-6):
        """Fallback Python puro para LayerNorm."""
        if isinstance(input, list):
            flat = input
        elif hasattr(input, "to_list"):
            flat = input.to_list()
        else:
            flat = list(input)

        if isinstance(weight, list):
            w = weight
        elif hasattr(weight, "to_list"):
            w = weight.to_list()
        else:
            w = list(weight)

        if isinstance(bias, list):
            b = bias
        elif hasattr(bias, "to_list"):
            b = bias.to_list()
        else:
            b = list(bias)

        shape_in = get_shape(input)
        rows, hidden = shape_in if len(shape_in) == 2 else (1, len(flat))

        output = []
        for row in range(rows):
            row_start = row * hidden
            row_data = flat[row_start : row_start + hidden]
            # Calculatesr mean
            mean = sum(row_data) / hidden
            # Calculatesr variance
            var = sum((x - mean) ** 2 for x in row_data) / hidden
            std = (var + eps) ** 0.5
            # Normalizar
            for i, x in enumerate(row_data):
                output.append(((x - mean) / std) * w[i] + b[i])

        return output

    def fused_add_rms_norm(self, input, residual, weight, eps: float = 1e-6):
        """
        Executesr Fused Add + RMSNorm.

        Args:
            input: Input tensor [rows, hidden]
            residual: Residual tensor [rows, hidden]
            weight: Weight tensor [hidden]
            eps: Epsilon

        Returns:
            Output tensor [rows, hidden] como lista flat
        """
        if not self.lib.is_available():
            # Fallback Python puro
            x = (
                input + residual
                if hasattr(input, "__add__")
                else [a + b for a, b in zip(input, residual)]
            )
            return self._rms_norm_python(x, weight, eps)

        shape_in = get_shape(input)
        rows, hidden = (
            shape_in if len(shape_in) == 2 else (1, len(input) if hasattr(input, "__len__") else 1)
        )

        # Allocatesr output como lista flat
        output = zeros_flat(rows * hidden)
        output_ptr = array_to_ctypes_array(output)
        input_ptr = array_to_ctypes_array(input)
        residual_ptr = array_to_ctypes_array(residual)
        weight_ptr = array_to_ctypes_array(weight)

        result = self.lib.fused_add_rms_norm(
            input_ptr, residual_ptr, weight_ptr, output_ptr, rows, hidden, ctypes.c_float(eps), None
        )

        if result != 0:
            raise RuntimeError("Fused Add RMSNorm kernel failed")

        return output


# =============================================================================
# FUNÇÕES DE ALTO NÍVEL (AUTO-DETECT)
# =============================================================================

# Instâncias globais (lazy loading)
_matmul_wrapper = None
_attention_wrapper = None
_conv2d_wrapper = None
_norm_wrapper = None


def _get_matmul_wrapper() -> TiledMatMulWrapper:
    global _matmul_wrapper
    if _matmul_wrapper is None:
        _matmul_wrapper = TiledMatMulWrapper()
    return _matmul_wrapper


def _get_attention_wrapper() -> FlashAttentionWrapper:
    global _attention_wrapper
    if _attention_wrapper is None:
        _attention_wrapper = FlashAttentionWrapper()
    return _attention_wrapper


def _get_conv2d_wrapper() -> Conv2DWrapper:
    global _conv2d_wrapper
    if _conv2d_wrapper is None:
        _conv2d_wrapper = Conv2DWrapper()
    return _conv2d_wrapper


def _get_norm_wrapper() -> NormalizationWrapper:
    global _norm_wrapper
    if _norm_wrapper is None:
        _norm_wrapper = NormalizationWrapper()
    return _norm_wrapper


# =============================================================================
# API PÚBLICA
# =============================================================================


def flash_attention(Q, K, V, causal: bool = True, version: Optional[str] = None):
    """
    Executesr Flash Attention com auto-detect de versão.

    Args:
        Q: Query [batch, heads, seq_len, head_dim]
        K: Key [batch, heads, seq_len, head_dim]
        V: Value [batch, heads, seq_len, head_dim]
        causal: Aplicar máscara causal
        version: Versão específica ou None para auto-detect

    Returns:
        Output [batch, heads, seq_len, head_dim] como lista flat
    """
    return _get_attention_wrapper().attention(Q, K, V, causal, version)


def tiled_matmul(A, B, use_tensor_cores: bool = False, transposed: bool = False):
    """
    Executesr Tiled Matrix Multiplication.

    Args:
        A: Matriz A [M, K]
        B: Matriz B [K, N]
        use_tensor_cores: Usar Tensor Cores
        transposed: B já está transposto

    Returns:
        Matriz C [M, N] como lista flat
    """
    return _get_matmul_wrapper().matmul(A, B, use_tensor_cores, transposed)


def conv2d_optimized(
    input, weight, bias=None, stride: int = 1, padding: int = 0, use_im2col: Optional[bool] = None
):
    """
    Executesr Conv2D otimizado com auto-detect de método.

    Args:
        input: Input [N, C_in, H_in, W_in]
        weight: Weight [C_out, C_in, KH, KW]
        bias: Bias [C_out] ou None
        stride: Stride
        padding: Padding
        use_im2col: Forçar im2col+GEMM

    Returns:
        Output [N, C_out, H_out, W_out] como lista flat
    """
    return _get_conv2d_wrapper().conv2d(input, weight, bias, stride, padding, use_im2col)


def rms_norm_optimized(input, weight, eps: float = 1e-6):
    """
    Executesr RMSNorm otimizado.

    Args:
        input: Input [rows, hidden]
        weight: Weight [hidden]
        eps: Epsilon

    Returns:
        Output [rows, hidden] como lista flat
    """
    return _get_norm_wrapper().rms_norm(input, weight, eps)


# =============================================================================
# UTILITÁRIOS
# =============================================================================


def check_availability() -> dict:
    """
    Checksr disponibilidade de todas as bibliotecas.

    Returns:
        Dicionário com status de cada biblioteca
    """
    status = {}

    # Tiled MatMul
    matmul = TiledMatMulWrapper()
    status["tiled_matmul"] = matmul.lib.is_available()

    # Flash Attention
    for version in ["v1", "v2", "v3"]:
        attention = FlashAttentionWrapper()
        status[f"flash_attention_{version}"] = attention.libs[version].is_available()

    # Conv2D
    conv2d = Conv2DWrapper()
    status["conv2d"] = conv2d.lib.is_available()

    # Normalization
    norm = NormalizationWrapper()
    status["normalization"] = norm.lib.is_available()

    return status


def get_cuda_info() -> dict:
    """
    Obter informações sobre CUDA disponível.

    Returns:
        Dicionário com informações CUDA
    """
    try:
        import ctypes

        # Tentar carregar cudart
        cudart_names = ["cudart.dll", "libcudart.so", "cuda.dll"]
        cudart = None

        for name in cudart_names:
            try:
                cudart = ctypes.CDLL(name)
                break
            except OSError:
                continue

        if cudart is None:
            return {"available": False, "errorr": "CUDA runtime not found"}

        # Obter versão
        version_func = cudart.cudaRuntimeGetVersion
        version_func.argtypes = [ctypes.POINTER(ctypes.c_int)]
        version_func.restype = ctypes.c_int

        version = ctypes.c_int()
        if version_func(ctypes.byref(version)) == 0:
            major = version.value // 1000
            minor = (version.value % 1000) // 10
            return {"available": True, "version": f"{major}.{minor}", "version_raw": version.value}

        return {"available": False, "errorr": "Failed to get CUDA version"}

    except Exception as e:
        return {"available": False, "errorr": str(e)}


if __name__ == "__main__":
    # Teste rápido de disponibilidade
    print("Custom CUDA Kernels - Availability Check")
    print("=" * 50)

    cuda_info = get_cuda_info()
    print(f"CUDA: {cuda_info}")

    availability = check_availability()
    print("\nLibrary Availability:")
    for name, available in availability.items():
        status = "✓" if available else "✗"
        print(f"  {status} {name}")
