"""
CUDA Kernels

Kernels CUDA implementados em código próprio:
- matmul: Multiplicação de matrizes (tiled, tensor cores)
- attention: Flash attention V1/V2/V3
- rms_norm: RMS Normalization
- swiglu: SiLU/GLU activation
- softmax: Softmax estável numericamente
"""

# Kernels serão carregados dinamicamente das DLLs
# Este módulo apenas exporta os wrappers

__all__ = [
    "cuda_matmul",
    "cuda_attention",
    "cuda_flash_attention",
    "cuda_rms_norm",
    "cuda_swiglu",
    "cuda_softmax",
]
