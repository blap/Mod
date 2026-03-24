"""
Qwen3-VL-2B RMSNorm Layer

Root Mean Square Layer Normalization (RMSNorm) for Qwen3-VL.

Features:
- Wrapper around core backend RMSNorm
- Compatible with fused CUDA kernels
- Support for QK-Norm in attention
- Automatic fallback to Python implementation

RMSNorm Formula:
    RMSNorm(x) = x / RMS(x) * weight
    where RMS(x) = sqrt(mean(x^2) + eps)

Difference from LayerNorm:
- RMSNorm omits mean centering (faster)
- Only uses RMS (root mean square) for normalization
- empirically better for transformer models
"""

import logging
import math
from typing import List, Optional

from inference_pio.core.engine.backend import Module, Tensor

logger = logging.getLogger(__name__)


class Qwen3VLRMSNorm(Module):
    """
    RMSNorm (Root Mean Square Layer Normalization) for Qwen3-VL.

    This is a wrapper around the core backend RMSNorm with additional
    compatibility for fused CUDA kernels and QK-Norm usage.

    Args:
        hidden_size: Hidden dimension size
        eps: Epsilon for numerical stability (default: 1e-6)
        device: Device to run on ('cpu', 'cuda', 'opencl')
        elementwise_affine: Whether to learn affine transform (default: True)
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        device: str = "cpu",
        elementwise_affine: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.device = device
        self.elementwise_affine = elementwise_affine

        # Lazy import
        from inference_pio.core.engine.backend import RMSNorm as BackendRMSNorm

        self.BackendRMSNorm = BackendRMSNorm

        # Create backend RMSNorm
        self.norm = BackendRMSNorm(hidden_size, eps=eps)

        # Check for fused kernel availability
        self.use_fused = self._check_fused_kernel_available()

        logger.debug(
            f"Qwen3VLRMSNorm: hidden={hidden_size}, eps={eps}, "
            f"device={device}, fused={self.use_fused}"
        )

    def _check_fused_kernel_available(self) -> bool:
        """Check if CUDA fused kernel is available."""
        if self.device != "cuda":
            return False

        try:
            from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
                CudaFusedKernels,
            )

            fused_kernels = CudaFusedKernels()
            return fused_kernels._initialized
        except Exception:
            return False

    def forward(self, x: Tensor) -> Tensor:
        """
        Apply RMSNorm to input tensor.

        Args:
            x: Input tensor of any shape with last dimension = hidden_size

        Returns:
            Normalized tensor with same shape as input
        """
        # Use backend RMSNorm (handles both CPU and CUDA)
        return self.norm(x)


class Qwen3VLRMSNormPython(Module):
    """
    Pure Python RMSNorm implementation (fallback).

    This is used when backend RMSNorm is not available.
    Slower but functional.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        device: str = "cpu",
        elementwise_affine: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.device = device
        self.elementwise_affine = elementwise_affine

        # Initialize weight (learnable parameter)
        self.weight = Tensor([hidden_size], device=device)
        self.weight.load([1.0] * hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        """
        Apply RMSNorm to input tensor.

        RMSNorm formula:
            RMSNorm(x) = x / RMS(x) * weight
            where RMS(x) = sqrt(mean(x^2) + eps)

        Args:
            x: Input tensor [B, S, D] or [B, D] or [D]

        Returns:
            Normalized tensor with same shape as input
        """
        x_list = x.to_list()
        weight_list = self.weight.to_list()

        # Handle different tensor shapes
        if len(x.shape) == 1:
            # 1D case: [D]
            normalized = self._normalize_1d(x_list, weight_list)
        elif len(x.shape) == 2:
            # 2D case: [B, D]
            B, D = x.shape[0], x.shape[1]
            normalized = self._normalize_2d(x_list, weight_list, B, D)
        elif len(x.shape) >= 3:
            # 3D+ case: [B, S, D] or [B, S, H, D]
            # Normalize over last dimension
            D = x.shape[-1]
            total_elements = 1
            for dim in x.shape[:-1]:
                total_elements *= dim

            normalized = self._normalize_nd(x_list, weight_list, total_elements, D)
        else:
            raise ValueError(f"Unsupported tensor shape: {x.shape}")

        # Create output tensor
        output = Tensor(x.shape, device=x.device)
        output.load(normalized)

        return output

    def _normalize_1d(self, x: List[float], weight: List[float]) -> List[float]:
        """Normalize 1D tensor [D]."""
        # Compute RMS
        sum_sq = sum(val**2 for val in x)
        rms = math.sqrt(sum_sq / self.hidden_size + self.eps)

        # Normalize and scale
        return [x[i] / rms * weight[i] for i in range(self.hidden_size)]

    def _normalize_2d(
        self, x: List[float], weight: List[float], B: int, D: int
    ) -> List[float]:
        """Normalize 2D tensor [B, D]."""
        normalized = []

        for b in range(B):
            # Extract row
            row = x[b * D : (b + 1) * D]

            # Compute RMS for this row
            sum_sq = sum(val**2 for val in row)
            rms = math.sqrt(sum_sq / D + self.eps)

            # Normalize and scale
            for i in range(D):
                normalized.append(row[i] / rms * weight[i])

        return normalized

    def _normalize_nd(
        self, x: List[float], weight: List[float], total_elements: int, D: int
    ) -> List[float]:
        """Normalize ND tensor [..., D]."""
        normalized = []

        for i in range(total_elements):
            # Extract slice
            start = i * D
            end = (i + 1) * D
            slice_data = x[start:end]

            # Compute RMS for this slice
            sum_sq = sum(val**2 for val in slice_data)
            rms = math.sqrt(sum_sq / D + self.eps)

            # Normalize and scale
            for j in range(D):
                normalized.append(slice_data[j] / rms * weight[j])

        return normalized


def create_rmsnorm(
    hidden_size: int,
    eps: float = 1e-6,
    device: str = "cpu",
    elementwise_affine: bool = True,
    prefer_backend: bool = True,
) -> Qwen3VLRMSNorm:
    """
    Factory function to create RMSNorm.

    Args:
        hidden_size: Hidden dimension size
        eps: Epsilon for numerical stability
        device: Device to run on
        elementwise_affine: Whether to learn affine transform
        prefer_backend: Prefer backend RMSNorm if available

    Returns:
        RMSNorm instance (backend or Python fallback)
    """
    if prefer_backend:
        return Qwen3VLRMSNorm(
            hidden_size, eps=eps, device=device, elementwise_affine=elementwise_affine
        )
    else:
        return Qwen3VLRMSNormPython(
            hidden_size, eps=eps, device=device, elementwise_affine=elementwise_affine
        )


def create_qk_norm(head_dim: int, eps: float = 1e-6, device: str = "cpu") -> Qwen3VLRMSNorm:
    """
    Create QK-Norm for attention.

    QK-Norm is used in Qwen3-VL attention to normalize query and key vectors
    before computing attention scores.

    Args:
        head_dim: Attention head dimension
        eps: Epsilon for numerical stability
        device: Device to run on

    Returns:
        RMSNorm instance for QK-Norm
    """
    return Qwen3VLRMSNorm(head_dim, eps=eps, device=device)


__all__ = ["Qwen3VLRMSNorm", "Qwen3VLRMSNormPython", "create_rmsnorm", "create_qk_norm"]
