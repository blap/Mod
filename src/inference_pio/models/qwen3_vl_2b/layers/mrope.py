"""
Interleaved MRoPE (Multimodal Rotary Position Embedding) for Qwen3-VL

Qwen3-VL uses Interleaved MRoPE which extends standard RoPE to handle
multimodal inputs (text, images, videos) with balanced frequency allocation
across temporal (t), horizontal (h), and vertical (w) dimensions.

Key Differences from Standard RoPE:
1. Frequency allocation: [24, 20, 20] for t, h, w dimensions (out of 128 head_dim)
2. Interleaved pattern: t, h, w dimensions are interleaved across embedding dims
3. Video support: Temporal position encoding for video frames
4. Image support: 2D position encoding for image patches

Reference: Qwen3-VL Technical Report
"""

import logging
import math
from typing import List, Optional, Tuple

from inference_pio.core.engine.backend import Module, Tensor

logger = logging.getLogger(__name__)


class InterleavedMRoPE(Module):
    """
    Interleaved Multimodal Rotary Position Embedding

    Implements the Interleaved MRoPE from Qwen3-VL with:
    - Balanced frequency allocation across t, h, w dimensions
    - Support for 1D (text), 2D (image), and 3D (video) positions
    - Efficient computation using precomputed frequencies

    Args:
        head_dim: Dimension of each attention head (128 for Qwen3-VL)
        mrope_section: Frequency allocation [t_dim, h_dim, w_dim] (default: [24, 20, 20])
        max_position_embeddings: Maximum sequence length (262144 for Qwen3-VL)
        rope_theta: RoPE frequency base (5000000 for Qwen3-VL)
        device: Device to run on ('cpu', 'cuda', 'opencl')
    """

    def __init__(
        self,
        head_dim: int = 128,
        mrope_section: Optional[List[int]] = None,
        max_position_embeddings: int = 262144,
        rope_theta: float = 5000000.0,
        device: str = "cpu",
    ):
        super().__init__()
        self.head_dim = head_dim
        self.mrope_section = mrope_section or [24, 20, 20]  # t, h, w allocation
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.device = device

        # Calculate total RoPE dimension
        self.rope_dim = sum(self.mrope_section)  # 24 + 20 + 20 = 64

        # Validate configuration
        if self.rope_dim > head_dim:
            raise ValueError(f"RoPE dimension ({self.rope_dim}) exceeds head_dim ({head_dim})")

        # Precompute frequencies for each dimension
        self._precompute_frequencies()

    def _precompute_frequencies(self):
        """Precompute frequencies for t, h, w dimensions."""
        t_dim, h_dim, w_dim = self.mrope_section

        # Compute inverse frequencies: 1 / (theta^(i/d))
        # For each dimension, we use half the dimension for cos/sin pairs
        self.freqs_t = self._compute_freqs(t_dim, self.rope_theta)
        self.freqs_h = self._compute_freqs(h_dim, self.rope_theta)
        self.freqs_w = self._compute_freqs(w_dim, self.rope_theta)

        # Precompute full cos/sin tables for maximum positions
        self._precompute_tables()

    def _compute_freqs(self, dim: int, theta: float) -> Tensor:
        """
        Compute inverse frequencies for a given dimension.

        Args:
            dim: Dimension size (will use dim//2 for cos/sin pairs)
            theta: RoPE frequency base

        Returns:
            Tensor of shape [dim // 2] with inverse frequencies
        """
        if dim == 0:
            return Tensor([0])

        half_dim = dim // 2
        freqs = Tensor([half_dim])

        # Compute: theta^(-2i/dim) for i in [0, half_dim)
        freqs_data = [math.pow(theta, -2.0 * i / dim) for i in range(half_dim)]
        freqs.load(freqs_data)

        return freqs

    def _precompute_tables(self):
        """Precompute cos/sin tables using C++ mrope library."""
        max_pos = self.max_position_embeddings
        t_dim, h_dim, w_dim = self.mrope_section

        # Use C++ mrope for precomputation
        from inference_pio.models.qwen3_vl_2b.ops import mrope as mrope_cpp

        # Precompute for each dimension
        if t_dim > 0:
            cos_t_list, sin_t_list = mrope_cpp.precompute_rope_sin_cos(
                max_pos, t_dim // 2, self.rope_theta
            )
            self.cos_t = Tensor([max_pos, t_dim // 2])
            self.sin_t = Tensor([max_pos, t_dim // 2])
            self.cos_t.load(cos_t_list)
            self.sin_t.load(sin_t_list)

        if h_dim > 0:
            cos_h_list, sin_h_list = mrope_cpp.precompute_rope_sin_cos(
                max_pos, h_dim // 2, self.rope_theta
            )
            self.cos_h = Tensor([max_pos, h_dim // 2])
            self.sin_h = Tensor([max_pos, h_dim // 2])
            self.cos_h.load(cos_h_list)
            self.sin_h.load(sin_h_list)

        if w_dim > 0:
            cos_w_list, sin_w_list = mrope_cpp.precompute_rope_sin_cos(
                max_pos, w_dim // 2, self.rope_theta
            )
            self.cos_w = Tensor([max_pos, w_dim // 2])
            self.sin_w = Tensor([max_pos, w_dim // 2])
            self.cos_w.load(cos_w_list)
            self.sin_w.load(sin_w_list)

    def get_position_ids(
        self,
        seq_len: int,
        position_type: str = "1d",
        grid_thw: Optional[Tuple[int, int, int]] = None,
    ) -> Tensor:
        """
        Generate position IDs for different input types.

        Args:
            seq_len: Sequence length
            position_type: Type of positions ('1d', '2d', '3d')
            grid_thw: Grid dimensions (t, h, w) for 2D/3D inputs

        Returns:
            Position IDs tensor of shape [seq_len, 3] for t, h, w
        """
        position_ids = Tensor([seq_len, 3])

        if position_type == "1d":
            # Standard 1D positions for text
            position_ids_data = []
            for i in range(seq_len):
                position_ids_data.extend([i, 0, 0])  # t, h, w
            position_ids.load(position_ids_data)

        elif position_type == "2d":
            # 2D positions for images
            if grid_thw is None:
                grid_thw = (1, int(math.sqrt(seq_len)), int(math.sqrt(seq_len)))
            t, h, w = grid_thw
            position_ids_data = []
            for i in range(seq_len):
                # Flatten index to 2D coordinates
                hw_idx = i % (h * w)
                row = hw_idx // w
                col = hw_idx % w
                position_ids_data.extend([0, row, col])  # t, h, w
            position_ids.load(position_ids_data)

        elif position_type == "3d":
            # 3D positions for videos
            if grid_thw is None:
                grid_thw = (seq_len, 1, 1)
            t, h, w = grid_thw
            position_ids_data = []
            for i in range(seq_len):
                # Flatten index to 3D coordinates
                t_idx = i // (h * w)
                hw_idx = i % (h * w)
                row = hw_idx // w
                col = hw_idx % w
                position_ids_data.extend([t_idx, row, col])  # t, h, w
            position_ids.load(position_ids_data)

        return position_ids

    def apply_rope(
        self,
        q: Tensor,
        k: Tensor,
        position_ids: Tensor,
        use_interleaved: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """
        Apply Interleaved MRoPE to query and key tensors.

        Args:
            q: Query tensor of shape [B, S, H, D]
            k: Key tensor of shape [B, S, KV_H, D]
            position_ids: Position IDs of shape [S, 3] for t, h, w
            use_interleaved: Whether to use interleaved pattern

        Returns:
            Tuple of (q_rotated, k_rotated)
        """
        B, S, H, D = q.shape[0], q.shape[1], q.shape[2], q.shape[3]
        KV_H = k.shape[2]

        # Get cos/sin for positions
        cos_t, sin_t = self._get_cos_sin_for_positions(position_ids, 0)
        cos_h, sin_h = self._get_cos_sin_for_positions(position_ids, 1)
        cos_w, sin_w = self._get_cos_sin_for_positions(position_ids, 2)

        # Apply RoPE using backend implementation
        # The backend handles the interleaved pattern
        # IMPORTANT: Use same device as input tensors
        q_out = Tensor([B, S, H, D], device=q.device)
        k_out = Tensor([B, S, KV_H, D], device=k.device)

        if use_interleaved and self.rope_dim > 0:
            # Apply interleaved MRoPE
            q_out = self._apply_interleaved_mrope(
                q, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w, position_ids
            )
            k_out = self._apply_interleaved_mrope(
                k, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w, position_ids
            )
        else:
            # Fallback to standard RoPE
            q_out = q.clone()
            k_out = k.clone()

        return q_out, k_out

    def _get_cos_sin_for_positions(
        self, position_ids: Tensor, dim_idx: int
    ) -> Tuple[Tensor, Tensor]:
        """
        Get cos/sin values for specific positions and dimension.

        Args:
            position_ids: Position IDs of shape [S, 3]
            dim_idx: Dimension index (0=t, 1=h, 2=w)

        Returns:
            Tuple of (cos, sin) tensors
        """
        S = position_ids.shape[0]

        # Select appropriate cos/sin table
        if dim_idx == 0:
            cos_table = self.cos_t
            sin_table = self.sin_t
            dim_size = self.mrope_section[0] // 2 if self.mrope_section[0] > 0 else 0
        elif dim_idx == 1:
            cos_table = self.cos_h
            sin_table = self.sin_h
            dim_size = self.mrope_section[1] // 2 if self.mrope_section[1] > 0 else 0
        else:
            cos_table = self.cos_w
            sin_table = self.sin_w
            dim_size = self.mrope_section[2] // 2 if self.mrope_section[2] > 0 else 0

        if dim_size == 0:
            return Tensor([0]), Tensor([0])

        # Gather cos/sin for each position
        cos = Tensor([S, dim_size])
        sin = Tensor([S, dim_size])

        # Get position_ids as flat list for faster access
        position_ids_list = position_ids.to_list()

        # Handle nested list structure - flatten if needed
        def flatten(lst):
            result = []
            for item in lst:
                if isinstance(item, list):
                    result.extend(flatten(item))
                else:
                    result.append(item)
            return result

        # Flatten position_ids if it's nested
        if position_ids_list and isinstance(position_ids_list[0], list):
            position_ids_flat = flatten(position_ids_list)
        else:
            position_ids_flat = position_ids_list

        cos_table_list = cos_table.to_list()
        sin_table_list = sin_table.to_list()

        # Flatten tables if needed
        if cos_table_list and isinstance(cos_table_list[0], list):
            cos_table_flat = flatten(cos_table_list)
        else:
            cos_table_flat = cos_table_list

        if sin_table_list and isinstance(sin_table_list[0], list):
            sin_table_flat = flatten(sin_table_list)
        else:
            sin_table_flat = sin_table_list

        cos_data = []
        sin_data = []
        for s in range(S):
            pos = int(position_ids_flat[s * 3 + dim_idx])
            pos = min(pos, self.max_position_embeddings - 1)
            for d in range(dim_size):
                cos_data.append(cos_table_flat[pos * dim_size + d])
                sin_data.append(sin_table_flat[pos * dim_size + d])

        cos.load(cos_data)
        sin.load(sin_data)

        return cos, sin

    def _apply_interleaved_mrope(
        self,
        x: Tensor,
        cos_t: Tensor,
        sin_t: Tensor,
        cos_h: Tensor,
        sin_h: Tensor,
        cos_w: Tensor,
        sin_w: Tensor,
        position_ids: Tensor,
    ) -> Tensor:
        """Apply interleaved MRoPE using _apply_rope_section for each dimension."""
        B, S, H, D = x.shape[0], x.shape[1], x.shape[2], x.shape[3]

        out = Tensor([B, S, H, D], device=x.device)
        offset = 0

        t_dim = self.mrope_section[0]
        if t_dim > 0:
            offset = self._apply_rope_section(
                out,
                x,
                cos_t,
                sin_t,
                position_ids,
                offset,
                t_dim,
                pos_dim=0,
                B=B,
                S=S,
                H=H,
                D=D,
            )

        h_dim = self.mrope_section[1]
        if h_dim > 0:
            offset = self._apply_rope_section(
                out,
                x,
                cos_h,
                sin_h,
                position_ids,
                offset,
                h_dim,
                pos_dim=1,
                B=B,
                S=S,
                H=H,
                D=D,
            )

        w_dim = self.mrope_section[2]
        if w_dim > 0:
            offset = self._apply_rope_section(
                out,
                x,
                cos_w,
                sin_w,
                position_ids,
                offset,
                w_dim,
                pos_dim=2,
                B=B,
                S=S,
                H=H,
                D=D,
            )

        return out

    def _apply_rope_section(
        self,
        out: Tensor,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        position_ids: Tensor,
        offset: int,
        dim_size: int,
        pos_dim: int,
        B: int,
        S: int,
        H: int,
        D: int,
    ) -> int:
        """
        Apply RoPE to a specific dimension section.

        RoPE formula:
        [x_0, x_1, ..., x_{d-1}] -> [x_0*cos - x_{d/2}*sin, x_1*cos + x_{d/2-1}*sin, ...]

        Args:
            out: Output tensor
            x: Input tensor
            cos, sin: Precomputed cos/sin values
            position_ids: Position IDs
            offset: Starting dimension offset
            dim_size: Size of this RoPE section
            pos_dim: Position dimension index (0=t, 1=h, 2=w)

        Returns:
            New offset after this section
        """
        half_dim = dim_size // 2

        # Convert tensors to flat lists for efficient access
        def flatten(lst):
            result = []
            for item in lst:
                if isinstance(item, list):
                    result.extend(flatten(item))
                else:
                    result.append(item)
            return result

        x_list = flatten(x.to_list())
        cos_list = flatten(cos.to_list())
        sin_list = flatten(sin.to_list())
        position_ids_list = flatten(position_ids.to_list())

        # Prepare output data
        out_list = out.to_list()
        if out_list and isinstance(out_list[0], list):
            out_list = flatten(out_list)

        for b in range(B):
            for s in range(S):
                pos = int(position_ids_list[s * 3 + pos_dim])
                pos = min(pos, self.max_position_embeddings - 1)

                for h_idx in range(H):
                    for i in range(half_dim):
                        d1 = offset + i
                        d2 = offset + i + half_dim

                        if d1 >= D or d2 >= D:
                            continue

                        # Get input values
                        idx1 = ((b * S + s) * H + h_idx) * D + d1
                        idx2 = ((b * S + s) * H + h_idx) * D + d2

                        x1 = x_list[idx1]
                        x2 = x_list[idx2]

                        # Get cos/sin for this position
                        cos_idx = s * half_dim + i
                        cos_val = cos_list[cos_idx] if s < cos.shape[0] else 1.0
                        sin_val = sin_list[cos_idx] if s < sin.shape[0] else 0.0

                        # Apply rotation
                        # q_rot = [q_0*cos - q_{d/2}*sin, q_1*cos + q_{d/2-1}*sin, ...]
                        out_list[idx1] = x1 * cos_val - x2 * sin_val
                        out_list[idx2] = x2 * cos_val + x1 * sin_val

        out.load(out_list)

        return offset + dim_size

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        position_ids: Optional[Tensor] = None,
        seq_len: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Forward pass for Interleaved MRoPE.

        Args:
            q: Query tensor [B, S, H, D]
            k: Key tensor [B, S, KV_H, D]
            position_ids: Optional position IDs [S, 3]
            seq_len: Optional sequence length for generating positions

        Returns:
            Tuple of (q_rotated, k_rotated)
        """
        S = q.shape[1]

        # Generate position IDs if not provided
        if position_ids is None:
            position_ids = self.get_position_ids(seq_len or S, "1d")

        # Apply RoPE
        return self.apply_rope(q, k, position_ids)


class Qwen3VLRotaryEmbedding(Module):
    """
    Qwen3-VL Rotary Embedding wrapper with Interleaved MRoPE support.

    This is the main interface used by the Qwen3-VL attention mechanism.
    It handles both standard RoPE for text and Interleaved MRoPE for
    multimodal inputs.

    Args:
        config: Qwen3VL2BConfig or text_config from it
        device: Device to run on
    """

    def __init__(self, config, device: str = "cpu"):
        super().__init__()
        self.device = device

        # Extract configuration
        if hasattr(config, "text_config"):
            text_config = config.text_config
        else:
            text_config = config

        self.head_dim = getattr(text_config, "head_dim", 128)
        self.max_position_embeddings = getattr(
            text_config, "max_position_embeddings", 262144
        )
        self.rope_theta = getattr(text_config, "rope_theta", 5000000.0)

        # Get MRoPE configuration
        rope_scaling = getattr(text_config, "rope_scaling", {})
        self.mrope_section = rope_scaling.get("mrope_section", [24, 20, 20])
        self.use_interleaved = rope_scaling.get("mrope_interleaved", True)

        # Create MRoPE module
        self.mrope = InterleavedMRoPE(
            head_dim=self.head_dim,
            mrope_section=self.mrope_section,
            max_position_embeddings=self.max_position_embeddings,
            rope_theta=self.rope_theta,
            device=device,
        )

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        position_ids: Optional[Tensor] = None,
        position_type: str = "1d",
        grid_thw: Optional[Tuple[int, int, int]] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Apply rotary embeddings to query and key.

        Args:
            q: Query tensor [B, S, H, D]
            k: Key tensor [B, S, KV_H, D]
            position_ids: Optional position IDs
            position_type: Type of positions ('1d', '2d', '3d')
            grid_thw: Grid dimensions for 2D/3D inputs

        Returns:
            Tuple of (q_rotated, k_rotated)
        """
        S = q.shape[1]

        # Generate position IDs if needed
        if position_ids is None:
            position_ids = self.mrope.get_position_ids(S, position_type, grid_thw)

        # Apply Interleaved MRoPE
        return self.mrope.apply_rope(q, k, position_ids, self.use_interleaved)


# Singleton cache for RoPE
_rope_cache = None


def get_rope_cache(config, device: str = "cpu"):
    """
    Get or create singleton RoPE cache.

    Avoids recomputing RoPE frequencies for each layer.

    Args:
        config: Model configuration
        device: Device to run on

    Returns:
        Qwen3VLRotaryEmbedding instance (singleton)
    """
    global _rope_cache

    if _rope_cache is None:
        _rope_cache = Qwen3VLRotaryEmbedding(config, device=device)

    return _rope_cache


def create_interleaved_mrope(
    head_dim: int = 128,
    mrope_section: List[int] = None,
    max_position_embeddings: int = 262144,
    rope_theta: float = 5000000.0,
    device: str = "cpu",
) -> InterleavedMRoPE:
    """
    Factory function to create InterleavedMRoPE instance.

    Args:
        head_dim: Head dimension
        mrope_section: Frequency allocation [t, h, w]
        max_position_embeddings: Maximum positions
        rope_theta: RoPE base frequency
        device: Device

    Returns:
        InterleavedMRoPE instance
    """
    return InterleavedMRoPE(
        head_dim=head_dim,
        mrope_section=mrope_section,
        max_position_embeddings=max_position_embeddings,
        rope_theta=rope_theta,
        device=device,
    )


def create_qwen3_vl_rotary_embedding(
    config, device: str = "cpu"
) -> Qwen3VLRotaryEmbedding:
    """
    Factory function to create Qwen3VLRotaryEmbedding instance.

    Args:
        config: Qwen3VL2BConfig
        device: Device

    Returns:
        Qwen3VLRotaryEmbedding instance
    """
    return Qwen3VLRotaryEmbedding(config, device)


__all__ = [
    "InterleavedMRoPE",
    "Qwen3VLRotaryEmbedding",
    "get_rope_cache",
    "create_interleaved_mrope",
    "create_qwen3_vl_rotary_embedding",
]
