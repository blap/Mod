"""
Fixtures compartilhadas para testes de Flash Attention.
"""

import pytest
import sys
from pathlib import Path

# Adicionar src ao path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


@pytest.fixture
def sample_qkv():
    """Fixture com Q, K, V de exemplo (batch=2, heads=8, seq=128, dim=64)."""
    try:
        import torch
        batch_size = 2
        num_heads = 8
        seq_len = 128
        head_dim = 64
        
        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)
        v = torch.randn(batch_size, num_heads, seq_len, head_dim)
        
        return q, k, v
    except ImportError:
        pytest.skip("torch não disponível")


@pytest.fixture
def sample_qkv_large():
    """Fixture com Q, K, V grandes (batch=4, heads=16, seq=512, dim=128)."""
    try:
        import torch
        batch_size = 4
        num_heads = 16
        seq_len = 512
        head_dim = 128
        
        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)
        v = torch.randn(batch_size, num_heads, seq_len, head_dim)
        
        return q, k, v
    except ImportError:
        pytest.skip("torch não disponível")


@pytest.fixture
def sample_qkv_gqa():
    """Fixture com Q, K, V para GQA (Grouped Query Attention)."""
    try:
        import torch
        batch_size = 2
        num_heads_q = 8
        num_heads_kv = 2
        seq_len = 128
        head_dim = 64
        
        q = torch.randn(batch_size, num_heads_q, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads_kv, seq_len, head_dim)
        v = torch.randn(batch_size, num_heads_kv, seq_len, head_dim)
        
        return q, k, v
    except ImportError:
        pytest.skip("torch não disponível")


@pytest.fixture
def cuda_available():
    """Fixture que verifica se CUDA está disponível."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.fixture
def compute_capability():
    """Fixture que retorna compute capability da GPU."""
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return major * 10 + minor
        return 0
    except ImportError:
        return 0


@pytest.fixture
def flash_attention_available():
    """Fixture que verifica se Flash Attention está disponível."""
    try:
        from inference_pio.plugins.flash_attention import FLASH_ATTENTION_AVAILABLE
        return FLASH_ATTENTION_AVAILABLE
    except ImportError:
        return False


@pytest.fixture
def freqs_cis_cuda_available():
    """Fixture que verifica se precompute_freqs_cis CUDA está disponível."""
    try:
        from inference_pio.plugins.cuda.freqs_cis.precompute_freqs_cis_wrapper import (
            is_cuda_available
        )
        return is_cuda_available()
    except ImportError:
        return False
