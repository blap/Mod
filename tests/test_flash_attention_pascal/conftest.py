"""
===============================================================================
Fixtures para Testes TDD - Flash Attention Pascal Emulation
===============================================================================

@file conftest.py

@brief Fixtures reutilizáveis para testes de emulação TMA/WGMMMA/Pipeline

@details
Este módulo fornece fixtures compartilhados para todos os testes de emulação
Pascal, incluindo:
- Fixtures de dispositivo CUDA
- Fixtures de dados de teste
- Fixtures de kernels compilados
- Fixtures de tolerância numérica

Arquitetura: sm_61 (Pascal - GTX 10xx)
CUDA: 12.9+

@author Inference PIO Team
@date 2026-03-16
===============================================================================
"""

import pytest
import numpy as np
import ctypes
import os
from pathlib import Path
from typing import Tuple, Optional


# =============================================================================
# CONFIGURAÇÃO DE DISPOSITIVO CUDA
# =============================================================================

@pytest.fixture(scope="session")
def cuda_device() -> int:
    """
    Fixture que retorna o dispositivo CUDA ativo.
    
    Returns:
        int: ID do dispositivo CUDA
    """
    try:
        import torch
        return torch.cuda.current_device()
    except ImportError:
        return 0


@pytest.fixture(scope="session")
def cuda_available() -> bool:
    """
    Fixture que verifica se CUDA está disponível.
    
    Returns:
        bool: True se CUDA disponível, False caso contrário
    """
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.fixture(scope="session")
def compute_capability(cuda_available: bool) -> Optional[Tuple[int, int]]:
    """
    Fixture que retorna a compute capability do dispositivo.
    
    Args:
        cuda_available: Se CUDA está disponível
        
    Returns:
        Tuple[int, int]: (major, minor) ou None se não disponível
    """
    if not cuda_available:
        return None
    
    try:
        import torch
        device = torch.cuda.current_device()
        major = torch.cuda.get_device_capability(device)[0]
        minor = torch.cuda.get_device_capability(device)[1]
        return (major, minor)
    except Exception:
        return None


@pytest.fixture(scope="session")
def is_pascal_gpu(compute_capability: Optional[Tuple[int, int]]) -> bool:
    """
    Fixture que verifica se o GPU é Pascal (sm_61).
    
    Args:
        compute_capability: Compute capability do dispositivo
        
    Returns:
        bool: True se for Pascal
    """
    if compute_capability is None:
        return False
    return compute_capability[0] == 6 and compute_capability[1] == 1


# =============================================================================
# FIXTURES DE DADOS DE TESTE
# =============================================================================

@pytest.fixture
def tile_size() -> Tuple[int, int, int]:
    """
    Fixture que retorna tamanho padrão de tile para testes.
    
    Returns:
        Tuple[int, int, int]: (M, N, K)
    """
    return (32, 32, 32)


@pytest.fixture
def small_tile_size() -> Tuple[int, int, int]:
    """
    Fixture que retorna tamanho pequeno de tile para testes rápidos.
    
    Returns:
        Tuple[int, int, int]: (M, N, K)
    """
    return (16, 16, 16)


@pytest.fixture
def large_tile_size() -> Tuple[int, int, int]:
    """
    Fixture que retorna tamanho grande de tile para testes de performance.
    
    Returns:
        Tuple[int, int, int]: (M, N, K)
    """
    return (64, 64, 64)


@pytest.fixture
def matrix_a(tile_size: Tuple[int, int, int]) -> np.ndarray:
    """
    Fixture que gera matriz A aleatória para testes.
    
    Args:
        tile_size: (M, K) para dimensões
        
    Returns:
        np.ndarray: Matriz A [M x K]
    """
    M, _, K = tile_size
    return np.random.randn(M, K).astype(np.float32) * 0.1


@pytest.fixture
def matrix_b(tile_size: Tuple[int, int, int]) -> np.ndarray:
    """
    Fixture que gera matriz B aleatória para testes.
    
    Args:
        tile_size: (K, N) para dimensões
        
    Returns:
        np.ndarray: Matriz B [K x N]
    """
    _, N, K = tile_size
    return np.random.randn(K, N).astype(np.float32) * 0.1


@pytest.fixture
def matrix_c(tile_size: Tuple[int, int, int]) -> np.ndarray:
    """
    Fixture que gera matriz C zeros para acumulador.
    
    Args:
        tile_size: (M, N) para dimensões
        
    Returns:
        np.ndarray: Matriz C [M x N] zeros
    """
    M, N, _ = tile_size
    return np.zeros((M, N), dtype=np.float32)


@pytest.fixture
def sequential_matrix() -> np.ndarray:
    """
    Fixture que gera matriz com valores sequenciais para testes determinísticos.
    
    Returns:
        np.ndarray: Matriz [32 x 32] com valores 1, 2, 3, ...
    """
    size = 32 * 32
    return np.arange(1, size + 1, dtype=np.float32).reshape(32, 32)


@pytest.fixture
def identity_matrix() -> np.ndarray:
    """
    Fixture que gera matriz identidade para testes.
    
    Returns:
        np.ndarray: Matriz identidade [32 x 32]
    """
    return np.eye(32, dtype=np.float32)


# =============================================================================
# FIXTURES DE TOLERÂNCIA NUMÉRICA
# =============================================================================

@pytest.fixture
def tolerance() -> float:
    """
    Fixture que retorna tolerância padrão para comparação numérica.
    
    Returns:
        float: Tolerância 1e-5
    """
    return 1e-5


@pytest.fixture
def loose_tolerance() -> float:
    """
    Fixture que retorna tolerância mais ampla para testes de performance.
    
    Returns:
        float: Tolerância 1e-3
    """
    return 1e-3


@pytest.fixture
def strict_tolerance() -> float:
    """
    Fixture que retorna tolerância estrita para testes críticos.
    
    Returns:
        float: Tolerância 1e-7
    """
    return 1e-7


# =============================================================================
# FIXTURES DE SHARED MEMORY
# =============================================================================

@pytest.fixture
def shared_mem_size() -> int:
    """
    Fixture que retorna tamanho de shared memory para testes.
    
    Returns:
        int: Tamanho em bytes (1MB default)
    """
    return 1024 * 1024  # 1MB


@pytest.fixture
def smem_per_block() -> int:
    """
    Fixture que retorna shared memory por block.
    
    Returns:
        int: Shared memory por block em KB
    """
    try:
        import torch
        device = torch.cuda.current_device()
        prop = torch.cuda.get_device_properties(device)
        return prop.shared_mem_per_block // 1024
    except Exception:
        return 48  # Default 48KB


# =============================================================================
# FIXTURES DE PIPELINE
# =============================================================================

@pytest.fixture
def num_stages() -> int:
    """
    Fixture que retorna número padrão de stages para pipeline.
    
    Returns:
        int: 3 stages (triple buffering)
    """
    return 3


@pytest.fixture
def double_buffering_stages() -> int:
    """
    Fixture que retorna número de stages para double buffering.
    
    Returns:
        int: 2 stages
    """
    return 2


@pytest.fixture
def triple_buffering_stages() -> int:
    """
    Fixture que retorna número de stages para triple buffering.
    
    Returns:
        int: 3 stages
    """
    return 3


# =============================================================================
# FIXTURES DE FLASH ATTENTION
# =============================================================================

@pytest.fixture
def flash_attention_params() -> dict:
    """
    Fixture que retorna parâmetros padrão para Flash Attention.
    
    Returns:
        dict: Parâmetros {batch_size, num_heads, seq_len, head_dim}
    """
    return {
        "batch_size": 2,
        "num_heads": 4,
        "seq_len": 128,
        "head_dim": 64
    }


@pytest.fixture
def small_flash_attention_params() -> dict:
    """
    Fixture que retorna parâmetros pequenos para testes rápidos.
    
    Returns:
        dict: Parâmetros reduzidos
    """
    return {
        "batch_size": 1,
        "num_heads": 2,
        "seq_len": 32,
        "head_dim": 32
    }


@pytest.fixture
def query_matrix(flash_attention_params: dict) -> np.ndarray:
    """
    Fixture que gera matriz Query para testes de Flash Attention.
    
    Args:
        flash_attention_params: Parâmetros de FA
        
    Returns:
        np.ndarray: Query [batch, heads, seq_len, head_dim]
    """
    p = flash_attention_params
    return np.random.randn(
        p["batch_size"],
        p["num_heads"],
        p["seq_len"],
        p["head_dim"]
    ).astype(np.float32) * 0.1


@pytest.fixture
def key_matrix(flash_attention_params: dict) -> np.ndarray:
    """
    Fixture que gera matriz Key para testes de Flash Attention.
    
    Args:
        flash_attention_params: Parâmetros de FA
        
    Returns:
        np.ndarray: Key [batch, heads, seq_len, head_dim]
    """
    p = flash_attention_params
    return np.random.randn(
        p["batch_size"],
        p["num_heads"],
        p["seq_len"],
        p["head_dim"]
    ).astype(np.float32) * 0.1


@pytest.fixture
def value_matrix(flash_attention_params: dict) -> np.ndarray:
    """
    Fixture que gera matriz Value para testes de Flash Attention.
    
    Args:
        flash_attention_params: Parâmetros de FA
        
    Returns:
        np.ndarray: Value [batch, heads, seq_len, head_dim]
    """
    p = flash_attention_params
    return np.random.randn(
        p["batch_size"],
        p["num_heads"],
        p["seq_len"],
        p["head_dim"]
    ).astype(np.float32) * 0.1


# =============================================================================
# UTILITÁRIOS DE TESTE
# =============================================================================

@pytest.fixture
def compare_matrices() -> callable:
    """
    Fixture que retorna função para comparar matrizes com tolerância.
    
    Returns:
        callable: Função compare(a, b, tol) -> bool
    """
    def _compare(a: np.ndarray, b: np.ndarray, tol: float = 1e-5) -> bool:
        return np.allclose(a, b, atol=tol, rtol=tol)
    
    return _compare


@pytest.fixture
def matrix_multiply_reference() -> callable:
    """
    Fixture que retorna função de matrix multiply de referência.
    
    Returns:
        callable: Função matmul(A, B) -> C
    """
    def _matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return np.dot(A, B)
    
    return _matmul


@pytest.fixture
def print_matrix_debug() -> callable:
    """
    Fixture que retorna função para imprimir matriz (debug).
    
    Returns:
        callable: Função print_mat(mat, name)
    """
    def _print(mat: np.ndarray, name: str = "Matrix"):
        print(f"\n{name} shape: {mat.shape}")
        print(mat[:4, :4] if mat.ndim == 2 else mat[:16])
    
    return _print


# =============================================================================
# FIXTURES DE BUILD/COMPILAÇÃO
# =============================================================================

@pytest.fixture(scope="session")
def emulation_lib_path() -> Optional[Path]:
    """
    Fixture que retorna caminho para biblioteca de emulação compilada.
    
    Returns:
        Optional[Path]: Caminho da DLL/.so ou None se não encontrada
    """
    # Procurar em vários locais possíveis
    possible_paths = [
        Path(__file__).parent.parent.parent / "src" / "inference_pio" / "plugins" / "flash_attention" / "build",
        Path(__file__).parent.parent.parent / "build" / "lib",
        Path(__file__).parent / "build",
    ]
    
    for base_path in possible_paths:
        # Procurar DLL no Windows
        dll_path = base_path / "test_emulation.dll"
        if dll_path.exists():
            return dll_path
        
        # Procurar .so no Linux
        so_path = base_path / "libtest_emulation.so"
        if so_path.exists():
            return so_path
    
    return None


@pytest.fixture
def load_emulation_lib(emulation_lib_path: Optional[Path]) -> Optional[ctypes.CDLL]:
    """
    Fixture que carrega biblioteca de emulação.
    
    Args:
        emulation_lib_path: Caminho da biblioteca
        
    Returns:
        Optional[ctypes.CDLL]: Biblioteca carregada ou None
    """
    if emulation_lib_path is None:
        return None
    
    try:
        return ctypes.CDLL(str(emulation_lib_path))
    except Exception as e:
        print(f"Warning: Could not load emulation lib: {e}")
        return None


# =============================================================================
# HOOKS DE SETUP/TEARDOWN
# =============================================================================

def pytest_configure(config):
    """
    Configuração inicial do pytest.
    
    Adiciona marks personalizados para testes.
    """
    config.addinivalue_line(
        "markers", "cuda: mark test as requiring CUDA device"
    )
    config.addinivalue_line(
        "markers", "pascal: mark test as Pascal-specific (sm_61)"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "numerical: mark test as numerical validation"
    )
    config.addinivalue_line(
        "markers", "performance: mark test as performance benchmark"
    )


def pytest_collection_modifyitems(config, items):
    """
    Modifica coleção de itens de teste.
    
    Adiciona marks automaticamente baseado no nome do teste.
    """
    for item in items:
        name = item.nodeid.lower()
        
        # Adicionar mark 'cuda' automaticamente
        if 'kernel' in name or 'device' in name or 'cuda' in name:
            item.add_marker(pytest.mark.cuda)
        
        # Adicionar mark 'pascal' automaticamente
        if 'pascal' in name or 'sm61' in name or 'sm_61' in name:
            item.add_marker(pytest.mark.pascal)
        
        # Adicionar mark 'slow' para benchmarks
        if 'benchmark' in name or 'performance' in name:
            item.add_marker(pytest.mark.slow)
