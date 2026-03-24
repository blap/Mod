"""
===============================================================================
Fixtures para Testes TDD - Otimizações Pascal (Registers & Occupancy)
===============================================================================

@file conftest.py

@brief Fixtures reutilizáveis para testes de otimizações de CUDA kernels

@details
Este módulo fornece fixtures reutilizáveis para testes de otimizações:
- Compilação NVCC com flags verbose
- Query de propriedades do dispositivo CUDA
- Métricas de occupancy e registers
- Validação de shared memory
- Benchmarks de performance

Arquitetura: sm_61 (Pascal - GTX 10xx)
CUDA: 12.9+

Fixtures Principais:
1. nvcc_compiler - Compilador NVCC configurado
2. cuda_device_props - Propriedades do dispositivo
3. occupancy_calculator - Calculadora de occupancy
4. kernel_metrics - Métricas de kernel compilado

@author Inference PIO Team
@date 2026-03-16
===============================================================================
"""

import pytest
import numpy as np
import ctypes
import os
import re
import subprocess
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
from dataclasses import dataclass


# =============================================================================
# DATA CLASSES PARA MÉTRICAS
# =============================================================================

@dataclass
class KernelMetrics:
    """
    Classe para armazenar métricas de kernel compilado.

    Attributes:
        registers_per_thread: Número de registers por thread
        shared_memory_per_block: Shared memory por block em bytes
        occupancy: Occupancy percentage (0.0-1.0)
        warps_per_sm: Warps ativos por SM
    """
    registers_per_thread: int
    shared_memory_per_block: int
    occupancy: float
    warps_per_sm: int


@dataclass
class DeviceProperties:
    """
    Classe para armazenar propriedades do dispositivo CUDA.

    Attributes:
        compute_capability: (major, minor)
        max_threads_per_sm: Máximo de threads por SM
        max_warps_per_sm: Máximo de warps por SM
        shared_mem_per_sm: Shared memory por SM em bytes
        registers_per_sm: Registers por SM
        max_threads_per_block: Máximo de threads por block
        max_blocks_per_sm: Máximo de blocks por SM (Pascal: 32)
    """
    compute_capability: Tuple[int, int]
    max_threads_per_sm: int
    max_warps_per_sm: int
    shared_mem_per_sm: int
    registers_per_sm: int
    max_threads_per_block: int
    max_blocks_per_sm: int = 32  # Padrão para Pascal (sm_61)


# =============================================================================
# CONFIGURAÇÃO DE DISPOSITIVO CUDA
# =============================================================================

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
def device_properties(cuda_available: bool, cuda_device: int) -> Optional[DeviceProperties]:
    """
    Fixture que retorna propriedades do dispositivo CUDA.

    Args:
        cuda_available: Se CUDA está disponível
        cuda_device: ID do dispositivo

    Returns:
        DeviceProperties: Propriedades do dispositivo ou None
    """
    if not cuda_available:
        return None

    try:
        import torch
        prop = torch.cuda.get_device_properties(cuda_device)

        # Nota: PyTorch não expõe max_threads_per_block diretamente
        # Usar valor padrão CUDA (1024) para todos os dispositivos
        max_threads_per_block = 1024

        # max_blocks_per_sm para Pascal (sm_61) é 32
        max_blocks_per_sm = 32

        return DeviceProperties(
            compute_capability=(prop.major, prop.minor),
            max_threads_per_sm=prop.max_threads_per_multi_processor,
            max_warps_per_sm=prop.max_threads_per_multi_processor // 32,
            shared_mem_per_sm=getattr(prop, 'shared_memory_per_multiprocessor', 48 * 1024),
            registers_per_sm=65536,  # Típico para Pascal
            max_threads_per_block=max_threads_per_block,
            max_blocks_per_sm=max_blocks_per_sm
        )
    except Exception as e:
        print(f"Warning: Could not get device properties: {e}")
        return None


@pytest.fixture(scope="session")
def is_pascal_gpu(device_properties: Optional[DeviceProperties]) -> bool:
    """
    Fixture que verifica se o GPU é Pascal (sm_61).

    Args:
        device_properties: Propriedades do dispositivo

    Returns:
        bool: True se for Pascal
    """
    if device_properties is None:
        return False
    return device_properties.compute_capability[0] == 6 and \
           device_properties.compute_capability[1] == 1


@pytest.fixture(scope="session")
def compute_capability(device_properties: Optional[DeviceProperties]) -> Optional[str]:
    """
    Fixture que retorna compute capability como string.

    Args:
        device_properties: Propriedades do dispositivo

    Returns:
        Optional[str]: "sm_61" ou None
    """
    if device_properties is None:
        return None
    return f"sm_{device_properties.compute_capability[0]}{device_properties.compute_capability[1]}"


# =============================================================================
# FIXTURES DE COMPILAÇÃO NVCC
# =============================================================================

@pytest.fixture(scope="session")
def nvcc_path() -> str:
    """
    Fixture que retorna caminho para compilador NVCC.

    Returns:
        str: Caminho para nvcc
    """
    # Procurar em locais comuns
    possible_paths = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\nvcc.exe",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\nvcc.exe",
    ]

    # Verificar PATH primeiro
    try:
        result = subprocess.run(["where", "nvcc"], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip().split('\n')[0].strip()
    except Exception:
        pass

    # Verificar caminhos fixos
    for path in possible_paths:
        if os.path.exists(path):
            return path

    # Fallback para nvcc no PATH
    return "nvcc"


@pytest.fixture(scope="session")
def nvcc_compiler(nvcc_path: str, compute_capability: Optional[str]) -> Dict[str, Any]:
    """
    Fixture que retorna configuração do compilador NVCC.

    Args:
        nvcc_path: Caminho para nvcc
        compute_capability: Compute capability do dispositivo

    Returns:
        Dict[str, Any]: Configuração de compilação
    """
    arch = compute_capability if compute_capability else "sm_61"

    return {
        "compiler": nvcc_path,
        "arch": arch,
        "base_flags": [
            f"-arch={arch}",
            "--ptxas-options=-v",
            "--ptxas-options=--verbose",
        ],
        "optimization_flags": [
            "-O3",
            "--use_fast_math",
        ],
        "debug_flags": [
            "-G",
            "-g",
        ],
    }


@pytest.fixture(scope="session")
def pascal_kernel_path() -> Path:
    """
    Fixture que retorna caminho para kernel Pascal otimizado.

    Returns:
        Path: Caminho para o arquivo .cu
    """
    # Procurar em vários locais possíveis
    possible_paths = [
        Path(__file__).parent.parent.parent / "src" / "inference_pio" / "plugins" / "flash_attention" / "flash_attention_pascal_optimized.cu",
        Path(__file__).parent.parent.parent / "src" / "inference_pio" / "plugins" / "flash_attention" / "flash_attention_pascal_optimized_v2.cu",
        Path(__file__).parent.parent.parent / "flash_attention_pascal_optimized.cu",
    ]

    for path in possible_paths:
        if path.exists():
            return path

    # Retornar o primeiro caminho mesmo se não existir (para testes de erro)
    return possible_paths[0]


# =============================================================================
# FIXTURES DE REGISTERS
# =============================================================================

@pytest.fixture
def target_registers_min() -> int:
    """
    Fixture que retorna mínimo de registers esperado.

    Returns:
        int: 24 registers (mínimo para performance razoável)
    """
    return 24


@pytest.fixture
def target_registers_max() -> int:
    """
    Fixture que retorna máximo de registers permitido.

    Returns:
        int: 63 registers (limite Pascal)
    """
    return 63


@pytest.fixture
def optimal_registers() -> int:
    """
    Fixture que retorna número ótimo de registers.

    Returns:
        int: 32 registers (ótimo para occupancy)
    """
    return 32


# =============================================================================
# FIXTURES DE OCCUPANCY
# =============================================================================

@pytest.fixture
def target_occupancy_min() -> float:
    """
    Fixture que retorna occupancy mínima esperada.

    Returns:
        float: 50% occupancy mínima
    """
    return 0.50


@pytest.fixture
def optimal_occupancy() -> float:
    """
    Fixture que retorna occupancy ótima.

    Returns:
        float: 75% occupancy ótima
    """
    return 0.75


@pytest.fixture
def threads_per_block() -> int:
    """
    Fixture que retorna threads por block padrão.

    Returns:
        int: 512 threads
    """
    return 512


@pytest.fixture
def blocks_per_sm() -> int:
    """
    Fixture que retorna blocks por SM padrão.

    Returns:
        int: 2 blocks
    """
    return 2


# =============================================================================
# FIXTURES DE SHARED MEMORY
# =============================================================================

@pytest.fixture
def shared_memory_limit() -> int:
    """
    Fixture que retorna limite de shared memory.

    Returns:
        int: 48KB em bytes
    """
    return 48 * 1024


@pytest.fixture
def shared_memory_optimal() -> int:
    """
    Fixture que retorna shared memory ótima.

    Returns:
        int: 32KB em bytes (para deixar espaço)
    """
    return 32 * 1024


@pytest.fixture
def tile_sizes() -> Dict[str, int]:
    """
    Fixture que retorna tile sizes padrão.

    Returns:
        Dict[str, int]: {TILE_M, TILE_N, head_dim}
    """
    return {
        "TILE_M": 16,
        "TILE_N": 16,
        "head_dim": 64
    }


# =============================================================================
# FIXTURES DE PERFORMANCE
# =============================================================================

@pytest.fixture
def performance_warmup() -> int:
    """
    Fixture que retorna número de iterações de warmup.

    Returns:
        int: 5 iterações
    """
    return 5


@pytest.fixture
def performance_iterations() -> int:
    """
    Fixture que retorna número de iterações de benchmark.

    Returns:
        int: 10 iterações
    """
    return 10


@pytest.fixture
def target_speedup() -> float:
    """
    Fixture que retorna speedup mínimo esperado.

    Returns:
        float: 3.0x speedup
    """
    return 3.0


@pytest.fixture
def flash_attention_shapes() -> List[Dict[str, int]]:
    """
    Fixture que retorna shapes para testes de Flash Attention.

    Returns:
        List[Dict[str, int]]: Lista de shapes
    """
    return [
        {"batch_size": 2, "num_heads": 4, "seq_len": 64, "head_dim": 64},
        {"batch_size": 4, "num_heads": 8, "seq_len": 128, "head_dim": 64},
        {"batch_size": 1, "num_heads": 2, "seq_len": 256, "head_dim": 64},
        {"batch_size": 2, "num_heads": 4, "seq_len": 128, "head_dim": 128},
    ]


# =============================================================================
# FIXTURES DE TOLERÂNCIA NUMÉRICA
# =============================================================================

@pytest.fixture
def numerical_tolerance() -> float:
    """
    Fixture que retorna tolerância para validação numérica.

    Returns:
        float: 1e-5 tolerância
    """
    return 1e-5


@pytest.fixture
def loose_tolerance() -> float:
    """
    Fixture que retorna tolerância ampla.

    Returns:
        float: 1e-3 tolerância
    """
    return 1e-3


@pytest.fixture
def strict_tolerance() -> float:
    """
    Fixture que retorna tolerância estrita.

    Returns:
        float: 1e-7 tolerância
    """
    return 1e-7


# =============================================================================
# UTILITÁRIOS DE COMPILAÇÃO
# =============================================================================

@pytest.fixture
def compile_kernel() -> callable:
    """
    Fixture que retorna função para compilar kernel CUDA.

    Returns:
        callable: Função compile(source, flags) -> (success, output)
    """
    def _compile(source_path: Path, flags: List[str] = None,
                 nvcc_path: str = "nvcc") -> Tuple[bool, str, str]:
        """
        Compilar kernel CUDA.

        Args:
            source_path: Caminho para arquivo .cu
            flags: Flags de compilação
            nvcc_path: Caminho para nvcc

        Returns:
            Tuple[bool, str, str]: (success, stdout, stderr)
        """
        if not source_path.exists():
            return (False, "", f"Source file not found: {source_path}")

        cmd = [nvcc_path]
        if flags:
            cmd.extend(flags)
        cmd.append(str(source_path))

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120
            )
            return (result.returncode == 0, result.stdout, result.stderr)
        except subprocess.TimeoutExpired:
            return (False, "", "Compilation timeout")
        except Exception as e:
            return (False, "", str(e))

    return _compile


@pytest.fixture
def extract_register_count() -> callable:
    """
    Fixture que retorna função para extrair register count.

    Returns:
        callable: Função extract(stderr) -> int ou None
    """
    def _extract(compilation_stderr: str) -> Optional[int]:
        """
        Extrair register count do output de compilação.

        Args:
            compilation_stderr: Output stderr da compilação

        Returns:
            Optional[int]: Número de registers ou None
        """
        # Padrão 1: "Registers per thread: N"
        match = re.search(r'Registers per thread:\s*(\d+)', compilation_stderr)
        if match:
            return int(match.group(1))

        # Padrão 2: "Register file usage: N"
        match = re.search(r'Register file usage:\s*(\d+)', compilation_stderr)
        if match:
            return int(match.group(1))

        # Padrão 3: "ptxas .reg = N"
        match = re.search(r'\.reg\s*=\s*(\d+)', compilation_stderr)
        if match:
            return int(match.group(1))

        return None

    return _extract


@pytest.fixture
def calculate_occupancy() -> callable:
    """
    Fixture que retorna função para calcular occupancy.

    Returns:
        callable: Função calculate(device_props, threads_per_block) -> float
    """
    def _calculate(device_props: DeviceProperties,
                   threads_per_block: int,
                   blocks_per_sm: int) -> float:
        """
        Calcular occupancy teórico.

        Args:
            device_props: Propriedades do dispositivo
            threads_per_block: Threads por block
            blocks_per_sm: Blocks por SM

        Returns:
            float: Occupancy (0.0-1.0)
        """
        warps_per_block = threads_per_block // 32
        active_warps_per_sm = warps_per_block * blocks_per_sm
        occupancy = active_warps_per_sm / device_props.max_warps_per_sm
        return min(occupancy, 1.0)

    return _calculate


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
    config.addinivalue_line(
        "markers", "registers: mark test as register usage validation"
    )
    config.addinivalue_line(
        "markers", "occupancy: mark test as occupancy validation"
    )
    config.addinivalue_line(
        "markers", "shared_memory: mark test as shared memory validation"
    )


def pytest_collection_modifyitems(config, items):
    """
    Modifica coleção de itens de teste.

    Adiciona marks automaticamente baseado no nome do teste.
    """
    for item in items:
        name = item.nodeid.lower()

        # Adicionar marks automaticamente
        if 'register' in name:
            item.add_marker(pytest.mark.registers)

        if 'occupancy' in name:
            item.add_marker(pytest.mark.occupancy)

        if 'shared' in name or 'smem' in name:
            item.add_marker(pytest.mark.shared_memory)

        if 'performance' in name or 'benchmark' in name or 'speedup' in name:
            item.add_marker(pytest.mark.performance)

        if 'numerical' in name or 'validation' in name:
            item.add_marker(pytest.mark.numerical)

        if 'pascal' in name or 'sm61' in name or 'sm_61' in name:
            item.add_marker(pytest.mark.pascal)
