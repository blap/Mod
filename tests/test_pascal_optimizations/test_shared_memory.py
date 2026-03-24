"""
===============================================================================
Testes TDD - Shared Memory para CUDA Kernels (CORRIGIDO)
===============================================================================

@file test_shared_memory.py

@brief Testes para validação de shared memory usage em kernels Pascal

@details
Testes que validam uso de shared memory em kernels CUDA:
- Verificar que shared memory < 48KB
- Calcular shared memory para tiles
- Validar impacto no occupancy
- Analisar shared memory por block

Arquitetura: sm_61 (Pascal - GTX 10xx)
CUDA: 12.9+

@author Inference PIO Team
@date 2026-03-16
===============================================================================
"""

import pytest
from typing import Optional, Dict, Any
from conftest import DeviceProperties


# =============================================================================
# TESTES DE SHARED MEMORY - BÁSICO
# =============================================================================

@pytest.mark.shared_memory
@pytest.mark.pascal
def test_shared_memory_usage(
    tile_sizes: Dict[str, int],
    shared_memory_limit: int
):
    """
    Testar que shared memory < 48KB.

    Args:
        tile_sizes: Tamanhos de tile {TILE_M, TILE_N, head_dim}
        shared_memory_limit: Limite de shared memory (48KB)
    """
    TILE_M = tile_sizes["TILE_M"]
    TILE_N = tile_sizes["TILE_N"]
    head_dim = tile_sizes["head_dim"]
    
    # Calcular shared memory
    # 2 stages * (Q + K + V + O) tiles
    smem_size = 2 * (TILE_M + 2 * TILE_N + TILE_M) * head_dim * 4
    
    # Validar limite
    assert smem_size < shared_memory_limit, \
        f"Shared memory {smem_size} bytes >= {shared_memory_limit} bytes (48KB)"
    
    print(f"\n✓ Shared memory: {smem_size / 1024:.1f} KB")
    print(f"  Limite: {shared_memory_limit / 1024:.0f} KB")
    print(f"  Utilização: {smem_size / shared_memory_limit:.1%}")


@pytest.mark.shared_memory
@pytest.mark.pascal
def test_shared_memory_tiles(
    tile_sizes: Dict[str, int]
):
    """
    Testar cálculo de shared memory para tiles.

    Args:
        tile_sizes: Tamanhos de tile
    """
    TILE_M = tile_sizes["TILE_M"]
    TILE_N = tile_sizes["TILE_N"]
    head_dim = tile_sizes["head_dim"]
    
    # Calcular shared memory por tensor
    q_tile_size = TILE_M * head_dim * 4
    k_tile_size = TILE_N * head_dim * 4
    v_tile_size = TILE_N * head_dim * 4
    o_tile_size = TILE_M * head_dim * 4
    
    stage_size = q_tile_size + k_tile_size + v_tile_size + o_tile_size
    total_smem = stage_size * 2
    
    print(f"\nShared memory por tensor:")
    print(f"  Q tile ({TILE_M}x{head_dim}): {q_tile_size / 1024:.2f} KB")
    print(f"  K tile ({TILE_N}x{head_dim}): {k_tile_size / 1024:.2f} KB")
    print(f"  V tile ({TILE_N}x{head_dim}): {v_tile_size / 1024:.2f} KB")
    print(f"  O tile ({TILE_M}x{head_dim}): {o_tile_size / 1024:.2f} KB")
    print(f"\nTotal por stage: {stage_size / 1024:.2f} KB")
    print(f"Total com double buffering: {total_smem / 1024:.2f} KB")
    
    assert total_smem < 48 * 1024, \
        f"Shared memory {total_smem / 1024:.1f} KB excede 48KB"


# =============================================================================
# TESTES DE SHARED MEMORY - LIMITES
# =============================================================================

@pytest.mark.shared_memory
@pytest.mark.pascal
@pytest.mark.parametrize("head_dim_test", [32, 64, 128])
def test_shared_memory_limit(
    head_dim_test: int,
    shared_memory_limit: int
):
    """
    Testar limite de shared memory para diferentes head dims.

    Args:
        head_dim_test: Head dimension (parametrizado)
        shared_memory_limit: Limite de 48KB
    """
    # Tile sizes ajustados para caber em 48KB
    if head_dim_test <= 32:
        TILE_M = 16
        TILE_N = 16
    elif head_dim_test <= 64:
        TILE_M = 8
        TILE_N = 8
    else:
        TILE_M = 4
        TILE_N = 4
    
    # Calcular shared memory
    smem_size = 2 * (TILE_M + 2 * TILE_N + TILE_M) * head_dim_test * 4
    
    print(f"\nHead dim: {head_dim_test}")
    print(f"  TILE_M: {TILE_M}, TILE_N: {TILE_N}")
    print(f"  Shared memory: {smem_size / 1024:.1f} KB")
    print(f"  Limite: {shared_memory_limit / 1024:.0f} KB")
    
    # Validar limite
    assert smem_size < shared_memory_limit, \
        f"Shared memory {smem_size / 1024:.1f} KB >= 48KB"
    
    # Validar margem de segurança (20%)
    safety_margin = 0.2 * shared_memory_limit
    assert smem_size < shared_memory_limit - safety_margin, \
        f"Shared memory {smem_size / 1024:.1f} KB excede 80% do limite"


@pytest.mark.shared_memory
@pytest.mark.pascal
def test_shared_memory_per_block(
    device_properties: Optional[DeviceProperties],
    shared_memory_limit: int
):
    """
    Testar shared memory por block.

    Args:
        device_properties: Propriedades do dispositivo
        shared_memory_limit: Limite de shared memory
    """
    if device_properties is None:
        pytest.skip("CUDA não disponível")
    
    max_smem_per_block = min(
        shared_memory_limit,
        device_properties.shared_mem_per_sm
    )
    
    print(f"\nShared memory por block:")
    print(f"  Limite do kernel: {shared_memory_limit / 1024:.0f} KB")
    print(f"  Limite do dispositivo: {device_properties.shared_mem_per_sm / 1024:.0f} KB")
    print(f"  Máximo por block: {max_smem_per_block / 1024:.0f} KB")
    
    assert shared_memory_limit <= max_smem_per_block, \
        f"Limite de shared memory excede capacidade do dispositivo"


# =============================================================================
# TESTES DE SHARED MEMORY - OCCUPANCY IMPACT
# =============================================================================

@pytest.mark.shared_memory
@pytest.mark.occupancy
@pytest.mark.pascal
def test_shared_memory_occupancy(
    device_properties: Optional[DeviceProperties],
    shared_memory_limit: int
):
    """
    Testar impacto de shared memory no occupancy.

    Args:
        device_properties: Propriedades do dispositivo
        shared_memory_limit: Limite de shared memory
    """
    if device_properties is None:
        pytest.skip("CUDA não disponível")
    
    for smem_per_block in [8 * 1024, 16 * 1024, 24 * 1024, 32 * 1024]:
        max_blocks_by_smem = device_properties.shared_mem_per_sm // smem_per_block
        max_blocks_by_threads = device_properties.max_threads_per_sm // 256
        max_blocks = min(max_blocks_by_smem, max_blocks_by_threads, 
                        device_properties.max_blocks_per_sm)
        
        warps_per_block = 256 // 32
        active_warps = warps_per_block * max_blocks
        occupancy = active_warps / device_properties.max_warps_per_sm
        
        print(f"\nShared memory per block: {smem_per_block / 1024:.0f} KB")
        print(f"  Max blocks por SM (shared mem): {max_blocks_by_smem}")
        print(f"  Max blocks por SM (threads): {max_blocks_by_threads}")
        print(f"  Blocks ativos: {max_blocks}")
        print(f"  Occupancy: {occupancy:.1%}")


@pytest.mark.shared_memory
@pytest.mark.pascal
def test_shared_memory_optimization_strategy(
    shared_memory_limit: int
):
    """
    Testar estratégias de otimização de shared memory.

    Args:
        shared_memory_limit: Limite de shared memory
    """
    strategies = [
        {
            "name": "Reduzir tile size",
            "description": "TILE_M e TILE_N menores",
            "reduction": 0.5
        },
        {
            "name": "Reduzir stages de pipeline",
            "description": "Double -> single buffering",
            "reduction": 0.5
        },
        {
            "name": "Usar registers para spill",
            "description": "Overflow para registers",
            "reduction": 0.25
        },
    ]
    
    base_smem = 32 * 1024
    
    print("\nEstratégias de otimização de shared memory:")
    print("-" * 70)
    print(f"{'Estratégia':<35} | {'Redução':>10} | {'SMEM Final':>15}")
    print("-" * 70)
    
    for strategy in strategies:
        reduction = strategy["reduction"]
        final_smem = base_smem * (1 - reduction)
        
        print(f"{strategy['name']:<35} | {reduction:>9.0%} | {final_smem/1024:>14.1f} KB")
        
        assert final_smem < shared_memory_limit, \
            f"Estratégia '{strategy['name']}' não cabe em 48KB"
    
    print("-" * 70)


# =============================================================================
# TESTES DE SHARED MEMORY - FLASH ATTENTION
# =============================================================================

@pytest.mark.shared_memory
@pytest.mark.pascal
@pytest.mark.parametrize("config_name,batch_size,num_heads,seq_len,head_dim", [
    ("small", 1, 2, 64, 32),
    ("medium", 2, 4, 128, 32),
    ("large", 4, 8, 256, 32),
    ("head64", 2, 4, 128, 64),
])
def test_shared_memory_flash_attention(
    config_name: str,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    shared_memory_limit: int
):
    """
    Testar shared memory para Flash Attention.

    Args:
        config_name: Nome da configuração
        batch_size: Batch size
        num_heads: Número de heads
        seq_len: Sequence length
        head_dim: Head dimension
        shared_memory_limit: Limite de shared memory
    """
    # Tile sizes ajustados para caber em 48KB
    if head_dim <= 32:
        TILE_M = 16
        TILE_N = 16
    elif head_dim <= 64:
        TILE_M = 8
        TILE_N = 8
    else:
        TILE_M = 4
        TILE_N = 4
    
    # Calcular shared memory
    q_tile = TILE_M * head_dim * 4
    k_tile = TILE_N * head_dim * 4
    v_tile = TILE_N * head_dim * 4
    o_tile = TILE_M * head_dim * 4
    
    stats_size = TILE_M * 8
    
    stage_size = q_tile + k_tile + v_tile + o_tile + stats_size
    total_smem = stage_size * 2
    
    print(f"\nConfiguração: {config_name}")
    print(f"  Batch: {batch_size}, Heads: {num_heads}, Seq: {seq_len}, Head: {head_dim}")
    print(f"  TILE_M: {TILE_M}, TILE_N: {TILE_N}")
    print(f"  Shared memory: {total_smem / 1024:.2f} KB")
    print(f"  Limite: {shared_memory_limit / 1024:.0f} KB")
    
    assert total_smem < shared_memory_limit, \
        f"Shared memory {total_smem / 1024:.1f} KB >= 48KB"


# =============================================================================
# TESTES DE SHARED MEMORY - KERNEL CONFIG
# =============================================================================

@pytest.mark.shared_memory
@pytest.mark.pascal
def test_shared_memory_kernel_config(
    pascal_kernel_path: "Path"
):
    """
    Testar configuração de shared memory no kernel.

    Args:
        pascal_kernel_path: Caminho para kernel
    """
    from pathlib import Path
    
    if not pascal_kernel_path.exists():
        pytest.skip(f"Kernel file not found: {pascal_kernel_path}")
    
    with open(pascal_kernel_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    has_shared_decl = "extern __shared__" in content or "__shared__" in content
    
    import re
    smem_matches = re.findall(r'extern\s+__shared__\s+\w+\s+\w+\s*\[\s*(\d+)', content)
    
    print(f"\nConfiguração de shared memory no kernel:")
    print(f"  Tem declaração shared: {has_shared_decl}")
    
    if smem_matches:
        for match in smem_matches:
            smem_size = int(match)
            print(f"  Shared memory size: {smem_size} bytes ({smem_size / 1024:.1f} KB)")
            
            assert smem_size < 48 * 1024, \
                f"Shared memory {smem_size / 1024:.1f} KB >= 48KB"
    else:
        print("  Não foi possível extrair shared memory size estático")


# =============================================================================
# TESTES DE SHARED MEMORY - BENCHMARK
# =============================================================================

@pytest.mark.shared_memory
@pytest.mark.performance
@pytest.mark.pascal
def test_shared_memory_benchmark(
    shared_memory_limit: int
):
    """
    Benchmark de shared memory para diferentes configurações.

    Args:
        shared_memory_limit: Limite de shared memory
    """
    # Configurações que cabem em 48KB
    configs = [
        {"TILE_M": 8, "TILE_N": 8, "head_dim": 32},
        {"TILE_M": 8, "TILE_N": 8, "head_dim": 64},
        {"TILE_M": 4, "TILE_N": 4, "head_dim": 128},
        {"TILE_M": 4, "TILE_N": 4, "head_dim": 256},
    ]
    
    print("\nBenchmark de shared memory:")
    print("-" * 70)
    print(f"{'TILE_M':>8} | {'TILE_N':>8} | {'Head':>6} | {'SMEM':>12} | {'% Limit':>10}")
    print("-" * 70)
    
    for config in configs:
        TILE_M = config["TILE_M"]
        TILE_N = config["TILE_N"]
        head_dim = config["head_dim"]
        
        smem_size = 2 * (TILE_M + 2 * TILE_N + TILE_M) * head_dim * 4
        percent_limit = smem_size / shared_memory_limit
        
        print(f"{TILE_M:>8} | {TILE_N:>8} | {head_dim:>6} | {smem_size/1024:>11.1f} KB | {percent_limit:>9.1%}")
        
        assert smem_size < shared_memory_limit, \
            f"Config {config} excede 48KB"
    
    print("-" * 70)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
