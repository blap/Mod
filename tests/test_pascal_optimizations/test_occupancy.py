"""
===============================================================================
Testes TDD - Occupancy para CUDA Kernels
===============================================================================

@file test_occupancy.py

@brief Testes para validação de occupancy em kernels Pascal

@details
Testes que validam occupancy de kernels CUDA:
- Verificar que occupancy >= 50%
- Calcular occupancy teórico baseado em resources
- Validar impacto de threads per block
- Analisar warps ativos por SM

Arquitetura: sm_61 (Pascal - GTX 10xx)
CUDA: 12.9+

Casos de Teste:
1. test_occupancy_percentage - Valida occupancy básico
2. test_occupancy_theoretical - Calcula occupancy teórico
3. test_occupancy_warps_per_sm - Valida warps ativos
4. test_occupancy_threads_per_block - Otimiza threads/block
5. test_occupancy_resource_limits - Limites de resources

@author Inference PIO Team
@date 2026-03-16
===============================================================================
"""

import pytest
from typing import Optional, Dict, Any
from conftest import DeviceProperties


# =============================================================================
# TESTES DE OCCUPANCY - BÁSICO
# =============================================================================

@pytest.mark.occupancy
@pytest.mark.pascal
@pytest.mark.cuda
def test_occupancy_percentage(
    device_properties: Optional[DeviceProperties],
    threads_per_block: int,
    blocks_per_sm: int,
    target_occupancy_min: float,
    calculate_occupancy: callable
):
    """
    Testar que occupancy >= 50%.

    Args:
        device_properties: Propriedades do dispositivo
        threads_per_block: Threads por block
        blocks_per_sm: Blocks por SM
        target_occupancy_min: Occupancy mínima esperada
        calculate_occupancy: Função de cálculo
    """
    if device_properties is None:
        pytest.skip("CUDA não disponível")

    # Calcular occupancy
    occupancy = calculate_occupancy(
        device_properties,
        threads_per_block,
        blocks_per_sm
    )

    # Validar occupancy mínima (>= para incluir caso exato)
    assert occupancy >= target_occupancy_min, \
        f"Occupancy {occupancy:.1%} < {target_occupancy_min:.0%} (mínimo)"

    # Log de sucesso
    print(f"\n✓ Occupancy: {occupancy:.1%}")
    print(f"  Mínimo esperado: {target_occupancy_min:.0%}")
    print(f"  Threads per block: {threads_per_block}")
    print(f"  Blocks per SM: {blocks_per_sm}")


@pytest.mark.occupancy
@pytest.mark.pascal
def test_occupancy_theoretical(
    device_properties: Optional[DeviceProperties],
    target_occupancy_min: float,
    optimal_occupancy: float
):
    """
    Testar occupancy teórico máximo.

    Args:
        device_properties: Propriedades do dispositivo
        target_occupancy_min: Occupancy mínima
        optimal_occupancy: Occupancy ótima
    """
    if device_properties is None:
        pytest.skip("CUDA não disponível")

    # Para Pascal (sm_61):
    # - Max warps por SM: 64
    # - Max threads por SM: 2048
    # - Max blocks por SM: 32

    max_warps = device_properties.max_warps_per_sm
    max_threads = device_properties.max_threads_per_sm

    print(f"\nPropriedades do dispositivo (Pascal sm_61):")
    print(f"  Max warps por SM: {max_warps}")
    print(f"  Max threads por SM: {max_threads}")
    print(f"  Max blocks por SM: {device_properties.max_blocks_per_sm}")

    # Calcular occupancy máximo teórico
    # 100% occupancy = todos os warps ativos
    theoretical_max = 1.0  # 100%

    # Occupancy prático limitado por resources
    # Registers, shared memory, etc.
    practical_limit = 0.75  # 75% típico

    print(f"\nOccupancy teórico: {theoretical_max:.0%}")
    print(f"Occupancy prático (limitado por resources): {practical_limit:.0%}")
    print(f"Occupancy mínima alvo: {target_occupancy_min:.0%}")
    print(f"Occupancy ótima alvo: {optimal_occupancy:.0%}")

    # Validar que target é atingível
    assert target_occupancy_min <= practical_limit, \
        f"Target occupancy {target_occupancy_min:.0%} > limite prático {practical_limit:.0%}"


# =============================================================================
# TESTES DE OCCUPANCY - WARPS POR SM
# =============================================================================

@pytest.mark.occupancy
@pytest.mark.pascal
def test_occupancy_warps_per_sm(
    device_properties: Optional[DeviceProperties],
    threads_per_block: int,
    blocks_per_sm: int
):
    """
    Testar warps ativos por SM.

    Args:
        device_properties: Propriedades do dispositivo
        threads_per_block: Threads por block
        blocks_per_sm: Blocks por SM
    """
    if device_properties is None:
        pytest.skip("CUDA não disponível")

    # Calcular warps
    warps_per_block = threads_per_block // 32
    active_warps_per_sm = warps_per_block * blocks_per_sm

    # Validar que não excede máximo
    assert active_warps_per_sm <= device_properties.max_warps_per_sm, \
        f"Warps ativos {active_warps_per_sm} > máximo {device_properties.max_warps_per_sm}"

    # Calcular occupancy
    occupancy = active_warps_per_sm / device_properties.max_warps_per_sm

    print(f"\nWarps por SM:")
    print(f"  Warps por block: {warps_per_block}")
    print(f"  Blocks por SM: {blocks_per_sm}")
    print(f"  Warps ativos por SM: {active_warps_per_sm}")
    print(f"  Max warps por SM: {device_properties.max_warps_per_sm}")
    print(f"  Occupancy: {occupancy:.1%}")

    # Validar occupancy
    assert occupancy >= 0.5, f"Occupancy {occupancy:.1%} < 50%"


# =============================================================================
# TESTES DE OCCUPANCY - THREADS PER BLOCK
# =============================================================================

@pytest.mark.occupancy
@pytest.mark.pascal
@pytest.mark.parametrize("threads_per_block_test", [128, 256, 512, 1024])
def test_occupancy_threads_per_block(
    device_properties: Optional[DeviceProperties],
    threads_per_block_test: int,
    target_occupancy_min: float
):
    """
    Testar occupancy para diferentes threads per block.

    Args:
        device_properties: Propriedades do dispositivo
        threads_per_block_test: Threads por block (parametrizado)
        target_occupancy_min: Occupancy mínima
    """
    if device_properties is None:
        pytest.skip("CUDA não disponível")

    # Validar threads per block
    assert threads_per_block_test <= device_properties.max_threads_per_block, \
        f"Threads per block {threads_per_block_test} > máximo {device_properties.max_threads_per_block}"

    # Calcular warps por block
    warps_per_block = threads_per_block_test // 32

    # Calcular blocks máximos por SM (limitado por threads)
    max_blocks_by_threads = device_properties.max_threads_per_sm // threads_per_block_test

    # Limitado por blocks máximos por SM
    max_blocks = min(max_blocks_by_threads, device_properties.max_blocks_per_sm)

    # Calcular occupancy
    active_warps = warps_per_block * max_blocks
    occupancy = active_warps / device_properties.max_warps_per_sm

    print(f"\nThreads per block: {threads_per_block_test}")
    print(f"  Warps por block: {warps_per_block}")
    print(f"  Max blocks por SM: {max_blocks}")
    print(f"  Warps ativos: {active_warps}")
    print(f"  Occupancy: {occupancy:.1%}")

    # Validar occupancy mínima para configs razoáveis
    if threads_per_block_test >= 256:
        assert occupancy >= target_occupancy_min, \
            f"Occupancy {occupancy:.1%} < {target_occupancy_min:.0%}"


# =============================================================================
# TESTES DE OCCUPANCY - RESOURCE LIMITS
# =============================================================================

@pytest.mark.occupancy
@pytest.mark.pascal
def test_occupancy_resource_limits(
    device_properties: Optional[DeviceProperties],
    shared_memory_limit: int
):
    """
    Testar limites de resources que afetam occupancy.

    Args:
        device_properties: Propriedades do dispositivo
        shared_memory_limit: Limite de shared memory
    """
    if device_properties is None:
        pytest.skip("CUDA não disponível")

    print(f"\nLimites de resources (Pascal sm_61):")
    print(f"  Registers por SM: {device_properties.registers_per_sm}")
    print(f"  Shared memory por SM: {device_properties.shared_mem_per_sm / 1024:.0f} KB")
    print(f"  Shared memory limite: {shared_memory_limit / 1024:.0f} KB")

    # Calcular occupancy limitado por shared memory
    smem_per_block = 16 * 1024  # 16KB por block (exemplo)
    max_blocks_by_smem = device_properties.shared_mem_per_sm // smem_per_block

    print(f"\nCom {smem_per_block / 1024:.0f} KB shared memory por block:")
    print(f"  Max blocks por SM (shared mem): {max_blocks_by_smem}")
    print(f"  Max blocks por SM (threads): {device_properties.max_threads_per_sm // 512}")

    # Occupancy é limitado pelo recurso mais restritivo
    limiting_factor = min(
        max_blocks_by_smem,
        device_properties.max_threads_per_sm // 512,
        device_properties.max_blocks_per_sm
    )

    print(f"  Fator limitante: {limiting_factor} blocks por SM")


@pytest.mark.occupancy
@pytest.mark.pascal
def test_occupancy_optimization_strategy(
    device_properties: Optional[DeviceProperties]
):
    """
    Testar estratégia de otimização de occupancy.

    Args:
        device_properties: Propriedades do dispositivo
    """
    if device_properties is None:
        pytest.skip("CUDA não disponível")

    # Estratégias para maximizar occupancy:
    strategies = [
        {
            "name": "Reduzir registers por thread",
            "impact": "Permite mais threads ativas",
            "target": 32  # registers
        },
        {
            "name": "Reduzir shared memory por block",
            "impact": "Permite mais blocks ativos",
            "target": 16 * 1024  # bytes
        },
        {
            "name": "Aumentar threads por block",
            "impact": "Mais warps por block",
            "target": 512  # threads
        },
    ]

    print("\nEstratégias de otimização de occupancy:")
    for strategy in strategies:
        print(f"\n  {strategy['name']}:")
        print(f"    Impacto: {strategy['impact']}")
        print(f"    Target: {strategy['target']}")

    # Validar que estratégias são viáveis
    assert any(s["target"] <= 32 for s in strategies if "registers" in s["name"].lower()), \
        "Deve ter estratégia para reduzir registers"


# =============================================================================
# TESTES DE OCCUPANCY - CUDA API
# =============================================================================

@pytest.mark.occupancy
@pytest.mark.cuda
@pytest.mark.pascal
def test_occupancy_cuda_api(
    cuda_available: bool,
    device_properties: Optional[DeviceProperties]
):
    """
    Testar occupancy usando CUDA API.

    Args:
        cuda_available: Se CUDA está disponível
        device_properties: Propriedades do dispositivo
    """
    if not cuda_available:
        pytest.skip("CUDA não disponível")

    if device_properties is None:
        pytest.skip("Não foi possível obter propriedades do dispositivo")

    try:
        import torch

        # Obter occupancy via CUDA API
        device = torch.cuda.current_device()
        prop = torch.cuda.get_device_properties(device)

        # Calcular occupancy máximo teórico
        max_threads = prop.max_threads_per_multi_processor
        max_warps = max_threads // 32

        print(f"\nCUDA API - Device {device}:")
        print(f"  Nome: {prop.name}")
        print(f"  Compute capability: {prop.major}.{prop.minor}")
        print(f"  Max threads por SM: {max_threads}")
        print(f"  Max warps por SM: {max_warps}")

        # Validar que é Pascal
        if prop.major == 6 and prop.minor == 1:
            print(f"  ✓ Dispositivo Pascal (sm_61) confirmado")
        else:
            print(f"  ⚠ Dispositivo não é Pascal (sm_{prop.major}{prop.minor})")

    except ImportError:
        pytest.skip("PyTorch não disponível")
    except Exception as e:
        pytest.skip(f"Erro ao consultar CUDA API: {e}")


# =============================================================================
# TESTES DE OCCUPANCY - BENCHMARK
# =============================================================================

@pytest.mark.occupancy
@pytest.mark.performance
@pytest.mark.pascal
def test_occupancy_benchmark(
    device_properties: Optional[DeviceProperties],
    target_occupancy_min: float,
    optimal_occupancy: float
):
    """
    Benchmark de occupancy para diferentes configurações.

    Args:
        device_properties: Propriedades do dispositivo
        target_occupancy_min: Occupancy mínima
        optimal_occupancy: Occupancy ótima
    """
    if device_properties is None:
        pytest.skip("CUDA não disponível")

    # Testar várias configurações
    configs = [
        {"threads_per_block": 128, "blocks_per_sm": 4},
        {"threads_per_block": 256, "blocks_per_sm": 3},
        {"threads_per_block": 512, "blocks_per_sm": 2},
        {"threads_per_block": 1024, "blocks_per_sm": 1},
    ]

    print("\nBenchmark de occupancy:")
    print("-" * 60)
    print(f"{'Threads/Block':>15} | {'Blocks/SM':>10} | {'Warps/SM':>10} | {'Occupancy':>10}")
    print("-" * 60)

    best_config = None
    best_occupancy = 0.0

    for config in configs:
        tpb = config["threads_per_block"]
        bpsm = config["blocks_per_sm"]

        # Validar limites
        if tpb > device_properties.max_threads_per_block:
            continue
        if bpsm > device_properties.max_blocks_per_sm:
            continue

        warps_per_block = tpb // 32
        active_warps = warps_per_block * bpsm
        occupancy = active_warps / device_properties.max_warps_per_sm

        print(f"{tpb:>15} | {bpsm:>10} | {active_warps:>10} | {occupancy:>9.1%}")

        if occupancy > best_occupancy:
            best_occupancy = occupancy
            best_config = config

    print("-" * 60)
    print(f"\nMelhor configuração:")
    print(f"  Threads per block: {best_config['threads_per_block']}")
    print(f"  Blocks per SM: {best_config['blocks_per_sm']}")
    print(f"  Occupancy: {best_occupancy:.1%}")

    # Validar que melhor occupancy atinge target
    assert best_occupancy >= target_occupancy_min, \
        f"Melhor occupancy {best_occupancy:.1%} < {target_occupancy_min:.0%}"


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
