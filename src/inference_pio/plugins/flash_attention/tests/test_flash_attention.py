#!/usr/bin/env python3
"""
Testes Unitários para FlashAttention Plugins

Testa:
- Interface IPlugin
- Execução de atenção (forward/backward)
- Fallback Python quando DLL não disponível
- Plugin Manager (detecção automática)
- Performance (opcional)

Usage:
    python test_flash_attention.py -v

Autor: Inference PIO Team
Data: 2026-03-22
"""

import logging
import math
import sys
import time
from pathlib import Path
from typing import List, Tuple

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from inference_pio.plugins.flash_attention.v2_plugin import FlashAttentionV2Plugin, IPlugin
from inference_pio.plugins.flash_attention.v3_plugin import FlashAttentionV3Plugin
from inference_pio.plugins.flash_attention.plugin_manager import PluginManager, create_flash_attention_plugin

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# UTILITÁRIOS DE TESTE
# ============================================================================


def create_test_tensors(
    batch_size: int = 1,
    num_heads: int = 8,
    seq_len: int = 128,
    head_dim: int = 64,
    seed: float = 0.1,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Cria tensores de teste com valores determinísticos.
    
    Args:
        batch_size: Tamanho do batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        seed: Valor seed para geração
    
    Returns:
        Tuple[Q, K, V]: Tensores de teste
    """
    total_size = batch_size * num_heads * seq_len * head_dim
    
    Q = [(i % 100) * seed for i in range(total_size)]
    K = [((i + 1) % 100) * seed for i in range(total_size)]
    V = [((i + 2) % 100) * seed for i in range(total_size)]
    
    return Q, K, V


def compute_reference_attention(
    Q: List[float],
    K: List[float],
    V: List[float],
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
) -> List[float]:
    """
    Computa atenção de referência em Python puro.
    
    Args:
        Q, K, V: Tensores de entrada
        batch_size, num_heads, seq_len, head_dim: Dimensões
        causal: Se True, aplica máscara causal
    
    Returns:
        Output tensor
    """
    scale = 1.0 / math.sqrt(head_dim)
    total_size = batch_size * num_heads * seq_len * head_dim
    O = [0.0] * total_size
    
    for b in range(batch_size):
        for h in range(num_heads):
            base = (b * num_heads + h) * seq_len * head_dim
            
            scores = [[0.0] * seq_len for _ in range(seq_len)]
            for i in range(seq_len):
                for j in range(seq_len):
                    s = 0.0
                    for d in range(head_dim):
                        s += Q[base + i * head_dim + d] * K[base + j * head_dim + d]
                    scores[i][j] = s * scale
            
            if causal:
                for i in range(seq_len):
                    for j in range(i + 1, seq_len):
                        scores[i][j] = -1e9
            
            P = [[0.0] * seq_len for _ in range(seq_len)]
            for i in range(seq_len):
                max_score = max(scores[i])
                exp_sum = sum(math.exp(scores[i][j] - max_score) for j in range(seq_len))
                for j in range(seq_len):
                    P[i][j] = math.exp(scores[i][j] - max_score) / (exp_sum + 1e-8)
            
            for i in range(seq_len):
                for d in range(head_dim):
                    o_val = 0.0
                    for j in range(seq_len):
                        o_val += P[i][j] * V[base + j * head_dim + d]
                    O[base + i * head_dim + d] = o_val
    
    return O


def tensors_close(
    a: List[float],
    b: List[float],
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> bool:
    """
    Verifica se dois tensores são próximos.
    
    Args:
        a, b: Tensores para comparar
        rtol: Tolerância relativa
        atol: Tolerância absoluta
    
    Returns:
        bool: True se tensores são próximos
    """
    if len(a) != len(b):
        return False
    
    for i in range(len(a)):
        if abs(a[i] - b[i]) > atol + rtol * abs(b[i]):
            return False
    
    return True


# ============================================================================
# TESTES DE INTERFACE IPLUGIN
# ============================================================================


def test_iplugin_interface():
    """Testa se plugins implementam interface IPlugin."""
    logger.info("Teste: Interface IPlugin")
    
    config = {"causal": True, "head_dim": 64}
    
    plugin_v2 = FlashAttentionV2Plugin(config)
    plugin_v3 = FlashAttentionV3Plugin(config)
    
    assert hasattr(plugin_v2, "load"), "V2Plugin deve ter método load()"
    assert hasattr(plugin_v2, "execute"), "V2Plugin deve ter método execute()"
    assert hasattr(plugin_v2, "unload"), "V2Plugin deve ter método unload()"
    
    assert hasattr(plugin_v3, "load"), "V3Plugin deve ter método load()"
    assert hasattr(plugin_v3, "execute"), "V3Plugin deve ter método execute()"
    assert hasattr(plugin_v3, "unload"), "V3Plugin deve ter método unload()"
    
    logger.info("  ✓ Interface IPlugin implementada corretamente")
    return True


def test_plugin_load_unload():
    """Testa carregamento e unload de plugins."""
    logger.info("Teste: Load/Unload")
    
    plugin_v2 = FlashAttentionV2Plugin()
    plugin_v3 = FlashAttentionV3Plugin()
    
    assert not plugin_v2.is_loaded, "V2Plugin não deve estar carregado inicialmente"
    assert not plugin_v3.is_loaded, "V3Plugin não deve estar carregado inicialmente"
    
    result_v2 = plugin_v2.load()
    result_v3 = plugin_v3.load()
    
    assert result_v2 is True, "V2Plugin.load() deve retornar True"
    assert result_v3 is True, "V3Plugin.load() deve retornar True"
    
    assert plugin_v2.is_loaded, "V2Plugin deve estar carregado após load()"
    assert plugin_v3.is_loaded, "V3Plugin deve estar carregado após load()"
    
    plugin_v2.unload()
    plugin_v3.unload()
    
    assert not plugin_v2.is_loaded, "V2Plugin não deve estar carregado após unload()"
    assert not plugin_v3.is_loaded, "V3Plugin não deve estar carregado após unload()"
    
    logger.info("  ✓ Load/Unload funcionam corretamente")
    return True


def test_get_device_info():
    """Testa obtenção de informações do dispositivo."""
    logger.info("Teste: Get Device Info")
    
    plugin_v2 = FlashAttentionV2Plugin()
    plugin_v3 = FlashAttentionV3Plugin()
    
    plugin_v2.load()
    plugin_v3.load()
    
    info_v2 = plugin_v2.get_device_info()
    info_v3 = plugin_v3.get_device_info()
    
    assert "device" in info_v2, "Device info deve conter 'device'"
    assert "version" in info_v2, "Device info deve conter 'version'"
    assert "backend" in info_v2, "Device info deve conter 'backend'"
    
    assert info_v2["version"] == "v2", "V2Plugin deve reportar versão v2"
    assert info_v3["version"] == "v3", "V3Plugin deve reportar versão v3"
    
    plugin_v2.unload()
    plugin_v3.unload()
    
    logger.info("  ✓ Get device info funciona corretamente")
    return True


# ============================================================================
# TESTES DE EXECUÇÃO (FORWARD)
# ============================================================================


def test_v2_forward_basic():
    """Testa forward pass básico do V2."""
    logger.info("Teste: V2 Forward Basic")
    
    batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 8
    Q, K, V = create_test_tensors(batch_size, num_heads, seq_len, head_dim)
    
    config = {
        "batch_size": batch_size,
        "num_heads": num_heads,
        "seq_len": seq_len,
        "head_dim": head_dim,
        "causal": False,
    }
    
    plugin = FlashAttentionV2Plugin(config)
    plugin.load()
    
    output = plugin.execute((Q, K, V))
    
    assert len(output) == len(Q), "Output size deve ser igual ao input size"
    assert all(isinstance(x, float) for x in output), "Output deve conter apenas floats"
    
    plugin.unload()
    
    logger.info("  ✓ V2 forward básico funciona corretamente")
    return True


def test_v3_forward_basic():
    """Testa forward pass básico do V3."""
    logger.info("Teste: V3 Forward Basic")
    
    batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 8
    Q, K, V = create_test_tensors(batch_size, num_heads, seq_len, head_dim)
    
    config = {
        "batch_size": batch_size,
        "num_heads": num_heads,
        "seq_len": seq_len,
        "head_dim": head_dim,
        "causal": False,
    }
    
    plugin = FlashAttentionV3Plugin(config)
    plugin.load()
    
    output = plugin.execute((Q, K, V))
    
    assert len(output) == len(Q), "Output size deve ser igual ao input size"
    assert all(isinstance(x, float) for x in output), "Output deve conter apenas floats"
    
    plugin.unload()
    
    logger.info("  ✓ V3 forward básico funciona corretamente")
    return True


def test_forward_with_causal_mask():
    """Testa forward pass com máscara causal."""
    logger.info("Teste: Forward com Causal Mask")
    
    batch_size, num_heads, seq_len, head_dim = 1, 2, 16, 8
    Q, K, V = create_test_tensors(batch_size, num_heads, seq_len, head_dim)
    
    config = {
        "batch_size": batch_size,
        "num_heads": num_heads,
        "seq_len": seq_len,
        "head_dim": head_dim,
        "causal": True,
    }
    
    plugin_v2 = FlashAttentionV2Plugin(config)
    plugin_v3 = FlashAttentionV3Plugin(config)
    
    plugin_v2.load()
    plugin_v3.load()
    
    output_v2 = plugin_v2.execute((Q, K, V))
    output_v3 = plugin_v3.execute((Q, K, V))
    
    assert len(output_v2) == len(Q), "V2 output size mismatch"
    assert len(output_v3) == len(Q), "V3 output size mismatch"
    
    plugin_v2.unload()
    plugin_v3.unload()
    
    logger.info("  ✓ Forward com causal mask funciona corretamente")
    return True


def test_forward_numerical_correctness():
    """Testa correção numérica do forward pass."""
    logger.info("Teste: Correção Numérica Forward")
    
    batch_size, num_heads, seq_len, head_dim = 1, 2, 8, 4
    Q, K, V = create_test_tensors(batch_size, num_heads, seq_len, head_dim, seed=0.01)
    
    config = {
        "batch_size": batch_size,
        "num_heads": num_heads,
        "seq_len": seq_len,
        "head_dim": head_dim,
        "causal": False,
    }
    
    plugin = FlashAttentionV2Plugin(config)
    plugin.load()
    
    output = plugin.execute((Q, K, V))
    reference = compute_reference_attention(
        Q, K, V, batch_size, num_heads, seq_len, head_dim, causal=False
    )
    
    assert tensors_close(output, reference, rtol=1e-4, atol=1e-4), \
        "Output deve ser próximo da referência Python"
    
    plugin.unload()
    
    logger.info("  ✓ Correção numérica verificada")
    return True


# ============================================================================
# TESTES DE BACKWARD PASS
# ============================================================================


def test_backward_basic():
    """Testa backward pass básico (fallback Python se CUDA indisponível)."""
    logger.info("Teste: Backward Basic")
    
    batch_size, num_heads, seq_len, head_dim = 1, 2, 8, 4
    Q, K, V = create_test_tensors(batch_size, num_heads, seq_len, head_dim)
    
    config = {
        "batch_size": batch_size,
        "num_heads": num_heads,
        "seq_len": seq_len,
        "head_dim": head_dim,
    }
    
    plugin = FlashAttentionV2Plugin(config)
    plugin.load()
    
    O = plugin.execute((Q, K, V))
    dO = [0.1] * len(O)
    
    # Backward pode usar fallback Python se DLL não tiver função backward
    dQ, dK, dV = plugin.backward(Q, K, V, O, dO)
    
    assert len(dQ) == len(Q), "dQ size mismatch"
    assert len(dK) == len(K), "dK size mismatch"
    assert len(dV) == len(V), "dV size mismatch"
    
    assert all(isinstance(x, float) for x in dQ), "dQ deve conter floats"
    assert all(isinstance(x, float) for x in dK), "dK deve conter floats"
    assert all(isinstance(x, float) for x in dV), "dV deve conter floats"
    
    plugin.unload()
    
    logger.info("  ✓ Backward básico funciona corretamente (Python fallback)")
    return True


# ============================================================================
# TESTES DE PLUGIN MANAGER
# ============================================================================


def test_plugin_manager_detection():
    """Testa detecção automática do Plugin Manager."""
    logger.info("Teste: Plugin Manager Detection")
    
    manager = PluginManager()
    
    info = manager.get_device_info()
    
    assert "architecture" in info, "Device info deve conter 'architecture'"
    assert "available_versions" in info, "Device info deve conter 'available_versions'"
    assert "has_cuda" in info, "Device info deve conter 'has_cuda'"
    
    logger.info(f"  Arquitetura detectada: {info['architecture']}")
    logger.info(f"  Versões disponíveis: {info['available_versions']}")
    logger.info(f"  Has CUDA: {info['has_cuda']}")
    
    logger.info("  ✓ Plugin Manager detection funciona corretamente")
    return True


def test_plugin_manager_get_best():
    """Testa obtenção do melhor plugin."""
    logger.info("Teste: Plugin Manager Get Best")
    
    manager = PluginManager()
    
    plugin = manager.get_best_plugin()
    
    assert plugin is not None, "Plugin não pode ser None"
    assert hasattr(plugin, "load"), "Plugin deve ter método load()"
    assert hasattr(plugin, "execute"), "Plugin deve ter método execute()"
    assert hasattr(plugin, "unload"), "Plugin deve ter método unload()"
    
    plugin.load()
    info = plugin.get_device_info()
    logger.info(f"  Melhor plugin: {info['version']} ({info['backend']})")
    plugin.unload()
    
    logger.info("  ✓ Get best plugin funciona corretamente")
    return True


def test_plugin_manager_get_specific():
    """Testa obtenção de plugin específico."""
    logger.info("Teste: Plugin Manager Get Specific")
    
    manager = PluginManager()
    
    plugin_v2 = manager.get_plugin("v2")
    assert plugin_v2 is not None, "V2 plugin não pode ser None"
    
    plugin_v3 = manager.get_plugin("v3")
    assert plugin_v3 is not None, "V3 plugin não pode ser None"
    
    logger.info("  ✓ Get specific plugin funciona corretamente")
    return True


def test_create_flash_attention_plugin():
    """Testa factory function."""
    logger.info("Teste: Create Flash Attention Plugin")
    
    plugin_auto = create_flash_attention_plugin()
    assert plugin_auto is not None, "Plugin auto não pode ser None"
    
    plugin_v2 = create_flash_attention_plugin("v2")
    assert plugin_v2 is not None, "Plugin v2 não pode ser None"
    
    plugin_v3 = create_flash_attention_plugin("v3")
    assert plugin_v3 is not None, "Plugin v3 não pode ser None"
    
    logger.info("  ✓ Factory function funciona corretamente")
    return True


# ============================================================================
# TESTES DE ERRO E FALLBACK
# ============================================================================


def test_execute_without_load():
    """Testa que execute falha sem load."""
    logger.info("Teste: Execute Without Load (deve falhar)")
    
    plugin = FlashAttentionV2Plugin()
    
    Q, K, V = create_test_tensors(1, 2, 8, 4)
    
    try:
        plugin.execute((Q, K, V))
        assert False, "Execute deve levantar RuntimeError sem load()"
    except RuntimeError as e:
        assert "não carregado" in str(e).lower() or "not loaded" in str(e).lower()
        logger.info(f"  ✓ RuntimeError levantado corretamente: {e}")
    
    return True


def test_backward_without_load():
    """Testa que backward falha sem load."""
    logger.info("Teste: Backward Without Load (deve falhar)")
    
    plugin = FlashAttentionV2Plugin()
    
    Q, K, V = create_test_tensors(1, 2, 8, 4)
    O = [0.0] * len(Q)
    dO = [0.1] * len(O)
    
    try:
        plugin.backward(Q, K, V, O, dO)
        assert False, "Backward deve levantar RuntimeError sem load()"
    except RuntimeError as e:
        assert "não carregado" in str(e).lower() or "not loaded" in str(e).lower()
        logger.info(f"  ✓ RuntimeError levantado corretamente: {e}")
    
    return True


def test_invalid_input_size():
    """Testa que input com size inválido levanta erro."""
    logger.info("Teste: Invalid Input Size")
    
    config = {"batch_size": 1, "num_heads": 2, "seq_len": 8, "head_dim": 4}
    plugin = FlashAttentionV2Plugin(config)
    plugin.load()
    
    Q = [0.0] * 100
    K = [0.0] * 100
    V = [0.0] * 100
    
    try:
        plugin.execute((Q, K, V))
        assert False, "Execute deve levantar ValueError com size inválido"
    except ValueError as e:
        assert "mismatch" in str(e).lower()
        logger.info(f"  ✓ ValueError levantado corretamente: {e}")
    
    plugin.unload()
    
    return True


# ============================================================================
# TESTES DE PERFORMANCE (OPCIONAL)
# ============================================================================


def test_performance_comparison():
    """Testa performance comparativa entre V2 e V3."""
    logger.info("Teste: Performance Comparison (opcional)")
    
    batch_size, num_heads, seq_len, head_dim = 1, 8, 64, 64
    Q, K, V = create_test_tensors(batch_size, num_heads, seq_len, head_dim)
    
    config = {
        "batch_size": batch_size,
        "num_heads": num_heads,
        "seq_len": seq_len,
        "head_dim": head_dim,
    }
    
    plugin_v2 = FlashAttentionV2Plugin(config)
    plugin_v3 = FlashAttentionV3Plugin(config)
    
    plugin_v2.load()
    plugin_v3.load()
    
    num_iterations = 10
    
    start = time.time()
    for _ in range(num_iterations):
        plugin_v2.execute((Q, K, V))
    time_v2 = (time.time() - start) / num_iterations
    
    start = time.time()
    for _ in range(num_iterations):
        plugin_v3.execute((Q, K, V))
    time_v3 = (time.time() - start) / num_iterations
    
    logger.info(f"  V2 tempo médio: {time_v2*1000:.2f} ms")
    logger.info(f"  V3 tempo médio: {time_v3*1000:.2f} ms")
    
    if time_v3 < time_v2:
        speedup = time_v2 / time_v3
        logger.info(f"  V3 é {speedup:.2f}x mais rápido que V2")
    else:
        speedup = time_v3 / time_v2
        logger.info(f"  V2 é {speedup:.2f}x mais rápido que V3")
    
    plugin_v2.unload()
    plugin_v3.unload()
    
    logger.info("  ✓ Performance comparison completada")
    return True


# ============================================================================
# SUITE DE TESTES
# ============================================================================


def run_all_tests():
    """Executa todos os testes."""
    logger.info("=" * 60)
    logger.info("FlashAttention Plugins - Test Suite")
    logger.info("=" * 60)
    
    tests = [
        ("Interface IPlugin", test_iplugin_interface),
        ("Load/Unload", test_plugin_load_unload),
        ("Get Device Info", test_get_device_info),
        ("V2 Forward Basic", test_v2_forward_basic),
        ("V3 Forward Basic", test_v3_forward_basic),
        ("Forward com Causal Mask", test_forward_with_causal_mask),
        ("Forward Numerical Correctness", test_forward_numerical_correctness),
        ("Backward Basic", test_backward_basic),
        ("Plugin Manager Detection", test_plugin_manager_detection),
        ("Plugin Manager Get Best", test_plugin_manager_get_best),
        ("Plugin Manager Get Specific", test_plugin_manager_get_specific),
        ("Create Flash Attention Plugin", test_create_flash_attention_plugin),
        ("Execute Without Load", test_execute_without_load),
        ("Backward Without Load", test_backward_without_load),
        ("Invalid Input Size", test_invalid_input_size),
        ("Performance Comparison", test_performance_comparison),
    ]
    
    passed = 0
    failed = 0
    skipped = 0
    
    for name, test_func in tests:
        try:
            logger.info("")
            if test_func():
                passed += 1
        except Exception as e:
            logger.error(f"  ✗ {name} FALHOU: {e}")
            failed += 1
    
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"Resultados: {passed} passaram, {failed} falharam")
    logger.info("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
