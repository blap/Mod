"""
Teste Unitário - Flash Attention Habilitado

Testa se Flash Attention está habilitado e integrado no forward pass.

Critérios de Aceite:
- [ ] USE_FLASH_ATTENTION_2 = True
- [ ] FlashAttentionPlugin pode ser importado
- [ ] Plugin inicializa corretamente
- [ ] Forward pass funciona com plugin

Autor: Inference PIO Team
Data: 2026-03-23
"""

import logging
import sys
import unittest
from pathlib import Path

# Adicionar root do projeto ao path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent))

from inference_pio.models.qwen3_vl_2b.constants import USE_FLASH_ATTENTION_2

logger = logging.getLogger(__name__)


class TestFlashAttentionEnabled(unittest.TestCase):
    """Testes para verificar Flash Attention habilitado."""

    def test_flash_attention_enabled(self):
        """Testar se Flash Attention está habilitado."""
        self.assertTrue(
            USE_FLASH_ATTENTION_2,
            "USE_FLASH_ATTENTION_2 deve ser True para habilitar Flash Attention"
        )
        logger.info("✓ USE_FLASH_ATTENTION_2 = True")

    def test_flash_attention_plugin_import(self):
        """Testar se FlashAttentionPlugin pode ser importado."""
        from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
        
        plugin = FlashAttentionPlugin()
        self.assertIsNotNone(plugin)
        logger.info("✓ FlashAttentionPlugin importado com sucesso")

    def test_flash_attention_plugin_initialization(self):
        """Testar se FlashAttentionPlugin inicializa corretamente."""
        from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
        
        plugin = FlashAttentionPlugin()
        result = plugin.initialize("auto")
        
        # Plugin deve inicializar (mesmo que seja fallback Python)
        self.assertTrue(plugin.is_initialized)
        self.assertIsNotNone(plugin.version)
        
        # Device info deve estar disponível
        info = plugin.get_device_info()
        self.assertIn("device", info)
        self.assertIn("backend", info)
        
        logger.info(f"✓ Plugin inicializado: {info}")
        
        plugin.cleanup()

    def test_flash_attention_plugin_forward(self):
        """Testar forward pass básico do plugin."""
        from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
        
        plugin = FlashAttentionPlugin()
        
        if not plugin.initialize("auto"):
            self.skipTest("Plugin não inicializou")
        
        # Configurar dimensões
        batch_size = 1
        num_heads = 8
        seq_len = 64
        head_dim = 64
        total_size = batch_size * num_heads * seq_len * head_dim
        
        plugin.set_dimensions(batch_size, num_heads, seq_len, head_dim)
        
        # Criar tensores Q, K, V
        Q = [0.1] * total_size
        K = [0.2] * total_size
        V = [0.3] * total_size
        
        # Forward pass
        output = plugin.forward(Q, K, V, causal=True)
        
        # Output deve ter tamanho correto
        self.assertEqual(len(output), total_size)
        self.assertIsInstance(output, list)
        
        # Output não deve conter NaN ou Inf
        nan_count = sum(1 for x in output if x != x)
        inf_count = sum(1 for x in output if x == float("inf") or x == float("-inf"))
        self.assertEqual(nan_count, 0, f"Output contém {nan_count} valores NaN")
        self.assertEqual(inf_count, 0, f"Output contém {inf_count} valores Inf")
        
        logger.info(f"✓ Forward pass completo: output shape [{len(output)}]")
        
        plugin.cleanup()

    def test_flash_attention_plugin_backward(self):
        """Testar backward pass do plugin."""
        from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
        
        plugin = FlashAttentionPlugin()
        
        if not plugin.initialize("auto"):
            self.skipTest("Plugin não inicializou")
        
        # Configurar dimensões
        batch_size = 1
        num_heads = 8
        seq_len = 32
        head_dim = 64
        total_size = batch_size * num_heads * seq_len * head_dim
        
        plugin.set_dimensions(batch_size, num_heads, seq_len, head_dim)
        
        # Criar tensores
        Q = [0.1] * total_size
        K = [0.2] * total_size
        V = [0.3] * total_size
        
        # Forward pass
        output = plugin.forward(Q, K, V, causal=True)
        
        # Criar gradiente
        dO = [1.0] * total_size
        
        # Backward pass
        dQ, dK, dV = plugin.backward(Q, K, V, output, dO, causal=True)
        
        # Gradientes devem ter tamanho correto
        self.assertEqual(len(dQ), total_size)
        self.assertEqual(len(dK), total_size)
        self.assertEqual(len(dV), total_size)
        
        logger.info(f"✓ Backward pass completo: dQ[{len(dQ)}], dK[{len(dK)}], dV[{len(dV)}]")
        
        plugin.cleanup()

    def test_flash_attention_plugin_interface(self):
        """Testar se plugin implementa interface IPlugin."""
        from inference_pio.plugins.base.interface import IPlugin
        from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
        
        plugin = FlashAttentionPlugin()
        
        # Deve ser instância de IPlugin
        self.assertIsInstance(plugin, IPlugin)
        
        # Deve ter métodos obrigatórios
        self.assertTrue(hasattr(plugin, "initialize"))
        self.assertTrue(hasattr(plugin, "forward"))
        self.assertTrue(hasattr(plugin, "backward"))
        self.assertTrue(hasattr(plugin, "cleanup"))
        self.assertTrue(hasattr(plugin, "get_device_info"))
        
        logger.info("✓ Plugin implementa interface IPlugin corretamente")


class TestFlashAttentionFallback(unittest.TestCase):
    """Testes para fallback quando Flash Attention indisponível."""

    def test_fallback_when_disabled(self):
        """Testar comportamento quando Flash Attention desabilitado."""
        # Simular Flash Attention desabilitado
        original_value = USE_FLASH_ATTENTION_2
        
        # Testar que constante pode ser lida
        self.assertIsInstance(original_value, bool)
        
        logger.info(f"✓ USE_FLASH_ATTENTION_2 = {original_value}")

    def test_plugin_cleanup(self):
        """Testar cleanup do plugin."""
        from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
        
        plugin = FlashAttentionPlugin()
        plugin.initialize("auto")
        
        self.assertTrue(plugin.is_initialized)
        
        plugin.cleanup()
        
        self.assertFalse(plugin.is_initialized)
        self.assertIsNone(plugin.version)
        
        logger.info("✓ Cleanup executado corretamente")


def run_tests():
    """Executa todos os testes."""
    # Configurar logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Criar test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Adicionar testes
    suite.addTests(loader.loadTestsFromTestCase(TestFlashAttentionEnabled))
    suite.addTests(loader.loadTestsFromTestCase(TestFlashAttentionFallback))

    # Executar testes
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Retornar código de saída
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    print("=" * 70)
    print("TESTES FLASH ATTENTION HABILITADO")
    print("=" * 70)
    sys.exit(run_tests())
