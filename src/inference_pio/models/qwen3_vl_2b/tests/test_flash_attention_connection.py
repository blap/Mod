"""
Teste Unitário - FlashAttention Connection

Testa a integração do FlashAttentionPlugin no forward pass do Inferencer.

Critérios de Aceite:
- [ ] FlashAttention é chamado durante forward pass
- [ ] Fallback funciona quando desativado
- [ ] Output tem shape correto
- [ ] Zero NaN/Inf nos outputs

Autor: Inference PIO Team
Data: 2026-03-23
"""

import ctypes
import logging
import sys
import unittest
from pathlib import Path
from typing import List, Optional
from unittest.mock import MagicMock, Mock, patch

# Adicionar root do projeto ao path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent))

from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin

logger = logging.getLogger(__name__)


class TestFlashAttentionConnection(unittest.TestCase):
    """Testes unitários para conexão do FlashAttention."""

    def setUp(self):
        """Configura estado inicial dos testes."""
        self.batch_size = 1
        self.num_heads = 8
        self.seq_len = 128
        self.head_dim = 64
        self.total_size = self.batch_size * self.num_heads * self.seq_len * self.head_dim

        # Criar tensores Q, K, V mock
        self.Q = [0.1] * self.total_size
        self.K = [0.2] * self.total_size
        self.V = [0.3] * self.total_size

        # Inicializar plugin
        self.plugin = FlashAttentionPlugin()
        self.plugin.set_dimensions(self.batch_size, self.num_heads, self.seq_len, self.head_dim)

    def tearDown(self):
        """Limpa estado após testes."""
        if self.plugin:
            self.plugin.cleanup()

    def test_plugin_initialization(self):
        """Testa se plugin inicializa corretamente."""
        result = self.plugin.initialize("auto")

        # Plugin deve inicializar (mesmo que seja fallback Python)
        self.assertTrue(self.plugin.is_initialized)
        self.assertIsNotNone(self.plugin.version)

        # Device info deve estar disponível
        info = self.plugin.get_device_info()
        self.assertIn("device", info)
        self.assertIn("backend", info)
        self.assertIn("has_cuda", info)

        logger.info(f"Plugin inicializado: {info}")

    def test_plugin_forward_basic(self):
        """Testa forward pass básico do plugin."""
        if not self.plugin.initialize("auto"):
            self.skipTest("Plugin não inicializou")

        output = self.plugin.forward(self.Q, self.K, self.V, causal=True)

        # Output deve ter mesmo tamanho que input
        self.assertEqual(len(output), self.total_size)
        self.assertIsInstance(output, list)

        # Output não deve ser vazio
        self.assertTrue(len(output) > 0)

    def test_plugin_forward_no_nan_inf(self):
        """Testa se output não contém NaN ou Inf."""
        if not self.plugin.initialize("auto"):
            self.skipTest("Plugin não inicializou")

        output = self.plugin.forward(self.Q, self.K, self.V, causal=True)

        # Verificar NaN
        nan_count = sum(1 for x in output if x != x)  # NaN != NaN
        self.assertEqual(nan_count, 0, f"Output contém {nan_count} valores NaN")

        # Verificar Inf
        inf_count = sum(1 for x in output if x == float("inf") or x == float("-inf"))
        self.assertEqual(inf_count, 0, f"Output contém {inf_count} valores Inf")

    def test_plugin_forward_output_shape(self):
        """Testa se output tem shape correto."""
        if not self.plugin.initialize("auto"):
            self.skipTest("Plugin não inicializou")

        output = self.plugin.forward(self.Q, self.K, self.V, causal=True)

        # Reshape para [batch, heads, seq_len, head_dim]
        expected_shape = (self.batch_size, self.num_heads, self.seq_len, self.head_dim)

        # Verificar tamanho total
        expected_total = 1
        for dim in expected_shape:
            expected_total *= dim

        self.assertEqual(len(output), expected_total)

    def test_plugin_forward_causal_vs_non_causal(self):
        """Testa diferença entre causal e non-causal."""
        if not self.plugin.initialize("auto"):
            self.skipTest("Plugin não inicializou")

        output_causal = self.plugin.forward(self.Q, self.K, self.V, causal=True)
        output_non_causal = self.plugin.forward(self.Q, self.K, self.V, causal=False)

        # Outputs devem ser diferentes (causal aplica máscara)
        self.assertNotEqual(output_causal, output_non_causal)

    def test_plugin_backward(self):
        """Testa backward pass do plugin."""
        if not self.plugin.initialize("auto"):
            self.skipTest("Plugin não inicializou")

        # Forward pass
        output = self.plugin.forward(self.Q, self.K, self.V, causal=True)

        # Criar gradiente de output
        dO = [1.0] * self.total_size

        # Backward pass
        dQ, dK, dV = self.plugin.backward(self.Q, self.K, self.V, output, dO, causal=True)

        # Gradientes devem ter tamanho correto
        self.assertEqual(len(dQ), self.total_size)
        self.assertEqual(len(dK), self.total_size)
        self.assertEqual(len(dV), self.total_size)

        # Gradientes não devem ser vazios
        self.assertTrue(len(dQ) > 0)

    def test_plugin_set_dimensions(self):
        """Testa configuração de dimensões."""
        # Configurar novas dimensões
        new_batch = 2
        new_heads = 4
        new_seq_len = 256
        new_head_dim = 32

        self.plugin.set_dimensions(new_batch, new_heads, new_seq_len, new_head_dim)

        # Verificar se dimensões foram atualizadas
        self.assertEqual(self.plugin._batch_size, new_batch)
        self.assertEqual(self.plugin._num_heads, new_heads)
        self.assertEqual(self.plugin._seq_len, new_seq_len)
        self.assertEqual(self.plugin._head_dim, new_head_dim)

    def test_plugin_dimension_validation(self):
        """Testa validação de dimensões inválidas."""
        # Testar batch_size inválido
        with self.assertRaises(ValueError):
            self.plugin.set_dimensions(0, 8, 128, 64)

        # Testar num_heads inválido
        with self.assertRaises(ValueError):
            self.plugin.set_dimensions(1, -1, 128, 64)

        # Testar seq_len inválido
        with self.assertRaises(ValueError):
            self.plugin.set_dimensions(1, 8, 0, 64)

        # Testar head_dim inválido
        with self.assertRaises(ValueError):
            self.plugin.set_dimensions(1, 8, 128, -64)

    def test_plugin_forward_without_initialize(self):
        """Testa que forward falha sem inicialização."""
        # Criar plugin não inicializado
        fresh_plugin = FlashAttentionPlugin()

        # Deve levantar RuntimeError
        with self.assertRaises(RuntimeError):
            fresh_plugin.forward(self.Q, self.K, self.V)

    def test_plugin_cleanup(self):
        """Testa cleanup do plugin."""
        self.plugin.initialize("auto")
        self.assertTrue(self.plugin.is_initialized)

        self.plugin.cleanup()
        self.assertFalse(self.plugin.is_initialized)
        self.assertIsNone(self.plugin.version)

    def test_plugin_fallback_to_python(self):
        """Testa fallback para Python quando CUDA falha."""
        if not self.plugin.initialize("auto"):
            self.skipTest("Plugin não inicializou")

        # Forçar fallback Python usando dll=None
        self.plugin._dll = None

        output = self.plugin.forward(self.Q, self.K, self.V, causal=True)

        # Output deve ser válido (veio do fallback Python)
        self.assertEqual(len(output), self.total_size)


class TestFlashAttentionIntegration(unittest.TestCase):
    """Testes de integração com Inferencer."""

    def test_flash_attention_import(self):
        """Testa se FlashAttentionPlugin pode ser importado."""
        try:
            from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin

            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Falha ao importar FlashAttentionPlugin: {e}")

    def test_plugin_interface(self):
        """Testa se plugin implementa interface correta."""
        from inference_pio.plugins.base.interface import IPlugin

        plugin = FlashAttentionPlugin()

        # Deve ser instância de IPlugin
        self.assertIsInstance(plugin, IPlugin)

        # Deve ter métodos obrigatórios
        self.assertTrue(hasattr(plugin, "initialize"))
        self.assertTrue(hasattr(plugin, "forward"))
        self.assertTrue(hasattr(plugin, "backward"))
        self.assertTrue(hasattr(plugin, "cleanup"))
        self.assertTrue(hasattr(plugin, "get_device_info"))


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
    suite.addTests(loader.loadTestsFromTestCase(TestFlashAttentionConnection))
    suite.addTests(loader.loadTestsFromTestCase(TestFlashAttentionIntegration))

    # Executar testes
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Retornar código de saída
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
