"""
Testes TDD para CPUPlugin

Estes testes são criados PRIMEIRO (TDD). Eles vão falhar inicialmente.
A implementação será feita depois para fazer os testes passarem.
"""

import unittest
from typing import Any, Dict


class TestCPUPluginInitialization(unittest.TestCase):
    """Testes para inicialização do plugin CPU."""

    def test_plugin_import(self):
        """Testa se o plugin pode ser importado."""
        # Este teste deve falhar primeiro (módulo não existe)
        try:
            from inference_pio.plugins.cpu.plugin import CPUPlugin
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Não foi possível importar CPUPlugin: {e}")

    def test_plugin_inherits_from_iplugin(self):
        """Testa se CPUPlugin herda de IPlugin."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin
        from inference_pio.plugins.base.interface import IPlugin

        self.assertTrue(issubclass(CPUPlugin, IPlugin))

    def test_initialize_returns_bool(self):
        """Testa se initialize() retorna boolean."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        result = plugin.initialize()
        self.assertIsInstance(result, bool)

    def test_initialize_detects_avx2(self):
        """Testa se initialize() detecta AVX2."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        plugin.initialize()
        device_info = plugin.get_device_info()

        # Deve conter informação sobre otimizações
        self.assertIn("optimizations", device_info)
        self.assertIsInstance(device_info["optimizations"], list)

    def test_initialize_detects_avx512(self):
        """Testa se initialize() detecta AVX512 se disponível."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        plugin.initialize()
        device_info = plugin.get_device_info()

        # AVX512 é opcional, mas deve ser reportado se existir
        optimizations = device_info.get("optimizations", [])
        if any("AVX512" in opt for opt in optimizations):
            self.assertIn("AVX512", device_info.get("description", ""))

    def test_initialize_has_fallback(self):
        """Testa se plugin tem fallback Python quando C++ não disponível."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        # Deve inicializar mesmo sem DLLs C++
        result = plugin.initialize()
        self.assertTrue(result)


class TestCPUPluginDeviceInfo(unittest.TestCase):
    """Testes para get_device_info()."""

    def test_get_device_info_returns_dict(self):
        """Testa se get_device_info() retorna dict."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        plugin.initialize()
        info = plugin.get_device_info()

        self.assertIsInstance(info, dict)

    def test_get_device_info_has_device_key(self):
        """Testa se device_info contém chave 'device'."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        plugin.initialize()
        info = plugin.get_device_info()

        self.assertIn("device", info)
        self.assertEqual(info["device"], "cpu")

    def test_get_device_info_has_vendor(self):
        """Testa se device_info contém vendor da CPU."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        plugin.initialize()
        info = plugin.get_device_info()

        self.assertIn("vendor", info)
        self.assertIsInstance(info["vendor"], str)

    def test_get_device_info_has_cores(self):
        """Testa se device_info contém número de cores."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        plugin.initialize()
        info = plugin.get_device_info()

        self.assertIn("cores", info)
        self.assertIsInstance(info["cores"], int)
        self.assertGreater(info["cores"], 0)

    def test_get_device_info_has_threads(self):
        """Testa se device_info contém número de threads."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        plugin.initialize()
        info = plugin.get_device_info()

        self.assertIn("threads", info)
        self.assertIsInstance(info["threads"], int)
        self.assertGreaterEqual(info["threads"], info["cores"])


class TestCPUPluginMlpLayer(unittest.TestCase):
    """Testes para criação de camadas MLP."""

    def setUp(self):
        """Configura teste."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        self.plugin = CPUPlugin()
        self.plugin.initialize()

    def test_create_mlp_layer_exists(self):
        """Testa se create_mlp_layer() existe."""
        self.assertTrue(hasattr(self.plugin, "create_mlp_layer"))

    def test_create_mlp_layer_returns_layer(self):
        """Testa se create_mlp_layer() retorna uma camada."""
        from inference_pio.core.engine.backend import Module

        layer = self.plugin.create_mlp_layer(
            hidden_size=512,
            intermediate_size=2048,
            hidden_activation="silu"
        )

        self.assertIsInstance(layer, Module)

    def test_mlp_layer_forward_pass(self):
        """Testa forward pass da camada MLP."""
        from inference_pio.core.engine.backend import Tensor

        layer = self.plugin.create_mlp_layer(
            hidden_size=64,
            intermediate_size=256,
            hidden_activation="silu"
        )

        # Criar tensor de entrada
        x = Tensor([2, 64])  # batch=2, hidden=64
        x.load([[0.1] * 64 for _ in range(2)])

        # Forward pass
        output = layer(x)

        # Verificar shape de saída
        self.assertEqual(output.shape, (2, 64))
        self.assertEqual(output.size, 128)

    def test_mlp_layer_with_gelu(self):
        """Testa MLP com ativação GELU."""
        from inference_pio.core.engine.backend import Tensor

        layer = self.plugin.create_mlp_layer(
            hidden_size=64,
            intermediate_size=256,
            hidden_activation="gelu"
        )

        x = Tensor([1, 64])
        x.load([[0.1] * 64])

        output = layer(x)
        self.assertEqual(output.shape, (1, 64))

    def test_mlp_layer_with_swiglu(self):
        """Testa MLP com ativação SwiGLU."""
        from inference_pio.core.engine.backend import Tensor

        layer = self.plugin.create_mlp_layer(
            hidden_size=64,
            intermediate_size=256,
            hidden_activation="swiglu"
        )

        x = Tensor([1, 64])
        x.load([[0.1] * 64])

        output = layer(x)
        self.assertEqual(output.shape, (1, 64))


class TestCPUPluginAttentionLayer(unittest.TestCase):
    """Testes para criação de camadas de Attention."""

    def setUp(self):
        """Configura teste."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        self.plugin = CPUPlugin()
        self.plugin.initialize()

    def test_create_attention_layer_exists(self):
        """Testa se create_attention_layer() existe."""
        self.assertTrue(hasattr(self.plugin, "create_attention_layer"))

    def test_create_attention_layer_returns_layer(self):
        """Testa se create_attention_layer() retorna uma camada."""
        from inference_pio.core.engine.backend import Module

        layer = self.plugin.create_attention_layer(
            hidden_size=512,
            num_heads=8,
            max_seq_len=2048
        )

        self.assertIsInstance(layer, Module)

    def test_attention_layer_forward_pass(self):
        """Testa forward pass da camada de Attention."""
        from inference_pio.core.engine.backend import Tensor

        layer = self.plugin.create_attention_layer(
            hidden_size=64,
            num_heads=4,
            max_seq_len=128
        )

        # Criar tensor de entrada (batch, seq_len, hidden)
        x = Tensor([2, 8, 64])
        x.load([[[0.1] * 64 for _ in range(8)] for _ in range(2)])

        # Forward pass
        output = layer(x)

        # Verificar shape de saída
        self.assertEqual(output.shape, (2, 8, 64))


class TestCPUPluginNormLayer(unittest.TestCase):
    """Testes para criação de camadas de Normalization."""

    def setUp(self):
        """Configura teste."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        self.plugin = CPUPlugin()
        self.plugin.initialize()

    def test_create_norm_layer_exists(self):
        """Testa se create_norm_layer() existe."""
        self.assertTrue(hasattr(self.plugin, "create_norm_layer"))

    def test_create_norm_layer_returns_layer(self):
        """Testa se create_norm_layer() retorna uma camada."""
        from inference_pio.core.engine.backend import Module

        layer = self.plugin.create_norm_layer(
            dim=512,
            eps=1e-6
        )

        self.assertIsInstance(layer, Module)

    def test_norm_layer_forward_pass(self):
        """Testa forward pass da camada RMSNorm."""
        from inference_pio.core.engine.backend import Tensor

        layer = self.plugin.create_norm_layer(
            dim=64,
            eps=1e-6
        )

        # Criar tensor de entrada
        x = Tensor([2, 64])
        x.load([[1.0, 2.0, 3.0, 4.0] + [1.0] * 60 for _ in range(2)])

        # Forward pass
        output = layer(x)

        # Verificar shape de saída
        self.assertEqual(output.shape, (2, 64))

        # Verificar que dados foram normalizados (valores diferentes de input)
        # Comparar listas planas para evitar acesso a atributo privado
        self.assertNotEqual(output.to_list(nested=False), x.to_list(nested=False))


class TestCPUPluginCleanup(unittest.TestCase):
    """Testes para cleanup()."""

    def test_cleanup_exists(self):
        """Testa se cleanup() existe."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        self.assertTrue(hasattr(plugin, "cleanup"))

    def test_cleanup_does_not_raise(self):
        """Testa se cleanup() não levanta exceções."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        plugin.initialize()

        # Não deve levantar exceção
        try:
            plugin.cleanup()
        except Exception as e:
            self.fail(f"cleanup() levantou exceção: {e}")

    def test_cleanup_after_initialize(self):
        """Testa cleanup após initialize."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        plugin = CPUPlugin()
        plugin.initialize()
        plugin.cleanup()

        # Plugin deve poder ser reinicializado
        result = plugin.initialize()
        self.assertTrue(result)


class TestCPUPluginEdgeCases(unittest.TestCase):
    """Testes para edge cases."""

    def setUp(self):
        """Configura teste."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        self.plugin = CPUPlugin()
        self.plugin.initialize()

    def test_mlp_with_zero_hidden_size(self):
        """Testa MLP com hidden_size=0 (deve falhar gracefully)."""
        with self.assertRaises((ValueError, AssertionError)):
            self.plugin.create_mlp_layer(
                hidden_size=0,
                intermediate_size=256
            )

    def test_mlp_with_negative_hidden_size(self):
        """Testa MLP com hidden_size negativo."""
        with self.assertRaises((ValueError, AssertionError)):
            self.plugin.create_mlp_layer(
                hidden_size=-64,
                intermediate_size=256
            )

    def test_attention_with_invalid_num_heads(self):
        """Testa Attention com num_heads que não divide hidden_size."""
        # hidden_size=63 não é divisível por num_heads=4
        with self.assertRaises((ValueError, AssertionError)):
            self.plugin.create_attention_layer(
                hidden_size=63,
                num_heads=4
            )

    def test_norm_with_zero_dimension(self):
        """Testa Norm com dim=0."""
        with self.assertRaises((ValueError, AssertionError)):
            self.plugin.create_norm_layer(dim=0)

    def test_norm_with_negative_epsilon(self):
        """Testa Norm com epsilon negativo."""
        with self.assertRaises((ValueError, AssertionError)):
            self.plugin.create_norm_layer(dim=64, eps=-1e-6)


class TestCPUPluginSelfContained(unittest.TestCase):
    """Testes para verificar que o plugin é autocontido."""

    def test_no_common_imports_in_plugin(self):
        """Testa que plugin.py não importa de common/."""
        import ast
        from pathlib import Path
        
        plugin_path = Path(__file__).parent.parent / "plugin.py"
        with open(plugin_path, "r", encoding="utf-8") as f:
            source = f.read()
        
        tree = ast.parse(source)
        
        # Verificar imports
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module and "common" in node.module:
                    self.fail(f"plugin.py importa de common/: {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "common" in alias.name:
                        self.fail(f"plugin.py importa common: {alias.name}")

    def test_no_models_imports_in_plugin(self):
        """Testa que plugin.py não importa de models/."""
        import ast
        from pathlib import Path
        
        plugin_path = Path(__file__).parent.parent / "plugin.py"
        with open(plugin_path, "r", encoding="utf-8") as f:
            source = f.read()
        
        tree = ast.parse(source)
        
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module and "models" in node.module:
                    self.fail(f"plugin.py importa de models/: {node.module}")

    def test_no_other_plugins_imports_in_plugin(self):
        """Testa que plugin.py não importa de outros plugins."""
        import ast
        from pathlib import Path
        
        plugin_path = Path(__file__).parent.parent / "plugin.py"
        with open(plugin_path, "r", encoding="utf-8") as f:
            source = f.read()
        
        tree = ast.parse(source)
        
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module and ("cuda" in node.module or "opencl" in node.module):
                    self.fail(f"plugin.py importa de cuda/opencl: {node.module}")


class TestCPUPluginIntegration(unittest.TestCase):
    """Testes de integração para o plugin completo."""

    def test_full_layer_stack(self):
        """Testa pilha completa de camadas."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin
        from inference_pio.core.engine.backend import Tensor

        plugin = CPUPlugin()
        plugin.initialize()

        # Criar camadas
        norm1 = plugin.create_norm_layer(dim=128)
        attn = plugin.create_attention_layer(
            hidden_size=128,
            num_heads=4,
            max_seq_len=64
        )
        norm2 = plugin.create_norm_layer(dim=128)
        mlp = plugin.create_mlp_layer(
            hidden_size=128,
            intermediate_size=512
        )

        # Criar input
        x = Tensor([1, 16, 128])
        x.load([[[0.1] * 128 for _ in range(16)]])

        # Forward pass através das camadas
        x = norm1(x)
        x = attn(x)
        x = norm2(x)
        x = mlp(x)

        # Verificar shape final
        self.assertEqual(x.shape, (1, 16, 128))

        plugin.cleanup()


if __name__ == "__main__":
    unittest.main()
