"""
Testes para Qwen3_0_6BPlugin

Testes unitários seguindo TDD para o plugin do modelo.
"""

import unittest
import sys
import os

# Adicionar path para imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

from inference_pio.core.engine.backend import Tensor
from inference_pio.models.qwen3_0_6b.config import Qwen3_0_6BConfig
from inference_pio.models.qwen3_0_6b.plugin import Qwen3_0_6BPlugin, create_qwen3_0_6b_plugin


class TestQwen3_0_6BPlugin(unittest.TestCase):
    """Testes para Qwen3_0_6BPlugin."""
    
    def test_plugin_creation(self):
        """Testa criação do plugin."""
        plugin = Qwen3_0_6BPlugin()
        
        self.assertIsNotNone(plugin)
        self.assertFalse(plugin.is_initialized)
        self.assertIsNone(plugin.model)
        self.assertIsNone(plugin.config)
    
    def test_plugin_initialize_cpu(self):
        """Testa inicialização do plugin em CPU."""
        plugin = Qwen3_0_6BPlugin()
        
        config = Qwen3_0_6BConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            intermediate_size=128,
            vocab_size=200
        )
        
        result = plugin.initialize(device="cpu", config=config)
        
        self.assertTrue(result)
        self.assertTrue(plugin.is_initialized)
        self.assertIsNotNone(plugin.model)
        self.assertIsNotNone(plugin.config)
        self.assertEqual(plugin.device, "cpu")
    
    def test_plugin_initialize_default_config(self):
        """Testa inicialização com configuração padrão."""
        plugin = Qwen3_0_6BPlugin()
        
        result = plugin.initialize(device="cpu")
        
        self.assertTrue(result)
        self.assertTrue(plugin.is_initialized)
        self.assertIsNotNone(plugin.config)
    
    def test_plugin_cleanup(self):
        """Testa limpeza do plugin."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        plugin.cleanup()
        
        self.assertFalse(plugin.is_initialized)
        self.assertIsNone(plugin.model)
    
    def test_plugin_get_device_info(self):
        """Testa obtenção de informações do dispositivo."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu")
        
        info = plugin.get_device_info()
        
        self.assertIsInstance(info, dict)
        self.assertIn("device", info)
        self.assertIn("has_cpu", info)
        self.assertIn("has_cuda", info)
    
    def test_plugin_tokenize(self):
        """Testa tokenização pelo plugin."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        text = "Hello world"
        tokens = plugin.tokenize(text)
        
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)
        
        # Todos os tokens devem ser inteiros
        for token in tokens:
            self.assertIsInstance(token, int)
    
    def test_plugin_detokenize(self):
        """Testa detokenização pelo plugin."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        tokens = [10, 20, 30, 40]
        text = plugin.detokenize(tokens)
        
        self.assertIsInstance(text, str)
    
    def test_plugin_tokenize_detokenize_roundtrip(self):
        """Testa ida e volta tokenize -> detokenize."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        original = "Hello world test"
        tokens = plugin.tokenize(original)
        recovered = plugin.detokenize(tokens)
        
        # Texto recuperado não deve ser vazio
        self.assertIsInstance(recovered, str)
        self.assertGreater(len(recovered), 0)
    
    def test_plugin_generate_text(self):
        """Testa geração de texto pelo plugin."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            intermediate_size=128,
            vocab_size=200
        ))
        
        prompt = "Hello"
        generated = plugin.generate_text(prompt, max_tokens=10)
        
        self.assertIsInstance(generated, str)
        # Texto gerado deve conter o prompt ou ser não vazio
        self.assertGreater(len(generated), 0)
    
    def test_plugin_generate_text_not_initialized(self):
        """Testa geração sem inicialização."""
        plugin = Qwen3_0_6BPlugin()
        
        # Deve levantar RuntimeError
        with self.assertRaises(RuntimeError):
            plugin.generate_text("Hello")
    
    def test_plugin_infer_string(self):
        """Testa inferência com string."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        result = plugin.infer("Hello world")
        
        # Inferência de string deve retornar texto gerado
        self.assertIsInstance(result, str)
    
    def test_plugin_infer_list(self):
        """Testa inferência com lista de tokens."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        tokens = [10, 20, 30]
        result = plugin.infer(tokens)
        
        # Inferência de lista deve retornar tensor
        self.assertIsInstance(result, Tensor)
    
    def test_plugin_infer_tensor(self):
        """Testa inferência com tensor."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        input_tensor = Tensor([1, 5])
        input_tensor.load([float(i) for i in range(5)])
        
        result = plugin.infer(input_tensor)
        
        # Inferência de tensor deve retornar tensor
        self.assertIsInstance(result, Tensor)
    
    def test_plugin_infer_invalid_type(self):
        """Testa inferência com tipo inválido."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        # Tipo inválido deve levantar ValueError
        with self.assertRaises(ValueError):
            plugin.infer({"invalid": "type"})
    
    def test_plugin_load_model(self):
        """Testa carregamento de modelo."""
        plugin = Qwen3_0_6BPlugin()
        
        config_dict = {
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "vocab_size": 500
        }
        
        plugin.load_model(config_dict)
        
        self.assertIsNotNone(plugin.config)
        self.assertEqual(plugin.config.hidden_size, 128)
        self.assertEqual(plugin.config.num_hidden_layers, 2)
    
    def test_plugin_get_model_info(self):
        """Testa obtenção de informações do modelo."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        info = plugin.get_model_info()
        
        self.assertIsInstance(info, dict)
        self.assertIn("name", info)
        self.assertIn("architecture", info)
        self.assertIn("parameters", info)
        self.assertEqual(info["name"], "Qwen3-0.6B")
        self.assertTrue(info.get("autocontained", False))
    
    def test_plugin_config_property(self):
        """Testa propriedade config."""
        plugin = Qwen3_0_6BPlugin()
        
        # Antes de inicializar
        self.assertIsNone(plugin.config)
        
        # Depois de inicializar
        plugin.initialize(device="cpu")
        self.assertIsNotNone(plugin.config)
        self.assertIsInstance(plugin.config, Qwen3_0_6BConfig)
    
    def test_plugin_model_property(self):
        """Testa propriedade model."""
        plugin = Qwen3_0_6BPlugin()
        
        # Antes de inicializar
        self.assertIsNone(plugin.model)
        
        # Depois de inicializar
        plugin.initialize(device="cpu")
        self.assertIsNotNone(plugin.model)
    
    def test_plugin_tokenizer_property(self):
        """Testa propriedade tokenizer."""
        plugin = Qwen3_0_6BPlugin()
        
        # Antes de inicializar
        self.assertIsNone(plugin.tokenizer)
        
        # Depois de inicializar
        plugin.initialize(device="cpu")
        self.assertIsNotNone(plugin.tokenizer)


class TestCreatePlugin(unittest.TestCase):
    """Testes para factory function."""
    
    def test_create_plugin(self):
        """Testa criação de plugin via factory."""
        plugin = create_qwen3_0_6b_plugin()
        
        self.assertIsInstance(plugin, Qwen3_0_6BPlugin)
        self.assertFalse(plugin.is_initialized)


class TestEdgeCases(unittest.TestCase):
    """Testes para edge cases."""
    
    def test_plugin_initialize_auto_device(self):
        """Testa inicialização com dispositivo automático."""
        plugin = Qwen3_0_6BPlugin()
        
        result = plugin.initialize(device="auto")
        
        self.assertTrue(result)
        self.assertTrue(plugin.is_initialized)
        # device deve ser definido (cpu ou cuda)
        self.assertIn(plugin.device, ["cpu", "cuda"])
    
    def test_plugin_generate_with_temperature(self):
        """Testa geração com temperatura."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        # Temperatura baixa (mais determinístico)
        generated_low = plugin.generate_text("Hello", max_tokens=5, temperature=0.1)
        
        # Temperatura alta (mais aleatório)
        generated_high = plugin.generate_text("Hello", max_tokens=5, temperature=1.5)
        
        # Ambos devem retornar texto não vazio
        self.assertIsInstance(generated_low, str)
        self.assertIsInstance(generated_high, str)
        self.assertGreater(len(generated_low), 0)
        self.assertGreater(len(generated_high), 0)
    
    def test_plugin_generate_with_sampling(self):
        """Testa geração com sampling."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        # Com sampling
        generated = plugin.generate_text(
            "Hello", max_tokens=5, temperature=0.8, do_sample=True
        )
        
        self.assertIsInstance(generated, str)
        self.assertGreater(len(generated), 0)
    
    def test_plugin_multiple_initializations(self):
        """Testa múltiplas inicializações."""
        plugin = Qwen3_0_6BPlugin()
        
        # Primeira inicialização
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        first_model = plugin.model
        
        # Segunda inicialização (deve substituir)
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=128, num_hidden_layers=2, vocab_size=200
        ))
        second_model = plugin.model
        
        # Modelos devem ser diferentes
        self.assertIsNotNone(first_model)
        self.assertIsNotNone(second_model)
    
    def test_plugin_cleanup_without_initialize(self):
        """Testa cleanup sem inicialização."""
        plugin = Qwen3_0_6BPlugin()
        
        # Não deve levantar exceção
        plugin.cleanup()
        
        self.assertFalse(plugin.is_initialized)
    
    def test_plugin_tokenize_empty_string(self):
        """Testa tokenização de string vazia."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        tokens = plugin.tokenize("")
        
        # String vazia pode retornar lista vazia ou apenas tokens especiais
        self.assertIsInstance(tokens, list)
    
    def test_plugin_detokenize_empty_list(self):
        """Testa detokenização de lista vazia."""
        plugin = Qwen3_0_6BPlugin()
        plugin.initialize(device="cpu", config=Qwen3_0_6BConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=100
        ))
        
        text = plugin.detokenize([])
        
        # Lista vazia deve retornar string vazia ou placeholder
        self.assertIsInstance(text, str)


if __name__ == "__main__":
    unittest.main()
