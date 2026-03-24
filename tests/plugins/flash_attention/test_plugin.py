"""
Testes do FlashAttentionPlugin

Valida que FlashAttentionPlugin implementa corretamente a interface IPlugin.

Usage:
    python -m pytest tests/plugins/flash_attention/test_plugin.py -v
"""

import pytest
from typing import List

from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
from inference_pio.plugins.base.interface import IPlugin


class TestFlashAttentionPluginInterface:
    """Testes de interface do FlashAttentionPlugin."""

    def test_implements_iplugin(self):
        """Valida que FlashAttentionPlugin implementa IPlugin."""
        plugin = FlashAttentionPlugin()
        assert isinstance(plugin, IPlugin), "FlashAttentionPlugin deve implementar IPlugin"
        print("✅ FlashAttentionPlugin implementa IPlugin")

    def test_has_initialize_method(self):
        """Valida que o plugin tem método initialize()."""
        plugin = FlashAttentionPlugin()
        assert hasattr(plugin, "initialize"), "Plugin deve ter método initialize()"
        assert callable(plugin.initialize), "initialize() deve ser chamável"

    def test_has_cleanup_method(self):
        """Valida que o plugin tem método cleanup()."""
        plugin = FlashAttentionPlugin()
        assert hasattr(plugin, "cleanup"), "Plugin deve ter método cleanup()"
        assert callable(plugin.cleanup), "cleanup() deve ser chamável"

    def test_has_get_device_info_method(self):
        """Valida que o plugin tem método get_device_info()."""
        plugin = FlashAttentionPlugin()
        assert hasattr(plugin, "get_device_info"), "Plugin deve ter método get_device_info()"
        assert callable(plugin.get_device_info), "get_device_info() deve ser chamável"

    def test_has_forward_method(self):
        """Valida que o plugin tem método forward()."""
        plugin = FlashAttentionPlugin()
        assert hasattr(plugin, "forward"), "Plugin deve ter método forward()"
        assert callable(plugin.forward), "forward() deve ser chamável"


class TestFlashAttentionPluginInitialization:
    """Testes de inicialização do FlashAttentionPlugin."""

    def test_initialize_returns_bool(self):
        """Valida que initialize() retorna bool."""
        plugin = FlashAttentionPlugin()
        result = plugin.initialize("v4")
        assert isinstance(result, bool), "initialize() deve retornar bool"

    def test_initialize_sets_initialized_flag(self):
        """Valida que initialize() seta flag is_initialized."""
        plugin = FlashAttentionPlugin()
        assert not plugin.is_initialized, "Plugin não deve estar inicializado antes de initialize()"
        
        plugin.initialize("v4")
        assert plugin.is_initialized, "Plugin deve estar inicializado após initialize()"

    def test_cleanup_resets_initialized_flag(self):
        """Valida que cleanup() reseta flag is_initialized."""
        plugin = FlashAttentionPlugin()
        plugin.initialize("v4")
        assert plugin.is_initialized
        
        plugin.cleanup()
        assert not plugin.is_initialized, "Plugin não deve estar inicializado após cleanup()"

    def test_get_device_info_returns_dict(self):
        """Valida que get_device_info() retorna dict."""
        plugin = FlashAttentionPlugin()
        plugin.initialize("v4")
        
        info = plugin.get_device_info()
        assert isinstance(info, dict), "get_device_info() deve retornar dict"
        assert "device" in info, "get_device_info() deve conter chave 'device'"

    def test_device_info_has_required_keys(self):
        """Valida que device_info tem chaves requeridas."""
        plugin = FlashAttentionPlugin()
        plugin.initialize("v4")
        
        info = plugin.get_device_info()
        required_keys = ["device", "version", "has_cuda", "backend", "description"]
        for key in required_keys:
            assert key in info, f"get_device_info() deve conter chave '{key}'"


class TestFlashAttentionPluginForward:
    """Testes do forward pass do FlashAttentionPlugin."""

    def _create_test_tensors(self, batch_size: int = 1, num_heads: int = 2, 
                             seq_len: int = 16, head_dim: int = 8) -> tuple:
        """Cria tensores de teste."""
        import random
        random.seed(42)
        
        size = batch_size * num_heads * seq_len * head_dim
        Q = [random.gauss(0, 1) for _ in range(size)]
        K = [random.gauss(0, 1) for _ in range(size)]
        V = [random.gauss(0, 1) for _ in range(size)]
        
        return Q, K, V, batch_size, num_heads, seq_len, head_dim

    def test_forward_returns_list(self):
        """Valida que forward() retorna List[float]."""
        plugin = FlashAttentionPlugin()
        plugin.initialize("v4")
        
        Q, K, V, batch_size, num_heads, seq_len, head_dim = self._create_test_tensors()
        
        output = plugin.forward(Q, K, V, causal=False,
                               batch_size=batch_size, num_heads=num_heads,
                               seq_len=seq_len, head_dim=head_dim)
        
        assert isinstance(output, list), "forward() deve retornar list"
        assert len(output) == len(Q), "Output deve ter mesmo tamanho que input"

    def test_forward_with_causal_mask(self):
        """Valida forward() com máscara causal."""
        plugin = FlashAttentionPlugin()
        plugin.initialize("v4")
        
        Q, K, V, batch_size, num_heads, seq_len, head_dim = self._create_test_tensors()
        
        output_causal = plugin.forward(Q, K, V, causal=True,
                                       batch_size=batch_size, num_heads=num_heads,
                                       seq_len=seq_len, head_dim=head_dim)
        
        output_no_causal = plugin.forward(Q, K, V, causal=False,
                                          batch_size=batch_size, num_heads=num_heads,
                                          seq_len=seq_len, head_dim=head_dim)
        
        assert isinstance(output_causal, list)
        assert isinstance(output_no_causal, list)

    def test_forward_raises_without_initialization(self):
        """Valida que forward() raises sem inicialização."""
        plugin = FlashAttentionPlugin()
        
        Q, K, V, batch_size, num_heads, seq_len, head_dim = self._create_test_tensors()
        
        with pytest.raises(RuntimeError, match="not initialized"):
            plugin.forward(Q, K, V, causal=False,
                          batch_size=batch_size, num_heads=num_heads,
                          seq_len=seq_len, head_dim=head_dim)

    def test_forward_validates_tensor_sizes(self):
        """Valida que forward() valida tamanhos dos tensores."""
        plugin = FlashAttentionPlugin()
        plugin.initialize("v4")
        
        Q = [0.0] * 100
        K = [0.0] * 200  # Tamanho diferente
        V = [0.0] * 100
        
        with pytest.raises(ValueError, match="size mismatch"):
            plugin.forward(Q, K, V, causal=False,
                          batch_size=1, num_heads=2, seq_len=16, head_dim=8)

    def test_set_dimensions(self):
        """Valida método set_dimensions()."""
        plugin = FlashAttentionPlugin()
        
        plugin.set_dimensions(batch_size=2, num_heads=4, seq_len=32, head_dim=64)
        
        assert plugin._batch_size == 2
        assert plugin._num_heads == 4
        assert plugin._seq_len == 32
        assert plugin._head_dim == 64

    def test_set_dimensions_validates_positive_values(self):
        """Valida que set_dimensions() valida valores positivos."""
        plugin = FlashAttentionPlugin()
        
        with pytest.raises(ValueError, match="positivo"):
            plugin.set_dimensions(batch_size=0, num_heads=4, seq_len=32, head_dim=64)
        
        with pytest.raises(ValueError, match="positivo"):
            plugin.set_dimensions(batch_size=1, num_heads=-1, seq_len=32, head_dim=64)


class TestFlashAttentionPluginBackward:
    """Testes do backward pass do FlashAttentionPlugin."""

    def _create_test_tensors(self, batch_size: int = 1, num_heads: int = 2,
                             seq_len: int = 16, head_dim: int = 8) -> tuple:
        """Cria tensores de teste."""
        import random
        random.seed(42)
        
        size = batch_size * num_heads * seq_len * head_dim
        Q = [random.gauss(0, 1) for _ in range(size)]
        K = [random.gauss(0, 1) for _ in range(size)]
        V = [random.gauss(0, 1) for _ in range(size)]
        O = [random.gauss(0, 1) for _ in range(size)]
        dO = [random.gauss(0, 1) for _ in range(size)]
        
        return Q, K, V, O, dO, batch_size, num_heads, seq_len, head_dim

    def test_backward_returns_tuple(self):
        """Valida que backward() retorna tupla (dQ, dK, dV)."""
        plugin = FlashAttentionPlugin()
        plugin.initialize("v4")
        
        Q, K, V, O, dO, batch_size, num_heads, seq_len, head_dim = self._create_test_tensors()
        
        dQ, dK, dV = plugin.backward(Q, K, V, O, dO, causal=False,
                                     batch_size=batch_size, num_heads=num_heads,
                                     seq_len=seq_len, head_dim=head_dim)
        
        assert isinstance(dQ, list)
        assert isinstance(dK, list)
        assert isinstance(dV, list)
        assert len(dQ) == len(Q)
        assert len(dK) == len(K)
        assert len(dV) == len(V)

    def test_backward_raises_without_initialization(self):
        """Valida que backward() raises sem inicialização."""
        plugin = FlashAttentionPlugin()
        
        Q, K, V, O, dO, batch_size, num_heads, seq_len, head_dim = self._create_test_tensors()
        
        with pytest.raises(RuntimeError, match="not initialized"):
            plugin.backward(Q, K, V, O, dO, causal=False,
                           batch_size=batch_size, num_heads=num_heads,
                           seq_len=seq_len, head_dim=head_dim)


class TestFlashAttentionPluginProperties:
    """Testes de propriedades do FlashAttentionPlugin."""

    def test_version_property(self):
        """Valida propriedade version."""
        plugin = FlashAttentionPlugin()
        assert plugin.version is None
        
        plugin.initialize("v4")
        assert plugin.version == "v4"

    def test_has_cuda_property(self):
        """Valida propriedade has_cuda."""
        plugin = FlashAttentionPlugin()
        plugin.initialize("v4")
        
        assert isinstance(plugin.has_cuda, bool)

    def test_is_initialized_property(self):
        """Valida propriedade is_initialized."""
        plugin = FlashAttentionPlugin()
        assert not plugin.is_initialized
        
        plugin.initialize("v4")
        assert plugin.is_initialized
        
        plugin.cleanup()
        assert not plugin.is_initialized


class TestFlashAttentionPluginVersions:
    """Testes com diferentes versões do Flash Attention."""

    def test_initialize_v1(self):
        """Valida inicialização com V1."""
        plugin = FlashAttentionPlugin()
        result = plugin.initialize("v1")
        assert isinstance(result, bool)
        plugin.cleanup()

    def test_initialize_v3(self):
        """Valida inicialização com V3."""
        plugin = FlashAttentionPlugin()
        result = plugin.initialize("v3")
        assert isinstance(result, bool)
        plugin.cleanup()

    def test_initialize_v4(self):
        """Valida inicialização com V4."""
        plugin = FlashAttentionPlugin()
        result = plugin.initialize("v4")
        assert isinstance(result, bool)
        plugin.cleanup()

    def test_initialize_auto(self):
        """Valida inicialização com auto-dispatch."""
        plugin = FlashAttentionPlugin()
        result = plugin.initialize("auto")
        assert isinstance(result, bool)
        plugin.cleanup()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
