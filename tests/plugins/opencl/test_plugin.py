"""
Testes para o OpenCL Plugin.

Este módulo contém testes unitários para o plugin OpenCL do Inference-PIO.

Testes:
- test_opencl_plugin_initialize: Testa inicialização do plugin
- test_opencl_plugin_cleanup: Testa cleanup do plugin
- test_opencl_plugin_get_device_info: Testa informações do dispositivo
- test_opencl_plugin_interface: Testa conformidade com IPlugin
"""

import pytest

from inference_pio.plugins.interfaces.i_plugin import IPlugin as NewIPlugin

try:
    from inference_pio.plugins.base.interface import IPlugin as OldIPlugin
    IPlugin = (NewIPlugin, OldIPlugin)
except ImportError:
    IPlugin = NewIPlugin


class TestOpenCLPlugin:
    """Testes para o OpenCL Plugin."""

    @pytest.fixture
    def plugin(self):
        """Cria instância do OpenCLPlugin para testes."""
        from inference_pio.plugins.opencl.plugin import OpenCLPlugin
        return OpenCLPlugin()

    def test_opencl_plugin_initialize(self, plugin):
        """
        Testa que o plugin OpenCL inicializa.

        O plugin pode inicializar em modo GPU ou fallback CPU.
        """
        result = plugin.initialize()
        assert result is True
        assert plugin._initialized is True

    def test_opencl_plugin_cleanup(self, plugin):
        """
        Testa que o plugin OpenCL faz cleanup corretamente.
        """
        plugin.initialize()
        plugin.cleanup()
        assert plugin._initialized is False

    def test_opencl_plugin_get_device_info(self, plugin):
        """
        Testa que get_device_info retorna informações válidas.

        Deve retornar dict com chave 'device'.
        """
        plugin.initialize()
        info = plugin.get_device_info()

        assert isinstance(info, dict)
        assert "device" in info
        # Pode ser "gpu" ou "cpu" (fallback)
        assert info["device"] in ["gpu", "cpu"]

    def test_opencl_plugin_interface(self, plugin):
        """
        Testa que OpenCLPlugin implementa IPlugin corretamente.
        """
        assert isinstance(plugin, IPlugin)

    def test_opencl_plugin_is_available(self, plugin):
        """
        Testa método is_available.
        """
        plugin.initialize()
        result = plugin.is_available()
        assert isinstance(result, bool)

    def test_opencl_plugin_create_kernel(self, plugin):
        """
        Testa criação de kernel.
        """
        plugin.initialize()

        # Testar criação de kernel matmul
        kernel = plugin.create_kernel("matmul")
        # Pode ser None se OpenCL não disponível
        # O importante é não levantar exceção

    def test_opencl_plugin_matmul_cpu_fallback(self, plugin):
        """
        Testa matmul com fallback CPU.
        """
        from inference_pio.core.engine.backend import Tensor

        plugin.initialize()

        # Criar tensores de teste
        A = Tensor([2, 3])
        A.load([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        B = Tensor([3, 2])
        B.load([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])

        # Executar matmul
        C = plugin.matmul(A, B)

        assert C is not None
        assert C.shape == (2, 2) or C.shape == [2, 2]

    def test_opencl_plugin_softmax_cpu_fallback(self, plugin):
        """
        Testa softmax com fallback CPU.
        """
        from inference_pio.core.engine.backend import Tensor

        plugin.initialize()

        # Criar tensor de teste
        x = Tensor([2, 3])
        x.load([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        # Executar softmax
        result = plugin.softmax(x)

        assert result is not None
        assert result.shape == (2, 3) or result.shape == [2, 3]

    def test_opencl_plugin_rms_norm_cpu_fallback(self, plugin):
        """
        Testa RMSNorm com fallback CPU.
        """
        from inference_pio.core.engine.backend import Tensor

        plugin.initialize()

        # Criar tensor de teste
        x = Tensor([2, 4])
        x.load([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])

        # Criar peso
        weight = Tensor([4])
        weight.load([1.0, 1.0, 1.0, 1.0])

        # Executar RMSNorm
        result = plugin.rms_norm(x, weight, eps=1e-6)

        assert result is not None
        assert result.shape == (2, 4) or result.shape == [2, 4]

    def test_opencl_plugin_activation_cpu_fallback(self, plugin):
        """
        Testa ativação com fallback CPU.
        """
        from inference_pio.core.engine.backend import Tensor

        plugin.initialize()

        # Criar tensor de teste
        x = Tensor([2, 3])
        x.load([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])

        # Executar ativação SiLU
        result = plugin.activation(x, activation_type="silu")

        assert result is not None
        assert result.shape == (2, 3) or result.shape == [2, 3]

    def test_opencl_plugin_double_initialize(self, plugin):
        """
        Testa que inicializar duas vezes não causa problemas.
        """
        assert plugin.initialize() is True
        assert plugin.initialize() is True

    def test_opencl_plugin_cleanup_without_initialize(self, plugin):
        """
        Testa que cleanup sem initialize não levanta exceção.
        """
        # Não deve levantar exceção
        plugin.cleanup()

    def test_opencl_plugin_create_layers(self, plugin):
        """
        Testa criação de camadas.
        """
        plugin.initialize()

        # Testar criação de camadas
        mlp = plugin.create_mlp_layer(128, 256)
        assert mlp is not None

        attention = plugin.create_attention_layer(128, 8)
        assert attention is not None

        norm = plugin.create_norm_layer(128)
        assert norm is not None
