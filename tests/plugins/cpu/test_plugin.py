"""
Testes para o CPU Plugin.

Este módulo contém testes unitários para o plugin CPU do Inference-PIO.

Testes:
- test_cpu_plugin_initialize: Testa inicialização do plugin
- test_cpu_plugin_cleanup: Testa cleanup do plugin
- test_cpu_plugin_get_device_info: Testa informações do dispositivo
- test_cpu_plugin_interface: Testa conformidade com IPlugin
"""

import pytest

from inference_pio.plugins.interfaces.i_plugin import IPlugin as NewIPlugin

try:
    from inference_pio.plugins.base.interface import IPlugin as OldIPlugin
    IPlugin = (NewIPlugin, OldIPlugin)
except ImportError:
    IPlugin = NewIPlugin


class TestCPUPlugin:
    """Testes para o CPU Plugin."""

    @pytest.fixture
    def plugin(self):
        """Cria instância do CPUPlugin para testes."""
        from inference_pio.plugins.cpu.plugin import CPUPlugin
        return CPUPlugin()

    def test_cpu_plugin_initialize(self, plugin):
        """
        Testa que o plugin CPU inicializa com sucesso.

        O plugin CPU deve sempre inicializar com sucesso, mesmo em
        fallback Python puro.
        """
        result = plugin.initialize()
        assert result is True
        assert plugin._initialized is True

    def test_cpu_plugin_cleanup(self, plugin):
        """
        Testa que o plugin CPU faz cleanup corretamente.

        O cleanup deve liberar recursos e setar _initialized = False.
        """
        plugin.initialize()
        plugin.cleanup()
        assert plugin._initialized is False

    def test_cpu_plugin_get_device_info(self, plugin):
        """
        Testa que get_device_info retorna informações válidas.

        Deve retornar dict com chave 'device'.
        """
        plugin.initialize()
        info = plugin.get_device_info()

        assert isinstance(info, dict)
        assert "device" in info
        assert info["device"] == "cpu"

    def test_cpu_plugin_interface(self, plugin):
        """
        Testa que CPUPlugin implementa IPlugin corretamente.

        CPUPlugin deve ser instância de IPlugin.
        """
        assert isinstance(plugin, IPlugin)

    def test_cpu_plugin_create_mlp_layer(self, plugin):
        """
        Testa criação de camada MLP.

        Deve criar camada com validação de parâmetros.
        """
        plugin.initialize()

        # Teste com parâmetros válidos
        mlp = plugin.create_mlp_layer(
            hidden_size=128,
            intermediate_size=256,
            hidden_activation="silu"
        )
        assert mlp is not None
        assert mlp.hidden_size == 128
        assert mlp.intermediate_size == 256

    def test_cpu_plugin_create_mlp_layer_invalid_params(self, plugin):
        """
        Testa que criação de MLP com parâmetros inválidos levanta ValueError.
        """
        plugin.initialize()

        with pytest.raises(ValueError):
            plugin.create_mlp_layer(
                hidden_size=-1,
                intermediate_size=256
            )

    def test_cpu_plugin_create_attention_layer(self, plugin):
        """
        Testa criação de camada Attention.
        """
        plugin.initialize()

        attention = plugin.create_attention_layer(
            hidden_size=128,
            num_heads=8,
            max_seq_len=2048
        )
        assert attention is not None
        assert attention.hidden_size == 128
        assert attention.num_heads == 8

    def test_cpu_plugin_create_norm_layer(self, plugin):
        """
        Testa criação de camada RMSNorm.
        """
        plugin.initialize()

        norm = plugin.create_norm_layer(
            dim=128,
            eps=1e-6
        )
        assert norm is not None
        assert norm.dim == 128
        assert norm.eps == 1e-6

    def test_cpu_plugin_double_initialize(self, plugin):
        """
        Testa que inicializar duas vezes não causa problemas.
        """
        assert plugin.initialize() is True
        assert plugin.initialize() is True

    def test_cpu_plugin_cleanup_without_initialize(self, plugin):
        """
        Testa que cleanup sem initialize não levanta exceção.
        """
        # Não deve levantar exceção
        plugin.cleanup()

    def test_cpu_plugin_device_info_after_cleanup(self, plugin):
        """
        Testa que device_info permanece acessível após cleanup.
        """
        plugin.initialize()
        plugin.cleanup()

        # Device info deve ainda ser acessível (pode ser vazio)
        info = plugin.get_device_info()
        assert isinstance(info, dict)
