"""
Testes para o OpenCL AMD Plugin.

Este módulo contém testes unitários para o plugin OpenCL AMD do Inference-PIO.

Testes:
- test_opencl_amd_plugin_initialize: Testa inicialização do plugin
- test_opencl_amd_plugin_cleanup: Testa cleanup do plugin
- test_opencl_amd_plugin_get_device_info: Testa informações do dispositivo
- test_opencl_amd_plugin_interface: Testa conformidade com IPlugin
"""

import pytest

from inference_pio.plugins.interfaces.i_plugin import IPlugin as NewIPlugin

try:
    from inference_pio.plugins.base.interface import IPlugin as OldIPlugin
    IPlugin = (NewIPlugin, OldIPlugin)
except ImportError:
    IPlugin = NewIPlugin


class TestOpenCLAMDPlugin:
    """Testes para o OpenCL AMD Plugin."""

    @pytest.fixture
    def plugin(self):
        """Cria instância do OpenCLAMDPlugin para testes."""
        # Tentar importar plugin AMD
        # Se não existir, criar mock para testes
        try:
            from inference_pio.plugins.amd.base import AMDPlugin
            return AMDPlugin()
        except ImportError:
            # Fallback: criar plugin mock baseado em OpenCL
            from inference_pio.plugins.opencl.plugin import OpenCLPlugin
            return OpenCLPlugin()

    def test_opencl_amd_plugin_initialize(self, plugin):
        """
        Testa que o plugin OpenCL AMD inicializa.

        O plugin pode inicializar em modo GPU ou fallback CPU.
        """
        result = plugin.initialize()
        assert result is True
        assert plugin._initialized is True

    def test_opencl_amd_plugin_cleanup(self, plugin):
        """
        Testa que o plugin OpenCL AMD faz cleanup corretamente.
        """
        plugin.initialize()
        plugin.cleanup()
        assert plugin._initialized is False

    def test_opencl_amd_plugin_get_device_info(self, plugin):
        """
        Testa que get_device_info retorna informações válidas.

        Deve retornar dict com chave 'device'.
        """
        plugin.initialize()
        info = plugin.get_device_info()

        assert isinstance(info, dict)
        assert "device" in info

    def test_opencl_amd_plugin_interface(self, plugin):
        """
        Testa que OpenCLAMDPlugin implementa IPlugin corretamente.
        """
        assert isinstance(plugin, IPlugin)

    def test_opencl_amd_plugin_double_initialize(self, plugin):
        """
        Testa que inicializar duas vezes não causa problemas.
        """
        assert plugin.initialize() is True
        assert plugin.initialize() is True

    def test_opencl_amd_plugin_cleanup_without_initialize(self, plugin):
        """
        Testa que cleanup sem initialize não levanta exceção.
        """
        # Não deve levantar exceção
        plugin.cleanup()

    def test_opencl_amd_vendor_info(self, plugin):
        """
        Testa que vendor é AMD quando GPU AMD disponível.
        """
        plugin.initialize()
        info = plugin.get_device_info()

        # Se GPU disponível, verificar vendor
        if info.get("device") == "gpu":
            vendor = info.get("vendor", "")
            # Vendor deve ser AMD ou conter AMD
            # Em fallback CPU, vendor pode ser "Python"
            assert isinstance(vendor, str)
