"""
Testes para o CUDA Plugin.

Este módulo contém testes unitários para o plugin CUDA do Inference-PIO.

Testes:
- test_cuda_plugin_initialize: Testa inicialização do plugin
- test_cuda_plugin_cleanup: Testa cleanup do plugin
- test_cuda_plugin_get_device_info: Testa informações do dispositivo
- test_cuda_plugin_interface: Testa conformidade com IPlugin e IGPUPlugin
"""

import pytest

from inference_pio.plugins.interfaces.i_plugin import IPlugin as NewIPlugin
from inference_pio.plugins.interfaces.i_gpu_plugin import IGPUPlugin as NewIGPUPlugin

try:
    from inference_pio.plugins.base.interface import IPlugin as OldIPlugin
    IPlugin = (NewIPlugin, OldIPlugin)
except ImportError:
    IPlugin = NewIPlugin

try:
    from inference_pio.plugins.base.gpu_interface import GPUHardwareInterface as OldIGPUPlugin
    IGPUPlugin = (NewIGPUPlugin, OldIGPUPlugin)
except ImportError:
    IGPUPlugin = NewIGPUPlugin


class TestCUDAPlugin:
    """Testes para o CUDA Plugin."""

    @pytest.fixture
    def plugin(self):
        """Cria instância do CUDAPlugin para testes."""
        from inference_pio.plugins.cuda.plugin import CUDAPlugin
        return CUDAPlugin()

    def test_cuda_plugin_initialize(self, plugin):
        """
        Testa que o plugin CUDA inicializa.

        O plugin pode inicializar em modo GPU ou fallback CPU.
        """
        result = plugin.initialize()
        assert result is True
        assert plugin._initialized is True

    def test_cuda_plugin_cleanup(self, plugin):
        """
        Testa que o plugin CUDA faz cleanup corretamente.
        """
        plugin.initialize()
        plugin.cleanup()
        assert plugin._initialized is False

    def test_cuda_plugin_get_device_info(self, plugin):
        """
        Testa que get_device_info retorna informações válidas.

        Deve retornar dict com chave 'device'.
        """
        plugin.initialize()
        info = plugin.get_device_info()

        assert isinstance(info, dict)
        assert "device" in info
        # Pode ser "cuda:0" ou "cpu" (fallback)
        assert info["device"] in ["cuda:0", "cpu"]

    def test_cuda_plugin_interface_iplugin(self, plugin):
        """
        Testa que CUDAPlugin implementa IPlugin corretamente.
        """
        assert isinstance(plugin, IPlugin)

    def test_cuda_plugin_interface_igpu(self, plugin):
        """
        Testa que CUDAPlugin implementa IGPUPlugin corretamente.
        """
        assert isinstance(plugin, IGPUPlugin)

    def test_cuda_plugin_gpu_methods_exist(self, plugin):
        """
        Testa que métodos GPU estão presentes.
        """
        plugin.initialize()

        # Verificar métodos IGPUPlugin
        assert hasattr(plugin, "allocate")
        assert hasattr(plugin, "free")
        assert hasattr(plugin, "memcpy_h2d")
        assert hasattr(plugin, "memcpy_d2h")
        assert hasattr(plugin, "synchronize")
        assert hasattr(plugin, "matmul")

    def test_cuda_plugin_allocate_free(self, plugin):
        """
        Testa alocação e liberação de memória.
        """
        plugin.initialize()

        # Alocar memória
        ptr = plugin.allocate(1024)
        assert ptr is not None

        # Liberar memória
        plugin.free(ptr)

    def test_cuda_plugin_allocate_without_initialize(self, plugin):
        """
        Testa que allocate sem initialize retorna None.
        """
        # Não inicializar
        ptr = plugin.allocate(1024)
        assert ptr is None

    def test_cuda_plugin_synchronize(self, plugin):
        """
        Testa sincronização.
        """
        plugin.initialize()
        # Não deve levantar exceção
        plugin.synchronize()

    def test_cuda_plugin_double_initialize(self, plugin):
        """
        Testa que inicializar duas vezes não causa problemas.
        """
        assert plugin.initialize() is True
        assert plugin.initialize() is True

    def test_cuda_plugin_cleanup_without_initialize(self, plugin):
        """
        Testa que cleanup sem initialize não levanta exceção.
        """
        # Não deve levantar exceção
        plugin.cleanup()

    def test_cuda_plugin_is_gpu_available(self, plugin):
        """
        Testa método is_gpu_available.
        """
        plugin.initialize()
        # Pode ser True ou False dependendo do hardware
        result = plugin.is_gpu_available()
        assert isinstance(result, bool)

    def test_cuda_plugin_get_architecture(self, plugin):
        """
        Testa método get_architecture.
        """
        plugin.initialize()
        # Pode ser None ou string com arquitetura
        arch = plugin.get_architecture()
        # Se GPU disponível, deve ter arquitetura
        if plugin.is_gpu_available():
            assert arch is not None
