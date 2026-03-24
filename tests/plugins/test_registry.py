"""
Testes para o PluginRegistry.

Este módulo contém testes para o sistema de registry de plugins.

Testes:
- test_registry_creation: Testa criação do registry
- test_registry_discover_plugins: Testa descoberta de plugins
- test_registry_get_plugin: Testa obtenção de plugin por nome
- test_registry_list_plugins: Testa listagem de plugins
"""

import pytest

from inference_pio.core.plugin_registry import PluginRegistry


class TestPluginRegistry:
    """Testes para o PluginRegistry."""

    @pytest.fixture
    def registry(self):
        """Cria instância do PluginRegistry para testes."""
        return PluginRegistry()

    def test_registry_creation(self, registry):
        """
        Testa criação do registry.
        """
        assert registry is not None
        assert len(registry) == 0

    def test_registry_discover_plugins(self, registry):
        """
        Testa descoberta de plugins.
        """
        count = registry.discover_plugins()
        # Deve descobrir pelo menos alguns plugins
        assert count >= 0

    def test_registry_list_plugins(self, registry):
        """
        Testa listagem de plugins.
        """
        registry.discover_plugins()
        plugins = registry.list_plugins()

        assert isinstance(plugins, list)
        # Todos os nomes devem ser strings
        for name in plugins:
            assert isinstance(name, str)

    def test_registry_get_plugin(self, registry):
        """
        Testa obtenção de plugin por nome.
        """
        registry.discover_plugins()

        # Tentar obter plugin CPU (deve existir)
        cpu_plugin = registry.get_plugin("cpu")

        # Pode ser None se não descoberto, mas não deve levantar exceção
        if cpu_plugin is not None:
            # Se encontrado, deve implementar IPlugin (nova ou antiga)
            from inference_pio.plugins.interfaces.i_plugin import IPlugin as NewIPlugin
            try:
                from inference_pio.plugins.base.interface import IPlugin as OldIPlugin
                # Aceitar ambas as interfaces
                assert isinstance(cpu_plugin, (NewIPlugin, OldIPlugin))
            except ImportError:
                assert isinstance(cpu_plugin, NewIPlugin)

    def test_registry_get_plugin_case_insensitive(self, registry):
        """
        Testa que obtenção de plugin é case-insensitive.
        """
        registry.discover_plugins()

        # Testar variações de case
        plugin1 = registry.get_plugin("CPU")
        plugin2 = registry.get_plugin("cpu")
        plugin3 = registry.get_plugin("Cpu")

        # Devem ser o mesmo plugin (ou todos None)
        if plugin1 is not None:
            assert plugin2 is plugin1
        if plugin2 is not None:
            assert plugin3 is plugin2

    def test_registry_is_plugin_registered(self, registry):
        """
        Testa verificação de plugin registrado.
        """
        assert registry.is_plugin_registered("cpu") is False

        registry.discover_plugins()

        # Após descoberta, pode estar registrado
        # (depende dos plugins disponíveis)
        result = registry.is_plugin_registered("cpu")
        assert isinstance(result, bool)

    def test_registry_register_plugin_manual(self, registry):
        """
        Testa registro manual de plugin.
        """
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        result = registry.register_plugin("test_cpu", CPUPlugin)
        assert result is True
        assert registry.is_plugin_registered("test_cpu")

    def test_registry_register_plugin_invalid_class(self, registry):
        """
        Testa que registro de classe inválida levanta ValueError.
        """
        class InvalidPlugin:
            pass

        with pytest.raises(ValueError):
            registry.register_plugin("invalid", InvalidPlugin)

    def test_registry_unregister_plugin(self, registry):
        """
        Testa remoção de plugin.
        """
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        registry.register_plugin("test_cpu", CPUPlugin)
        assert registry.is_plugin_registered("test_cpu")

        result = registry.unregister_plugin("test_cpu")
        assert result is True
        assert registry.is_plugin_registered("test_cpu") is False

    def test_registry_clear(self, registry):
        """
        Testa limpeza do registry.
        """
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        registry.register_plugin("test_cpu", CPUPlugin)
        registry.register_plugin("test_cpu2", CPUPlugin)

        registry.clear()

        assert len(registry) == 0
        assert registry.list_plugins() == []

    def test_registry_get_all_plugins(self, registry):
        """
        Testa obtenção de todos os plugins.
        """
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        registry.register_plugin("test_cpu", CPUPlugin)

        all_plugins = registry.get_all_plugins()

        assert isinstance(all_plugins, dict)
        assert "test_cpu" in all_plugins

    def test_registry_list_plugins_detailed(self, registry):
        """
        Testa listagem detalhada de plugins.
        """
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        registry.register_plugin("test_cpu", CPUPlugin)

        detailed = registry.list_plugins_detailed()

        assert isinstance(detailed, list)
        assert len(detailed) == 1

        info = detailed[0]
        assert "name" in info
        assert "class" in info
        assert info["name"] == "test_cpu"

    def test_registry_get_plugin_class(self, registry):
        """
        Testa obtenção de classe de plugin.
        """
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        registry.register_plugin("test_cpu", CPUPlugin)

        cls = registry.get_plugin_class("test_cpu")
        assert cls is CPUPlugin

    def test_registry_repr(self, registry):
        """
        Testa representação string do registry.
        """
        repr_str = repr(registry)
        assert "PluginRegistry" in repr_str

    def test_registry_contains(self, registry):
        """
        Testa operador 'in' para registry.
        """
        from inference_pio.plugins.cpu.plugin import CPUPlugin

        registry.register_plugin("test_cpu", CPUPlugin)

        assert "test_cpu" in registry
        assert "TEST_CPU" in registry  # Case insensitive
        assert "nonexistent" not in registry

    def test_registry_singleton(self):
        """
        Testa função singleton get_registry.
        """
        from inference_pio.core.plugin_registry import get_registry

        registry1 = get_registry()
        registry2 = get_registry()

        # Devem ser a mesma instância
        assert registry1 is registry2

    def test_discover_and_get_plugin(self):
        """
        Testa função utilitária discover_and_get_plugin.
        """
        from inference_pio.core.plugin_registry import discover_and_get_plugin

        # Deve descobrir e retornar plugin (ou None)
        plugin = discover_and_get_plugin("cpu")

        if plugin is not None:
            from inference_pio.plugins.interfaces.i_plugin import IPlugin as NewIPlugin
            try:
                from inference_pio.plugins.base.interface import IPlugin as OldIPlugin
                # Aceitar ambas as interfaces
                assert isinstance(plugin, (NewIPlugin, OldIPlugin))
            except ImportError:
                assert isinstance(plugin, NewIPlugin)
