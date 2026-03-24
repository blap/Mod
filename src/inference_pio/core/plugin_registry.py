"""
PluginRegistry - Sistema de Registry e Descoberta Dinâmica de Plugins

Este módulo fornece um sistema de registry para plugins que permite:
- Descoberta dinâmica de plugins via importlib (stdlib, zero imports hardcoded)
- Registro manual de plugins
- Validação de interface (IPlugin, IGPUPlugin)
- Listagem e obtenção de plugins por nome

Exemplo de uso:
    >>> from inference_pio.core.plugin_registry import PluginRegistry
    >>> registry = PluginRegistry()
    >>> registry.discover_plugins()
    >>> plugin = registry.get_plugin("cpu")
    >>> if plugin:
    ...     plugin.initialize()
    ...     print(plugin.get_device_info())
"""

import importlib
import logging
import pkgutil
from typing import Any, Dict, List, Optional, Type

from ..plugins.interfaces.i_plugin import IPlugin
from ..plugins.interfaces.i_gpu_plugin import IGPUPlugin

logger = logging.getLogger(__name__)


class PluginRegistry:
    """
    Registry centralizado para plugins de hardware.

    Este registry permite descobrir, registrar e gerenciar plugins de forma
    dinâmica, sem imports hardcoded. Usa importlib para descoberta automática
    de plugins no pacote inference_pio.plugins.

    Atributos:
        _plugins: Dicionário interno armazenando plugins registrados.

    Métodos Públicos:
        discover_plugins(): Descobre plugins automaticamente via importlib
        get_plugin(name): Obtém um plugin por nome
        register_plugin(name, plugin_class): Registra um plugin manualmente
        list_plugins(): Lista todos os plugins registrados
        unregister_plugin(name): Remove um plugin do registry

    Exemplo de uso:
        >>> registry = PluginRegistry()
        >>> registry.discover_plugins()
        >>> print(f"Plugins descobertos: {registry.list_plugins()}")
        >>> cpu_plugin = registry.get_plugin("cpu")
        >>> if cpu_plugin:
        ...     cpu_plugin.initialize()
        ...     info = cpu_plugin.get_device_info()
        ...     print(f"CPU: {info['device']}")
    """

    def __init__(self):
        """
        Inicializa o PluginRegistry.

        Cria um registry vazio. Use discover_plugins() para descoberta
        automática ou register_plugin() para registro manual.
        """
        self._plugins: Dict[str, IPlugin] = {}
        self._plugin_classes: Dict[str, Type[IPlugin]] = {}
        logger.debug("PluginRegistry initialized")

    def discover_plugins(self, package_name: str = "inference_pio.plugins") -> int:
        """
        Descobre plugins automaticamente via importlib.

        Este método varre o pacote de plugins em busca de módulos que
        contenham classes implementando IPlugin. Usa importlib (stdlib)
        para descoberta dinâmica, sem imports hardcoded.

        Args:
            package_name: Nome do pacote para varrer (padrão: "inference_pio.plugins")

        Returns:
            int: Número de plugins descobertos e registrados.

        Raises:
            ImportError: Se o pacote não puder ser importado.

        Exemplo:
            >>> registry = PluginRegistry()
            >>> count = registry.discover_plugins()
            >>> print(f"{count} plugins descobertos")
        """
        count = 0

        try:
            package = importlib.import_module(package_name)
        except ImportError as e:
            logger.error(f"Failed to import package {package_name}: {e}")
            return 0

        # Iterar sobre submódulos do pacote
        for _, name, is_pkg in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
            if is_pkg:
                # É um sub-pacote, tentar descobrir plugins nele
                sub_count = self._discover_plugin_in_module(name, is_subpackage=True)
                count += sub_count

        logger.info(f"Discovered {count} plugin(s) in {package_name}")
        return count

    def _discover_plugin_in_module(self, module_name: str, is_subpackage: bool = False) -> int:
        """
        Tenta descobrir uma classe plugin em um módulo.

        Args:
            module_name: Nome completo do módulo.
            is_subpackage: Se True, é um sub-pacote.

        Returns:
            int: 1 se plugin encontrado e registrado, 0 caso contrário.
        """
        try:
            module = importlib.import_module(module_name)
        except ImportError as e:
            logger.debug(f"Failed to import module {module_name}: {e}")
            return 0
        except Exception as e:
            logger.debug(f"Error importing module {module_name}: {e}")
            return 0

        # Procurar por classes que implementam IPlugin
        plugin_class = None

        # Estratégia 1: Procurar por classe com nome terminando em "Plugin"
        for attr_name in dir(module):
            if attr_name.endswith("Plugin") and attr_name[0].isupper():
                attr = getattr(module, attr_name)
                if self._is_valid_plugin_class(attr):
                    plugin_class = attr
                    logger.debug(f"Found plugin class {attr_name} in {module_name}")
                    break

        # Estratégia 2: Se for sub-pacote, tentar importar plugin.py
        if plugin_class is None and is_subpackage:
            try:
                plugin_module_name = f"{module_name}.plugin"
                plugin_module = importlib.import_module(plugin_module_name)

                # Procurar classe principal no módulo plugin
                for attr_name in dir(plugin_module):
                    if attr_name.endswith("Plugin") and attr_name[0].isupper():
                        attr = getattr(plugin_module, attr_name)
                        if self._is_valid_plugin_class(attr):
                            plugin_class = attr
                            logger.debug(f"Found plugin class {attr_name} in {plugin_module_name}")
                            break
            except (ImportError, AttributeError):
                pass

        # Se encontrou classe plugin, instanciar e registrar
        if plugin_class:
            plugin_name = self._extract_plugin_name(module_name)
            try:
                plugin_instance = plugin_class()
                self._plugins[plugin_name] = plugin_instance
                self._plugin_classes[plugin_name] = plugin_class
                logger.info(f"Registered plugin: {plugin_name} ({plugin_class.__name__})")
                return 1
            except Exception as e:
                logger.warning(f"Failed to instantiate plugin {plugin_name}: {e}")
                return 0

        return 0

    def _is_valid_plugin_class(self, cls: Any) -> bool:
        """
        Verifica se uma classe é um plugin válido.

        Aceita tanto a nova interface (plugins.interfaces.i_plugin.IPlugin)
        quanto a interface antiga (plugins.base.interface.IPlugin).

        Args:
            cls: Classe para verificar.

        Returns:
            bool: True se a classe implementa IPlugin.
        """
        if not isinstance(cls, type):
            return False

        try:
            # Verificar se é subclasse da nova IPlugin
            if issubclass(cls, IPlugin) and cls is not IPlugin:
                return True

            # Fallback: verificar interface antiga para compatibilidade
            try:
                from ..plugins.base.interface import IPlugin as OldIPlugin
                if issubclass(cls, OldIPlugin) and cls is not OldIPlugin:
                    return True
            except (ImportError, ModuleNotFoundError):
                pass

            return False
        except TypeError:
            return False

    def _extract_plugin_name(self, module_name: str) -> str:
        """
        Extrai nome do plugin do nome do módulo.

        Args:
            module_name: Nome completo do módulo.

        Returns:
            str: Nome do plugin (último componente do caminho).

        Exemplo:
            >>> _extract_plugin_name("inference_pio.plugins.cpu")
            'cpu'
        """
        parts = module_name.split(".")
        return parts[-1].lower()

    def get_plugin(self, name: str) -> Optional[IPlugin]:
        """
        Obtém um plugin por nome.

        Args:
            name: Nome do plugin (case-insensitive).

        Returns:
            IPlugin: Instância do plugin ou None se não encontrado.

        Exemplo:
            >>> plugin = registry.get_plugin("cpu")
            >>> if plugin:
            ...     plugin.initialize()
        """
        name_lower = name.lower()
        plugin = self._plugins.get(name_lower)

        if plugin is None:
            logger.warning(f"Plugin '{name}' not found")
            return None

        return plugin

    def get_plugin_class(self, name: str) -> Optional[Type[IPlugin]]:
        """
        Obtém a classe de um plugin por nome.

        Args:
            name: Nome do plugin (case-insensitive).

        Returns:
            Type[IPlugin]: Classe do plugin ou None se não encontrado.

        Exemplo:
            >>> cls = registry.get_plugin_class("cpu")
            >>> if cls:
            ...     plugin = cls()
        """
        name_lower = name.lower()
        return self._plugin_classes.get(name_lower)

    def register_plugin(self, name: str, plugin_class: Type[IPlugin],
                        instance: Optional[IPlugin] = None) -> bool:
        """
        Registra um plugin manualmente.

        Args:
            name: Nome para registrar o plugin.
            plugin_class: Classe do plugin (deve implementar IPlugin).
            instance: Instância opcional. Se None, será criada.

        Returns:
            bool: True se registrado com sucesso, False se falhou.

        Raises:
            ValueError: Se plugin_class não implementar IPlugin.

        Exemplo:
            >>> from my_plugin import MyPlugin
            >>> registry.register_plugin("my_plugin", MyPlugin)
        """
        if not self._is_valid_plugin_class(plugin_class):
            logger.error(f"Invalid plugin class: {plugin_class}")
            raise ValueError(f"Class {plugin_class} must implement IPlugin")

        name_lower = name.lower()

        try:
            if instance is None:
                instance = plugin_class()

            self._plugins[name_lower] = instance
            self._plugin_classes[name_lower] = plugin_class
            logger.info(f"Manually registered plugin: {name_lower}")
            return True

        except Exception as e:
            logger.error(f"Failed to register plugin '{name}': {e}")
            return False

    def unregister_plugin(self, name: str) -> bool:
        """
        Remove um plugin do registry.

        Args:
            name: Nome do plugin (case-insensitive).

        Returns:
            bool: True se removido, False se não encontrado.

        Exemplo:
            >>> registry.unregister_plugin("cpu")
        """
        name_lower = name.lower()

        if name_lower in self._plugins:
            # Fazer cleanup antes de remover
            try:
                self._plugins[name_lower].cleanup()
            except Exception as e:
                logger.warning(f"Error during cleanup of plugin '{name}': {e}")

            del self._plugins[name_lower]

            if name_lower in self._plugin_classes:
                del self._plugin_classes[name_lower]

            logger.info(f"Unregistered plugin: {name_lower}")
            return True

        logger.warning(f"Plugin '{name}' not found for unregister")
        return False

    def list_plugins(self) -> List[str]:
        """
        Lista todos os plugins registrados.

        Returns:
            List[str]: Lista de nomes de plugins.

        Exemplo:
            >>> plugins = registry.list_plugins()
            >>> print(f"Plugins: {plugins}")
            Plugins: ['cpu', 'cuda', 'opencl']
        """
        return list(self._plugins.keys())

    def list_plugins_detailed(self) -> List[Dict[str, Any]]:
        """
        Lista todos os plugins com informações detalhadas.

        Returns:
            List[dict]: Lista de dicionários com informações dos plugins.

        Exemplo:
            >>> plugins = registry.list_plugins_detailed()
            >>> for p in plugins:
            ...     print(f"{p['name']}: {p['class']}")
        """
        result = []

        for name, plugin in self._plugins.items():
            plugin_class = self._plugin_classes.get(name)

            info = {
                "name": name,
                "class": plugin_class.__name__ if plugin_class else "Unknown",
                "module": plugin_class.__module__ if plugin_class else "Unknown",
                "is_gpu": isinstance(plugin, IGPUPlugin),
                "initialized": getattr(plugin, "_initialized", False),
            }

            try:
                device_info = plugin.get_device_info()
                info["device_info"] = device_info
            except Exception as e:
                info["device_info_error"] = str(e)

            result.append(info)

        return result

    def is_plugin_registered(self, name: str) -> bool:
        """
        Verifica se um plugin está registrado.

        Args:
            name: Nome do plugin (case-insensitive).

        Returns:
            bool: True se registrado, False caso contrário.

        Exemplo:
            >>> if registry.is_plugin_registered("cpu"):
            ...     print("CPU plugin available")
        """
        return name.lower() in self._plugins

    def get_all_plugins(self) -> Dict[str, IPlugin]:
        """
        Retorna todos os plugins registrados.

        Returns:
            Dict[str, IPlugin]: Dicionário nome -> instância do plugin.

        Exemplo:
            >>> plugins = registry.get_all_plugins()
            >>> for name, plugin in plugins.items():
            ...     plugin.initialize()
        """
        return self._plugins.copy()

    def clear(self) -> None:
        """
        Limpa todos os plugins do registry.

        Chama cleanup() em cada plugin antes de remover.

        Exemplo:
            >>> registry.clear()
        """
        for name in list(self._plugins.keys()):
            self.unregister_plugin(name)

        self._plugins.clear()
        self._plugin_classes.clear()
        logger.info("PluginRegistry cleared")

    def __len__(self) -> int:
        """Retorna número de plugins registrados."""
        return len(self._plugins)

    def __contains__(self, name: str) -> bool:
        """Verifica se plugin está registrado (case-insensitive)."""
        return name.lower() in self._plugins

    def __repr__(self) -> str:
        """Retorna representação string do registry."""
        return f"PluginRegistry(plugins={list(self._plugins.keys())})"


# Singleton global opcional
_registry_instance: Optional[PluginRegistry] = None


def get_registry() -> PluginRegistry:
    """
    Obtém a instância singleton do PluginRegistry.

    Returns:
        PluginRegistry: Instância singleton do registry.

    Exemplo:
        >>> registry = get_registry()
        >>> registry.discover_plugins()
    """
    global _registry_instance

    if _registry_instance is None:
        _registry_instance = PluginRegistry()

    return _registry_instance


def discover_and_get_plugin(name: str) -> Optional[IPlugin]:
    """
    Descobre plugins e obtém um plugin por nome.

    Função utilitária que descobre todos os plugins e retorna um específico.

    Args:
        name: Nome do plugin.

    Returns:
        IPlugin: Instância do plugin ou None.

    Exemplo:
        >>> cpu = discover_and_get_plugin("cpu")
        >>> if cpu:
        ...     cpu.initialize()
    """
    registry = get_registry()
    registry.discover_plugins()
    return registry.get_plugin(name)


__all__ = [
    "PluginRegistry",
    "get_registry",
    "discover_and_get_plugin",
]
