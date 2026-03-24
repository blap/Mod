"""
IPlugin - Interface Base para Plugins de Hardware

Esta interface define o contrato mínimo que qualquer plugin deve implementar
para ser compatível com o sistema de plugins do Inference-PIO.

Todos os plugins de hardware (CPU, CUDA, OpenCL, etc.) devem implementar
esta interface para garantir interoperabilidade com o registry e o sistema
de descoberta dinâmica de plugins.

Exemplo de Implementação:
    >>> from inference_pio.plugins.cuda.interfaces.i_plugin import IPlugin
    >>> class MyHardwarePlugin(IPlugin):
    ...     def __init__(self):
    ...         self._initialized = False
    ...
    ...     def initialize(self) -> bool:
    ...         self._initialized = True
    ...         return True
    ...
    ...     def cleanup(self) -> None:
    ...         self._initialized = False
    ...
    ...     def get_device_info(self) -> dict:
    ...         return {"device": "cuda:0", "vendor": "NVIDIA"}
"""

from abc import ABC, abstractmethod
from typing import Any, Dict


class IPlugin(ABC):
    """
    Interface base abstrata para TODOS os plugins de hardware.

    Esta interface define o contrato mínimo que qualquer plugin deve implementar
    para ser compatível com o sistema de plugins do Inference-PIO.

    Atributos:
        Nenhum atributo direto - cada plugin gerencia seu próprio estado.

    Métodos Abstratos:
        initialize(): Inicializa o plugin e seus recursos
        cleanup(): Libera recursos e faz limpeza
        get_device_info(): Retorna informações sobre o dispositivo

    Exemplo de Implementação:
        >>> class MyHardwarePlugin(IPlugin):
        ...     def __init__(self):
        ...         self._initialized = False
        ...
        ...     def initialize(self) -> bool:
        ...         # Inicializar hardware, alocar memória, etc.
        ...         self._initialized = True
        ...         return True
        ...
        ...     def cleanup(self):
        ...         # Liberar recursos, fechar conexões, etc.
        ...         self._initialized = False
        ...
        ...     def get_device_info(self) -> dict:
        ...         return {
        ...             "device": "cuda:0",
        ...             "memory": 8192,
        ...             "compute_capability": "8.6"
        ...         }
    """

    @abstractmethod
    def initialize(self) -> bool:
        """
        Inicializa o plugin e seus recursos.

        Este método é chamado quando o plugin é carregado e deve preparar
        todos os recursos necessários para operação.

        Returns:
            bool: True se inicialização foi bem-sucedida, False caso contrário.

        Exemplo:
            >>> plugin = MyPlugin()
            >>> if plugin.initialize():
            ...     print("Plugin inicializado com sucesso")
        """
        pass

    @abstractmethod
    def cleanup(self) -> None:
        """
        Libera recursos e faz limpeza do plugin.

        Este método é chamado quando o plugin está sendo descarregado ou
        quando a aplicação está encerrando. Deve liberar todos os recursos
        alocados (memória, handles, conexões, etc.).

        Note:
            Este método não deve levantar exceções. Erros devem ser tratados
            internamente.

        Exemplo:
            >>> try:
            ...     plugin.cleanup()
            ... finally:
            ...     plugin = None
        """
        pass

    @abstractmethod
    def get_device_info(self) -> Dict[str, Any]:
        """
        Retorna informações sobre o dispositivo/hardware.

        Este método fornece metadados sobre o dispositivo que o plugin
        está utilizando, como tipo de dispositivo, memória disponível,
        capacidades de computação, etc.

        Returns:
            dict: Dicionário com informações do dispositivo. Deve conter
                  pelo menos a chave "device" identificando o dispositivo.

        Exemplo:
            >>> info = plugin.get_device_info()
            >>> print(f"Device: {info['device']}")
            Device: cuda:0
        """
        pass
