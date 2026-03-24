"""
Interfaces Base para Plugins do Inference-PIO

Este módulo define as interfaces abstratas que todos os plugins devem seguir:
- IPlugin: Interface base para TODOS os plugins de hardware
- IModelPlugin: Interface para plugins de modelo de linguagem

Cada plugin deve implementar estas interfaces para garantir compatibilidade
com o sistema de plugins do Inference-PIO.

Exemplo de uso:
    >>> from inference_pio.plugins.base.interface import IPlugin
    >>> class MyPlugin(IPlugin):
    ...     def initialize(self):
    ...         return True
    ...     def cleanup(self):
    ...         pass
    ...     def get_device_info(self):
    ...         return {"device": "cpu"}
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class IPlugin(ABC):
    """
    Interface base para TODOS os plugins de hardware.
    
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


class IModelPlugin(IPlugin):
    """
    Interface para plugins de modelo de linguagem.
    
    Esta interface estende IPlugin com métodos específicos para modelos
    de linguagem, incluindo inferência, geração de texto, e operações
    de tokenização.
    
    Atributos:
        Herdados de IPlugin - cada implementação gerencia seu próprio estado.
    
    Métodos Abstratos Adicionais:
        infer(data): Executa inferência em dados de entrada
        generate_text(prompt, **kwargs): Gera texto a partir de prompt
        load_model(config): Carrega modelo com configuração
        tokenize(text): Converte texto em tokens
        detokenize(tokens): Converte tokens em texto
    
    Exemplo de Implementação:
        >>> class MyLanguageModel(IModelPlugin):
        ...     def __init__(self):
        ...         self._model = None
        ...         self._tokenizer = None
        ...     
        ...     def initialize(self):
        ...         return True
        ...     
        ...     def cleanup(self):
        ...         self._model = None
        ...     
        ...     def get_device_info(self):
        ...         return {"device": "cuda:0", "model": "llama-2-7b"}
        ...     
        ...     def infer(self, data):
        ...         # Executar forward pass do modelo
        ...         return self._model.forward(data)
        ...     
        ...     def generate_text(self, prompt, **kwargs):
        ...         # Gerar texto usando sampling/greedy decoding
        ...         max_tokens = kwargs.get('max_tokens', 100)
        ...         temperature = kwargs.get('temperature', 0.7)
        ...         return self._generate(prompt, max_tokens, temperature)
        ...     
        ...     def load_model(self, config):
        ...         # Carregar pesos do modelo
        ...         self._model = load_weights(config['path'])
        ...     
        ...     def tokenize(self, text):
        ...         return self._tokenizer.encode(text)
        ...     
        ...     def detokenize(self, tokens):
        ...         return self._tokenizer.decode(tokens)
    """
    
    @abstractmethod
    def infer(self, data: Any) -> Any:
        """
        Executa inferência em dados de entrada.
        
        Este método processa os dados de entrada através do modelo e
        retorna os resultados da inferência.
        
        Args:
            data: Dados de entrada para inferência. Pode ser tensor,
                  lista de tokens, ou outro formato dependendo da
                  implementação.
        
        Returns:
            Any: Resultado da inferência. Formato depende da implementação.
        
        Exemplo:
            >>> model = MyModel()
            >>> output = model.infer(input_tensor)
            >>> print(output.shape)
            torch.Size([1, 1000])
        """
        pass
    
    @abstractmethod
    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        """
        Gera texto a partir de um prompt.
        
        Este método é a interface principal para geração de texto. Aceita
        um prompt e argumentos opcionais para controlar a geração.
        
        Args:
            prompt: Texto de entrada para iniciar a geração.
            **kwargs: Argumentos opcionais para controle de geração:
                - max_tokens (int): Número máximo de tokens para gerar
                - temperature (float): Temperatura para sampling (0.0-1.0)
                - top_p (float): Nucleus sampling threshold
                - top_k (int): Top-k sampling
                - stop_sequences (List[str]): Sequências para parar geração
                - seed (int): Seed para reproducibilidade
        
        Returns:
            str: Texto gerado pelo modelo.
        
        Exemplo:
            >>> model = MyModel()
            >>> response = model.generate_text(
            ...     "Explique o que é machine learning",
            ...     max_tokens=200,
            ...     temperature=0.7
            ... )
            >>> print(response)
            Machine learning é um subcampo da inteligência artificial...
        """
        pass
    
    @abstractmethod
    def load_model(self, config: Dict[str, Any]) -> None:
        """
        Carrega o modelo com a configuração especificada.
        
        Este método inicializa o modelo usando a configuração fornecida,
        que pode incluir caminho para pesos, hiperparâmetros, etc.
        
        Args:
            config: Dicionário com configuração do modelo:
                - path (str): Caminho para arquivo de pesos
                - architecture (str): Arquitetura do modelo
                - dtype (str): Tipo de dado (float16, float32, etc.)
                - device (str): Dispositivo para carregar modelo
        
        Exemplo:
            >>> model = MyModel()
            >>> model.load_model({
            ...     "path": "/models/llama-2-7b.pt",
            ...     "architecture": "llama",
            ...     "dtype": "float16",
            ...     "device": "cuda:0"
            ... })
        """
        pass
    
    @abstractmethod
    def tokenize(self, text: str) -> List[int]:
        """
        Converte texto em lista de IDs de tokens.
        
        Este método usa o tokenizer do modelo para converter texto em
        uma sequência de IDs numéricos que podem ser processados pelo
        modelo.
        
        Args:
            text: Texto para tokenizar.
        
        Returns:
            List[int]: Lista de IDs de tokens (integers).
        
        Exemplo:
            >>> model = MyModel()
            >>> tokens = model.tokenize("Hello world")
            >>> print(tokens)
            [15496, 1127]
        """
        pass
    
    @abstractmethod
    def detokenize(self, tokens: List[int]) -> str:
        """
        Converte lista de IDs de tokens em texto.
        
        Este método é o inverso de tokenize, convertendo IDs numéricos
        de volta para texto legível.
        
        Args:
            tokens: Lista de IDs de tokens para converter.
        
        Returns:
            str: Texto decodificado.
        
        Exemplo:
            >>> model = MyModel()
            >>> text = model.detokenize([15496, 1127])
            >>> print(text)
            Hello world
        """
        pass


# Exportar interfaces públicas
__all__ = ["IPlugin", "IModelPlugin"]
