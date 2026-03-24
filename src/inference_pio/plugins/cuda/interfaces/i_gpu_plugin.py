"""
IGPUPlugin - Interface para Plugins GPU

Esta interface estende IPlugin com métodos específicos para GPUs, incluindo
operações de memória (allocate, free, memcpy) e sincronização.

Todos os plugins GPU (CUDA, OpenCL, etc.) devem implementar esta interface
para garantir interoperabilidade com o sistema de plugins.

Exemplo de Implementação:
    >>> from inference_pio.plugins.cuda.interfaces.i_gpu_plugin import IGPUPlugin
    >>> class MyGPUPlugin(IGPUPlugin):
    ...     def __init__(self):
    ...         self._initialized = False
    ...         self._memory = {}
    ...
    ...     def initialize(self) -> bool:
    ...         self._initialized = True
    ...         return True
    ...
    ...     def cleanup(self) -> None:
    ...         self._memory.clear()
    ...         self._initialized = False
    ...
    ...     def get_device_info(self) -> dict:
    ...         return {"device": "cuda:0", "memory": 8192}
    ...
    ...     def allocate(self, size_bytes: int) -> int:
    ...         ptr = len(self._memory) + 1
    ...         self._memory[ptr] = size_bytes
    ...         return ptr
    ...
    ...     def free(self, ptr: int) -> None:
    ...         if ptr in self._memory:
    ...             del self._memory[ptr]
    ...
    ...     def memcpy_h2d(self, dst_ptr: int, src_data: list, size_bytes: int) -> None:
    ...         pass  # Copiar dados host->device
    ...
    ...     def memcpy_d2h(self, dst_data: list, src_ptr: int, size_bytes: int) -> None:
    ...         pass  # Copiar dados device->host
    ...
    ...     def synchronize(self) -> None:
    ...         pass  # Aguardar operações GPU completarem
    ...
    ...     def matmul(self, a_ptr: int, b_ptr: int, c_ptr: int,
    ...                M: int, N: int, K: int) -> None:
    ...         pass  # Executar multiplicação de matrizes
"""

from abc import abstractmethod
from typing import Any, Dict

from .i_plugin import IPlugin


class IGPUPlugin(IPlugin):
    """
    Interface abstrata para plugins GPU.

    Estende IPlugin com métodos específicos para gerenciamento de memória
    GPU e execução de kernels.

    Atributos:
        Herdados de IPlugin - cada implementação gerencia seu próprio estado.

    Métodos Abstratos Adicionais:
        allocate(size_bytes): Aloca memória na GPU
        free(ptr): Libera memória da GPU
        memcpy_h2d(dst, src, size): Copia dados Host -> Device
        memcpy_d2h(dst, src, size): Copia dados Device -> Host
        synchronize(): Sincroniza operações GPU
        matmul(a, b, c, M, N, K): Executa multiplicação de matrizes

    Exemplo de Implementação:
        >>> class CUDAGPUPlugin(IGPUPlugin):
        ...     def __init__(self):
        ...         self._initialized = False
        ...         self._allocations = {}
        ...         self._next_ptr = 1000
        ...
        ...     def initialize(self) -> bool:
        ...         # Inicializar contexto CUDA
        ...         self._initialized = True
        ...         return True
        ...
        ...     def cleanup(self) -> None:
        ...         # Liberar todas alocações
        ...         for ptr in list(self._allocations.keys()):
        ...             self.free(ptr)
        ...         self._initialized = False
        ...
        ...     def get_device_info(self) -> dict:
        ...         return {
        ...             "device": "cuda:0",
        ...             "device_name": "NVIDIA RTX 3080",
        ...             "memory": 10240,
        ...             "compute_capability": "8.6"
        ...         }
        ...
        ...     def allocate(self, size_bytes: int) -> int:
        ...         ptr = self._next_ptr
        ...         self._next_ptr += 1
        ...         self._allocations[ptr] = size_bytes
        ...         # cudaMalloc(...) em implementação real
        ...         return ptr
        ...
        ...     def free(self, ptr: int) -> None:
        ...         if ptr in self._allocations:
        ...             del self._allocations[ptr]
        ...             # cudaFree(...) em implementação real
        ...
        ...     def memcpy_h2d(self, dst_ptr: int, src_data: list,
        ...                    size_bytes: int) -> None:
        ...         # cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice)
        ...         pass
        ...
        ...     def memcpy_d2h(self, dst_data: list, src_ptr: int,
        ...                    size_bytes: int) -> None:
        ...         # cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost)
        ...         pass
        ...
        ...     def synchronize(self) -> None:
        ...         # cudaDeviceSynchronize()
        ...         pass
        ...
        ...     def matmul(self, a_ptr: int, b_ptr: int, c_ptr: int,
        ...                M: int, N: int, K: int) -> None:
        ...         # Executar kernel CUDA de matmul
        ...         pass
    """

    @abstractmethod
    def allocate(self, size_bytes: int) -> Any:
        """
        Aloca memória na GPU.

        Args:
            size_bytes: Tamanho em bytes para alocar.

        Returns:
            Any: Handle ou pointer para a memória alocada.

        Raises:
            MemoryError: Se não houver memória suficiente.

        Exemplo:
            >>> ptr = plugin.allocate(1024)
            >>> print(f"Alocado em ptr {ptr}")
        """
        pass

    @abstractmethod
    def free(self, ptr: Any) -> None:
        """
        Libera memória previamente alocada na GPU.

        Args:
            ptr: Handle ou pointer retornado por allocate().

        Note:
            Este método não deve levantar exceções. Se o pointer for inválido,
            deve apenas logar um warning.

        Exemplo:
            >>> ptr = plugin.allocate(1024)
            >>> plugin.free(ptr)
        """
        pass

    @abstractmethod
    def memcpy_h2d(self, dst_ptr: Any, src_data: Any, size_bytes: int) -> None:
        """
        Copia dados da memória Host para a memória Device (GPU).

        Args:
            dst_ptr: Pointer de destino na GPU (retornado por allocate).
            src_data: Dados de origem na memória do host.
            size_bytes: Número de bytes para copiar.

        Exemplo:
            >>> data = [1.0, 2.0, 3.0, 4.0]
            >>> ptr = plugin.allocate(len(data) * 4)  # 4 bytes por float
            >>> plugin.memcpy_h2d(ptr, data, len(data) * 4)
        """
        pass

    @abstractmethod
    def memcpy_d2h(self, dst_data: Any, src_ptr: Any, size_bytes: int) -> None:
        """
        Copia dados da memória Device (GPU) para a memória Host.

        Args:
            dst_data: Buffer de destino na memória do host.
            src_ptr: Pointer de origem na GPU.
            size_bytes: Número de bytes para copiar.

        Exemplo:
            >>> result = [0.0] * 4
            >>> plugin.memcpy_d2h(result, ptr, len(result) * 4)
            >>> print(result)
            [1.0, 2.0, 3.0, 4.0]
        """
        pass

    @abstractmethod
    def synchronize(self) -> None:
        """
        Bloqueia até todas as operações na GPU completarem.

        Este método é útil para garantir que operações assíncronas
        tenham completado antes de prosseguir.

        Exemplo:
            >>> plugin.matmul(a_ptr, b_ptr, c_ptr, M, N, K)
            >>> plugin.synchronize()  # Aguardar completude
            >>> result = [0.0] * (M * N)
            >>> plugin.memcpy_d2h(result, c_ptr, M * N * 4)
        """
        pass

    @abstractmethod
    def matmul(self, a_ptr: Any, b_ptr: Any, c_ptr: Any,
               M: int, N: int, K: int) -> None:
        """
        Executa multiplicação de matrizes C = A @ B na GPU.

        Args:
            a_ptr: Pointer para matriz A (M x K) na GPU.
            b_ptr: Pointer para matriz B (K x N) na GPU.
            c_ptr: Pointer para matriz resultado C (M x N) na GPU.
            M: Número de linhas da matriz A e C.
            N: Número de colunas da matriz B e C.
            K: Número de colunas de A e linhas de B.

        Note:
            As matrizes devem estar previamente alocadas na GPU e os dados
            copiados via memcpy_h2d antes de chamar este método.

        Exemplo:
            >>> # Alocar matrizes
            >>> a_ptr = plugin.allocate(M * K * 4)
            >>> b_ptr = plugin.allocate(K * N * 4)
            >>> c_ptr = plugin.allocate(M * N * 4)
            >>> # Copiar dados
            >>> plugin.memcpy_h2d(a_ptr, data_a, M * K * 4)
            >>> plugin.memcpy_h2d(b_ptr, data_b, K * N * 4)
            >>> # Executar matmul
            >>> plugin.matmul(a_ptr, b_ptr, c_ptr, M, N, K)
            >>> plugin.synchronize()
            >>> # Ler resultado
            >>> result = [0.0] * (M * N)
            >>> plugin.memcpy_d2h(result, c_ptr, M * N * 4)
        """
        pass


# Alias para compatibilidade com código existente
GPUHardwareInterface = IGPUPlugin


__all__ = ["IGPUPlugin", "GPUHardwareInterface"]
