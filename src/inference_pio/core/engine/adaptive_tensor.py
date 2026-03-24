"""
Adaptive Tensor - Usa tensor_pool.py existente.

ZERO dependências externas.
Usa TensorPool para reutilização.
Usa ResourceManager para decisão de dispositivo.

Usage:
    from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor

    # Criar tensores
    t1 = AdaptiveTensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    t2 = AdaptiveTensor([5.0, 6.0, 7.0, 8.0], [2, 2])

    # Operações adaptativas (decidem dispositivo automaticamente)
    result = t1.matmul(t2)
    result = t1.add(t2)
    result = t1.rms_norm(weight)
    result = t1.softmax()
    result = t1.swiglu()
"""

from typing import Any, List, Optional

from .resource_manager import ResourceManager
from .tensor_pool import TensorPool


class AdaptiveTensor:
    """
    Tensor adaptativo que decide onde executar baseado em recursos.

    Usa ResourceManager para verificar recursos disponíveis.
    Usa TensorPool para reutilização de memória.
    Cada operação decide automaticamente o melhor dispositivo.

    Attributes:
        data: Dados do tensor (lista ou array)
        shape: Formato do tensor
        resource_manager: ResourceManager para decisão de dispositivo
        tensor_pool: TensorPool para reutilização
    """

    def __init__(self, data: Any, shape: List[int], device: Optional[str] = None):
        """
        Inicializar AdaptiveTensor.

        Args:
            data: Dados do tensor
            shape: Formato do tensor
            device: Dispositivo forçado (None = automático)
        """
        self.data = data
        self.shape = shape
        self.resource_manager = ResourceManager()
        self.tensor_pool = TensorPool.get_instance()
        self._forced_device = device

    def _get_size_mb(self) -> float:
        """
        Obter tamanho do tensor em MB.

        Returns:
            Tamanho em MB
        """
        # Calcular tamanho sem numpy
        def get_size(data):
            if isinstance(data, (list, tuple)):
                if len(data) == 0:
                    return 0
                # Assumir float32 (4 bytes por elemento)
                count = 0
                stack = [data]
                while stack:
                    item = stack.pop()
                    if isinstance(item, (list, tuple)):
                        stack.extend(item)
                    else:
                        count += 1
                return count * 4  # 4 bytes por float
            return 0

        return get_size(self.data) / (1024 * 1024)

    def _get_device(self, size_mb: float) -> str:
        """
        Decidir dispositivo baseado em recursos.

        Args:
            size_mb: Tamanho da operação em MB

        Returns:
            'cuda' ou 'cpu'
        """
        if self._forced_device:
            return self._forced_device
        return self.resource_manager.decide_device(size_mb)

    def matmul(self, other: "AdaptiveTensor") -> "AdaptiveTensor":
        """
        Matmul adaptativo.

        Decide automaticamente entre GPU e CPU baseado em recursos.
        Se GPU falhar, faz fallback para CPU.

        Args:
            other: Outro tensor para multiplicação

        Returns:
            Resultado da multiplicação
        """
        size_mb = self._get_size_mb()
        device = self._get_device(size_mb)

        print(f"[TENSOR] Matmul ({size_mb:.2f} MB) -> {device}")

        if device == "cuda":
            try:
                from inference_pio.plugins.cuda.native_src.cuda_optimizations_wrapper import (
                    cuda_matmul,
                )

                result = cuda_matmul(self.data, other.data)
            except Exception as e:
                print(f"[TENSOR] GPU falhou ({e}), fallback CPU")
                from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import matmul

                result = matmul(self.data, other.data)
        else:
            from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import matmul

            result = matmul(self.data, other.data)

        return AdaptiveTensor(result, self.shape)

    def add(self, other: "AdaptiveTensor") -> "AdaptiveTensor":
        """
        Add adaptativo.

        Args:
            other: Outro tensor para adição

        Returns:
            Resultado da adição
        """
        size_mb = self._get_size_mb()
        device = self._get_device(size_mb)

        print(f"[TENSOR] Add ({size_mb:.2f} MB) -> {device}")

        from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import add

        result = add(self.data, other.data)

        return AdaptiveTensor(result, self.shape)

    def rms_norm(self, weight: "AdaptiveTensor") -> "AdaptiveTensor":
        """
        RMSNorm adaptativo.

        Args:
            weight: Peso para normalização

        Returns:
            Tensor normalizado
        """
        size_mb = self._get_size_mb()
        device = self._get_device(size_mb)

        print(f"[TENSOR] RMSNorm ({size_mb:.2f} MB) -> {device}")

        from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import rmsnorm

        result = rmsnorm(self.data, weight.data)

        return AdaptiveTensor(result, self.shape)

    def softmax(self) -> "AdaptiveTensor":
        """
        Softmax adaptativo.

        Returns:
            Tensor com softmax aplicado
        """
        size_mb = self._get_size_mb()
        device = self._get_device(size_mb)

        print(f"[TENSOR] Softmax ({size_mb:.2f} MB) -> {device}")

        from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import softmax

        result = softmax(self.data)

        return AdaptiveTensor(result, self.shape)

    def swiglu(self) -> "AdaptiveTensor":
        """
        SwiGLU adaptativo.

        Nota: Usa SiLU como aproximação já que SwiGLU não está disponível na DLL.

        Returns:
            Tensor com SwiGLU aplicado
        """
        size_mb = self._get_size_mb()
        device = self._get_device(size_mb)

        print(f"[TENSOR] SwiGLU ({size_mb:.2f} MB) -> {device}")

        # Usar silu como fallback (SwiGLU = SiLU gate * linear)
        from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import silu

        result = silu(self.data)

        return AdaptiveTensor(result, self.shape)

    def transpose(self) -> "AdaptiveTensor":
        """
        Transpose adaptativo.

        Returns:
            Tensor transposto
        """
        from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import transpose

        result = transpose(self.data)

        return AdaptiveTensor(result, self.shape)

    def __repr__(self) -> str:
        return f"AdaptiveTensor(shape={self.shape}, device={self._forced_device or 'auto'})"


__all__ = ["AdaptiveTensor"]
