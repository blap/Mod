"""
Adaptive Model - Usa AdaptiveTensor.

ZERO dependências externas.
Cada operação decide onde executar baseado em recursos.

Usage:
    from inference_pio.models.qwen3_vl_2b.adaptive_model import AdaptiveQwen3VL2BModel
    from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
    from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor

    config = Qwen3VL2BConfig()
    model = AdaptiveQwen3VL2BModel(config, model_path="", skip_weight_init=True)

    # Criar input adaptativo
    input_data = [float(i) for i in range(10)]
    input_tensor = AdaptiveTensor(input_data, [1, 10])

    # Forward pass adaptativo
    output = model.forward(input_tensor)

Note:
    Este é um modelo simplificado para demonstração do conceito adaptativo.
    Para produção, usar Qwen3VLInferencePipeline com mode='adaptive'.
"""

from typing import Any

from inference_pio.core.engine.adaptive_tensor import AdaptiveTensor
from inference_pio.core.engine.resource_manager import ResourceManager
from inference_pio.core.engine.tensor_pool import TensorPool

from .config import Qwen3VL2BConfig


class AdaptiveQwen3VL2BModel:
    """
    Modelo adaptativo Qwen3-VL-2B (simplificado).

    Este modelo é uma demonstração do conceito de inferência adaptativa.
    Ele usa ResourceManager para decidir automaticamente entre GPU e CPU
    baseado nos recursos disponíveis.

    Features:
    - Usa hardware_config.dll para detecção de hardware
    - Usa memory_manager.dll para gerenciamento de memória
    - ZERO dependências externas
    - Decisão automática GPU/CPU por operação

    Note:
        Para um modelo completo, usar Qwen3VLInferencePipeline com mode='adaptive'.

    Attributes:
        config: Configuração do modelo
        model_path: Caminho para pesos do modelo
        resource_manager: Gerenciador de recursos
        tensor_pool: Pool de tensores para reutilização
    """

    def __init__(self, config: Qwen3VL2BConfig, model_path: str, skip_weight_init: bool = True):
        """
        Inicializar modelo adaptativo simplificado.

        Args:
            config: Configuração do modelo
            model_path: Caminho para pesos do modelo
            skip_weight_init: Pular inicialização de pesos (mais rápido para testes)
        """
        self.config = config
        self.model_path = model_path
        self.skip_weight_init = skip_weight_init

        # Recursos (singleton cache)
        self.resource_manager = ResourceManager()
        self.tensor_pool = TensorPool.get_instance()

        print("[ADAPTIVE] Modelo adaptativo inicializado")
        print("[ADAPTIVE] Usa hardware_config.dll para detecção")
        print("[ADAPTIVE] Usa memory_manager.dll para gerenciamento")
        print("[ADAPTIVE] ZERO dependências externas")
        print(f"[ADAPTIVE] GPU disponível: {self.resource_manager.gpu_available}")
        print(f"[ADAPTIVE] VRAM disponível: {self.resource_manager.gpu_vram_available:.0f} MB")

    def _get_size_mb(self, data: Any) -> float:
        """Obter tamanho dos dados em MB."""
        # Calcular tamanho sem numpy
        def get_size(d):
            if isinstance(d, (list, tuple)):
                if len(d) == 0:
                    return 0
                # Assumir float32 (4 bytes por elemento)
                count = 0
                stack = [d]
                while stack:
                    item = stack.pop()
                    if isinstance(item, (list, tuple)):
                        stack.extend(item)
                    else:
                        count += 1
                return count * 4  # 4 bytes por float
            return 0

        try:
            return get_size(data) / (1024 * 1024)
        except Exception:
            return 0.001  # Assume small if can't calculate

    def forward(self, input_ids: Any) -> AdaptiveTensor:
        """
        Forward pass adaptativo simplificado.

        Este forward pass é uma demonstração do conceito.
        Para produção, usar o modelo completo via Qwen3VLInferencePipeline.

        Args:
            input_ids: Input IDs ou AdaptiveTensor

        Returns:
            Logits de saída (AdaptiveTensor)
        """
        # Converter input para AdaptiveTensor se necessário
        if isinstance(input_ids, AdaptiveTensor):
            hidden = input_ids
            data = hidden.data
        else:
            data = input_ids
            hidden = AdaptiveTensor(data, [1, len(data)])

        # Simular forward pass (demonstração)
        # Em produção, isso executaria as camadas reais do modelo

        size_mb = self._get_size_mb(data)
        device = self.resource_manager.decide_device(size_mb) if size_mb > 0 else "cpu"

        print(f"[ADAPTIVE] Forward pass ({size_mb:.4f} MB) -> {device}")

        # Para demonstração, retornar o input como output
        # Em produção, executaria: embed -> layers -> norm -> lm_head
        return hidden

    def generate(
        self,
        input_ids: Any,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
    ) -> AdaptiveTensor:
        """
        Geração adaptativa de texto (simplificada).

        Args:
            input_ids: Input IDs ou AdaptiveTensor
            max_new_tokens: Máximo de tokens para gerar
            temperature: Temperatura de sampling
            top_p: Top-p sampling
            top_k: Top-k sampling

        Returns:
            Tokens gerados (AdaptiveTensor)
        """
        # Forward pass inicial
        logits = self.forward(input_ids)

        # Para demonstração, retornar logits
        # Em produção, faria sampling e decoding
        return logits

    def __repr__(self) -> str:
        return (
            f"AdaptiveQwen3VL2BModel(\n"
            f"  config={self.config.model_name},\n"
            f"  adaptive=True,\n"
            f"  gpu_available={self.resource_manager.gpu_available}\n"
            f")"
        )


__all__ = ["AdaptiveQwen3VL2BModel"]
