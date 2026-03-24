#!/usr/bin/env python
"""
Configuração de Early Exit - Qwen3-VL-2B

Permite ajustar o threshold de confiança para Early Exit.

Usage:
    python scripts/config_early_exit.py --confidence 0.9 --min-layers 8
"""

from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))


class EarlyExitConfig:
    """
    Configuração de Early Exit.

    Args:
        min_layers: Número mínimo de camadas antes de permitir early exit
        confidence_threshold: Threshold de confiança para exit (0.0 a 1.0)
        use_entropy: Usar entropia para cálculo de confiança
        use_margin: Usar margem entre top-2 tokens
    """

    def __init__(
        self,
        min_layers: int = 8,
        confidence_threshold: float = 0.9,
        use_entropy: bool = True,
        use_margin: bool = False,
    ):
        self.min_layers = min_layers
        self.confidence_threshold = confidence_threshold
        self.use_entropy = use_entropy
        self.use_margin = use_margin

    def to_dict(self) -> dict:
        return {
            "min_layers": self.min_layers,
            "confidence_threshold": self.confidence_threshold,
            "use_entropy": self.use_entropy,
            "use_margin": self.use_margin,
        }

    def __repr__(self):
        return (
            f"EarlyExitConfig(min_layers={self.min_layers}, "
            f"threshold={self.confidence_threshold})"
        )


def create_config_with_early_exit(
    confidence_threshold: float = 0.9, min_layers: int = 8, save_path: str = None
) -> Qwen3VL2BConfig:
    """
    Criar configuração Qwen3-VL-2B com Early Exit.

    Args:
        confidence_threshold: Threshold de confiança (0.5 a 1.0)
        min_layers: Camadas mínimas antes de exit
        save_path: Path para salvar configuração (opcional)

    Returns:
        Qwen3VL2BConfig com early_exit_config
    """
    config = Qwen3VL2BConfig()

    # Adicionar configuração de Early Exit
    early_exit = EarlyExitConfig(min_layers=min_layers, confidence_threshold=confidence_threshold)

    # Anexar ao config
    config.early_exit_config = early_exit

    print("Configuração de Early Exit criada:")
    print(f"  min_layers: {min_layers}")
    print(f"  confidence_threshold: {confidence_threshold}")
    print(f"  Expected speedup: {estimate_speedup(confidence_threshold):.1f}x")

    if save_path:
        with open(save_path, "w") as f:
            json.dump(early_exit.to_dict(), f, indent=2)
        print(f"  Config salva em: {save_path}")

    return config


def estimate_speedup(confidence_threshold: float) -> float:
    """
    Estimar speedup baseado no threshold de confiança.

    Threshold mais baixo = mais early exits = mais speedup
    """
    # Estimativa baseada em experimentos típicos de early exit
    if confidence_threshold >= 0.95:
        return 1.2  # 20% speedup
    elif confidence_threshold >= 0.9:
        return 1.5  # 50% speedup
    elif confidence_threshold >= 0.8:
        return 1.8  # 80% speedup
    else:
        return 2.0  # 100% speedup (threshold muito baixo)


def test_early_exit_configs():
    """
    Testar diferentes configurações de Early Exit.
    """
    print("=" * 70)
    print("TESTE DE CONFIGURAÇÕES DE EARLY EXIT")
    print("=" * 70)
    print()

    configs = [
        (0.95, 12, "Conservador"),
        (0.90, 10, "Balanceado"),
        (0.85, 8, "Agressivo"),
        (0.80, 6, "Muito Agressivo"),
    ]

    print(f"{'Config':<20} {'Threshold':<12} {'Min Layers':<12} {'Speedup Est.':<15}")
    print("-" * 70)

    for threshold, min_layers, name in configs:
        speedup = estimate_speedup(threshold)
        print(f"{name:<20} {threshold:<12.2f} {min_layers:<12} {speedup:<15.1f}x")

    print()
    print("Recomendações:")
    print("  - Conservador (0.95): Máxima qualidade, speedup moderado")
    print("  - Balanceado (0.90):  Qualidade boa, speedup significativo (RECOMENDADO)")
    print("  - Agressivo (0.85):   Qualidade aceitável, alto speedup")
    print("  - Muito Agressivo (0.80): Qualidade reduzida, speedup máximo")


def main():
    parser = argparse.ArgumentParser(description="Configurar Early Exit para Qwen3-VL-2B")

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.9,
        help="Threshold de confiança (0.5 a 1.0). Default: 0.9",
    )

    parser.add_argument(
        "--min-layers", type=int, default=8, help="Camadas mínimas antes de exit. Default: 8"
    )

    parser.add_argument("--test", action="store_true", help="Testar diferentes configurações")

    parser.add_argument(
        "--save", type=str, default=None, help="Salvar configuração em arquivo JSON"
    )

    args = parser.parse_args()

    if args.test:
        test_early_exit_configs()
    else:
        # Validar threshold
        if not 0.5 <= args.confidence <= 1.0:
            print("ERRO: confidence deve estar entre 0.5 e 1.0")
            sys.exit(1)

        # Criar config
        _config = create_config_with_early_exit(  # noqa: F841
            confidence_threshold=args.confidence, min_layers=args.min_layers, save_path=args.save
        )

        print()
        print("Para usar esta configuração:")
        print("  from scripts.config_early_exit import create_config_with_early_exit")
        print("  config = create_config_with_early_exit(confidence=0.9, min_layers=8)")
        print("  model = create_qwen3_vl_2b_model(config, device='cuda')")


if __name__ == "__main__":
    main()
