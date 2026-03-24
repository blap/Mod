#!/usr/bin/env python3
"""
Testes de integração do CppTensorOps no Inferencer.

Valida que:
- CppOpsWrapper é detectado corretamente
- RMSNorm funciona com CppTensorOps
- Fallback para tensor_ops.dll funciona
- Zero NaN/Inf nos outputs

Usage:
    python -m unittest models/qwen3_vl_2b/tests/test_cpp_ops_integration.py -v
"""

import logging
import math
import os
import random
import sys
import unittest

# Adicionar root do projeto ao path
sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../")),
)

logger = logging.getLogger(__name__)


def _generate_random_list(length: int, mean: float = 0.0, std: float = 1.0) -> list:
    """Gerar lista de números aleatórios com distribuição normal aproximada.
    
    Args:
        length: Tamanho da lista
        mean: Média da distribuição
        std: Desvio padrão
        
    Returns:
        Lista de floats aleatórios
    """
    # Usar Box-Muller transform para gerar distribuição normal
    result = []
    for _ in range(length):
        u1 = random.random()
        u2 = random.random()
        # Evitar log(0)
        u1 = max(u1, 1e-10)
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        result.append(mean + std * z)
    return result


class TestCppOpsIntegration(unittest.TestCase):
    """Testes de integração do CppTensorOps no Inferencer."""

    def test_cpp_ops_available(self):
        """Testar se CppTensorOps é detectado."""
        from inference_pio.models.qwen3_vl_2b.utils.cpp_ops_wrapper import CppOpsWrapper

        cpp_ops = CppOpsWrapper()
        self.assertIsInstance(cpp_ops.available, bool)
        logger.info(f"CppTensorOps disponível: {cpp_ops.available}")

    def test_cpp_ops_rms_norm(self):
        """Testar rms_norm com CppTensorOps."""
        from inference_pio.models.qwen3_vl_2b.utils.cpp_ops_wrapper import CppOpsWrapper

        cpp_ops = CppOpsWrapper()
        if cpp_ops.available:
            # Gerar dados aleatórios sem numpy: 1x34x2048 = 69632 elementos
            hidden = _generate_random_list(1 * 34 * 2048, mean=0.0, std=1.0)
            weight = _generate_random_list(2048, mean=0.0, std=1.0)
            result = cpp_ops.rms_norm(hidden, weight, eps=1e-6)
            self.assertIsNotNone(result)
            self.assertEqual(len(result), len(hidden))

            # Verificar zero NaN/Inf
            has_nan = any(math.isnan(x) for x in result)
            has_inf = any(math.isinf(x) for x in result)
            self.assertFalse(has_nan, "Resultado contém NaN")
            self.assertFalse(has_inf, "Resultado contém Inf")

            logger.info(f"RMSNorm CppTensorOps: input={len(hidden)}, output={len(result)}")
        else:
            logger.warning("CppTensorOps não disponível, testando fallback")
            # Testar fallback Python
            hidden = [1.0, 2.0, 3.0, 4.0, 5.0]
            weight = [1.0] * 5
            result = cpp_ops.rms_norm(hidden, weight, eps=1e-6)
            self.assertIsNotNone(result)
            self.assertEqual(len(result), 5)

    def test_cpp_ops_fallback(self):
        """Testar fallback quando CppTensorOps indisponível."""
        from inference_pio.models.qwen3_vl_2b.utils.cpp_ops_wrapper import CppOpsWrapper

        cpp_ops = CppOpsWrapper()

        # Testar todas as operações
        hidden = [1.0, 2.0, 3.0, 4.0, 5.0]
        weight = [1.0, 1.0, 1.0, 1.0, 1.0]

        # RMSNorm
        result = cpp_ops.rms_norm(hidden, weight, eps=1e-6)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 5)

        # SiLU
        result = cpp_ops.silu(hidden)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 5)

        # Softmax
        result = cpp_ops.softmax(hidden)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 5)

        # GELU
        result = cpp_ops.gelu(hidden)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 5)

        logger.info("Todas as operações fallback funcionaram")

    def test_cpp_ops_no_nan_inf(self):
        """Testar que operações não produzem NaN/Inf."""
        from inference_pio.models.qwen3_vl_2b.utils.cpp_ops_wrapper import CppOpsWrapper

        cpp_ops = CppOpsWrapper()

        # Testar com valores extremos
        test_cases = [
            [0.0] * 100,  # Zeros
            [1.0] * 100,  # Uns
            [-1000.0, 1000.0] * 50,  # Valores extremos
            [1e-10, 1e10] * 50,  # Valores muito pequenos/grandes
        ]

        weight = [1.0] * 100

        for i, hidden in enumerate(test_cases):
            # RMSNorm
            result = cpp_ops.rms_norm(hidden, weight, eps=1e-6)
            has_nan = any(math.isnan(x) for x in result)
            has_inf = any(math.isinf(x) for x in result)
            self.assertFalse(has_nan, f"RMSNorm caso {i} produziu NaN")
            self.assertFalse(has_inf, f"RMSNorm caso {i} produziu Inf")

            # SiLU
            result = cpp_ops.silu(hidden)
            has_nan = any(math.isnan(x) for x in result)
            has_inf = any(math.isinf(x) for x in result)
            self.assertFalse(has_nan, f"SiLU caso {i} produziu NaN")
            self.assertFalse(has_inf, f"SiLU caso {i} produziu Inf")

            # Softmax
            result = cpp_ops.softmax(hidden)
            has_nan = any(math.isnan(x) for x in result)
            has_inf = any(math.isinf(x) for x in result)
            self.assertFalse(has_nan, f"Softmax caso {i} produziu NaN")
            self.assertFalse(has_inf, f"Softmax caso {i} produziu Inf")

        logger.info("Zero NaN/Inf em todos os casos de teste")

    def test_inferencer_cpp_ops_initialization(self):
        """Testar que Inferencer inicializa CppOpsWrapper."""
        # Mock do modelo para evitar carregamento real
        import unittest.mock as mock

        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer

        # Mock do tokenizer e modelo
        with mock.patch(
            "inference_pio.models.qwen3_vl_2b.inferencer.Qwen3VLTokenizer"
        ) as mock_tokenizer:
            with mock.patch.object(Inferencer, "_load_model", return_value={}):
                with mock.patch.object(Inferencer, "_resolve_device", return_value="cpu"):
                    mock_tokenizer.return_value.special_tokens = {"eos": 151643}

                    # Criar inferencer (vai inicializar CppOpsWrapper)
                    inferencer = Inferencer(
                        model_path="mock_path",
                        device="cpu",
                        max_new_tokens=10,
                    )

                    # Verificar que cpp_ops foi inicializado
                    self.assertTrue(hasattr(inferencer, "cpp_ops"))
                    self.assertIsInstance(inferencer.cpp_ops.available, bool)

                    logger.info(f"Inferencer cpp_ops disponível: {inferencer.cpp_ops.available}")

    def test_inferencer_forward_pass_with_cpp_ops(self):
        """Testar forward pass usa CppOpsWrapper."""
        import unittest.mock as mock

        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer

        # Mock do tokenizer e modelo
        with mock.patch(
            "inference_pio.models.qwen3_vl_2b.inferencer.Qwen3VLTokenizer"
        ) as mock_tokenizer:
            with mock.patch.object(Inferencer, "_load_model", return_value={}):
                with mock.patch.object(Inferencer, "_resolve_device", return_value="cpu"):
                    mock_tokenizer.return_value.special_tokens = {"eos": 151643}

                    inferencer = Inferencer(
                        model_path="mock_path",
                        device="cpu",
                        max_new_tokens=10,
                    )

                    # Mock dos pesos do modelo
                    inferencer.model = {
                        "embed_tokens": [0.1] * (151936 * 2048),
                        "layers": [
                            {
                                "qkv_weight": [0.01] * ((16 + 2 * 8) * 128 * 2048),
                                "qkv_bias": [0.0] * ((16 + 2 * 8) * 128),
                                "o_weight": [0.01] * (2048 * 2048),
                                "o_bias": [0.0] * 2048,
                                "gate_weight": [0.01] * (5632 * 2048),
                                "up_weight": [0.01] * (5632 * 2048),
                                "down_weight": [0.01] * (2048 * 5632),
                                "input_layernorm_weight": [1.0] * 2048,
                                "post_attention_layernorm_weight": [1.0] * 2048,
                            }
                        ],
                        "norm_weight": [1.0] * 2048,
                    }

                    # Executar forward pass
                    input_ids = [1, 2, 3, 4, 5]
                    logits = inferencer._forward_pass(input_ids)

                    # Verificar output
                    self.assertIsNotNone(logits)
                    self.assertEqual(len(logits), 151936)

                    # Verificar zero NaN/Inf
                    has_nan = any(math.isnan(x) for x in logits)
                    has_inf = any(math.isinf(x) for x in logits)
                    self.assertFalse(has_nan, "Logits contêm NaN")
                    self.assertFalse(has_inf, "Logits contêm Inf")

                    logger.info(
                        f"Forward pass: input={len(input_ids)}, output={len(logits)}, "
                        f"cpp_ops={inferencer.cpp_ops.available}"
                    )


class TestCppOpsRMSNormCorrectness(unittest.TestCase):
    """Testar corretude numérica do RMSNorm."""

    def test_rms_norm_correctness(self):
        """Testar que RMSNorm produz resultados corretos."""
        from inference_pio.models.qwen3_vl_2b.utils.cpp_ops_wrapper import CppOpsWrapper

        cpp_ops = CppOpsWrapper()

        # Input simples
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        weight = [1.0, 1.0, 1.0, 1.0, 1.0]
        eps = 1e-6

        # Calcular RMS esperado manualmente
        n = len(x)
        rms_expected = math.sqrt(sum(val**2 for val in x) / n + eps)
        expected = [val / rms_expected * w for val, w in zip(x, weight)]

        # Calcular com CppOps
        result = cpp_ops.rms_norm(x, weight, eps)

        # Comparar
        for i, (exp, res) in enumerate(zip(expected, result)):
            self.assertAlmostEqual(
                exp, res, places=5, msg=f"Diferença no índice {i}: esperado={exp}, resultado={res}"
            )

        logger.info("RMSNorm corretude numérica verificada")


if __name__ == "__main__":
    # Configurar logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Executar testes
    unittest.main(verbosity=2)
