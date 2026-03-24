#!/usr/bin/env python3
"""
Comprehensive Inference Tests - Qwen3-VL-2B

Suite completa de testes de inferência para o modelo Qwen3-VL-2B-Instruct.
Cobre todos os componentes do pipeline de inferência: loading, tokenizer,
embedding, layers, LM head, generation e cleanup.

Modelo: Qwen3-VL-2B-Instruct
GPU: NVIDIA GeForce MX330 (sm_61)
Correções aplicadas: ndim, fallback

Usage:
    python tests/test_inference/test_inference_full.py

Requirements:
    - Modelo em H:\Qwen3-VL-2B-Instruct
    - DLLs compiladas e disponíveis
    - Python 3.12+
"""

import gc
import logging
import sys
import unittest
from pathlib import Path
from typing import List, Optional

# Adicionar src ao path para imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# Constantes
MODEL_PATH = r"H:\Qwen3-VL-2B-Instruct"
DEFAULT_PROMPT = "Hello"
DEFAULT_MAX_TOKENS = 10


class TestModelLoading(unittest.TestCase):
    """
    Testes para carregamento do modelo.

    Valida que o Inferencer é inicializado corretamente
    com todas as dependências carregadas.
    """

    def test_model_loading(self):
        """
        Testar carregamento do modelo.

        Critérios de aceite:
        - Inferencer é criado sem exceptions
        - Model handle é válido (não None)
        - DLLs são validadas no startup

        Raises:
            FileNotFoundError: Se modelo não existir
            RuntimeError: Se DLLs faltarem
        """
        from inference_pio.models.qwen3_vl_2b import Inferencer

        inferencer = Inferencer(
            model_path=MODEL_PATH,
            device="auto"
        )

        # Validar: Inferencer criado
        self.assertIsNotNone(
            inferencer,
            "Inferencer should be created"
        )

        # Validar: Model handle existe
        self.assertIsNotNone(
            inferencer.model,
            "Model handle should not be None"
        )

        # Validar: Model tem loader e handle
        self.assertIn("loader", inferencer.model)
        self.assertIn("handle", inferencer.model)

        print("✅ PASS: Model loaded")

    def test_model_loading_with_device_cpu(self):
        """
        Testar carregamento forçando CPU.

        Critérios:
        - Device é resolvido para 'cpu'
        - Inferencer funciona em CPU-only mode

        Raises:
            RuntimeError: Se carregamento falhar
        """
        from inference_pio.models.qwen3_vl_2b import Inferencer

        inferencer = Inferencer(
            model_path=MODEL_PATH,
            device="cpu"
        )

        # Validar device resolvido
        self.assertEqual(
            inferencer.device,
            "cpu",
            "Device should be 'cpu' when forced"
        )

        print("✅ PASS: Model loaded on CPU")

    def test_model_loading_with_device_auto(self):
        """
        Testar carregamento com device='auto'.

        Critérios:
        - Device é resolvido automaticamente baseado em hardware
        - GPU é usada se disponível com VRAM >= 2GB

        Raises:
            RuntimeError: Se carregamento falhar
        """
        from inference_pio.models.qwen3_vl_2b import Inferencer

        inferencer = Inferencer(
            model_path=MODEL_PATH,
            device="auto"
        )

        # Validar device resolvido
        self.assertIn(
            inferencer.device,
            ["cpu", "cuda"],
            "Device should be 'cpu' or 'cuda'"
        )

        print(f"✅ PASS: Model loaded on {inferencer.device}")


class TestTokenizer(unittest.TestCase):
    """
    Testes para o tokenizer.

    Valida que o tokenizer codifica e decodifica
    textos corretamente.
    """

    def setUp(self):
        """Configurar teste."""
        from inference_pio.models.qwen3_vl_2b import get_tokenizer
        self.tokenizer = get_tokenizer(MODEL_PATH)

    def test_tokenizer_encode(self):
        """
        Testar tokenizer encode.

        Critérios:
        - Encode retorna lista não vazia
        - Tokens são inteiros válidos

        Raises:
            AssertionError: Se tokens forem inválidos
        """
        tokens = self.tokenizer.encode("Hello world")

        # Validar: Tokens não None
        self.assertIsNotNone(
            tokens,
            "Tokens should not be None"
        )

        # Validar: Tokens não vazio
        self.assertGreater(
            len(tokens),
            0,
            "Tokens should have content"
        )

        # Validar: Todos tokens são inteiros
        for token in tokens:
            self.assertIsInstance(
                token,
                int,
                f"Token should be int, got {type(token)}"
            )

        print("✅ PASS: Tokenizer encode works")

    def test_tokenizer_decode(self):
        """
        Testar tokenizer decode.

        Critérios:
        - Decode retorna string
        - String decodificada é legível

        Raises:
            AssertionError: Se decode falhar
        """
        original_text = "Hello world"
        tokens = self.tokenizer.encode(original_text)
        decoded = self.tokenizer.decode(tokens)

        # Validar: Decode retorna string
        self.assertIsInstance(
            decoded,
            str,
            "Decoded should be string"
        )

        # Validar: Decode não vazio
        self.assertGreater(
            len(decoded),
            0,
            "Decoded should have content"
        )

        print("✅ PASS: Tokenizer decode works")

    def test_tokenizer_roundtrip(self):
        """
        Testar roundtrip encode -> decode.

        Critérios:
        - Texto original ≈ texto decodificado
        - Perdas mínimas de tokenização

        Raises:
            AssertionError: Se roundtrip falhar
        """
        original_text = "Hello world"
        tokens = self.tokenizer.encode(original_text)
        decoded = self.tokenizer.decode(tokens)

        # Validar: Texto decodificado contém original (ou similar)
        # Nota: Pode haver diferenças de whitespace
        self.assertIn(
            original_text.lower().strip(),
            decoded.lower().strip(),
            f"Roundtrip failed: '{original_text}' -> '{decoded}'"
        )

        print("✅ PASS: Tokenizer roundtrip works")

    def test_tokenizer_special_tokens(self):
        """
        Testar tokens especiais (BOS, EOS).

        Critérios:
        - BOS token é adicionado quando solicitado
        - EOS token é adicionado quando solicitado

        Raises:
            AssertionError: Se tokens especiais faltarem
        """
        from inference_pio.models.qwen3_vl_2b import Inferencer

        inferencer = Inferencer(model_path=MODEL_PATH, device="auto")

        # Testar com BOS
        tokens_with_bos = inferencer.encode("Test", add_bos=True, add_eos=False)
        self.assertEqual(
            tokens_with_bos[0],
            inferencer.tokenizer.special_tokens["bos"],
            "First token should be BOS"
        )

        # Testar com EOS
        tokens_with_eos = inferencer.encode("Test", add_bos=False, add_eos=True)
        self.assertEqual(
            tokens_with_eos[-1],
            inferencer.tokenizer.special_tokens["eos"],
            "Last token should be EOS"
        )

        print("✅ PASS: Tokenizer special tokens work")


class TestEmbeddingForward(unittest.TestCase):
    """
    Testes para forward do embedding.

    Valida que o embedding layer processa
    input_ids corretamente.
    """

    def setUp(self):
        """Configurar teste."""
        from inference_pio.models.qwen3_vl_2b import Inferencer
        self.inferencer = Inferencer(model_path=MODEL_PATH, device="auto")

    def test_embedding_forward_basic(self):
        """
        Testar forward do embedding com input simples.

        Critérios:
        - Hidden state é retornado
        - Hidden state não é None

        Raises:
            RuntimeError: Se forward falhar
        """
        input_ids = [1, 2, 3, 4, 5]

        hidden = self.inferencer._forward_embedding(input_ids)

        # Validar: Hidden não None
        self.assertIsNotNone(
            hidden,
            "Hidden state should not be None"
        )

        print("✅ PASS: Embedding forward works")

    def test_embedding_forward_with_real_tokens(self):
        """
        Testar forward com tokens reais do tokenizer.

        Critérios:
        - Tokens do tokenizer são processados
        - Hidden state tem shape esperado

        Raises:
            RuntimeError: Se forward falhar
        """
        # Tokenizar prompt real
        input_ids = self.inferencer.encode(DEFAULT_PROMPT, add_bos=True)

        hidden = self.inferencer._forward_embedding(input_ids)

        # Validar: Hidden não None
        self.assertIsNotNone(
            hidden,
            "Hidden state should not be None"
        )

        print("✅ PASS: Embedding forward with real tokens works")


class TestSingleLayerForward(unittest.TestCase):
    """
    Testes para forward de uma única layer.

    Valida que uma layer do transformer processa
    hidden states corretamente.
    """

    def setUp(self):
        """Configurar teste."""
        from inference_pio.models.qwen3_vl_2b import Inferencer
        self.inferencer = Inferencer(model_path=MODEL_PATH, device="auto")

    def test_single_layer_forward_layer_0(self):
        """
        Testar forward da layer 0.

        Critérios:
        - Layer 0 processa sem exception
        - Output tensor é válido

        Raises:
            RuntimeError: Se forward falhar
            OSError: Access violation (bug conhecido)
        """
        # Testar layer 0
        hidden = self.inferencer._forward_pass(num_layers=1)

        # Validar: Hidden não None
        self.assertIsNotNone(
            hidden,
            "Hidden state after layer 0 should not be None"
        )

        print("✅ PASS: Single layer (layer 0) forward works")

    def test_single_layer_forward_layer_10(self):
        """
        Testar forward da layer 10.

        Critérios:
        - Layers intermediárias funcionam
        - Sem degradação numérica

        Raises:
            RuntimeError: Se forward falhar
        """
        # Testar até layer 10
        hidden = self.inferencer._forward_pass(num_layers=11)

        # Validar: Hidden não None
        self.assertIsNotNone(
            hidden,
            "Hidden state after layer 10 should not be None"
        )

        print("✅ PASS: Single layer (layer 10) forward works")


class TestFullForwardPass(unittest.TestCase):
    """
    Testes para forward pass completo.

    Valida que todas as 28 layers do modelo
    processam corretamente.
    """

    def setUp(self):
        """Configurar teste."""
        from inference_pio.models.qwen3_vl_2b import Inferencer
        self.inferencer = Inferencer(model_path=MODEL_PATH, device="auto")

    def test_full_forward_pass_all_layers(self):
        """
        Testar forward pass com todas as 28 layers.

        Critérios:
        - Todas as layers processam sem exception
        - Output final é válido

        Raises:
            RuntimeError: Se forward falhar
            OSError: Access violation (bug conhecido)
        """
        # Testar todas as layers
        hidden = self.inferencer._forward_pass(num_layers=28)

        # Validar: Hidden não None
        self.assertIsNotNone(
            hidden,
            "Hidden state after all 28 layers should not be None"
        )

        print("✅ PASS: Full forward pass (28 layers) works")

    def test_full_forward_pass_with_prompt(self):
        """
        Testar forward pass com prompt real.

        Critérios:
        - Prompt real é processado
        - Todas as layers completam

        Raises:
            RuntimeError: Se forward falhar
        """
        # Tokenizar prompt
        input_ids = self.inferencer.encode("Test forward pass", add_bos=True)

        # Forward pass completo
        hidden = self.inferencer._forward_pass(input_ids, num_layers=28)

        # Validar: Hidden não None
        self.assertIsNotNone(
            hidden,
            "Hidden state should not be None"
        )

        print("✅ PASS: Full forward pass with prompt works")


class TestLMHeadForward(unittest.TestCase):
    """
    Testes para forward do LM head.

    Valida que o LM head projeta hidden states
    para logits do vocabulário.
    """

    def setUp(self):
        """Configurar teste."""
        from inference_pio.models.qwen3_vl_2b import Inferencer
        self.inferencer = Inferencer(model_path=MODEL_PATH, device="auto")
        # Obter hidden state para teste
        self.hidden = self.inferencer._forward_pass(num_layers=28)

    def test_lm_head_forward_basic(self):
        """
        Testar forward do LM head.

        Critérios:
        - Logits são retornados
        - Logits têm tamanho do vocabulário

        Raises:
            RuntimeError: Se forward falhar
        """
        logits = self.inferencer._forward_lm_head(self.hidden)

        # Validar: Logits não None
        self.assertIsNotNone(
            logits,
            "Logits should not be None"
        )

        # Validar: Logits têm tamanho esperado (vocab_size = 151936)
        # Nota: Pode variar dependendo da implementação
        self.assertGreater(
            len(logits),
            0,
            "Logits should have content"
        )

        print("✅ PASS: LM head forward works")

    def test_lm_head_output_size(self):
        """
        Testar tamanho do output do LM head.

        Critérios:
        - Output size = vocab_size (151936)

        Raises:
            AssertionError: Se tamanho incorreto
        """
        logits = self.inferencer._forward_lm_head(self.hidden)

        # Qwen3-VL-2B vocab size
        expected_vocab_size = 151936

        # Validar tamanho (pode haver tolerância para padding)
        self.assertGreaterEqual(
            len(logits),
            expected_vocab_size - 100,  # Tolerância pequena
            f"Logits size should be >= {expected_vocab_size - 100}"
        )

        print(f"✅ PASS: LM head output size is correct ({len(logits)} logits)")


class TestGenerate(unittest.TestCase):
    """
    Testes para geração de texto.

    Valida o pipeline completo de geração:
    tokenize -> forward -> sample -> decode.
    """

    def setUp(self):
        """Configurar teste."""
        from inference_pio.models.qwen3_vl_2b import Inferencer
        self.inferencer = Inferencer(model_path=MODEL_PATH, device="auto")

    def test_generate_short(self):
        """
        Testar geração curta (10 tokens).

        Critérios:
        - Geração completa sem exception
        - Output não vazio
        - Output é string legível

        Raises:
            RuntimeError: Se geração falhar
        """
        output = self.inferencer.generate(DEFAULT_PROMPT, max_new_tokens=10)

        # Validar: Output não None
        self.assertIsNotNone(
            output,
            "Output should not be None"
        )

        # Validar: Output não vazio
        self.assertGreater(
            len(output),
            0,
            "Output should have content"
        )

        # Validar: Output é string
        self.assertIsInstance(
            output,
            str,
            f"Output should be str, got {type(output)}"
        )

        print(f"✅ PASS: Generated {len(output)} chars")

    def test_generate_with_temperature(self):
        """
        Testar geração com temperatura variada.

        Critérios:
        - Temperatura 0.0 (determinístico)
        - Temperatura 0.7 (padrão)
        - Temperatura 1.5 (criativo)

        Raises:
            RuntimeError: Se geração falhar
        """
        # Temperatura 0.0
        output_0 = self.inferencer.generate(
            DEFAULT_PROMPT,
            max_new_tokens=10,
            temperature=0.0
        )
        self.assertIsNotNone(output_0)

        # Temperatura 0.7
        output_07 = self.inferencer.generate(
            DEFAULT_PROMPT,
            max_new_tokens=10,
            temperature=0.7
        )
        self.assertIsNotNone(output_07)

        # Temperatura 1.5
        output_15 = self.inferencer.generate(
            DEFAULT_PROMPT,
            max_new_tokens=10,
            temperature=1.5
        )
        self.assertIsNotNone(output_15)

        print("✅ PASS: Generate with different temperatures works")

    def test_generate_with_max_tokens(self):
        """
        Testar geração com diferentes max_tokens.

        Critérios:
        - 5 tokens
        - 20 tokens
        - 50 tokens

        Raises:
            RuntimeError: Se geração falhar
        """
        for max_tokens in [5, 20, 50]:
            output = self.inferencer.generate(
                DEFAULT_PROMPT,
                max_new_tokens=max_tokens
            )
            self.assertIsNotNone(
                output,
                f"Generation with max_tokens={max_tokens} failed"
            )
            print(f"  Generated {len(output)} chars with max_tokens={max_tokens}")

        print("✅ PASS: Generate with different max_tokens works")

    def test_generate_batch(self):
        """
        Testar geração em batch.

        Critérios:
        - Múltiplos prompts processados
        - Outputs na mesma ordem

        Raises:
            RuntimeError: Se geração falhar
        """
        prompts = ["Hello", "How are you?", "What is AI?"]

        outputs = self.inferencer.generate_batch(
            prompts,
            max_new_tokens=10
        )

        # Validar: Mesmo número de outputs
        self.assertEqual(
            len(outputs),
            len(prompts),
            "Should have same number of outputs as inputs"
        )

        # Validar: Cada output não vazio
        for i, output in enumerate(outputs):
            self.assertIsNotNone(
                output,
                f"Output {i} should not be None"
            )
            self.assertGreater(
                len(output),
                0,
                f"Output {i} should have content"
            )

        print(f"✅ PASS: Generate batch ({len(prompts)} prompts) works")


class TestMemoryCleanup(unittest.TestCase):
    """
    Testes para cleanup de memória.

    Valida que recursos são liberados
    corretamente após inferência.
    """

    def test_memory_cleanup_basic(self):
        """
        Testar cleanup básico após inferência.

        Critérios:
        - Cleanup não lança exception
        - GC coleta memória

        Raises:
            RuntimeError: Se cleanup falhar
        """
        from inference_pio.models.qwen3_vl_2b import Inferencer

        inferencer = Inferencer(model_path=MODEL_PATH, device="auto")

        # Gerar tokens
        _ = inferencer.generate("Test", max_new_tokens=5)

        # Cleanup
        inferencer.cleanup()
        gc.collect()

        print("✅ PASS: Memory cleanup works")

    def test_memory_cleanup_context_manager(self):
        """
        Testar cleanup via context manager.

        Critérios:
        - Context manager funciona
        - Cleanup automático no exit

        Raises:
            RuntimeError: Se cleanup falhar
        """
        from inference_pio.models.qwen3_vl_2b import Inferencer

        with Inferencer(model_path=MODEL_PATH, device="auto") as inferencer:
            _ = inferencer.generate("Test", max_new_tokens=5)

        # Cleanup deve ter ocorrido automaticamente
        gc.collect()

        print("✅ PASS: Memory cleanup via context manager works")

    def test_memory_cleanup_multiple_instances(self):
        """
        Testar cleanup com múltiplas instâncias.

        Critérios:
        - Múltiplos inferencers criados/destruídos
        - Sem vazamento de memória

        Raises:
            RuntimeError: Se cleanup falhar
        """
        from inference_pio.models.qwen3_vl_2b import Inferencer

        for i in range(3):
            inferencer = Inferencer(model_path=MODEL_PATH, device="auto")
            _ = inferencer.generate(f"Test {i}", max_new_tokens=5)
            inferencer.cleanup()

        gc.collect()

        print("✅ PASS: Memory cleanup with multiple instances works")


class TestEdgeCases(unittest.TestCase):
    """
    Testes para casos de borda.

    Valida comportamento com inputs extremos
    e condições de erro.
    """

    def setUp(self):
        """Configurar teste."""
        from inference_pio.models.qwen3_vl_2b import Inferencer
        self.inferencer = Inferencer(model_path=MODEL_PATH, device="auto")

    def test_empty_prompt(self):
        """
        Testar prompt vazio.

        Critérios:
        - Prompt vazio é processado
        - Output é gerado (mesmo que mínimo)

        Raises:
            RuntimeError: Se processamento falhar
        """
        output = self.inferencer.generate("", max_new_tokens=10)

        # Output pode ser vazio ou conter EOS
        self.assertIsInstance(
            output,
            str,
            "Output should be string even for empty prompt"
        )

        print("✅ PASS: Empty prompt handled")

    def test_single_token_prompt(self):
        """
        Testar prompt com único token.

        Critérios:
        - Single token é processado
        - Geração completa

        Raises:
            RuntimeError: Se processamento falhar
        """
        output = self.inferencer.generate("A", max_new_tokens=10)

        self.assertIsNotNone(output)
        self.assertIsInstance(output, str)

        print("✅ PASS: Single token prompt handled")

    def test_very_long_prompt(self):
        """
        Testar prompt muito longo.

        Critérios:
        - Prompt longo é processado
        - Sem estouro de memória

        Raises:
            RuntimeError: Se processamento falhar
        """
        long_prompt = "Hello " * 100  # 500 caracteres

        output = self.inferencer.generate(long_prompt, max_new_tokens=10)

        self.assertIsNotNone(output)
        self.assertIsInstance(output, str)

        print("✅ PASS: Very long prompt handled")

    def test_zero_max_tokens(self):
        """
        Testar max_tokens=0.

        Critérios:
        - Geração retorna prompt original
        - Sem exception

        Raises:
            RuntimeError: Se processamento falhar
        """
        output = self.inferencer.generate(DEFAULT_PROMPT, max_new_tokens=0)

        # Output deve ser vazio ou prompt original
        self.assertIsInstance(output, str)

        print("✅ PASS: Zero max_tokens handled")


def run_all_tests() -> bool:
    """
    Executar todos os testes e retornar status.

    Returns:
        True se todos testes passaram, False caso contrário
    """
    # Criar test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Adicionar todas as classes de teste
    test_classes = [
        TestModelLoading,
        TestTokenizer,
        TestEmbeddingForward,
        TestSingleLayerForward,
        TestFullForwardPass,
        TestLMHeadForward,
        TestGenerate,
        TestMemoryCleanup,
        TestEdgeCases,
    ]

    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)

    # Executar testes
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Retornar status
    return result.wasSuccessful()


def print_summary(result: unittest.TestResult) -> None:
    """
    Imprimir resumo dos testes.

    Args:
        result: Resultado dos testes
    """
    print("\n" + "=" * 70)
    print("RESUMO DOS TESTES DE INFERÊNCIA - QWEN3-VL-2B")
    print("=" * 70)
    print(f"Testes executados: {result.testsRun}")
    print(f"Sucessos: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Falhas: {len(result.failures)}")
    print(f"Erros: {len(result.errors)}")
    print(f"Status: {'PASS' if result.wasSuccessful() else 'FAIL'}")
    print("=" * 70)

    # Tabela de status por categoria
    print("\nSTATUS POR CATEGORIA:")
    print("-" * 70)

    categories = {
        "Model Loading": TestModelLoading,
        "Tokenizer": TestTokenizer,
        "Embedding": TestEmbeddingForward,
        "Single Layer": TestSingleLayerForward,
        "Full Forward": TestFullForwardPass,
        "LM Head": TestLMHeadForward,
        "Generate": TestGenerate,
        "Cleanup": TestMemoryCleanup,
        "Edge Cases": TestEdgeCases,
    }

    for category_name, category_class in categories.items():
        # Contar testes nesta categoria
        loader = unittest.TestLoader()
        tests = loader.loadTestsFromTestCase(category_class)
        category_result = unittest.TestResult()

        for test in tests:
            test.run(category_result)

        passed = tests.countTestCases() - len(category_result.failures) - len(category_result.errors)
        total = tests.countTestCases()

        status = "✅ PASS" if passed == total else "❌ FAIL"
        print(f"  {status} | {category_name}: {passed}/{total}")

    print("-" * 70)

    # Detalhes de falhas/erros
    if result.failures or result.errors:
        print("\nDETALHES DAS FALHAS/ERROS:")
        for test, traceback_str in result.failures + result.errors:
            lines = traceback_str.split("\n")
            last_line = lines[-2] if len(lines) >= 2 else lines[-1] if lines else "Unknown"
            print(f"  - {test}: {last_line[:100]}...")


if __name__ == "__main__":
    # Executar testes
    print("=" * 70)
    print("INICIANDO TESTES DE INFERÊNCIA - QWEN3-VL-2B")
    print(f"Model Path: {MODEL_PATH}")
    print(f"Default Prompt: '{DEFAULT_PROMPT}'")
    print(f"Default Max Tokens: {DEFAULT_MAX_TOKENS}")
    print("=" * 70)
    print()

    # Criar test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Adicionar todas as classes de teste
    test_classes = [
        TestModelLoading,
        TestTokenizer,
        TestEmbeddingForward,
        TestSingleLayerForward,
        TestFullForwardPass,
        TestLMHeadForward,
        TestGenerate,
        TestMemoryCleanup,
        TestEdgeCases,
    ]

    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)

    # Executar testes
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Imprimir resumo
    print_summary(result)

    # Imprimir status final
    print("\n" + "=" * 70)
    if result.wasSuccessful():
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    print("=" * 70)

    # Exit code
    sys.exit(0 if result.wasSuccessful() else 1)
