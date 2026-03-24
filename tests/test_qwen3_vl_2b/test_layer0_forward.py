#!/usr/bin/env python3
"""
TDD Test - Layer 0 Forward sem Access Violation

Teste para prevenir regressão de access violation na Layer 0 durante forward pass.

Critérios de Aceite:
- Sem exception durante forward pass
- Output tensor válido (não None)
- Shape correto [batch, seq_len, vocab_size]

Histórico:
- Bug original: Access violation ao executar forward pass na Layer 0
- Causa: Ponteiro inválido ou memória não inicializada em lazy_model_loader_forward_layer
- Localização: inferencer.py::_forward_pass_cpu(), linha 1211
- Prevenção: Este teste valida que o forward completa sem erros

Status: FAIL EXPECTADO (bug ainda não corrigido)
"""

import sys
import unittest
from pathlib import Path

# Adicionar src ao path para imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))


class TestLayer0Forward(unittest.TestCase):
    """
    Testes TDD para Layer 0 Forward sem Access Violation.
    
    Estes testes validam que o forward pass da Layer 0 completa
    sem causar access violation ou outras exceptions.
    
    Note: Estes testes são esperados para FALHAR até que o bug seja corrigido.
    """

    def setUp(self):
        """Configurar teste."""
        self.model_path = r"H:\Qwen3-VL-2B-Instruct"
        self.prompt = "Test"
        self.max_new_tokens = 10

    def test_layer0_forward_no_access_violation(self):
        """
        Testar que forward da Layer 0 não causa access violation.
        
        Critérios:
        - Sem exception
        - Output tensor válido
        - Shape correto
        
        Bug Conhecido:
        - OSError: exception: access violation reading 0x00000000XXXXXXXX
        - Ocorre em: lazy_model_loader_forward_layer()
        - Camada: Layer 0 (primeira camada do transformer)
        - Arquivo: inferencer.py::_forward_pass_cpu(), linha 1211
        
        Raises:
            AssertionError: Se output for None ou vazio
            RuntimeError: Se forward pass falhar
            OSError: Access violation na leitura de memória
        """
        from inference_pio.models.qwen3_vl_2b import Inferencer
        
        # Setup: Criar inferencer
        inferencer = Inferencer(
            model_path=self.model_path,
            device="auto"
        )
        
        # Executar forward
        output = None
        exception_raised = None
        exception_type = None
        exception_msg = None
        
        try:
            output = inferencer.generate(
                self.prompt,
                max_new_tokens=self.max_new_tokens
            )
        except OSError as e:
            # Capturar access violation especificamente
            exception_raised = e
            exception_type = type(e).__name__
            exception_msg = str(e)
        except Exception as e:  # pylint: disable=broad-exception-caught
            exception_raised = e
            exception_type = type(e).__name__
            exception_msg = str(e)
        
        # Validar: Sem exception
        self.assertIsNone(
            exception_raised,
            f"Forward pass levantou {exception_type}: {exception_msg}"
        )
        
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
        
        # Log de sucesso
        print(f"✅ PASS: Generated {len(output)} chars")

    def test_layer0_forward_output_type(self):
        """
        Testar que output do forward é string válida.
        
        Critérios:
        - Output é instância de str
        - Output é decodificável
        
        Raises:
            AssertionError: Se output não for string
            OSError: Access violation (bug conhecido)
        """
        from inference_pio.models.qwen3_vl_2b import Inferencer
        
        # Setup
        inferencer = Inferencer(
            model_path=self.model_path,
            device="auto"
        )
        
        # Executar
        output = inferencer.generate(
            self.prompt,
            max_new_tokens=self.max_new_tokens
        )
        
        # Validar tipo
        self.assertIsInstance(
            output,
            str,
            f"Output should be str, got {type(output)}"
        )

    def test_layer0_forward_deterministic(self):
        """
        Testar que forward é determinístico com mesma seed.
        
        Critérios:
        - Mesmos inputs produzem mesmos outputs
        - Temperatura 0.0 para determinismo
        
        Raises:
            AssertionError: Se outputs diferirem
            OSError: Access violation (bug conhecido)
        """
        from inference_pio.models.qwen3_vl_2b import Inferencer
        
        # Setup
        inferencer = Inferencer(
            model_path=self.model_path,
            device="auto"
        )
        
        # Executar duas vezes com temperatura 0
        output1 = inferencer.generate(
            self.prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=0.0
        )
        
        output2 = inferencer.generate(
            self.prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=0.0
        )
        
        # Validar determinismo
        self.assertEqual(
            output1,
            output2,
            "Forward should be deterministic with temperature=0.0"
        )


def run_tests():
    """Executar testes e retornar status."""
    # Criar test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestLayer0Forward)
    
    # Executar testes
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Retornar status
    passed = result.wasSuccessful()
    
    # Imprimir resumo
    print("\n" + "=" * 70)
    print("RESUMO DO TESTE TDD - LAYER 0 FORWARD")
    print("=" * 70)
    print(f"Testes executados: {result.testsRun}")
    print(f"Falhas: {len(result.failures)}")
    print(f"Erros: {len(result.errors)}")
    print(f"Status: {'PASS' if passed else 'FAIL (bug conhecido - access violation)'}")
    print("=" * 70)
    
    if result.errors or result.failures:
        print("\nDetalhes dos erros:")
        for test, traceback_str in result.errors + result.failures:
            lines = traceback_str.split('\n')
            last_line = lines[-2] if len(lines) >= 2 else lines[-1] if lines else 'Unknown'
            print(f"  - {test}: {last_line[:100]}...")
    
    return passed


if __name__ == "__main__":
    # Executar testes
    passed = run_tests()
    
    # Exit code baseado em resultado
    # Nota: Exit code 1 é esperado até o bug ser corrigido
    sys.exit(0 if passed else 1)
