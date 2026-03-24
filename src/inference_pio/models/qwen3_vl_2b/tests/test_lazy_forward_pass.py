#!/usr/bin/env python3
"""
Testes unitários para LazyModelLoader forward pass.

Valida:
- Importação do LazyQwen3VL2BModel
- Métodos do LazyModelLoader (forward_embedding, forward_layer, forward_lm_head)
- Integração com Inferencer._forward_pass
"""

import unittest
import sys
import os

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))


class TestLazyForwardPass(unittest.TestCase):
    """Testar forward pass com LazyModelLoader."""

    def test_lazy_loading_import(self):
        """Testar se LazyQwen3VL2BModel pode ser importado."""
        from inference_pio.models.qwen3_vl_2b.model_lazy import LazyQwen3VL2BModel
        self.assertIsNotNone(LazyQwen3VL2BModel)
        print("✓ LazyQwen3VL2BModel importado com sucesso")

    def test_lazy_model_loader_import(self):
        """Testar se LazyModelLoader pode ser importado."""
        from inference_pio.models.qwen3_vl_2b.model_lazy import LazyModelLoader
        self.assertIsNotNone(LazyModelLoader)
        print("✓ LazyModelLoader importado com sucesso")

    def test_lazy_model_loader_methods(self):
        """Testar se métodos do LazyModelLoader existem."""
        from inference_pio.models.qwen3_vl_2b.model_lazy import LazyModelLoader
        
        # Verificar existência dos métodos
        self.assertTrue(hasattr(LazyModelLoader, 'forward_embedding'),
                       "LazyModelLoader deve ter método forward_embedding")
        self.assertTrue(hasattr(LazyModelLoader, 'forward_layer'),
                       "LazyModelLoader deve ter método forward_layer")
        self.assertTrue(hasattr(LazyModelLoader, 'forward_lm_head'),
                       "LazyModelLoader deve ter método forward_lm_head")
        
        print("✓ Todos os métodos do LazyModelLoader existem:")
        print("  - forward_embedding")
        print("  - forward_layer")
        print("  - forward_lm_head")

    def test_ctensor_structure(self):
        """Testar se estrutura CTensor está definida corretamente."""
        from inference_pio.models.qwen3_vl_2b.model_lazy import CTensor
        
        # Verificar campos da estrutura
        expected_fields = ['data', 'shape', 'ndim', 'size', 'device_id', 'owns_data']
        field_names = [field[0] for field in CTensor._fields_]
        
        for field in expected_fields:
            self.assertIn(field, field_names, f"CTensor deve ter campo '{field}'")
        
        print(f"✓ CTensor tem {len(CTensor._fields_)} campos: {field_names}")

    def test_inferencer_has_forward_pass(self):
        """Testar se Inferencer tem método _forward_pass."""
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer
        
        self.assertTrue(hasattr(Inferencer, '_forward_pass'),
                       "Inferencer deve ter método _forward_pass")
        print("✓ Inferencer._forward_pass existe")

    def test_lazy_model_isinstance_check(self):
        """Testar se detecção de tipo LazyQwen3VL2BModel funciona."""
        from inference_pio.models.qwen3_vl_2b.model_lazy import LazyQwen3VL2BModel
        
        # Criar mock de modelo lazy (sem carregar pesos reais)
        class MockLazyModel:
            pass
        
        # Testar isinstance com classe real
        self.assertFalse(isinstance(MockLazyModel(), LazyQwen3VL2BModel))
        print("✓ isinstance check funciona corretamente")


class TestLazyForwardPassIntegration(unittest.TestCase):
    """Testes de integração para forward pass lazy."""

    @unittest.skip("Requer modelo real carregado - teste manual apenas")
    def test_forward_pass_lazy_uses_loader(self):
        """Testar se _forward_pass_lazy usa LazyModelLoader."""
        # Este teste requer um modelo real carregado
        # Execute manualmente com: python -m unittest test_lazy_forward_pass.py -v
        
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer
        from inference_pio.models.qwen3_vl_2b.model_lazy import LazyQwen3VL2BModel
        
        # Nota: Este teste é apenas para documentação
        # O teste real requer:
        # 1. Modelo Qwen3-VL-2B carregado
        # 2. DLLs compiladas (lazy_model_loader.dll, tensor_ops.dll)
        # 3. > 2GB RAM disponível
        
        print("⚠ Teste de integração requer modelo real - pule com -v para ver detalhes")


def run_tests():
    """Executar todos os testes."""
    print("=" * 70)
    print("Testes Unitários: LazyModelLoader Forward Pass")
    print("=" * 70)
    print()
    
    # Criar suite de testes
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Adicionar testes
    suite.addTests(loader.loadTestsFromTestCase(TestLazyForwardPass))
    suite.addTests(loader.loadTestsFromTestCase(TestLazyForwardPassIntegration))
    
    # Executar com verbosity
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print()
    print("=" * 70)
    print(f"RESULTADO: {result.testsRun} testes, "
          f"{len(result.failures)} falhas, "
          f"{len(result.errors)} erros, "
          f"{len(result.skipped)} skipados")
    print("=" * 70)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
