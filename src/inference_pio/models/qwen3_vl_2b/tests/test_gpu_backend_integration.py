#!/usr/bin/env python3
"""
Testes unitários para integração GPUBackend no Inferencer.

Valida:
- GPUBackend existe no Inferencer
- Método _forward_pass_gpu existe
- GPUBackend tem métodos forward_embedding, forward_layer, forward_lm_head
- Integração básica entre Inferencer e GPUBackend
"""

import unittest
import sys
import os

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))


class TestGPUBackendIntegration(unittest.TestCase):
    """Testar integração GPUBackend no Inferencer."""

    def test_gpu_backend_exists_in_inferencer(self):
        """Testar se Inferencer tem atributo gpu_backend."""
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer
        
        # Criar instância sem inicializar (usando __new__)
        inf = Inferencer.__new__(Inferencer)
        
        # Verificar se gpu_backend existe como atributo da classe
        # Nota: gpu_backend é inicializado no __init__, então verificamos se a classe tem o atributo
        self.assertTrue(hasattr(Inferencer, '__init__'), "Inferencer deve ter método __init__")
        
        # Verificar no código fonte se gpu_backend é definido
        import inspect
        source = inspect.getsource(Inferencer.__init__)
        self.assertIn('gpu_backend', source, "Inferencer.__init__ deve inicializar gpu_backend")
        
        print("✓ Inferencer tem gpu_backend")

    def test_forward_pass_gpu_exists(self):
        """Testar se Inferencer tem método _forward_pass_gpu."""
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer
        
        self.assertTrue(hasattr(Inferencer, '_forward_pass_gpu'),
                       "Inferencer deve ter método _forward_pass_gpu")
        
        # Verificar se é um método chamável
        self.assertTrue(callable(getattr(Inferencer, '_forward_pass_gpu')),
                       "_forward_pass_gpu deve ser chamável")
        
        print("✓ Inferencer._forward_pass_gpu existe")

    def test_forward_pass_checks_gpu_backend(self):
        """Testar se _forward_pass verifica gpu_backend."""
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer
        
        import inspect
        source = inspect.getsource(Inferencer._forward_pass)
        
        # Verificar se há verificação de gpu_backend
        self.assertIn('gpu_backend', source, "_forward_pass deve verificar gpu_backend")
        self.assertIn('is_configured', source, "_forward_pass deve verificar is_configured")
        self.assertIn('_forward_pass_gpu', source, "_forward_pass deve chamar _forward_pass_gpu")
        
        print("✓ _forward_pass verifica gpu_backend e chama _forward_pass_gpu")

    def test_gpu_backend_has_forward_methods(self):
        """Testar se GPUBackend tem métodos forward necessários."""
        from inference_pio.models.qwen3_vl_2b.utils.gpu_backend import GPUBackend
        
        # Verificar existência dos métodos
        self.assertTrue(hasattr(GPUBackend, 'forward_embedding'),
                       "GPUBackend deve ter método forward_embedding")
        self.assertTrue(hasattr(GPUBackend, 'forward_layer'),
                       "GPUBackend deve ter método forward_layer")
        self.assertTrue(hasattr(GPUBackend, 'forward_lm_head'),
                       "GPUBackend deve ter método forward_lm_head")
        
        # Verificar se são chamáveis
        self.assertTrue(callable(getattr(GPUBackend, 'forward_embedding')),
                       "forward_embedding deve ser chamável")
        self.assertTrue(callable(getattr(GPUBackend, 'forward_layer')),
                       "forward_layer deve ser chamável")
        self.assertTrue(callable(getattr(GPUBackend, 'forward_lm_head')),
                       "forward_lm_head deve ser chamável")
        
        print("✓ GPUBackend tem todos os métodos forward:")
        print("  - forward_embedding")
        print("  - forward_layer")
        print("  - forward_lm_head")

    def test_gpu_backend_is_configured_attribute(self):
        """Testar se GPUBackend tem atributo is_configured."""
        from inference_pio.models.qwen3_vl_2b.utils.gpu_backend import GPUBackend
        
        # Criar instância
        backend = GPUBackend()
        
        # Verificar se is_configured existe
        self.assertTrue(hasattr(backend, 'is_configured'),
                       "GPUBackend deve ter atributo is_configured")
        
        # Verificar valor inicial (deve ser False antes de setup)
        self.assertFalse(backend.is_configured,
                        "is_configured deve ser False antes de setup")
        
        print("✓ GPUBackend tem atributo is_configured")

    def test_gpu_backend_setup_method(self):
        """Testar se GPUBackend tem método setup."""
        from inference_pio.models.qwen3_vl_2b.utils.gpu_backend import GPUBackend
        
        backend = GPUBackend()
        
        self.assertTrue(hasattr(backend, 'setup'),
                       "GPUBackend deve ter método setup")
        self.assertTrue(callable(getattr(backend, 'setup')),
                       "setup deve ser chamável")
        
        print("✓ GPUBackend tem método setup")


class TestGPUBackendIntegrationManual(unittest.TestCase):
    """Testes manuais que requerem GPU configurada."""

    @unittest.skip("Requer GPU configurada - teste manual apenas")
    def test_gpu_backend_setup_with_gpu(self):
        """Testar setup do GPUBackend com GPU real."""
        from inference_pio.models.qwen3_vl_2b.utils.gpu_backend import GPUBackend
        
        backend = GPUBackend()
        
        # Tentar setup com 11 camadas GPU
        result = backend.setup(gpu_layers=11)
        
        # Se GPU disponível, deve retornar True
        if backend.is_available():
            self.assertTrue(result, "setup deve retornar True com GPU disponível")
            self.assertTrue(backend.is_configured, "is_configured deve ser True após setup")
        else:
            self.assertFalse(result, "setup deve retornar False sem GPU")
        
        print(f"✓ GPUBackend setup: {result}, is_configured: {backend.is_configured}")

    @unittest.skip("Requer modelo carregado - teste manual apenas")
    def test_forward_pass_gpu_execution(self):
        """Testar execução real do _forward_pass_gpu."""
        # Este teste requer:
        # 1. GPU CUDA disponível
        # 2. DLLs compiladas (libpipeline_heterogeneous.dll, etc.)
        # 3. Modelo carregado
        # 4. GPUBackend configurado
        
        print("⚠ Teste requer GPU configurada e modelo carregado")


def run_tests():
    """Executar todos os testes."""
    print("=" * 70)
    print("Testes Unitários: Integração GPUBackend no Inferencer")
    print("=" * 70)
    print()

    # Criar suite de testes
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Adicionar testes
    suite.addTests(loader.loadTestsFromTestCase(TestGPUBackendIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestGPUBackendIntegrationManual))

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
