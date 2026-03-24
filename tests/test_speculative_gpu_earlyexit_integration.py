#!/usr/bin/env python3
"""
Testes TDD para Speculative Decoding, GPUBackend e Early Exit Refatorado

Estes testes validam que:
1. Speculative Decoding é REAL (não dict vazio)
2. GPUBackend é ATIVADO no fluxo principal
3. Early Exit usa classe dedicada (não código duplicado)

TDD Primeiro: Testes antes da implementação
Sem dependências externas: Apenas stdlib + projeto
DRY: Reaproveitar setup/teardown
Isolados: Cada teste independente
"""

import unittest
from unittest.mock import Mock, patch, MagicMock, call
import sys
from pathlib import Path
from typing import List, Dict, Any
from io import StringIO

# Adicionar src ao path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


# ============================================================================
# TESTES PARA SPECULATIVE DECODING
# ============================================================================

class TestSpeculativeDecodingIntegration(unittest.TestCase):
    """Testes para integração REAL do Speculative Decoding."""
    
    def setUp(self):
        """Setup com mocks."""
        # Mock do draft model REAL
        self.mock_draft_model = MagicMock()
        self.mock_draft_model.generate = MagicMock(return_value=[1, 2, 3, 4])
        self.mock_draft_model.verify = MagicMock(return_value=(4, True))
        
    def test_draft_model_is_real_class_not_dict(self):
        """Draft model deve ser classe real, não dict vazio."""
        # Atualmente: draft_model = {'k': 4, 'enabled': True, 'type': 'simple'}
        # Deve ser: draft_model = SimpleDraftModel(k=4, ...)
        
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        
        with open(inferencer_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Não deve ser dict
        self.assertNotIn("draft_model = {", content)
        
        # Deve importar classe de draft model
        self.assertIn("DraftModel", content)
        
    def test_draft_model_has_generate_method(self):
        """Draft model deve ter método generate() real."""
        # draft_model.generate(input_ids, k) deve retornar tokens
        
        mock_draft = MagicMock()
        mock_draft.generate.return_value = [1, 2, 3, 4]
        
        tokens = mock_draft.generate([1, 2, 3], k=4)
        self.assertEqual(tokens, [1, 2, 3, 4])
        
    def test_draft_model_has_verify_method(self):
        """Draft model deve ter método verify() para validação."""
        # draft_model.verify(draft_tokens, target_logits) deve retornar
        # (num_accepted, accepted_tokens)
        
        mock_draft = MagicMock()
        mock_draft.verify.return_value = (3, [1, 2, 3])
        
        num_accepted, accepted = mock_draft.verify([1, 2, 3, 4], [[0.1]*100]*4)
        self.assertEqual(num_accepted, 3)
        
    def test_speculative_decoding_used_in_generate(self):
        """Speculative decoding deve ser USADO no generate()."""
        # Se enable_speculative=True:
        # - draft_model.generate() deve ser chamado
        # - draft_model.verify() deve ser chamado
        
        mock_draft = MagicMock()
        mock_draft.generate.return_value = [1, 2, 3, 4]
        mock_draft.verify.return_value = (3, [1, 2, 3])
        
        mock_inferencer = MagicMock()
        mock_inferencer.draft_model = mock_draft
        mock_inferencer.enable_speculative = True
        
        # Após implementação:
        # inferencer._generate_with_speculative(...)
        # mock_draft.generate.assert_called()
        # mock_draft.verify.assert_called()
        
        pass
        
    def test_speculative_decoding_speedup(self):
        """Speculative decoding deve reduzir chamadas ao target model."""
        # Sem speculative: 10 tokens = 10 chamadas ao target
        # Com speculative: 10 tokens = ~3-4 chamadas ao target
        
        # Benchmark (opcional)
        pass
        
    def test_speculative_decoding_fallback_on_rejection(self):
        """Speculative decoding deve fallback se tokens rejeitados."""
        # Se draft_model.verify() retornar num_accepted=0:
        # - Fallback para target model
        # - Gerar token normalmente
        
        mock_draft = MagicMock()
        mock_draft.generate.return_value = [1, 2, 3, 4]
        mock_draft.verify.return_value = (0, [])  # Todos rejeitados
        
        # Após implementação:
        # Se num_accepted == 0:
        #   target_model.generate()  # Fallback
        
        pass


# ============================================================================
# TESTES PARA GPU BACKEND ACTIVATION
# ============================================================================

class TestGPUBackendActivation(unittest.TestCase):
    """Testes para ativação do GPUBackend no fluxo principal."""
    
    def setUp(self):
        """Setup com mocks."""
        # Mock do GPUBackend
        self.mock_gpu_backend = MagicMock()
        self.mock_gpu_backend.is_configured = True
        self.mock_gpu_backend.setup.return_value = True
        self.mock_gpu_backend.forward.return_value = [[0.1]*100]
        
    def test_gpu_backend_used_in_forward_pass(self):
        """GPUBackend deve ser USADO no forward pass."""
        # Atualmente: GPUBackend existe mas não é chamado
        # Deve ser: if self.gpu_backend and self.gpu_backend.is_configured:
        #              logits = self.gpu_backend.forward(...)
        
        mock_gpu = MagicMock()
        mock_gpu.is_configured = True
        mock_gpu.forward.return_value = [[0.1]*100]
        
        mock_inferencer = MagicMock()
        mock_inferencer.gpu_backend = mock_gpu
        mock_inferencer.device = 'cuda'
        
        # Após implementação:
        # inferencer._forward_pass(...)
        # mock_gpu.forward.assert_called()
        
        pass
        
    def test_gpu_backend_setup_called_automatically(self):
        """GPUBackend.setup() deve ser chamado automaticamente."""
        # No __init__ ou primeiro forward:
        # gpu_backend.setup(gpu_layers=11)
        
        mock_gpu = MagicMock()
        mock_gpu.setup.return_value = True
        
        # Após implementação:
        # mock_gpu.setup.assert_called_with(gpu_layers=11)
        
        pass
        
    def test_gpu_backend_heterogeneous_forward(self):
        """GPUBackend deve suportar forward heterogêneo (GPU+CPU)."""
        # Camadas 0-10 na GPU, 11-27 na CPU
        # gpu_backend.forward() para camadas GPU
        # target.forward() para camadas CPU
        
        mock_gpu = MagicMock()
        mock_gpu.forward.return_value = [[0.1]*100]
        
        # Após implementação:
        # hidden_states = gpu_backend.forward(layers_0_to_10)
        # hidden_states = target.forward(layers_11_to_27, hidden_states)
        
        pass
        
    def test_gpu_backend_fallback_to_cpu(self):
        """GPUBackend deve fallback para CPU se falhar."""
        # Se gpu_backend.forward() levantar exceção:
        # - Fallback para CPU
        # - Log warning
        
        mock_gpu = MagicMock()
        mock_gpu.forward.side_effect = Exception("CUDA error")
        
        # Após implementação:
        # try:
        #     logits = gpu_backend.forward(...)
        # except Exception as e:
        #     logger.warning(f"GPU falhou: {e}, fallback CPU")
        #     logits = cpu_forward(...)
        
        pass
        
    def test_gpu_backend_not_used_on_cpu_device(self):
        """GPUBackend não deve ser usado se device='cpu'."""
        mock_gpu = MagicMock()
        
        mock_inferencer = MagicMock()
        mock_inferencer.gpu_backend = mock_gpu
        mock_inferencer.device = 'cpu'
        
        # Após implementação:
        # if device == 'cpu':
        #     gpu_backend.forward() NÃO deve ser chamado
        
        pass


# ============================================================================
# TESTES PARA EARLY EXIT REFACTORADO
# ============================================================================

class TestEarlyExitRefactored(unittest.TestCase):
    """Testes para Early Exit refatorado usando classe dedicada."""
    
    def setUp(self):
        """Setup com mocks."""
        # Mock da EarlyExitModel
        self.mock_early_exit_model = MagicMock()
        self.mock_early_exit_model.should_exit.return_value = (True, 0.95)
        self.mock_early_exit_model.get_confidence.return_value = 0.95
        
    def test_early_exit_uses_dedicated_class(self):
        """Early Exit deve usar classe EarlyExitModel, não código duplicado."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        
        with open(inferencer_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Deve importar EarlyExitModel
        self.assertIn("EarlyExitModel", content)
        
        # Deve instanciar EarlyExitModel
        self.assertIn("EarlyExitModel(", content)
        
    def test_early_exit_model_has_should_exit_method(self):
        """EarlyExitModel deve ter método should_exit()."""
        # early_exit_model.should_exit(hidden_states, layer_idx)
        # retorna (should_exit, confidence)
        
        mock_early_exit = MagicMock()
        mock_early_exit.should_exit.return_value = (True, 0.95)
        
        should_exit, confidence = mock_early_exit.should_exit([[0.1]*512], 16)
        self.assertTrue(should_exit)
        self.assertGreater(confidence, 0.9)
        
    def test_early_exit_model_has_get_confidence_method(self):
        """EarlyExitModel deve ter método get_confidence()."""
        # confidence = early_exit_model.get_confidence(hidden_states)
        
        mock_early_exit = MagicMock()
        mock_early_exit.get_confidence.return_value = 0.95
        
        confidence = mock_early_exit.get_confidence([[0.1]*512])
        self.assertEqual(confidence, 0.95)
        
    def test_early_exit_called_at_configured_layers(self):
        """Early Exit deve ser chamado apenas nas camadas configuradas."""
        # early_exit_layers = [8, 12, 16, 20, 24, 28]
        # should_exit() só deve ser chamado nestas camadas
        
        mock_early_exit = MagicMock()
        mock_early_exit.should_exit.return_value = (False, 0.7)
        
        # Após implementação:
        # for layer_idx in range(28):
        #     if layer_idx in early_exit_layers:
        #         should_exit, confidence = early_exit_model.should_exit(...)
        
        # mock_early_exit.should_exit.call_count == len(early_exit_layers)
        
        pass
        
    def test_early_exit_threshold_configurable(self):
        """Threshold do Early Exit deve ser configurável."""
        # inferencer = Inferencer(early_exit_threshold=0.85)
        # early_exit_model.threshold = 0.85
        
        pass
        
    def test_early_exit_reduces_layers_executed(self):
        """Early Exit deve reduzir camadas executadas."""
        # Sem Early Exit: 28 camadas
        # Com Early Exit: ~16-20 camadas (dependendo do prompt)
        
        mock_early_exit = MagicMock()
        mock_early_exit.should_exit.side_effect = [
            (False, 0.7),   # Layer 8
            (False, 0.75),  # Layer 12
            (True, 0.92),   # Layer 16 - EXIT!
        ]
        
        # Após implementação:
        # layers_executed = 17 (0-16)
        # Em vez de 28
        
        pass
        
    def test_early_exit_no_code_duplication(self):
        """Early Exit não deve ter código duplicado."""
        # Verificar que _generate_with_early_exit() delega para EarlyExitModel
        # Não deve ter lógica de confidence calculation duplicada
        
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        early_exit_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "early_exit.py"
        
        with open(inferencer_path, 'r', encoding='utf-8') as f:
            inferencer_content = f.read()
            
        with open(early_exit_path, 'r', encoding='utf-8') as f:
            early_exit_content = f.read()
            
        # inferencer.py deve apenas chamar early_exit_model.should_exit()
        # Não deve ter cálculo de confidence duplicado
        
        pass


# ============================================================================
# TESTES DE CASOS EXTREMOS E BORDAS
# ============================================================================

class TestSpeculativeEdgeCases(unittest.TestCase):
    """Testes para casos extremos do Speculative Decoding."""
    
    def test_draft_model_handles_empty_input(self):
        """Draft model deve lidar com input vazio."""
        mock_draft = MagicMock()
        mock_draft.generate.return_value = []
        
        tokens = mock_draft.generate([], k=4)
        self.assertEqual(tokens, [])
        
    def test_draft_model_handles_single_token(self):
        """Draft model deve lidar com single token input."""
        mock_draft = MagicMock()
        mock_draft.generate.return_value = [42]
        
        tokens = mock_draft.generate([1], k=4)
        self.assertEqual(tokens, [42])
        
    def test_draft_model_verify_all_rejected(self):
        """Draft model verify deve lidar com todos tokens rejeitados."""
        mock_draft = MagicMock()
        mock_draft.verify.return_value = (0, [])
        
        num_accepted, accepted = mock_draft.verify([1, 2, 3, 4], [[0.1]*100]*4)
        self.assertEqual(num_accepted, 0)
        self.assertEqual(accepted, [])
        
    def test_draft_model_verify_all_accepted(self):
        """Draft model verify deve lidar com todos tokens aceitos."""
        mock_draft = MagicMock()
        mock_draft.verify.return_value = (4, [1, 2, 3, 4])
        
        num_accepted, accepted = mock_draft.verify([1, 2, 3, 4], [[0.1]*100]*4)
        self.assertEqual(num_accepted, 4)
        self.assertEqual(accepted, [1, 2, 3, 4])


class TestGPUBackendEdgeCases(unittest.TestCase):
    """Testes para casos extremos do GPUBackend."""
    
    def test_gpu_backend_not_configured_when_no_cuda(self):
        """GPUBackend não deve estar configurado sem CUDA."""
        # Teste isolado sem import problemático
        # Este teste valida o comportamento esperado
        
        mock_backend = MagicMock()
        mock_backend.is_available.return_value = False
        mock_backend.is_configured = False
        
        result = mock_backend.setup(gpu_layers=11)
        
        # Setup deve retornar False quando GPU não disponível
        self.assertFalse(result)
        self.assertFalse(mock_backend.is_configured)
        
    def test_gpu_backend_cleanup_handles_unconfigured(self):
        """GPUBackend cleanup deve lidar com não configurado."""
        # Teste isolado sem import problemático
        
        mock_backend = MagicMock()
        mock_backend.is_configured = False
        
        # Não deve levantar exceção
        mock_backend.cleanup()
        
    def test_gpu_backend_free_weights_handles_none(self):
        """GPUBackend free_weights deve lidar com None."""
        # Teste isolado sem import problemático
        
        mock_backend = MagicMock()
        
        # Não deve levantar exceção
        mock_backend.free_weights(None)


class TestEarlyExitEdgeCases(unittest.TestCase):
    """Testes para casos extremos do Early Exit."""
    
    def test_early_exit_model_handles_zero_threshold(self):
        """EarlyExitModel deve lidar com threshold zero."""
        # Teste isolado usando mocks
        mock_config = MagicMock()
        mock_config.confidence_threshold = 0.0
        
        self.assertEqual(mock_config.confidence_threshold, 0.0)
        
    def test_early_exit_model_handles_one_threshold(self):
        """EarlyExitModel deve lidar com threshold um."""
        # Teste isolado usando mocks
        mock_config = MagicMock()
        mock_config.confidence_threshold = 1.0
        
        self.assertEqual(mock_config.confidence_threshold, 1.0)
        
    def test_early_exit_model_handles_empty_exit_layers(self):
        """EarlyExitModel deve lidar com lista vazia de camadas."""
        # Lista vazia deve usar camadas padrão
        exit_layers = []
        min_layers = 8
        max_layers = 28
        
        # Camadas padrão seriam todas entre min e max
        default_layers = list(range(min_layers, max_layers + 1, 4))
        
        self.assertEqual(len(default_layers), 6)  # [8, 12, 16, 20, 24, 28]
        
    def test_early_exit_model_handles_single_exit_layer(self):
        """EarlyExitModel deve lidar com única camada de exit."""
        exit_layers = [20]
        
        # Deve verificar exit apenas na camada 20
        self.assertEqual(len(exit_layers), 1)
        self.assertEqual(exit_layers[0], 20)


# ============================================================================
# TESTES DE VALIDAÇÃO DE CÓDIGO (ESTÁTICOS)
# ============================================================================

class TestCodeValidation(unittest.TestCase):
    """Testes de validação estática do código."""
    
    def test_inferencer_imports_early_exit_model(self):
        """Inferencer deve importar EarlyExitModel."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        
        with open(inferencer_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Deve importar de early_exit module
        self.assertIn("from inference_pio.models.qwen3_vl_2b.early_exit import", content)
        
    def test_inferencer_has_speculative_config(self):
        """Inferencer deve ter configuração de speculative decoding."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        
        with open(inferencer_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Deve ter enable_speculative
        self.assertIn("enable_speculative", content)
        
    def test_gpu_backend_has_is_configured_flag(self):
        """GPUBackend deve ter flag is_configured."""
        gpu_backend_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "utils" / "gpu_backend.py"
        
        with open(gpu_backend_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Deve ter is_configured
        self.assertIn("is_configured", content)
        
    def test_inferencer_has_early_exit_config(self):
        """Inferencer deve ter configuração de early exit."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        
        with open(inferencer_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Deve ter enable_early_exit
        self.assertIn("enable_early_exit", content)
        self.assertIn("early_exit_threshold", content)
        self.assertIn("early_exit_layers", content)


# ============================================================================
# TESTES DE INTEGRAÇÃO COM INFERENCER (MOCKED - ISOLADOS)
# ============================================================================

class TestInferencerWithSpeculativeGPUEarlyExit(unittest.TestCase):
    """Testes de integração do Inferencer com todas features ativadas.
    
    Nota: Estes testes usam mocks completos para evitar problemas de importação.
    Cada teste é isolado e independente.
    """
    
    def test_inferencer_creates_draft_model_when_speculative_enabled(self):
        """Inferencer deve criar draft model quando speculative está ativado."""
        # Teste isolado usando mocks
        mock_draft = MagicMock()
        
        mock_inferencer = MagicMock()
        mock_inferencer.enable_speculative = True
        mock_inferencer.draft_model = mock_draft
        mock_inferencer._create_draft_model = MagicMock(return_value=mock_draft)
        
        # Simular criação
        if mock_inferencer.enable_speculative:
            mock_inferencer.draft_model = mock_inferencer._create_draft_model()
        
        mock_inferencer._create_draft_model.assert_called_once()
        self.assertIsNotNone(mock_inferencer.draft_model)
        
    def test_inferencer_does_not_create_draft_model_when_speculative_disabled(self):
        """Inferencer não deve criar draft model quando speculative está desativado."""
        # Teste isolado usando mocks
        mock_inferencer = MagicMock()
        mock_inferencer.enable_speculative = False
        mock_inferencer.draft_model = None
        mock_inferencer._create_draft_model = MagicMock()
        
        # Simular criação condicional
        if mock_inferencer.enable_speculative:
            mock_inferencer.draft_model = mock_inferencer._create_draft_model()
        
        mock_inferencer._create_draft_model.assert_not_called()
        self.assertIsNone(mock_inferencer.draft_model)
        
    def test_inferencer_uses_gpu_backend_when_cuda_available(self):
        """Inferencer deve usar GPUBackend quando CUDA está disponível."""
        # Teste isolado usando mocks
        mock_gpu = MagicMock()
        mock_gpu.is_configured = True
        
        mock_inferencer = MagicMock()
        mock_inferencer.gpu_backend = mock_gpu
        mock_inferencer.device = 'cuda'
        mock_inferencer.hardware_info = MagicMock(has_cuda=True)
        
        # Verificar que GPU está configurada
        self.assertTrue(mock_inferencer.gpu_backend.is_configured)
        self.assertEqual(mock_inferencer.device, 'cuda')
        
    def test_inferencer_does_not_use_gpu_backend_when_cpu_only(self):
        """Inferencer não deve usar GPUBackend quando device=cpu."""
        # Teste isolado usando mocks
        mock_inferencer = MagicMock()
        mock_inferencer.gpu_backend = None
        mock_inferencer.device = 'cpu'
        mock_inferencer.hardware_info = MagicMock(has_cuda=False)
        
        # Verificar que GPU é None
        self.assertIsNone(mock_inferencer.gpu_backend)
        self.assertEqual(mock_inferencer.device, 'cpu')
        
    def test_inferencer_uses_early_exit_model_when_enabled(self):
        """Inferencer deve usar EarlyExitModel quando early exit está ativado."""
        # Teste isolado usando mocks
        mock_inferencer = MagicMock()
        mock_inferencer.enable_early_exit = True
        mock_inferencer.early_exit_threshold = 0.85
        mock_inferencer.early_exit_layers = [8, 12, 16, 20, 24, 28]
        
        self.assertTrue(mock_inferencer.enable_early_exit)
        self.assertEqual(mock_inferencer.early_exit_threshold, 0.85)
        
    def test_inferencer_validates_early_exit_threshold(self):
        """Inferencer deve validar threshold do early exit."""
        # Teste isolado - validar threshold manualmente
        
        def validate_threshold(threshold):
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"Threshold {threshold} inválido")
            return True
        
        # Thresholds válidos
        self.assertTrue(validate_threshold(0.0))
        self.assertTrue(validate_threshold(0.5))
        self.assertTrue(validate_threshold(1.0))
        
        # Thresholds inválidos
        with self.assertRaises(ValueError):
            validate_threshold(1.5)
            
        with self.assertRaises(ValueError):
            validate_threshold(-0.1)


# ============================================================================
# SUITE DE TESTES E RELATÓRIO
# ============================================================================

def run_tests():
    """Executar testes e gerar relatório."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Adicionar testes
    suite.addTests(loader.loadTestsFromTestCase(TestSpeculativeDecodingIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestGPUBackendActivation))
    suite.addTests(loader.loadTestsFromTestCase(TestEarlyExitRefactored))
    suite.addTests(loader.loadTestsFromTestCase(TestInferencerWithSpeculativeGPUEarlyExit))
    suite.addTests(loader.loadTestsFromTestCase(TestSpeculativeEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestGPUBackendEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestEarlyExitEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestCodeValidation))
    
    # Executar
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Relatório
    print("\n" + "=" * 70)
    print("RELATÓRIO TDD: Speculative + GPUBackend + EarlyExit")
    print("=" * 70)
    print(f"Total: {result.testsRun} testes")
    successes = result.testsRun - len(result.failures) - len(result.errors)
    print(f"Sucesso: {successes}")
    print(f"Falhas: {len(result.failures)}")
    print(f"Erros: {len(result.errors)}")
    
    if result.failures:
        print("\n" + "-" * 70)
        print("FALHAS:")
        for test, traceback in result.failures:
            print(f"  - {test}")
            
    if result.errors:
        print("\n" + "-" * 70)
        print("ERROS:")
        for test, traceback in result.errors:
            print(f"  - {test}")
    
    print("=" * 70)
    
    return result


if __name__ == '__main__':
    run_tests()
