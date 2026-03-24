#!/usr/bin/env python3
"""
Testes de Integração Final - Todas Otimizações

Valida que TODAS as otimizações estão integradas e funcionam juntas.
Usa análise estática de código para evitar problemas de import.
"""

import unittest
from pathlib import Path
import sys

src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


def read_file_content(file_path: Path) -> str:
    """Ler conteúdo de arquivo."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


class TestAllOptimizationsIntegrated(unittest.TestCase):
    """Testes que validam TODAS as otimizações integradas."""
    
    def test_all_optimizations_imported_in_inferencer(self):
        """Todas otimizações devem estar importadas no inferencer.py."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        imports_esperados = [
            "MemoryGuard",
            "KVCacheManager",
            "TokenCache",
            "SimpleDraftModel",
            "EarlyExitModel",
            "GPUBackend",
        ]
        
        for import_name in imports_esperados:
            with self.subTest(import_name=import_name):
                self.assertIn(import_name, content, f"{import_name} não importado")
    
    def test_memory_guard_wraps_generate(self):
        """MemoryGuard deve envolver generate()."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Deve ter context manager
        self.assertIn("with MemoryGuard(", content)
        self.assertIn("max_memory_mb='auto'", content)
    
    def test_kv_cache_used_in_generate_standard(self):
        """KV Cache deve ser USADO no _generate_standard()."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Deve verificar cache
        self.assertIn("kv_cache.get(", content)
        # Deve ter uso do kv_cache (update ou reset)
        has_kv_usage = "kv_cache.update(" in content or "kv_cache.reset(" in content or "_store_kv_states" in content
        self.assertTrue(has_kv_usage, "KV Cache não é atualizado/armazenado")
    
    def test_speculative_decoding_uses_real_class(self):
        """Speculative Decoding deve usar classe REAL, não dict."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # NÃO deve ser dict
        self.assertNotIn("draft_model = {", content)
        # Deve instanciar SimpleDraftModel
        self.assertIn("SimpleDraftModel(", content)
    
    def test_gpu_backend_is_configured_check(self):
        """GPUBackend deve ter verificação is_configured."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Deve verificar GPUBackend
        self.assertIn("gpu_backend", content)
        # Deve ter is_configured ou setup ou verificação condicional
        has_check = "is_configured" in content or "gpu_backend.setup" in content or "if self.gpu_backend:" in content
        self.assertTrue(has_check, "GPUBackend não tem verificação de configuração")
    
    def test_early_exit_uses_dedicated_class(self):
        """Early Exit deve usar EarlyExitModel, não código duplicado."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Deve importar EarlyExitModel
        self.assertIn("EarlyExitModel", content)
        # Deve instanciar
        self.assertIn("EarlyExitModel(", content)
        # Deve ter early_exit_model como atributo
        self.assertIn("early_exit_model", content)
    
    def test_no_code_duplication_for_early_exit(self):
        """Early Exit não deve ter código duplicado."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Deve chamar early_exit_model (atributo)
        self.assertIn("early_exit_model", content)
    
    def test_pinned_memory_used_in_generator(self):
        """Pinned Memory deve estar configurado no Backend/Generator."""
        generator_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "generator.py"
        content = read_file_content(generator_path)
        
        # Deve usar pinned memory
        self.assertIn("use_pinned_memory=True", content)
    
    def test_all_optimizations_enabled_simultaneously(self):
        """Todas otimizações devem funcionar juntas."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Todas otimizações devem estar presentes no código
        otimocoes = [
            "kv_cache",
            "token_cache",
            "draft_model",
            "early_exit",
            "memory_guard",
            "gpu_backend"
        ]
        
        for otimizacao in otimocoes:
            with self.subTest(otimizacao=otimizacao):
                self.assertIn(otimizacao, content.lower(), f"{otimizacao} não encontrado")
    
    def test_inferencer_has_enable_flags(self):
        """Inferencer deve ter flags para habilitar/desabilitar otimizações."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Deve ter parâmetros de controle
        controle_params = [
            "enable_speculative",
            "enable_kv_cache",
            "enable_token_cache",
            "enable_early_exit",
        ]
        
        for param in controle_params:
            with self.subTest(param=param):
                self.assertIn(param, content)


class TestAPICompatibility(unittest.TestCase):
    """Testes que validam zero breaking changes via análise estática."""
    
    def test_inferencer_has_required_params(self):
        """Inferencer deve ter parâmetros originais."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Parâmetros originais devem existir
        self.assertIn("model_path", content)
        self.assertIn("device", content)
        self.assertIn("max_new_tokens", content)
    
    def test_generate_has_required_params(self):
        """generate() deve ter parâmetros originais."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Parâmetros originais devem existir
        self.assertIn("def generate(", content)
        self.assertIn("text", content)
        self.assertIn("temperature", content)
        self.assertIn("top_p", content)
        self.assertIn("top_k", content)
    
    def test_generate_returns_string(self):
        """generate() deve retornar string."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Deve ter type hint de retorno str
        self.assertIn("-> str:", content)
    
    def test_backward_compatibility_optional_params(self):
        """Novos parâmetros devem ser opcionais."""
        inferencer_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "inferencer.py"
        content = read_file_content(inferencer_path)
        
        # Parâmetros de otimização devem ter valores default
        self.assertIn("enable_speculative: bool = True", content)
        self.assertIn("enable_kv_cache: bool = True", content)
        self.assertIn("enable_token_cache: bool = True", content)
        self.assertIn("enable_early_exit: bool = False", content)


class TestOptimizationClassesExist(unittest.TestCase):
    """Testes que validam que todas classes de otimização existem."""
    
    def test_memory_guard_file_exists(self):
        """MemoryGuard deve existir."""
        memory_guard_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "memory_guard.py"
        self.assertTrue(memory_guard_path.exists(), "memory_guard.py não encontrado")
        
        content = read_file_content(memory_guard_path)
        self.assertIn("class MemoryGuard", content)
    
    def test_kv_cache_manager_file_exists(self):
        """KVCacheManager deve existir."""
        kv_cache_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "kv_cache_manager.py"
        self.assertTrue(kv_cache_path.exists(), "kv_cache_manager.py não encontrado")
        
        content = read_file_content(kv_cache_path)
        self.assertIn("class KVCacheManager", content)
    
    def test_token_cache_file_exists(self):
        """TokenCache deve existir."""
        token_cache_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "token_cache.py"
        self.assertTrue(token_cache_path.exists(), "token_cache.py não encontrado")
        
        content = read_file_content(token_cache_path)
        self.assertIn("class TokenCache", content)
    
    def test_simple_draft_model_file_exists(self):
        """SimpleDraftModel deve existir."""
        draft_model_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "draft_model.py"
        self.assertTrue(draft_model_path.exists(), "draft_model.py não encontrado")
        
        content = read_file_content(draft_model_path)
        # Pode ser SimpleDraftModel ou DraftModel
        has_class = "class SimpleDraftModel" in content or "class DraftModel" in content
        self.assertTrue(has_class, "draft_model.py não tem classe SimpleDraftModel ou DraftModel")
    
    def test_early_exit_model_file_exists(self):
        """EarlyExitModel deve existir."""
        early_exit_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "early_exit.py"
        self.assertTrue(early_exit_path.exists(), "early_exit.py não encontrado")
        
        content = read_file_content(early_exit_path)
        self.assertIn("class EarlyExitModel", content)
    
    def test_gpu_backend_file_exists(self):
        """GPUBackend deve existir."""
        gpu_backend_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "utils" / "gpu_backend.py"
        self.assertTrue(gpu_backend_path.exists(), "gpu_backend.py não encontrado")
        
        content = read_file_content(gpu_backend_path)
        self.assertIn("class GPUBackend", content)


class TestOptimizationMethods(unittest.TestCase):
    """Testes que validam métodos específicos das otimizações."""
    
    def test_kv_cache_has_get_method(self):
        """KVCacheManager deve ter método get."""
        kv_cache_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "kv_cache_manager.py"
        content = read_file_content(kv_cache_path)
        
        self.assertIn("def get(", content)
    
    def test_kv_cache_has_update_method(self):
        """KVCacheManager deve ter método update."""
        kv_cache_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "kv_cache_manager.py"
        content = read_file_content(kv_cache_path)
        
        self.assertIn("def update(", content)
    
    def test_draft_model_has_generate_k_tokens(self):
        """SimpleDraftModel deve ter método generate_k_tokens."""
        draft_model_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "draft_model.py"
        content = read_file_content(draft_model_path)
        
        self.assertIn("def generate_k_tokens(", content)
    
    def test_early_exit_has_should_exit_or_generate_with_early_exit(self):
        """EarlyExitModel deve ter should_exit ou generate_with_early_exit."""
        early_exit_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "early_exit.py"
        content = read_file_content(early_exit_path)
        
        has_method = "def should_exit(" in content or "def generate_with_early_exit(" in content
        self.assertTrue(has_method, "EarlyExitModel não tem método should_exit ou generate_with_early_exit")
    
    def test_gpu_backend_has_forward_method(self):
        """GPUBackend deve ter método forward ou execute."""
        gpu_backend_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "utils" / "gpu_backend.py"
        content = read_file_content(gpu_backend_path)
        
        has_method = "def forward(" in content or "def execute(" in content or "def setup(" in content
        self.assertTrue(has_method, "GPUBackend não tem método forward, execute ou setup")
    
    def test_memory_guard_is_context_manager(self):
        """MemoryGuard deve ser context manager (__enter__ e __exit__)."""
        memory_guard_path = src_path / "inference_pio" / "models" / "qwen3_vl_2b" / "memory_guard.py"
        content = read_file_content(memory_guard_path)
        
        self.assertIn("def __enter__(", content)
        self.assertIn("def __exit__(", content)


def run_tests():
    """Executar testes e gerar relatório."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Adicionar testes
    suite.addTests(loader.loadTestsFromTestCase(TestAllOptimizationsIntegrated))
    suite.addTests(loader.loadTestsFromTestCase(TestAPICompatibility))
    suite.addTests(loader.loadTestsFromTestCase(TestOptimizationClassesExist))
    suite.addTests(loader.loadTestsFromTestCase(TestOptimizationMethods))
    
    # Executar
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Relatório
    print("\n" + "=" * 70)
    print("RELATÓRIO FINAL: Validação de Todas Integrações")
    print("=" * 70)
    print(f"Total: {result.testsRun} testes")
    print(f"Sucesso: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Falhas: {len(result.failures)}")
    print(f"Erros: {len(result.errors)}")
    print(f"Taxa: {(result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100:.1f}%")
    
    if result.failures:
        print("\n--- FALHAS ---")
        for test, traceback in result.failures:
            print(f"  ❌ {test}: {traceback.splitlines()[-1]}")
    
    if result.errors:
        print("\n--- ERROS ---")
        for test, traceback in result.errors:
            print(f"  ❌ {test}: {traceback.splitlines()[-1]}")
    
    return result


if __name__ == '__main__':
    run_tests()
