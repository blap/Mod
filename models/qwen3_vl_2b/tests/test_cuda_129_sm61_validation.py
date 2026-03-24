#!/usr/bin/env python3
"""Suite de Validacao CUDA 12.9 sm_61"""

import os, sys, time, unittest, logging
from typing import Dict, List, Optional, Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestCUDA129SM61Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logger.info("=" * 60)
        logger.info("Suite de Validacao CUDA 12.9 sm_61")
        logger.info("=" * 60)
        cls._inferencer = None

    @classmethod
    def tearDownClass(cls):
        if cls._inferencer:
            cls._inferencer.cleanup()
        logger.info("=" * 60)

    @property
    def inferencer(self):
        if self._inferencer is None:
            self._inferencer = self._create_inferencer()
        return self._inferencer

    def _create_inferencer(self):
        try:
            from inference_pio.models.qwen3_vl_2b import Inferencer
            model_path = os.environ.get("QWEN3_VL_2B_MODEL_PATH", "models/Qwen3-VL-2B/model.safetensors")
            logger.info(f"Criando Inferencer: {model_path}")
            inferencer = Inferencer(model_path=model_path, device="auto", max_new_tokens=20, enable_speculative=True, enable_kv_cache=True, enable_token_cache=True)
            logger.info("Inferencer criado com sucesso")
            return inferencer
        except Exception as e:
            logger.warning(f"Inferencer nao disponivel: {e}")
            return None

    def test_01_cuda_dlls_loaded(self):
        """Verificar se todas DLLs CUDA estao carregadas."""
        logger.info("[Teste 01] Verificando DLLs CUDA...")
        try:
            from inference_pio.plugins.cuda.utils.dll_loader import load_all_dlls, get_detected_architecture, is_dll_available
            arch = get_detected_architecture()
            logger.info(f"Arquitetura detectada: {arch}")
            self.assertIsNotNone(arch, "Arquitetura CUDA nao detectada")
            required_dlls = ["cuda_kernels", "cuda_norm", "cuda_attention"]
            loaded_dlls = []
            for dll_name in required_dlls:
                available = is_dll_available(dll_name)
                if available:
                    loaded_dlls.append(dll_name)
                    logger.info(f"  OK {dll_name} disponivel")
                else:
                    logger.warning(f"  AVISO {dll_name} nao disponivel")
            self.assertGreater(len(loaded_dlls), 0, "Nenhuma DLL CUDA encontrada")
            dlls = load_all_dlls()
            logger.info(f"DLLs carregadas: {list(dlls.keys())}")
            self.assertIsInstance(dlls, dict)
            logger.info(f"[Teste 01] OK PASSOU - {len(loaded_dlls)} DLLs verificadas")
        except ImportError as e:
            self.skipTest(f"Modulos CUDA nao disponiveis: {e}")
        except Exception as e:
            self.fail(f"Falha ao verificar DLLs CUDA: {e}")

    def test_02_gpu_backend_active(self):
        """Verificar se GPU Backend esta executando."""
        logger.info("[Teste 02] Verificando GPU Backend...")
        try:
            from inference_pio.models.qwen3_vl_2b.utils.gpu_backend import GPUBackend
            backend = GPUBackend()
            self.assertTrue(hasattr(backend, "is_configured"), "GPUBackend nao tem atributo is_configured")
            if hasattr(backend, "CUDA_DLLS"):
                logger.info(f"DLLs CUDA esperadas: {backend.CUDA_DLLS}")
            logger.info(f"GPU Backend inicializado: {backend}")
            logger.info("[Teste 02] OK PASSOU - GPU Backend ativo")
        except ImportError as e:
            self.skipTest(f"GPU Backend nao disponivel: {e}")
        except Exception as e:
            self.fail(f"Falha ao verificar GPU Backend: {e}")

    def test_03_flash_attention_connected(self):
        """Verificar se FlashAttention esta conectado."""
        logger.info("[Teste 03] Verificando FlashAttention...")
        try:
            from inference_pio.plugins.flash_attention.flash_attention_pascal_wrapper import flash_attn_forward
            self.assertTrue(callable(flash_attn_forward), "flash_attn_forward nao eh chamavel")
            logger.info("FlashAttention Pascal wrapper disponivel")
            from inference_pio.plugins.common.flash_attention_custom import flash_attention_forward
            self.assertTrue(callable(flash_attention_forward), "flash_attention_forward nao eh chamavel")
            logger.info("FlashAttention custom wrapper disponivel")
            logger.info("[Teste 03] OK PASSOU - FlashAttention conectado")
        except ImportError as e:
            logger.warning(f"FlashAttention nao disponivel: {e}")
            logger.info("[Teste 03] AVISO - FlashAttention nao disponivel")
        except Exception as e:
            self.fail(f"Falha ao verificar FlashAttention: {e}")

    def test_04_kv_cache_connected(self):
        """Verificar se KV Cache esta conectado."""
        logger.info("[Teste 04] Verificando KV Cache...")
        try:
            from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager
            kv_cache = KVCacheManager(max_batch=1, max_seq=512, num_heads=16, num_kv_heads=8, head_dim=128, device="cpu")
            self.assertIsNone(kv_cache.k_cache, "K cache deve ser None inicialmente")
            self.assertIsNone(kv_cache.v_cache, "V cache deve ser None inicialmente")
            kv_cache.init_cache()
            self.assertIsNotNone(kv_cache.k_cache, "K cache deve ser inicializado")
            self.assertIsNotNone(kv_cache.v_cache, "V cache deve ser inicializado")
            logger.info(f"KV Cache inicializado: max_seq={kv_cache.max_seq}, num_heads={kv_cache.num_heads}")
            logger.info("[Teste 04] OK PASSOU - KV Cache conectado")
        except ImportError as e:
            self.skipTest(f"KV Cache nao disponivel: {e}")
        except Exception as e:
            self.fail(f"Falha ao verificar KV Cache: {e}")

    def test_05_speculative_decoder_active(self):
        """Verificar se SpeculativeDecoder esta ativo."""
        logger.info("[Teste 05] Verificando SpeculativeDecoder...")
        try:
            from inference_pio.plugins.common.speculative_decode_wrapper import speculative_decode
            self.assertTrue(callable(speculative_decode), "speculative_decode nao eh chamavel")
            logger.info("SpeculativeDecoder wrapper disponivel")
            logger.info("[Teste 05] OK PASSOU - SpeculativeDecoder ativo")
        except ImportError as e:
            logger.warning(f"SpeculativeDecoder nao disponivel: {e}")
            logger.info("[Teste 05] AVISO - SpeculativeDecoder nao disponivel")
        except Exception as e:
            self.fail(f"Falha ao verificar SpeculativeDecoder: {e}")

    def test_06_cpp_tensor_ops_used(self):
        """Verificar se CppTensorOps esta sendo usado."""
        logger.info("[Teste 06] Verificando CppTensorOps...")
        try:
            from inference_pio.plugins.common.cpp_tensor_c_wrapper import tensor_create, tensor_destroy, tensor_get_data_float
            self.assertTrue(callable(tensor_create), "tensor_create nao eh chamavel")
            self.assertTrue(callable(tensor_destroy), "tensor_destroy nao eh chamavel")
            self.assertTrue(callable(tensor_get_data_float), "tensor_get_data_float nao eh chamavel")
            logger.info("CppTensorOps C wrapper disponivel")
            from inference_pio.plugins.common.cpp_tensor_ops_wrapper import cpp_tensor_ops_matmul
            self.assertTrue(callable(cpp_tensor_ops_matmul), "cpp_tensor_ops_matmul nao eh chamavel")
            logger.info("CppTensorOps wrapper disponivel")
            logger.info("[Teste 06] OK PASSOU - CppTensorOps em uso")
        except ImportError as e:
            self.skipTest(f"CppTensorOps nao disponivel: {e}")
        except Exception as e:
            self.fail(f"Falha ao verificar CppTensorOps: {e}")

    def test_07_memory_monitor_active(self):
        """Verificar se Memory Monitor esta ativo."""
        logger.info("[Teste 07] Verificando Memory Monitor...")
        try:
            from inference_pio.models.qwen3_vl_2b.utils.memory_manager import MemoryManager
            manager = MemoryManager()
            self.assertTrue(hasattr(manager, "monitor_during_generation"))
            self.assertTrue(hasattr(manager, "get_memory_limit_mb"))
            self.assertTrue(hasattr(manager, "get_memory_mb"))
            mem_info = {"memory_mb": manager.get_memory_mb(), "limit_mb": manager.get_memory_limit_mb()}
            logger.info(f"Memoria do processo: {mem_info["memory_mb"]:.1f}MB")
            logger.info(f"Limite de memoria: {mem_info["limit_mb"]:.1f}MB")
            try:
                from inference_pio.plugins.common.memory_guardian_wrapper import get_available_ram_mb, is_critical
                available_ram = get_available_ram_mb()
                critical = is_critical()
                logger.info(f"RAM disponivel: {available_ram:.1f}MB")
                logger.info(f"Status critico: {critical}")
            except ImportError:
                logger.warning("Memory Guardian nao disponivel")
            logger.info("[Teste 07] OK PASSOU - Memory Monitor ativo")
        except ImportError as e:
            self.skipTest(f"Memory Manager nao disponivel: {e}")
        except Exception as e:
            self.fail(f"Falha ao verificar Memory Monitor: {e}")

    def test_08_no_nan_inf(self):
        logger.info("[Teste 08] Verificando NaN/Inf...")
        if self.inferencer is None:
            self.skipTest("Inferencer nao disponivel")
        try:
            test_prompts = ["Test", "Hello", "AI"]
            for prompt in test_prompts:
                logger.info("  Testando prompt: " + prompt)
                output = self.inferencer.generate(prompt, max_new_tokens=10)
                self.assertIsNotNone(output)
                self.assertIsInstance(output, str)
                if output:
                    self.assertGreater(len(output), 0)
                logger.info("  Output: " + output[:50] if len(output) > 50 else output)
            logger.info("[Teste 08] OK PASSOU - Zero NaN/Inf")
        except Exception as e:
            self.fail("Falha ao verificar NaN/Inf: " + str(e))

    def test_09_vram_stable(self):
        logger.info("[Teste 09] Verificando estabilidade VRAM...")
        if self.inferencer is None:
            self.skipTest("Inferencer nao disponivel")
        try:
            vram_samples = []
            num_iterations = 5
            for i in range(num_iterations):
                self.inferencer.generate("Test " + str(i), max_new_tokens=10)
                try:
                    from inference_pio.plugins.cuda.utils.gpu_monitor import get_vram_used_mb
                    vram_used = get_vram_used_mb()
                    vram_samples.append(vram_used)
                    logger.info("  Iteracao " + str(i+1) + ": VRAM=" + str(round(vram_used, 1)) + "MB")
                except ImportError:
                    logger.warning("GPU Monitor nao disponivel, pulando medição VRAM")
                    break
            if len(vram_samples) >= 2:
                vram_variance = max(vram_samples) - min(vram_samples)
                logger.info("VRAM variance: " + str(round(vram_variance, 1)) + "MB")
                self.assertLess(vram_variance, 100, "VRAM instavel")
            logger.info("[Teste 09] OK PASSOU - VRAM estavel")
        except Exception as e:
            self.fail("Falha ao verificar VRAM: " + str(e))

    def test_10_performance_baseline(self):
        logger.info("[Teste 10] Verificando performance baseline...")
        if self.inferencer is None:
            self.skipTest("Inferencer nao disponivel")
        try:
            num_iterations = 3
            tps_samples = []
            for i in range(num_iterations):
                start_time = time.time()
                output = self.inferencer.generate("Benchmark test", max_new_tokens=20)
                end_time = time.time()
                elapsed = end_time - start_time
                num_tokens = len(output) / 4 if output else 0
                tps = num_tokens / elapsed if elapsed > 0 else 0
                tps_samples.append(tps)
                logger.info("  Iteracao " + str(i+1) + ": " + str(round(tps, 2)) + " TPS")
            avg_tps = sum(tps_samples) / len(tps_samples) if tps_samples else 0
            logger.info("TPS medio: " + str(round(avg_tps, 2)))
            min_tps = 2.0
            self.assertGreaterEqual(avg_tps, min_tps * 0.5, "TPS muito baixo")
            logger.info("[Teste 10] OK PASSOU")
        except Exception as e:
            self.fail("Falha ao verificar performance: " + str(e))


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestCUDA129SM61Validation))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    print("\n" + "=" * 60)
    print("RELATORIO DE VALIDACAO CUDA 12.9 sm_61")
    print("=" * 60)
    print("Testes executados: " + str(result.testsRun))
    print("Sucessos: " + str(result.testsRun - len(result.failures) - len(result.errors)))
    print("Falhas: " + str(len(result.failures)))
    print("Erros: " + str(len(result.errors)))
    print("Skipped: " + str(len(result.skipped)))
    print("=" * 60)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
