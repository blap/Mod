import unittest
import os


class TestLazyLoadingIntegration(unittest.TestCase):
    @unittest.skipIf(not os.environ.get('QWEN_MODEL_PATH'), "QWEN_MODEL_PATH not set")
    def test_lazy_model_loads_without_memory_error(self):
        """Testar se modelo carrega sem MemoryError."""
        from inference_pio.models.qwen3_vl_2b.model_lazy import LazyQwen3VL2BModel
        
        model_path = os.environ.get('QWEN_MODEL_PATH')
        
        # Deve carregar sem MemoryError
        try:
            model = LazyQwen3VL2BModel(model_path)
            self.assertIsNotNone(model)
            self.assertIsNotNone(model.loader)
        except MemoryError:
            self.fail("LazyQwen3VL2BModel raised MemoryError!")
    
    @unittest.skipIf(not os.environ.get('QWEN_MODEL_PATH'), "QWEN_MODEL_PATH not set")
    def test_lazy_model_has_loader_methods(self):
        """Testar se loader tem métodos necessários."""
        from inference_pio.models.qwen3_vl_2b.model_lazy import LazyQwen3VL2BModel
        
        model_path = os.environ.get('QWEN_MODEL_PATH')
        model = LazyQwen3VL2BModel(model_path)
        
        self.assertTrue(hasattr(model.loader, 'forward_embedding'))
        self.assertTrue(hasattr(model.loader, 'forward_layer'))
        self.assertTrue(hasattr(model.loader, 'forward_lm_head'))
    
    @unittest.skipIf(not os.environ.get('QWEN_MODEL_PATH'), "QWEN_MODEL_PATH not set")
    def test_lazy_model_embedding_loaded(self):
        """Testar se embedding foi carregado."""
        from inference_pio.models.qwen3_vl_2b.model_lazy import LazyQwen3VL2BModel
        
        model_path = os.environ.get('QWEN_MODEL_PATH')
        model = LazyQwen3VL2BModel(model_path)
        
        # Verificar se embedding foi carregado
        stats = model.loader.get_stats()
        self.assertTrue(stats.get('embedding_loaded', False))
    
    def test_cuda_dlls_available(self):
        """Testar se DLLs CUDA estão disponíveis."""
        import os
        cuda_dir = os.path.join(
            os.path.dirname(__file__),
            '..', '..', '..', 'src', 'inference_pio', 'plugins', 'cuda'
        )
        cuda_dir = os.path.abspath(cuda_dir)
        
        dlls = ['cuda_norm.dll', 'cuda_attention.dll', 'cuda_kernels.dll']
        for dll in dlls:
            dll_path = os.path.join(cuda_dir, dll)
            self.assertTrue(os.path.exists(dll_path), f"{dll} not found")


if __name__ == '__main__':
    unittest.main()
