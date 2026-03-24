"""
Testes TDD para precompute_freqs_cis CUDA.

Cobrem:
- Pré-computação básica
- Validação numérica (tolerância < 1e-5)
- Testes de cache
- Benchmarks Python vs CUDA
"""

import pytest
import math
import sys
from pathlib import Path

# Adicionar src ao path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


class TestPrecomputeFreqsCis:
    """Testes para precompute_freqs_cis."""
    
    def test_import(self):
        """Teste básico de import."""
        # Arrange & Act
        from inference_pio.core.engine.tensor_ops import precompute_freqs_cis
        
        # Assert
        assert precompute_freqs_cis is not None
    
    def test_basic_computation(self):
        """Teste básico de pré-computação."""
        # Arrange
        dim = 64
        end = 128
        theta = 10000.0
        
        # Act
        from inference_pio.core.engine.tensor_ops import precompute_freqs_cis
        cos, sin = precompute_freqs_cis(dim, end, theta)
        
        # Assert
        assert cos is not None
        assert sin is not None
        assert cos.shape == [end, dim]
        assert sin.shape == [end, dim]
    
    def test_validation_numercial(self):
        """Validação numérica (tolerância < 1e-5)."""
        # Arrange
        dim = 64
        end = 128
        theta = 10000.0
        
        # Implementação Python de referência
        def precompute_freqs_cis_reference(dim, end, theta):
            half_dim = dim // 2
            freqs = [1.0 / (theta ** ((i * 2) / dim)) for i in range(half_dim)]
            
            cos_data = []
            sin_data = []
            for t in range(end):
                for freq in freqs:
                    v = t * freq
                    c = math.cos(v)
                    s = math.sin(v)
                    cos_data.extend([c, c])
                    sin_data.extend([s, s])
            
            return cos_data, sin_data
        
        # Act
        from inference_pio.core.engine.tensor_ops import precompute_freqs_cis
        cos, sin = precompute_freqs_cis(dim, end, theta)
        
        cos_ref, sin_ref = precompute_freqs_cis_reference(dim, end, theta)
        cos_list = cos.to_list()
        sin_list = sin.to_list()
        
        # Assert
        assert len(cos_list) == len(cos_ref)
        assert len(sin_list) == len(sin_ref)
        
        # Verificar tolerância < 1e-5
        for i in range(min(100, len(cos_list))):
            diff = abs(cos_list[i] - cos_ref[i])
            assert diff < 1e-5, f"Diferença em cos[{i}]: {diff}"
        
        for i in range(min(100, len(sin_list))):
            diff = abs(sin_list[i] - sin_ref[i])
            assert diff < 1e-5, f"Diferença em sin[{i}]: {diff}"
    
    @pytest.mark.parametrize("dim", [64, 128, 256, 512])
    @pytest.mark.parametrize("end", [128, 256, 512, 1024])
    def test_various_shapes(self, dim, end):
        """Teste com diferentes dimensões e comprimentos."""
        # Arrange
        theta = 10000.0
        
        # Act
        from inference_pio.core.engine.tensor_ops import precompute_freqs_cis
        cos, sin = precompute_freqs_cis(dim, end, theta)
        
        # Assert
        assert cos.shape == [end, dim]
        assert sin.shape == [end, dim]
    
    def test_invalid_dim(self):
        """Teste com dim inválido."""
        # Arrange
        dim = 63  # Ímpar
        end = 128
        theta = 10000.0
        
        # Act & Assert
        from inference_pio.core.engine.tensor_ops import precompute_freqs_cis
        with pytest.raises(ValueError):
            precompute_freqs_cis(dim, end, theta)
    
    def test_invalid_end(self):
        """Teste com end inválido."""
        # Arrange
        dim = 64
        end = 0  # Zero
        theta = 10000.0
        
        # Act & Assert
        from inference_pio.core.engine.tensor_ops import precompute_freqs_cis
        with pytest.raises(ValueError):
            precompute_freqs_cis(dim, end, theta)
    
    def test_invalid_theta(self):
        """Teste com theta inválido."""
        # Arrange
        dim = 64
        end = 128
        theta = 0.0  # Zero
        
        # Act & Assert
        from inference_pio.core.engine.tensor_ops import precompute_freqs_cis
        with pytest.raises(ValueError):
            precompute_freqs_cis(dim, end, theta)
    
    def test_numerical_stability(self):
        """Teste de estabilidade numérica."""
        # Arrange
        dim = 128
        end = 512
        theta = 10000.0
        
        # Act
        from inference_pio.core.engine.tensor_ops import precompute_freqs_cis
        cos, sin = precompute_freqs_cis(dim, end, theta)
        
        cos_list = cos.to_list()
        sin_list = sin.to_list()
        
        # Assert
        # Verificar que valores estão no range [-1, 1]
        for val in cos_list[:100]:
            assert -1.0 <= val <= 1.0, f"cos fora de range: {val}"
        
        for val in sin_list[:100]:
            assert -1.0 <= val <= 1.0, f"sin fora de range: {val}"
        
        # Verificar que não há NaN ou Inf
        for val in cos_list[:100]:
            assert not (val != val), f"NaN detectado em cos: {val}"
        
        for val in sin_list[:100]:
            assert not (val != val), f"NaN detectado em sin: {val}"


class TestPrecomputeFreqsCisCache:
    """Testes para cache de precompute_freqs_cis."""
    
    def test_cache_class_import(self):
        """Teste de import da classe de cache."""
        # Arrange & Act
        from inference_pio.plugins.cuda.freqs_cis.precompute_freqs_cis_wrapper import (
            FreqsCisCache
        )
        
        # Assert
        assert FreqsCisCache is not None
    
    def test_cache_creation(self):
        """Teste de criação de cache."""
        # Arrange & Act
        from inference_pio.plugins.cuda.freqs_cis.precompute_freqs_cis_wrapper import (
            FreqsCisCache
        )
        cache = FreqsCisCache()
        
        # Assert
        assert cache is not None
        assert cache.dim == 0
        assert cache.end == 0
        assert not cache.is_allocated
    
    def test_cache_is_valid(self):
        """Teste de validação de cache."""
        # Arrange
        from inference_pio.plugins.cuda.freqs_cis.precompute_freqs_cis_wrapper import (
            FreqsCisCache
        )
        cache = FreqsCisCache()
        
        # Simular cache preenchido
        cache._dim = 128
        cache._end = 512
        cache._is_allocated = True
        
        # Act & Assert
        assert cache.is_valid(128, 512)
        assert not cache.is_valid(64, 512)
        assert not cache.is_valid(128, 256)
        assert not cache.is_valid(64, 256)


class TestPrecomputeFreqsCisBenchmark:
    """Benchmarks de performance."""
    
    @pytest.mark.skip(reason="Benchmark opcional")
    def test_benchmark_python_vs_cuda(self):
        """Benchmark Python vs CUDA."""
        # Arrange
        dim = 128
        end = 512
        theta = 10000.0
        iterations = 100
        
        import time
        
        # Benchmark Python
        from inference_pio.plugins.cuda.freqs_cis.precompute_freqs_cis_wrapper import (
            precompute_freqs_cis_python
        )
        
        start = time.time()
        for _ in range(iterations):
            precompute_freqs_cis_python(dim, end, theta)
        python_time = time.time() - start
        
        # Benchmark CUDA (se disponível)
        from inference_pio.plugins.cuda.freqs_cis.precompute_freqs_cis_wrapper import (
            precompute_freqs_cis,
            is_cuda_available
        )
        
        if is_cuda_available():
            start = time.time()
            for _ in range(iterations):
                precompute_freqs_cis(dim, end, theta, use_cuda=True)
            cuda_time = time.time() - start
            
            speedup = python_time / cuda_time if cuda_time > 0 else float('inf')
            
            print(f"\nBenchmark precompute_freqs_cis:")
            print(f"  Python: {python_time:.4f}s ({python_time/iterations*1000:.2f}ms/iter)")
            print(f"  CUDA:   {cuda_time:.4f}s ({cuda_time/iterations*1000:.2f}ms/iter)")
            print(f"  Speedup: {speedup:.2f}x")
        else:
            print(f"\nBenchmark precompute_freqs_cis:")
            print(f"  Python: {python_time:.4f}s ({python_time/iterations*1000:.2f}ms/iter)")
            print(f"  CUDA:   não disponível")
