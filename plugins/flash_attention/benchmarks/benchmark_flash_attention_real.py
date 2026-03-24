#!/usr/bin/env python3
"""
Benchmark Real de Performance - Flash Attention V1/V2/V3 Integradas
Sem dependências externas - usa apenas ctypes e Tensor do projeto
"""

import time
import ctypes
import os
from typing import List

# CUDA Sync
CUDA_PATH = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cudart64_12.dll"
cuda = ctypes.CDLL(CUDA_PATH) if os.path.exists(CUDA_PATH) else None


# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

BATCH_SIZE = 1
NUM_HEADS = 8
SEQ_LEN = 512
HEAD_DIM = 64
NUM_RUNS = 10

# ============================================================================
# TENSOR SIMPLES (SEM NUMPY/TORCH)
# ============================================================================

class SimpleTensor:
    """Tensor simples usando apenas listas Python."""
    
    def __init__(self, shape: List[int], data: List[float] = None):
        self.shape = shape
        self.size = 1
        for dim in shape:
            self.size *= dim
        if data is None:
            self.data = [0.0] * self.size
        else:
            self.data = data
    
    def to_list(self) -> List[float]:
        return self.data
    
    def load(self, data: List[float]):
        self.data = data[:self.size]
        while len(self.data) < self.size:
            self.data.append(0.0)

# ============================================================================
# FLASH ATTENTION WRAPPER
# ============================================================================

class FlashAttentionBenchmark:
    """Benchmark para Flash Attention usando ctypes."""
    
    def __init__(self):
        # Procurar DLLs em múltiplos diretórios
        self.dll_dirs = [
            os.path.join(os.path.dirname(__file__), '..', 'build'),
            os.path.join(os.path.dirname(__file__), 'build'),
            os.path.join(os.path.dirname(__file__), '..', '..', 'build'),
            r'C:\Users\Admin\Documents\GitHub\Mod\build',
        ]
        self.dlls = {}
        self._load_dlls()
    
    def _load_dlls(self):
        """Carregar DLLs integradas."""
        versions = ['v1_integrated', 'v2_integrated', 'v3_integrated']
        for version in versions:
            dll_name = f'flash_attention_{version}.dll'
            dll_path = None
            
            # Procurar em todos os diretórios
            for dll_dir in self.dll_dirs:
                candidate = os.path.join(dll_dir, dll_name)
                if os.path.exists(candidate):
                    dll_path = candidate
                    break
            
            if dll_path:
                try:
                    dll = ctypes.CDLL(dll_path)
                    self.dlls[version] = dll
                    print(f'[OK] Carregada: {version} ({dll_path})')
                except Exception as e:
                    print(f'[FAIL] {version}: {e}')
            else:
                print(f'[MISSING] {version}')
    
    def _create_test_data(self) -> List[float]:
        """Criar dados de teste com valores pequenos para estabilidade."""
        import random
        random.seed(42)
        size = BATCH_SIZE * NUM_HEADS * SEQ_LEN * HEAD_DIM
        return [random.uniform(-0.1, 0.1) for _ in range(size)]
    
    def benchmark_version(self, version: str, dll) -> dict:
        """Benchmark de uma versão específica."""
        results = {
            'version': version,
            'times': [],
            'success': 0,
            'failures': 0,
            'error': None
        }
        
        # Obter função forward - assinatura correta das DLLs integradas
        base_version = version.replace('_integrated', '')
        func_name = f'flash_attention_{base_version}_integrated_forward'
        
        try:
            func = getattr(dll, func_name)
            
            # V1, V2, V3 têm assinaturas ligeiramente diferentes
            if base_version == 'v1':
                # V1: Q, K, V, O, L, batch, heads, seq, dim, causal, window, sparse, stream
                # Nota: V1 também tem L, window, sparse mas ignora
                func.argtypes = [
                    ctypes.POINTER(ctypes.c_float),  # Q
                    ctypes.POINTER(ctypes.c_float),  # K
                    ctypes.POINTER(ctypes.c_float),  # V
                    ctypes.POINTER(ctypes.c_float),  # O
                    ctypes.POINTER(ctypes.c_float),  # L (logsumexp, pode ser NULL)
                    ctypes.c_int,  # batch_size
                    ctypes.c_int,  # num_heads
                    ctypes.c_int,  # seq_len
                    ctypes.c_int,  # head_dim
                    ctypes.c_bool,  # causal
                    ctypes.c_int,  # sliding_window_size
                    ctypes.c_int,  # sparsity_pattern
                    ctypes.c_void_p,  # stream
                ]
            elif base_version == 'v2':
                # V2: Q, K, V, O, L, batch, heads, seq, dim, causal, window, sparse, stream
                func.argtypes = [
                    ctypes.POINTER(ctypes.c_float),  # Q
                    ctypes.POINTER(ctypes.c_float),  # K
                    ctypes.POINTER(ctypes.c_float),  # V
                    ctypes.POINTER(ctypes.c_float),  # O
                    ctypes.POINTER(ctypes.c_float),  # L (logsumexp)
                    ctypes.c_int,  # batch_size
                    ctypes.c_int,  # num_heads
                    ctypes.c_int,  # seq_len
                    ctypes.c_int,  # head_dim
                    ctypes.c_bool,  # causal
                    ctypes.c_int,  # sliding_window_size
                    ctypes.c_int,  # sparsity_pattern
                    ctypes.c_void_p,  # stream
                ]
            else:  # v3
                # V3: Q, K, V, O, L, batch, heads_q, heads_kv, seq, dim, causal, window, sparse, selected, num_selected, use_sparse, device_launch, stream
                func.argtypes = [
                    ctypes.POINTER(ctypes.c_float),  # Q
                    ctypes.POINTER(ctypes.c_float),  # K
                    ctypes.POINTER(ctypes.c_float),  # V
                    ctypes.POINTER(ctypes.c_float),  # O
                    ctypes.POINTER(ctypes.c_float),  # L (logsumexp)
                    ctypes.c_int,  # batch_size
                    ctypes.c_int,  # num_heads_q
                    ctypes.c_int,  # num_heads_kv
                    ctypes.c_int,  # seq_len
                    ctypes.c_int,  # head_dim
                    ctypes.c_bool,  # causal
                    ctypes.c_int,  # sliding_window_size
                    ctypes.c_int,  # sparsity_pattern
                    ctypes.c_void_p,  # selected_indices
                    ctypes.c_int,  # num_selected
                    ctypes.c_bool,  # use_sparse
                    ctypes.c_bool,  # device_launch
                    ctypes.c_void_p,  # stream
                ]
            
            func.restype = ctypes.c_int
        except AttributeError as e:
            results['error'] = f'Função não encontrada: {func_name}'
            return results
        
        # Preparar dados
        Q_data = self._create_test_data()
        K_data = self._create_test_data()
        V_data = self._create_test_data()
        O_data = [0.0] * len(Q_data)
        
        Q_ptr = (ctypes.c_float * len(Q_data))(*Q_data)
        K_ptr = (ctypes.c_float * len(K_data))(*K_data)
        V_ptr = (ctypes.c_float * len(V_data))(*V_data)
        O_ptr = (ctypes.c_float * len(O_data))(*O_data)
        
        # Executar benchmark
        for i in range(NUM_RUNS):
            try:
                start = time.perf_counter()
                
                # Todas versões agora usam L
                L_data = [0.0] * (BATCH_SIZE * NUM_HEADS * SEQ_LEN)
                L_ptr = (ctypes.c_float * len(L_data))(*L_data)
                
                if base_version == 'v1':
                    # V1: com L (ignorado no kernel mas necessário na assinatura)
                    ret = func(Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
                              BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM, 
                              False,  # causal
                              0,      # sliding_window_size (ignorado)
                              0,      # sparsity_pattern (ignorado)
                              None)   # stream
                elif base_version == 'v2':
                    # V2: com L
                    ret = func(Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
                              BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM, 
                              False,  # causal
                              0,      # sliding_window_size
                              0,      # sparsity_pattern
                              None)   # stream
                else:  # v3
                    # V3: com L + parâmetros extras
                    ret = func(Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
                              BATCH_SIZE, 
                              NUM_HEADS, NUM_HEADS,  # num_heads_q, num_heads_kv
                              SEQ_LEN, HEAD_DIM, 
                              False,   # causal
                              0,       # sliding_window_size
                              0,       # sparsity_pattern
                              None,    # selected_indices
                              0,       # num_selected
                              False,   # use_sparse
                              False,   # device_launch
                              None)    # stream
                
                if cuda: cuda.cudaDeviceSynchronize()
                end = time.perf_counter()
                
                elapsed_ms = (end - start) * 1000
                
                if ret == 0:
                    results['times'].append(elapsed_ms)
                    results['success'] += 1
                else:
                    results['failures'] += 1
                    results['error'] = f'Kernel retornou erro: {ret}'
                    
            except Exception as e:
                results['failures'] += 1
                results['error'] = str(e)
                break
        
        # Calcular estatísticas
        if results['times']:
            results['min_ms'] = min(results['times'])
            results['max_ms'] = max(results['times'])
            results['avg_ms'] = sum(results['times']) / len(results['times'])
            results['tokens_per_sec'] = (BATCH_SIZE * NUM_HEADS * SEQ_LEN * HEAD_DIM) / (results['avg_ms'] / 1000) / 1e6  # M tokens/s
        
        return results

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("BENCHMARK REAL - FLASH ATTENTION V1/V2/V3 INTEGRADAS")
    print("=" * 70)
    print(f"Config: Batch={BATCH_SIZE}, Heads={NUM_HEADS}, Seq={SEQ_LEN}, Dim={HEAD_DIM}")
    print(f"Runs: {NUM_RUNS}")
    print("=" * 70)
    print()
    
    # Criar benchmark
    benchmark = FlashAttentionBenchmark()
    
    if not benchmark.dlls:
        print("[ERRO] Nenhuma DLL carregada!")
        return
    
    print()
    print("=" * 70)
    print("EXECUTANDO BENCHMARKS")
    print("=" * 70)
    print()
    
    all_results = []
    
    for version, dll in benchmark.dlls.items():
        print(f"Benchmark: {version}...")
        result = benchmark.benchmark_version(version, dll)
        all_results.append(result)
        
        if result['success'] > 0:
            print(f"  [OK] {result['success']}/{NUM_RUNS} execuções")
            print(f"  Tempo: min={result['min_ms']:.2f}ms, avg={result['avg_ms']:.2f}ms, max={result['max_ms']:.2f}ms")
            if 'tokens_per_sec' in result:
                print(f"  Throughput: {result['tokens_per_sec']:.2f} M tokens/s")
        else:
            print(f"  [FAIL] {result['error']}")
        print()
    
    # Resumo final
    print("=" * 70)
    print("RESUMO FINAL")
    print("=" * 70)
    print()
    
    # Ordenar por avg_ms
    all_results.sort(key=lambda x: x.get('avg_ms', float('inf')))
    
    for i, result in enumerate(all_results):
        rank = i + 1
        status = "OK" if result['success'] > 0 else "FAIL"
        print(f"{rank}. {result['version']}: {status}")
        if result['success'] > 0:
            print(f"   Avg: {result['avg_ms']:.2f}ms | Throughput: {result.get('tokens_per_sec', 0):.2f} M tokens/s")
    
    print()
    print("=" * 70)
    
    # Determinar vencedor
    if all_results and all_results[0]['success'] > 0:
        winner = all_results[0]
        print(f"VENCEDOR: {winner['version']}")
        print(f"  Tempo médio: {winner['avg_ms']:.2f}ms")
        print(f"  Throughput: {winner.get('tokens_per_sec', 0):.2f} M tokens/s")
    else:
        print("Nenhum benchmark completou com sucesso!")
    
    print("=" * 70)

if __name__ == '__main__':
    main()
