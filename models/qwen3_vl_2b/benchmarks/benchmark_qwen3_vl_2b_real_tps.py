#!/usr/bin/env python3
"""
Benchmark Real - Qwen3-VL-2B-Instruct com Flash Attention Integrada
Versão Simplificada - Foca no que funciona
"""

import time
import ctypes
import os
import random

# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

BATCH_SIZE = 1
SEQ_LEN = 512
HIDDEN_SIZE = 2048
NUM_HEADS = 16
HEAD_DIM = 128
NUM_LAYERS = 28
NUM_RUNS = 3

# ============================================================================
# TENSOR CUSTOMIZADO
# ============================================================================

class Tensor:
    """Tensor customizado usando apenas listas Python."""
    
    def __init__(self, shape, data=None):
        self.shape = shape
        self.size = 1
        for dim in shape:
            self.size *= dim
        if data is None:
            self.data = [0.0] * self.size
        else:
            self.data = data[:self.size]
            while len(self.data) < self.size:
                self.data.append(0.0)
    
    def to_list(self):
        return self.data

# ============================================================================
# BENCHMARK
# ============================================================================

class Qwen3VLRealBenchmark:
    """Benchmark real do Qwen3-VL-2B."""
    
    def __init__(self):
        self.build_dir = r'C:\Users\Admin\Documents\GitHub\Mod\build'
        self.cuda = None
        self._load_cuda()
    
    def _load_cuda(self):
        """Carregar CUDA runtime."""
        cuda_path = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cudart64_12.dll'
        if os.path.exists(cuda_path):
            try:
                self.cuda = ctypes.CDLL(cuda_path)
                print(f'[OK] CUDA: {cuda_path}')
            except Exception as e:
                print(f'[WARN] CUDA load failed: {e}')
    
    def _cuda_malloc(self, size):
        """Alocar memória GPU."""
        if not self.cuda:
            return None
        ptr = ctypes.c_void_p()
        ret = self.cuda.cudaMalloc(ctypes.byref(ptr), size)
        if ret == 0:
            return ptr
        return None
    
    def _cuda_memcpy(self, dst, src, size, kind=0):
        """Copiar memória CPU↔GPU (0=HostToDevice, 1=DeviceToHost)."""
        if not self.cuda:
            return
        self.cuda.cudaMemcpy(dst, src, size, kind)
    
    def _cuda_free(self, ptr):
        """Liberar memória GPU."""
        if not self.cuda:
            return
        self.cuda.cudaFree(ptr)
    
    def _cuda_sync(self):
        """Sincronizar CUDA."""
        if not self.cuda:
            return
        self.cuda.cudaDeviceSynchronize()
    
    def benchmark_flash_attention_v1(self):
        """Benchmark Flash Attention V1 - Versão simplificada."""
        dll_path = os.path.join(self.build_dir, 'flash_attention_v1_integrated.dll')
        if not os.path.exists(dll_path):
            return {'error': 'DLL não encontrada'}
        
        try:
            dll = ctypes.CDLL(dll_path)
            func = dll.flash_attention_v1_integrated_forward
        except Exception as e:
            return {'error': str(e)}
        
        # Configurar assinatura CORRETA (com L pointer)
        func.argtypes = [
            ctypes.POINTER(ctypes.c_float),  # Q
            ctypes.POINTER(ctypes.c_float),  # K
            ctypes.POINTER(ctypes.c_float),  # V
            ctypes.POINTER(ctypes.c_float),  # O
            ctypes.POINTER(ctypes.c_float),  # L
            ctypes.c_int,  # batch
            ctypes.c_int,  # heads
            ctypes.c_int,  # seq
            ctypes.c_int,  # dim
            ctypes.c_bool,  # causal
            ctypes.c_int,  # window
            ctypes.c_int,  # sparse
            ctypes.c_void_p,  # stream
        ]
        func.restype = ctypes.c_int

        # Configurar dados MENORES para teste
        B, H, S, D = 1, 8, 256, 64  # Reduzido para caber na GPU

        # Criar dados na CPU
        size = B * H * S * D
        random.seed(42)
        Q_data = [random.uniform(-0.01, 0.01) for _ in range(size)]
        K_data = [random.uniform(-0.01, 0.01) for _ in range(size)]
        V_data = [random.uniform(-0.01, 0.01) for _ in range(size)]
        O_data = [0.0] * size
        L_data = [0.0] * (B * H * S)

        # Alocar na GPU
        Q_gpu = self._cuda_malloc(size * 4)
        K_gpu = self._cuda_malloc(size * 4)
        V_gpu = self._cuda_malloc(size * 4)
        O_gpu = self._cuda_malloc(size * 4)
        L_gpu = self._cuda_malloc(len(L_data) * 4)

        if not all([Q_gpu, K_gpu, V_gpu, O_gpu, L_gpu]):
            return {'error': 'Falha ao alocar GPU memory'}

        # Criar arrays ctypes
        Q_arr = (ctypes.c_float * size)(*Q_data)
        K_arr = (ctypes.c_float * size)(*K_data)
        V_arr = (ctypes.c_float * size)(*V_data)
        L_arr = (ctypes.c_float * len(L_data))(*L_data)

        # Copiar dados para GPU
        self._cuda_memcpy(Q_gpu, Q_arr, size * 4, 0)
        self._cuda_memcpy(K_gpu, K_arr, size * 4, 0)
        self._cuda_memcpy(V_gpu, V_arr, size * 4, 0)
        self._cuda_memcpy(L_gpu, L_arr, len(L_data) * 4, 0)

        # Converter ponteiros GPU para POINTER(c_float) usando ctypes.cast
        Q_ptr = ctypes.cast(Q_gpu, ctypes.POINTER(ctypes.c_float))
        K_ptr = ctypes.cast(K_gpu, ctypes.POINTER(ctypes.c_float))
        V_ptr = ctypes.cast(V_gpu, ctypes.POINTER(ctypes.c_float))
        O_ptr = ctypes.cast(O_gpu, ctypes.POINTER(ctypes.c_float))
        L_ptr = ctypes.cast(L_gpu, ctypes.POINTER(ctypes.c_float))

        times = []
        success = 0

        for i in range(NUM_RUNS):
            try:
                start = time.perf_counter()

                # Usar ponteiros convertidos com cast
                ret = func(Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
                          B, H, S, D,
                          False,  # causal
                          0,      # window
                          0,      # sparse
                          None)   # stream
                
                # Sincronizar para capturar erros
                self._cuda_sync()
                
                end = time.perf_counter()
                elapsed_ms = (end - start) * 1000
                
                if ret == 0:
                    times.append(elapsed_ms)
                    success += 1
                else:
                    print(f'  Kernel ret={ret}')
                    
            except Exception as e:
                print(f'  Exceção: {e}')
                break
        
        # Limpar GPU
        self._cuda_free(Q_gpu)
        self._cuda_free(K_gpu)
        self._cuda_free(V_gpu)
        self._cuda_free(O_gpu)
        self._cuda_free(L_gpu)
        
        result = {'success': success, 'total': NUM_RUNS}
        
        if times:
            result['avg_ms'] = sum(times) / len(times)
            result['tokens_per_sec'] = (B * H * S) / (result['avg_ms'] / 1000)
        
        return result
    
    def benchmark_tensor_ops(self):
        """Benchmark operações de tensor CPU."""
        # Usar apenas Python puro para operações básicas
        size = BATCH_SIZE * SEQ_LEN * HIDDEN_SIZE
        
        # Criar dados
        random.seed(42)
        x = [random.uniform(-0.1, 0.1) for _ in range(size)]
        weight = [1.0] * HIDDEN_SIZE
        
        # Benchmark RMSNorm (implementação Python)
        def rms_norm(x, weight, eps=1e-6):
            """RMSNorm em Python puro."""
            result = []
            for i in range(0, len(x), HIDDEN_SIZE):
                chunk = x[i:i+HIDDEN_SIZE]
                rms = (sum(v*v for v in chunk) / HIDDEN_SIZE + eps) ** 0.5
                for j, v in enumerate(chunk):
                    result.append(v / rms * weight[j % HIDDEN_SIZE])
            return result
        
        times = []
        for i in range(min(NUM_RUNS, 3)):  # Máximo 3 runs para não demorar
            start = time.perf_counter()
            result = rms_norm(x, weight)
            end = time.perf_counter()
            times.append((end - start) * 1000)
        
        return {
            'success': len(times),
            'total': len(times),
            'avg_ms': sum(times) / len(times) if times else 0,
            'elements_per_sec': size / (sum(times) / len(times) / 1000) if times else 0,
        }
    
    def benchmark_softmax(self):
        """Benchmark Softmax em Python puro."""
        size = BATCH_SIZE * NUM_HEADS * SEQ_LEN
        
        # Criar dados
        random.seed(42)
        x = [random.uniform(-1.0, 1.0) for _ in range(size)]
        
        # Benchmark Softmax
        def softmax(x):
            """Softmax estável em Python puro."""
            result = []
            for i in range(0, len(x), SEQ_LEN):
                chunk = x[i:i+SEQ_LEN]
                max_val = max(chunk)
                exp_vals = [pow(2.718281828, v - max_val) for v in chunk]
                sum_exp = sum(exp_vals)
                result.extend([v / sum_exp for v in exp_vals])
            return result
        
        times = []
        for i in range(min(NUM_RUNS, 3)):
            start = time.perf_counter()
            result = softmax(x)
            end = time.perf_counter()
            times.append((end - start) * 1000)
        
        return {
            'success': len(times),
            'total': len(times),
            'avg_ms': sum(times) / len(times) if times else 0,
            'elements_per_sec': size / (sum(times) / len(times) / 1000) if times else 0,
        }

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("BENCHMARK REAL - QWEN3-VL-2B-INSTRUCT")
    print("=" * 70)
    print(f"Config: Batch={BATCH_SIZE}, Seq={SEQ_LEN}, Hidden={HIDDEN_SIZE}")
    print(f"Heads={NUM_HEADS}, Dim={HEAD_DIM}, Layers={NUM_LAYERS}")
    print(f"Runs: {NUM_RUNS}")
    print("=" * 70)
    print()
    
    benchmark = Qwen3VLRealBenchmark()
    
    print()
    print("=" * 70)
    print("EXECUTANDO BENCHMARKS")
    print("=" * 70)
    print()
    
    results = {}
    
    # Flash Attention V1
    print("Benchmark: Flash Attention V1 (GPU)...")
    result = benchmark.benchmark_flash_attention_v1()
    results['flash_attention_v1'] = result
    
    if 'error' in result:
        print(f"  [FAIL] {result['error']}")
    elif result['success'] > 0:
        print(f"  [OK] {result['success']}/{NUM_RUNS}")
        if 'avg_ms' in result:
            print(f"  Tempo: {result['avg_ms']:.2f}ms avg")
            print(f"  Throughput: {result['tokens_per_sec']/1e6:.2f} M tokens/s")
    else:
        print(f"  [FAIL]")
    print()
    
    # RMSNorm (Python)
    print("Benchmark: RMSNorm (Python)...")
    result = benchmark.benchmark_tensor_ops()
    results['rmsnorm'] = result
    
    if result['success'] > 0:
        print(f"  [OK] {result['success']}/{result['total']}")
        print(f"  Tempo: {result['avg_ms']:.2f}ms avg")
        print(f"  Throughput: {result['elements_per_sec']/1e6:.2f} M elements/s")
    print()
    
    # Softmax (Python)
    print("Benchmark: Softmax (Python)...")
    result = benchmark.benchmark_softmax()
    results['softmax'] = result
    
    if result['success'] > 0:
        print(f"  [OK] {result['success']}/{result['total']}")
        print(f"  Tempo: {result['avg_ms']:.2f}ms avg")
        print(f"  Throughput: {result['elements_per_sec']/1e6:.2f} M elements/s")
    print()
    
    # Resumo
    print("=" * 70)
    print("RESUMO FINAL")
    print("=" * 70)
    print()
    
    for name, result in results.items():
        status = "OK" if result.get('success', 0) > 0 else "FAIL"
        print(f"{name}: {status}")
    
    print()
    print("=" * 70)
    
    total_success = sum(r.get('success', 0) for r in results.values())
    if total_success > 0:
        print(f"STATUS: ✅ {total_success}/{len(results)} benchmarks OK")
    else:
        print("STATUS: ❌ Nenhum benchmark completou")
    
    print("=" * 70)

if __name__ == '__main__':
    main()
