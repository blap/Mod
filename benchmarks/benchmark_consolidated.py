#!/usr/bin/env python3
"""
Benchmark Consolidado - Qwen3-VL-2B-Instruct
Versão robusta com tratamento de erros
"""

import time
import ctypes
import os
import random
import math

# ============================================================================
# CUDA + FLASH ATTENTION
# ============================================================================

class CUDABenchmark:
    """Benchmark CUDA Flash Attention."""
    
    def __init__(self):
        self.cuda = None
        self.flash_dll = None
        self._load_cuda()
        self._load_flash_attention()
    
    def _load_cuda(self):
        cuda_path = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cudart64_12.dll'
        if os.path.exists(cuda_path):
            try:
                self.cuda = ctypes.CDLL(cuda_path)
                print('[OK] CUDA carregado')
            except Exception as e:
                print(f'[WARN] CUDA: {e}')
    
    def _load_flash_attention(self):
        dll_path = r'C:\Users\Admin\Documents\GitHub\Mod\build\flash_attention_v1_integrated.dll'
        if os.path.exists(dll_path):
            try:
                self.flash_dll = ctypes.CDLL(dll_path)
                print('[OK] Flash Attention V1 carregada')
            except Exception as e:
                print(f'[WARN] Flash V1: {e}')
    
    def benchmark(self):
        """Benchmark Flash Attention V1."""
        try:
            if not self.flash_dll or not self.cuda:
                return {'error': 'CUDA ou Flash não disponíveis'}
            
            # Configurar função
            func = self.flash_dll.flash_attention_v1_integrated_forward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_bool, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            func.restype = ctypes.c_int
            
            # Dados reduzidos
            B, H, S, D = 1, 8, 256, 64
            size = B * H * S * D
            
            # Alocar GPU
            Q_gpu = ctypes.c_void_p()
            K_gpu = ctypes.c_void_p()
            V_gpu = ctypes.c_void_p()
            O_gpu = ctypes.c_void_p()
            L_gpu = ctypes.c_void_p()
            
            ret = self.cuda.cudaMalloc(ctypes.byref(Q_gpu), size * 4)
            if ret != 0:
                return {'error': f'cudaMalloc failed: {ret}'}
            
            self.cuda.cudaMalloc(ctypes.byref(K_gpu), size * 4)
            self.cuda.cudaMalloc(ctypes.byref(V_gpu), size * 4)
            self.cuda.cudaMalloc(ctypes.byref(O_gpu), size * 4)
            self.cuda.cudaMalloc(ctypes.byref(L_gpu), B * H * S * 4)
            
            # Inicializar
            random.seed(42)
            Q_data = (ctypes.c_float * size)(*[random.uniform(-0.01, 0.01) for _ in range(size)])
            K_data = (ctypes.c_float * size)(*[random.uniform(-0.01, 0.01) for _ in range(size)])
            V_data = (ctypes.c_float * size)(*[random.uniform(-0.01, 0.01) for _ in range(size)])
            L_data = (ctypes.c_float * (B * H * S))(*[0.0] * (B * H * S))
            
            self.cuda.cudaMemcpy(Q_gpu, Q_data, size * 4, 0)
            self.cuda.cudaMemcpy(K_gpu, K_data, size * 4, 0)
            self.cuda.cudaMemcpy(V_gpu, V_data, size * 4, 0)
            self.cuda.cudaMemcpy(L_gpu, L_data, B * H * S * 4, 0)
            
            # Benchmark
            times = []
            for i in range(3):
                start = time.perf_counter()
                ret = func(Q_gpu, K_gpu, V_gpu, O_gpu, L_gpu, B, H, S, D, False, 0, 0, None)
                self.cuda.cudaDeviceSynchronize()
                end = time.perf_counter()
                
                if ret == 0:
                    times.append((end - start) * 1000)
            
            # Limpar
            self.cuda.cudaFree(Q_gpu)
            self.cuda.cudaFree(K_gpu)
            self.cuda.cudaFree(V_gpu)
            self.cuda.cudaFree(O_gpu)
            self.cuda.cudaFree(L_gpu)
            
            if times:
                avg_ms = sum(times) / len(times)
                tokens = B * H * S
                tps = tokens / (avg_ms / 1000)
                return {
                    'success': len(times),
                    'avg_ms': avg_ms,
                    'tps': tps,
                    'tokens_per_sec': tps,
                }
            return {'error': 'Nenhuma execução bem-sucedida'}
            
        except Exception as e:
            return {'error': str(e)}

# ============================================================================
# TENSORES C++
# ============================================================================

class CppTensorBenchmark:
    """Benchmark Tensores C++."""
    
    def __init__(self):
        self.dll = None
        self._load_dll()
    
    def _load_dll(self):
        dll_path = r'C:\Users\Admin\Documents\GitHub\Mod\build\cpp_tensor_ops_c.dll'
        if os.path.exists(dll_path):
            try:
                self.dll = ctypes.CDLL(dll_path)
                print('[OK] cpp_tensor_ops_c carregada')
            except Exception as e:
                print(f'[WARN] cpp_tensor_ops_c: {e}')
    
    def benchmark_rmsnorm(self):
        """Benchmark RMSNorm C++."""
        try:
            if not self.dll:
                return {'error': 'DLL não disponível'}
            
            func = self.dll.cpp_tensor_rmsnorm
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_float,
                ctypes.c_size_t,
            ]
            func.restype = ctypes.c_int
            
            # Benchmark
            size = 1024 * 1024  # 1M elements
            x_data = (ctypes.c_float * size)(*[random.uniform(-1, 1) for _ in range(size)])
            weight_data = (ctypes.c_float * 2048)(*[1.0] * 2048)
            out_data = (ctypes.c_float * size)()
            
            times = []
            for i in range(3):
                start = time.perf_counter()
                ret = func(x_data, weight_data, out_data, 1e-6, size)
                end = time.perf_counter()
                
                if ret == 0:
                    times.append((end - start) * 1000)
            
            if times:
                avg_ms = sum(times) / len(times)
                return {
                    'success': len(times),
                    'avg_ms': avg_ms,
                    'elements_per_sec': size / (avg_ms / 1000),
                }
            return {'error': 'Falha'}
            
        except Exception as e:
            return {'error': str(e)}

# ============================================================================
# PYTHON PURO
# ============================================================================

class PythonBenchmark:
    """Benchmark Python Puro."""
    
    def benchmark(self):
        """Benchmark Python puro."""
        try:
            random.seed(42)
            scale = 0.02
            hidden_size = 512
            vocab_size = 100
            num_layers = 2
            
            embed = [random.uniform(-scale, scale) for _ in range(vocab_size * hidden_size)]
            layers = [{'w': [random.uniform(-scale, scale) for _ in range(hidden_size * hidden_size)]} for _ in range(num_layers)]
            norm_w = [1.0] * hidden_size
            
            def rms_norm(x, weight):
                hs = len(weight)
                result = []
                for i in range(0, len(x), hs):
                    chunk = x[i:i+hs]
                    rms = math.sqrt(sum(v*v for v in chunk) / hs + 1e-6)
                    result.extend([v / rms * w for v, w in zip(chunk, weight)])
                return result
            
            def forward(x):
                hidden = embed[x * hidden_size:(x + 1) * hidden_size]
                for layer in layers:
                    hidden = rms_norm(hidden, norm_w)
                    out = [sum(hidden[j] * layer['w'][j * hidden_size + i] for j in range(hidden_size)) for i in range(hidden_size)]
                    hidden = [h + o for h, o in zip(hidden, out)]
                hidden = rms_norm(hidden, norm_w)
                logits = [sum(hidden[j] * embed[v * hidden_size + j] for j in range(hidden_size)) for v in range(vocab_size)]
                return logits.index(max(logits))
            
            # Benchmark
            start = time.perf_counter()
            tokens = [0]
            for _ in range(10):
                tokens.append(forward(tokens[-1]))
            end = time.perf_counter()
            
            elapsed = end - start
            tps = 10 / elapsed
            
            return {
                'success': 10,
                'tps': tps,
                'tokens_per_sec': tps,
            }
            
        except Exception as e:
            return {'error': str(e)}

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("BENCHMARK CONSOLIDADO - QWEN3-VL-2B-INSTRUCT")
    print("=" * 70)
    print()
    
    results = {}
    
    # 1. CUDA Flash Attention
    print("1. CUDA Flash Attention V1...")
    cuda_bench = CUDABenchmark()
    result = cuda_bench.benchmark()
    results['CUDA Flash Attention V1'] = result
    
    if 'error' in result:
        print(f"   [FAIL] {result['error']}")
    else:
        print(f"   [OK] {result['success']}/3 execuções")
        print(f"   TPS: {result['tps']:.3f}")
    print()
    
    # 2. Tensores C++
    print("2. Tensores C++...")
    cpp_bench = CppTensorBenchmark()
    result = cpp_bench.benchmark_rmsnorm()
    results['Tensores C++'] = result
    
    if 'error' in result:
        print(f"   [FAIL] {result['error']}")
    else:
        print(f"   [OK] {result['success']}/3 execuções")
        print(f"   Throughput: {result['elements_per_sec']/1e6:.2f} M elements/s")
    print()
    
    # 3. Python Puro
    print("3. Python Puro...")
    py_bench = PythonBenchmark()
    result = py_bench.benchmark()
    results['Python Puro'] = result
    
    if 'error' in result:
        print(f"   [FAIL] {result['error']}")
    else:
        print(f"   [OK] {result['success']} tokens")
        print(f"   TPS: {result['tps']:.3f}")
    print()
    
    # Resumo
    print("=" * 70)
    print("RESUMO FINAL")
    print("=" * 70)
    print()
    
    for name, result in results.items():
        status = "OK" if 'error' not in result else "FAIL"
        print(f"{name}: {status}")
        if 'tps' in result:
            print(f"  TPS: {result['tps']:.3f}")
        if 'tokens_per_sec' in result:
            if result['tokens_per_sec'] > 1e6:
                print(f"  Throughput: {result['tokens_per_sec']/1e6:.2f} M tokens/s")
            else:
                print(f"  Throughput: {result['tokens_per_sec']:.2f} tokens/s")
        if 'elements_per_sec' in result:
            print(f"  Throughput: {result['elements_per_sec']/1e6:.2f} M elements/s")
    
    print()
    print("=" * 70)
    
    total_success = sum(1 for r in results.values() if 'error' not in r)
    if total_success > 0:
        print(f"STATUS: ✅ {total_success}/{len(results)} benchmarks OK")
    else:
        print("STATUS: ❌ Nenhum benchmark completou")
    
    print("=" * 70)
    
    # Salvar
    result_file = os.path.join(os.path.dirname(__file__), 'qwen3_vl_2b_consolidated_result.txt')
    with open(result_file, 'w') as f:
        f.write("Qwen3-VL-2B-Instruct - Benchmark Consolidado\n")
        f.write("=" * 50 + "\n\n")
        for name, result in results.items():
            f.write(f"{name}:\n")
            if 'error' in result:
                f.write(f"  FAIL: {result['error']}\n")
            else:
                f.write(f"  OK\n")
                if 'tps' in result:
                    f.write(f"  TPS: {result['tps']:.3f}\n")
                if 'tokens_per_sec' in result:
                    f.write(f"  Throughput: {result['tokens_per_sec']:.2f} tokens/s\n")
                if 'elements_per_sec' in result:
                    f.write(f"  Throughput: {result['elements_per_sec']/1e6:.2f} M elements/s\n")
            f.write("\n")
    
    print(f"\nResultados salvos em: {result_file}")

if __name__ == '__main__':
    main()
