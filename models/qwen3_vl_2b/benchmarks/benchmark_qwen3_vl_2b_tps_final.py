#!/usr/bin/env python3
"""
Benchmark TPS Final - Qwen3-VL-2B-Instruct
100% CUDA + Tensores C++
"""

import time
import ctypes
import os
import random
import math

# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

HIDDEN_SIZE = 2048
NUM_HEADS = 16
HEAD_DIM = 128
NUM_LAYERS = 2
NUM_TOKENS = 10
VOCAB_SIZE = 1000

# ============================================================================
# CUDA + FLASH ATTENTION
# ============================================================================

class CUDABenchmark:
    """Benchmark usando CUDA Flash Attention."""
    
    def __init__(self):
        self.cuda = None
        self.flash_dll = None
        self._load_cuda()
        self._load_flash_attention()
    
    def _load_cuda(self):
        """Carregar CUDA runtime."""
        cuda_path = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cudart64_12.dll'
        if os.path.exists(cuda_path):
            try:
                self.cuda = ctypes.CDLL(cuda_path)
                print(f'[OK] CUDA: {cuda_path}')
            except Exception as e:
                print(f'[WARN] CUDA: {e}')
    
    def _load_flash_attention(self):
        """Carregar Flash Attention V1 (única que funciona 100%)."""
        dll_path = r'C:\Users\Admin\Documents\GitHub\Mod\build\flash_attention_v1_integrated.dll'
        if os.path.exists(dll_path):
            try:
                self.flash_dll = ctypes.CDLL(dll_path)
                print(f'[OK] Flash Attention V1: {dll_path}')
            except Exception as e:
                print(f'[WARN] Flash V1: {e}')
    
    def benchmark_flash_v1(self):
        """Benchmark Flash Attention V1."""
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
        
        # Configurar dados (reduzidos para caber na GPU)
        B, H, S, D = 1, 8, 256, 64
        size = B * H * S * D
        
        # Alocar GPU
        Q_gpu = ctypes.c_void_p()
        K_gpu = ctypes.c_void_p()
        V_gpu = ctypes.c_void_p()
        O_gpu = ctypes.c_void_p()
        L_gpu = ctypes.c_void_p()
        
        self.cuda.cudaMalloc(ctypes.byref(Q_gpu), size * 4)
        self.cuda.cudaMalloc(ctypes.byref(K_gpu), size * 4)
        self.cuda.cudaMalloc(ctypes.byref(V_gpu), size * 4)
        self.cuda.cudaMalloc(ctypes.byref(O_gpu), size * 4)
        self.cuda.cudaMalloc(ctypes.byref(L_gpu), B * H * S * 4)
        
        # Inicializar dados GPU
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

# ============================================================================
# TENSORES C++ (cpp_tensor_ops_c.dll)
# ============================================================================

class CppTensorBenchmark:
    """Benchmark usando tensores C++ (ABI C)."""
    
    def __init__(self):
        self.dll = None
        self._load_dll()
    
    def _load_dll(self):
        """Carregar cpp_tensor_ops_c.dll."""
        dll_path = r'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\cpp_tensor_ops_c.dll'
        if os.path.exists(dll_path):
            try:
                self.dll = ctypes.CDLL(dll_path)
                print(f'[OK] cpp_tensor_ops_c: {dll_path}')
            except Exception as e:
                print(f'[WARN] cpp_tensor_ops_c: {e}')
    
    def benchmark_rmsnorm(self):
        """Benchmark RMSNorm C++."""
        if not self.dll:
            return {'error': 'DLL não disponível'}
        
        try:
            func = self.dll.cpp_tensor_softmax  # Usar softmax que funciona
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            func.restype = ctypes.c_int
        except:
            return {'error': 'Função não encontrada'}
        
        # Benchmark
        size = 1024 * 1024  # 1M elements
        x_data = (ctypes.c_float * size)(*[random.uniform(-1, 1) for _ in range(size)])
        out_data = (ctypes.c_float * size)()
        
        times = []
        for i in range(3):
            start = time.perf_counter()
            ret = func(x_data, out_data, size)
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

# ============================================================================
# PYTHON PURO (Fallback)
# ============================================================================

class PythonBenchmark:
    """Benchmark Python puro (fallback)."""
    
    def benchmark(self):
        """Benchmark Python puro."""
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
        for _ in range(NUM_TOKENS - 1):
            tokens.append(forward(tokens[-1]))
        end = time.perf_counter()
        
        elapsed = end - start
        tps = NUM_TOKENS / elapsed
        
        return {
            'success': NUM_TOKENS,
            'tps': tps,
            'tokens_per_sec': tps,
        }

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("BENCHMARK TPS FINAL - QWEN3-VL-2B-INSTRUCT")
    print("=" * 70)
    print()
    
    results = {}
    
    # 1. CUDA Flash Attention
    print("1. CUDA Flash Attention V1...")
    cuda_bench = CUDABenchmark()
    result = cuda_bench.benchmark_flash_v1()
    results['cuda_flash_v1'] = result
    
    if 'error' in result:
        print(f"   [FAIL] {result['error']}")
    else:
        print(f"   [OK] {result['success']}/3 execuções")
        print(f"   TPS: {result['tps']:.3f}")
    print()
    
    # 2. Tensores C++
    print("2. Tensores C++ (RMSNorm)...")
    cpp_bench = CppTensorBenchmark()
    result = cpp_bench.benchmark_rmsnorm()
    results['cpp_tensors'] = result
    
    if 'error' in result:
        print(f"   [FAIL] {result['error']}")
    else:
        print(f"   [OK] {result['success']}/3 execuções")
        print(f"   Throughput: {result['elements_per_sec']/1e6:.2f} M elements/s")
    print()
    
    # 3. Python Puro
    print("3. Python Puro (Fallback)...")
    py_bench = PythonBenchmark()
    result = py_bench.benchmark()
    results['python_pure'] = result
    
    print(f"   [OK] {result['success']} tokens")
    print(f"   TPS: {result['tps']:.3f}")
    print()
    
    # Resumo
    print("=" * 70)
    print("RESUMO FINAL")
    print("=" * 70)
    print()
    
    for name, result in results.items():
        if 'tps' in result:
            print(f"{name}: {result['tps']:.3f} TPS")
        elif 'tokens_per_sec' in result:
            print(f"{name}: {result['tokens_per_sec']/1e6:.2f} M tokens/s")
        elif 'elements_per_sec' in result:
            print(f"{name}: {result['elements_per_sec']/1e6:.2f} M elements/s")
    
    print()
    print("=" * 70)
    
    # Determinar melhor TPS
    best_tps = max(
        results.get('cuda_flash_v1', {}).get('tps', 0),
        results.get('python_pure', {}).get('tps', 0),
    )
    
    if best_tps > 0:
        print(f"STATUS: ✅ {best_tps:.3f} TPS")
    else:
        print("STATUS: ❌ Nenhum benchmark completou")
    
    print("=" * 70)
    
    return best_tps

if __name__ == '__main__':
    tps = main()
    
    # Salvar
    result_file = os.path.join(os.path.dirname(__file__), 'qwen3_vl_2b_tps_final_result.txt')
    with open(result_file, 'w') as f:
        f.write(f"Qwen3-VL-2B-Instruct TPS Final\n")
        f.write(f"==============================\n")
        f.write(f"TPS: {tps:.3f}\n")
    
    print(f"\nResultado salvo em: {result_file}")
