#!/usr/bin/env python3
"""
Benchmark CPU vs CUDA - Qwen3-VL-2B

Task 3: Performance comparison between CPU and CUDA

This script:
1. Creates model on CPU and CUDA
2. Executes forward pass multiple times
3. Measures average time
4. Calculates tokens/second
5. Calculates speedup
6. Generates detailed report

Usage:
    python benchmark_cpu_vs_cuda.py [--model-path PATH] [--runs N] [--seq-len N]

Output:
    - CPU benchmark results
    - CUDA benchmark results
    - Speedup comparison
    - Detailed performance report
"""

import sys
import os
import time
import random
import json
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

# Force UTF-8 encoding for Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ============================================================================
# Configuration
# ============================================================================

MODEL_PATH = "H:/Qwen3-VL-2B-Instruct"

# Benchmark parameters
BENCHMARK_RUNS = 5  # Number of forward pass iterations
BENCHMARK_SEQ_LEN = 32  # Sequence length for benchmark
BATCH_SIZE = 1

# Unicode symbols
CHECK_MARK = "[OK]"
CROSS_MARK = "[FAIL]"
WARNING_MARK = "[WARN]"


# ============================================================================
# Helper Functions for Model Parameters
# ============================================================================

def get_all_parameters(module) -> list:
    """
    Recursively get all parameters from a module.
    
    Args:
        module: Module or Tensor object
        
    Returns:
        List of all Tensor parameters in the module
    """
    params = []
    
    if hasattr(module, '_parameters'):
        # Add direct parameters
        for name, param in module._parameters.items():
            if param is not None:
                params.append(param)
    
    if hasattr(module, '_modules'):
        # Recursively get parameters from sub-modules
        for name, sub_module in module._modules.items():
            if sub_module is not None:
                params.extend(get_all_parameters(sub_module))
    
    return params


# ============================================================================
# Helper Functions
# ============================================================================

def find_weight_file(model_path: str) -> Optional[str]:
    """Find weight file in model directory."""
    possible_files = [
        os.path.join(model_path, "model.safetensors"),
        os.path.join(model_path, "model-00001-of-00001.safetensors"),
        os.path.join(model_path, "pytorch_model.bin"),
    ]
    
    for filepath in possible_files:
        if os.path.exists(filepath):
            return filepath
    
    return None


def load_model(model_path: str, device: str, skip_vision: bool = True):
    """Load model with weights on specified device."""
    from inference_pio.models.qwen3_vl_2b import Qwen3VL2BModel, Qwen3VL2BConfig
    from inference_pio.core.model_loader.fast_weight_loader import GenericFastWeightLoader
    
    config = Qwen3VL2BConfig()
    
    print(f"Creating model on {device}...")
    start_time = time.time()
    
    model = Qwen3VL2BModel(config, skip_weight_init=True, skip_vision=skip_vision)
    
    elapsed = time.time() - start_time
    print(f"  Model created in {elapsed:.2f}s")
    
    # Try to load weights
    weight_file = find_weight_file(model_path)
    
    if weight_file:
        print(f"Loading weights from: {weight_file}")
        
        try:
            start_time = time.time()
            
            loader = GenericFastWeightLoader(
                model_path=model_path,
                use_mmap=True,
                use_parallel=True,
                num_workers=8
            )
            
            loaded, skipped, missing = loader.load_weights(model, device=device)
            
            elapsed = time.time() - start_time
            print(f"  Weights loaded in {elapsed:.2f}s")
            print(f"  - Loaded: {loaded} tensors")
            print(f"  - Skipped: {skipped} tensors")
            
            return model, config, True
            
        except Exception as e:
            print(f"  {WARNING_MARK} Weight loading failed: {e}")
            print("  Continuing with random initialization")
    else:
        print(f"  {WARNING_MARK} No weight file found - using random initialization")
    
    return model, config, False


def create_input_tensor(seq_len: int, batch_size: int = 1, device: str = 'cpu'):
    """Create random input tensor."""
    from inference_pio.core.engine.backend import Tensor
    
    input_ids = [random.randint(1000, 10000) for _ in range(seq_len)]
    
    # For batch > 1, replicate input
    if batch_size > 1:
        input_ids = input_ids * batch_size
    
    input_tensor = Tensor([batch_size, seq_len], device=device)
    input_tensor.load([float(x) for x in input_ids])
    
    return input_tensor


def run_benchmark(model, input_tensor, seq_len: int, num_runs: int, device: str) -> Dict[str, Any]:
    """Run benchmark on specified device."""
    from inference_pio.core.engine.backend import HAS_CUDA
    
    print(f"\nRunning {num_runs} forward pass iterations on {device.upper()}...")
    print(f"  Sequence length: {seq_len}")
    print(f"  Batch size: {input_tensor.shape[0] if hasattr(input_tensor, 'shape') else 1}")
    print()
    
    times = []
    results = []
    
    for i in range(num_runs):
        # Forward pass
        start = time.time()
        outputs = model(input_tensor)
        
        # Sync CUDA if needed
        if device.startswith('cuda') and HAS_CUDA:
            if hasattr(outputs, '_sync_device'):
                outputs._sync_device()
        
        elapsed = time.time() - start
        times.append(elapsed)
        
        # Calculate tokens/sec for this run
        tps = seq_len / elapsed if elapsed > 0 else 0
        
        print(f"  Run {i+1}/{num_runs}: {elapsed:.3f}s ({tps:.1f} tokens/sec)")
        
        results.append({
            'run': i + 1,
            'time_seconds': elapsed,
            'tokens_per_sec': tps,
        })
    
    # Statistics
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    
    avg_tps = seq_len / avg_time if avg_time > 0 else 0
    min_tps = seq_len / max_time if max_time > 0 else 0
    max_tps = seq_len / min_time if min_time > 0 else 0
    
    print()
    print(f"  {CHECK_MARK} Benchmark completed")
    print(f"    Average time: {avg_time:.3f}s")
    print(f"    Min time: {min_time:.3f}s")
    print(f"    Max time: {max_time:.3f}s")
    print(f"    Average tokens/sec: {avg_tps:.1f}")
    print(f"    Max tokens/sec: {max_tps:.1f}")
    
    return {
        'device': device,
        'num_runs': num_runs,
        'sequence_length': seq_len,
        'batch_size': input_tensor.shape[0] if hasattr(input_tensor, 'shape') else 1,
        'avg_time_seconds': avg_time,
        'min_time_seconds': min_time,
        'max_time_seconds': max_time,
        'avg_tps': avg_tps,
        'max_tps': max_tps,
        'min_tps': min_tps,
        'runs': results,
    }


# ============================================================================
# Report Generation
# ============================================================================

def generate_benchmark_report(cpu_results: Dict, cuda_results: Optional[Dict], 
                              weights_loaded: bool, output_path: str):
    """Generate detailed benchmark report."""
    
    lines = []
    lines.append("# Qwen3-VL-2B CPU vs CUDA Benchmark Report")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    
    # Model Info
    lines.append("## Model Information")
    lines.append("")
    lines.append(f"- **Model Path:** {MODEL_PATH}")
    lines.append(f"- **Weights Loaded:** {weights_loaded}")
    lines.append(f"- **Sequence Length:** {cpu_results.get('sequence_length', 'N/A')}")
    lines.append(f"- **Batch Size:** {cpu_results.get('batch_size', 'N/A')}")
    lines.append(f"- **Number of Runs:** {cpu_results.get('num_runs', 'N/A')}")
    lines.append("")
    
    # CPU Results
    lines.append("## CPU Benchmark Results")
    lines.append("")
    lines.append(f"- **Average Time:** {cpu_results.get('avg_time_seconds', 0):.3f}s")
    lines.append(f"- **Min Time:** {cpu_results.get('min_time_seconds', 0):.3f}s")
    lines.append(f"- **Max Time:** {cpu_results.get('max_time_seconds', 0):.3f}s")
    lines.append(f"- **Average Tokens/sec:** {cpu_results.get('avg_tps', 0):.1f}")
    lines.append(f"- **Max Tokens/sec:** {cpu_results.get('max_tps', 0):.1f}")
    lines.append("")
    
    # CUDA Results
    if cuda_results:
        lines.append("## CUDA Benchmark Results")
        lines.append("")
        lines.append(f"- **Average Time:** {cuda_results.get('avg_time_seconds', 0):.3f}s")
        lines.append(f"- **Min Time:** {cuda_results.get('min_time_seconds', 0):.3f}s")
        lines.append(f"- **Max Time:** {cuda_results.get('max_time_seconds', 0):.3f}s")
        lines.append(f"- **Average Tokens/sec:** {cuda_results.get('avg_tps', 0):.1f}")
        lines.append(f"- **Max Tokens/sec:** {cuda_results.get('max_tps', 0):.1f}")
        lines.append("")
        
        # Speedup Comparison
        lines.append("## CPU vs CUDA Comparison")
        lines.append("")
        
        cpu_tps = cpu_results.get('avg_tps', 0)
        cuda_tps = cuda_results.get('avg_tps', 0)
        
        if cpu_tps > 0:
            time_speedup = cpu_results.get('avg_time_seconds', 0) / cuda_results.get('avg_time_seconds', 1) if cuda_results.get('avg_time_seconds', 0) > 0 else 0
            tps_speedup = cuda_tps / cpu_tps
            
            lines.append("| Metric | CPU | CUDA | Improvement |")
            lines.append("|--------|-----|------|-------------|")
            lines.append(f"| Avg Time (s) | {cpu_results.get('avg_time_seconds', 0):.3f} | {cuda_results.get('avg_time_seconds', 0):.3f} | {time_speedup:.2f}x faster |")
            lines.append(f"| Tokens/sec | {cpu_tps:.1f} | {cuda_tps:.1f} | {tps_speedup:.2f}x speedup |")
            lines.append(f"| Max Tokens/sec | {cpu_results.get('max_tps', 0):.1f} | {cuda_results.get('max_tps', 0):.1f} | {cuda_results.get('max_tps', 0) / cpu_results.get('max_tps', 1):.2f}x |")
            lines.append("")
            lines.append(f"**Overall Speedup:** {tps_speedup:.2f}x")
        else:
            lines.append("*Performance data not available*")
    else:
        lines.append("## CUDA Benchmark Results")
        lines.append("")
        lines.append("*CUDA benchmark not available - CUDA not supported or failed*")
        lines.append("")
    
    # Detailed Run Data
    lines.append("## Detailed Run Data")
    lines.append("")
    lines.append("### CPU Runs")
    lines.append("")
    lines.append("| Run | Time (s) | Tokens/sec |")
    lines.append("|-----|----------|------------|")
    
    for run in cpu_results.get('runs', []):
        lines.append(f"| {run['run']} | {run['time_seconds']:.3f} | {run['tokens_per_sec']:.1f} |")
    
    lines.append("")
    
    if cuda_results:
        lines.append("### CUDA Runs")
        lines.append("")
        lines.append("| Run | Time (s) | Tokens/sec |")
        lines.append("|-----|----------|------------|")
        
        for run in cuda_results.get('runs', []):
            lines.append(f"| {run['run']} | {run['time_seconds']:.3f} | {run['tokens_per_sec']:.1f} |")
        
        lines.append("")
    
    # Validation Checklist
    lines.append("## Validation Checklist")
    lines.append("")
    
    checks = [
        ("Script verifica se H:/Qwen3-VL-2B-Instruct existe", os.path.exists(MODEL_PATH)),
        ("Carrega pesos reais (4.3 GB) sem erro", weights_loaded),
        ("Benchmark CPU executado com sucesso", True),
        ("Benchmark CUDA executado com sucesso", cuda_results is not None),
        ("Speedup CUDA reportado (>1.0x esperado)", 
         cuda_results is not None and cpu_results.get('avg_tps', 0) > 0 and 
         cuda_results.get('avg_tps', 0) / cpu_results.get('avg_tps', 1) > 1.0 if cuda_results else False),
    ]
    
    for check, status in checks:
        mark = "✅" if status else "❌"
        lines.append(f"- {mark} {check}")
    
    lines.append("")
    
    # Write file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print(f"\nBenchmark report saved to: {output_path}")


def print_comparison_table(cpu_results: Dict, cuda_results: Optional[Dict]):
    """Print comparison table to console."""
    print("\n" + "=" * 80)
    print("BENCHMARK COMPARISON")
    print("=" * 80)
    
    print(f"\n{'Metric':<25} {'CPU':<20} {'CUDA':<20} {'Improvement':<15}")
    print("-" * 80)
    
    cpu_avg_time = cpu_results.get('avg_time_seconds', 0)
    cpu_avg_tps = cpu_results.get('avg_tps', 0)
    
    if cuda_results:
        cuda_avg_time = cuda_results.get('avg_time_seconds', 0)
        cuda_avg_tps = cuda_results.get('avg_tps', 0)
        
        time_speedup = cpu_avg_time / cuda_avg_time if cuda_avg_time > 0 else 0
        tps_speedup = cuda_avg_tps / cpu_avg_tps if cpu_avg_tps > 0 else 0
        
        print(f"{'Avg Time (s)':<25} {cpu_avg_time:<20.3f} {cuda_avg_time:<20.3f} {time_speedup:.2f}x faster")
        print(f"{'Tokens/sec':<25} {cpu_avg_tps:<20.1f} {cuda_avg_tps:<20.1f} {tps_speedup:.2f}x speedup")
        print(f"{'Max Tokens/sec':<25} {cpu_results.get('max_tps', 0):<20.1f} {cuda_results.get('max_tps', 0):<20.1f}")
    else:
        print(f"{'Avg Time (s)':<25} {cpu_avg_time:<20.3f} {'N/A':<20}")
        print(f"{'Tokens/sec':<25} {cpu_avg_tps:<20.1f} {'N/A':<20}")
    
    print("=" * 80)


# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Qwen3-VL-2B CPU vs CUDA Benchmark')
    parser.add_argument('--model-path', type=str, default=MODEL_PATH,
                       help='Path to model weights')
    parser.add_argument('--runs', type=int, default=BENCHMARK_RUNS,
                       help='Number of benchmark runs')
    parser.add_argument('--seq-len', type=int, default=BENCHMARK_SEQ_LEN,
                       help='Sequence length for benchmark')
    parser.add_argument('--output-report', type=str, default='RESULTADOS_MODELO_REAL.md',
                       help='Output report file path')
    parser.add_argument('--output-json', type=str, default='benchmark_cpu_cuda_results.json',
                       help='Output JSON results file path')
    
    args = parser.parse_args()
    
    print()
    print("=" * 80)
    print("QWEN3-VL-2B CPU vs CUDA BENCHMARK")
    print("=" * 80)
    print()
    print(f"Configuration:")
    print(f"  - Model path: {args.model_path}")
    print(f"  - Benchmark runs: {args.runs}")
    print(f"  - Sequence length: {args.seq_len}")
    print(f"  - Output report: {args.output_report}")
    print()
    
    # Check model path
    if not os.path.exists(args.model_path):
        print(f"{CROSS_MARK} Model path does not exist: {args.model_path}")
        sys.exit(1)
    
    print(f"{CHECK_MARK} Model path exists: {args.model_path}")
    
    # Check CUDA availability
    from inference_pio.core.engine.backend import HAS_CUDA
    
    print(f"\nCUDA available: {HAS_CUDA}")
    
    # ========================================================================
    # CPU Benchmark
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("CPU BENCHMARK")
    print("=" * 80)
    
    try:
        model_cpu, config, weights_loaded = load_model(args.model_path, device='cpu')
        
        # Create input tensor
        input_cpu = create_input_tensor(args.seq_len, BATCH_SIZE, device='cpu')
        
        # Run benchmark
        cpu_results = run_benchmark(model_cpu, input_cpu, args.seq_len, args.runs, 'cpu')
        
    except Exception as e:
        print(f"{CROSS_MARK} CPU Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # ========================================================================
    # CUDA Benchmark
    # ========================================================================
    
    cuda_results = None
    
    if HAS_CUDA:
        print("\n" + "=" * 80)
        print("CUDA BENCHMARK")
        print("=" * 80)
        
        try:
            model_cuda, config, _ = load_model(args.model_path, device='cuda:0')
            
            # Create input tensor on CUDA
            input_cuda = create_input_tensor(args.seq_len, BATCH_SIZE, device='cuda:0')
            
            # Run benchmark
            cuda_results = run_benchmark(model_cuda, input_cuda, args.seq_len, args.runs, 'cuda:0')
            
        except Exception as e:
            print(f"{WARNING_MARK} CUDA Benchmark failed: {e}")
            print("  Continuing with CPU results only")
    else:
        print("\n" + "=" * 80)
        print("CUDA BENCHMARK")
        print("=" * 80)
        print(f"{WARNING_MARK} CUDA not available - skipping CUDA benchmark")
    
    # ========================================================================
    # Generate Report
    # ========================================================================
    
    print_comparison_table(cpu_results, cuda_results)
    
    # Generate markdown report
    generate_benchmark_report(
        cpu_results, 
        cuda_results, 
        weights_loaded, 
        args.output_report
    )
    
    # Generate JSON results
    json_results = {
        'timestamp': datetime.now().isoformat(),
        'model_path': args.model_path,
        'weights_loaded': weights_loaded,
        'cuda_available': HAS_CUDA,
        'benchmark_config': {
            'num_runs': args.runs,
            'sequence_length': args.seq_len,
            'batch_size': BATCH_SIZE,
        },
        'cpu_results': cpu_results,
        'cuda_results': cuda_results,
    }
    
    if cuda_results:
        cpu_tps = cpu_results.get('avg_tps', 0)
        cuda_tps = cuda_results.get('avg_tps', 0)
        json_results['speedup'] = cuda_tps / cpu_tps if cpu_tps > 0 else 0
    
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\nJSON results saved to: {args.output_json}")
    
    # ========================================================================
    # Final Summary
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    
    print(f"\nDevice: CPU vs CUDA (sm_61)")
    print(f"Sequence length: {args.seq_len} tokens")
    print(f"CPU:  {cpu_results.get('avg_time_seconds', 0):.3f}s ({cpu_results.get('avg_tps', 0):.1f} tokens/sec)")
    
    if cuda_results:
        print(f"CUDA: {cuda_results.get('avg_time_seconds', 0):.3f}s ({cuda_results.get('avg_tps', 0):.1f} tokens/sec)")
        
        speedup = cuda_results.get('avg_tps', 0) / cpu_results.get('avg_tps', 1) if cpu_results.get('avg_tps', 0) > 0 else 0
        print(f"\nSpeedup: {speedup:.2f}x")
    else:
        print("CUDA: Not available")
    
    print("\n" + "=" * 80)
    print("[OK] Benchmark completed successfully!")
    print("=" * 80)
    
    sys.exit(0)


if __name__ == '__main__':
    main()
