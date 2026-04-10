"""
Benchmark: C implementation vs Python transformers.
Measures tokens/sec for vision encoding and text generation.

Usage: python scripts/benchmark_performance.py
"""
import time
import json
import sys
from pathlib import Path

def benchmark_python(model_path="H:/GLM-OCR", num_runs=3):
    """Benchmark Python transformers implementation."""
    print("="*60)
    print("Benchmarking Python (transformers)")
    print("="*60)
    
    try:
        from transformers import AutoProcessor, AutoModelForImageTextToText
        from PIL import Image
        import torch
        
        print(f"Loading model from {model_path}...")
        processor = AutoProcessor.from_pretrained(model_path)
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="cpu"
        )
        model.eval()
        
        # Create dummy image
        dummy_image = Image.new('RGB', (336, 336), color='white')
        
        # Prepare inputs
        messages = [{"role": "user", "content": [
            {"type": "image", "image": dummy_image},
            {"type": "text", "text": "Text Recognition:"}
        ]}]
        
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt"
        )
        
        prompt_len = inputs["input_ids"].shape[1]
        print(f"Prompt length: {prompt_len} tokens")
        
        # Benchmark vision encoder
        print("\nVision Encoder:")
        times_vision = []
        with torch.no_grad():
            for i in range(num_runs):
                start = time.time()
                outputs = model.model.visual(inputs.get("pixel_values"))
                elapsed = time.time() - start
                times_vision.append(elapsed)
                print(f"  Run {i+1}: {elapsed:.3f}s")
        
        avg_vision = sum(times_vision) / len(times_vision)
        print(f"  Average: {avg_vision:.3f}s")
        
        # Benchmark text generation (10 tokens)
        print("\nText Generation (10 tokens):")
        max_tokens = 10
        times_gen = []
        with torch.no_grad():
            for i in range(num_runs):
                start = time.time()
                outputs = model.generate(
                    **inputs, max_new_tokens=max_tokens, do_sample=False
                )
                elapsed = time.time() - start
                times_gen.append(elapsed)
                gen_tokens = outputs.shape[1] - prompt_len
                print(f"  Run {i+1}: {elapsed:.3f}s ({gen_tokens} tokens)")
        
        avg_gen = sum(times_gen) / len(times_gen)
        tokens_per_sec = max_tokens / avg_gen
        print(f"  Average: {avg_gen:.3f}s")
        print(f"  Throughput: {tokens_per_sec:.2f} tokens/sec")
        
        return {
            "vision_encoder_avg_s": avg_vision,
            "text_gen_avg_s": avg_gen,
            "text_tokens_per_sec": tokens_per_sec,
            "prompt_tokens": prompt_len
        }
        
    except Exception as e:
        print(f"\n✗ Python benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def benchmark_c(cli_path="inferencepio/build/Debug/inferencepio.exe", num_runs=3):
    """Benchmark C implementation."""
    print("\n" + "="*60)
    print("Benchmarking C Implementation")
    print("="*60)
    
    # Check if CLI exists
    if not Path(cli_path).exists():
        print(f"✗ CLI not found: {cli_path}")
        return None
    
    print(f"CLI: {cli_path}")
    print(f"Runs: {num_runs}")
    print("(Note: C implementation uses character-level tokenization)")
    print("     Full BPE tokenizer pending implementation")
    
    # Placeholder - actual benchmark requires complete implementation
    return {
        "status": "pending",
        "note": "Complete BPE tokenizer needed for accurate benchmark"
    }

def main():
    print("\n" + "="*60)
    print("  GLM-OCR Performance Benchmark")
    print("="*60 + "\n")
    
    # Benchmark Python
    py_results = benchmark_python(num_runs=3)
    
    # Benchmark C
    c_results = benchmark_c(num_runs=3)
    
    # Summary
    print("\n" + "="*60)
    print("  BENCHMARK SUMMARY")
    print("="*60)
    
    if py_results:
        print(f"\nPython (transformers):")
        print(f"  Vision encoder: {py_results['vision_encoder_avg_s']:.3f}s")
        print(f"  Text generation: {py_results['text_gen_avg_s']:.3f}s")
        print(f"  Throughput: {py_results['text_tokens_per_sec']:.2f} tokens/sec")
    
    if c_results and c_results.get("status") != "pending":
        print(f"\nC implementation:")
        print(f"  Vision encoder: {c_results.get('vision_encoder_avg_s', 'N/A')}s")
        print(f"  Text generation: {c_results.get('text_gen_avg_s', 'N/A')}s")
        print(f"  Throughput: {c_results.get('text_tokens_per_sec', 'N/A')} tokens/sec")
        
        # Compare
        if py_results and c_results.get('text_tokens_per_sec'):
            speedup = c_results['text_tokens_per_sec'] / py_results['text_tokens_per_sec']
            print(f"\nSpeedup (C vs Python): {speedup:.2f}x")
    else:
        print(f"\nC implementation: Pending (BPE tokenizer needed)")
    
    print("\n" + "="*60)
    
    # Save results
    results = {"python": py_results, "c": c_results}
    with open("validation/benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to validation/benchmark_results.json")

if __name__ == "__main__":
    main()
