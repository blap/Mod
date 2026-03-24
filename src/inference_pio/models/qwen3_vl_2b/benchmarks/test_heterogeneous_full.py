#!/usr/bin/env python3
"""
Teste completo do Pipeline Heterogêneo com forward pass e monitoramento de VRAM.
"""

from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator
import os
import sys
import time

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "H:/Qwen3-VL-2B-Instruct")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

print("=" * 70)
print("TESTE COMPLETO PIPELINE HETEROGENEO")
print("=" * 70)
print(f"Model path: {MODEL_PATH}")
print()


def get_vram_usage_mb():
    """Obter VRAM usada em MB via nvidia-smi."""
    try:
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split("\n")
            total_used = sum(int(line.strip()) for line in lines if line.strip())
            return float(total_used)
    except Exception as e:
        print(f"Erro ao ler VRAM usage: {e}")
    return 0.0


print("Inicializando generator...")
vram_before = get_vram_usage_mb()
print(f"VRAM antes: {vram_before:.0f} MB")

start = time.time()
generator = Qwen3VLGenerator(MODEL_PATH, device="auto", max_new_tokens=10)
init_time = time.time() - start

vram_after_init = get_vram_usage_mb()
print(f"VRAM após init: {vram_after_init:.0f} MB")
print(f"VRAM usada: {vram_after_init - vram_before:.0f} MB")
print(f"Tempo de init: {init_time:.2f}s")
print()

print("=" * 70)
print("STATUS DO GENERATOR")
print("=" * 70)
print(f"Device: {generator.device}")
print(f"use_heterogeneous: {generator.use_heterogeneous}")
print()

if generator.use_heterogeneous:
    config = generator.heterogeneous_config
    print("HETEROGENEOUS CONFIG:")
    print(f"  total_layers: {config['total_layers']}")
    print(f"  gpu_start: {config['gpu_start']}")
    print(f"  gpu_end: {config['gpu_end']}")
    print(f"  gpu_layers: {config['gpu_layers']}")
    print(f"  cpu_layers_after: {config['cpu_layers_after']}")
    print()
else:
    print("NAO HETEROGENEO - CPU ONLY")
    print()

print("=" * 70)
print("TESTE DE GENERATION")
print("=" * 70)

test_prompt = "Hello, how are you?"
print(f"Prompt: {test_prompt}")
print()

# Testar generation
vram_before_gen = get_vram_usage_mb()
start = time.time()

try:
    output = generator.generate(test_prompt, max_new_tokens=10)
    gen_time = time.time() - start
    vram_after_gen = get_vram_usage_mb()

    print(f"Output: {output}")
    print()
    print(f"Tempo de generation: {gen_time:.2f}s")
    print("Tokens gerados: 10")
    print(f"Tokens/sec: {10 / gen_time:.2f}")
    print(f"VRAM antes gen: {vram_before_gen:.0f} MB")
    print(f"VRAM após gen: {vram_after_gen:.0f} MB")
    print(f"VRAM delta: {vram_after_gen - vram_before_gen:.0f} MB")
    print()

    # Verificar se houve logs de VRAM
    print("=" * 70)
    print("RESULTADO")
    print("=" * 70)

    if generator.use_heterogeneous:
        print("OK Pipeline heterogêneo FUNCIONOU!")
        print(f"  - VRAM usada: {vram_after_init - vram_before:.0f} MB")
        print(f"  - GPU layers: {config['gpu_start']}-{config['gpu_end']}")
        print(f"  - CPU layers: {config['gpu_end'] + 1}-{config['total_layers'] - 1}")
    else:
        print("✗ Pipeline heterogêneo FALHOU - usando CPU only")

except Exception as e:
    print(f"ERRO na generation: {e}")
    import traceback

    traceback.print_exc()

print()
print("Teste completo finalizado.")
