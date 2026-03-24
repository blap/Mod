#!/usr/bin/env python
"""
Profile create_layers() - Identificar gargalo
"""

from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
import cProfile
import io
import os
import pstats
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

log_path = "profile_layers.log"
log_file = open(log_path, "w", encoding="utf-8", buffering=1)


def log(msg):
    log_file.write(msg + "\n")
    log_file.flush()
    print(msg)


log("=" * 70)
log("PROFILE create_layers()")
log("=" * 70)


config = Qwen3VL2BConfig()
log("Config OK")

# Profile create_layers com 4 camadas
log("\n[Profile] create_layers com 4 camadas")
config.text_config.num_hidden_layers = 4


def create_layers_profiled():
    from inference_pio.models.qwen3_vl_2b.model_components import create_layers

    layers, gpu_layers = create_layers(config, device="cpu", gpu_layers=0, skip_init=True)
    return layers, gpu_layers


# Run profiler
pr = cProfile.Profile()
pr.enable()

start = time.time()
layers, gpu_layers = create_layers_profiled()
elapsed = time.time() - start

pr.disable()

log(f"  Created {len(layers)} layers em {elapsed:.2f}s")
log(f"  gpu_layers: {gpu_layers}")

# Print profile stats
log("\n[Profile Stats] Top 20 functions:")
s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
ps.print_stats(20)
log(s.getvalue())

log_file.close()
log(f"\nLOG: {log_path}")
