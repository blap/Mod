#!/usr/bin/env python3
"""Teste isolado do SwiGLU MLP."""

import ctypes
import os
import sys

# Adicionar caminho
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from inference_pio.core.engine.backend import Tensor

print("Testing SwiGLU MLP...")

# Criar tensores pequenos para teste
batch_size = 1
seq_len = 1
hidden_size = 128  # Pequeno para teste
intermediate_size = 256

print(f"Creating tensors: hidden={hidden_size}, intermediate={intermediate_size}")

# Usar lista Python nativa em vez de numpy
x_data = [float(i * 0.01) for i in range(batch_size * seq_len * hidden_size)]
x = Tensor([batch_size, seq_len, hidden_size])
x.load(x_data)
print(f"[OK] Input tensor created: {x.shape}")

gate_data = [float(i * 0.01) for i in range(batch_size * seq_len * intermediate_size)]
gate = Tensor([batch_size * seq_len, intermediate_size])
gate.load(gate_data)
print(f"[OK] Gate tensor created: {gate.shape}")

up_data = [float(i * 0.01) for i in range(batch_size * seq_len * intermediate_size)]
up = Tensor([batch_size * seq_len, intermediate_size])
up.load(up_data)
print(f"[OK] Up tensor created: {up.shape}")

down_data = [float(i * 0.01) for i in range(intermediate_size * hidden_size)]
down = Tensor([intermediate_size, hidden_size])
down.load(down_data)
print(f"[OK] Down tensor created: {down.shape}")

# Chamar SwiGLU
print("\nCalling qwen3_swiglu_mlp_forward_tensor...")
try:
    from inference_pio.plugins.common.swiglu_tensor_direct_wrapper import qwen3_swiglu_mlp_forward_tensor
    
    output = qwen3_swiglu_mlp_forward_tensor(gate, up, down, x)
    print(f"[OK] SwiGLU MLP OK: output shape = {output.shape}")
    print("\n[SUCCESS] All tests passed!")
except Exception as e:
    print(f"[FAIL] Exception: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
