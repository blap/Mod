"""
Collect Real Model Data from H:/Qwen3-VL-2B-Instruct
"""

from inference_pio.models.qwen3_vl_2b.model import Qwen3VL2BModel
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
import os
import sys
import time

# Ajustar path para encontrar o package (4 niveis acima: scripts -> qwen3_vl_2b -> models -> inference_pio -> src)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))


MODEL_PATH = "H:/Qwen3-VL-2B-Instruct"

print("=" * 80)
print("COLETANDO DADOS REAIS DO MODELO QWEN3-VL-2B")
print("=" * 80)

# Validateste model path
print(f"\nModel Path: {MODEL_PATH}")
print(f"Path exists: {os.path.exists(MODEL_PATH)}")

# Check weights file
weights_path = os.path.join(MODEL_PATH, "model.safetensors")
print(f"Weights file exists: {os.path.exists(weights_path)}")
if os.path.exists(weights_path):
    size_gb = os.path.getsize(weights_path) / (1024**3)
    print(f"Weights file size: {size_gb:.2f} GB")

# Check config file
config_path = os.path.join(MODEL_PATH, "config.json")
print(f"Config file exists: {os.path.exists(config_path)}")

# Create model architecture
print("\nCreatesndo arquitetura do modelo...")
start = time.time()
config = Qwen3VL2BConfig()
model = Qwen3VL2BModel(config, device="cpu", skip_weight_init=True, skip_vision=False)
creation_time = time.time() - start

print(f"Tempo de createscao: {creation_time:.2f}s")

# Count parameters
num_params = sum(p.size for p in model.parameters() if p is not None)
weights_size_gb = (num_params * 4) / (1024**3)
num_tensors = sum(1 for p in model.parameters() if p is not None)

print("\nMetricas do Modelo:")
print("  Nome: Qwen3-VL-2B-Instruct")
print(f"  Parametros totais: {num_params:,}")
print(f"  Tamanho dos pesos: {weights_size_gb:.2f} GB")
print(f"  Numero de tensores: {num_tensors}")
print("  Device: CPU")
print(f"  Hidden size: {config.hidden_size}")
print(f"  Num layers: {config.num_hidden_layers}")
print(f"  Num attention heads: {config.num_attention_heads}")
print(f"  Vocab size: {config.vocab_size}")
print("=" * 80)
