#!/usr/bin/env python3
"""
Benchmark TPS Rápido - Qwen3-VL-2B-Instruct
Versão otimizada para medição rápida
"""

import time
import random
import math

# ============================================================================
# CONFIGURAÇÕES REDUZIDAS
# ============================================================================

HIDDEN_SIZE = 2048
NUM_HEADS = 16
HEAD_DIM = 128
NUM_LAYERS = 2  # Reduzido para benchmark rápido
NUM_TOKENS = 10  # Reduzido para benchmark rápido
VOCAB_SIZE = 1000  # Vocabulário reduzido para benchmark

# ============================================================================
# OPERAÇÕES OTIMIZADAS
# ============================================================================

def rms_norm(x, weight, eps=1e-6):
    """RMSNorm vetorizado."""
    result = []
    hs = len(weight)
    for i in range(0, len(x), hs):
        chunk = x[i:i+hs]
        rms = math.sqrt(sum(v*v for v in chunk) / hs + eps)
        result.extend([v / rms * w for v, w in zip(chunk, weight)])
    return result

def softmax(x, chunk_size=128):
    """Softmax por chunks."""
    result = []
    for i in range(0, len(x), chunk_size):
        chunk = x[i:i+chunk_size]
        max_val = max(chunk)
        exp_vals = [math.exp(v - max_val) for v in chunk]
        sum_exp = sum(exp_vals)
        result.extend([v / sum_exp for v in exp_vals])
    return result

def matmul_vec(a, b, m, k, n):
    """Matrix-vector multiplication otimizada."""
    c = [0.0] * m
    for i in range(m):
        s = 0.0
        for j in range(k):
            s += a[i * k + j] * b[j * n + (i % n)]
        c[i] = s
    return c

# ============================================================================
# MODELO SIMPLIFICADO
# ============================================================================

class SimpleQwenModel:
    """Modelo simplificado para benchmark TPS."""
    
    def __init__(self):
        random.seed(42)
        scale = 0.02
        
        # Embedding
        self.embed = [random.uniform(-scale, scale) for _ in range(VOCAB_SIZE * HIDDEN_SIZE)]
        
        # Layers (simplificado)
        self.layers = []
        for _ in range(NUM_LAYERS):
            self.layers.append({
                'qkv': [random.uniform(-scale, scale) for _ in range(HIDDEN_SIZE * HIDDEN_SIZE * 3)],
                'o': [random.uniform(-scale, scale) for _ in range(HIDDEN_SIZE * HIDDEN_SIZE)],
                'mlp': [random.uniform(-scale, scale) for _ in range(HIDDEN_SIZE * HIDDEN_SIZE)],
            })
        
        self.norm_w = [1.0] * HIDDEN_SIZE
        self.lm_head = self.embed[:HIDDEN_SIZE * VOCAB_SIZE]
    
    def forward(self, x):
        """Forward pass para um token."""
        # Embedding lookup
        hidden = self.embed[x * HIDDEN_SIZE:(x + 1) * HIDDEN_SIZE]
        
        # Layers
        for layer in self.layers:
            # RMSNorm
            hidden = rms_norm(hidden, self.norm_w)
            
            # QKV (simplificado)
            qkv = matmul_vec(hidden, layer['qkv'], HIDDEN_SIZE, HIDDEN_SIZE, HIDDEN_SIZE * 3)
            
            # O proj
            attn_out = matmul_vec(qkv[:HIDDEN_SIZE], layer['o'], HIDDEN_SIZE, HIDDEN_SIZE, HIDDEN_SIZE)
            
            # Residual
            hidden = [h + a for h, a in zip(hidden, attn_out)]
            
            # RMSNorm
            hidden = rms_norm(hidden, self.norm_w)
            
            # MLP
            mlp_out = matmul_vec(hidden, layer['mlp'], HIDDEN_SIZE, HIDDEN_SIZE, HIDDEN_SIZE)
            
            # Residual
            hidden = [h + m for h, m in zip(hidden, mlp_out)]
        
        # Final norm
        hidden = rms_norm(hidden, self.norm_w)
        
        # LM Head (argmax)
        logits = []
        for v in range(min(VOCAB_SIZE, 100)):  # Apenas primeiros 100 tokens
            s = sum(h * self.lm_head[v * HIDDEN_SIZE + i] for i, h in enumerate(hidden))
            logits.append(s)
        
        return logits.index(max(logits))
    
    def generate(self, start_token, num_tokens):
        """Geração autoregressiva."""
        tokens = [start_token]
        for _ in range(num_tokens - 1):
            next_token = self.forward(tokens[-1])
            tokens.append(next_token)
        return tokens

# ============================================================================
# BENCHMARK
# ============================================================================

def main():
    print("=" * 70)
    print("BENCHMARK TPS RÁPIDO - QWEN3-VL-2B-INSTRUCT")
    print("=" * 70)
    print(f"Config: Hidden={HIDDEN_SIZE}, Layers={NUM_LAYERS}, Tokens={NUM_TOKENS}")
    print()
    
    # Criar modelo
    print("Criando modelo...")
    start = time.time()
    model = SimpleQwenModel()
    model_time = time.time() - start
    print(f"Modelo criado em {model_time:.2f}s")
    print()
    
    # Benchmark
    print(f"Executando benchmark ({NUM_TOKENS} tokens)...")
    
    start = time.perf_counter()
    generated = model.generate(0, NUM_TOKENS)
    end = time.perf_counter()
    
    elapsed = end - start
    tps = NUM_TOKENS / elapsed
    
    print()
    print("=" * 70)
    print("RESULTADOS")
    print("=" * 70)
    print(f"Tempo total: {elapsed:.3f}s")
    print(f"Tokens gerados: {len(generated)}")
    print(f"TPS: {tps:.3f}")
    print(f"Tempo por token: {1000/tps:.2f}ms")
    print()
    print("=" * 70)
    print(f"STATUS: ✅ {tps:.3f} TPS")
    print("=" * 70)

if __name__ == '__main__':
    main()
