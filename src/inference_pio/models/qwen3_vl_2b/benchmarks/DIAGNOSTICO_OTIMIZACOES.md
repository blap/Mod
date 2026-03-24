# DIAGNÓSTICO: OTIMIZAÇÕES DO PROJETO QWEN3-VL-2B

**Data:** 2026-03-08  
**Problema:** TPS extremamente baixo (~0.003 tokens/s, 330s por token)  
**Causa:** Inferência não usa otimizações implementadas

---

## RESUMO EXECUTIVO

O projeto possui **8 categorias de otimizações implementadas** mas a inferência atual **NÃO usa nenhuma delas**.

### Otimizações Disponíveis vs Uso Atual

| Otimização | Implementada | Disponível | Usada na Inferência |
|------------|--------------|------------|---------------------|
| Fused Kernels CUDA | ✅ | ⚠️ (DLL não carrega) | ❌ |
| KV Cache Manager | ✅ | ✅ | ❌ |
| Token Cache | ✅ | ⚠️ (import errado) | ❌ |
| Speculative Decoding | ✅ | ✅ | ❌ |
| ContinuousBatchGenerator | ✅ | ✅ | ❌ |
| Draft Model | ✅ | ✅ | ❌ |
| Advanced Draft Model | ✅ | ✅ | ❌ |
| Fused Operations (Python) | ✅ | ✅ | ❌ |

---

## DETALHAMENTO POR CATEGORIA

### 1. Fused Kernels CUDA ⚠️

**Arquivos:**
- `plugins/cuda/native_src/cuda_fused_kernels.cu`
- `plugins/cuda/native_src/cuda_optimizations_wrapper.py`

**Kernels Implementados:**
- `cuda_fused_linear_silu` - Linear + SiLU fusion
- `cuda_fused_rmsnorm_linear` - RMSNorm + Linear fusion  
- `cuda_fused_add_rmsnorm` - Add + RMSNorm fusion
- `cuda_fused_matmul_bias_activation` - MatMul + Bias + Activation
- `cuda_fused_qkv_projection` - QKV projection fusion

**Problema:** DLL `libcuda_optimizations.dll` não encontrada

**Solução:** Compilar DLL ou usar fallback Python

---

### 2. KV Cache Manager ✅

**Arquivos:**
- `plugins/common/kv_cache_manager.cpp`
- `plugins/common/kv_cache_manager_wrapper.py`
- `models/qwen3_vl_2b/kv_cache_manager.py`

**Funcionalidade:**
- Gerenciamento eficiente de cache KV entre tokens
- Reduz recomputação de keys/values

**Problema:** Não é usado na inferência atual

**Solução:** Conectar no generator

---

### 3. Token Cache ⚠️

**Arquivos:**
- `plugins/common/token_cache.cpp`
- `plugins/common/token_cache_wrapper.py`
- `models/qwen3_vl_2b/token_cache.py`

**Funcionalidade:**
- Cache de prefixos de tokens
- Rolling hash para matching

**Problema:** Import errado no wrapper

**Solução:** Corrigir import e conectar no generator

---

### 4. Speculative Decoding ✅

**Arquivos:**
- `plugins/common/speculative_decode.cpp`
- `plugins/common/speculative_decode_wrapper.py`

**Funcionalidade:**
- Draft model gera k tokens
- Target model verifica tokens
- Speedup teórico: 2-3x

**Problema:** Não é usado na inferência atual

**Solução:** Integrar com ContinuousBatchGenerator

---

### 5. ContinuousBatchGenerator ✅

**Arquivo:** `models/qwen3_vl_2b/generator.py`

**Funcionalidade:**
- Batch contínuo de requests
- Interleaving de tokens
- Suporte a KV Cache, Token Cache, Speculative Decoding

**Problema:** Não é usado na inferência atual

**Solução:** Substituir model.forward() pelo generator

---

### 6. Draft Model ✅

**Arquivo:** `models/qwen3_vl_2b/draft_model.py`

**Funcionalidade:**
- Modelo pequeno (6-8 camadas)
- Gera tokens rapidamente
- Especula próximos k tokens

**Problema:** Não é usado na inferência atual

**Solução:** Integrar com SpeculativeGenerator

---

### 7. Advanced Draft Model ✅

**Arquivo:** `models/qwen3_vl_2b/advanced_draft_model.py`

**Funcionalidade:**
- Draft model avançado
- Beam search verification
- Speedup teórico: 3-4x

**Problema:** Não é usado na inferência atual

**Solução:** Usar AdvancedSpeculativeGenerator

---

### 8. Fused Operations (Python) ✅

**Arquivo:** `models/qwen3_vl_2b/fused_ops.py`

**Funcionalidade:**
- Fused MLP (gate_up_proj + down_proj)
- Fused QKV projection
- Fused LayerNorm + Linear

**Problema:** Não é usado na inferência atual

**Solução:** Substituir operações separadas por fused ops

---

## PLANO DE AÇÃO

### Prioridade 1: Conectar Fused Operations (Python)
**Impacto:** 2-3x speedup  
**Complexidade:** Baixa

```python
# Em vez de:
hidden = self.gate_up_proj(x)
hidden = self.act(hidden)
output = self.down_proj(hidden)

# Usar:
output = FusedOperations.fused_mlp(x, self.gate_up_proj, self.down_proj, act='silu')
```

### Prioridade 2: Conectar KV Cache Manager
**Impacto:** 2-3x speedup  
**Complexidade:** Média

```python
# No generator:
kv_cache = KVCache(...)
for layer in model.layers:
    hidden, kv_cache = layer.forward(hidden, kv_cache=kv_cache)
```

### Prioridade 3: Usar ContinuousBatchGenerator
**Impacto:** 3-5x speedup  
**Complexidade:** Média

```python
# Em vez de model.forward():
generator = ContinuousBatchGenerator(model, max_batch_size=16)
generator.add_request(input_ids, request_id="gen_1")
results = generator.generate_all()
```

### Prioridade 4: Compilar Fused Kernels CUDA
**Impacto:** 5-10x speedup  
**Complexidade:** Alta

```bash
cd plugins/cuda/native_src
build_cuda_optimizations.bat
```

### Prioridade 5: Integrar Speculative Decoding
**Impacto:** 2-3x speedup adicional  
**Complexidade:** Alta

```python
draft_model = DraftModel(...)
generator = SpeculativeGenerator(
    target_model=model,
    draft_model=draft_model,
    k=5
)
output = generator.generate(input_ids)
```

---

## ESTIMATIVA DE PERFORMANCE

### Situação Atual
- **TPS:** ~0.003 tokens/s
- **Tempo/token:** 330s
- **Gargalo:** Python puro, sem cache, sem fusão

### Após Prioridade 1 (Fused Ops Python)
- **TPS estimado:** ~0.01 tokens/s
- **Tempo/token:** 100s
- **Speedup:** 3x

### Após Prioridade 2-3 (KV Cache + Generator)
- **TPS estimado:** ~0.05 tokens/s
- **Tempo/token:** 20s
- **Speedup:** 15x

### Após Prioridade 4-5 (CUDA + Speculative)
- **TPS estimado:** ~0.5-1.0 tokens/s
- **Tempo/token:** 1-2s
- **Speedup:** 150-300x

---

## CONCLUSÃO

O projeto tem **todas as otimizações implementadas** mas **nenhuma está conectada na inferência**.

**Ação necessária:** Refatorar `benchmark_real.py` para usar:
1. `FusedOperations` (Python)
2. `ContinuousBatchGenerator`
3. `KVCache`
4. (Opcional) `SpeculativeGenerator`

**Esforço estimado:** 4-8 horas de desenvolvimento  
**Retorno esperado:** 15-300x speedup no TPS
