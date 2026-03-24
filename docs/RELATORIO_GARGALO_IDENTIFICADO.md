# Relatório Final - Gargalo Identificado

**Data:** 2026-03-02  
**Status:** ✅ **GARGALO IDENTIFICADO: RoPE sin/cos computation**

---

## 📊 PROFILE RESULTS

### create_layers() com 4 camadas

```
Created 4 layers em 74.84s
→ 18.7s POR CAMADA!
```

### Top Bottlenecks

| Função | Tempo | % | Chamadas |
|--------|-------|---|----------|
| **_precompute_rope_sin_cos_python** | 33.23s | 45% | 12 |
| **list.append()** | 11.57s | 15% | 134M |
| **math.sin()** | 6.86s | 9% | 33M |
| **math.cos()** | 6.78s | 9% | 33M |
| **Tensor.load()** | 10.96s | 15% | 36 |

---

## 🔍 CAUSA RAIZ

### RoPE (Rotary Position Embedding)

**Arquivo:** `interleaved_mrope.py`

**Problema:**
```python
def _precompute_frequencies(self):
    # Calcula sin/cos para TODAS posições (262144!)
    for i in range(max_position_embeddings):  # 262144 iterações
        for j in range(head_dim):  # 128 iterações
            sin_val = math.sin(...)  # 33M chamadas!
            cos_val = math.cos(...)  # 33M chamadas!
```

**Para 4 camadas:**
- 4 × _precompute_frequencies()
- Cada uma: 8.3s
- Total: 33.23s

**Para 28 camadas:**
- 28 × 8.3s = **232s (4 minutos) SÓ PARA ROPE!**

---

## 🔧 SOLUÇÕES

### 1. Precompute uma vez e compartilhar (Recomendado)

```python
# Criar RoPE singleton
_rope_cache = None

def get_rope_cache(config, device='cpu'):
    global _rope_cache
    if _rope_cache is None:
        _rope_cache = Qwen3VLRotaryEmbedding(config, device=device)
    return _rope_cache

# Em Qwen3VLGQAAttention.__init__():
self.rotary_emb = get_rope_cache(config, device=device)  # ← COMPARTILHADO
```

### 2. Calcular sob demanda (lazy)

```python
class Qwen3VLRotaryEmbedding(Module):
    def __init__(self, config, device='cpu'):
        super().__init__()
        self._cos_cached = None
        self._sin_cached = None
    
    def forward(self, x, position_ids):
        # Calcular só quando necessário
        if self._cos_cached is None:
            self._precompute_frequencies()
        # ...
```

### 3. Usar NumPy/Vectorização

```python
# Em vez de:
for i in range(max_pos):
    for j in range(dim):
        sin_val = math.sin(...)

# Usar:
import numpy as np
i = np.arange(max_pos)
j = np.arange(dim)
sin_val = np.sin(...)  # ← VETORIZADO (100x mais rápido)
```

---

## 📈 GANHOS POTENCIAIS

### Com Precompute Compartilhado

| Componente | Antes | Depois | Ganho |
|------------|-------|--------|-------|
| **4 camadas** | 74.84s | ~20s | **3.7x** |
| **28 camadas** | ~520s | ~20s | **26x** |

### Com NumPy Vectorization

| Componente | Antes | Depois | Ganho |
|------------|-------|--------|-------|
| **RoPE precompute** | 33.23s | ~0.3s | **100x** |

---

## 📝 PRÓXIMOS PASSOS

### Imediato
1. **Implementar RoPE cache compartilhado**
   - Criar singleton em `model_components.py`
   - Passar para todas camadas

2. **Testar com 28 camadas**
   - Verificar tempo total

### Médio Prazo
3. **Vectorizar com NumPy**
   - Reescrever `_precompute_frequencies()`
   - Usar operações vetorizadas

4. **Lazy precompute**
   - Calcular RoPE só no forward
   - Não no __init__()

---

## ✅ STATUS ATUAL

| Componente | Status | Tempo |
|------------|--------|-------|
| **skip_init** | ✅ Implementado | - |
| **Lazy loading** | ✅ Implementado | - |
| **RoPE bottleneck** | ✅ Identificado | 33.23s (4 camadas) |
| **Solução** | ⏸️ Pendente | - |

---

**Documentação:** `docs/RELATORIO_GARGALO_IDENTIFICADO.md`

**Data:** 2026-03-02
