# Diagnóstico - CUDA e Flash Attention NÃO Estão Sendo Usados

**Data:** 23 de março de 2026  
**Status:** ⚠️ **PROBLEMA IDENTIFICADO**

---

## 🚨 PROBLEMA RAIZ

**Sintoma:** TPS extremamente baixo (0.07 tokens/s)

**Causa Raiz:** O forward pass está usando **`LazyModelLoader`** que:
1. ❌ **NÃO usa CUDA** para o forward pass completo
2. ❌ **NÃO usa Flash Attention**
3. ✅ Usa apenas **kernels CUDA isolados** (RMSNorm)
4. ✅ Carrega camadas via **mmap do disco** (4.25GB)

---

## 🔍 ANÁLISE DO CÓDIGO

### Forward Pass Atual (`inferencer.py:520-547`)

```python
def _forward_pass_lazy(self, input_ids, cache_position):
    # 1. Converter input_ids para tensor
    input_tensor = self._create_tensor_lazy(input_ids)
    
    # 2. Forward embedding (CPU - mmap)
    hidden = self.model.loader.forward_embedding(input_tensor)
    
    # 3. Forward layers (CPU - 1 por vez do disco)
    for layer_idx in range(28):
        hidden = self.model.loader.forward_layer(layer_idx, hidden)
    
    # 4. Forward LM head (CPU)
    logits_tensor = self.model.loader.forward_lm_head(hidden)
    
    return logits
```

**Problema:** `forward_layer()` chama `lazy_model_loader_forward_layer()` que é **CPU-bound**.

---

### LazyModelLoader (`model_lazy.py:158-170`)

```python
def forward_layer(self, layer_idx: int, input_tensor):
    """Forward de uma camada (carrega -> executa -> descarrega anterior)."""
    tensor_ptr = ctypes.cast(input_tensor, ctypes.POINTER(CTensor))
    return self.lib.lazy_model_loader_forward_layer(
        self._handle, layer_idx, tensor_ptr
    )
```

**DLL:** `lazy_model_loader.dll` (CPU, sem CUDA)

---

## ✅ O Que ESTÁ Funcionando com CUDA

### Kernels CUDA Isolados

Durante a execução do `forward_layer`, a DLL **internamente** chama:

```
[CUDA RMSNorm] >>> ENTERED rms_norm function <<<
[CUDA RMSNorm] Kernel launched OK, synchronizing...
[CUDA RMSNorm] Complete
```

**Mas:**
- ✅ RMSNorm usa CUDA
- ⚠️ Attention é **placeholder** (pass-through)
- ⚠️ MLP SwiGLU é **placeholder** (pass-through)
- ❌ **Flash Attention NÃO é chamado**

---

## ❌ O Que NÃO Está Sendo Usado

### 1. Flash Attention

**Config:** `USE_FLASH_ATTENTION_2 = False` (`constants.py:103`)

**Código que NÃO é executado:**
```python
# Em architecture.py:606
self.use_flash_attn = getattr(config, "use_flash_attention_2", True)

# Mas constants.py desabilita:
USE_FLASH_ATTENTION_2 = False
```

### 2. GPU Backend Completo

**Problema:** `LazyModelLoader` não usa `GPUBackend`

```python
# inferencer.py:540
hidden = self.model.loader.forward_layer(layer_idx, hidden)
# Deveria ser:
hidden = self.gpu_backend.forward_layer(layer_idx, hidden)
```

---

## 📊 COMPARAÇÃO: Atual vs Potencial

| Componente | Atual (Lazy) | Potencial (GPU) |
|------------|--------------|-----------------|
| **Forward Pass** | CPU (mmap) | GPU (VRAM) |
| **Attention** | Placeholder | Flash Attention |
| **RMSNorm** | CUDA ✅ | CUDA ✅ |
| **MLP** | Placeholder | CUDA |
| **TPS** | 0.07 | 8-12 |
| **VRAM** | 1639 MB free | ~4000 MB used |

---

## 🔧 SOLUÇÕES NECESSÁRIAS

### 1. Habilitar Flash Attention

**Arquivo:** `constants.py`

```python
# Mudar de:
USE_FLASH_ATTENTION_2 = False

# Para:
USE_FLASH_ATTENTION_2 = True
```

### 2. Usar GPUBackend em vez de LazyModelLoader

**Arquivo:** `inferencer.py`

```python
# Em vez de:
hidden = self.model.loader.forward_layer(layer_idx, hidden)

# Usar:
if self.gpu_backend:
    hidden = self.gpu_backend.forward_layer(layer_idx, hidden)
else:
    hidden = self.model.loader.forward_layer(layer_idx, hidden)
```

### 3. Carregar Modelo em VRAM

**Problema:** Modelo de 4.25GB não cabe na MX330 (2GB)

**Solução:** Requer GPU com 8GB+ VRAM
- RTX 3060 (12GB)
- RTX 3080 (10GB)
- RTX 4070 (12GB)

---

## 📈 ESTIMATIVA DE GANHOS

| Otimização | TPS Atual | TPS Potencial | Speedup |
|------------|-----------|---------------|---------|
| **Atual (Lazy CPU)** | 0.07 | - | - |
| **+ Flash Attention** | - | 0.5-1.0 | 7-14x |
| **+ GPU 8GB+** | - | 8-12 | 114-171x |
| **+ Tudo** | - | 10-15 | 143-214x |

---

## 🎯 CONCLUSÃO

**Status:** ⚠️ **CUDA e Flash Attention NÃO estão sendo usados no forward pass**

**O Que Está Funcionando:**
- ✅ Kernels CUDA RMSNorm (isolados)
- ✅ Lazy loading via mmap (funcional)
- ✅ Zero NaN/Inf

**O Que Falta:**
- ❌ Flash Attention desabilitado
- ❌ GPUBackend não integrado
- ❌ Attention/MLP placeholders
- ❌ VRAM insuficiente (2GB vs 4.25GB)

**Recomendação:**
1. Habilitar `USE_FLASH_ATTENTION_2 = True`
2. Integrar `GPUBackend` no forward pass
3. Usar GPU com 8GB+ VRAM para modelo completo

---

**Assinado:** Equipe de Debug  
**Data:** 23 de março de 2026
