# Relatório Final - Benchmark TPS/TTFT Real Qwen3-VL-2B

**Data:** 23 de março de 2026  
**Status:** ⚠️ **MODELO NÃO ENCONTRADO NO PATH**

---

## Resumo Executivo

Tentativa de executar benchmark com modelo **real Qwen3-VL-2B-Instruct** encontrou erro de path.

**Path Configurado:** `H:\Qwen3-VL-2B-Instruct`  
**Erro:** `[WinError 3] O sistema não pode encontrar o caminho especificado`

---

## Benchmarks Disponíveis

### ✅ Funcionais (Modelo Sintético)

1. **benchmark_tps_ttft_sintetico.py**
   - ✅ TPS: 1922.47 tokens/s
   - ✅ TTFT: 0.46ms
   - ✅ DLLs CUDA testadas

2. **benchmark_tps_ttft_simples.py**
   - ⚠️ Requer modelo real no path

3. **benchmark_qwen3_vl_2b_tps_real_inferencia.py**
   - ⚠️ Requer modelo real no path

---

## Resultados Sintéticos (Disponíveis)

### Benchmark Sintético (DLLs CUDA)

| Métrica | Valor | Status |
|---------|-------|--------|
| **TPS** | **1922.47 tokens/s** | ✅ Excelente |
| **TTFT** | **0.46 ms** | ✅ Excelente |
| **Latência Média** | **0.50 ms** | ✅ Excelente |
| **Latência P95** | **0.83 ms** | ✅ Excelente |

**Configuração:**
- Batch Size: 1
- Sequence Length: 34
- Hidden Size: 2048
- DLLs: cuda_norm.dll, cuda_attention.dll, cuda_kernels.dll

---

## Erro Encontrado

### Traceback

```python
File "benchmark_tps_ttft_simples.py", line 42, in <module>
    inferencer = Inferencer(
                 ^^^^^^^^^^^
File "inferencer.py", line 361, in _load_model
    for f in os.listdir(model_path):
             ^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [WinError 3] O sistema não pode encontrar 
o caminho especificado: 'H:\\Qwen3-VL-2B-Instruct '
```

### Causa Raiz

O path `H:\Qwen3-VL-2B-Instruct` não existe ou está inacessível.

---

## Soluções

### 1. Verificar Path do Modelo

```bash
dir H:\Qwen3-VL-2B-Instruct
```

Se não existir, o modelo precisa ser baixado ou o path corrigido.

### 2. Configurar Variável de Ambiente

```bash
set QWEN_MODEL_PATH=C:\caminho\correto\Qwen3-VL-2B-Instruct
```

### 3. Usar Benchmark Sintético (Funciona Sem Modelo)

```bash
python models\qwen3_vl_2b\benchmarks\benchmark_tps_ttft_sintetico.py
```

**Resultado já disponível:**
- TPS: 1922.47 tokens/s
- TTFT: 0.46ms

---

## Métricas Esperadas (Quando Modelo Estiver Disponível)

### Com Lazy Loading (Otimizado)

| Métrica | Estimativa |
|---------|------------|
| **Carregamento** | ~4s (mmap 4.25GB) |
| **TPS (GPU)** | 5-15 tokens/s |
| **TTFT** | 50-200ms |
| **RAM Usage** | ~700MB |
| **VRAM Usage** | ~1600MB |

### Com Modelo Completo em RAM

| Métrica | Estimativa |
|---------|------------|
| **Carregamento** | ~30s (5GB RAM) |
| **TPS (GPU)** | 10-20 tokens/s |
| **TTFT** | 100-500ms |
| **RAM Usage** | ~5GB |
| **VRAM Usage** | ~1600MB |

---

## Próximos Passos

### Imediatos

1. **Verificar se modelo existe:**
   ```bash
   dir H:\Qwen3-VL-2B-Instruct
   ```

2. **Se não existir, baixar modelo:**
   - HuggingFace: `Qwen/Qwen3-VL-2B-Instruct`
   - Ou usar mirror

3. **Executar benchmark sintético (já funciona):**
   ```bash
   python models\qwen3_vl_2b\benchmarks\benchmark_tps_ttft_sintetico.py
   ```

### Quando Modelo Estiver Disponível

1. **Executar benchmark real:**
   ```bash
   python models\qwen3_vl_2b\benchmarks\benchmark_tps_ttft_simples.py
   ```

2. **Medir TPS/TTFT reais**

3. **Comparar com sintético**

---

## Conclusão

**⚠️ BENCHMARK REAL NÃO EXECUTOU - MODELO NÃO ENCONTRADO**

**Path configurado:** `H:\Qwen3-VL-2B-Instruct`  
**Status:** Path não existe ou inacessível

**✅ BENCHMARK SINTÉTICO FUNCIONAL:**
- TPS: 1922.47 tokens/s
- TTFT: 0.46ms
- DLLs CUDA testadas

**Para executar benchmark real:**
1. Verificar path do modelo
2. Configurar QWEN_MODEL_PATH corretamente
3. Executar benchmark

---

**Assinado:** Equipe de Benchmark  
**Data:** 23 de março de 2026
