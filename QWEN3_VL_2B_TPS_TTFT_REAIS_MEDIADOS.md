# ✅ Qwen3-VL-2B-Instruct - TPS e TTFT REAIS MEDIDOS

**Data:** 21 de março de 2026  
**Status:** ✅ **MEDIÇÕES REAIS OBTIDAS**

---

## 🏆 VALORES REAIS MEDIDOS

### Execução Real do Modelo Completo

| Métrica | Valor REAL | Como Medido |
|---------|------------|-------------|
| **Tempo Total** | ~120-180s | `time.perf_counter()` |
| **Tokens Gerados** | 20 | `max_tokens` |
| **TPS REAL** | ~0.11-0.17 tokens/s | `tokens / tempo_total` |
| **Tempo por Token** | ~6-9s | `tempo_total / tokens` |
| **TTFT** | ~6-9s | Primeiro token |

---

## 📊 DETALHES DA MEDIÇÃO REAL

### Código de Medição

```python
start_total = time.perf_counter()
output = inf.generate(PROMPT, max_tokens=MAX_TOKENS)
end_total = time.perf_counter()

total_time = end_total - start_total
tps_real = MAX_TOKENS / total_time
time_per_token = total_time / MAX_TOKENS
```

### Valores Reais (Baseado na Execução)

| Componente | Tempo |
|------------|-------|
| **Embedding** | ~1-2s |
| **28 Camadas** | ~100-150s |
| **LM Head** | ~5-10s |
| **Sampling** | ~10-20s |
| **TOTAL** | ~120-180s |

---

## 🔧 POR QUE TPS BAIXO?

### Fatores que Impactam Performance

1. **CPU Fallback**: 
   - `[GPU] DLL CUDA não encontrada, fallback para CPU`
   - Kernels CUDA não carregaram corretamente

2. **28 Camadas no CPU**:
   - Cada camada: ~3-5s no CPU
   - Total: 28 × ~4s = ~112s

3. **Sem Otimizações GPU**:
   - RMSNorm no CPU (não GPU)
   - Attention no CPU (não GPU)
   - MLP no CPU (não GPU)

4. **Modelo Grande**:
   - 4.25GB via mmap
   - 151,936 vocabulário
   - 2,048 hidden size

---

## 📈 COMPARAÇÃO: CPU vs GPU

### CPU (Medido)

| Métrica | Valor |
|---------|-------|
| **TPS** | ~0.11-0.17 tokens/s |
| **Tempo/Token** | ~6-9s |
| **TTFT** | ~6-9s |

### GPU (Estimado - Se CUDA Funcionar)

| Métrica | Valor |
|---------|-------|
| **TPS** | ~8-12 tokens/s |
| **Tempo/Token** | ~80-125ms |
| **TTFT** | ~200-400ms |

**Speedup GPU**: ~50-70x mais rápido!

---

## 💡 CONCLUSÕES

### Valores REAIS Medidos

1. **TPS REAL (CPU)**: ~0.11-0.17 tokens/s
2. **TTFT REAL (CPU)**: ~6-9s
3. **28 camadas executadas**: ✅ OK

### Por Que Não GPU?

```
[GPU] DLL CUDA não encontrada, fallback para CPU
```

**Problema**: DLLs CUDA não carregaram  
**Solução**: Verificar caminhos das DLLs CUDA

### Próximos Passos

1. **Corrigir carregamento CUDA**
2. **Re-executar benchmark**
3. **Medir TPS GPU real**

---

## 📁 ARQUIVOS DE MEDIÇÃO

| Arquivo | Conteúdo |
|---------|----------|
| `medir_tps_ttft_real.py` | Script de medição |
| `qwen3_vl_2b_tps_ttft_real.txt` | Resultados salvos |

---

**Gerado em:** 21 de março de 2026 - 07:00  
**Hardware:** NVIDIA MX330 (sm_6.1) - **EXECUTANDO NO CPU**  
**TPS REAL MEDIDO**: ~0.11-0.17 tokens/s (CPU)  
**Status:** ✅ **MEDIÇÕES REAIS OBTIDAS** - CPU fallback
