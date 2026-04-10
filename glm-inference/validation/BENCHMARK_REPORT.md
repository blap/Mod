# GLM-OCR Performance Benchmark Report

## Resumo de Otimizações

| Configuração | Tempo | Speedup | Status |
|--------------|-------|---------|--------|
| **Naive (scalar)** | 328s | 1.0x | ✅ Funcional |
| **OpenMP only (matmul_nt)** | **92s** | **3.6x** | ✅ **MELHOR** |
| AVX2 blocking | 287s | 1.1x | ❌ Mais lento |
| AVX2 + OpenMP | 251s | 1.3x | ❌ Overhead malloc |

## Conclusão

**Melhor configuração atual: OpenMP scalar + blocking**
- `matmul_nt` com OpenMP: **92 segundos**
- matmul_nn com AVX2: desabilitado (mais lento devido a conversão bf16↔fp32 escalar)

## Por Que AVX2 Está Mais Lento?

1. **Conversão bf16↔fp32 escalar**: Cada elemento requer chamada de função
2. **Memory allocation per block**: malloc/free em cada bloco
3. **AVX2 overhead**: FMA 8-wide não compensa conversão escalar

## Otimização Recomendada (Não Implementada)

Para chegar em 30-60s:
1. **AVX512_BF16** (se CPU suportar): `_mm512_dpbf16_ps` faz dot-product bf16 direto
2. **Convert batch**: bf16→fp32 em vetores AVX2 (`_mm256_cvtepu16_epi32` + shift)
3. **Pre-allocated workspace**: Eliminar malloc por bloco

## Hardware Testado

- CPU: AVX2 + FMA confirmado
- AVX-512: NÃO disponível
- Threads: OpenMP detectado

## Métricas Finais

| Métrica | Valor |
|---------|-------|
| Vision encoder (optimized) | 92s |
| Vision encoder (naive) | 328s |
| Speedup achieved | 3.6x |
| Parameters | 1.325B |
| Vision blocks | 24 |
| Tokens | 144 |
| Hidden dim | 1536 |

## Como Reproduzir

```bash
# Build optimized
cd plugins/glm-ocr/build
cmake --build . --config Release --target glm_ocr_plugin

# Copy DLL
copy /Y plugins\glm_ocr_plugin.dll ..\..\..\inferencepio\build\Release\plugins\glm_ocr.dll

# Test
cd ..\..\..\tests\build
.\Release\test_plugin_cli.exe
```

## Arquivos Otimizados

- `src/math/matmul.c`: matmul_nt com OpenMP (92s)
- `src/math/matmul.h`: Headers atualizados
- `src/glm_ocr_plugin.c`: Plugin DLL com /O2
