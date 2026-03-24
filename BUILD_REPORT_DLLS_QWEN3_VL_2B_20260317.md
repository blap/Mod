# Build Report - DLLs Qwen3 VL 2B

**Data:** 17/03/2026 11:38  
**Arquitetura:** CUDA sm_61 (GTX 10xx, MX330)  
**CUDA Version:** 12.9  
**Visual Studio:** 2022 Community

---

## Resumo

✅ **Build completado com sucesso**

5 DLLs compiladas e copiadas para o diretório de build.

---

## DLLs Geradas

| DLL | Tamanho | Exports | Status |
|-----|---------|---------|--------|
| `libtensor_ops.dll` | 307.200 bytes | 71 | ✅ OK |
| `libcuda_optimizations.dll` | 104.448 bytes | 63 | ✅ OK |
| `cuda_kernels.dll` | 25.088 bytes | 6 | ✅ OK |
| `cuda_matmul.dll` | 42.496 bytes | 7 | ✅ OK |
| `cuda_norm.dll` | 44.544 bytes | 5 | ✅ OK |

**Total:** 525.696 bytes (5 DLLs)

---

## Validação de Exports

### libtensor_ops.dll (71 exports)
Principais funções:
- `tensor_matmul`, `tensor_matmul_transposed`
- `tensor_rms_norm`, `tensor_rope`, `tensor_softmax`
- `tensor_fused_qkv_projection`, `tensor_fused_gate_up_swiglu`
- `cuda_create_stream`, `cuda_memcpy_async_*`
- `create_priority_stream`, `create_tensor`

### libcuda_optimizations.dll (63 exports)
Principais funções:
- `cuda_fused_*` (9 funções fused operations)
- `cuda_pipeline_*` (20 funções pipeline)
- `cuda_prefetch_*` (14 funções prefetch)
- `cuda_stream_manager_*`

### cuda_kernels.dll (6 exports)
- `rms_norm_simple`, `swiglu_mlp`
- Wrappers: `cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaGetErrorString`

### cuda_matmul.dll (7 exports)
- `tensor_matmul`, `tensor_matmul_int8`, `tensor_matmul_transposed`
- `tensor_fused_qkv_projection`, `tensor_benchmark_matmul`

### cuda_norm.dll (5 exports)
- `tensor_rms_norm`, `tensor_layer_norm`, `tensor_fused_add_rms_norm`
- `cuda_rmsnorm_forward`, `rms_norm`

---

## Diretório de Destino

**Path:** `src/inference_pio/models/qwen3_vl_2b/build/`

**Arquivos no build dir:**
```
cuda_attention.dll       (218.624 bytes) - Build anterior
cuda_kernels.dll         (25.088 bytes)  - ✅ Novo
cuda_matmul.dll          (42.496 bytes)  - ✅ Novo
cuda_norm.dll            (44.544 bytes)  - ✅ Novo
cuda_softmax.dll         (210.944 bytes) - Build anterior
libcuda_optimizations.dll (104.448 bytes) - ✅ Novo
libtensor_ops.dll        (307.200 bytes) - ✅ Novo
sampling_ops.dll         (656.384 bytes) - Build anterior
```

---

## Warnings de Compilação

### libtensor_ops.dll
```
tensor_ops_cuda.cu(31): warning #550-D: variable "g_pinned_device_id" was set but never used
```

### libcuda_optimizations.dll
```
cuda_fused_kernels.cu(507): warning #177-D: variable "h_val" was declared but never referenced
```

**Impacto:** Nenhum - warnings de código não utilizado, não afetam funcionalidade.

---

## Critérios de Aceite

### Compilação
- [x] Sem erros
- [x] DLLs geradas (5/5)
- [x] Exports válidos (152 exports totais)

### Validação
- [x] DLLs copiadas para build dir
- [x] Tamanhos razoáveis (25KB - 307KB)

---

## Próximos Passos

1. Testar imports Python das DLLs
2. Validar execução dos kernels CUDA
3. Rodar testes de integração do modelo

---

**Build Script:** `src/inference_pio/models/qwen3_vl_2b/scripts/build_dlls.bat`  
**Status:** ✅ SUCESSO
