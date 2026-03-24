# Relatório de Skips - Testes Unitários

Total de ocorrências de skip: 165

## Skips por Categoria

### Backend (19 skips)

- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 91: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 117: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 179: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 206: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 509: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 530: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 555: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 581: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 602: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 701: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 727: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 754: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 782: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 860: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 895: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 968: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 1076: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 1096: Backend não disponível
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py` linha 1129: Backend não disponível

### CUDA/GPU (10 skips)

- `src\inference_pio\models\qwen3_vl_2b\tests\integration\_tests_skipped\_test_comprehensive.py` linha 177: not HAS_CUDA, "CUDA not available
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 119: cuda_matmul não suporta transposed
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 146: GPU não disponível
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 174: GPU não disponível
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 203: GPU não disponível
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 244: GPU não disponível
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 263: GPU não disponível
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 285: GPU não disponível
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 310: GPU não disponível
- `tests\plugins\cuda\test_cuda_optimizations.py` linha 670: CUDA not available

### DLL/Library (14 skips)

- `src\inference_pio\models\qwen3_vl_2b\tests\test_cpp_loaders.py` linha 198: C++ backend crashed during initialization - DLL bug
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 88: Flash Attention C++ library not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 122: Flash Attention C++ library not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 208: Flash Attention C++ library not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 289: Flash Attention C++ library not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 318: Flash Attention C++ library not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 362: Flash Attention C++ library not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 398: Flash Attention C++ library not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 530: Flash Attention C++ library not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 542: Flash Attention C++ library not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 613: Flash Attention C++ library not available
- `tests\integration\test_wrappers.py` linha 68: DLLs não disponíveis
- `tests\integration\test_wrappers.py` linha 312: DLLs não disponíveis
- `tests\integration\test_wrappers.py` linha 629: DLLs não disponíveis

### Disponibilidade (11 skips)

- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 417: vision_patch_merge_wrapper not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 424: vision_patch_merge_wrapper not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 461: vision_patch_merge_wrapper not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 497: vision_patch_merge_wrapper not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 560: vision_patch_merge_wrapper not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 579: vision_patch_merge_wrapper not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py` linha 634: vision_patch_merge_wrapper not available
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\_tests_skipped\_test_comprehensive.py` linha 158: Qwen3VL2BAsyncGenerator not available
- `src\inference_pio\plugins\opencl\tests\test_opencl_devices.py` linha 221: DeviceDetector não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_devices.py` linha 269: DeviceDetector não disponível
- `tests\test_memory_guardian.py` linha 326: Memory Guardian não disponível

### Memory (3 skips)

- `src\inference_pio\models\qwen3_vl_2b\tests\tdd\test_managers.py` linha 346: MemoryManager not available
- `src\inference_pio\models\qwen3_vl_2b\tests\tdd\test_managers.py` linha 360: MemoryManager not available
- `src\inference_pio\models\qwen3_vl_2b\tests\tdd\test_managers.py` linha 375: MemoryManager not available

### Model/Files (28 skips)

- `src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py` linha 200: config.py not found
- `src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py` linha 213: model.py not found
- `src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py` linha 227: plugin.py not found
- `src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py` linha 241: layers/ directory not found
- `src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py` linha 258: managers/ directory not found
- `src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py` linha 275: utils/ directory not found
- `src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py` linha 343: __init__.py not found
- `src\inference_pio\models\qwen3_vl_2b\tests\tdd\test_autocontained.py` linha 266: Layers directory not found
- `tests\integration\test_wrappers.py` linha 75: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 99: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 123: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 146: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 179: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 203: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 227: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 248: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 319: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 345: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 370: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 394: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 428: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 452: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 486: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 512: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 538: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 564: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 646: Modelo de teste não encontrado
- `tests\integration\test_wrappers.py` linha 685: Modelo de teste não encontrado

### Not Implemented (2 skips)

- `src\inference_pio\plugins\cpu\tests\test_cpu_kernels.py` linha 324: Kernels não implementados ainda
- `src\inference_pio\plugins\cpu\tests\test_cpu_kernels.py` linha 345: Kernels não implementados ainda

### OpenCL (16 skips)

- `src\inference_pio\plugins\opencl\tests\test_opencl_devices.py` linha 219: Nenhum dispositivo OpenCL disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 86: OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 88: Plugin OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 251: OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 253: Plugin OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 339: OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 341: Plugin OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 420: OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 422: Plugin OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 489: OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 491: Plugin OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 534: OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py` linha 536: Plugin OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_plugin.py` linha 214: OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_plugin.py` linha 508: OpenCL não disponível
- `src\inference_pio\plugins\opencl\tests\test_opencl_plugin.py` linha 572: OpenCL não disponível

### Other (59 skips)

- `src\inference_pio\models\qwen3_vl_2b\tests\test_tokenizer_generation.py` linha 39: Unknown
- `src\inference_pio\models\qwen3_vl_2b\tests\integration\_tests_skipped\_test_comprehensive.py` linha 190: Unknown
- `src\inference_pio\models\qwen3_vl_2b\tests\tdd\test_autocontained.py` linha 160: Unknown
- `src\inference_pio\models\qwen3_vl_2b\tests\tdd\test_autocontained.py` linha 264: Unknown
- `src\inference_pio\plugins\cpu\tests\test_cpu_kernels.py` linha 23: Unknown
- `src\inference_pio\plugins\cpu\tests\test_cpu_kernels.py` linha 119: Unknown
- `src\inference_pio\plugins\cpu\tests\test_cpu_kernels.py` linha 230: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 54: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 86: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 105: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 126: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 175: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 200: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 250: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 296: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 323: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py` linha 357: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 41: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 63: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 85: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 104: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 141: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 163: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 182: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 205: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 227: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 264: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 283: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 318: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 341: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 379: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_memory.py` linha 398: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 44: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 59: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 77: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 101: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 115: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 142: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 170: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 199: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 240: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 259: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 281: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 306: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 345: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 362: Unknown
- `src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py` linha 377: Unknown
- `src\inference_pio\plugins\opencl\tests\test_opencl_plugin.py` linha 433: plugin.py não existe ainda
- `src\inference_pio\plugins\opencl\tests\test_opencl_plugin.py` linha 457: plugin.py não existe ainda
- `src\inference_pio\plugins\opencl\tests\test_opencl_plugin.py` linha 476: plugin.py não existe ainda
- `src\inference_pio\plugins\opencl\tests\test_opencl_plugin.py` linha 608: Unknown
- `tests\test_memory_guardian.py` linha 69: Unknown
- `tests\test_memory_guardian.py` linha 76: Unknown
- `tests\test_memory_guardian.py` linha 99: Unknown
- `tests\test_memory_guardian.py` linha 122: Unknown
- `tests\test_memory_guardian.py` linha 155: Unknown
- `tests\test_memory_guardian.py` linha 189: Unknown
- `tests\test_memory_guardian.py` linha 248: Unknown
- `tests\test_memory_guardian.py` linha 276: Unknown

### Tokenizer (3 skips)

- `src\inference_pio\models\qwen3_vl_2b\tests\test_tokenizer_generation.py` linha 50: Tokenizer not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_tokenizer_generation.py` linha 62: Tokenizer encode not available
- `src\inference_pio\models\qwen3_vl_2b\tests\test_tokenizer_generation.py` linha 75: Tokenizer decode not available

## Lista dos Motivos Únicos

 1. [56x] Unknown
 2. [20x] Modelo de teste não encontrado
 3. [19x] Backend não disponível
 4. [10x] Flash Attention C++ library not available
 5. [9x] OpenCL não disponível
 6. [7x] vision_patch_merge_wrapper not available
 7. [7x] GPU não disponível
 8. [6x] Plugin OpenCL não disponível
 9. [3x] MemoryManager not available
10. [3x] plugin.py não existe ainda
11. [3x] DLLs não disponíveis
12. [2x] Kernels não implementados ainda
13. [2x] DeviceDetector não disponível
14. [1x] config.py not found
15. [1x] model.py not found
16. [1x] plugin.py not found
17. [1x] layers/ directory not found
18. [1x] managers/ directory not found
19. [1x] utils/ directory not found
20. [1x] __init__.py not found
21. [1x] C++ backend crashed during initialization - DLL bug
22. [1x] Tokenizer not available
23. [1x] Tokenizer encode not available
24. [1x] Tokenizer decode not available
25. [1x] Qwen3VL2BAsyncGenerator not available
26. [1x] not HAS_CUDA, "CUDA not available
27. [1x] Layers directory not found
28. [1x] cuda_matmul não suporta transposed
29. [1x] Nenhum dispositivo OpenCL disponível
30. [1x] Memory Guardian não disponível
31. [1x] CUDA not available
