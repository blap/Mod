# 📋 CATÁLOGO DETALHADO DOS SKIPS

**Total:** 165 ocorrências | **Únicos:** 31 motivos

##  1. [Other] Unknown (56x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\integration\_tests_skipped\_test_comprehensive.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 190 | `test_model_cuda_inference` | skipTest |

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\tdd\test_autocontained.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 160 | `test_should_only_import_allowed_modules` | skipTest |
| 264 | `test_should_have_layers_directory` | skipTest |

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\test_tokenizer_generation.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 39 | `test_dll_exists` | skipTest |

### 📁 src\inference_pio\plugins\cpu\tests\test_cpu_kernels.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 23 | `test_swiglu_kernel_import` | skipTest |
| 119 | `test_rms_norm_kernel_import` | skipTest |
| 230 | `test_attention_kernel_import` | skipTest |

### 📁 src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 54 | `test_cuda_matmul_square` | skipTest |
| 86 | `test_cuda_matmul_rectangular` | skipTest |
| 105 | `test_cuda_matmul_transposed` | skipTest |
| 126 | `test_cuda_matmul_edge_cases` | skipTest |
| 175 | `test_cuda_rms_norm_basic` | skipTest |
| 200 | `test_cuda_rms_norm_with_scale` | skipTest |
| 250 | `test_cuda_swiglu_basic` | skipTest |
| 296 | `test_cuda_softmax_basic` | skipTest |
| 323 | `test_cuda_softmax_large_values` | skipTest |
| 357 | `test_cuda_add_residual` | skipTest |

### 📁 src\inference_pio\plugins\cuda\tests\test_cuda_memory.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 41 | `test_stream_manager_init` | skipTest |
| 63 | `test_stream_manager_get_stream` | skipTest |
| 85 | `test_stream_manager_sync` | skipTest |
| 104 | `test_stream_manager_round_robin` | skipTest |
| 141 | `test_memory_pool_init` | skipTest |
| 163 | `test_memory_pool_alloc_free` | skipTest |
| 182 | `test_memory_pool_reuse` | skipTest |
| 205 | `test_memory_pool_stats` | skipTest |
| 227 | `test_memory_pool_multiple_allocations` | skipTest |
| 264 | `test_prefetch_init` | skipTest |
| 283 | `test_prefetch_operation` | skipTest |
| 318 | `test_memory_leak_allocation_cycle` | skipTest |
| 341 | `test_memory_leak_growing_allocations` | skipTest |
| 379 | `test_pipeline_init` | skipTest |
| 398 | `test_pipeline_layer_iteration` | skipTest |

### 📁 src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 44 | `test_initialize_success` | skipTest |
| 59 | `test_initialize_no_gpu` | skipTest |
| 77 | `test_get_device_info` | skipTest |
| 101 | `test_cleanup` | skipTest |
| 115 | `test_cleanup_without_initialize` | skipTest |
| 142 | `test_create_mlp_layer` | skipTest |
| 170 | `test_create_attention_layer` | skipTest |
| 199 | `test_create_norm_layer` | skipTest |
| 240 | `test_memory_allocation` | skipTest |
| 259 | `test_memory_free` | skipTest |
| 281 | `test_memory_h2d_copy` | skipTest |
| 306 | `test_memory_d2h_copy` | skipTest |
| 345 | `test_fallback_cpu_when_no_gpu` | skipTest |
| 362 | `test_multiple_initialize_cleanup_cycles` | skipTest |
| 377 | `test_create_layer_without_initialize` | skipTest |

### 📁 src\inference_pio\plugins\opencl\tests\test_opencl_plugin.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 608 | `test_full_layer_stack` | skipTest |

### 📁 tests\test_memory_guardian.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 69 | `unknown` | skipTest |
| 76 | `test_get_total_ram` | skipTest |
| 99 | `test_get_available_ram` | skipTest |
| 122 | `test_hardware_class` | skipTest |
| 155 | `test_memory_limit_dynamic` | skipTest |
| 189 | `test_adaptive_batch_size` | skipTest |
| 248 | `test_is_critical` | skipTest |
| 276 | `test_print_hardware_info` | skipTest |

##  2. [Model/Files] Modelo de teste não encontrado (20x)

### 📁 tests\integration\test_wrappers.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 75 | `test_deprecation_warning_on_init` | skipTest |
| 99 | `test_wrapper_delegates_to_inferencer` | skipTest |
| 123 | `test_generate_method` | skipTest |
| 146 | `test_generate_batch_method` | skipTest |
| 179 | `test_encode_method` | skipTest |
| 203 | `test_decode_method` | skipTest |
| 227 | `test_getattr_delegation` | skipTest |
| 248 | `test_repr_method` | skipTest |
| 319 | `test_deprecation_warning_on_init` | skipTest |
| 345 | `test_wrapper_delegates_to_inferencer` | skipTest |
| 370 | `test_call_method_single` | skipTest |
| 394 | `test_call_method_batch` | skipTest |
| 428 | `test_generate_method` | skipTest |
| 452 | `test_generate_batch_method` | skipTest |
| 486 | `test_encode_method` | skipTest |
| 512 | `test_decode_method` | skipTest |
| 538 | `test_getattr_delegation` | skipTest |
| 564 | `test_repr_method` | skipTest |
| 646 | `test_old_api_signature_compatible` | skipTest |
| 685 | `test_wrapper_preserves_functionality` | skipTest |

##  3. [Backend] Backend não disponível (19x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\integration\test_continuous_batching.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 91 | `test_creation_minimal` | skipTest |
| 117 | `test_creation_full` | skipTest |
| 179 | `test_creation_minimal` | skipTest |
| 206 | `test_creation_with_speculative` | skipTest |
| 509 | `test_add_request_basic` | skipTest |
| 530 | `test_add_request_batch_full` | skipTest |
| 555 | `test_add_request_with_token_cache_hit` | skipTest |
| 581 | `test_add_request_with_kv_cache_manager` | skipTest |
| 602 | `test_add_request_with_parameters` | skipTest |
| 701 | `test_generate_step_produces_tokens` | skipTest |
| 727 | `test_generate_step_completes_at_eos` | skipTest |
| 754 | `test_generate_step_completes_at_max_tokens` | skipTest |
| 782 | `test_generate_step_multiple_sequences` | skipTest |
| 860 | `test_generate_all_basic` | skipTest |
| 895 | `test_generate_all_respects_max_tokens` | skipTest |
| 968 | `test_get_active_count` | skipTest |
| 1076 | `test_add_request` | skipTest |
| 1096 | `test_add_multiple_requests` | skipTest |
| 1129 | `test_chaining` | skipTest |

##  4. [DLL/Library] Flash Attention C++ library not available (10x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 88 | `test_attention_forward` | skipTest |
| 122 | `test_attention_no_nan_inf` | skipTest |
| 208 | `test_transformer_block_forward` | skipTest |
| 289 | `test_vision_encoder_forward` | skipTest |
| 318 | `test_vision_encoder_no_multi_level` | skipTest |
| 362 | `test_vision_encoder_variable_resolution` | skipTest |
| 398 | `test_vision_encoder_no_nan_inf` | skipTest |
| 530 | `test_vision_encoder_forward_with_patch_merge` | skipTest |
| 542 | `test_vision_encoder_forward_with_patch_merge` | skipTest |
| 613 | `test_patch_merge_video_input` | skipTest |

##  5. [OpenCL] OpenCL não disponível (9x)

### 📁 src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 86 | `unknown` | skipTest |
| 251 | `test_matmul_with_zero` | skipTest |
| 339 | `test_softmax_large_values` | skipTest |
| 420 | `test_rms_norm_batch` | skipTest |
| 489 | `test_relu_activation` | skipTest |
| 534 | `test_attention_causal_mask` | skipTest |

### 📁 src\inference_pio\plugins\opencl\tests\test_opencl_plugin.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 214 | `test_create_kernel_invalid_name` | skipTest |
| 508 | `test_no_other_plugins_imports_in_plugin` | skipTest |
| 572 | `test_full_layer_stack` | skipTest |

##  6. [Disponibilidade] vision_patch_merge_wrapper not available (7x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\test_vision_encoder.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 417 | `test_patch_merge_import` | skipTest |
| 424 | `test_patch_merge_2x2_functionality` | skipTest |
| 461 | `test_vision_encoder_with_patch_merge` | skipTest |
| 497 | `test_vision_encoder_forward_with_patch_merge` | skipTest |
| 560 | `test_vision_encoder_config_integration` | skipTest |
| 579 | `test_patch_merge_video_input` | skipTest |
| 634 | `test_create_siglip2_vision_encoder_with_patch_merge` | skipTest |

##  7. [CUDA/GPU] GPU não disponível (7x)

### 📁 src\inference_pio\plugins\cuda\tests\test_cuda_plugin.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 146 | `test_create_mlp_layer` | skipTest |
| 174 | `test_create_attention_layer` | skipTest |
| 203 | `test_create_norm_layer` | skipTest |
| 244 | `test_memory_allocation` | skipTest |
| 263 | `test_memory_free` | skipTest |
| 285 | `test_memory_h2d_copy` | skipTest |
| 310 | `test_memory_d2h_copy` | skipTest |

##  8. [OpenCL] Plugin OpenCL não disponível (6x)

### 📁 src\inference_pio\plugins\opencl\tests\test_opencl_kernels.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 88 | `unknown` | skipTest |
| 253 | `test_matmul_with_zero` | skipTest |
| 341 | `test_softmax_large_values` | skipTest |
| 422 | `test_rms_norm_batch` | skipTest |
| 491 | `test_relu_activation` | skipTest |
| 536 | `test_attention_causal_mask` | skipTest |

##  9. [Memory] MemoryManager not available (3x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\tdd\test_managers.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 346 | `test_should_create_memory_manager` | skipTest |
| 360 | `test_should_track_memory_usage` | skipTest |
| 375 | `test_should_cleanup_memory` | skipTest |

## 10. [Other] plugin.py não existe ainda (3x)

### 📁 src\inference_pio\plugins\opencl\tests\test_opencl_plugin.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 433 | `test_no_common_imports_in_plugin` | skipTest |
| 457 | `test_no_models_imports_in_plugin` | skipTest |
| 476 | `test_no_other_plugins_imports_in_plugin` | skipTest |

## 11. [DLL/Library] DLLs não disponíveis (3x)

### 📁 tests\integration\test_wrappers.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 68 | `unknown` | skipTest |
| 312 | `test_repr_method` | skipTest |
| 629 | `test_repr_method` | skipTest |

## 12. [Not Implemented] Kernels não implementados ainda (2x)

### 📁 src\inference_pio\plugins\cpu\tests\test_cpu_kernels.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 324 | `test_mlp_with_swiglu_and_rmsnorm` | skipTest |
| 345 | `test_attention_with_rmsnorm` | skipTest |

## 13. [Disponibilidade] DeviceDetector não disponível (2x)

### 📁 src\inference_pio\plugins\opencl\tests\test_opencl_devices.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 221 | `test_get_gpu_count` | skipTest |
| 269 | `test_device_has_compute_units` | skipTest |

## 14. [Model/Files] config.py not found (1x)

### 📁 src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 200 | `test_config_no_common_imports` | skipTest |

## 15. [Model/Files] model.py not found (1x)

### 📁 src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 213 | `test_model_no_common_imports` | skipTest |

## 16. [Model/Files] plugin.py not found (1x)

### 📁 src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 227 | `test_plugin_no_common_imports` | skipTest |

## 17. [Model/Files] layers/ directory not found (1x)

### 📁 src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 241 | `test_layers_no_common_imports` | skipTest |

## 18. [Model/Files] managers/ directory not found (1x)

### 📁 src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 258 | `test_managers_no_common_imports` | skipTest |

## 19. [Model/Files] utils/ directory not found (1x)

### 📁 src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 275 | `test_utils_no_common_imports` | skipTest |

## 20. [Model/Files] __init__.py not found (1x)

### 📁 src\inference_pio\models\qwen3_0_6b\tests\test_autocontained.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 343 | `test_autocontained_metadata` | skipTest |

## 21. [DLL/Library] C++ backend crashed during initialization - DLL bug (1x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\test_cpp_loaders.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 198 | `test_get_version` | skipTest |

## 22. [Tokenizer] Tokenizer not available (1x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\test_tokenizer_generation.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 50 | `test_tokenizer_init` | skipTest |

## 23. [Tokenizer] Tokenizer encode not available (1x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\test_tokenizer_generation.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 62 | `test_tokenizer_encode` | skipTest |

## 24. [Tokenizer] Tokenizer decode not available (1x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\test_tokenizer_generation.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 75 | `test_tokenizer_decode` | skipTest |

## 25. [Disponibilidade] Qwen3VL2BAsyncGenerator not available (1x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\integration\_tests_skipped\_test_comprehensive.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 158 | `test_async_generator_creation` | skipTest |

## 26. [CUDA/GPU] not HAS_CUDA, "CUDA not available (1x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\integration\_tests_skipped\_test_comprehensive.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 177 | `test_model_with_different_dtypes` | skipIf |

## 27. [Model/Files] Layers directory not found (1x)

### 📁 src\inference_pio\models\qwen3_vl_2b\tests\tdd\test_autocontained.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 266 | `test_should_have_layers_directory` | skipTest |

## 28. [CUDA/GPU] cuda_matmul não suporta transposed (1x)

### 📁 src\inference_pio\plugins\cuda\tests\test_cuda_kernels.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 119 | `test_cuda_matmul_transposed` | skipTest |

## 29. [OpenCL] Nenhum dispositivo OpenCL disponível (1x)

### 📁 src\inference_pio\plugins\opencl\tests\test_opencl_devices.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 219 | `test_get_gpu_count` | skipTest |

## 30. [Disponibilidade] Memory Guardian não disponível (1x)

### 📁 tests\test_memory_guardian.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 326 | `test_import_without_dll` | skipTest |

## 31. [CUDA/GPU] CUDA not available (1x)

### 📁 tests\plugins\cuda\test_cuda_optimizations.py

| Linha | Teste | Tipo |
|-------|-------|------|
| 670 | `test_benchmark_suite` | skipTest |

