cmake_minimum_required(VERSION 3.20)
project(glm_ocr_core_tests LANGUAGES C)

# Require C11 standard
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Enable warnings
if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find OpenMP for parallel execution
find_package(OpenMP QUIET)
if(OpenMP_C_FOUND)
    message(STATUS "OpenMP C found — parallel GEMM enabled")
else()
    message(STATUS "OpenMP not found — parallel GEMM will use sequential fallback")
endif()

# ============================================================================
# Core Tests (existing)
# ============================================================================
add_executable(test_core
    tests/test_runner.c
    tests/test_bfloat16.c
    tests/test_tensor.c
)

target_include_directories(test_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
)

if(MSVC)
    target_link_libraries(test_core PRIVATE)
else()
    target_link_libraries(test_core PRIVATE m)
endif()

# ============================================================================
# Math Tests (Phase 1.2)
# ============================================================================
add_executable(test_math
    tests/test_math_runner.c
    tests/test_matmul.c
    tests/test_elementwise.c
    tests/test_softmax.c
    tests/test_layernorm.c
    src/math/matmul.c
    src/math/softmax.c
    src/math/layernorm.c
    src/math/cpu_features.c
    src/tokenizer/bpe_tokenizer.c
)

target_include_directories(test_math PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/math
)

if(MSVC)
    target_link_libraries(test_math PRIVATE)
else()
    target_link_libraries(test_math PRIVATE m)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(test_math PRIVATE OpenMP::OpenMP_C)
endif()

# ============================================================================
# NN Layer Tests (Phase 1.3)
# ============================================================================
add_executable(test_nn
    tests/test_nn_runner.c
    tests/test_linear.c
    tests/test_conv.c
    tests/test_rope.c
    tests/test_attention.c
    src/nn/linear.c
    src/nn/conv.c
    src/nn/rope.c
    src/nn/attention.c
    src/math/matmul.c
    src/math/softmax.c
    src/math/layernorm.c
    src/math/cpu_features.c
    src/tokenizer/bpe_tokenizer.c
)

target_include_directories(test_nn PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/math
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn
)

if(MSVC)
    target_link_libraries(test_nn PRIVATE)
else()
    target_link_libraries(test_nn PRIVATE m)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(test_nn PRIVATE OpenMP::OpenMP_C)
endif()

# ============================================================================
# Vision Encoder Tests (Phase 1.4)
# ============================================================================
add_executable(test_vision
    tests/test_vision_runner.c
    tests/test_patch_embed.c
    tests/test_vision_block.c
    tests/test_patch_merger.c
    tests/test_vision_model.c
    src/vision/patch_embed.c
    src/vision/vision_block.c
    src/vision/patch_merger.c
    src/vision/vision_model.c
    src/nn/conv.c
    src/nn/linear.c
    src/nn/attention.c
    src/nn/rope.c
    src/math/matmul.c
    src/math/softmax.c
    src/math/layernorm.c
    src/math/cpu_features.c
    src/tokenizer/bpe_tokenizer.c
)

target_include_directories(test_vision PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/math
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision
)

if(MSVC)
    target_link_libraries(test_vision PRIVATE)
else()
    target_link_libraries(test_vision PRIVATE m)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(test_vision PRIVATE OpenMP::OpenMP_C)
endif()

# ============================================================================
# Text Decoder Tests (Phase 1.5)
# ============================================================================
add_executable(test_text
    tests/test_text_runner.c
    tests/test_text_model.c
    tests/test_decoder_layer.c
    src/text/lm_head.c
    src/text/decoder_layer.c
    src/text/text_model.c
    src/generation/kv_cache.c
    src/nn/linear.c
    src/nn/attention.c
    src/nn/rope.c
    src/math/matmul.c
    src/math/softmax.c
    src/math/layernorm.c
    src/math/cpu_features.c
    src/tokenizer/bpe_tokenizer.c
)

target_include_directories(test_text PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/math
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn
    ${CMAKE_CURRENT_SOURCE_DIR}/src/text
    ${CMAKE_CURRENT_SOURCE_DIR}/src/generation
)

if(MSVC)
    target_link_libraries(test_text PRIVATE)
else()
    target_link_libraries(test_text PRIVATE m)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(test_text PRIVATE OpenMP::OpenMP_C)
endif()

# ============================================================================
# Generation Tests (Phase 1.6)
# ============================================================================
add_executable(test_generation
    tests/test_generation_runner.c
    tests/test_generation.c
    src/generation/kv_cache.c
    src/generation/sampler.c
)

target_include_directories(test_generation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/generation
)

if(MSVC)
    target_link_libraries(test_generation PRIVATE)
else()
    target_link_libraries(test_generation PRIVATE m)
endif()

# ============================================================================
# KV Cache + Generation Integration Tests (Phase 2)
# ============================================================================
add_executable(test_kv_generation
    tests/test_kv_generation_runner.c
    tests/test_kv_generation.c
    src/text/decoder_layer.c
    src/text/text_model.c
    src/text/lm_head.c
    src/generation/kv_cache.c
    src/generation/sampler.c
    src/nn/linear.c
    src/nn/attention.c
    src/nn/rope.c
    src/math/matmul.c
    src/math/softmax.c
    src/math/layernorm.c
    src/math/elementwise.h
    src/math/cpu_features.c
    src/tokenizer/bpe_tokenizer.c
)

target_include_directories(test_kv_generation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/math
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn
    ${CMAKE_CURRENT_SOURCE_DIR}/src/text
    ${CMAKE_CURRENT_SOURCE_DIR}/src/generation
)

if(MSVC)
    target_link_libraries(test_kv_generation PRIVATE)
else()
    target_link_libraries(test_kv_generation PRIVATE m)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(test_kv_generation PRIVATE OpenMP::OpenMP_C)
endif()

add_custom_target(run_kv_generation_tests
    COMMAND test_kv_generation
    DEPENDS test_kv_generation
    COMMENT "Running KV Cache integration tests..."
)

# ============================================================================
# Loader & Model Tests (Phase 1.7)
# ============================================================================
add_executable(test_loader
    tests/test_loader_runner.c
    tests/test_loader_model.c
    src/loader/safetensors.c
    src/loader/weights.c
    src/glm_ocr_model.c
    src/glm_ocr_plugin.c
    src/vision/patch_embed.c
    src/vision/vision_block.c
    src/vision/patch_merger.c
    src/vision/vision_model.c
    src/text/lm_head.c
    src/text/decoder_layer.c
    src/text/text_model.c
    src/generation/kv_cache.c
    src/generation/sampler.c
    src/nn/conv.c
    src/nn/linear.c
    src/nn/attention.c
    src/nn/rope.c
    src/math/matmul.c
    src/math/softmax.c
    src/math/layernorm.c
    src/math/cpu_features.c
    src/tokenizer/bpe_tokenizer.c
)

target_include_directories(test_loader PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/math
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision
    ${CMAKE_CURRENT_SOURCE_DIR}/src/text
    ${CMAKE_CURRENT_SOURCE_DIR}/src/generation
    ${CMAKE_CURRENT_SOURCE_DIR}/src/loader
)

if(MSVC)
    target_link_libraries(test_loader PRIVATE)
else()
    target_link_libraries(test_loader PRIVATE m)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(test_loader PRIVATE OpenMP::OpenMP_C)
endif()

# ============================================================================
# Custom test targets
# ============================================================================
add_custom_target(run_core_tests
    COMMAND test_core
    DEPENDS test_core
    COMMENT "Running core unit tests..."
)

add_custom_target(run_math_tests
    COMMAND test_math
    DEPENDS test_math
    COMMENT "Running math unit tests..."
)

add_custom_target(run_nn_tests
    COMMAND test_nn
    DEPENDS test_nn
    COMMENT "Running neural network unit tests..."
)

add_custom_target(run_vision_tests
    COMMAND test_vision
    DEPENDS test_vision
    COMMENT "Running vision encoder unit tests..."
)

add_custom_target(run_text_tests
    COMMAND test_text
    DEPENDS test_text
    COMMENT "Running text decoder unit tests..."
)

add_custom_target(run_generation_tests
    COMMAND test_generation
    DEPENDS test_generation
    COMMENT "Running generation unit tests..."
)

add_custom_target(run_loader_tests
    COMMAND test_loader
    DEPENDS test_loader
    COMMENT "Running loader & model unit tests..."
)

# Default: run all tests
add_custom_target(run_all_tests
    DEPENDS run_core_tests run_math_tests run_nn_tests run_vision_tests run_text_tests run_generation_tests run_kv_generation_tests run_loader_tests run_batch_tests
    COMMENT "Running all unit tests..."
)

# ============================================================================
# GEMM Benchmark (Tarefa 2.4)
# ============================================================================
add_executable(test_matmul_benchmark
    tests/test_matmul_benchmark.c
    src/math/matmul.c
    src/math/cpu_features.c
)

target_include_directories(test_matmul_benchmark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/math
)

if(MSVC)
    target_link_libraries(test_matmul_benchmark PRIVATE)
else()
    target_link_libraries(test_matmul_benchmark PRIVATE m)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(test_matmul_benchmark PRIVATE OpenMP::OpenMP_C)
endif()

add_custom_target(run_benchmark
    COMMAND test_matmul_benchmark
    DEPENDS test_matmul_benchmark
    COMMENT "Running GEMM benchmark..."
)

# ============================================================================
# Tokenizer Tests
# ============================================================================
add_executable(test_tokenizer
    tests/test_tokenizer.c
    src/tokenizer/bpe_tokenizer.c
)

target_include_directories(test_tokenizer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_link_libraries(test_tokenizer PRIVATE)
else()
    target_link_libraries(test_tokenizer PRIVATE m)
endif()

# ============================================================================
# Workspace Tests (Phase 2)
# ============================================================================
add_executable(test_workspace
    tests/test_workspace.c
)

target_include_directories(test_workspace PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_link_libraries(test_workspace PRIVATE)
else()
    target_link_libraries(test_workspace PRIVATE m)
endif()

# ============================================================================
# Parallel For Tests (Phase 3)
# ============================================================================
add_executable(test_parallel_for
    tests/test_parallel_for.c
)

target_include_directories(test_parallel_for PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_link_libraries(test_parallel_for PRIVATE)
    target_compile_options(test_parallel_for PRIVATE /D_CRT_SECURE_NO_WARNINGS)
else()
    target_link_libraries(test_parallel_for PRIVATE m)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(test_parallel_for PRIVATE OpenMP::OpenMP_C)
endif()

# ============================================================================
# E2E Real Model Test
# ============================================================================
add_executable(test_e2e_real
    tests/test_e2e_real.c
    src/vision/patch_embed.c
    src/vision/vision_block.c
    src/vision/patch_merger.c
    src/vision/vision_model.c
    src/nn/conv.c
    src/nn/linear.c
    src/nn/attention.c
    src/nn/rope.c
    src/math/matmul.c
    src/math/softmax.c
    src/math/layernorm.c
    src/math/elementwise.h
    src/math/cpu_features.c
)

target_include_directories(test_e2e_real PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_link_libraries(test_e2e_real PRIVATE)
else()
    target_link_libraries(test_e2e_real PRIVATE m)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(test_e2e_real PRIVATE OpenMP::OpenMP_C)
endif()

# ============================================================================
# Batch Inference Tests (Tarefa 3.4)
# ============================================================================
add_executable(test_batch
    tests/test_batch_runner.c
    tests/test_batch_inference.c
    src/generation/batch.c
    src/generation/kv_cache.c
    src/generation/sampler.c
    src/glm_ocr_model.c
    src/loader/safetensors.c
    src/loader/weights.c
    src/vision/patch_embed.c
    src/vision/vision_block.c
    src/vision/patch_merger.c
    src/vision/vision_model.c
    src/text/lm_head.c
    src/text/decoder_layer.c
    src/text/text_model.c
    src/nn/conv.c
    src/nn/linear.c
    src/nn/attention.c
    src/nn/rope.c
    src/math/matmul.c
    src/math/softmax.c
    src/math/layernorm.c
    src/math/cpu_features.c
    src/tokenizer/bpe_tokenizer.c
)

target_include_directories(test_batch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/math
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nn
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vision
    ${CMAKE_CURRENT_SOURCE_DIR}/src/text
    ${CMAKE_CURRENT_SOURCE_DIR}/src/generation
    ${CMAKE_CURRENT_SOURCE_DIR}/src/loader
)

if(MSVC)
    target_link_libraries(test_batch PRIVATE)
else()
    target_link_libraries(test_batch PRIVATE m)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(test_batch PRIVATE OpenMP::OpenMP_C)
endif()

add_custom_target(run_batch_tests
    COMMAND test_batch
    DEPENDS test_batch
    COMMENT "Running batch inference tests..."
)

# ============================================================================
# GLM-OCR Plugin DLL
# ============================================================================
add_library(glm_ocr_plugin SHARED
    src/glm_ocr_plugin.c
    src/vision/patch_embed.c
    src/vision/vision_block.c
    src/vision/patch_merger.c
    src/vision/vision_model.c
    src/text/text_model.c
    src/text/decoder_layer.c
    src/text/lm_head.c
    src/generation/kv_cache.c
    src/generation/sampler.c
    src/loader/safetensors.c
    src/tokenizer/bpe_tokenizer.c
    src/nn/conv.c
    src/nn/linear.c
    src/nn/attention.c
    src/nn/rope.c
    src/math/matmul.c
    src/math/softmax.c
    src/math/layernorm.c
    src/math/elementwise.h
    src/math/cpu_features.c
)

target_include_directories(glm_ocr_plugin PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_compile_definitions(glm_ocr_plugin PRIVATE GLM_OCR_EXPORTS)

if(MSVC)
    target_compile_options(glm_ocr_plugin PRIVATE /O2 /analyze:WX-)
else()
    target_compile_options(glm_ocr_plugin PRIVATE -O3)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(glm_ocr_plugin PRIVATE OpenMP::OpenMP_C)
endif()

set_target_properties(glm_ocr_plugin PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/plugins"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/plugins"
)

# Copy plugin DLL to inferencepio plugins/ folder after build
add_custom_command(TARGET glm_ocr_plugin POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:glm_ocr_plugin>
        ${CMAKE_SOURCE_DIR}/../inferencepio/build/$<CONFIG>/plugins/glm_ocr.dll
    COMMENT "Copying plugin to inferencepio plugins/ folder"
)
