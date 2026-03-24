"""
Script para adicionar bibliotecas de otimização no CMakeLists.txt
"""

def add_optimization_libraries():
    # Ler arquivo original
    with open(r'C:\Users\Admin\Documents\GitHub\Mod\CMakeLists.txt', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Encontrar a seção "# Lazy Model Loader (NEW - 2026-03-06)"
    target_section = "# Lazy Model Loader (NEW - 2026-03-06)"
    
    # Novo conteúdo para as bibliotecas de otimização
    optimization_libs = '''# ============================================================================
# NEW PERFORMANCE OPTIMIZATIONS FOR QWEN3-VL-2B (2026-03-07)
# ============================================================================

# ============================================================================
# Library: Buffer Pool (Memory Reuse)
# ============================================================================
add_library(buffer_pool SHARED
    src/inference_pio/plugins/common/buffer_pool.cpp
)

target_include_directories(buffer_pool PRIVATE ${COMMON_INCLUDE_DIRS})

set_target_properties(buffer_pool PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/common"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/common"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/common"
)

if(WIN32 AND MSVC)
    set_target_properties(buffer_pool PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS TRUE
    )
endif()

# ============================================================================
# Library: Loop Fusion (Fused Operations)
# ============================================================================
add_library(loop_fusion SHARED
    src/inference_pio/plugins/common/loop_fusion.cpp
)

target_include_directories(loop_fusion PRIVATE ${COMMON_INCLUDE_DIRS})

if(OpenMP_CXX_FOUND)
    target_link_libraries(loop_fusion PRIVATE OpenMP::OpenMP_CXX)
endif()

set_target_properties(loop_fusion PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/common"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/common"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/common"
)

if(WIN32 AND MSVC)
    target_compile_options(loop_fusion PRIVATE /openmp)
    set_target_properties(loop_fusion PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS TRUE
    )
endif()

# ============================================================================
# Library: CPU Plugin (OpenMP + AVX2 Kernels)
# ============================================================================
add_library(cpu_plugin SHARED
    src/inference_pio/plugins/cpu/cpu_plugin.cpp
    src/inference_pio/plugins/cpu/openmp_kernels.cpp
)

target_include_directories(cpu_plugin PRIVATE 
    ${COMMON_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cpu
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(cpu_plugin PRIVATE OpenMP::OpenMP_CXX)
endif()

set_target_properties(cpu_plugin PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cpu"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cpu"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cpu"
)

if(WIN32 AND MSVC)
    target_compile_options(cpu_plugin PRIVATE /openmp /arch:AVX2)
    set_target_properties(cpu_plugin PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS TRUE
    )
endif()

# ============================================================================
# Library: AVX2 Kernels (x86_64 Vectorization)
# ============================================================================
add_library(avx2_kernels SHARED
    src/inference_pio/plugins/cpu/avx2_kernels.cpp
)

target_include_directories(avx2_kernels PRIVATE 
    ${COMMON_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cpu
)

set_target_properties(avx2_kernels PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cpu"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cpu"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cpu"
)

if(WIN32 AND MSVC)
    target_compile_options(avx2_kernels PRIVATE /arch:AVX2)
    set_target_properties(avx2_kernels PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS TRUE
    )
else()
    target_compile_options(avx2_kernels PRIVATE -mavx2 -mfma)
endif()

'''
    
    # Inserir antes da seção do lazy_model_loader
    content = content.replace(target_section, optimization_libs + target_section)
    
    # Adicionar buffer_pool e loop_fusion nas dependências do lazy_model_loader
    old_deps = '''target_link_libraries(lazy_model_loader PRIVATE
    tensor_ops
    activations_unified
    gqa
    swiglu_mlp
    lm_head_matmul_tensor
    rms_norm
)'''
    
    new_deps = '''target_link_libraries(lazy_model_loader PRIVATE
    tensor_ops
    activations_unified
    gqa
    swiglu_mlp
    lm_head_matmul_tensor
    rms_norm
    buffer_pool
    loop_fusion
    cpu_plugin
)'''
    
    content = content.replace(old_deps, new_deps)
    
    # Adicionar na lista de INSTALL_TARGETS
    install_section = 'set(INSTALL_TARGETS'
    if 'buffer_pool' not in content.split(install_section)[1].split(')')[0]:
        content = content.replace(
            '    tensor_ops',
            '    tensor_ops\n    # Performance optimizations\n    buffer_pool\n    loop_fusion\n    cpu_plugin\n    avx2_kernels'
        )
    
    # Escrever arquivo modificado
    with open(r'C:\Users\Admin\Documents\GitHub\Mod\CMakeLists.txt', 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("Bibliotecas de otimização adicionadas com sucesso!")
    print("- buffer_pool")
    print("- loop_fusion")
    print("- cpu_plugin")
    print("- avx2_kernels")

if __name__ == '__main__':
    add_optimization_libraries()
