"""
Script para aplicar otimizações no lazy_model_loader.cpp
"""
import re

def apply_optimizations():
    # Ler arquivo original
    with open('C:/Users/Admin/Documents/GitHub/Mod/src/inference_pio/plugins/common/lazy_model_loader.cpp', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 1. Adicionar include do loop_fusion.h após buffer_pool.h
    content = re.sub(
        r'(#include "buffer_pool.h"  // #1 Buffer pool)',
        r'\1\n#include "loop_fusion.h"  // #4 Loop fusion',
        content
    )
    
    # 2. Adicionar include do cpu_plugin.h
    content = re.sub(
        r'(#include "loop_fusion.h"  // #4 Loop fusion)',
        r'\1\n#include "../cpu/cpu_plugin.h"  // CPU plugin (OpenMP, AVX2)',
        content
    )
    
    # 3. Adicionar inicialização de constantes pré-computadas em lazy_model_loader_create
    # Encontrar a linha após "loader->current_layer_weights = new LayerWeights();"
    pattern = r'(loader->current_layer_weights = new LayerWeights\(\);)'
    replacement = r'''\1

    // #5 Pre-compute constants (otimização de performance)
    loader->head_dim = 128;  // QWEN3_HEAD_DIM
    loader->num_heads = 16;  // QWEN3_NUM_HEADS
    loader->num_kv_heads = 8;  // QWEN3_NUM_KV_HEADS
    loader->n_rep = loader->num_heads / loader->num_kv_heads;  // 2
    loader->hidden_size = 2048;  // QWEN3_HIDDEN_SIZE
    loader->intermediate_size = 5632;  // QWEN3_INTERMEDIATE_SIZE
    loader->vocab_size = 151936;  // QWEN3_VOCAB_SIZE
    loader->scale_factor = 1.0f / sqrtf((float)loader->head_dim);  // 0.0883883
    loader->rms_epsilon = 1e-6f;

    // #1 Create buffer pool (reutilização de memória)
    loader->buffer_pool = create_buffer_pool(
        1,  // max_batch
        512,  // max_seq_len
        loader->hidden_size,
        loader->intermediate_size,
        loader->num_heads,
        loader->num_kv_heads,
        loader->head_dim
    );'''
    
    content = re.sub(pattern, replacement, content)
    
    # 4. Adicionar destruição do buffer pool em lazy_model_loader_destroy
    # Encontrar a linha "free_layer_weights(loader->current_layer_weights);"
    pattern = r'(free_layer_weights\(loader->current_layer_weights\);)'
    replacement = r'''\1
    }

    // #1 Destroy buffer pool
    if (loader->buffer_pool) {
        destroy_buffer_pool(loader->buffer_pool);
        loader->buffer_pool = NULL;'''
    
    content = re.sub(pattern, replacement, content)
    
    # Escrever arquivo modificado
    with open('C:/Users/Admin/Documents/GitHub/Mod/src/inference_pio/plugins/common/lazy_model_loader.cpp', 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("Otimizações aplicadas com sucesso!")
    print("- #5 Pre-computed constants adicionadas")
    print("- #1 Buffer pool integrado")
    print("- #4 Loop fusion include adicionado")

if __name__ == '__main__':
    apply_optimizations()
