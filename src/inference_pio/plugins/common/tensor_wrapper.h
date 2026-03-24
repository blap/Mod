/**
 * ============================================================================
 * TENSOR WRAPPER - Conversão entre Tensor e CommonTensor
 * ============================================================================
 *
 * Wrapper para converter entre:
 * - Tensor (tensor.h) - usada por lazy_model_loader
 * - CommonTensor (tensor_common.h) - struct unificada
 *
 * Autor: AI Assistant
 * Data: 2026-03-10
 * ============================================================================
 */

#ifndef TENSOR_WRAPPER_H
#define TENSOR_WRAPPER_H

#include "tensor.h"
#include "tensor_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Converter Tensor (float*) para CommonTensor (double*).
 *
 * @param tensor Ponteiro para Tensor (float)
 * @return CommonTensor* convertido, ou NULL se erro
 *
 * Nota: Aloca nova memória para dados double.
 *       Caller deve chamar free_tensor() no resultado.
 */
static inline CommonTensor* tensor_to_common_tensor(Tensor* tensor) {
    if (!tensor || !tensor->data) {
        return NULL;
    }
    
    // Criar CommonTensor
    CommonTensor* common = create_tensor((size_t)tensor->size);
    if (!common) {
        return NULL;
    }
    
    // Converter float → double
    for (int i = 0; i < tensor->size; i++) {
        common->data[i] = (double)tensor->data[i];
    }
    
    // Copiar metadata
    common->ndim = tensor->ndim;
    common->device_id = tensor->device_id;
    
    // Copiar shape
    if (tensor->shape && tensor->ndim > 0) {
        set_tensor_shape(common, tensor->shape, tensor->ndim);
    }
    
    return common;
}

/**
 * Converter CommonTensor (double*) para Tensor (float*).
 *
 * @param common Ponteiro para CommonTensor (double)
 * @return Tensor* convertido, ou NULL se erro
 *
 * Nota: Aloca nova memória para dados float.
 *       Caller deve chamar free_tensor() no resultado.
 */
static inline Tensor* common_tensor_to_tensor(CommonTensor* common) {
    if (!common || !common->data) {
        return NULL;
    }
    
    // Criar Tensor
    Tensor* tensor = (Tensor*)malloc(sizeof(Tensor));
    if (!tensor) {
        return NULL;
    }
    
    tensor->size = (int)common->size;
    tensor->ndim = common->ndim;
    tensor->device_id = common->device_id;
    
    // Alocar dados float
    tensor->data = (float*)malloc(tensor->size * sizeof(float));
    if (!tensor->data) {
        free(tensor);
        return NULL;
    }
    
    // Converter double → float
    for (int i = 0; i < tensor->size; i++) {
        tensor->data[i] = (float)common->data[i];
    }
    
    // Copiar shape
    if (common->shape && common->ndim > 0) {
        tensor->shape = (int*)malloc(common->ndim * sizeof(int));
        if (tensor->shape) {
            for (int i = 0; i < common->ndim; i++) {
                tensor->shape[i] = common->shape[i];
            }
        }
    } else {
        tensor->shape = NULL;
    }
    
    return tensor;
}

/**
 * Obter tamanho do Tensor usando tensor_common.
 *
 * @param tensor Ponteiro para Tensor
 * @return Tamanho do tensor
 */
static inline size_t tensor_get_size_compat(Tensor* tensor) {
    if (!tensor) return 0;
    return (size_t)tensor->size;
}

/**
 * Obter dados do Tensor como float buffer.
 *
 * @param tensor Ponteiro para Tensor
 * @param buffer Buffer de destino
 * @param size Número de elementos
 * @return 0 se sucesso, -1 se erro
 */
static inline int tensor_get_data_compat(Tensor* tensor, float* buffer, size_t size) {
    if (!tensor || !tensor->data || !buffer) {
        return -1;
    }
    
    size_t copy_size = (size < (size_t)tensor->size) ? size : (size_t)tensor->size;
    for (size_t i = 0; i < copy_size; i++) {
        buffer[i] = tensor->data[i];
    }
    
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* TENSOR_WRAPPER_H */
