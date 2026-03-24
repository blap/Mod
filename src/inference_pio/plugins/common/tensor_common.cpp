/**
 * ============================================================================
 * TENSOR COMMON - Implementação
 * ============================================================================
 *
 * Implementação das funções definidas em tensor_common.h
 *
 * Autor: AI Assistant
 * Data: 2026-03-10
 * ============================================================================
 */

#include "tensor_common.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Versão
// ============================================================================

EXPORT const char* get_tensor_common_version(void) {
    return "1.0.0";
}

// ============================================================================
// Criação e Destruição
// ============================================================================

EXPORT CommonTensor* create_tensor(size_t size) {
    if (size == 0) {
        fprintf(stderr, "[ERRO] create_tensor: size não pode ser zero\n");
        return NULL;
    }
    
    // Alocar struct
    CommonTensor* tensor = (CommonTensor*)malloc(sizeof(CommonTensor));
    if (!tensor) {
        fprintf(stderr, "[ERRO] create_tensor: falha ao alocar struct\n");
        return NULL;
    }
    
    // Inicializar
    memset(tensor, 0, sizeof(CommonTensor));

    // Alocar dados
    tensor->data = (float*)malloc(size * sizeof(float));
    if (!tensor->data) {
        fprintf(stderr, "[ERRO] create_tensor: falha ao alocar dados (%zu bytes)\n", size * sizeof(float));
        free(tensor);
        return NULL;
    }

    // Inicializar dados com zero
    memset(tensor->data, 0, size * sizeof(float));
    
    // Configurar metadata
    tensor->size = size;
    tensor->shape = NULL;
    tensor->ndim = 0;
    tensor->device_id = -1;  // CPU por padrão
    
    return tensor;
}

EXPORT CommonTensor* create_tensor_from_data(size_t size, const float* data) {
    if (size == 0 || !data) {
        fprintf(stderr, "[ERRO] create_tensor_from_data: parâmetros inválidos\n");
        return NULL;
    }

    // Alocar struct
    CommonTensor* tensor = (CommonTensor*)malloc(sizeof(CommonTensor));
    if (!tensor) {
        fprintf(stderr, "[ERRO] create_tensor_from_data: falha ao alocar struct\n");
        return NULL;
    }

    // Inicializar
    memset(tensor, 0, sizeof(CommonTensor));

    // Alocar e copiar dados
    tensor->data = (float*)malloc(size * sizeof(float));
    if (!tensor->data) {
        fprintf(stderr, "[ERRO] create_tensor_from_data: falha ao alocar dados\n");
        free(tensor);
        return NULL;
    }

    memcpy(tensor->data, data, size * sizeof(float));
    
    // Configurar metadata
    tensor->size = size;
    tensor->shape = NULL;
    tensor->ndim = 0;
    tensor->device_id = -1;
    
    return tensor;
}

EXPORT void free_tensor(CommonTensor* tensor) {
    if (!tensor) {
        return;
    }
    
    // Liberar dados
    if (tensor->data) {
        free(tensor->data);
        tensor->data = NULL;
    }
    
    // Liberar shape
    if (tensor->shape) {
        free(tensor->shape);
        tensor->shape = NULL;
    }
    
    // Liberar struct
    free(tensor);
}

// ============================================================================
// Acesso a Dados
// ============================================================================

EXPORT float* get_tensor_data(CommonTensor* tensor) {
    if (!tensor) {
        fprintf(stderr, "[ERRO] get_tensor_data: tensor é NULL\n");
        return NULL;
    }

    if (!tensor->data) {
        fprintf(stderr, "[ERRO] get_tensor_data: tensor->data é NULL\n");
        return NULL;
    }

    return tensor->data;
}

EXPORT size_t get_tensor_size(CommonTensor* tensor) {
    if (!tensor) {
        fprintf(stderr, "[ERRO] get_tensor_size: tensor é NULL\n");
        return 0;
    }
    
    return tensor->size;
}

EXPORT int tensor_get_data_float(CommonTensor* tensor, float* buffer, size_t size) {
    // Validações
    if (!tensor) {
        fprintf(stderr, "[ERRO] tensor_get_data_float: tensor é NULL\n");
        return -1;
    }

    if (!tensor->data) {
        fprintf(stderr, "[ERRO] tensor_get_data_float: tensor->data é NULL\n");
        return -1;
    }

    if (!buffer) {
        fprintf(stderr, "[ERRO] tensor_get_data_float: buffer é NULL\n");
        return -1;
    }

    // Validar tamanho
    if (size > tensor->size) {
        fprintf(stderr, "[ERRO] tensor_get_data_float: buffer muito pequeno (%zu > %zu)\n",
                size, tensor->size);
        return -1;
    }

    // Copiar dados diretamente (float → float, sem conversão)
    size_t copy_size = (size < tensor->size) ? size : tensor->size;
    memcpy(buffer, tensor->data, copy_size * sizeof(float));

    return (int)copy_size;
}

EXPORT int tensor_get_data_double(CommonTensor* tensor, double* buffer, size_t size) {
    // Validações
    if (!tensor || !tensor->data || !buffer) {
        fprintf(stderr, "[ERRO] tensor_get_data_double: parâmetros inválidos\n");
        return -1;
    }

    // Validar tamanho
    if (size > tensor->size) {
        fprintf(stderr, "[ERRO] tensor_get_data_double: buffer muito pequeno (%zu > %zu)\n",
                size, tensor->size);
        return -1;
    }

    // Copiar dados com conversão (float → double)
    size_t copy_size = (size < tensor->size) ? size : tensor->size;
    for (size_t i = 0; i < copy_size; i++) {
        buffer[i] = (double)tensor->data[i];
    }

    return (int)copy_size;
}

EXPORT int tensor_set_data_float(CommonTensor* tensor, const float* buffer, size_t size) {
    // Validações
    if (!tensor || !tensor->data || !buffer) {
        fprintf(stderr, "[ERRO] tensor_set_data_float: parâmetros inválidos\n");
        return -1;
    }

    // Copiar dados diretamente (float → float, sem conversão)
    size_t copy_size = (size < tensor->size) ? size : tensor->size;
    memcpy(tensor->data, buffer, copy_size * sizeof(float));

    return (int)copy_size;
}

EXPORT int tensor_set_data_double(CommonTensor* tensor, const double* buffer, size_t size) {
    // Validações
    if (!tensor || !tensor->data || !buffer) {
        fprintf(stderr, "[ERRO] tensor_set_data_double: parâmetros inválidos\n");
        return -1;
    }

    // Copiar dados com conversão (double → float)
    size_t copy_size = (size < tensor->size) ? size : tensor->size;
    for (size_t i = 0; i < copy_size; i++) {
        tensor->data[i] = (float)buffer[i];
    }

    return (int)copy_size;
}

// ============================================================================
// Shape
// ============================================================================

EXPORT int get_tensor_ndim(CommonTensor* tensor) {
    if (!tensor) {
        fprintf(stderr, "[ERRO] get_tensor_ndim: tensor é NULL\n");
        return -1;
    }
    
    return tensor->ndim;
}

EXPORT int* get_tensor_shape(CommonTensor* tensor) {
    if (!tensor) {
        fprintf(stderr, "[ERRO] get_tensor_shape: tensor é NULL\n");
        return NULL;
    }
    
    return tensor->shape;
}

EXPORT int set_tensor_shape(CommonTensor* tensor, const int* shape, int ndim) {
    if (!tensor) {
        fprintf(stderr, "[ERRO] set_tensor_shape: tensor é NULL\n");
        return -1;
    }
    
    if (ndim < 0) {
        fprintf(stderr, "[ERRO] set_tensor_shape: ndim não pode ser negativo\n");
        return -1;
    }
    
    // Liberar shape antigo
    if (tensor->shape) {
        free(tensor->shape);
        tensor->shape = NULL;
    }
    
    // Se ndim == 0, não alocar shape
    if (ndim == 0) {
        tensor->ndim = 0;
        return 0;
    }
    
    // Alocar e copiar shape
    tensor->shape = (int*)malloc(ndim * sizeof(int));
    if (!tensor->shape) {
        fprintf(stderr, "[ERRO] set_tensor_shape: falha ao alocar shape\n");
        return -1;
    }
    
    memcpy(tensor->shape, shape, ndim * sizeof(int));
    tensor->ndim = ndim;
    
    return 0;
}

// ============================================================================
// Device
// ============================================================================

EXPORT int get_tensor_device(CommonTensor* tensor) {
    if (!tensor) {
        fprintf(stderr, "[ERRO] get_tensor_device: tensor é NULL\n");
        return -1;
    }
    
    return tensor->device_id;
}

EXPORT int set_tensor_device(CommonTensor* tensor, int device_id) {
    if (!tensor) {
        fprintf(stderr, "[ERRO] set_tensor_device: tensor é NULL\n");
        return -1;
    }
    
    tensor->device_id = device_id;
    return 0;
}

// ============================================================================
// Utilitários
// ============================================================================

EXPORT int is_tensor_valid(CommonTensor* tensor) {
    if (!tensor) {
        return 0;
    }
    
    if (!tensor->data) {
        return 0;
    }
    
    if (tensor->size == 0) {
        return 0;
    }
    
    if (tensor->ndim < 0) {
        return 0;
    }
    
    return 1;
}

EXPORT void print_tensor_info(CommonTensor* tensor) {
    if (!tensor) {
        printf("[Tensor] NULL\n");
        return;
    }
    
    printf("[Tensor]\n");
    printf("  data: %p\n", (void*)tensor->data);
    printf("  size: %zu\n", tensor->size);
    printf("  ndim: %d\n", tensor->ndim);
    printf("  device_id: %d\n", tensor->device_id);
    
    if (tensor->shape && tensor->ndim > 0) {
        printf("  shape: [");
        for (int i = 0; i < tensor->ndim; i++) {
            printf("%d", tensor->shape[i]);
            if (i < tensor->ndim - 1) printf(", ");
        }
        printf("]\n");
    }
    
    printf("  valid: %s\n", is_tensor_valid(tensor) ? "YES" : "NO");
}

#ifdef __cplusplus
}
#endif
