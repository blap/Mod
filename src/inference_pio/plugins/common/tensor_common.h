/**
 * ============================================================================
 * TENSOR COMMON - Definição Unificada de Tensor
 * ============================================================================
 *
 * Este arquivo define a estrutura comum de tensor para interoperabilidade
 * entre todas as DLLs do projeto Qwen3-VL-2B.
 *
 * Todas as DLLs que manipulam tensores DEVEM usar esta estrutura:
 * - lazy_model_loader.dll
 * - tensor_ops.dll
 * - libgqa.dll
 * - libswiglu_tensor_direct.dll
 * - attention_tensor_direct.dll
 * - lm_head_matmul_tensor.dll
 * - E outras...
 *
 * Autor: AI Assistant
 * Data: 2026-03-10
 * ============================================================================
 */

#ifndef TENSOR_COMMON_H
#define TENSOR_COMMON_H

#include <stdint.h>
#include <stddef.h>

// Incluir exports.h para definição de EXPORT
#include "exports.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// CommonTensor - Estrutura Unificada de Tensor
// ============================================================================

/**
 * Estrutura comum de tensor para interoperabilidade entre DLLs.
 *
 * Esta estrutura é usada por TODAS as funções que manipulam tensores
 * no projeto Qwen3-VL-2B.
 *
 * Layout de memória:
 * - data: Ponteiro para dados (float precision)
 * - size: Número total de elementos
 * - shape: Array com dimensões do tensor
 * - ndim: Número de dimensões
 * - device_id: -1 para CPU, >=0 para GPU
 *
 * Exemplo de uso:
 *   CommonTensor* t = create_tensor(1024);
 *   tensor_get_data_float(t, buffer, 1024);
 *   free_tensor(t);
 */
typedef struct {
    float* data;        /**< Ponteiro para dados do tensor (float precision) */
    size_t size;        /**< Número total de elementos no tensor */
    int* shape;         /**< Array com dimensões [dim0, dim1, ...] */
    int ndim;           /**< Número de dimensões (rank do tensor) */
    int device_id;      /**< ID do dispositivo: -1=CPU, 0=GPU0, 1=GPU1, ... */
    int reserved[3];    /**< Reservado para uso futuro (alinhamento) */
} CommonTensor;

// ============================================================================
// Funções de Criação e Destruição
// ============================================================================

/**
 * Criar um novo tensor vazio.
 *
 * @param size Número de elementos
 * @return Ponteiro para CommonTensor, ou NULL se falhar
 *
 * Exemplo:
 *   CommonTensor* t = create_tensor(1024);
 *   if (!t) { /* erro *\/ }
 */
EXPORT CommonTensor* create_tensor(size_t size);

/**
 * Criar tensor com dados iniciais.
 *
 * @param size Número de elementos
 * @param data Dados iniciais (copia os dados)
 * @return Ponteiro para CommonTensor, ou NULL se falhar
 */
EXPORT CommonTensor* create_tensor_from_data(size_t size, const float* data);

/**
 * Liberar tensor e sua memória.
 *
 * @param tensor Ponteiro para tensor a ser liberado
 *
 * Exemplo:
 *   CommonTensor* t = create_tensor(1024);
 *   // ... usar tensor ...
 *   free_tensor(t);
 */
EXPORT void free_tensor(CommonTensor* tensor);

// ============================================================================
// Funções de Acesso a Dados
// ============================================================================

/**
 * Obter ponteiro para dados do tensor.
 *
 * @param tensor Ponteiro para CommonTensor
 * @return Ponteiro para array de floats, ou NULL se tensor inválido
 *
 * Exemplo:
 *   float* data = get_tensor_data(tensor);
 *   if (data) { printf("%f\n", data[0]); }
 */
EXPORT float* get_tensor_data(CommonTensor* tensor);

/**
 * Obter tamanho do tensor (número de elementos).
 *
 * @param tensor Ponteiro para CommonTensor
 * @return Número de elementos, ou 0 se tensor inválido
 */
EXPORT size_t get_tensor_size(CommonTensor* tensor);

/**
 * Copiar dados do tensor para buffer float.
 *
 * @param tensor Ponteiro para CommonTensor
 * @param buffer Buffer de destino (deve ter tamanho >= tensor->size)
 * @param size Número de elementos para copiar
 * @return Número de elementos copiados, ou -1 se erro
 *
 * Exemplo:
 *   float buffer[1024];
 *   tensor_get_data_float(tensor, buffer, 1024);
 */
EXPORT int tensor_get_data_float(CommonTensor* tensor, float* buffer, size_t size);

/**
 * Copiar dados do tensor para buffer double (conversão float → double).
 *
 * @param tensor Ponteiro para CommonTensor
 * @param buffer Buffer de destino (deve ter tamanho >= tensor->size)
 * @param size Número de elementos para copiar
 * @return Número de elementos copiados, ou -1 se erro
 */
EXPORT int tensor_get_data_double(CommonTensor* tensor, double* buffer, size_t size);

/**
 * Copiar dados do buffer para tensor.
 *
 * @param tensor Ponteiro para CommonTensor
 * @param buffer Buffer de origem
 * @param size Número de elementos para copiar
 * @return Número de elementos copiados, ou -1 se erro
 */
EXPORT int tensor_set_data_float(CommonTensor* tensor, const float* buffer, size_t size);

/**
 * Copiar dados do buffer double para tensor (conversão double → float).
 *
 * @param tensor Ponteiro para CommonTensor
 * @param buffer Buffer de origem
 * @param size Número de elementos para copiar
 * @return Número de elementos copiados, ou -1 se erro
 */
EXPORT int tensor_set_data_double(CommonTensor* tensor, const double* buffer, size_t size);

// ============================================================================
// Funções de Shape
// ============================================================================

/**
 * Obter número de dimensões do tensor.
 *
 * @param tensor Ponteiro para CommonTensor
 * @return Número de dimensões (ndim), ou -1 se tensor inválido
 */
EXPORT int get_tensor_ndim(CommonTensor* tensor);

/**
 * Obter shape do tensor.
 *
 * @param tensor Ponteiro para CommonTensor
 * @return Array de inteiros com dimensões, ou NULL se tensor inválido
 *
 * Exemplo:
 *   int* shape = get_tensor_shape(tensor);
 *   if (shape && tensor->ndim == 2) {
 *       printf("Tensor %dx%d\n", shape[0], shape[1]);
 *   }
 */
EXPORT int* get_tensor_shape(CommonTensor* tensor);

/**
 * Definir shape do tensor.
 *
 * @param tensor Ponteiro para CommonTensor
 * @param shape Array de inteiros com novas dimensões
 * @param ndim Número de dimensões
 * @return 0 se sucesso, -1 se erro
 */
EXPORT int set_tensor_shape(CommonTensor* tensor, const int* shape, int ndim);

// ============================================================================
// Funções de Device
// ============================================================================

/**
 * Obter device ID do tensor.
 *
 * @param tensor Ponteiro para CommonTensor
 * @return Device ID: -1=CPU, 0=GPU0, 1=GPU1, ...
 */
EXPORT int get_tensor_device(CommonTensor* tensor);

/**
 * Definir device ID do tensor.
 *
 * @param tensor Ponteiro para CommonTensor
 * @param device_id Device ID: -1=CPU, 0=GPU0, 1=GPU1, ...
 * @return 0 se sucesso, -1 se erro
 */
EXPORT int set_tensor_device(CommonTensor* tensor, int device_id);

// ============================================================================
// Funções Utilitárias
// ============================================================================

/**
 * Obter versão da biblioteca tensor_common.
 *
 * @return String com versão (ex: "1.0.0")
 */
EXPORT const char* get_tensor_common_version(void);

/**
 * Verificar se tensor é válido.
 *
 * @param tensor Ponteiro para CommonTensor
 * @return 1 se válido, 0 se inválido
 */
EXPORT int is_tensor_valid(CommonTensor* tensor);

/**
 * Imprimir informações do tensor (debug).
 *
 * @param tensor Ponteiro para CommonTensor
 */
EXPORT void print_tensor_info(CommonTensor* tensor);

#ifdef __cplusplus
}
#endif

#endif /* TENSOR_COMMON_H */
