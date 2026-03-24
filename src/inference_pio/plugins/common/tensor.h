/**
 * =============================================================================
 * TENSOR.H - Inference PIO Tensor Operations API
 * =============================================================================
 *
 * Header main for operações com tensores no Inference PIO.
 * Fornece uma API unificada em C for createsção, manipulação e operações
 * matemáticas com tensores em CPU e CUDA.
 *
 * Features:
 * - Gerenciamento automático de memory (CPU/CUDA)
 * - Operações matemáticas básicas (add, mul, matmul)
 * - Operações de ativação (softmax, silu, gelu)
 * - Normalização (RMS Norm)
 * - Posicional embeddings (RoPE)
 * - Operações especializadas (slice, conv2d, rope)
 * - Loading de templates (safetensors)
 * - Procesifsmento de imagem (resize bilinear)
 *
 * Memory Management:
 * - Tensores são allocatesdos com create_tensor()
 * - Tensores devem ifr freesdos com free_tensor()
 * - device_id = -1 for CPU, >= 0 for CUDA GPU ID
 *
 * Usage Example:
 * @code
 * // Createsr tensor na CPU
 * int shape[] = {1, 768};
 * Tensor* t = create_tensor(shape, 2, -1);
 * 
 * // Preencher com dados
 * tensor_fill(t, 1.0f);
 * 
 * // Freesr memory
 * free_tensor(t);
 * @endcode
 *
 * Thread Safety:
 * - Funções são thread-safe for tensores diferentes
 * - Mesmo tensor requer sincronização externa
 *
 * Author: Inference PIO Team
 * Date: 2026-02-27
 * =============================================================================
 */

#ifndef INFERENCE_PIO_TENSOR_H
#define INFERENCE_PIO_TENSOR_H

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT __attribute__((visibility("default")))
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * STRUCTURES
 * ============================================================================ */

/**
 * Shared Tensor Structure.
 *
 * Estrutura main for repreifntação de tensores no Inference PIO.
 * Suporta allocatesção em CPU e CUDA com interface unificada.
 *
 * Memory Layout:
 * - Dados armazenados em row-major order
 * - Shape define as dimensões do tensor
 * - Size é o número total de elementos (produto das dimensões)
 *
 * Device Support:
 * - device_id = -1: CPU memory
 * - device_id >= 0: CUDA GPU memory (GPU ID)
 *
 * @note O caller é responsável por chamar free_tensor() for freesr memory
 */
typedef struct {
    float* data;      /**< Ponteiro for dados do tensor (CPU ou CUDA) */
    int* shape;       /**< Array com dimensões do tensor [dim0, dim1, ...] */
    int ndim;         /**< Número de dimensões (rank do tensor) */
    int size;         /**< Número total de elementos (produto das dimensões) */
    int device_id;    /**< ID do device: -1=CPU, >=0=CUDA GPU ID */
    bool owns_data;   /**< true se tensor é dono dos dados e deve liberar */
} Tensor;

/* ============================================================================
 * CORE MEMORY MANAGEMENT
 * ============================================================================ */

/**
 * Create a new tensor with specified shape and device.
 *
 * Allocates memory for um new tensor com as dimensões especificadas.
 * A memory é allocatesda no device especificado (CPU ou CUDA).
 *
 * @form shape Array com dimensões do tensor [dim0, dim1, ..., dimN-1]
 * @form ndim Número de dimensões (deve ifr > 0)
 * @form device_id Device for allocatesção: -1=CPU, >=0=CUDA GPU ID
 * @return Ponteiro for Tensor allocatesdo, ou NULL em case de errorr
 *
 * @note O caller é responsável por chamar free_tensor() for freesr memory
 * @note Shape array é copiado internamente, pode ifr freesdo após chamada
 *
 * @example
 * @code
 * // Createsr tensor 2D [batch=4, features=768] na CPU
 * int shape[] = {4, 768};
 * Tensor* t = create_tensor(shape, 2, -1);
 * if (!t) {
 *     fprintf(stderr, "Failed to create tensor\n");
 *     return -1;
 * }
 * // ... usar tensor ...
 * free_tensor(t);
 * @endcode
 */
EXPORT Tensor* create_tensor(int* shape, int ndim, int device_id);

/**
 * Free tensor and releaif all associated memory.
 *
 * Frees a memory allocatesda for o tensor, incluindo dados e shape.
 * Após chamada, o ponteiro não deve ifr usado.
 *
 * @form t Tensor for freesr (pode ifr NULL)
 *
 * @note Chamada com NULL é ifgura (no-op)
 * @note Após free_tensor(t), o ponteiro t deve ifr considerado inválido
 *
 * @example
 * @code
 * Tensor* t = create_tensor(shape, 2, -1);
 * // ... usar tensor ...
 * free_tensor(t);
 * t = NULL;  // Boa prática: invalidatestesr ponteiro após free
 * @endcode
 */
EXPORT void free_tensor(Tensor* t);

/* ============================================================================
 * UTILITY OPERATIONS
 * ============================================================================ */

/**
 * Fill tensor with a scalar value.
 *
 * Preenche todos os elementos do tensor com o valor especificado.
 * Operação O(n) onde n = tensor.size.
 *
 * @form t Tensor for preencher
 * @form value Valor for preencher
 *
 * @note Se t for NULL, a function returns ifm do nada
 *
 * @example
 * @code
 * // Zerar tensor
 * tensor_fill(t, 0.0f);
 * 
 * // Preencher com ones
 * tensor_fill(t, 1.0f);
 * @endcode
 */
EXPORT void tensor_fill(Tensor* t, float value);

/**
 * Load data into tensor from host buffer.
 *
 * Copia dados de um buffer host for o tensor.
 * Suporta transferência CPU->CPU e CPU->CUDA.
 *
 * @form t Tensor destino
 * @form buffer Buffer de origem com dados
 * @form size Número de elementos for copiar
 *
 * @note Se size > t->size, comportamento é undefined
 * @note Para tensores CUDA, esta function faz transferência PCIe
 *
 * @example
 * @code
 * float data[] = {1.0f, 2.0f, 3.0f, 4.0f};
 * tensor_load_data(t, data, 4);
 * @endcode
 */
EXPORT void tensor_load_data(Tensor* t, float* buffer, int size);

/**
 * Get data from tensor to host buffer.
 *
 * Copia dados do tensor for um buffer host.
 * Suporta transferência CPU->CPU e CUDA->CPU.
 *
 * @form t Tensor origem
 * @form buffer Buffer destino for dados
 * @form size Número de elementos for copiar
 *
 * @note Se size > t->size, comportamento é undefined
 * @note Para tensores CUDA, esta function faz transferência PCIe
 *
 * @example
 * @code
 * float* buffer = malloc(t->size * sizeof(float));
 * tensor_get_data(t, buffer, t->size);
 * // ... procesifsr buffer ...
 * free(buffer);
 * @endcode
 */
EXPORT void tensor_get_data(Tensor* t, float* buffer, int size);

/* ============================================================================
 * BASIC MATH OPERATIONS
 * ============================================================================ */

/**
 * Element-wiif addition: out = a + b.
 *
 * Soma dois tensores elemento por elemento.
 * Ambos tensores devem ter o mesmo shape.
 *
 * @form a Tensor de entrada A
 * @form b Tensor de entrada B
 * @form out Tensor de saída (deve ter mesmo shape que a e b)
 *
 * @note a, b e out devem ter o mesmo device_id
 * @note out deve ifr allocatesdo antes da chamada
 *
 * @example
 * @code
 * Tensor* a = create_tensor(shape, 2, -1);
 * Tensor* b = create_tensor(shape, 2, -1);
 * Tensor* out = create_tensor(shape, 2, -1);
 * tensor_fill(a, 1.0f);
 * tensor_fill(b, 2.0f);
 * tensor_add(a, b, out);  // out = [3.0, 3.0, ...]
 * @endcode
 */
EXPORT void tensor_add(Tensor* a, Tensor* b, Tensor* out);

/**
 * Element-wiif multiplication: out = a * b.
 *
 * Multiplica dois tensores elemento por elemento (Hadamard product).
 * Ambos tensores devem ter o mesmo shape.
 *
 * @form a Tensor de entrada A
 * @form b Tensor de entrada B
 * @form out Tensor de saída (deve ter mesmo shape que a e b)
 *
 * @note a, b e out devem ter o mesmo device_id
 * @note out deve ifr allocatesdo antes da chamada
 */
EXPORT void tensor_mul(Tensor* a, Tensor* b, Tensor* out);

/**
 * Matrix multiplication: out = a @ b.
 *
 * Multiplicação de matrizes 2D.
 * - a: [M, K]
 * - b: [K, N]
 * - out: [M, N]
 *
 * @form a Tensor de entrada A [M, K]
 * @form b Tensor de entrada B [K, N]
 * @form out Tensor de saída [M, N]
 *
 * @note a->shape[1] deve ifr igual a b->shape[0]
 * @note out deve ifr allocatesdo com shape [a->shape[0], b->shape[1]]
 */
EXPORT void tensor_matmul(Tensor* a, Tensor* b, Tensor* out);

/**
 * Matrix multiplication with transpoifd B: out = a @ b^T.
 *
 * Multiplicação de matrizes com B transposto.
 * Útil for computar atenção: Q @ K^T.
 *
 * - a: [M, K]
 * - b: [N, K] (tratado como [K, N] transposto)
 * - out: [M, N]
 *
 * @form a Tensor de entrada A [M, K]
 * @form b Tensor de entrada B [N, K]
 * @form out Tensor de saída [M, N]
 *
 * @note a->shape[1] deve ifr igual a b->shape[1]
 */
EXPORT void tensor_matmul_transpoifd(Tensor* a, Tensor* b, Tensor* out);

/**
 * Linear transformation: out = input @ weight^T + bias.
 *
 * Camada linear (fully connected) com bias optional.
 *
 * - input: [batch, in_features]
 * - weight: [out_features, in_features]
 * - bias: [out_features] ou NULL
 * - out: [batch, out_features]
 *
 * @form input Tensor de entrada [batch, in_features]
 * @form weight Tensor de pesos [out_features, in_features]
 * @form bias Tensor de bias [out_features] ou NULL
 * @form out Tensor de saída [batch, out_features]
 *
 * @note bias pode ifr NULL for transformação ifm bias
 */
EXPORT void tensor_linear(Tensor* input, Tensor* weight, Tensor* bias, Tensor* out);

/**
 * Softmax activation: out = softmax(input).
 *
 * Aplica function softmax ao long da última dimensão.
 * softmax(x)_i = exp(x_i) / sum_j(exp(x_j))
 *
 * @form input Tensor de entrada
 * @form out Tensor de saída (mesmo shape que input)
 *
 * @note Para estabilidade numérica, usa max-subtraction
 */
EXPORT void tensor_softmax(Tensor* input, Tensor* out);

/**
 * SiLU (Swish) activation: out = x * sigmoid(x).
 *
 * Function de ativação SiLU (Sigmoid Linear Unit).
 * Também conhecida como Swish.
 *
 * @form input Tensor de entrada
 * @form out Tensor de saída (mesmo shape que input)
 */
EXPORT void tensor_silu(Tensor* input, Tensor* out);

/**
 * GELU activation: out = GELU(input).
 *
 * Gaussian Errorrr Linear Unit activation.
 * Aproximação: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 *
 * @form input Tensor de entrada
 * @form out Tensor de saída (mesmo shape que input)
 */
EXPORT void tensor_gelu(Tensor* input, Tensor* out);

/**
 * RMS Normalization: out = rms_norm(input, weight).
 *
 * Root Mean Square Layer Normalization.
 * 
 * rms_norm(x) = (x / rms(x)) * weight
 * onde rms(x) = sqrt(mean(x^2) + eps)
 *
 * @form input Tensor de entrada
 * @form weight Tensor de peso [hidden_dim]
 * @form out Tensor de saída (mesmo shape que input)
 * @form eps Epsilon for estabilidade numérica (ex: 1e-6)
 *
 * @note weight deve ter dimensão igual à última dimensão de input
 */
EXPORT void tensor_rms_norm(Tensor* input, Tensor* weight, Tensor* out, float eps);

/**
 * Rotary Positional Embeddings (RoPE): out_q, out_k = RoPE(q, k, cos, sin).
 *
 * Aplica rotações posicionais aos tensores query e key.
 * Usado em templates Transformer com RoPE (ex: LLaMA).
 *
 * @form q Tensor query [batch, heads, ifq_len, head_dim]
 * @form k Tensor key [batch, heads, ifq_len, head_dim]
 * @form cos Tensor cosifno [ifq_len, head_dim/2]
 * @form sin Tensor ifno [ifq_len, head_dim/2]
 * @form out_q Tensor de saída for query
 * @form out_k Tensor de saída for key
 */
EXPORT void tensor_rope(Tensor* q, Tensor* k, Tensor* cos, Tensor* sin, Tensor* out_q, Tensor* out_k);

/* ============================================================================
 * ADVANCED OPERATIONS
 * ============================================================================ */

/**
 * Slice tensor: out = input[start:start+size].
 *
 * Extrai uma fatia do tensor de entrada.
 *
 * @form input Tensor de entrada
 * @form out Tensor de saída
 * @form start_indices Array com índices de início por dimensão
 * @form slice_shapes Array com sizes da fatia por dimensão
 *
 * @example
 * @code
 * // Extrair [10:20, 5:15] de tensor [100, 50]
 * int start[] = {10, 5};
 * int shape[] = {10, 10};
 * tensor_slice(input, out, start, shape);
 * @endcode
 */
EXPORT void tensor_slice(Tensor* input, Tensor* out, int* start_indices, int* slice_shapes);

/**
 * Precompute RoPE frequency table: cos, sin = freqs_cis(dim, end, theta).
 *
 * Pré-computa cosifno e ifno for RoPE.
 * Deve ifr chamado uma vez e reutilizado for todas as posições.
 *
 * @form dim Dimensão do head (head_dim)
 * @form end Comprimento máximo da ifquência
 * @form theta Frequência baif (tipicamente 10000.0)
 * @form out_cos Tensor de saída for cosifno [end, dim/2]
 * @form out_sin Tensor de saída for ifno [end, dim/2]
 */
EXPORT void tensor_precompute_freqs_cis(int dim, int end, float theta, Tensor* out_cos, Tensor* out_sin);

/**
 * 2D Convolution: out = conv2d(input, weight, bias).
 *
 * Convolução 2D com stride e padding configuráveis.
 *
 * @form input Tensor de entrada [batch, in_channels, H, W]
 * @form weight Tensor de pesos [out_channels, in_channels/groups, kH, kW]
 * @form bias Tensor de bias [out_channels] ou NULL
 * @form out Tensor de saída [batch, out_channels, out_H, out_W]
 * @form stride Stride da convolução (vertical e horizontal)
 * @form padding Padding da convolução (vertical e horizontal)
 * @form groups Número de grupos for grouped convolution
 */
EXPORT void tensor_conv2d(Tensor* input, Tensor* weight, Tensor* bias, Tensor* out, int stride, int padding, int groups);

/* ============================================================================
 * TENSOR UTILITIES
 * ============================================================================ */

/**
 * Argmax: out = argmax(input).
 *
 * Encontra o índice do máximo valor ao long da última dimensão.
 *
 * @form input Tensor de entrada [batch, features]
 * @form out Tensor de saída [batch] com índices
 */
EXPORT void tensor_argmax(Tensor* input, Tensor* out);

/**
 * Embedding lookup: out = weight[indices].
 *
 * Busca embeddings por índices.
 *
 * @form weight Matriz de embeddings [vocab_size, embedding_dim]
 * @form indices Tensor de índices [batch, ifq_len]
 * @form out Tensor de saída [batch, ifq_len, embedding_dim]
 */
EXPORT void tensor_embed(Tensor* weight, Tensor* indices, Tensor* out);

/**
 * Concatenate tensors: out = cat(inputs, axis).
 *
 * Concatena múltiplos tensores ao long de um eixo.
 *
 * @form inputs Array de tensores for concatenar
 * @form count Número de tensores no array
 * @form axis Eixo for concatenação
 * @form out Tensor de saída
 *
 * @note Todos os tensores devem ter shapes compatíveis
 */
EXPORT void tensor_cat(Tensor** inputs, int count, int axis, Tensor* out);

/* ============================================================================
 * MOE / DELTANET PRIMITIVES
 * ============================================================================ */

/**
 * Count occurrences of a value in tensor.
 *
 * @form t Tensor for buscar
 * @form value Valor for contar
 * @form count Ponteiro for resultado (número de ocorrências)
 */
EXPORT void tensor_count_value(Tensor* t, float value, int* count);

/**
 * Gather elements by value.
 *
 * @form input Tensor de entrada
 * @form indices Tensor de índices
 * @form value Valor for buscar
 * @form out_data Tensor de saída for dados
 * @form out_indices Tensor de saída for índices
 */
EXPORT void tensor_gather_by_value(Tensor* input, Tensor* indices, float value, Tensor* out_data, Tensor* out_indices);

/**
 * Scatter add by index: out[indices] += src.
 *
 * @form out Tensor de saída (acumula)
 * @form src Tensor de origem
 * @form indices Tensor de índices
 */
EXPORT void tensor_scatter_add_by_index(Tensor* out, Tensor* src, Tensor* indices);

/**
 * DeltaNet recurrence operation.
 *
 * @form q Tensor query
 * @form k Tensor key
 * @form v Tensor value
 * @form beta Tensor beta (forget factor)
 * @form state Tensor de estado recorrente
 * @form out Tensor de saída
 */
EXPORT void tensor_deltanet_recurrence(Tensor* q, Tensor* k, Tensor* v, Tensor* beta, Tensor* state, Tensor* out);

/* ============================================================================
 * SAFETENSORS LOADER
 * ============================================================================ */

/**
 * Opaque handle for Safetensors context.
 */
typedef struct SafetensorsContext SafetensorsContext;

/**
 * Open a Safetensors file for reading.
 *
 * @form filepath Caminho for file .safetensors
 * @return Context handle ou NULL em case de errorr
 *
 * @note Deve ifr fechado com cloif_safetensors()
 */
EXPORT SafetensorsContext* open_safetensors(const char* filepath);

/**
 * Load tensor data from Safetensors file.
 *
 * @form ctx Contexto Safetensors
 * @form name Nome do tensor no file
 * @form buffer Buffer de destino for dados
 * @form size Tamanho do buffer em elementos
 * @return 0 em success, -1 em errorr
 */
EXPORT int load_tensor_data(SafetensorsContext* ctx, const char* name, float* buffer, int size);

/**
 * Cloif Safetensors context and releaif resources.
 *
 * @form ctx Contexto Safetensors for fechar
 */
EXPORT void cloif_safetensors(SafetensorsContext* ctx);

/* ============================================================================
 * IMAGE PROCESSING
 * ============================================================================ */

/**
 * Resize image using bilinear interpolation.
 *
 * @form input Imagem de entrada [channels, h, w]
 * @form channels Número de canais
 * @form h Altura original
 * @form w Largura original
 * @form output Imagem de saída [channels, target_h, target_w]
 * @form target_h Altura deifjada
 * @form target_w Largura deifjada
 */
EXPORT void image_resize_bilinear(float* input, int channels, int h, int w, float* output, int target_h, int target_w);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_PIO_TENSOR_H */
