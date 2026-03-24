/**
 * =============================================================================
 * TMA (Tensor Memory Accelerator) Emulation for Pascal
 * =============================================================================
 * 
 * @file tma_emulation.h
 * 
 * @brief Emulação de TMA para arquiteturas Pascal (sm_61)
 * 
 * @details
 * Em Hopper (sm_90+): Hardware DMA dedicado com zero thread occupancy
 * Em Pascal (sm_61): Threads dedicados executam copy manual via shared memory
 * 
 * Esta emulação fornece interface idêntica ao TMA real do CUTE DSL,
 * permitindo portabilidade de código entre arquiteturas.
 * 
 * Características:
 * - Async copy: Global Memory → Shared Memory
 * - Async store: Shared Memory → Global Memory
 * - Barrier synchronization emulada via atomics
 * - Double/triple buffering support
 * - Prefetch hints para otimização
 * 
 * Arquitetura: sm_61 (Pascal - GTX 10xx)
 * CUDA: 12.9+
 * 
 * @author Inference PIO Team
 * @date 2026-03-16
 * =============================================================================
 */

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * CONSTANTES E DEFINIÇÕES
 * ============================================================================ */

#define TMA_MAX_PENDING_COPIES 8        /**< Máximo de cópias pendentes */
#define TMA_MAX_TILE_SIZE 256           /**< Tamanho máximo de tile */
#define TMA_WARP_SIZE 32                /**< Warp size fixo */
#define TMA_CACHE_LINE_SIZE 128         /**< Cache line size em bytes */

/* ============================================================================
 * ESTRUTURAS DE DADOS
 * ============================================================================ */

/**
 * @brief TMA Descriptor - Descreve operação de copy
 * 
 * Estrutura que contém todas as informações necessárias para
 * executar uma operação de transferência de dados.
 */
struct TmaDescriptor {
    void* gmem_ptr;         /**< Global memory pointer */
    void* smem_ptr;         /**< Shared memory pointer */
    size_t gmem_stride;     /**< Stride em global memory (bytes) */
    size_t smem_stride;     /**< Stride em shared memory (bytes) */
    int tile_m;             /**< Tile dimension M (rows) */
    int tile_n;             /**< Tile dimension N (cols) */
    int elem_size;          /**< Element size em bytes */
    int64_t gmem_offset;    /**< Offset em global memory */
    int64_t smem_offset;    /**< Offset em shared memory */
};

/**
 * @brief TMA Copy State - Estado para operações pendentes
 * 
 * Mantém o estado de cada operação de copy assíncrona.
 */
struct TmaCopyState {
    bool pending;           /**< Copy pendente? */
    bool completed;         /**< Copy completada? */
    int stage;              /**< Stage do pipeline */
    uint64_t mbarrier;      /**< Barrier para sync (emulado) */
    int copy_id;            /**< ID da cópia */
    size_t bytes_to_copy;   /**< Total de bytes para copiar */
    size_t bytes_copied;    /**< Bytes já copiados */
};

/**
 * @brief TMA Barrier - Barrier emulada para sincronização
 * 
 * Implementa barrier via atomic operations para Pascal.
 */
struct TmaBarrier {
    unsigned int* counter;  /**< Counter atômico */
    unsigned int expected;  /**< Valor esperado */
    unsigned int phase;     /**< Fase atual */
};

/* ============================================================================
 * TMA EMULATOR CLASS
 * ============================================================================ */

/**
 * @brief TMA Emulator Class
 * 
 * Emula as operações TMA de Hopper em hardware Pascal.
 * 
 * Uso típico:
 * @code
 * __shared__ float smem_buffer[TILE_SIZE];
 * TmaEmulator tma;
 * tma.init();
 * 
 * TmaDescriptor desc = make_tma_copy_desc(gmem, smem, M, N, sizeof(float), ...);
 * tma.load_async(desc);
 * tma.wait_pending(0);
 * @endcode
 */
class TmaEmulator {
private:
    TmaCopyState pending_copies[TMA_MAX_PENDING_COPIES];  /**< Estado das cópias */
    int next_copy_id;                                      /**< Próximo ID disponível */
    int active_mask;                                       /**< Máscara de cópias ativas */
    
    /**
     * @brief Obter próximo slot de copy disponível
     * @return ID do slot ou -1 se nenhum disponível
     */
    __device__ __forceinline__ int get_next_slot() {
        for (int i = 0; i < TMA_MAX_PENDING_COPIES; i++) {
            if (!pending_copies[i].pending) {
                return i;
            }
        }
        return -1;  // Sem slots disponíveis
    }
    
    /**
     * @brief Executar copy thread-safe
     * @param desc Descriptor da operação
     * @param copy_id ID da cópia
     */
    __device__ __forceinline__ void execute_copy(
        const TmaDescriptor& desc,
        int copy_id
    ) {
        int tid = threadIdx.x + threadIdx.y * blockDim.x;
        int total_threads = blockDim.x * blockDim.y;

        // Calcular tamanho total em elementos
        size_t elements_total = (size_t)desc.tile_m * desc.tile_n;

        // Cada thread copia uma parte dos dados
        size_t elements_per_thread = (elements_total + total_threads - 1) / total_threads;
        size_t thread_start = tid * elements_per_thread;
        size_t thread_end = min(thread_start + elements_per_thread, elements_total);

        // Barrier antes do copy
        __syncthreads();

        // Executar copy
        for (size_t i = thread_start; i < thread_end; i++) {
            int row = i / desc.tile_n;
            int col = i % desc.tile_n;

            // Calcular offsets em elementos
            // Stride já está em elementos se foi passado como tile_n
            size_t gmem_offset = row * (desc.gmem_stride / desc.elem_size) + col;
            size_t smem_offset = row * (desc.smem_stride / desc.elem_size) + col;

            // Copy baseado no element size
            if (desc.elem_size == sizeof(float)) {
                float* gmem_float = (float*)desc.gmem_ptr;
                float* smem_float = (float*)desc.smem_ptr;
                smem_float[smem_offset] = gmem_float[gmem_offset];
            } else if (desc.elem_size == sizeof(half)) {
                half* gmem_half = (half*)desc.gmem_ptr;
                half* smem_half = (half*)desc.smem_ptr;
                smem_half[smem_offset] = gmem_half[gmem_offset];
            } else if (desc.elem_size == sizeof(double)) {
                double* gmem_double = (double*)desc.gmem_ptr;
                double* smem_double = (double*)desc.smem_ptr;
                smem_double[smem_offset] = gmem_double[gmem_offset];
            } else {
                // Fallback para byte copy
                uint8_t* gmem_byte = (uint8_t*)desc.gmem_ptr;
                uint8_t* smem_byte = (uint8_t*)desc.smem_ptr;
                for (int b = 0; b < desc.elem_size; b++) {
                    smem_byte[smem_offset * desc.elem_size + b] =
                        gmem_byte[gmem_offset * desc.elem_size + b];
                }
            }
        }

        // Barrier após o copy
        __syncthreads();

        // Atualizar estado
        pending_copies[copy_id].bytes_copied = elements_total * desc.elem_size;
        pending_copies[copy_id].completed = true;
    }

public:
    /**
     * @brief Inicializar TMA Emulator
     * 
     * Zera todos os estados de cópias pendentes.
     */
    __device__ __forceinline__ void init() {
        #pragma unroll
        for (int i = 0; i < TMA_MAX_PENDING_COPIES; i++) {
            pending_copies[i].pending = false;
            pending_copies[i].completed = false;
            pending_copies[i].stage = 0;
            pending_copies[i].mbarrier = 0;
            pending_copies[i].copy_id = i;
            pending_copies[i].bytes_to_copy = 0;
            pending_copies[i].bytes_copied = 0;
        }
        next_copy_id = 0;
        active_mask = 0;
    }
    
    /**
     * @brief TMA Load: Global → Shared (async)
     * 
     * Inicia transferência assíncrona da memória global para shared memory.
     * 
     * @param desc TMA descriptor com parâmetros da transferência
     * @param smem_offset Offset adicional em shared memory (default: 0)
     * @param gmem_offset Offset adicional em global memory (default: 0)
     */
    __device__ __forceinline__ void load_async(
        const TmaDescriptor& desc,
        int smem_offset = 0,
        int gmem_offset = 0
    ) {
        int copy_id = get_next_slot();
        if (copy_id < 0) {
            // Sem slots disponíveis, esperar o primeiro completar
            wait_pending(0);
            copy_id = 0;
        }
        
        // Configurar estado
        pending_copies[copy_id].pending = true;
        pending_copies[copy_id].completed = false;
        pending_copies[copy_id].stage = 0;
        pending_copies[copy_id].bytes_to_copy = 
            (size_t)desc.tile_m * desc.tile_n * desc.elem_size;
        pending_copies[copy_id].bytes_copied = 0;
        
        // Aplicar offsets
        TmaDescriptor desc_with_offset = desc;
        if (smem_offset != 0) {
            desc_with_offset.smem_ptr = 
                (uint8_t*)desc.smem_ptr + smem_offset * desc.elem_size;
        }
        if (gmem_offset != 0) {
            desc_with_offset.gmem_ptr = 
                (uint8_t*)desc.gmem_ptr + gmem_offset * desc.elem_size;
        }
        
        // Executar copy
        execute_copy(desc_with_offset, copy_id);
        
        next_copy_id = (copy_id + 1) % TMA_MAX_PENDING_COPIES;
    }
    
    /**
     * @brief TMA Store: Shared → Global (async)
     * 
     * Inicia transferência assíncrona da shared memory para global memory.
     * 
     * @param desc TMA descriptor com parâmetros da transferência
     * @param smem_offset Offset adicional em shared memory (default: 0)
     * @param gmem_offset Offset adicional em global memory (default: 0)
     */
    __device__ __forceinline__ void store_async(
        const TmaDescriptor& desc,
        int smem_offset = 0,
        int gmem_offset = 0
    ) {
        int copy_id = get_next_slot();
        if (copy_id < 0) {
            wait_pending(0);
            copy_id = 0;
        }
        
        // Configurar estado
        pending_copies[copy_id].pending = true;
        pending_copies[copy_id].completed = false;
        pending_copies[copy_id].bytes_to_copy = 
            (size_t)desc.tile_m * desc.tile_n * desc.elem_size;
        
        // Aplicar offsets
        TmaDescriptor desc_with_offset = desc;
        if (smem_offset != 0) {
            desc_with_offset.smem_ptr = 
                (uint8_t*)desc.smem_ptr + smem_offset * desc.elem_size;
        }
        if (gmem_offset != 0) {
            desc_with_offset.gmem_ptr = 
                (uint8_t*)desc.gmem_ptr + gmem_offset * desc.elem_size;
        }
        
        // Executar copy (direção inversa)
        int tid = threadIdx.x + threadIdx.y * blockDim.x;
        int total_threads = blockDim.x * blockDim.y;

        size_t elements_total = (size_t)desc_with_offset.tile_m * desc_with_offset.tile_n;
        size_t elements_per_thread = (elements_total + total_threads - 1) / total_threads;
        size_t thread_start = tid * elements_per_thread;
        size_t thread_end = min(thread_start + elements_per_thread, elements_total);

        __syncthreads();

        for (size_t i = thread_start; i < thread_end; i++) {
            int row = i / desc_with_offset.tile_n;
            int col = i % desc_with_offset.tile_n;

            // Calcular offsets em elementos
            size_t gmem_offset = row * (desc_with_offset.gmem_stride / desc_with_offset.elem_size) + col;
            size_t smem_offset = row * (desc_with_offset.smem_stride / desc_with_offset.elem_size) + col;

            if (desc_with_offset.elem_size == sizeof(float)) {
                float* gmem_float = (float*)desc_with_offset.gmem_ptr;
                float* smem_float = (float*)desc_with_offset.smem_ptr;
                gmem_float[gmem_offset] = smem_float[smem_offset];
            } else if (desc_with_offset.elem_size == sizeof(half)) {
                half* gmem_half = (half*)desc_with_offset.gmem_ptr;
                half* smem_half = (half*)desc_with_offset.smem_ptr;
                gmem_half[gmem_offset] = smem_half[smem_offset];
            } else if (desc_with_offset.elem_size == sizeof(double)) {
                double* gmem_double = (double*)desc_with_offset.gmem_ptr;
                double* smem_double = (double*)desc_with_offset.smem_ptr;
                gmem_double[gmem_offset] = smem_double[smem_offset];
            }
        }

        __syncthreads();

        pending_copies[copy_id].bytes_copied = elements_total * desc_with_offset.elem_size;
        pending_copies[copy_id].completed = true;

        next_copy_id = (copy_id + 1) % TMA_MAX_PENDING_COPIES;
    }
    
    /**
     * @brief Wait para copy completar
     * 
     * Bloqueia até que a cópia especificada seja completada.
     * 
     * @param copy_id ID da cópia para esperar
     */
    __device__ __forceinline__ void wait_pending(int copy_id) {
        if (copy_id < 0 || copy_id >= TMA_MAX_PENDING_COPIES) {
            return;
        }
        
        // Em Pascal, o copy é síncrono (já completou no load_async/store_async)
        // Esta função é para compatibilidade de interface com Hopper
        if (pending_copies[copy_id].pending && !pending_copies[copy_id].completed) {
            __syncthreads();
            pending_copies[copy_id].completed = true;
        }
        
        // Resetar estado
        pending_copies[copy_id].pending = false;
    }
    
    /**
     * @brief Wait para todas as cópias completarem
     */
    __device__ __forceinline__ void wait_all() {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < TMA_MAX_PENDING_COPIES; i++) {
            pending_copies[i].pending = false;
            pending_copies[i].completed = true;
        }
    }
    
    /**
     * @brief Prefetch descriptor
     * 
     * Prepara o descriptor para operação futura (hint de otimização).
     * Em Pascal, esta operação é no-op mas mantém compatibilidade.
     * 
     * @param desc TMA descriptor para prefetch
     */
    __device__ __forceinline__ void prefetch(const TmaDescriptor& desc) {
        // Em Pascal, não há hardware de prefetch dedicado
        // Esta função é placeholder para compatibilidade com Hopper
        (void)desc;  // Suppress unused warning
    }
    
    /**
     * @brief Verificar se cópia está completa
     * @param copy_id ID da cópia
     * @return true se completa, false caso contrário
     */
    __device__ __forceinline__ bool is_complete(int copy_id) const {
        if (copy_id < 0 || copy_id >= TMA_MAX_PENDING_COPIES) {
            return false;
        }
        return !pending_copies[copy_id].pending || pending_copies[copy_id].completed;
    }
    
    /**
     * @brief Obter número de cópias pendentes
     * @return Número de cópias pendentes
     */
    __device__ __forceinline__ int get_pending_count() const {
        int count = 0;
        #pragma unroll
        for (int i = 0; i < TMA_MAX_PENDING_COPIES; i++) {
            if (pending_copies[i].pending && !pending_copies[i].completed) {
                count++;
            }
        }
        return count;
    }
};

/* ============================================================================
 * FUNÇÕES HELPER - HOST E DEVICE
 * ============================================================================ */

/**
 * @brief Criar TMA descriptor para copy operation
 * 
 * @param gmem Global memory pointer
 * @param smem Shared memory pointer
 * @param tile_m Tile dimension M (rows)
 * @param tile_n Tile dimension N (cols)
 * @param elem_size Element size em bytes
 * @param gmem_stride Stride em global memory (bytes)
 * @param smem_stride Stride em shared memory (bytes)
 * @return TmaDescriptor configurado
 */
__host__ __device__ __forceinline__ 
TmaDescriptor make_tma_copy_desc(
    void* gmem, 
    void* smem,
    int tile_m, 
    int tile_n, 
    int elem_size,
    size_t gmem_stride = 0,
    size_t smem_stride = 0
) {
    TmaDescriptor desc;
    desc.gmem_ptr = gmem;
    desc.smem_ptr = smem;
    desc.tile_m = tile_m;
    desc.tile_n = tile_n;
    desc.elem_size = elem_size;
    desc.gmem_stride = (gmem_stride != 0) ? gmem_stride : (size_t)tile_n * elem_size;
    desc.smem_stride = (smem_stride != 0) ? smem_stride : (size_t)tile_n * elem_size;
    desc.gmem_offset = 0;
    desc.smem_offset = 0;
    return desc;
}

/**
 * @brief Criar TMA descriptor com offsets
 * 
 * @param base Base descriptor
 * @param gmem_offset Offset em global memory (elementos)
 * @param smem_offset Offset em shared memory (elementos)
 * @return TmaDescriptor com offsets aplicados
 */
__host__ __device__ __forceinline__
TmaDescriptor make_tma_offset_desc(
    const TmaDescriptor& base,
    int64_t gmem_offset,
    int64_t smem_offset
) {
    TmaDescriptor desc = base;
    desc.gmem_offset = gmem_offset;
    desc.smem_offset = smem_offset;
    desc.gmem_ptr = (uint8_t*)base.gmem_ptr + gmem_offset * base.elem_size;
    desc.smem_ptr = (uint8_t*)base.smem_ptr + smem_offset * base.elem_size;
    return desc;
}

/**
 * @brief Calcular tamanho de shared memory necessário para TMA buffering
 * 
 * @param tile_m Tile dimension M
 * @param tile_n Tile dimension N
 * @param elem_size Element size em bytes
 * @param num_stages Número de stages do pipeline (double/triple buffering)
 * @return Tamanho em bytes
 */
__host__ __forceinline__ size_t tma_calculate_smem_size(
    int tile_m,
    int tile_n,
    int elem_size,
    int num_stages = 2
) {
    return (size_t)tile_m * tile_n * elem_size * num_stages;
}

/**
 * @brief Validar TMA descriptor
 * 
 * @param desc Descriptor para validar
 * @return 0 se válido, -1 se inválido
 */
__host__ __forceinline__ int tma_validate_descriptor(const TmaDescriptor& desc) {
    if (desc.gmem_ptr == nullptr || desc.smem_ptr == nullptr) {
        return -1;
    }
    if (desc.tile_m <= 0 || desc.tile_n <= 0 || desc.elem_size <= 0) {
        return -1;
    }
    if (desc.tile_m > TMA_MAX_TILE_SIZE || desc.tile_n > TMA_MAX_TILE_SIZE) {
        return -1;
    }
    return 0;
}

/* ============================================================================
 * TMA BARRIER - IMPLEMENTAÇÃO
 * ============================================================================ */

/**
 * @brief Inicializar barrier TMA
 * 
 * @param barrier Barrier para inicializar
 * @param expected Número de threads para esperar
 */
__device__ __forceinline__ void tma_barrier_init(
    TmaBarrier* barrier,
    unsigned int expected
) {
    barrier->expected = expected;
    barrier->phase = 0;
}

/**
 * @brief Chegar na barrier
 * 
 * @param barrier Barrier para usar
 */
__device__ __forceinline__ void tma_barrier_arrive(TmaBarrier* barrier) {
    // Emulação via atomic
    unsigned int old = atomicAdd(barrier->counter, 1);
    if (old == barrier->expected - 1) {
        // Última thread chega, resetar counter
        atomicExch(barrier->counter, 0);
        barrier->phase++;
    } else {
        // Esperar próxima fase
        unsigned int my_phase = barrier->phase;
        while (barrier->phase == my_phase) {
            // Spin wait
        }
    }
}

/**
 * @brief Wait na barrier
 * 
 * @param barrier Barrier para usar
 */
__device__ __forceinline__ void tma_barrier_wait(TmaBarrier* barrier) {
    unsigned int my_phase = barrier->phase;
    while (barrier->phase == my_phase) {
        // Spin wait
    }
}

#ifdef __cplusplus
}
#endif
