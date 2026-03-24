/**
 * =============================================================================
 * Pipeline Emulation for Pascal
 * =============================================================================
 * 
 * @file pipeline_emulation.h
 * 
 * @brief Emulação de Pipeline para arquiteturas Pascal (sm_61)
 * 
 * @details
 * Em Hopper (sm_90+): Hardware pipeline com TMA + WGMMMA
 * Em Pascal (sm_61): Software pipeline com double/triple buffering
 * 
 * Esta emulação fornece interface idêntica ao pipeline real do CUTE DSL,
 * permitindo portabilidade de código entre arquiteturas.
 * 
 * Características:
 * - Double buffering (2 stages)
 * - Triple buffering (3 stages)
 * - Producer-Consumer synchronization
 * - Software pipelining com overlap de copy e compute
 * - Barrier-based synchronization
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
#include <stdint.h>
#include <stdio.h>

/* ============================================================================
 * CONSTANTES E DEFINIÇÕES
 * ============================================================================ */

#define PIPELINE_MAX_STAGES 8           /**< Máximo de stages no pipeline */
#define PIPELINE_MIN_STAGES 2           /**< Mínimo de stages (double buffering) */
#define PIPELINE_DEFAULT_STAGES 3       /**< Default: triple buffering */
#define PIPELINE_WARP_SIZE 32           /**< Warp size fixo */
#define PIPELINE_FLAG_FULL 1            /**< Flag: stage cheio */
#define PIPELINE_FLAG_EMPTY 0           /**< Flag: stage vazio */
#define PIPELINE_FLAG_DONE 2            /**< Flag: stage processado */

/* ============================================================================
 * ESTRUTURAS DE DADOS
 * ============================================================================ */

/**
 * @brief Pipeline Stage State
 * 
 * Estado de cada stage do pipeline.
 */
struct PipelineStageState {
    bool is_full;           /**< Stage está cheio? */
    bool is_processed;      /**< Stage já foi processado? */
    int phase;              /**< Fase atual do stage */
    int producer_lock;      /**< Lock do producer */
    int consumer_lock;      /**< Lock do consumer */
};

/**
 * @brief Pipeline Descriptor
 * 
 * Descriptor completo do pipeline.
 */
struct PipelineDescriptor {
    int num_stages;                     /**< Número de stages */
    int current_producer_stage;         /**< Stage atual do producer */
    int current_consumer_stage;         /**< Stage atual do consumer */
    PipelineStageState stages[PIPELINE_MAX_STAGES];  /**< Estados dos stages */
    int global_phase;                   /**< Fase global do pipeline */
    bool is_initialized;                /**< Pipeline inicializado? */
};

/* ============================================================================
 * PIPELINE EMULATOR CLASS
 * ============================================================================ */

/**
 * @brief Pipeline Emulator Class
 * 
 * Emula o pipeline hardware de Hopper em Pascal via software.
 * 
 * Uso típico (Producer):
 * @code
 * PipelineEmulator<3> pipeline;
 * pipeline.init();
 * 
 * for (int iter = 0; iter < num_iters; iter++) {
 *     pipeline.producer_acquire();
 *     int stage = pipeline.get_current_stage();
 *     
 *     // Carregar dados no stage (TMA load)
 *     tma.load_async(desc, stage_offset);
 *     
 *     pipeline.producer_commit();
 * }
 * @endcode
 * 
 * Uso típico (Consumer):
 * @code
 * for (int iter = 0; iter < num_iters; iter++) {
 *     int stage = iter % NumStages;
 *     pipeline.consumer_wait(stage);
 *     
 *     // Processar dados do stage (WGMMMA)
 *     wgmma.mma_sync(...);
 *     
 *     pipeline.consumer_release(stage);
 * }
 * @endcode
 * 
 * @tparam NumStages Número de stages do pipeline
 */
template<int NumStages>
class PipelineEmulator {
private:
    int current_stage;                          /**< Stage atual */
    int current_phase;                          /**< Fase atual */
    PipelineStageState stage_state[NumStages];  /**< Estado de cada stage */
    int producer_pos;                           /**< Posição do producer */
    int consumer_pos;                           /**< Posição do consumer */
    int total_iterations;                       /**< Total de iterações */
    
    static_assert(NumStages >= PIPELINE_MIN_STAGES, 
                  "Pipeline precisa de no mínimo 2 stages");
    static_assert(NumStages <= PIPELINE_MAX_STAGES, 
                  "Pipeline excede máximo de stages");

    /**
     * @brief Obter estado do stage
     * @param stage ID do stage
     * @return Referência para o estado do stage
     */
    __device__ __forceinline__ PipelineStageState& get_stage_state(int stage) {
        return stage_state[stage % NumStages];
    }
    
    /**
     * @brief Barrier para sincronização de warp
     */
    __device__ __forceinline__ void warp_barrier() {
        unsigned int mask = 0xFFFFFFFF;
        __syncwarp(mask);
    }

public:
    /**
     * @brief Inicializar Pipeline
     * 
     * Zera todos os estados e prepara para operação.
     */
    __device__ __forceinline__ void init() {
        current_stage = 0;
        current_phase = 0;
        producer_pos = 0;
        consumer_pos = 0;
        total_iterations = 0;
        
        // Inicializar todos os stages como vazios
        #pragma unroll
        for (int i = 0; i < NumStages; i++) {
            stage_state[i].is_full = false;
            stage_state[i].is_processed = false;
            stage_state[i].phase = 0;
            stage_state[i].producer_lock = 0;
            stage_state[i].consumer_lock = 0;
        }
    }
    
    /**
     * @brief Producer: Adquirir stage vazio
     * 
     * Bloqueia até que um stage esteja disponível para o producer.
     * 
     * Uso:
     * @code
     * pipeline.producer_acquire();
     * int stage = pipeline.get_current_stage();
     * // Carregar dados no stage...
     * @endcode
     */
    __device__ __forceinline__ void producer_acquire() {
        int stage = producer_pos % NumStages;
        
        // Esperar stage estar vazio (consumer já processou)
        while (stage_state[stage].is_full && !stage_state[stage].is_processed) {
            // Spin wait - consumer precisa liberar
            // Em Pascal, usamos busy wait pois não há hardware de pipeline
        }
        
        // Resetar estado do stage
        stage_state[stage].is_full = false;
        stage_state[stage].is_processed = false;
        stage_state[stage].phase = current_phase;
        
        current_stage = stage;
    }
    
    /**
     * @brief Producer: Commit dado
     * 
     * Marca o stage atual como cheio e pronto para consumo.
     * 
     * Uso:
     * @code
     * // Após carregar dados...
     * pipeline.producer_commit();
     * @endcode
     */
    __device__ __forceinline__ void producer_commit() {
        int stage = current_stage;
        
        // Barrier para garantir que todos os dados foram escritos
        __syncthreads();
        
        // Marcar stage como cheio
        stage_state[stage].is_full = true;
        stage_state[stage].is_processed = false;
        
        // Avançar para próximo stage
        producer_pos++;
        current_phase++;
    }
    
    /**
     * @brief Consumer: Esperar stage cheio
     * 
     * Bloqueia até que o stage especificado esteja cheio.
     * 
     * @param stage Stage para esperar
     * 
     * Uso:
     * @code
     * pipeline.consumer_wait(stage);
     * // Processar dados do stage...
     * @endcode
     */
    __device__ __forceinline__ void consumer_wait(int stage) {
        int s = stage % NumStages;
        
        // Esperar stage estar cheio
        while (!stage_state[s].is_full) {
            // Spin wait - producer precisa commitar
            // Em Pascal, usamos busy wait
        }
        
        current_stage = s;
    }
    
    /**
     * @brief Consumer: Liberar stage
     * 
     * Marca o stage como processado e disponível para o producer.
     * 
     * Uso:
     * @code
     * // Após processar dados...
     * pipeline.consumer_release(stage);
     * @endcode
     */
    __device__ __forceinline__ void consumer_release(int stage) {
        int s = stage % NumStages;
        
        // Barrier para garantir que processamento completou
        __syncthreads();
        
        // Marcar stage como processado
        stage_state[s].is_processed = true;
        stage_state[s].is_full = false;
        
        // Avançar consumer
        consumer_pos++;
    }
    
    /**
     * @brief Obter stage atual
     * @return ID do stage atual
     */
    __device__ __forceinline__ int get_current_stage() const {
        return current_stage;
    }
    
    /**
     * @brief Obter fase atual
     * @return Fase atual
     */
    __device__ __forceinline__ int get_current_phase() const {
        return current_phase;
    }
    
    /**
     * @brief Obter número de stages
     * @return Número de stages
     */
    __device__ __forceinline__ int get_num_stages() const {
        return NumStages;
    }
    
    /**
     * @brief Verificar se stage está cheio
     * @param stage Stage para verificar
     * @return true se cheio, false se vazio
     */
    __device__ __forceinline__ bool is_stage_full(int stage) const {
        return stage_state[stage % NumStages].is_full;
    }
    
    /**
     * @brief Verificar se stage está vazio
     * @param stage Stage para verificar
     * @return true se vazio, false se cheio
     */
    __device__ __forceinline__ bool is_stage_empty(int stage) const {
        return !stage_state[stage % NumStages].is_full;
    }
    
    /**
     * @brief Verificar se stage foi processado
     * @param stage Stage para verificar
     * @return true se processado, false caso contrário
     */
    __device__ __forceinline__ bool is_stage_processed(int stage) const {
        return stage_state[stage % NumStages].is_processed;
    }
    
    /**
     * @brief Avançar para próxima iteração
     * 
     * Incrementa contador de iterações e atualiza fase.
     */
    __device__ __forceinline__ void next_iteration() {
        total_iterations++;
        current_phase++;
    }
    
    /**
     * @brief Obter número de iterações
     * @return Número de iterações
     */
    __device__ __forceinline__ int get_iteration_count() const {
        return total_iterations;
    }
    
    /**
     * @brief Resetar pipeline
     * 
     * Reseta todos os estados para inicial.
     */
    __device__ __forceinline__ void reset() {
        init();
    }
    
    /**
     * @brief Pipeline status para debug
     * 
     * Imprime status do pipeline (apenas debug).
     */
    __device__ void print_status() const {
        #if defined(DEBUG) || defined(_DEBUG)
        printf("Pipeline Status (NumStages=%d):\n", NumStages);
        printf("  Current stage: %d\n", current_stage);
        printf("  Current phase: %d\n", current_phase);
        printf("  Producer pos: %d\n", producer_pos);
        printf("  Consumer pos: %d\n", consumer_pos);
        
        for (int i = 0; i < NumStages; i++) {
            printf("  Stage %d: full=%d, processed=%d, phase=%d\n",
                   i, stage_state[i].is_full, stage_state[i].is_processed, 
                   stage_state[i].phase);
        }
        #endif
    }
};

/* ============================================================================
 * PIPELINE SPECIALIZATIONS
 * ============================================================================ */

/**
 * @brief Pipeline com Double Buffering (2 stages)
 * 
 * Especialização para double buffering.
 * Mais simples, menos shared memory.
 */
template<>
class PipelineEmulator<2> {
private:
    int current_stage;
    int current_phase;
    bool stage_full[2];
    bool stage_processed[2];
    int producer_pos;
    int consumer_pos;

public:
    __device__ __forceinline__ void init() {
        current_stage = 0;
        current_phase = 0;
        producer_pos = 0;
        consumer_pos = 0;
        stage_full[0] = false;
        stage_full[1] = false;
        stage_processed[0] = false;
        stage_processed[1] = false;
    }
    
    __device__ __forceinline__ void producer_acquire() {
        int stage = producer_pos % 2;
        while (stage_full[stage] && !stage_processed[stage]) {
            // Wait
        }
        stage_full[stage] = false;
        stage_processed[stage] = false;
        current_stage = stage;
    }
    
    __device__ __forceinline__ void producer_commit() {
        __syncthreads();
        stage_full[current_stage] = true;
        stage_processed[current_stage] = false;
        producer_pos++;
        current_phase++;
    }
    
    __device__ __forceinline__ void consumer_wait(int stage) {
        int s = stage % 2;
        while (!stage_full[s]) {
            // Wait
        }
        current_stage = s;
    }
    
    __device__ __forceinline__ void consumer_release(int stage) {
        __syncthreads();
        int s = stage % 2;
        stage_processed[s] = true;
        stage_full[s] = false;
        consumer_pos++;
    }
    
    __device__ __forceinline__ int get_current_stage() const { return current_stage; }
    __device__ __forceinline__ int get_current_phase() const { return current_phase; }
    __device__ __forceinline__ int get_num_stages() const { return 2; }
    __device__ __forceinline__ bool is_stage_full(int stage) const { return stage_full[stage % 2]; }
    __device__ __forceinline__ bool is_stage_empty(int stage) const { return !stage_full[stage % 2]; }
    __device__ __forceinline__ bool is_stage_processed(int stage) const { return stage_processed[stage % 2]; }
    __device__ __forceinline__ void next_iteration() { current_phase++; }
    __device__ __forceinline__ int get_iteration_count() const { return producer_pos; }
    __device__ __forceinline__ void reset() { init(); }
};

/**
 * @brief Pipeline com Triple Buffering (3 stages)
 * 
 * Especialização para triple buffering.
 * Melhor overlap de copy e compute.
 */
template<>
class PipelineEmulator<3> {
private:
    int current_stage;
    int current_phase;
    bool stage_full[3];
    bool stage_processed[3];
    int producer_pos;
    int consumer_pos;

public:
    __device__ __forceinline__ void init() {
        current_stage = 0;
        current_phase = 0;
        producer_pos = 0;
        consumer_pos = 0;
        stage_full[0] = false;
        stage_full[1] = false;
        stage_full[2] = false;
        stage_processed[0] = false;
        stage_processed[1] = false;
        stage_processed[2] = false;
    }
    
    __device__ __forceinline__ void producer_acquire() {
        int stage = producer_pos % 3;
        while (stage_full[stage] && !stage_processed[stage]) {
            // Wait
        }
        stage_full[stage] = false;
        stage_processed[stage] = false;
        current_stage = stage;
    }
    
    __device__ __forceinline__ void producer_commit() {
        __syncthreads();
        stage_full[current_stage] = true;
        stage_processed[current_stage] = false;
        producer_pos++;
        current_phase++;
    }
    
    __device__ __forceinline__ void consumer_wait(int stage) {
        int s = stage % 3;
        while (!stage_full[s]) {
            // Wait
        }
        current_stage = s;
    }
    
    __device__ __forceinline__ void consumer_release(int stage) {
        __syncthreads();
        int s = stage % 3;
        stage_processed[s] = true;
        stage_full[s] = false;
        consumer_pos++;
    }
    
    __device__ __forceinline__ int get_current_stage() const { return current_stage; }
    __device__ __forceinline__ int get_current_phase() const { return current_phase; }
    __device__ __forceinline__ int get_num_stages() const { return 3; }
    __device__ __forceinline__ bool is_stage_full(int stage) const { return stage_full[stage % 3]; }
    __device__ __forceinline__ bool is_stage_empty(int stage) const { return !stage_full[stage % 3]; }
    __device__ __forceinline__ bool is_stage_processed(int stage) const { return stage_processed[stage % 3]; }
    __device__ __forceinline__ void next_iteration() { current_phase++; }
    __device__ __forceinline__ int get_iteration_count() const { return producer_pos; }
    __device__ __forceinline__ void reset() { init(); }
};

/* ============================================================================
 * PIPELINE HELPER FUNCTIONS
 * ============================================================================ */

/**
 * @brief Calcular shared memory necessária para pipeline
 * 
 * @param num_stages Número de stages
 * @param stage_size Tamanho de cada stage em bytes
 * @return Tamanho total em bytes
 */
__host__ __forceinline__ size_t pipeline_calculate_smem_size(
    int num_stages,
    size_t stage_size
) {
    return stage_size * num_stages;
}

/**
 * @brief Calcular número ótimo de stages
 * 
 * @param copy_latency Latência de copy (ciclos estimados)
 * @param compute_latency Latência de compute (ciclos estimados)
 * @return Número recomendado de stages
 */
__host__ __forceinline__ int pipeline_calculate_optimal_stages(
    int copy_latency,
    int compute_latency
) {
    // Regra: num_stages = ceil(compute_latency / copy_latency)
    int ratio = (compute_latency + copy_latency - 1) / copy_latency;
    
    // Limitar entre 2 e PIPELINE_MAX_STAGES
    if (ratio < PIPELINE_MIN_STAGES) return PIPELINE_MIN_STAGES;
    if (ratio > PIPELINE_MAX_STAGES) return PIPELINE_MAX_STAGES;
    
    return ratio;
}

/**
 * @brief Obter string descritiva do tipo de buffering
 * 
 * @param num_stages Número de stages
 * @return String descritiva
 */
__host__ __forceinline__ const char* pipeline_get_buffering_type(int num_stages) {
    switch (num_stages) {
        case 2: return "Double Buffering";
        case 3: return "Triple Buffering";
        case 4: return "Quad Buffering";
        default: return "Multi-Stage Buffering";
    }
}

/**
 * @brief Calcular eficiência do pipeline
 *
 * @param num_stages Número de stages
 * @param copy_time Tempo de copy
 * @param compute_time Tempo de compute
 * @return Eficiência estimada (0.0 a 1.0)
 */
__host__ __forceinline__ float pipeline_calculate_efficiency(
    int num_stages,
    float copy_time,
    float compute_time
) {
    // Pipeline com overlap: tempo total = max(compute_time, copy_time)
    // Eficiência = tempo ideal / tempo real
    // Para 2 stages: eficiência = compute / max(compute, copy)
    float ideal_time = compute_time;
    float real_time = fmaxf(compute_time, copy_time);
    
    if (real_time == 0) return 1.0f;
    return ideal_time / real_time;
}

/**
 * @brief Validar configuração do pipeline
 * 
 * @param num_stages Número de stages
 * @param stage_size Tamanho do stage
 * @param available_smem Shared memory disponível
 * @return 0 se válido, -1 se inválido
 */
__host__ __forceinline__ int pipeline_validate_config(
    int num_stages,
    size_t stage_size,
    size_t available_smem
) {
    if (num_stages < PIPELINE_MIN_STAGES || num_stages > PIPELINE_MAX_STAGES) {
        return -1;
    }
    
    size_t required_smem = pipeline_calculate_smem_size(num_stages, stage_size);
    if (required_smem > available_smem) {
        return -1;  // Shared memory insuficiente
    }
    
    return 0;
}

/* ============================================================================
 * PIPELINE KERNEL EXAMPLE
 * ============================================================================ */

/**
 * @brief Exemplo de kernel usando pipeline
 * 
 * Template de kernel producer-consumer com pipeline.
 * 
 * @tparam NumStages Número de stages
 * @tparam TileM Tile dimension M
 * @tparam TileN Tile dimension N
 * @tparam TileK Tile dimension K
 */
template<int NumStages, int TileM, int TileN, int TileK>
__global__ void pipeline_matmul_kernel(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K
) {
    // Shared memory para pipeline
    extern __shared__ float smem[];
    
    // Dividir shared memory entre stages
    size_t stage_size = TileM * TileK + TileK * TileN + TileM * TileN;
    
    // Pipeline emulator
    PipelineEmulator<NumStages> pipeline;
    pipeline.init();
    
    // Calcular número de iterações
    int num_iters = (K + TileK - 1) / TileK;
    
    // Producer-Consumer loop
    for (int iter = 0; iter < num_iters; iter++) {
        // Producer: carregar tiles
        pipeline.producer_acquire();
        int stage = pipeline.get_current_stage();
        
        // Offset para este stage
        size_t stage_offset = stage * stage_size;
        float* sA = &smem[stage_offset];
        float* sB = &smem[stage_offset + TileM * TileK];
        float* sC = &smem[stage_offset + TileM * TileK + TileK * TileN];
        
        // Carregar dados (emulação TMA)
        // ... load from global to shared ...

        pipeline.producer_commit();

        // Consumer: processar tiles
        pipeline.consumer_wait(stage);

        // Computar (emulação WGMMMA)
        // ... matrix multiply ...

        pipeline.consumer_release(stage);
    }
}
