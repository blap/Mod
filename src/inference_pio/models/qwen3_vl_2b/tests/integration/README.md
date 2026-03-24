# Testes de Integração - Qwen3-VL-2B

Este diretório contém testes de integração para o modelo Qwen3-VL-2B. Estes testes capturam o comportamento atual das APIs antes da refatoração, permitindo validação pós-refatoração.

## Visão Geral

Os testes de integração validam o comportamento das seguintes APIs:

1. **Qwen3VLGenerator** - API principal recomendada
2. **Qwen3VLInferencePipeline** - API deprecated (legado)
3. **ContinuousBatchGenerator** - Componente interno de batching
4. **Hardware Detection** - Detecção e configuração de hardware

## Arquivos de Teste

| Arquivo | API Testada | Descrição |
|---------|-------------|-----------|
| `test_qwen3vl_generator_integration.py` | Qwen3VLGenerator | Testa inicialização, generate, generate_batch, encode, decode, sampling |
| `test_inference_pipeline_integration.py` | Qwen3VLInferencePipeline | Testa modos standard, lazy, batched, adaptive |
| `test_continuous_batching.py` | ContinuousBatchGenerator | Testa add_request, generate_step, generate_all, KV/Token cache |
| `test_hardware_detection.py` | Hardware Detection | Testa GPU/VRAM/RAM detection, hardware classification |

## Pré-requisitos

- Python 3.8+
- unittest (biblioteca padrão do Python)
- Mock (biblioteca padrão do Python)

**Opcional (para testes com hardware real):**
- GPU NVIDIA com CUDA
- nvidia-smi instalado
- Modelo Qwen3-VL-2B carregado

## Como Executar os Testes

### Executar Todos os Testes de Integração

```bash
python -m unittest discover -s src/inference_pio/models/qwen3_vl_2b/tests/integration/ -v
```

### Executar Arquivo Específico

```bash
# Qwen3VLGenerator
python -m unittest src.inference_pio.models.qwen3_vl_2b.tests.integration.test_qwen3vl_generator_integration -v

# Qwen3VLInferencePipeline
python -m unittest src.inference_pio.models.qwen3_vl_2b.tests.integration.test_inference_pipeline_integration -v

# ContinuousBatchGenerator
python -m unittest src.inference_pio.models.qwen3_vl_2b.tests.integration.test_continuous_batching -v

# Hardware Detection
python -m unittest src.inference_pio.models.qwen3_vl_2b.tests.integration.test_hardware_detection -v
```

### Executar Classe Específica

```bash
# Testes de inicialização do Qwen3VLGenerator
python -m unittest src.inference_pio.models.qwen3_vl_2b.tests.integration.test_qwen3vl_generator_integration.TestQwen3VLGeneratorInitialization -v

# Testes de detecção de GPU
python -m unittest src.inference_pio.models.qwen3_vl_2b.tests.integration.test_hardware_detection.TestGPUDetection -v
```

### Executar Teste Específico

```bash
# Teste específico de inicialização com device auto
python -m unittest src.inference_pio.models.qwen3_vl_2b.tests.integration.test_qwen3vl_generator_integration.TestQwen3VLGeneratorInitialization.test_initialization_with_device_auto -v
```

## Estrutura dos Testes

### Padrão de Nomenclatura

Os testes seguem o padrão:
```
test_<method>_<condition>_<expected_result>
```

Exemplos:
- `test_initialization_with_device_auto` - Testa inicialização com device='auto'
- `test_generate_stops_at_eos` - Testa que geração para ao encontrar token EOS
- `test_add_request_batch_full` - Testa adição de request quando batch está cheio

### Organização por Classe

Cada arquivo de teste contém múltiplas classes de teste:

**test_qwen3vl_generator_integration.py:**
- `TestQwen3VLGeneratorInitialization` - Testes de inicialização
- `TestQwen3VLGeneratorEncoding` - Testes de encode/decode
- `TestQwen3VLGeneratorGeneration` - Testes de generate
- `TestQwen3VLGeneratorBatchGeneration` - Testes de generate_batch
- `TestQwen3VLGeneratorSampling` - Testes de _sample_logits
- `TestQwen3VLGeneratorMemoryMonitoring` - Testes de monitoramento de memória
- `TestQwen3VLGeneratorHardwareDetection` - Testes de detecção de hardware

**test_inference_pipeline_integration.py:**
- `TestQwen3VLInferencePipelineInitialization` - Testes de inicialização
- `TestQwen3VLInferencePipelineCall` - Testes de __call__
- `TestQwen3VLInferencePipelineGenerateSingle` - Testes de _generate_single
- `TestQwen3VLInferencePipelineGenerateBatch` - Testes de _generate_batch
- `TestQwen3VLInferencePipelineGenerateMethod` - Testes de generate
- `TestQwen3VLInferencePipelineRepr` - Testes de __repr__
- `TestQwen3VLInferencePipelineModes` - Testes comparativos de modos

**test_continuous_batching.py:**
- `TestGenerationRequest` - Testes da dataclass GenerationRequest
- `TestGenerationResult` - Testes da dataclass GenerationResult
- `TestTokenCacheManager` - Testes da classe TokenCacheManager
- `TestContinuousBatchGeneratorInitialization` - Testes de inicialização
- `TestContinuousBatchGeneratorAddRequest` - Testes de add_request
- `TestContinuousBatchGeneratorGenerateStep` - Testes de generate_step
- `TestContinuousBatchGeneratorGenerateAll` - Testes de generate_all
- `TestContinuousBatchGeneratorStats` - Testes de estatísticas
- `TestContinuousBatchGeneratorClear` - Testes de clear
- `TestBatchedGenerationRequest` - Testes da classe helper

**test_hardware_detection.py:**
- `TestHardwareInfo` - Testes da dataclass HardwareInfo
- `TestHardwareConfig` - Testes da dataclass HardwareConfig
- `TestGPUDetection` - Testes de detecção de GPU
- `TestVRAMDetection` - Testes de detecção de VRAM
- `TestRAMDetection` - Testes de detecção de RAM
- `TestCPUThreadsDetection` - Testes de detecção de CPU threads
- `TestHardwareClassification` - Testes de classificação de hardware
- `TestHardwareConfiguration` - Testes de configuração baseada em hardware
- `TestAdaptiveBatchSize` - Testes de batch size adaptativo
- `TestMemoryLimit` - Testes de limite de memória
- `TestDeviceResolution` - Testes de resolução de device
- `TestHeterogeneousPipeline` - Testes de pipeline heterogêneo

## Mocks e Fallbacks

### Uso de Mocks

A maioria dos testes usa mocks para evitar:
- Carregamento de modelo real (pesado, ~4GB)
- Dependência de hardware específico
- DLLs nativas que podem não estar presentes

Exemplo de mock:
```python
@patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.DLLValidator')
def test_initialization(self, mock_dll_validator):
    # Teste sem depender de DLLs reais
    pass
```

### Testes com Hardware Real

Alguns testes são marcados com `@unittest.skip` e requerem hardware real:

```python
@unittest.skip("Requer GPU real para teste completo")
def test_initialization_with_device_cuda(self):
    # Teste que requer GPU NVIDIA física
    pass
```

Para executar testes com hardware real, remova o decorator `@unittest.skip`.

## Comportamentos Capturados

### Qwen3VLGenerator

1. **Inicialização:**
   - Validação de DLLs obrigatórias no startup
   - Detecção automática de hardware (RAM, VRAM, CPU threads)
   - Resolução de device (auto/cpu/cuda)
   - Configuração de batch size baseado em hardware
   - Setup de pipeline heterogêneo quando GPU disponível

2. **Encode/Decode:**
   - encode converte texto para lista de token IDs
   - decode converte lista de token IDs para texto
   - add_bos e add_eos flags funcionam corretamente

3. **Geração:**
   - generate produz texto a partir de prompt
   - max_new_tokens limita tamanho da saída
   - temperature, top_p, top_k afetam sampling
   - Memory monitoring ocorre durante geração
   - Geração para ao encontrar token EOS

4. **Batch Generation:**
   - generate_batch processa múltiplos prompts
   - Retorna lista de textos gerados
   - Mesmo número de entradas e saídas

### Qwen3VLInferencePipeline

1. **Inicialização por Modo:**
   - standard: Modelo completo em memória
   - lazy: Lazy loading com mmap
   - batched: Continuous batching
   - adaptive: Auto GPU/CPU decision

2. **Geração:**
   - __call__ detecta se entrada é string ou lista
   - _generate_single para string única
   - _generate_batch para lista de strings

### ContinuousBatchGenerator

1. **Gerenciamento de Requests:**
   - add_request adiciona request a active_sequences
   - Verifica token cache para prefix match
   - Inicializa KV Cache Manager para sequência

2. **Geração:**
   - generate_step produz um token por sequência ativa
   - Usa KV Cache Manager para eficiência
   - Detecta sequências completas (EOS ou max_tokens)
   - generate_all executa até todos completarem

3. **Caches:**
   - TokenCacheManager calcula hash de sequências
   - find_match encontra prefixo em cache
   - FIFO eviction quando cache cheio

### Hardware Detection

1. **Detecção de GPU:**
   - _has_cuda_available detecta CUDA via GPU Detector
   - Fallback para ctypes.CDLL se GPU Detector não disponível

2. **Detecção de VRAM:**
   - _get_vram_gb usa nvidia-smi para obter VRAM total
   - Retorna VRAM em GB
   - Retorna 0.0 se nvidia-smi não disponível

3. **Detecção de RAM:**
   - _get_ram_gb usa método específico por SO
   - Windows: GlobalMemoryStatusEx
   - Linux: /proc/meminfo
   - macOS: sysctl hw.memsize

4. **Classificação de Hardware:**
   - low: total_memory < 4GB
   - medium: 4GB <= total_memory < 8GB
   - high: total_memory >= 8GB

5. **Configuração Adaptativa:**
   - Batch size ajustado baseado em memória disponível
   - Memory Guardian fornece limite dinâmico
   - Hardware Classifier otimiza parâmetros

## Cobertura de APIs

### APIs Públicas Cobertas

| API | Método | Status do Teste |
|-----|--------|-----------------|
| Qwen3VLGenerator | `__init__` | ✅ Coberto |
| Qwen3VLGenerator | `generate` | ✅ Coberto |
| Qwen3VLGenerator | `generate_batch` | ✅ Coberto |
| Qwen3VLGenerator | `encode` | ✅ Coberto |
| Qwen3VLGenerator | `decode` | ✅ Coberto |
| Qwen3VLGenerator | `_sample_logits` | ✅ Coberto |
| Qwen3VLInferencePipeline | `__init__` | ✅ Coberto |
| Qwen3VLInferencePipeline | `__call__` | ✅ Coberto |
| Qwen3VLInferencePipeline | `generate` | ✅ Coberto |
| ContinuousBatchGenerator | `__init__` | ✅ Coberto |
| ContinuousBatchGenerator | `add_request` | ✅ Coberto |
| ContinuousBatchGenerator | `generate_step` | ✅ Coberto |
| ContinuousBatchGenerator | `generate_all` | ✅ Coberto |
| ContinuousBatchGenerator | `get_stats` | ✅ Coberto |
| ContinuousBatchGenerator | `clear` | ✅ Coberto |
| Hardware Detection | `_detect_hardware` | ✅ Coberto |
| Hardware Detection | `_get_ram_gb` | ✅ Coberto |
| Hardware Detection | `_get_vram_gb` | ✅ Coberto |
| Hardware Detection | `_get_cpu_threads` | ✅ Coberto |
| Hardware Detection | `_has_cuda_available` | ✅ Coberto |
| Hardware Detection | `_configure_from_hardware` | ✅ Coberto |
| Hardware Detection | `_get_adaptive_batch_size` | ✅ Coberto |
| Hardware Detection | `_get_memory_limit` | ✅ Coberto |

### APIs Internas Cobertas

| API | Método | Status do Teste |
|-----|--------|-----------------|
| TokenCacheManager | `compute_hash` | ✅ Coberto |
| TokenCacheManager | `find_match` | ✅ Coberto |
| TokenCacheManager | `add_entry` | ✅ Coberto |
| TokenCacheManager | `clear` | ✅ Coberto |
| GenerationRequest | `__init__` | ✅ Coberto |
| GenerationResult | `__init__` | ✅ Coberto |
| BatchedGenerationRequest | `add` | ✅ Coberto |
| BatchedGenerationRequest | `clear` | ✅ Coberto |

## Validação Pós-Refatoração

Após a refatoração, execute estes testes para validar que o comportamento não mudou:

```bash
# Executar todos testes
python -m unittest discover -s src/inference_pio/models/qwen3_vl_2b/tests/integration/ -v

# Verificar que todos testes passam
# Expected output: "OK (X tests=Y assertions=Z)"
```

### Critérios de Validação

1. ✅ Todos testes passam (100% pass rate)
2. ✅ Mesmo número de assertions
3. ✅ Mesmo tempo de execução (±10%)
4. ✅ Mesmos comportamentos observados

## Solução de Problemas

### Erro: "No module named 'inference_pio'"

Adicione o diretório src ao PYTHONPATH:

```bash
# Windows
set PYTHONPATH=C:\Users\Admin\Documents\GitHub\Mod\src

# Linux/macOS
export PYTHONPATH=/path/to/Mod/src
```

### Erro: "DLL load failed"

Os testes usam mocks para evitar dependência de DLLs. Se encontrar este erro, verifique que os mocks estão configurados corretamente no setUp do teste.

### Erro: "CUDA out of memory"

Alguns testes podem requerer GPU real. Use mocks ou execute em máquina com mais VRAM:

```python
@patch('inference_pio.models.qwen3_vl_2b.qwen3vl_generator.get_memory_limit_mb', return_value=1500)
def test_with_memory_limit(self, mock_limit):
    # Teste com limite de memória mockado
    pass
```

### Testes Lentos

Se os testes estiverem lentos, verifique:
1. Mocks estão configurados corretamente
2. Não há carregamento de modelo real
3. Timeout está configurado apropriadamente

## Contribuição

Ao adicionar novos testes:

1. Siga o padrão de nomenclatura existente
2. Use mocks para evitar dependências externas
3. Documente comportamento capturado em docstrings
4. Mantenha testes isolados (sem shared state)
5. Um assert por teste (ou asserts relacionados)

## Referências

- [unittest Documentation](https://docs.python.org/3/library/unittest.html)
- [unittest.mock Documentation](https://docs.python.org/3/library/unittest.mock.html)
- [Qwen3VLGenerator Source](../qwen3vl_generator.py)
- [Qwen3VLInferencePipeline Source](../inference_pipeline.py)
- [ContinuousBatchGenerator Source](../generator.py)
