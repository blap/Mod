# Comportamentos Capturados para Validação na Fase 2

## Resumo Executivo

Este documento lista todos os comportamentos observados e testados nas APIs do Qwen3-VL-2B que devem ser preservados durante a refatoração. Use esta lista como checklist de validação pós-refatoração.

---

## 1. Qwen3VLGenerator

### 1.1 Inicialização

**Comportamento Observado:**
1. DLLValidator é instanciado no startup para validar DLLs obrigatórias
2. Memory Guardian é inicializado se disponível (fallback silencioso se não)
3. Hardware é detectado automaticamente (RAM, VRAM, CPU threads, CUDA)
4. Device é resolvido baseado em:
   - 'auto': usa GPU se disponível E VRAM >= 1GB, caso contrário CPU
   - 'cpu': força CPU
   - 'cuda': força GPU (mesmo sem hardware)
5. Pipeline heterogêneo é configurado se GPU disponível
6. Limites de memória são obtidos do Memory Guardian (fallback: 1500MB)
7. Batch size é ajustado adaptativamente (fallback: 16)
8. Hardware Classifier é consultado se disponível (fallback: método tradicional)
9. Modelo é validado (FileNotFoundError se não existir)
10. Modelo base é criado (lazy_model_loader ou heterogêneo)
11. Draft model é criado para speculative decoding
12. Generator é criado com todas otimizações

**Valores Esperados:**
- `REQUIRED_DLLS`: 12 DLLs obrigatórias
- `classification`: 'low' (<4GB), 'medium' (4-8GB), 'high' (>=8GB)
- `batch_size`: 1 (low), 8 (medium), 16 (high)
- `speculative_k`: 2 (low), 4 (medium), 6 (high)

### 1.2 Encode/Decode

**Comportamento Observado:**
1. `encode(text, add_bos=True, add_eos=False)` retorna `List[int]`
2. Tokenizer é configurado lazy na primeira chamada
3. `add_bos=True` adiciona token BOS no início
4. `add_eos=True` adiciona token EOS no final
5. `decode(tokens)` retorna `str`
6. `decode([])` retorna `""`
7. `decode(encode(text))` == `text` (roundtrip)

**Valores Esperados:**
- Token IDs são inteiros
- EOS token ID = 2 (padrão)
- BOS token ID = 1 (padrão)

### 1.3 Geração (generate)

**Comportamento Observado:**
1. Tokenizer é configurado se necessário
2. Prompt é codificado com `add_bos=True`
3. Loop de geração executa até `max_new_tokens` ou EOS
4. `_forward_pass` produz logits para último token
5. `_sample_logits` aplica sampling (greedy/top-k/top-p/temperature)
6. Token gerado é adicionado a `input_ids` para próximo passo
7. Memory monitoring é chamado a cada 5 tokens
8. Geração para se token == EOS
9. Tokens gerados são decodificados para texto
10. Stats são logados (tokens/sec)

**Parâmetros de Sampling:**
- `temperature=0`: greedy sampling (maior logit)
- `temperature>0`: sampling estocástico com scaling
- `top_k>0`: filtra para K tokens mais prováveis
- `top_p>0`: filtra tokens com probabilidade acumulada < P

**Valores Esperados:**
- `max_new_tokens` padrão: 100 (do construtor)
- `temperature` padrão: 0.7
- `top_p` padrão: 0.9
- `top_k` padrão: 40
- `vocab_size`: 151936 (Qwen3-VL-2B)

### 1.4 Batch Generation (generate_batch)

**Comportamento Observado:**
1. Itera sobre lista de textos
2. Chama `generate` para cada texto sequencialmente
3. Retorna lista de textos gerados
4. `len(results) == len(texts)`
5. Lista vazia retorna lista vazia
6. Parâmetros são passados para cada chamada generate

**Valores Esperados:**
- Processamento é sequencial (não paralelo)
- Mesmo número de entradas e saídas

### 1.5 Sampling (_sample_logits)

**Comportamento Observado:**
1. `temperature=0, top_p=0, top_k=0`: argmax (greedy)
2. `top_k>0`: chama `top_k_sampling` da DLL
3. `top_p>0`: chama `top_p_sampling` da DLL
4. `temperature>0`: aplica scaling antes de sampling
5. Fallback Python se DLL não disponível:
   - Aplica temperature
   - Calcula softmax
   - Sampleia da distribuição

**Valores Esperados:**
- Retorna índice do token (int)
- Índice está em `[0, vocab_size)`

### 1.6 Memory Monitoring

**Comportamento Observado:**
1. `_monitor_memory_during_generation` é chamado a cada 5 tokens
2. Se uso > 90% do limite: batch_size = 1 (crítico)
3. Se uso > 70% do limite: speculative_k = 2
4. Se uso > 50% do limite: apenas log
5. Memory Guardian fornece `get_memory_mb()`, `get_available_ram_mb()`, `get_memory_limit_mb()`

**Valores Esperados:**
- Limite padrão: 1500MB (sem Memory Guardian)
- Thresholds: 90%, 70%, 50%

### 1.7 Hardware Detection

**Comportamento Observado:**
1. `_get_ram_gb()`:
   - Windows: GlobalMemoryStatusEx
   - Linux: /proc/meminfo (MemTotal)
   - macOS: sysctl hw.memsize
   - Fallback: 8.0GB
2. `_get_vram_gb()`:
   - Usa nvidia-smi --query-gpu=memory.total
   - Soma múltiplas GPUs
   - Fallback: 0.0GB
3. `_get_cpu_threads()`:
   - Usa os.cpu_count()
   - Fallback: 4
4. `_has_cuda_available()`:
   - Tenta GPU Detector primeiro
   - Fallback: ctypes.CDLL cudart64
5. Classificação:
   - `total_memory = ram_gb + vram_gb`
   - `classification = 'low'` se total < 4
   - `classification = 'medium'` se 4 <= total < 8
   - `classification = 'high'` se total >= 8

**Valores Esperados:**
- VRAM é detectada via nvidia-smi (MB → GB)
- CUDA requer VRAM >= 1GB para auto-detect

---

## 2. Qwen3VLInferencePipeline (DEPRECATED)

### 2.1 Inicialização

**Comportamento Observado:**
1. DeprecationWarning é exibido no __init__
2. Tokenizer é carregado sempre
3. Modelo é carregado baseado no modo:
   - 'standard': Qwen3VL2BModel + load_weights
   - 'lazy': LazyQwen3VL2BModel (mmap)
   - 'batched': Qwen3VL2BModel + ContinuousBatchGenerator
   - 'adaptive': AdaptiveQwen3VL2BModel
4. ValueError se modo inválido
5. Parâmetros são armazenados (model_path, vocab_path, mode)

**Valores Esperados:**
- `mode`: 'standard', 'lazy', 'batched', 'adaptive'
- `max_batch_size`: 16 (padrão)

### 2.2 __call__

**Comportamento Observado:**
1. Detecta tipo de entrada:
   - `str`: chama `_generate_single`
   - `List[str]`: chama `_generate_batch`
2. Parâmetros padrão:
   - `max_new_tokens=100`
   - `temperature=0.7`
   - `top_p=0.9`
   - `top_k=40`
3. Retorna `str` ou `List[str]`

### 2.3 _generate_single

**Comportamento por Modo:**
1. **standard**:
   - Tokeniza input
   - Cria Tensor
   - Chama `model.generate(Tensor)`
   - Decodifica output
2. **lazy**:
   - Chama `model.generate(text)` diretamente
   - Retorna texto diretamente
3. **adaptive**:
   - Cria AdaptiveTensor
   - Chama `model.generate(AdaptiveTensor)`
   - Extrai dados do output tensor
4. **batched**:
   - Usa `model.add_request(input_ids, request_id)`
   - Chama `model.generate_all()`
   - Decodifica resultado
5. **invalid**:
   - Levanta ValueError

### 2.4 _generate_batch

**Comportamento por Modo:**
1. **batched**:
   - Chama `add_request` para cada texto
   - Chama `generate_all` uma vez
   - Decodifica todos resultados
2. **outros modos**:
   - Chama `__call__` sequencialmente para cada texto

### 2.5 generate

**Comportamento Observado:**
1. É alias para `__call__`
2. Mesma assinatura e comportamento
3. Chama `self(text, max_new_tokens=max_new_tokens, **kwargs)`

---

## 3. ContinuousBatchGenerator

### 3.1 Inicialização

**Comportamento Observado:**
1. Armazena `model`, `max_batch_size`, `max_seq_len`
2. Inicializa `active_sequences = []`
3. Inicializa `completed_sequences = {}`
4. Copia configurações do modelo:
   - `num_hidden_layers`
   - `num_kv_heads`
   - `head_dim`
5. KV Cache Manager:
   - `use_kv_cache_manager=True` por padrão
   - `kv_cache_pool = {}` se True
6. Token Cache:
   - `use_token_cache=True` por padrão
   - `token_cache = TokenCacheManager()` se True
7. Speculative Decoding:
   - `use_speculative_decoding=False` por padrão
   - `speculative_stats = {...}` se True
8. Estatísticas inicializadas:
   - `total_requests = 0`
   - `completed_requests = 0`
   - `total_tokens_generated = 0`
   - `kv_cache_hits = 0`
   - `token_cache_hits = 0`

**Valores Esperados:**
- `max_batch_size`: 16 (padrão)
- `max_seq_len`: 512 (padrão)

### 3.2 add_request

**Comportamento Observado:**
1. Verifica se batch está cheio (`len(active_sequences) >= max_batch_size`)
2. Retorna `False` se cheio, `True` caso contrário
3. Converte `input_ids` Tensor para lista
4. Consulta token cache para prefix match:
   - `find_match(input_tokens)` retorna índice ou -1
   - Se hit: `token_cache_hits += 1`
5. Inicializa KV Cache Manager para sequência:
   - `KVCache(num_layers, batch_size=1, max_seq_len, num_kv_heads, head_dim)`
   - Armazena em `kv_cache_pool[request_id]`
6. Computa token cache hash
7. Cria `GenerationRequest` com parâmetros
8. Adiciona a `active_sequences`
9. Incrementa `total_requests`

**Parâmetros:**
- `max_new_tokens=100`
- `temperature=1.0`
- `top_k=50`
- `top_p=0.9`
- `use_speculative=False`

### 3.3 generate_step

**Comportamento Observado:**
1. Retorna `[]` se `active_sequences` vazio
2. Coleta sequências ativas para batching:
   - Primeiro passo: usa `input_ids` completo
   - Passos seguintes: usa último token
3. Para cada sequência no batch:
   - Forward pass: `model.forward(input, past_key_values, ...)`
   - Atualiza KV Cache: `kv_cache.set_slice(...)`
   - Sampleia próximo token: `sample_logits_gpu(last_logits, ...)`
   - Adiciona token a `output_ids`
   - Incrementa `total_tokens_generated`
   - Atualiza token cache (após primeiro token)
   - Verifica se completo (EOS ou max_tokens)
   - Se completo:
     - Marca `is_done=True`
     - Cria `GenerationResult`
     - Adiciona a `completed`
     - Armazena em `completed_sequences`
4. Remove sequências completas de `active_sequences`
5. Retorna lista de `GenerationResult`

**Valores Esperados:**
- EOS token: `model.config.text_config.eos_token_id`

### 3.4 generate_all

**Comportamento Observado:**
1. Chama `add_request` para cada `(request_id, input_ids)` em `requests`
2. Loop até `active_sequences` vazio ou `max_iterations`:
   - `max_iterations = max_new_tokens * len(requests)`
   - Chama `generate_step()`
   - Estende lista de completas
3. Se CUDA disponível: usa `CudaContext()`
4. Retorna lista de `GenerationResult`

### 3.5 TokenCacheManager

**Comportamento Observado:**
1. `compute_hash(tokens)`:
   - Usa `rolling_hash` (DLL)
   - Retorna `int`
2. `find_match(current_tokens)`:
   - Retorna -1 se cache vazio
   - Usa `find_prefix_match` (DLL)
   - Retorna índice do match ou -1
3. `add_entry(tokens, hash_val)`:
   - Se cheio: remove entrada mais antiga (FIFO)
   - Adiciona tokens, length, hash
   - Incrementa `num_entries`
4. `clear()`:
   - Limpa todas listas
   - `num_entries = 0`

**Valores Esperados:**
- `max_entries`: 1000 (padrão)
- `max_prefix_len`: 512 (padrão)

### 3.6 clear (ContinuousBatchGenerator)

**Comportamento Observado:**
1. Para cada `kv_cache` em `kv_cache_pool`:
   - Chama `kv_cache.free()` se disponível
2. Limpa `kv_cache_pool`
3. Chama `token_cache.clear()` se disponível
4. Limpa `active_sequences`
5. Limpa `completed_sequences`

---

## 4. Hardware Detection

### 4.1 GPU Detection

**Comportamento Observado:**
1. `_has_cuda_available()`:
   - Tenta `is_cuda_available()` do gpu_detector
   - Fallback: `ctypes.CDLL('cudart64_12.dll')` (Windows)
   - Fallback: `ctypes.CDLL('libcudart.so')` (Linux)
   - Retorna `True` se sucesso, `False` se OSError

### 4.2 VRAM Detection

**Comportamento Observado:**
1. `_get_vram_gb()`:
   - Executa `nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits`
   - Parse output para int (MB)
   - Soma múltiplas GPUs
   - Converte para GB: `total_mb / 1024`
   - Retorna 0.0 se FileNotFoundError ou TimeoutExpired
   - Log: `VRAM detectada: X.XX GB (YYYY MB)`

### 4.3 RAM Detection

**Comportamento Observado:**
1. `_get_ram_gb()`:
   - **Windows**:
     - `GlobalMemoryStatusEx(MEMORYSTATUSEX)`
     - `ram_gb = ullTotalPhys / (1024 ** 3)`
   - **Linux**:
     - Lê `/proc/meminfo`
     - Parse linha `MemTotal: XXXX kB`
     - `ram_gb = kb / (1024 * 1024)`
   - **macOS**:
     - `subprocess.run(['sysctl', '-n', 'hw.memsize'])`
     - `ram_gb = bytes / (1024 ** 3)`
   - **Fallback**: 8.0GB

### 4.4 CPU Threads Detection

**Comportamento Observado:**
1. `_get_cpu_threads()`:
   - `return os.cpu_count() or 4`

### 4.5 Hardware Classification

**Comportamento Observado:**
1. `_detect_hardware()`:
   - Chama métodos de detecção
   - `total_memory = ram_gb + vram_gb`
   - `classification = 'low'` se total < 4
   - `classification = 'medium'` se 4 <= total < 8
   - `classification = 'high'` se total >= 8
2. Retorna `HardwareInfo(ram_gb, vram_gb, cpu_threads, has_cuda, classification)`

### 4.6 Hardware Configuration

**Comportamento Observado:**
1. `_configure_from_hardware()`:
   - Tenta Hardware Classifier se disponível:
     - `classifier_config = hardware_classifier.get_config()`
     - Ajusta baseado em memória disponível atual
     - Se uso < 30%: reduz configurações
     - Se uso < 50%: ajuste moderado
   - Fallback: método tradicional por classification:
     - **low**: batch_size=1, speculative_k=2, kv_cache_size=256
     - **medium**: batch_size=8, speculative_k=4, kv_cache_size=512
     - **high**: batch_size=16, speculative_k=6, kv_cache_size=1024
2. Retorna `HardwareConfig(batch_size, speculative_k, kv_cache_size, token_cache_size, enable_flash_attn, enable_gqa)`

### 4.7 Adaptive Batch Size

**Comportamento Observado:**
1. `_get_adaptive_batch_size(base_size)`:
   - Usa `get_adaptive_batch_size(base_size)` do Memory Guardian
   - Fallback: retorna `base_size`

### 4.8 Memory Limit

**Comportamento Observado:**
1. `_get_memory_limit()`:
   - Usa `get_memory_limit_mb()` do Memory Guardian
   - Fallback: 1500MB

### 4.9 Device Resolution

**Comportamento Observado:**
1. `_resolve_device(device)`:
   - **'auto'**:
     - Retorna 'cuda' se `has_cuda and vram_gb >= 1.0`
     - Retorna 'cpu' caso contrário
   - **'cpu'**: retorna 'cpu'
   - **'cuda'**: retorna 'cuda'
   - **outro**: log warning, retorna 'auto'

### 4.10 Heterogeneous Pipeline

**Comportamento Observado:**
1. `_setup_heterogeneous_pipeline()`:
   - Retorna `False` se `device != 'cuda'`
   - Carrega `libpipeline_heterogeneous.dll`
   - Chama `setup_heterogeneous_pipeline_auto(total_layers, transfer_buffer_size)`
   - Verifica `is_heterogeneous_configured()`
   - Se True:
     - Configura split manual: GPU layers 0-10, CPU layers 11-27
     - Armazena `heterogeneous_config`
     - Retorna `True`
   - Se False ou Exception:
     - Log warning
     - Retorna `False`

**Valores Esperados:**
- `total_layers`: 28 (Qwen3-VL-2B)
- `gpu_layers`: 11 (0-10)
- `cpu_layers`: 17 (11-27)
- `transfer_buffer_size`: 100MB

---

## Validação Pós-Refatoração

### Checklist de Validação

Use esta lista para validar a refatoração:

#### Qwen3VLGenerator
- [ ] Inicialização valida DLLs obrigatórias
- [ ] Memory Guardian é inicializado (fallback se não disponível)
- [ ] Hardware é detectado (RAM, VRAM, CPU, CUDA)
- [ ] Device resolution funciona (auto/cpu/cuda)
- [ ] Pipeline heterogêneo configura se GPU disponível
- [ ] encode retorna List[int]
- [ ] decode retorna str
- [ ] decode([]) retorna ""
- [ ] generate produz texto
- [ ] generate para no EOS
- [ ] generate respeita max_new_tokens
- [ ] temperature/top_p/top_k afetam sampling
- [ ] generate_batch retorna lista com mesmo tamanho
- [ ] Memory monitoring é chamado durante geração

#### Qwen3VLInferencePipeline
- [ ] DeprecationWarning é exibido
- [ ] Todos modos inicializam (standard/lazy/batched/adaptive)
- [ ] __call__ detecta str vs List[str]
- [ ] generate é alias para __call__

#### ContinuousBatchGenerator
- [ ] add_request adiciona a active_sequences
- [ ] add_request retorna False se batch cheio
- [ ] generate_step produz tokens
- [ ] generate_step detecta EOS
- [ ] generate_all completa todos requests
- [ ] TokenCacheManager compute_hash retorna int
- [ ] TokenCacheManager find_match retorna -1 se vazio
- [ ] clear limpa todos recursos

#### Hardware Detection
- [ ] GPU detection funciona (com e sem GPU Detector)
- [ ] VRAM detection usa nvidia-smi
- [ ] RAM detection funciona por SO
- [ ] CPU threads detection funciona
- [ ] Hardware classification usa thresholds corretos
- [ ] Hardware configuration retorna valores esperados
- [ ] Device resolution funciona (auto/cpu/cuda)
- [ ] Heterogeneous pipeline configura se GPU disponível

---

## Notas Importantes

1. **Comportamentos que PODEM mudar:**
   - Valores exatos de batch_size (dependem de hardware)
   - Tempos de execução (otimizações permitidas)
   - Logs e mensagens (podem ser refinados)

2. **Comportamentos que NÃO PODEM mudar:**
   - Assinaturas de métodos públicos
   - Tipos de retorno
   - Comportamento de encode/decode roundtrip
   - Thresholds de hardware classification
   - Fallbacks quando dependências não disponíveis

3. **Bugs conhecidos capturados:**
   - Hardware classification usa `< 8` para medium, não `<= 8`
   - Memory Guardian pode falhar se DLL não encontrada
   - Nvidia-smi pode timeout em sistemas lentos

---

**Documento gerado em:** 2026-03-12  
**Versão:** 1.0  
**Autor:** Testing Specialist Agent
