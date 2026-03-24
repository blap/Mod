# Implementation Plan - Corrigir Integração REAL do KV Cache

## 1. 🔍 Analysis & Context

*   **Objective:** Corrigir integração do KV Cache no `inferencer.py` para que `kv_cache.get()` seja usado no forward pass e `kv_cache.update()` seja chamado após cada forward pass.
*   **Affected Files:** 
    - `src/inference_pio/models/qwen3_vl_2b/inferencer.py` (principal)
    - `src/inference_pio/models/qwen3_vl_2b/kv_cache_manager.py` (referência)
*   **Key Dependencies:** 
    - `KVCacheManager` com métodos `get()`, `update()`, `init_cache()`
    - `Tensor` class da `inference_pio.core.engine.backend`
    - Forward pass do modelo Qwen3-VL-2B (28 layers)
*   **Risks/Unknowns:** 
    - Arquitetura do Qwen3-VL-2B usa GQA (Grouped Query Attention) com 16 query heads e 8 KV heads
    - Forward pass atual retorna apenas logits, não expõe K/V states intermediários
    - Necessário capturar K/V states durante o forward pass sem breaking changes na API

## 2. 📋 Checklist

- [ ] Passo 1: Adicionar atributo `_last_kv_states` no `__init__` para armazenar K/V states por camada
- [ ] Passo 2: Modificar `_forward_pass_cpu()` para capturar K/V states durante forward das layers
- [ ] Passo 3: Modificar `_forward_pass_heterogeneous()` para capturar K/V states nas GPU e CPU layers
- [ ] Passo 4: Corrigir `_generate_standard()` para usar resultado de `kv_cache.get()` no forward pass
- [ ] Passo 5: Corrigir `_store_kv_states()` para chamar `kv_cache.update()` com K/V states reais
- [ ] Passo 6: Corrigir `_generate_with_early_exit()` para integrar com KV cache
- [ ] Passo 7: Adicionar logging estruturado para KV cache hit/miss e update
- [ ] Verification: Testar geração com e sem KV cache habilitado

## 3. 📝 Step-by-Step Implementation Details

### Passo 1: Adicionar atributo `_last_kv_states` no `__init__`

*   **Goal:** Inicializar estrutura para armazenar K/V states capturados durante forward pass
*   **Action:**
    - Em `src/inference_pio/models/qwen3_vl_2b/inferencer.py`, após linha 289 (onde `self.kv_cache` é criado)
    - Adicionar: `self._last_kv_states: List[Tuple[Any, Any]] = []` para armazenar (k_state, v_state) por camada
*   **Verification:** Atributo deve ser inicializado como lista vazia quando `enable_kv_cache=True`

### Passo 2: Modificar `_forward_pass_cpu()` para capturar K/V states

*   **Goal:** Capturar K/V states durante execução das layers no CPU
*   **Action:**
    - Em `_forward_pass_cpu()` (linha ~1324), dentro do loop `for layer_idx in range(num_layers):`
    - Após cada chamada de `lazy_model_loader_forward_layer`, extrair K/V states do `hidden` tensor
    - Armazenar em `self._last_kv_states.append((k_state, v_state))`
    - **Nota:** Como o forward pass atual não separa K/V explicitamente, precisamos:
        1. Resetar `self._last_kv_states = []` no início do forward pass
        2. Para cada layer, após computação, extrair porções correspondentes a keys e values
        3. Considerar GQA: 16 query heads, 8 KV heads → K/V têm shape [batch, seq, 8, 128]
*   **Implementation Detail:**
    ```python
    # No início de _forward_pass_cpu(), após linha 1318
    self._last_kv_states = []  # Reset para novo forward pass
    
    # Dentro do loop de layers (após linha 1398)
    hidden = new_hidden
    
    # Capturar K/V states para esta layer
    if self.kv_cache and self.enable_kv_cache:
        # Extrair K/V do hidden state (implementação simplificada)
        # Em produção, isso requer acesso aos estados internos do attention
        k_state = self._extract_k_state(hidden, layer_idx)
        v_state = self._extract_v_state(hidden, layer_idx)
        self._last_kv_states.append((k_state, v_state))
    ```
*   **Verification:** `self._last_kv_states` deve ter 28 entradas após forward pass completo

### Passo 3: Modificar `_forward_pass_heterogeneous()` para capturar K/V states

*   **Goal:** Capturar K/V states em pipeline heterogêneo GPU+CPU
*   **Action:**
    - Similar ao Passo 2, mas em `_forward_pass_heterogeneous()` (linha ~1427)
    - Capturar states após CPU layers (antes e depois GPU)
    - Capturar states após GPU layers (via `gpu_backend.execute_layers`)
*   **Verification:** K/V states capturados em todas as 28 layers

### Passo 4: Corrigir `_generate_standard()` para usar `kv_cache.get()`

*   **Goal:** Usar estados em cache no forward pass quando disponível
*   **Action:**
    - Em `_generate_standard()` (linhas 726-729)
    - Modificar para passar `use_cache=True` e `cache_states` para `_forward_pass()`
    - **Challenge:** `_forward_pass()` atualmente não aceita parâmetros de cache
    - **Solução:** Adicionar parâmetros opcionais `use_cache: bool = False` e `cache_states: Optional[Tuple[Tensor, Tensor]] = None`
    - No forward pass, se `use_cache=True` e `cache_states` disponível, concatenar com input embeddings
*   **Implementation Detail:**
    ```python
    # Em _generate_standard(), linhas 726-742
    # 2.5. Verificar KV Cache
    cached_kv = None
    if self.kv_cache and self.enable_kv_cache:
        cached_states = self.kv_cache.get(self.kv_cache.seq_len)
        if cached_states:
            k_cache, v_cache = cached_states
            cached_kv = (k_cache, v_cache)
            logger.debug(f"KV Cache hit! Usando {self.kv_cache.seq_len} estados em cache")
    
    # 3.1. Forward pass (modificar para aceitar cache)
    logits = self._forward_pass(current_ids, use_cache=True, cache_states=cached_kv)
    ```
*   **Verification:** Forward pass deve receber e usar estados em cache quando disponíveis

### Passo 5: Corrigir `_store_kv_states()` para chamar `kv_cache.update()`

*   **Goal:** Armazenar K/V states reais no cache após forward pass
*   **Action:**
    - Substituir método `_store_kv_states()` (linhas 976-979)
    - Implementação deve:
        1. Verificar se `self._last_kv_states` foi populado pelo forward pass
        2. Para cada layer, chamar `self.kv_cache.update(k_state, v_state, start_pos=self.kv_cache.seq_len)`
        3. Logging estruturado
*   **Implementation Detail:**
    ```python
    def _store_kv_states(self, hidden_states: Any, layer_idx: int):
        """
        Armazenar estados K/V no KV Cache.
        
        Args:
            hidden_states: Estados ocultos da camada (não usado, mantido para compatibilidade)
            layer_idx: Índice da camada
        """
        if not self.kv_cache or not self.enable_kv_cache:
            return
        
        # Verificar se temos K/V states do forward pass
        if not hasattr(self, '_last_kv_states') or not self._last_kv_states:
            logger.warning("_store_kv_states: _last_kv_states vazio, forward pass não capturou states")
            return
        
        # Atualizar cache com K/V states de TODAS as layers
        # Nota: layer_idx é o índice da camada atual, mas precisamos atualizar todas
        for idx, (k_state, v_state) in enumerate(self._last_kv_states):
            self.kv_cache.update(k_state, v_state, start_pos=self.kv_cache.seq_len)
        
        logger.debug(f"KV Cache update: {len(self._last_kv_states)} layers, seq_len {self.kv_cache.seq_len}")
    ```
*   **Verification:** `kv_cache.update()` chamado com K/V states reais após cada forward pass

### Passo 6: Corrigir `_generate_with_early_exit()` para integrar com KV cache

*   **Goal:** Repetir correções dos Passos 4-5 para geração com Early Exit
*   **Action:**
    - Em `_generate_with_early_exit()` (linhas 770-841)
    - Adicionar verificação de KV cache similar ao `_generate_standard()`
    - Chamar `_store_kv_states()` após forward pass com early exit
*   **Verification:** Early Exit generation também usa e atualiza KV cache

### Passo 7: Adicionar logging estruturado

*   **Goal:** Logging consistente para debugging e monitoramento
*   **Action:**
    - Adicionar logs nos seguintes pontos:
        1. KV Cache init: `logger.info(f"KV Cache inicializado: max_seq={self.kv_cache.max_seq}")`
        2. KV Cache hit: `logger.debug(f"KV Cache HIT: seq_len={self.kv_cache.seq_len}")`
        3. KV Cache miss: `logger.debug(f"KV Cache MISS: seq_len=0")`
        4. KV Cache update: `logger.debug(f"KV Cache UPDATE: layer={layer_idx}, new_seq_len={self.kv_cache.seq_len}")`
*   **Verification:** Logs aparecem durante geração com KV cache habilitado

## 4. 🧪 Testing Strategy

*   **Unit Tests:**
    - Testar `_create_kv_cache()` retorna `KVCacheManager` configurado
    - Testar `_forward_pass_cpu()` popula `_last_kv_states` com 28 entradas
    - Testar `_store_kv_states()` chama `kv_cache.update()` com parâmetros corretos
    - Testar `_generate_standard()` usa cache quando disponível
    
*   **Integration Tests:**
    - Gerar texto com `enable_kv_cache=True` e verificar aceleração vs `enable_kv_cache=False`
    - Verificar memória não vaza durante geração longa (100+ tokens)
    - Testar com Early Exit habilitado + KV Cache
    
*   **Manual Verification:**
    - Executar script de benchmark comparando geração com/sem KV cache
    - Verificar logs de KV Cache hit/miss/update
    - Validar output de texto é idêntico com/sem KV cache (correção numérica)

## 5. ✅ Success Criteria

*   [ ] `kv_cache.get()` resultado é USADO no forward pass (passado como parâmetro)
*   [ ] `kv_cache.update()` é chamado após cada forward pass com K/V states reais
*   [ ] `_store_kv_states()` chama `kv_cache.update()` para cada uma das 28 layers
*   [ ] `_last_kv_states` é populado durante `_forward_pass_cpu()` e `_forward_pass_heterogeneous()`
*   [ ] Zero breaking changes na API pública (`generate()`, `_forward_pass()`)
*   [ ] Logging estruturado mostra KV Cache hit/miss/update
*   [ ] Geração com KV cache produz output idêntico (dentro de tolerância numérica) vs sem cache
*   [ ] Performance improvement mensurável em geração de texto longo (>50 tokens)
