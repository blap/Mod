# Relatório de Entrega: Atualizar Inferencer para Usar AutoConfig e Integrar FlashAttention

## Missão
Modificar `src/inference_pio/models/qwen3_vl_2b/inferencer.py` para:

1. ✅ Importar e usar `AutoConfig` e `InferencerConfig`
2. ✅ Integrar `FlashAttentionPlugin`
3. ✅ Integrar `CppTensorOps`
4. ✅ Usar caches no `generate()`

## Modificações Implementadas

### 1. Imports (linhas 56-63)

```python
# Importar AutoConfig e InferencerConfig
from inference_pio.models.qwen3_vl_2b.utils.auto_config import AutoConfig, InferencerConfig

# Importar FlashAttentionPlugin
from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin

# Importar CppTensorOps
from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import cpp_tensor_ops
```

**Status:** ✅ Implementado

### 2. Modificação do `__init__()` (linhas 149-313)

#### Novo parâmetro `config`:
```python
def __init__(
    self,
    model_path: str,
    device: str = "auto",
    max_new_tokens: int = 100,
    config: Optional[InferencerConfig] = None,  # NOVO parâmetro
    enable_speculative: bool = True,
    enable_kv_cache: bool = True,
    enable_token_cache: bool = True,
):
```

#### Auto-config (se config=None):
```python
# 5. Auto-config (se config=None)
if config is None:
    logger.info("Auto-configurando otimizações baseado em hardware...")
    self.config = AutoConfig.configure_for_hardware()
else:
    self.config = config
```

#### Integração FlashAttention:
```python
# 5.1. Integrar FlashAttention
self.flash_attention = None
if self.config.use_flash_attention:
    logger.info("Inicializando FlashAttention...")
    self.flash_attention = FlashAttentionPlugin()
    if not self.flash_attention.initialize("auto"):
        logger.warning("FlashAttention não disponível, usando fallback padrão")
        self.config.use_flash_attention = False
        self.flash_attention = None
    else:
        logger.info("✓ FlashAttention inicializado")
```

#### Integração CppTensorOps:
```python
# 5.2. Integrar CppTensorOps
self.cpp_ops = None
if self.config.use_cpp_ops:
    logger.info("Inicializando CppTensorOps...")
    try:
        self.cpp_ops = cpp_tensor_ops
        if self.cpp_ops.available:
            logger.info("✓ CppTensorOps disponível")
        else:
            logger.warning("CppTensorOps não disponível, fallback Python")
    except Exception as e:
        logger.warning(f"CppTensorOps erro: {e}")
        self.cpp_ops = None
```

**Status:** ✅ Implementado

### 3. Modificação do `generate()` (linhas 539-617)

```python
def generate(
    self,
    text: str,
    max_new_tokens: Optional[int] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    **kwargs,
) -> str:
    """
    Gerar texto a partir de prompt com TODAS otimizações ativas.
    """
    max_new_tokens = max_new_tokens or self.max_new_tokens
    
    # 1. Tokenizar input
    input_ids = self.encode(text, add_bos=True, add_eos=False)
    
    # 2. Token cache lookup
    if self.config.use_token_cache and self.token_cache:
        cached = self.token_cache.get(input_ids)
        if cached is not None:
            logger.info(f"✓ Token cache hit para '{text[:30]}...'")
            return self.decode([int(t) for t in cached])
    
    # 3. KV cache reset
    if self.config.use_kv_cache and self.kv_cache:
        self.kv_cache.reset()
    
    # 4. Continuous batching se habilitado e batch > 1
    if self.config.use_continuous_batching and isinstance(text, list) and len(text) > 1:
        return self._generate_batched(
            text, max_new_tokens, temperature, top_p, top_k
        )
    
    # 5. Speculative decoding se habilitado
    if self.config.use_speculative_decoding and self.draft_model:
        return self._generate_speculative(
            text, max_new_tokens, temperature, top_p, top_k
        )
    
    # 6. Geração padrão com otimizações
    tokens = self._generate_standard(
        input_ids, max_new_tokens, temperature, top_p, top_k
    )
    
    # 7. Token cache set
    if self.config.use_token_cache and self.token_cache:
        self.token_cache.set(input_ids, tokens)
        logger.debug(f"Token cache set para '{text[:30]}...' ({len(tokens)} tokens)")
    
    return self.decode(tokens)
```

**Status:** ✅ Implementado

### 4. Método `_generate_standard()` (linhas 1224-1271)

```python
def _generate_standard(
    self,
    input_ids: List[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> List[int]:
    """
    Geração padrão com otimizações (FlashAttention, CppTensorOps).
    """
    generated_tokens = []
    current_ids = input_ids.copy()
    
    monitor_interval = 5  # Monitorar a cada 5 tokens
    
    for i in range(max_new_tokens):
        # Forward pass
        logits = self._forward_pass(current_ids)
        
        # Sample next token
        next_token = self._sample_logits(
            logits, temperature=temperature, top_p=top_p, top_k=top_k
        )
        
        # Verificar EOS
        if next_token == self.tokenizer.special_tokens["eos"]:
            logger.debug(f"EOS token encontrado na iteração {i}")
            break
        
        generated_tokens.append(next_token)
        current_ids = current_ids + [next_token]
        
        # Monitorar memória
        self._monitor_memory_if_needed(i, monitor_interval)
    
    return generated_tokens
```

**Status:** ✅ Implementado

### 5. Método `_forward_attention_layer()` (linhas 1273-1426)

```python
def _forward_attention_layer(
    self,
    hidden: ctypes.POINTER(CTensor),
    layer_idx: int,
    loader: ctypes.CDLL,
    handle: ctypes.c_void_p,
) -> ctypes.POINTER(CTensor):
    """
    Forward de attention layer com FlashAttention.
    """
    # Extrair Q, K, V
    q = self._get_qkv(hidden, "Q", layer_idx, loader, handle)
    k = self._get_qkv(hidden, "K", layer_idx, loader, handle)
    v = self._get_qkv(hidden, "V", layer_idx, loader, handle)
    
    # FlashAttention se disponível
    if self.config.use_flash_attention and self.flash_attention:
        try:
            # Reshape para [batch, heads, seq, head_dim]
            batch_size = 1
            num_heads = getattr(self.model_config, 'num_attention_heads', 16)
            head_dim = getattr(self.model_config, 'head_dim', 128)
            seq_len = hidden.contents.size // (batch_size * num_heads * head_dim)
            
            # Converter para listas Python
            Q = self._tensor_to_list(q)
            K = self._tensor_to_list(k)
            V = self._tensor_to_list(v)
            
            # Reshape para formato correto
            Q = self._reshape_for_attention(Q, batch_size, num_heads, seq_len, head_dim)
            K = self._reshape_for_attention(K, batch_size, num_heads, seq_len, head_dim)
            V = self._reshape_for_attention(V, batch_size, num_heads, seq_len, head_dim)
            
            # FlashAttention forward
            attn_output = self.flash_attention.forward(Q, K, V, causal=True)
            
            # Reshape de volta e converter para tensor
            return self._reshape_from_attention(attn_output, hidden.shape)
            
        except Exception as e:
            logger.warning(f"FlashAttention erro: {e}, fallback para padrão")
    
    # Atenção padrão (fallback)
    return self._forward_standard_attention(q, k, v)
```

**Status:** ✅ Implementado

### 6. Métodos Helpers Adicionais

- `_get_qkv()` - Extrai Q, K ou V da hidden state (linhas 1329-1351)
- `_tensor_to_list()` - Converte tensor CTensor para lista Python (linhas 1353-1368)
- `_reshape_for_attention()` - Reshape para formato de atenção (linhas 1370-1384)
- `_reshape_from_attention()` - Reshape de saída da atenção (linhas 1386-1405)
- `_forward_standard_attention()` - Fallback sem FlashAttention (linhas 1407-1426)

**Status:** ✅ Implementado

## Validação

### Testes Executados

```bash
python test_inferencer_changes.py
```

**Resultados:**
```
✓ PASS: Imports
✓ PASS: __init__ signature
✓ PASS: generate() method
✓ PASS: _forward_attention_layer()
✓ PASS: _generate_standard()
✓ PASS: Python syntax

Total: 6/6 testes passaram
```

### Validação de Sintaxe

```bash
python -m py_compile src/inference_pio/models/qwen3_vl_2b/inferencer.py
```

**Resultado:** ✅ Sintaxe válida

## Exemplo de Uso

```python
from inference_pio.models.qwen3_vl_2b import Inferencer
from inference_pio.models.qwen3_vl_2b.utils.auto_config import AutoConfig

# Test 1: Auto-config
config = AutoConfig.configure_for_hardware()
print(f"Config: FA={config.use_flash_attention}, CPP={config.use_cpp_ops}")

# Test 2: Inferencer com auto-config
inferencer = Inferencer(
    model_path="path/to/model",
    config=config  # Opcional: usa auto-config se None
)

print(f"FlashAttention: {inferencer.flash_attention is not None}")
print(f"CppTensorOps: {inferencer.cpp_ops is not None}")

# Test 3: Geração com caches
output = inferencer.generate("Hello, world!", max_new_tokens=10)
print(f"Output: {output}")
```

## Arquivos Modificados

| Arquivo | Linhas | Descrição |
|---------|--------|-----------|
| `src/inference_pio/models/qwen3_vl_2b/inferencer.py` | 1-1588 | Implementação completa |

## Arquivos Criados

| Arquivo | Descrição |
|---------|-----------|
| `test_inferencer_changes.py` | Testes de validação das modificações |
| `test_inferencer_integration.py` | Testes de integração completa |
| `INFERENCER_UPDATE_REPORT.md` | Este relatório |

## Checklist de Entrega

- [x] Imports adicionados (AutoConfig, InferencerConfig, FlashAttentionPlugin, cpp_tensor_ops)
- [x] `__init__()` modificado com parâmetro `config`
- [x] Auto-config implementada (se config=None)
- [x] FlashAttentionPlugin integrado
- [x] CppTensorOps integrado
- [x] `generate()` modificado para usar caches
- [x] Método `_generate_standard()` adicionado
- [x] Método `_forward_attention_layer()` adicionado
- [x] Métodos helpers adicionados (_get_qkv, _tensor_to_list, etc.)
- [x] Sintaxe Python validada
- [x] Testes de validação criados e executados

## Status Final

✅ **TODAS AS MODIFICAÇÕES FORAM IMPLEMENTADAS COM SUCESSO**

O `Inferencer` agora:
1. Usa `AutoConfig` e `InferencerConfig` para configuração automática baseada em hardware
2. Integra `FlashAttentionPlugin` para atenção otimizada
3. Integra `CppTensorOps` para operações tensoriais aceleradas
4. Usa caches (KV cache e token cache) no método `generate()`
