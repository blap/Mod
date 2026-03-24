# Plano para Aumentar Cobertura de Testes para >85%

## Status Atual
- **Cobertura:** 28% (3063/10818 linhas)
- **Meta:** >85%
- **Gap:** ~57%

## Arquivos Prioritários (Maior Impacto)

### 1. backend.py (842 linhas, 53% cobertura)
**Prioridade:** ALTA
**Linhas não cobertas:** 392
**Ações:**
- Testar métodos Tensor não cobertos (transpose, scale, sigmoid, etc.)
- Testar fallback Python quando DLL não disponível
- Testar branches CUDA/CPU
- Testar error handling (OSError, DLL not found)

### 2. cpp_tensor_ops_wrapper.py (938 linhas, 14% cobertura)
**Prioridade:** ALTA
**Linhas não cobertas:** 805
**Ações:**
- Testar fallback Python quando C++ falha
- Testar todas as operações tensor (add, mul, matmul, etc.)
- Mock de ctypes.CDLL para simular falhas

### 3. architecture.py - qwen3_vl_2b (540 linhas, 9% cobertura)
**Prioridade:** ALTA
**Linhas não cobertas:** 493
**Ações:**
- Testar arquitetura do modelo
- Testar forward pass
- Mock de componentes dependentes de DLL

### 4. ultra_fast_loader.py (1002 linhas, 11% cobertura)
**Prioridade:** ALTA
**Linhas não cobertas:** 896
**Ações:**
- Testar carregamento de pesos
- Testar error handling (arquivo faltando, formato inválido)
- Mock de file I/O

### 5. fast_weight_loader.py (463 linhas, 17% cobertura)
**Prioridade:** ALTA
**Linhas não cobertas:** 384
**Ações:**
- Testar carregamento rápido de pesos
- Testar cache de pesos
- Mock de file I/O

### 6. cuda_context.py (219 linhas, 22% cobertura)
**Prioridade:** MÉDIA
**Linhas não cobertas:** 171
**Ações:**
- Mock de CUDA não disponível
- Testar inicialização de contexto
- Testar error handling

### 7. cuda_streams.py (244 linhas, 20% cobertura)
**Prioridade:** MÉDIA
**Linhas não cobertas:** 194
**Ações:**
- Mock de CUDA streams
- Testar criação e destruição de streams
- Testar sincronização

### 8. tensor_pool.py (146 linhas, 23% cobertura)
**Prioridade:** MÉDIA
**Linhas não cobertas:** 112
**Ações:**
- Testar alocação de tensores
- Testar reutilização de memória
- Testar garbage collection

### 9. Camadas qwen3_0_6b (65+25+16 linhas, 17-38% cobertura)
**Prioridade:** MÉDIA
**Ações:**
- Testar attention.py
- Testar mlp.py
- Testar norm.py

### 10. Managers qwen3_0_6b (63+72 linhas, 19-21% cobertura)
**Prioridade:** MÉDIA
**Ações:**
- Testar kv_cache.py
- Testar memory.py

## Estratégia de Implementação

### Fase 1: Backend e Core (28% → 50%)
1. Criar testes para backend.py (Tensor methods)
2. Criar testes para cpp_tensor_ops_wrapper.py
3. Criar testes para tensor_pool.py

### Fase 2: Model Loaders (50% → 65%)
1. Criar testes para ultra_fast_loader.py
2. Criar testes para fast_weight_loader.py

### Fase 3: CUDA (65% → 75%)
1. Criar testes para cuda_context.py
2. Criar testes para cuda_streams.py

### Fase 4: Model Layers (75% → 85%)
1. Criar testes para architecture.py
2. Criar testes para camadas (attention, mlp, norm)
3. Criar testes para managers (kv_cache, memory)

## Padrões de Teste

### Mock de DLLs
```python
@mock.patch('ctypes.CDLL')
def test_dll_not_found(self, mock_cdll):
    """Testar fallback quando DLL não encontrada."""
    mock_cdll.side_effect = OSError("DLL not found")
    # Testar fallback Python
```

### Mock de CUDA
```python
@mock.patch('torch.cuda.is_available', return_value=False)
def test_cpu_fallback(self, mock_cuda):
    """Testar fallback CPU quando CUDA indisponível."""
```

### Teste de Error Handling
```python
def test_invalid_shape(self):
    """Testar handling de shape inválido."""
    with self.assertRaises(ValueError):
        Tensor([-1, -1])  # Shape inválido
```

## Execução

### Gerar Relatório
```bash
python -m coverage erase
python -m coverage run --source=inference_pio -m unittest discover -s tests
python -m coverage report --show-missing
python -m coverage html
```

### Validação
- Cobertura total >85%
- backend.py >90%
- plugins/common/ >85%
- models/qwen3_*/layers/ >85%
- Zero testes quebrados
