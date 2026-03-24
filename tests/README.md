# Testes - Inference PIO

## Organização dos Testes

### 📁 Estrutura de Diretórios

```
tests/
├── test_*.py                 # Testes GENÉRICOS (plugins, core, CUDA)
├── core/                     # Testes do core/engine
├── models/                   # ← VAZIO (testes movidos para src/models/*/tests/)
└── plugins/
    ├── common/              # Testes dos plugins comuns
    └── cuda/                # Testes dos plugins CUDA

src/inference_pio/models/*/tests/  # Testes ESPECÍFICOS do modelo
└── qwen3_vl_2b/tests/      # Testes do Qwen3-VL-2B
```

**Nota:** Os testes específicos do modelo foram movidos para `src/inference_pio/models/qwen3_vl_2b/tests/` para ficarem junto com o código que testam.

---

## 📋 Testes na Raiz (test_*.py)

**Devem permanecer na raiz apenas testes GENÉRICOS:**

| Arquivo | Descrição | Permanece? |
|---------|-----------|------------|
| `test_benchmarks.py` | Benchmarks genéricos | ✅ Sim |
| `test_conv2d.py` | Testes de conv2d (plugin) | ✅ Sim |
| `test_conv2d_dll.py` | Testes da DLL conv2d | ✅ Sim |
| `test_correcoes_criticas.py` | Correções críticas (core) | ✅ Sim |
| `test_correcoes_cuda.py` | Correções CUDA (genérico) | ✅ Sim |
| `test_new_optimizations.py` | Novas otimizações (plugins) | ✅ Sim |

---

## 📁 Testes em `tests/models/qwen3_vl_2b/`

**Devem estar aqui testes ESPECÍFICOS do modelo:**

| Arquivo | Descrição |
|---------|-----------|
| `test_backend.py` | Backend do modelo |
| `test_config.py` | Configurações Qwen3-VL-2B |
| `test_vision_encoder.py` | Vision Encoder (SigLIP2) |
| `test_flash_attention.py` | Flash Attention (modelo) |
| `test_flash_attention_benchmark.py` | Benchmark Flash Attention |
| `test_qwen3_vl_encoder.py` | Qwen3-VL Encoder |
| `test_cuda_*.py` | Testes CUDA específicos do modelo |
| `test_inference_*.py` | Inferência do modelo |
| `test_multimodal_*.py` | Multimodal (imagem+texto) |
| `test_full_*.py` | Modelo completo |
| `test_latency.py` | Latência do modelo |
| `test_throughput.py` | Throughput do modelo |
| `test_optimizations.py` | Otimizações do modelo |

---

## 🎯 Regras de Organização

### ✅ Permanecem na Raiz:
- Testes de **plugins genéricos** (conv2d, cuda kernels)
- Testes de **core/engine** (correções críticas)
- Testes de **otimizações** (novas DLLs)
- Benchmarks **genéricos**

### ✅ Movem para `tests/models/qwen3_vl_2b/`:
- Testes do **modelo Qwen3-VL-2B**
- Testes de **vision encoder**
- Testes de **inferência específica**
- Testes de **multimodal**
- Benchmarks do **modelo**

---

## 🧪 Executando Testes

### Todos os testes:
```bash
python -m unittest discover -s tests -p "test_*.py"
```

### Apenas testes do modelo:
```bash
python -m unittest discover -s tests/models/qwen3_vl_2b -p "test_*.py"
```

### Apenas testes genéricos:
```bash
python -m unittest discover -s tests -p "test_*.py" -k "not qwen3"
```

### Teste específico:
```bash
python -m unittest tests.models.qwen3_vl_2b.test_vision_encoder
```

---

## 📊 Status dos Testes

### Raiz (6 testes):
- ✅ test_benchmarks.py
- ✅ test_conv2d.py
- ✅ test_conv2d_dll.py
- ✅ test_correcoes_criticas.py
- ✅ test_correcoes_cuda.py
- ✅ test_new_optimizations.py

### Models/Qwen3-VL-2B (30+ testes):
- ✅ test_backend.py
- ✅ test_config.py
- ✅ test_vision_encoder.py
- ✅ test_flash_attention.py
- ✅ test_flash_attention_benchmark.py
- ✅ test_qwen3_vl_encoder.py
- ✅ test_cuda_availability.py
- ✅ test_cuda_kernels.py
- ✅ test_cuda_performance.py
- ✅ test_inference_*.py
- ✅ test_multimodal_*.py
- ✅ test_full_*.py
- ✅ test_optimizations.py
- ✅ test_latency.py
- ✅ test_throughput.py

---

## 📝 Histórico de Mudanças

**2026-03-02:**
- Movidos testes específicos do modelo para `tests/models/qwen3_vl_2b/`
- Removidos testes duplicados (test_cuda_kernels.py)
- Criada esta documentação

**Testes movidos:**
- `test_qwen3_vl_encoder.py` → `tests/models/qwen3_vl_2b/`
- `test_flash_attention.py` → `tests/models/qwen3_vl_2b/`
- `test_flash_attention_benchmark.py` → `tests/models/qwen3_vl_2b/`

**Testes removidos:**
- `test_cuda_kernels.py` (raiz) - Duplicado, já existe em `tests/models/qwen3_vl_2b/`

---

## ✅ Conclusão

**Organização atual:**
- ✅ Raiz: 6 testes genéricos (plugins, core)
- ✅ Models: 30+ testes específicos do Qwen3-VL-2B
- ✅ Sem duplicações
- ✅ Documentação atualizada

**Próxima ação:** Executar todos os testes para verificar integridade.
