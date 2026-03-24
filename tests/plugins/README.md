# Testes de Plugins - Inference-PIO

Este diretório contém testes para todos os plugins do Inference-PIO.

## Estrutura

```
tests/plugins/
├── __init__.py
├── README.md
├── cpu/
│   ├── __init__.py
│   └── test_plugin.py
├── cuda/
│   ├── __init__.py
│   └── test_plugin.py
├── opencl/
│   ├── __init__.py
│   └── test_plugin.py
├── opencl_intel/
│   ├── __init__.py
│   └── test_plugin.py
└── opencl_amd/
    ├── __init__.py
    └── test_plugin.py
```

## Executando os Testes

### Todos os testes de plugins

```bash
pytest tests/plugins/ -v
```

### Testes de um plugin específico

```bash
pytest tests/plugins/cpu/ -v
pytest tests/plugins/cuda/ -v
pytest tests/plugins/opencl/ -v
```

### Com coverage

```bash
pytest tests/plugins/ --cov=inference_pio.plugins --cov-report=html
```

## Estrutura de Cada Teste

Cada plugin deve ter:

1. **test_plugin.py**: Testes unitários do plugin
   - Teste de inicialização
   - Teste de cleanup
   - Teste de get_device_info
   - Testes de funcionalidades específicas

2. **README.md**: Documentação específica do plugin
   - Requisitos
   - Como executar testes
   - Troubleshooting

## Critérios de Sucesso

- ✅ 100% dos testes passando
- ✅ Coverage mínimo de 90%
- ✅ Zero imports externos (apenas stdlib e inference_pio)
- ✅ Testes isolados e reproduzíveis

## Adicionando Novos Plugins

Para adicionar um novo plugin:

1. Criar diretório `tests/plugins/<nome>/`
2. Criar `__init__.py`
3. Criar `test_plugin.py` com testes de inicialização
4. Criar `README.md` com documentação
5. Adicionar ao registry se necessário

## Validação de Interface

Todos os plugins devem implementar:

- `IPlugin.initialize()` → `bool`
- `IPlugin.cleanup()` → `None`
- `IPlugin.get_device_info()` → `Dict[str, Any]`

Plugins GPU devem implementar adicionalmente:

- `IGPUPlugin.allocate(size_bytes)` → `Any`
- `IGPUPlugin.free(ptr)` → `None`
- `IGPUPlugin.memcpy_h2d(dst, src, size)` → `None`
- `IGPUPlugin.memcpy_d2h(dst, src, size)` → `None`
- `IGPUPlugin.synchronize()` → `None`
- `IGPUPlugin.matmul(a, b, c, M, N, K)` → `None`
