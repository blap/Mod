# Testes do Plugin CPU

## Requisitos

- Python 3.8+
- pytest
- inference_pio instalado

## Executando Testes

```bash
# Todos os testes do plugin CPU
pytest tests/plugins/cpu/ -v

# Com coverage
pytest tests/plugins/cpu/ --cov=inference_pio.plugins.cpu --cov-report=html

# Teste específico
pytest tests/plugins/cpu/test_plugin.py::TestCPUPlugin::test_cpu_plugin_initialize -v
```

## Testes Incluídos

1. **test_cpu_plugin_initialize**: Verifica inicialização bem-sucedida
2. **test_cpu_plugin_cleanup**: Verifica cleanup correto
3. **test_cpu_plugin_get_device_info**: Verifica informações do dispositivo
4. **test_cpu_plugin_interface**: Verifica conformidade com IPlugin
5. **test_cpu_plugin_create_mlp_layer**: Testa criação de camada MLP
6. **test_cpu_plugin_create_attention_layer**: Testa criação de camada Attention
7. **test_cpu_plugin_create_norm_layer**: Testa criação de camada RMSNorm

## Troubleshooting

### Erro: ModuleNotFoundError

Certifique-se que o inference_pio está instalado:

```bash
pip install -e .
```

### Erro: DLL não encontrada

O plugin CPU funciona em modo fallback Python puro se as DLLs não estiverem disponíveis. Os testes devem passar mesmo sem DLLs.
