# Testes do Plugin OpenCL Intel

## Requisitos

- Python 3.8+
- pytest
- inference_pio instalado
- GPU Intel com OpenCL (opcional, fallback para CPU disponível)

## Executando Testes

```bash
# Todos os testes do plugin OpenCL Intel
pytest tests/plugins/opencl_intel/ -v

# Com coverage
pytest tests/plugins/opencl_intel/ --cov=inference_pio.plugins.intel --cov-report=html

# Teste específico
pytest tests/plugins/opencl_intel/test_plugin.py::TestOpenCLIntelPlugin::test_opencl_intel_plugin_initialize -v
```

## Testes Incluídos

1. **test_opencl_intel_plugin_initialize**: Verifica inicialização
2. **test_opencl_intel_plugin_cleanup**: Verifica cleanup correto
3. **test_opencl_intel_plugin_get_device_info**: Verifica informações do dispositivo
4. **test_opencl_intel_plugin_interface**: Verifica conformidade com IPlugin
5. **test_opencl_intel_vendor_info**: Verifica vendor Intel

## Notas

- Os testes funcionam com ou sem GPU Intel
- Sem GPU, o plugin usa fallback CPU
- OpenCL é carregado dinamicamente se disponível

## Troubleshooting

### Erro: Module not found

Verifique se o módulo `inference_pio.plugins.intel` existe.

### Erro: OpenCL not found

O plugin funciona em modo fallback CPU. Os testes devem passar.
