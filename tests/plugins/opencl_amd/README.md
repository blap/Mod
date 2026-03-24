# Testes do Plugin OpenCL AMD

## Requisitos

- Python 3.8+
- pytest
- inference_pio instalado
- GPU AMD com OpenCL (opcional, fallback para CPU disponível)

## Executando Testes

```bash
# Todos os testes do plugin OpenCL AMD
pytest tests/plugins/opencl_amd/ -v

# Com coverage
pytest tests/plugins/opencl_amd/ --cov=inference_pio.plugins.amd --cov-report=html

# Teste específico
pytest tests/plugins/opencl_amd/test_plugin.py::TestOpenCLAMDPlugin::test_opencl_amd_plugin_initialize -v
```

## Testes Incluídos

1. **test_opencl_amd_plugin_initialize**: Verifica inicialização
2. **test_opencl_amd_plugin_cleanup**: Verifica cleanup correto
3. **test_opencl_amd_plugin_get_device_info**: Verifica informações do dispositivo
4. **test_opencl_amd_plugin_interface**: Verifica conformidade com IPlugin
5. **test_opencl_amd_vendor_info**: Verifica vendor AMD

## Notas

- Os testes funcionam com ou sem GPU AMD
- Sem GPU, o plugin usa fallback CPU
- OpenCL é carregado dinamicamente se disponível

## Troubleshooting

### Erro: Module not found

Verifique se o módulo `inference_pio.plugins.amd` existe.

### Erro: OpenCL not found

O plugin funciona em modo fallback CPU. Os testes devem passar.
