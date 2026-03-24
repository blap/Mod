# Testes do Plugin OpenCL

## Requisitos

- Python 3.8+
- pytest
- inference_pio instalado
- OpenCL ICD (opcional, fallback para CPU disponível)

## Executando Testes

```bash
# Todos os testes do plugin OpenCL
pytest tests/plugins/opencl/ -v

# Com coverage
pytest tests/plugins/opencl/ --cov=inference_pio.plugins.opencl --cov-report=html

# Teste específico
pytest tests/plugins/opencl/test_plugin.py::TestOpenCLPlugin::test_opencl_plugin_initialize -v
```

## Testes Incluídos

1. **test_opencl_plugin_initialize**: Verifica inicialização (GPU ou CPU fallback)
2. **test_opencl_plugin_cleanup**: Verifica cleanup correto
3. **test_opencl_plugin_get_device_info**: Verifica informações do dispositivo
4. **test_opencl_plugin_interface**: Verifica conformidade com IPlugin
5. **test_opencl_plugin_is_available**: Verifica método is_available
6. **test_opencl_plugin_matmul_cpu_fallback**: Testa matmul com fallback CPU
7. **test_opencl_plugin_softmax_cpu_fallback**: Testa softmax com fallback CPU
8. **test_opencl_plugin_rms_norm_cpu_fallback**: Testa RMSNorm com fallback CPU
9. **test_opencl_plugin_create_layers**: Testa criação de camadas

## Notas

- Os testes funcionam com ou sem GPU OpenCL
- Sem GPU, o plugin usa fallback CPU
- OpenCL é carregado dinamicamente se disponível

## Troubleshooting

### Erro: OpenCL not found

O plugin funciona em modo fallback CPU. Os testes devem passar.

### Erro: cl.dll não encontrada

DLL OpenCL é carregada dinamicamente. Se não disponível, fallback CPU é usado.
