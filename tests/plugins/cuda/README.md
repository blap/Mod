# Testes do Plugin CUDA

## Requisitos

- Python 3.8+
- pytest
- inference_pio instalado
- GPU NVIDIA (opcional, fallback para CPU disponível)

## Executando Testes

```bash
# Todos os testes do plugin CUDA
pytest tests/plugins/cuda/ -v

# Com coverage
pytest tests/plugins/cuda/ --cov=inference_pio.plugins.cuda --cov-report=html

# Teste específico
pytest tests/plugins/cuda/test_plugin.py::TestCUDAPlugin::test_cuda_plugin_initialize -v
```

## Testes Incluídos

1. **test_cuda_plugin_initialize**: Verifica inicialização (GPU ou CPU fallback)
2. **test_cuda_plugin_cleanup**: Verifica cleanup correto
3. **test_cuda_plugin_get_device_info**: Verifica informações do dispositivo
4. **test_cuda_plugin_interface_iplugin**: Verifica conformidade com IPlugin
5. **test_cuda_plugin_interface_igpu**: Verifica conformidade com IGPUPlugin
6. **test_cuda_plugin_gpu_methods_exist**: Verifica existência de métodos GPU
7. **test_cuda_plugin_allocate_free**: Testa alocação/liberação de memória
8. **test_cuda_plugin_synchronize**: Testa sincronização

## Notas

- Os testes funcionam com ou sem GPU NVIDIA
- Sem GPU, o plugin usa fallback CPU
- DLLs CUDA são carregadas dinamicamente se disponíveis

## Troubleshooting

### Erro: CUDA not found

O plugin funciona em modo fallback CPU. Os testes devem passar.

### Erro: DLL não encontrada

DLLs CUDA são carregadas dinamicamente. Se não disponíveis, o plugin usa fallback.
