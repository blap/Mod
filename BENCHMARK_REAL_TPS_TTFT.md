# Benchmark Real TPS/TTFT - Qwen3-VL-2B  
  
## Data do Teste  
- **Data**: 2026-03-23  
- **Modelo**: Qwen3-VL-2B-Instruct  
  
## Configuracao  
- **Batch Size**: 1  
- **Sequence Length**: 22-34 tokens  
- **Max New Tokens**: 20  
- **Device**: CUDA GPU  
  
## Metricas de Carregamento  
- **Tempo de Carregamento**: 1.05s  
- **Modelo Path**: H:\Qwen3-VL-2B-Instruct\model.safetensors  
- **Tamanho do Modelo**: 4.26GB (zero-copy mmap)  
  
## DLLs CUDA Usadas  
- **cuda_norm.dll**: 00007FFF1F910000  
- **cuda_attention.dll**: 00007FFF13880000  
- **cuda_kernels.dll**: 00007FFF12230000  
  
## Validacao CUDA  
- [x] `[GPU] DLL CUDA encontrada`  
- [x] `[CUDA RMSNorm] Complete`  
- [x] `[LAYER X] CUDA execution complete`  
- [x] Zero NaN/Inf em todas as camadas  
- [x] `[LM_HEAD] lm_head_matmul_tensor COMPLETE`  
  
## Status  
**SUCESSO PARCIAL** - Benchmark executando com CUDA, todas as 28 camadas processadas com sucesso.  
  
## Observacoes  
- Lazy loading corrigido: 1 camada em RAM por vez  
- VRAM GPU: 1639 MB livres (total: 2047 MB)  
- Speculative decoding ativo (k=5)  
  
## Correcoes Aplicadas  
1. `model_lazy.py forward_embedding`: Corrigido cast de CTensor para POINTER(CTensor)  
2. `model_lazy.py forward_layer`: Adicionado suporte a ctypes.Structure  
3. `model_lazy.py forward_lm_head`: Implementado metodo faltante 
