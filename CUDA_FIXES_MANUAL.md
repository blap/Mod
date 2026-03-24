# CUDA Memory Fixes - Manual Patch Required  
  
## Status: Kernels Recompilados ?  
  
Os seguintes kernels CUDA foram recompilados para sm_61 (GTX 1050 Ti):  
- `cuda_norm.dll` - RMSNorm kernels  
- `cuda_attention.dll` - GQA Attention kernels  
- `cuda_kernels.dll` - SwiGLU MLP kernels  
  
## Correcoes Manuais Necessarias no lazy_model_loader.cpp  
  
### FIX 1: Error checking para cudaMemcpy H2D  
**Local:** Linha ~1318  
**Antes:**  
```cpp  
cudaMemcpy(d_hidden, hidden_data, hidden_bytes, cudaMemcpyHostToDevice);  
```  
**Depois:**  
```cpp  
cudaError_t h2dErr = cudaMemcpy(d_hidden, hidden_data, hidden_bytes, cudaMemcpyHostToDevice);  
if (h2dErr != cudaSuccess) {  
    fprintf(stderr, "[LAYER %d] CUDA memcpy H2D failed: %s\\n", layer_idx, cudaGetErrorString(h2dErr));  
    cudaFree(d_hidden);  
    raise_runtime_error("CUDA memcpy H2D failed");  
}  
```  
 
### FIX 2: Synchronization antes de cudaFree D2H  
**Local:** Linha ~1385  
**Antes:**  
```cpp  
cudaMemcpy(hidden_data, d_hidden, hidden_bytes, cudaMemcpyDeviceToHost);  
cudaFree(d_hidden);  
```  
**Depois:**  
```cpp  
cudaError_t d2hErr = cudaMemcpy(hidden_data, d_hidden, hidden_bytes, cudaMemcpyDeviceToHost);  
if (d2hErr != cudaSuccess) {  
    fprintf(stderr, "[LAYER %d] CUDA memcpy D2H failed: %s\\n", layer_idx, cudaGetErrorString(d2hErr));  
}  
cudaDeviceSynchronize();  
cudaFree(d_hidden);  
```  
  
### FIX 3-5: Synchronization apos cada kernel CUDA  
**Local:** Linhas ~1330, ~1350, ~1370  
**Adicionar apos cada chamada de kernel:**  
```cpp  
cudaError_t err = cudaDeviceSynchronize();  
if (err != cudaSuccess) {  
    fprintf(stderr, "[LAYER %d] CUDA kernel failed: %s\\n", layer_idx, cudaGetErrorString(err));  
}  
```  
  
## Comandos de Build  
  
```batch  
cd src\inference_pio\plugins\cuda  
nvcc -arch=sm_61 -O3 --use_fast_math -shared -o cuda_norm.dll cuda_norm.cu  
nvcc -arch=sm_61 -O3 --use_fast_math -shared -o cuda_attention.dll cuda_attention.cu  
nvcc -arch=sm_61 -O3 --use_fast_math -shared -o cuda_kernels.dll cuda_fused_kernels.cu  
```  
  
## Validacao  
  
```batch  
cd benchmarks  
python benchmark_qwen3_vl_2b_puro_interno.py 2>&1 | findstr /C:"CUDA" /C:"LAYER" /C:"TPS"  
```  
  
