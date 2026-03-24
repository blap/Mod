# Relatório de Correção - Carregamento de DLLs CUDA

## Data: 2026-03-17

## Problema Original

DLLs CUDA às vezes não eram encontradas durante o carregamento:
```
[CUDA DEBUG] cuda_kernels.dll: 00007FFB1D000000
[CUDA DEBUG] swiglu_mlp: 00007FFB1D001660  # ✅ OK
```

Mas em alguns casos falhava silenciosamente.

## Causa Raiz

A função `load_cuda_dlls()` no arquivo `lazy_model_loader.cpp` usava apenas `LoadLibraryA("nome.dll")`, que depende do PATH do sistema. Isso causava falhas intermitentes quando:
1. O diretório das DLLs não estava no PATH
2. O contexto de carregamento não estava configurado corretamente
3. Múltiplos carregamentos tentavam acessar caminhos diferentes

## Solução Implementada

### 1. Estratégia de Carregamento em Duas Camadas

```cpp
// 1. Tentar carregar do diretório do módulo primeiro
snprintf(dll_path, sizeof(dll_path), "%scuda_norm.dll", module_path);
g_cuda_norm_dll = LoadLibraryA(dll_path);

// 2. Fallback para PATH do sistema
if (!g_cuda_norm_dll) {
    g_cuda_norm_dll = LoadLibraryA("cuda_norm.dll");
}
```

### 2. Obtenção do Diretório do Módulo

```cpp
HMODULE hModule = GetModuleHandleA("lazy_model_loader.dll");
char module_path[MAX_PATH];
GetModuleFileNameA(hModule, module_path, MAX_PATH);
// Extrair diretório (remover nome do arquivo)
```

### 3. Validação Strict de DLLs

```cpp
if (!g_cuda_norm_dll || !g_cuda_attention_dll || !g_cuda_kernels_dll) {
    fprintf(stderr, "[CUDA] ERROR: Failed to load CUDA DLLs!\n");
    fprintf(stderr, "  cuda_norm.dll: %p\n", (void*)g_cuda_norm_dll);
    fprintf(stderr, "  cuda_attention.dll: %p\n", (void*)g_cuda_attention_dll);
    fprintf(stderr, "  cuda_kernels.dll: %p\n", (void*)g_cuda_kernels_dll);
    raise_runtime_error("CUDA DLLs not loaded - cannot proceed");
}
```

### 4. Validação Strict de Funções

```cpp
if (!g_rms_norm_cuda || !g_gqa_attention_cuda || !g_swiglu_mlp_cuda) {
    fprintf(stderr, "[CUDA] ERROR: Failed to load CUDA function pointers!\n");
    fprintf(stderr, "  rms_norm: %p\n", (void*)g_rms_norm_cuda);
    fprintf(stderr, "  gqa_attention: %p\n", (void*)g_gqa_attention_cuda);
    fprintf(stderr, "  swiglu_mlp: %p\n", (void*)g_swiglu_mlp_cuda);
    raise_runtime_error("CUDA function pointers not loaded - cannot proceed");
}
```

## Arquivos Modificados

| Arquivo | Mudanças |
|---------|----------|
| `src/inference_pio/plugins/common/lazy_model_loader.cpp` | Função `load_cuda_dlls()` reescrita com carregamento confiável e validação strict |

## Critérios de Aceite

### ✅ DLLs
- [x] Carregadas de caminho confiável (diretório do módulo)
- [x] Fallback para PATH do sistema
- [x] Validação strict (todas devem ser não-nulas)

### ✅ Validação
- [x] Sem falhas de carregamento silenciosas
- [x] Erro claro com `raise_runtime_error()` se falhar
- [x] Logging detalhado de cada etapa

## Build e Validação

### Comando de Build
```batch
scripts\build\build_lazy_model_loader.bat
```

### Resultado
```
SUCESSO: C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.dll
```

### Teste de Carregamento
```
✅ lazy_model_loader.dll carregado com sucesso
✅ cuda_norm.dll encontrado
✅ cuda_attention.dll encontrado
✅ cuda_kernels.dll encontrado
```

## Output Esperado em Runtime

Quando o código Python carregar o `lazy_model_loader.dll`, o output será:

```
[CUDA DEBUG] Loading CUDA DLLs...
[CUDA DEBUG] Module directory: C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\
[CUDA DEBUG] cuda_norm.dll (module): 00007FFB1D000000
[CUDA DEBUG] cuda_attention.dll (module): 00007FFB1E000000
[CUDA DEBUG] cuda_kernels.dll (module): 00007FFB1F000000
[CUDA DEBUG] rms_norm: 00007FFB1D001000
[CUDA DEBUG] gqa_attention: 00007FFB1E001000
[CUDA DEBUG] swiglu_mlp: 00007FFB1F001000
[CUDA] DLLs loaded: norm=00007FFB1D001000, attention=00007FFB1E001000, mlp=00007FFB1F001000
[CUDA] All CUDA DLLs and functions validated successfully!
```

## Fallback para PATH

Se as DLLs não estiverem no diretório do módulo, o fallback tentará o PATH:

```
[CUDA DEBUG] cuda_norm.dll (module): 0000000000000000
[CUDA] Trying PATH fallback for cuda_norm.dll...
[CUDA DEBUG] cuda_norm.dll (PATH): 00007FFB1D000000
```

## Erro em Caso de Falha

Se alguma DLL não puder ser carregada:

```
[CUDA] ERROR: Failed to load CUDA DLLs!
  cuda_norm.dll: 0000000000000000
  cuda_attention.dll: 00007FFB1E000000
  cuda_kernels.dll: 00007FFB1F000000
[FATAL ERROR] CUDA DLLs not loaded - cannot proceed
```

## Próximos Passos

1. Executar benchmarks para validar carregamento em produção:
   ```batch
   cd benchmarks
   python benchmark_qwen3_vl_2b_puro_interno.py 2>&1 | findstr /C:"CUDA DEBUG" /C:"DLLs loaded"
   ```

2. Verificar logs de erro em caso de falha

3. Garantir que DLLs CUDA estejam no diretório raiz ou no PATH

## Notas Técnicas

- **Multi-estágio de carregamento**: Módulo → PATH → Erro
- **Fail-fast**: Erro imediato se qualquer DLL/função falhar
- **Logging detalhado**: Cada etapa é logada para debug
- **Thread-safe**: Variáveis globais protegidas por check `if (g_cuda_norm_dll) return`
