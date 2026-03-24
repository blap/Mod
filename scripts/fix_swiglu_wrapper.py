#!/usr/bin/env python
"""
Correcao completa do swiglu_mlp_wrapper.py
"""

with open('src/inference_pio/plugins/common/swiglu_mlp_wrapper.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Encontrar e substituir toda a funcao _setup_function_signatures
old_func_start = 'def _setup_function_signatures(lib):'
old_func_end = 'def qwen3_swiglu_mlp_forward('

# Extrair parte antes e depois
idx_start = content.find(old_func_start)
idx_end = content.find(old_func_end)

if idx_start == -1 or idx_end == -1:
    print(f"Erro: nao encontrou as funcoes (start={idx_start}, end={idx_end})")
else:
    before = content[:idx_start]
    after = content[idx_end:]
    
    new_func = '''def _setup_function_signatures(lib):
    """Setup ctypes function signatures with typo handling."""
    if lib is None:
        return

    # qwen3_swiglu_mlp_forward
    if hasattr(lib, 'qwen3_swiglu_mlp_forward'):
        lib.qwen3_swiglu_mlp_forward.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.qwen3_swiglu_mlp_forward.restype = None

    # fused_swiglu_mlp_with_layernorm (handle typo: fuifd)
    fused_func = getattr(lib, 'fused_swiglu_mlp_with_layernorm', None)
    if fused_func is None:
        fused_func = getattr(lib, 'fuifd_swiglu_mlp_with_layernorm', None)  # Typo variant
    if fused_func:
        fused_func.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        fused_func.restype = None

    # batched_swiglu_mlp
    if hasattr(lib, 'batched_swiglu_mlp'):
        lib.batched_swiglu_mlp.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.batched_swiglu_mlp.restype = None

    # get_swiglu_mlp_version
    if hasattr(lib, 'get_swiglu_mlp_version'):
        lib.get_swiglu_mlp_version.argtypes = []
        lib.get_swiglu_mlp_version.restype = ctypes.c_char_p


'''
    
    new_content = before + new_func + after
    
    with open('src/inference_pio/plugins/common/swiglu_mlp_wrapper.py', 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print('swiglu_mlp_wrapper.py corrigido com sucesso!')
