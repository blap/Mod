"""
Script para adicionar includes no lazy_model_loader.cpp
"""
import re

def add_includes():
    # Ler arquivo original
    with open(r'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Adicionar includes após #include "tensor.h"
    old_include = '#include "tensor.h"  // Usar fun'
    new_includes = '''#include "tensor.h"  // Usar fun
#include "buffer_pool.h"  // #1 Buffer pool
#include "loop_fusion.h"  // #4 Loop fusion'''
    
    content = content.replace(old_include, new_includes)
    
    # Escrever arquivo modificado
    with open(r'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp', 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("Includes adicionados com sucesso!")

if __name__ == '__main__':
    add_includes()
