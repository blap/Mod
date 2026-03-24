#!/usr/bin/env python3  
"""Corrigir forward_embedding para aceitar CTensor direto."""  
  
import sys  
file_path = r'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\models\qwen3_vl_2b\model_lazy.py'  
  
with open(file_path, 'r', encoding='utf-8') as f:  
    lines = f.readlines()  
  
# Encontrar e substituir a funcao forward_embedding  
new_lines = []  
i = 0  
