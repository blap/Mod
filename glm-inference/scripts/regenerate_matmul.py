# This script regenerates matmul.c with AVX2+OpenMP optimizations  
  
import os  
  
target = os.path.join('plugins', 'glm-ocr', 'src', 'math', 'matmul.c')  
print(f'Will write to {target}')  
