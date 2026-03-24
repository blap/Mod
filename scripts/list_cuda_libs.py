#!/usr/bin/env python3
import os
cuda_lib_dir = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\lib\x64'
libs = [f for f in os.listdir(cuda_lib_dir) if f.endswith('.lib')]
print(f"Total: {len(libs)} bibliotecas")
for lib in sorted(libs):
    print(f"  {lib}")
