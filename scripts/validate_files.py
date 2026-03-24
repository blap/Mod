"""Validatestion script for numpy/Tensor removal."""
import re
import sys

def validateste_file(filepath):
    """Validateste a file for numpy/Tensor usage."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Buscar imports numpy (deve ser zero)
    numpy_imports = re.findall(r'^import numpy', content, re.MULTILINE)
    tensor_imports = re.findall(r'from.*backend import Tensor', content)

    print(f'{filepath}:')
    print(f'  numpy imports: {len(numpy_imports)}')
    print(f'  Tensor imports: {len(tensor_imports)}')

    # Tensor da backend e permitido (e interno)
    if numpy_imports:
        print('  FAIL!')
        return False
    else:
        print('  PASS!')
        return True

if __name__ == '__main__':
    files = sys.argv[1:] if len(sys.argv) > 1 else [
        'src/inference_pio/models/qwen3_vl_2b/fused_model.py',
        'src/inference_pio/models/qwen3_vl_2b/advanced_draft_model.py',
        'src/inference_pio/models/qwen3_vl_2b/early_exit.py',
        'src/inference_pio/models/qwen3_vl_2b/pipeline_parallel.py',
    ]
    
    all_pass = True
    for f in files:
        if not validateste_file(f):
            all_pass = False
    
    print()
    if all_pass:
        print('ALL FILES PASSED!')
        sys.exit(0)
    else:
        print('SOME FILES FAILED!')
        sys.exit(1)
