@echo off
REM Test script for CUDA library loading priority
echo ============================================================================
echo Testing CUDA Library Loading Priority
echo ============================================================================
echo.

python -c "
import sys
import os

# Add project to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

print('[TEST 1] Testing backend.py CUDA library detection...')
print('-' * 60)

try:
    from inference_pio.core.engine.backend import _get_cuda_library_name, HAS_CUDA
    
    print(f'HAS_CUDA: {HAS_CUDA}')
    
    if HAS_CUDA:
        lib_name = _get_cuda_library_name()
        print(f'Selected library: {lib_name}')
        
        # Check if file exists
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'src', 'inference_pio'))
        lib_path = os.path.join(base_dir, 'plugins', 'cuda', 'native_src', lib_name)
        
        if os.path.exists(lib_path):
            print(f'✓ Library found: {lib_path}')
            print(f'  Size: {os.path.getsize(lib_path) / 1024:.1f} KB')
        else:
            print(f'✗ Library NOT found: {lib_path}')
            
            # Check fallback
            fallback_path = os.path.join(base_dir, 'plugins', 'cuda', 'native_src', 'libtensor_ops.dll')
            if os.path.exists(fallback_path):
                print(f'✓ Fallback available: libtensor_ops.dll')
    else:
        print('CUDA not available - using CPU fallback')
        
except Exception as e:
    print(f'ERROR: {e}')
    import traceback
    traceback.print_exc()

print()
print('[TEST 2] Testing lib_loader.py...')
print('-' * 60)

try:
    from inference_pio.common.utils.lib_loader import load_backend_lib, get_cuda_library_priority
    
    # Test with sm61 target
    print('Attempting to load: cuda + sm61')
    lib = load_backend_lib('cuda', 'sm61')
    
    if lib:
        print(f'✓ Successfully loaded: {lib._name}')
        
        # Test if create_tensor exists
        if hasattr(lib, 'create_tensor'):
            print('  - create_tensor: OK')
        if hasattr(lib, 'free_tensor'):
            print('  - free_tensor: OK')
        if hasattr(lib, 'tensor_matmul'):
            print('  - tensor_matmul: OK')
    else:
        print('✗ Failed to load library')
        
except Exception as e:
    print(f'ERROR: {e}')
    import traceback
    traceback.print_exc()

print()
print('[TEST 3] Testing layer_allocator.py...')
print('-' * 60)

try:
    from inference_pio.core.parallelism.layer_allocator import LayerAllocationManager
    
    manager = LayerAllocationManager()
    print(f'LayerAllocationManager initialized')
    print(f'CUDA available: {manager.cuda_available}')
    
    if manager.cuda_available and hasattr(manager, '_cuda_lib'):
        print(f'CUDA library: {manager._cuda_lib}')
        
except Exception as e:
    print(f'ERROR: {e}')
    import traceback
    traceback.print_exc()

print()
print('=' * 60)
print('Test completed!')
print('=' * 60)
"

pause
