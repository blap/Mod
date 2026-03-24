# Common Plugins - Inference PIO

Este diretório contém plugins comuns e bibliotecas C++ otimizadas para inferência.

## DLL Validation

All required DLLs are validated on startup by `DLLValidator`.

### Required DLLs

1. **libswiglu_tensor_direct.dll** - SwiGLU MLP operations
2. **attention_tensor_direct.dll** - Attention operations
3. **libkv_cache_manager.dll** - KV Cache management
4. **libtoken_cache.dll** - Token caching
5. **libspeculative_decode.dll** - Speculative decoding
6. **memory_guardian.dll** - Memory protection

### Validation Process

The `DLLValidator` class performs three levels of validation:

1. **File Existence**: Checks if the DLL file exists in the expected directory
2. **Load Test**: Attempts to load the DLL using `ctypes.CDLL`
3. **Function Export Check**: Verifies that required exported functions are present

If any DLL fails validation, a clear error message is displayed with instructions on how to resolve the issue.

### Usage

#### In Code

```python
from inference_pio.plugins.common.dll_validator import DLLValidator

# Validate on startup (raises error if any DLL is missing)
DLLValidator()

# Or check without raising error
validator = DLLValidator(raise_on_error=False)
if not validator.is_valid:
    print(validator.get_report())
```

#### Command Line

To check DLLs:

```bash
python scripts/check_dlls.py
```

**Expected output (success):**

```
============================================================
DLL Validator
============================================================
Checking required DLLs in: src/inference_pio/plugins/common/

[OK] libswiglu_tensor_direct.dll
[OK] attention_tensor_direct.dll
[OK] libkv_cache_manager.dll
[OK] libtoken_cache.dll
[OK] libspeculative_decode.dll
[OK] memory_guardian.dll

All 6/6 DLLs found and loaded successfully!
```

**Expected output (error):**

```
============================================================
DLL Validator
============================================================
Checking required DLLs in: src/inference_pio/plugins/common/

[OK] libswiglu_tensor_direct.dll
[FAIL] attention_tensor_direct.dll - File not found
[OK] libkv_cache_manager.dll
[FAIL] libtoken_cache.dll - Failed to load: The specified module could not be found
[OK] libspeculative_decode.dll
[OK] memory_guardian.dll

ERROR: 2 DLL(s) failed validation

Missing files:
  - attention_tensor_direct.dll

Failed to load:
  - libtoken_cache.dll (The specified module could not be found)

How to resolve:
  1. Build missing DLLs: python scripts/build_dlls.py
  2. Ensure all DLLs are in: src/inference_pio/plugins/common/
  3. Check that C++ build completed successfully
```

### Building DLLs

To build all required DLLs:

```bash
python scripts/build_dlls.py
```

Or use the build script for your platform:

- **Windows**: `scripts/build_windows.ps1`
- **Linux/Mac**: `scripts/build_cpp.sh`

### Troubleshooting

#### DLL Not Found

**Error**: `File not found`

**Solution**:
1. Ensure the C++ build completed successfully
2. Check that DLLs are in the correct directory: `src/inference_pio/plugins/common/`
3. Run the build script: `python scripts/build_dlls.py`

#### DLL Failed to Load

**Error**: `Failed to load: The specified module could not be found`

**Solution**:
1. Install Visual C++ Redistributable (Windows)
2. Check for missing dependencies using [Dependencies](https://github.com/lucasg/Dependencies)
3. Ensure all dependent DLLs are in the same directory or in PATH

#### Missing Functions

**Error**: `Missing functions: function_name`

**Solution**:
1. Verify the C++ source code exports the required functions
2. Check the `exports.h` file for correct export declarations
3. Rebuild the DLL with the correct export symbols

### DLLValidator API

```python
class DLLValidator:
    """Validador rigoroso de DLLs obrigatórias."""
    
    def __init__(self, dll_dir=None, raise_on_error=True):
        """
        Validar todas DLLs no startup.
        
        Args:
            dll_dir: Diretório das DLLs (default: plugins/common)
            raise_on_error: Se True, levanta erro se alguma DLL falhar
        
        Raises:
            RuntimeError: Se alguma DLL faltar ou não carregar
        """
    
    @property
    def is_valid(self) -> bool:
        """Verificar se todas DLLs passaram na validação."""
    
    def get_report(self) -> str:
        """Gerar relatório detalhado da validação."""
    
    def get_loaded_dll(self, dll_name: str):
        """Obter handle de uma DLL carregada."""
    
    def get_dll_path(self, dll_name: str) -> str:
        """Obter caminho de uma DLL."""
```

## Available Modules

### C++ Backend Wrappers

- `cpp_backend.py` - Unified interface to all C++ operations
- `cpp_tensor_ops_wrapper.py` - Tensor operations
- `cpp_fused_wrapper.py` - Fused operations
- `cpp_optimizations_wrapper.py` - Performance optimizations

### Memory Management

- `memory_guardian_wrapper.py` - Memory protection and monitoring
- `memory_manager_wrapper.py` - Memory allocation and pooling
- `buffer_pool.cpp` - Buffer pooling

### Cache Management

- `kv_cache_manager_wrapper.py` - KV cache management
- `token_cache_wrapper.py` - Token caching with rolling hash
- `kv_cache_prefix_wrapper.py` - Prefix caching

### Optimization Modules

- `swiglu_mlp_wrapper.py` - SwiGLU MLP operations
- `attention_tensor_direct.dll` - Direct attention operations
- `speculative_decode_wrapper.py` - Speculative decoding
- `flash_attention_custom.py` - Flash attention implementation

### Utilities

- `bf16_converter.cpp` - BFloat16 conversion
- `byte_conversion.cpp` - Byte conversion utilities
- `config_loader.cpp` - Configuration loading
- `hardware_config_wrapper.py` - Hardware detection

## Development

### Building from Source

```bash
# Build all DLLs
python scripts/build_dlls.py

# Check DLLs after build
python scripts/check_dlls.py
```

### Adding New DLLs

1. Add DLL name to `DLLValidator.REQUIRED_DLLS`
2. Add required functions to `DLLValidator.REQUIRED_FUNCTIONS`
3. Update this README with DLL purpose
4. Ensure build script includes new DLL

### Testing

```bash
# Run DLL validation tests
pytest tests/plugins/common/test_dll_validator.py
```

## License

Apache License 2.0
