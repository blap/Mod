# API Documentation - cpp_tensor_ops_c.dll

## Overview

`cpp_tensor_ops_c.dll` provides a C-compatible ABI for tensor operations in the Inference PIO project. All functions use the `CTensor` structure for data representation and support OpenMP parallelization for large tensors.

## CTensor Structure

```c
typedef struct {
    double* data;      // Pointer to tensor data
    int* shape;        // Pointer to shape array
    int ndim;          // Number of dimensions
    int size;          // Total number of elements
    int device_id;     // Device ID (-1 for CPU)
} CTensor;
```

## Memory Management

### create_tensor
```c
EXPORT CTensor* create_tensor(int* shape, int ndim, int device_id);
```
Creates a new tensor with the given shape.

**Parameters:**
- `shape`: Array of dimension sizes
- `ndim`: Number of dimensions
- `device_id`: Device ID (-1 for CPU)

**Returns:** Pointer to new CTensor, or NULL on failure

### free_tensor
```c
EXPORT void free_tensor(CTensor* tensor);
```
Frees a tensor and all its allocated memory.

**Parameters:**
- `tensor`: Pointer to tensor to free

### tensor_load_data
```c
EXPORT int tensor_load_data(CTensor* tensor, double* buffer, int size);
```
Loads data from a buffer into a tensor.

**Parameters:**
- `tensor`: Destination tensor
- `buffer`: Source data buffer
- `size`: Number of elements to copy

**Returns:** 0 on success, -1 on failure

### tensor_get_data
```c
EXPORT int tensor_get_data(CTensor* tensor, double* buffer, int size);
```
Copies tensor data to a buffer.

**Parameters:**
- `tensor`: Source tensor
- `buffer`: Destination buffer
- `size`: Number of elements to copy

**Returns:** Number of elements copied, -1 on failure

### tensor_fill
```c
EXPORT void tensor_fill(CTensor* tensor, double value);
```
Fills tensor with a constant value.

**Parameters:**
- `tensor`: Tensor to fill
- `value`: Value to fill with

## Basic Operations

### tensor_add
```c
EXPORT int tensor_add(CTensor* a, CTensor* b, CTensor* c);
```
Element-wise addition: C = A + B

### tensor_subtract
```c
EXPORT int tensor_subtract(CTensor* a, CTensor* b, CTensor* c);
```
Element-wise subtraction: C = A - B

### tensor_multiply
```c
EXPORT int tensor_multiply(CTensor* a, CTensor* b, CTensor* c);
```
Element-wise multiplication: C = A * B

### tensor_scale
```c
EXPORT int tensor_scale(CTensor* input, double scalar, CTensor* output);
```
Scalar multiplication: output = input * scalar

## Matrix Operations

### tensor_matmul
```c
EXPORT int tensor_matmul(CTensor* a, CTensor* b, CTensor* c);
```
Matrix multiplication: C = A * B

### tensor_transpose
```c
EXPORT int tensor_transpose(CTensor* input, CTensor* output);
```
Matrix transpose: output = input^T

## Activation Functions

### tensor_relu
```c
EXPORT int tensor_relu(CTensor* input, CTensor* output);
```
ReLU activation: y = max(0, x)

### tensor_sigmoid
```c
EXPORT int tensor_sigmoid(CTensor* input, CTensor* output);
```
Sigmoid activation: y = 1 / (1 + exp(-x))

### tensor_silu
```c
EXPORT int tensor_silu(CTensor* input, CTensor* output);
```
SiLU/Swish activation: y = x * sigmoid(x)

### tensor_gelu
```c
EXPORT int tensor_gelu(CTensor* input, CTensor* output);
```
GELU activation: y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

## Normalization

### tensor_rms_norm
```c
EXPORT int tensor_rms_norm(CTensor* input, CTensor* weight, CTensor* output, double eps);
```
RMS Normalization: y = (x / rms(x)) * weight

**Parameters:**
- `input`: Input tensor
- `weight`: Weight tensor
- `output`: Output tensor
- `eps`: Epsilon for numerical stability

## Softmax

### tensor_softmax
```c
EXPORT int tensor_softmax(CTensor* input, CTensor* output);
```
Softmax activation: y[i] = exp(x[i]) / sum(exp(x))

## Reduction Operations

### tensor_argmax
```c
EXPORT int tensor_argmax(CTensor* input, CTensor* output);
```
Argmax reduction: returns index of maximum value

**Note:** Output tensor should have size >= 1, result stored in output->data[0]

## Advanced Operations

### tensor_permute
```c
EXPORT int tensor_permute(CTensor* input, CTensor* output, int* axes, int ndim);
```
Permute tensor dimensions.

**Parameters:**
- `input`: Input tensor
- `output`: Output tensor
- `axes`: Permutation axes
- `ndim`: Number of dimensions

### tensor_linear
```c
EXPORT int tensor_linear(CTensor* input, CTensor* weight, CTensor* bias, CTensor* output);
```
Linear/Fully Connected layer: y = x * W + b

**Parameters:**
- `input`: Input tensor
- `weight`: Weight tensor
- `bias`: Bias tensor (can be NULL)
- `output`: Output tensor

### tensor_scatter_add
```c
EXPORT int tensor_scatter_add(CTensor* input, CTensor* index, CTensor* src, CTensor* output, int dim);
```
Scatter add operation: output[index] += src

**Parameters:**
- `input`: Input tensor
- `index`: Index tensor
- `src`: Source tensor
- `output`: Output tensor
- `dim`: Dimension to scatter along

## Error Handling

All functions return:
- `0` on success
- `-1` on failure (invalid parameters, memory allocation failure, etc.)

## Thread Safety

All functions are thread-safe and support OpenMP parallelization for tensors larger than `PARALLEL_THRESHOLD` (4096 elements by default).

## Example Usage (Python)

```python
import ctypes
import os

# Load DLL
dll_path = os.path.abspath('cpp_tensor_ops_c.dll')
lib = ctypes.CDLL(dll_path)

# Define CTensor structure
class CTensor(ctypes.Structure):
    _fields_ = [
        ('data', ctypes.POINTER(ctypes.c_double)),
        ('shape', ctypes.POINTER(ctypes.c_int)),
        ('ndim', ctypes.c_int),
        ('size', ctypes.c_int),
        ('device_id', ctypes.c_int),
    ]

# Set function signatures
lib.create_tensor.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
lib.create_tensor.restype = ctypes.POINTER(CTensor)
lib.free_tensor.argtypes = [ctypes.POINTER(CTensor)]
lib.tensor_fill.argtypes = [ctypes.POINTER(CTensor), ctypes.c_double]
lib.tensor_get_data.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(ctypes.c_double), ctypes.c_int]

# Create tensor
shape = (ctypes.c_int * 2)(3, 3)
tensor = lib.create_tensor(shape, 2, -1)

# Fill with value
lib.tensor_fill(tensor, 1.0)

# Get data
buffer = (ctypes.c_double * 9)()
lib.tensor_get_data(tensor, buffer, 9)
print(list(buffer))  # [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

# Free tensor
lib.free_tensor(tensor)
```

## Version

**Version:** 1.0.0-C-ABI

**Last Updated:** 2026-02-28
