# Windows Compile Script for CUDA
# Supports multiple GPU architectures

echo "Compiling CUDA library for multiple architectures..."

# Default: Compile for compute_75 with PTX (for forward compatibility on newer GPUs)
# Note: CUDA 13.1+ dropped support for sm_61 and older. Use CUDA 12.x for GTX 10xx series.

# For CUDA 13.1+ (supports sm_75 and newer):
nvcc -shared -o libtensor_ops_cuda.dll tensor_ops_cuda.cu -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -O3

# For CUDA 12.x or earlier (supports sm_61):
# Uncomment the following line and comment the above line if you have a GTX 10xx series GPU
# nvcc -shared -o libtensor_ops_cuda.dll tensor_ops_cuda.cu -gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 -O3

# SM61 Specific (for CUDA 12.x or earlier)
# nvcc -shared -o libtensor_ops_cuda_sm61.dll tensor_ops_cuda.cu -gencode arch=compute_61,code=sm_61 -O3

echo "Compilation complete!"
echo ""
echo "Supported architectures:"
echo "  - CUDA 13.1+: sm_75, sm_80, sm_86, sm_87, sm_88, sm_89, sm_90, sm_100, sm_110, sm_103, sm_120, sm_121"
echo "  - CUDA 12.x and earlier: sm_61, sm_62, sm_70, sm_75, sm_80, sm_86, etc."
echo ""
echo "If you get 'no kernel image is available for execution on the device' error:"
echo "  1. Check your GPU compute capability with: nvidia-smi --query-gpu=compute_cap --format=csv"
echo "  2. For GTX 10xx series (sm_61), use CUDA 12.x or earlier"
echo "  3. Or modify this script to compile for your specific architecture"
