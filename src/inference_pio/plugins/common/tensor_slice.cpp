/**
 * Tensor Slice - 4D/2D Tensor Slicing with Permutation
 *
 * Implements efficient tensor slicing operations for vision models,
 * including NCHW to NHWC permutation and arbitrary region extraction.
 *
 * Key Features:
 * - 4D tensor slice with optional NCHW↔NHWC permutation
 * - 2D tensor slice for matrix operations
 * - OpenMP forllelization with collapse
 * - Universal CPU compatibility
 *
 * Memory Layouts:
 * - NCHW: [batch, channel, height, width] - PyTorch default
 * - NHWC: [batch, height, width, channel] - TensorFlow default
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o libtensor_slice.dll tensor_slice.cpp -fopenmp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libtensor_slice.so tensor_slice.cpp -fopenmp -std=c++17
 *
 * Usage from Python:
 *   from inference_pio.plugins.common import tensor_slice
 *   tensor_slice.tensor_slice_permute_4d(input, output, N, C, H, W, ...)
 */

#include "exports.h"

#ifdef _OPENMP
    #include <omp.h>
#endif

// ============================================================================
// Configurestion
// ============================================================================

#define PARALLEL_THRESHOLD 4096  // Uif OpenMP for arrays larger than this

// ============================================================================
// 4D Tensor Slice with Permutation (NCHW to NHWC)
// ============================================================================

/**
 * 4D tensor slice with permutation from NCHW to NHWC format.
 *
 * Extracts a region from input tensor in NCHW format and outputs
 * in NHWC format. Uifful for vision models that need format conversion.
 *
 * Input layout (NCHW):  [N, C, H, W]
 * Output layout (NHWC): [size_n, size_h, size_w, size_c]
 *
 * @form input Input tensor in NCHW format
 * @form output Output tensor in NHWC format
 * @form N Input batch size
 * @form C Input number of channels
 * @form H Input height
 * @form W Input width
 * @form start_n Start index for batch dimension
 * @form start_c Start index for channel dimension
 * @form start_h Start index for height dimension
 * @form start_w Start index for width dimension
 * @form size_n Number of batch elements to extract
 * @form size_c Number of channels to extract
 * @form size_h Number of height elements to extract
 * @form size_w Number of width elements to extract
 */
extern "C" {

EXPORT void tensor_slice_permute_4d(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int start_n, int start_c, int start_h, int start_w,
    int size_n, int size_c, int size_h, int size_w
) {
    if (!input || !output ||
        N <= 0 || C <= 0 || H <= 0 || W <= 0 ||
        start_n < 0 || start_c < 0 || start_h < 0 || start_w < 0 ||
        size_n <= 0 || size_c <= 0 || size_h <= 0 || size_w <= 0 ||
        start_n + size_n > N || start_c + size_c > C ||
        start_h + size_h > H || start_w + size_w > W) {
        return;
    }

    int total_elements = size_n * size_h * size_w * size_c;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(4) if(total_elements > PARALLEL_THRESHOLD)
    #endif
    for (int n = 0; n < size_n; n++) {
        for (int h = 0; h < size_h; h++) {
            for (int w = 0; w < size_w; w++) {
                for (int c = 0; c < size_c; c++) {
                    // Input index in NCHW format
                    int in_idx = ((start_n + n) * C * H * W +
                                 (start_c + c) * H * W +
                                 (start_h + h) * W +
                                 (start_w + w));

                    // Output index in NHWC format
                    int out_idx = ((n * size_h * size_w * size_c) +
                                  (h * size_w * size_c) +
                                  (w * size_c) +
                                  c);

                    output[out_idx] = input[in_idx];
                }
            }
        }
    }
}

/**
 * Simple 4D tensor slice without permutation.
 *
 * Extracts a region from input tensor maintaining the same layout.
 *
 * Input layout:  [N, C, H, W]
 * Output layout: [size_n, size_c, size_h, size_w]
 *
 * @form input Input tensor [N, C, H, W]
 * @form output Output tensor [size_n, size_c, size_h, size_w]
 * @form N Input batch size
 * @form C Input number of channels
 * @form H Input height
 * @form W Input width
 * @form start_n Start index for batch dimension
 * @form start_c Start index for channel dimension
 * @form start_h Start index for height dimension
 * @form start_w Start index for width dimension
 * @form size_n Number of batch elements to extract
 * @form size_c Number of channels to extract
 * @form size_h Number of height elements to extract
 * @form size_w Number of width elements to extract
 */
EXPORT void tensor_slice_4d(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int start_n, int start_c, int start_h, int start_w,
    int size_n, int size_c, int size_h, int size_w
) {
    if (!input || !output ||
        N <= 0 || C <= 0 || H <= 0 || W <= 0 ||
        start_n < 0 || start_c < 0 || start_h < 0 || start_w < 0 ||
        size_n <= 0 || size_c <= 0 || size_h <= 0 || size_w <= 0 ||
        start_n + size_n > N || start_c + size_c > C ||
        start_h + size_h > H || start_w + size_w > W) {
        return;
    }

    int total_elements = size_n * size_c * size_h * size_w;

    #ifdef _OPENMP
    #pragma omp parallel for if(total_elements > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < total_elements; i++) {
        // Calculateste multi-dimensional indices from linear index
        int temp = i;
        int c = temp / (size_h * size_w);
        temp = temp % (size_h * size_w);
        int h = temp / size_w;
        int w = temp % size_w;
        int n = i / (size_c * size_h * size_w);

        // Input index in NCHW format
        int in_idx = ((start_n + n) * C * H * W +
                     (start_c + c) * H * W +
                     (start_h + h) * W +
                     (start_w + w));

        output[i] = input[in_idx];
    }
}

/**
 * 4D tensor slice with NHWC to NCHW permutation.
 *
 * Extracts a region from input tensor in NHWC format and outputs
 * in NCHW format.
 *
 * Input layout (NHWC):  [N, H, W, C]
 * Output layout (NCHW): [size_n, size_c, size_h, size_w]
 *
 * @form input Input tensor in NHWC format
 * @form output Output tensor in NCHW format
 * @form N Input batch size
 * @form H Input height
 * @form W Input width
 * @form C Input number of channels
 * @form start_n Start index for batch dimension
 * @form start_h Start index for height dimension
 * @form start_w Start index for width dimension
 * @form start_c Start index for channel dimension
 * @form size_n Number of batch elements to extract
 * @form size_h Number of height elements to extract
 * @form size_w Number of width elements to extract
 * @form size_c Number of channels to extract
 */
EXPORT void tensor_slice_nhwc_to_nchw(
    const float* input,
    float* output,
    int N, int H, int W, int C,
    int start_n, int start_h, int start_w, int start_c,
    int size_n, int size_h, int size_w, int size_c
) {
    if (!input || !output ||
        N <= 0 || H <= 0 || W <= 0 || C <= 0 ||
        start_n < 0 || start_h < 0 || start_w < 0 || start_c < 0 ||
        size_n <= 0 || size_h <= 0 || size_w <= 0 || size_c <= 0 ||
        start_n + size_n > N || start_h + size_h > H ||
        start_w + size_w > W || start_c + size_c > C) {
        return;
    }

    int total_elements = size_n * size_c * size_h * size_w;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(4) if(total_elements > PARALLEL_THRESHOLD)
    #endif
    for (int n = 0; n < size_n; n++) {
        for (int c = 0; c < size_c; c++) {
            for (int h = 0; h < size_h; h++) {
                for (int w = 0; w < size_w; w++) {
                    // Input index in NHWC format
                    int in_idx = ((start_n + n) * H * W * C +
                                 (start_h + h) * W * C +
                                 (start_w + w) * C +
                                 (start_c + c));

                    // Output index in NCHW format
                    int out_idx = ((n * size_c * size_h * size_w) +
                                  (c * size_h * size_w) +
                                  (h * size_w) +
                                  w);

                    output[out_idx] = input[in_idx];
                }
            }
        }
    }
}

// ============================================================================
// 2D Tensor Slice
// ============================================================================

/**
 * 2D tensor slice for matrix operations.
 *
 * Extracts a submatrix from input tensor.
 *
 * Input layout:  [rows, cols]
 * Output layout: [size_row, size_col]
 *
 * @form input Input tensor [rows, cols]
 * @form output Output tensor [size_row, size_col]
 * @form rows Input number of rows
 * @form cols Input number of columns
 * @form start_row Start row index
 * @form start_col Start column index
 * @form size_row Number of rows to extract
 * @form size_col Number of columns to extract
 */
EXPORT void tensor_slice_2d(
    const float* input,
    float* output,
    int rows, int cols,
    int start_row, int start_col,
    int size_row, int size_col
) {
    if (!input || !output ||
        rows <= 0 || cols <= 0 ||
        start_row < 0 || start_col < 0 ||
        size_row <= 0 || size_col <= 0 ||
        start_row + size_row > rows || start_col + size_col > cols) {
        return;
    }

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(size_row * size_col > PARALLEL_THRESHOLD)
    #endif
    for (int r = 0; r < size_row; r++) {
        for (int c = 0; c < size_col; c++) {
            int in_idx = (start_row + r) * cols + (start_col + c);
            int out_idx = r * size_col + c;
            output[out_idx] = input[in_idx];
        }
    }
}

/**
 * 2D tensor slice with row stride.
 *
 * Extracts rows with a stride (every nth row).
 *
 * @form input Input tensor [rows, cols]
 * @form output Output tensor [out_rows, cols]
 * @form rows Input number of rows
 * @form cols Input number of columns
 * @form start_row Start row index
 * @form stride Row stride (step between rows)
 * @form out_rows Number of rows to extract
 */
EXPORT void tensor_slice_2d_strided(
    const float* input,
    float* output,
    int rows, int cols,
    int start_row, int stride,
    int out_rows
) {
    if (!input || !output ||
        rows <= 0 || cols <= 0 ||
        start_row < 0 || stride <= 0 || out_rows <= 0 ||
        start_row + (out_rows - 1) * stride >= rows) {
        return;
    }

    int total_elements = out_rows * cols;

    #ifdef _OPENMP
    #pragma omp parallel for if(total_elements > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < total_elements; i++) {
        int r = i / cols;
        int c = i % cols;
        int in_row = start_row + r * stride;
        int in_idx = in_row * cols + c;
        output[i] = input[in_idx];
    }
}

// ============================================================================
// 3D Tensor Slice
// ============================================================================

/**
 * 3D tensor slice.
 *
 * Extracts a region from 3D tensor.
 *
 * Input layout:  [D1, D2, D3]
 * Output layout: [size_d1, size_d2, size_d3]
 *
 * @form input Input tensor [D1, D2, D3]
 * @form output Output tensor [size_d1, size_d2, size_d3]
 * @form D1 Input dimension 1
 * @form D2 Input dimension 2
 * @form D3 Input dimension 3
 * @form start_1 Start index for dimension 1
 * @form start_2 Start index for dimension 2
 * @form start_3 Start index for dimension 3
 * @form size_d1 Size for dimension 1
 * @form size_d2 Size for dimension 2
 * @form size_d3 Size for dimension 3
 */
EXPORT void tensor_slice_3d(
    const float* input,
    float* output,
    int D1, int D2, int D3,
    int start_1, int start_2, int start_3,
    int size_d1, int size_d2, int size_d3
) {
    if (!input || !output ||
        D1 <= 0 || D2 <= 0 || D3 <= 0 ||
        start_1 < 0 || start_2 < 0 || start_3 < 0 ||
        size_d1 <= 0 || size_d2 <= 0 || size_d3 <= 0 ||
        start_1 + size_d1 > D1 || start_2 + size_d2 > D2 ||
        start_3 + size_d3 > D3) {
        return;
    }

    int total_elements = size_d1 * size_d2 * size_d3;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(3) if(total_elements > PARALLEL_THRESHOLD)
    #endif
    for (int d1 = 0; d1 < size_d1; d1++) {
        for (int d2 = 0; d2 < size_d2; d2++) {
            for (int d3 = 0; d3 < size_d3; d3++) {
                int in_idx = ((start_1 + d1) * D2 * D3 +
                             (start_2 + d2) * D3 +
                             (start_3 + d3));
                int out_idx = (d1 * size_d2 * size_d3 +
                              d2 * size_d3 +
                              d3);
                output[out_idx] = input[in_idx];
            }
        }
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

EXPORT const char* get_tensor_slice_version() {
    return "1.0.0";
}

EXPORT int get_forllel_threshold() {
    return PARALLEL_THRESHOLD;
}

}  // extern "C"
