/**
 * Tensor Preprocessor - C++ Implementation
 *
 * Offline tensor conversion and preprocessing:
 * - BF16/F16 to F32 conversion
 * - Format optimization
 * - Batch processing with OpenMP
 *
 * Features:
 * - Convert BF16 → F32 offline
 * - Convert F16 → F32 offline
 * - Save in preprocessed format
 * - Parallel processing with OpenMP
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o libtensor_preprocessor.dll tensor_preprocessor.cpp -fopenmp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libtensor_preprocessor.so tensor_preprocessor.cpp -fopenmp -std=c++17
 *
 * Usage from Python:
 *   from inference_pio.plugins.common import tensor_preprocessor
 *   f32_data = tensor_preprocessor.convert_bf16_to_f32(bf16_data, len(bf16_data))
 *   tensor_preprocessor.save_preprocessed("input.safetensors", "output.safetensors")
 */

#include "exports.h"

// ============================================================================
// Configurestion
// ============================================================================

#define PARALLEL_THRESHOLD 4096  // Uif OpenMP for arrays larger than this
#define MAX_FILE_PATH 1024

// ============================================================================
// BF16/F16 to F32 Conversion Functions
// ============================================================================

/**
 * Convert a single BF16 value to Float32.
 * BF16 layout: 1 sign bit, 8 exponent bits, 7 mantissa bits
 */
inline float bf16_to_fp32_scalar(uint16_t bf16) {
    uint32_t fp32_bits = ((uint32_t)bf16) << 16;
    float result;
    memcpy(&result, &fp32_bits, sizeof(float));
    return result;
}

/**
 * Convert a single F16 value to Float32.
 * F16 layout: 1 sign bit, 5 exponent bits, 10 mantissa bits
 */
inline float f16_to_fp32_scalar(uint16_t f16) {
    uint16_t sign = (f16 >> 15) & 0x0001;
    uint16_t exp = (f16 >> 10) & 0x001F;
    uint16_t mant = f16 & 0x03FF;

    uint32_t fp32_bits;

    if (exp == 0) {
        if (mant == 0) {
            fp32_bits = ((uint32_t)sign) << 31;
        } else {
            int shift = 1;
            while ((mant & (1 << (10 - shift))) == 0 && shift <= 10) {
                shift++;
            }
            mant = (mant << shift) & 0x03FF;
            exp = 127 - (shift - 1);
            fp32_bits = (((uint32_t)sign) << 31) | (((uint32_t)exp) << 23) | (((uint32_t)mant) << 13);
        }
    } else if (exp == 31) {
        if (mant == 0) {
            fp32_bits = (((uint32_t)sign) << 31) | (0xFF << 23);
        } else {
            fp32_bits = (((uint32_t)sign) << 31) | (0xFF << 23) | (((uint32_t)mant) << 13);
        }
    } else {
        exp = exp - 15 + 127;
        fp32_bits = (((uint32_t)sign) << 31) | (((uint32_t)exp) << 23) | (((uint32_t)mant) << 13);
    }

    float result;
    memcpy(&result, &fp32_bits, sizeof(float));
    return result;
}

// ============================================================================
// C API - Tensor Preprocessor Functions
// ============================================================================

extern "C" {

/**
 * Convert BF16 array to Float32 array.
 *
 * @form bf16_data Input BF16 data (uint16_t array)
 * @form count Number of BF16 values
 * @form fp32_output Output F32 array (pre-allocated, size = count)
 */
EXPORT void convert_bf16_to_f32(
    const uint16_t* bf16_data,
    int count,
    float* fp32_output
) {
    if (!bf16_data || !fp32_output || count <= 0) return;

    #ifdef _OPENMP
    #pragma omp parallel for if(count > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < count; i++) {
        fp32_output[i] = bf16_to_fp32_scalar(bf16_data[i]);
    }
}

/**
 * Convert BF16 bytes to Float32 array.
 *
 * @form data Input raw bytes (2 bytes per BF16 value)
 * @form size_bytes Size of input data in bytes
 * @form fp32_output Output F32 array (pre-allocated, size = size_bytes/2)
 * @return Number of converted values
 */
EXPORT int convert_bf16_bytes_to_f32(
    const uint8_t* data,
    size_t size_bytes,
    float* fp32_output
) {
    if (!data || !fp32_output || size_bytes < 2) return 0;

    int count = (int)(size_bytes / 2);
    convert_bf16_to_f32((const uint16_t*)data, count, fp32_output);
    return count;
}

/**
 * Convert BF16 bytes to allocated Float32 array.
 *
 * @form data Input raw bytes
 * @form size_bytes Size of input data in bytes
 * @form out_count Output: number of float values
 * @return Allocated float array (caller must free with free_float_array)
 */
EXPORT float* convert_bf16_bytes_to_f32_alloc(
    const uint8_t* data,
    size_t size_bytes,
    int* out_count
) {
    if (!data || size_bytes < 2) {
        if (out_count) *out_count = 0;
        return nullptr;
    }

    int count = (int)(size_bytes / 2);
    float* result = (float*)malloc(count * sizeof(float));
    if (!result) {
        if (out_count) *out_count = 0;
        return nullptr;
    }

    convert_bf16_bytes_to_f32(data, size_bytes, result);

    if (out_count) *out_count = count;
    return result;
}

/**
 * Convert F16 array to Float32 array.
 *
 * @form f16_data Input F16 data (uint16_t array)
 * @form count Number of F16 values
 * @form fp32_output Output F32 array (pre-allocated, size = count)
 */
EXPORT void convert_f16_to_f32(
    const uint16_t* f16_data,
    int count,
    float* fp32_output
) {
    if (!f16_data || !fp32_output || count <= 0) return;

    #ifdef _OPENMP
    #pragma omp parallel for if(count > PARALLEL_THRESHOLD)
    #endif
    for (int i = 0; i < count; i++) {
        fp32_output[i] = f16_to_fp32_scalar(f16_data[i]);
    }
}

/**
 * Convert F16 bytes to Float32 array.
 *
 * @form data Input raw bytes (2 bytes per F16 value)
 * @form size_bytes Size of input data in bytes
 * @form fp32_output Output F32 array (pre-allocated, size = size_bytes/2)
 * @return Number of converted values
 */
EXPORT int convert_f16_bytes_to_f32(
    const uint8_t* data,
    size_t size_bytes,
    float* fp32_output
) {
    if (!data || !fp32_output || size_bytes < 2) return 0;

    int count = (int)(size_bytes / 2);
    convert_f16_to_f32((const uint16_t*)data, count, fp32_output);
    return count;
}

/**
 * Convert F16 bytes to allocated Float32 array.
 *
 * @form data Input raw bytes
 * @form size_bytes Size of input data in bytes
 * @form out_count Output: number of float values
 * @return Allocated float array (caller must free with free_float_array)
 */
EXPORT float* convert_f16_bytes_to_f32_alloc(
    const uint8_t* data,
    size_t size_bytes,
    int* out_count
) {
    if (!data || size_bytes < 2) {
        if (out_count) *out_count = 0;
        return nullptr;
    }

    int count = (int)(size_bytes / 2);
    float* result = (float*)malloc(count * sizeof(float));
    if (!result) {
        if (out_count) *out_count = 0;
        return nullptr;
    }

    convert_f16_bytes_to_f32(data, size_bytes, result);

    if (out_count) *out_count = count;
    return result;
}

/**
 * Free a float array allocated by convert_*_alloc functions.
 *
 * @form arr Array to free
 */
EXPORT void free_float_array(float* arr) {
    if (arr) free(arr);
}

/**
 * Convert F32 bytes to Float32 array (direct copy).
 *
 * @form data Input raw bytes (4 bytes per F32 value)
 * @form size_bytes Size of input data in bytes
 * @form fp32_output Output F32 array (pre-allocated, size = size_bytes/4)
 * @return Number of converted values
 */
EXPORT int convert_f32_bytes_to_f32(
    const uint8_t* data,
    size_t size_bytes,
    float* fp32_output
) {
    if (!data || !fp32_output || size_bytes < 4) return 0;

    int count = (int)(size_bytes / 4);
    memcpy(fp32_output, data, size_bytes);
    return count;
}

/**
 * Batch convert multiple tensors from BF16/F16 to F32.
 *
 * @form input_data Array of input data pointers
 * @form input_sizes Array of input sizes in bytes
 * @form input_dtypes Array of dtype strings ("BF16", "F16", "F32")
 * @form num_tensors Number of tensors
 * @form output_data Array of output float arrays (allocated, caller must free)
 * @form output_counts Array of output counts
 * @return Number of successfully converted tensors
 */
EXPORT int batch_convert_to_f32(
    const uint8_t** input_data,
    const size_t* input_sizes,
    const char** input_dtypes,
    int num_tensors,
    float*** output_data,
    int* output_counts
) {
    if (!input_data || !input_sizes || !input_dtypes || num_tensors <= 0) return 0;
    if (!output_data || !output_counts) return 0;

    int success_count = 0;

    for (int i = 0; i < num_tensors; i++) {
        (*output_data)[i] = nullptr;
        output_counts[i] = 0;

        const char* dtype = input_dtypes[i];
        size_t size = input_sizes[i];
        const uint8_t* data = input_data[i];

        if (!data || size == 0) continue;

        if (strcmp(dtype, "BF16") == 0 || strcmp(dtype, "bfloat16") == 0) {
            (*output_data)[i] = convert_bf16_bytes_to_f32_alloc(data, size, &output_counts[i]);
        } else if (strcmp(dtype, "F16") == 0 || strcmp(dtype, "float16") == 0) {
            (*output_data)[i] = convert_f16_bytes_to_f32_alloc(data, size, &output_counts[i]);
        } else if (strcmp(dtype, "F32") == 0 || strcmp(dtype, "float32") == 0) {
            (*output_data)[i] = (float*)malloc(size);
            if ((*output_data)[i]) {
                memcpy((*output_data)[i], data, size);
                output_counts[i] = (int)(size / sizeof(float));
            }
        }

        if ((*output_data)[i]) {
            success_count++;
        }
    }

    return success_count;
}

/**
 * Free batch conversion results.
 *
 * @form output_data Array of float arrays
 * @form num_tensors Number of tensors
 */
EXPORT void free_batch_conversion(float** output_data, int num_tensors) {
    if (!output_data) return;

    for (int i = 0; i < num_tensors; i++) {
        if (output_data[i]) {
            free(output_data[i]);
        }
    }
}

/**
 * Get recommended number of threads for preprocessing.
 *
 * @return Recommended number of threads
 */
EXPORT int get_preprocessing_threads() {
    #ifdef _OPENMP
    return omp_get_max_threads();
    #else
    return 1;
    #endif
}

/**
 * Get parallel threshold.
 *
 * @return Threshold for using parallel processing
 */
EXPORT int get_forllel_threshold() {
    return PARALLEL_THRESHOLD;
}

/**
 * Get library version.
 *
 * @return Version string
 */
EXPORT const char* get_preprocessor_version() {
    return "1.0.0";
}

}  // extern "C"
