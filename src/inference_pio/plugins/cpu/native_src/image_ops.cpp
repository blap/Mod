/**
 * =============================================================================
 * IMAGE OPERATIONS - C++ IMPLEMENTATION
 * =============================================================================
 *
 * Modern C++ implementation of image processing operations.
 * Includes bilinear resize and other image transformations.
 */

#ifndef IMAGE_OPS_CPP_H
#define IMAGE_OPS_CPP_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>

#ifdef _WIN32
    #define EXPORT_CPP __declspec(dllexport)
#else
    #define EXPORT_CPP __attribute__((visibility("default")))
#endif

namespace inference_pio {

// ============================================================================
// Image Resize Operations
// ============================================================================

/**
 * Bilinear interpolation for image resize.
 * 
 * Input: [C, H, W]
 * Output: [C, TargetH, TargetW]
 * 
 * @param input Input image data
 * @param channels Number of channels
 * @param h Input height
 * @param w Input width
 * @param output Output image data
 * @param target_h Target height
 * @param target_w Target width
 */
EXPORT_CPP void image_resize_bilinear(
    const float* input, int channels, int h, int w,
    float* output, int target_h, int target_w) {
    
    if (!input || !output || channels <= 0 || h <= 0 || w <= 0 || 
        target_h <= 0 || target_w <= 0) {
        throw std::invalid_argument("Invalid image dimensions");
    }

    float x_ratio = static_cast<float>(w - 1) / target_w;
    float y_ratio = static_cast<float>(h - 1) / target_h;

    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < target_h; ++i) {
            for (int j = 0; j < target_w; ++j) {
                int x_l = static_cast<int>(x_ratio * j);
                int y_l = static_cast<int>(y_ratio * i);
                int x_h = (x_l + 1 < w) ? x_l + 1 : x_l;
                int y_h = (y_l + 1 < h) ? y_l + 1 : y_l;

                float x_weight = (x_ratio * j) - x_l;
                float y_weight = (y_ratio * i) - y_l;

                float a = input[(c * h + y_l) * w + x_l];
                float b = input[(c * h + y_l) * w + x_h];
                float cx = input[(c * h + y_h) * w + x_l];
                float d = input[(c * h + y_h) * w + x_h];

                // Bilinear interpolation
                float val = a * (1 - x_weight) * (1 - y_weight) +
                            b * x_weight * (1 - y_weight) +
                            cx * (1 - x_weight) * y_weight +
                            d * x_weight * y_weight;

                output[(c * target_h + i) * target_w + j] = val;
            }
        }
    }
}

/**
 * Bilinear resize with OpenMP parallelization.
 */
EXPORT_CPP void image_resize_bilinear_parallel(
    const float* input, int channels, int h, int w,
    float* output, int target_h, int target_w) {
    
    if (!input || !output || channels <= 0 || h <= 0 || w <= 0 || 
        target_h <= 0 || target_w <= 0) {
        throw std::invalid_argument("Invalid image dimensions");
    }

    float x_ratio = static_cast<float>(w - 1) / target_w;
    float y_ratio = static_cast<float>(h - 1) / target_h;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < target_h; ++i) {
            for (int j = 0; j < target_w; ++j) {
                int x_l = static_cast<int>(x_ratio * j);
                int y_l = static_cast<int>(y_ratio * i);
                int x_h = (x_l + 1 < w) ? x_l + 1 : x_l;
                int y_h = (y_l + 1 < h) ? y_l + 1 : y_l;

                float x_weight = (x_ratio * j) - x_l;
                float y_weight = (y_ratio * i) - y_l;

                float a = input[(c * h + y_l) * w + x_l];
                float b = input[(c * h + y_l) * w + x_h];
                float cx = input[(c * h + y_h) * w + x_l];
                float d = input[(c * h + y_h) * w + x_h];

                float val = a * (1 - x_weight) * (1 - y_weight) +
                            b * x_weight * (1 - y_weight) +
                            cx * (1 - x_weight) * y_weight +
                            d * x_weight * y_weight;

                output[(c * target_h + i) * target_w + j] = val;
            }
        }
    }
}

/**
 * Nearest neighbor resize (faster but lower quality).
 */
EXPORT_CPP void image_resize_nearest(
    const float* input, int channels, int h, int w,
    float* output, int target_h, int target_w) {
    
    if (!input || !output || channels <= 0 || h <= 0 || w <= 0 || 
        target_h <= 0 || target_w <= 0) {
        throw std::invalid_argument("Invalid image dimensions");
    }

    float x_ratio = static_cast<float>(w) / target_w;
    float y_ratio = static_cast<float>(h) / target_h;

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < target_h; ++i) {
            for (int j = 0; j < target_w; ++j) {
                int x = static_cast<int>(x_ratio * j);
                int y = static_cast<int>(y_ratio * i);
                
                // Clamp to valid range
                x = std::min(x, w - 1);
                y = std::min(y, h - 1);

                output[(c * target_h + i) * target_w + j] = 
                    input[(c * h + y) * w + x];
            }
        }
    }
}

/**
 * Normalize image to [0, 1] range.
 */
EXPORT_CPP void image_normalize(
    float* data, int channels, int h, int w,
    float mean, float std) {
    
    if (!data || channels <= 0 || h <= 0 || w <= 0 || std <= 0) {
        throw std::invalid_argument("Invalid image parameters");
    }

    int size = channels * h * w;
    float inv_std = 1.0f / std;

    #ifdef _OPENMP
    #pragma omp parallel for if(size > 65536)
    #endif
    for (int i = 0; i < size; ++i) {
        data[i] = (data[i] - mean) * inv_std;
    }
}

/**
 * Permute image from HWC to CHW format.
 */
EXPORT_CPP void image_hwc_to_chw(
    const float* input, float* output, int h, int w, int c) {
    
    if (!input || !output || h <= 0 || w <= 0 || c <= 0) {
        throw std::invalid_argument("Invalid image dimensions");
    }

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            for (int k = 0; k < c; ++k) {
                output[(k * h + i) * w + j] = input[(i * w + j) * c + k];
            }
        }
    }
}

/**
 * Permute image from CHW to HWC format.
 */
EXPORT_CPP void image_chw_to_hwc(
    const float* input, float* output, int h, int w, int c) {
    
    if (!input || !output || h <= 0 || w <= 0 || c <= 0) {
        throw std::invalid_argument("Invalid image dimensions");
    }

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            for (int k = 0; k < c; ++k) {
                output[(i * w + j) * c + k] = input[(k * h + i) * w + j];
            }
        }
    }
}

/**
 * Flip image horizontally.
 */
EXPORT_CPP void image_flip_horizontal(
    const float* input, float* output, int channels, int h, int w) {
    
    if (!input || !output || channels <= 0 || h <= 0 || w <= 0) {
        throw std::invalid_argument("Invalid image dimensions");
    }

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < w; ++j) {
                output[(c * h + i) * w + (w - 1 - j)] = 
                    input[(c * h + i) * w + j];
            }
        }
    }
}

/**
 * Flip image vertically.
 */
EXPORT_CPP void image_flip_vertical(
    const float* input, float* output, int channels, int h, int w) {
    
    if (!input || !output || channels <= 0 || h <= 0 || w <= 0) {
        throw std::invalid_argument("Invalid image dimensions");
    }

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < w; ++j) {
                output[(c * h + (h - 1 - i)) * w + j] = 
                    input[(c * h + i) * w + j];
            }
        }
    }
}

/**
 * Crop image to specified region.
 */
EXPORT_CPP void image_crop(
    const float* input, float* output,
    int channels, int h, int w,
    int crop_h, int crop_w,
    int offset_x, int offset_y) {
    
    if (!input || !output || channels <= 0 || h <= 0 || w <= 0 ||
        crop_h <= 0 || crop_w <= 0 ||
        offset_x < 0 || offset_y < 0 ||
        offset_x + crop_w > w || offset_y + crop_h > h) {
        throw std::invalid_argument("Invalid crop parameters");
    }

    #ifdef _OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < crop_h; ++i) {
            for (int j = 0; j < crop_w; ++j) {
                output[(c * crop_h + i) * crop_w + j] = 
                    input[(c * h + (offset_y + i)) * w + (offset_x + j)];
            }
        }
    }
}

/**
 * Pad image with constant value.
 */
EXPORT_CPP void image_pad(
    const float* input, float* output,
    int channels, int h, int w,
    int pad_top, int pad_bottom, int pad_left, int pad_right,
    float pad_value = 0.0f) {
    
    if (!input || !output || channels <= 0 || h <= 0 || w <= 0 ||
        pad_top < 0 || pad_bottom < 0 || pad_left < 0 || pad_right < 0) {
        throw std::invalid_argument("Invalid pad parameters");
    }

    int new_h = h + pad_top + pad_bottom;
    int new_w = w + pad_left + pad_right;

    // Fill with pad value
    int total_size = channels * new_h * new_w;
    #ifdef _OPENMP
    #pragma omp parallel for if(total_size > 65536)
    #endif
    for (int i = 0; i < total_size; ++i) {
        output[i] = pad_value;
    }

    // Copy input to center
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2)
    #endif
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < w; ++j) {
                output[(c * new_h + (pad_top + i)) * new_w + (pad_left + j)] = 
                    input[(c * h + i) * w + j];
            }
        }
    }
}

}  // namespace inference_pio

#endif  // IMAGE_OPS_CPP_H
