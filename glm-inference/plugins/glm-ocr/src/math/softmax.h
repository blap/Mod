#ifndef SOFTMAX_H
#define SOFTMAX_H

#include <stddef.h>
#include "../core/bfloat16.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Numerically stable softmax for a 1D array.
 *
 * softmax[i] = exp(x[i] - max(x)) / sum(exp(x - max(x)))
 *
 * The subtraction of max(x) prevents overflow in exp().
 *
 * @param x Input/output array of size n (modified in-place)
 * @param n Number of elements
 */
void softmax_inplace(bf16* x, int n);

/**
 * Apply softmax to each row of a 2D matrix.
 *
 * @param out Output matrix [rows, cols], row-major
 * @param in Input matrix [rows, cols], row-major
 * @param rows Number of rows
 * @param cols Number of columns per row
 */
void softmax_rows(bf16* out, const bf16* in, int rows, int cols);

/**
 * Softmax with temperature scaling.
 *
 * softmax[i] = exp(x[i] / temperature) / sum(exp(x / temperature))
 *
 * @param out Output array of size n
 * @param in Input array of size n
 * @param n Number of elements
 * @param temperature Scaling factor (> 0)
 */
void softmax_temperature(bf16* out, const bf16* in, int n, float temperature);

#ifdef __cplusplus
}
#endif

#endif // SOFTMAX_H
