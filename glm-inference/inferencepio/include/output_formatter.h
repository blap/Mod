#ifndef OUTPUT_FORMATTER_H
#define OUTPUT_FORMATTER_H

#include "cli_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Output formatter for inference results.
 */

/**
 * Format and print inference output.
 */
int output_format(const char* text, const CliConfig* config);

/**
 * Format timing statistics.
 */
void output_timing(double elapsed_ms, int tokens_generated);

/**
 * Format error message.
 */
void output_error(const char* message, const CliConfig* config);

#ifdef __cplusplus
}
#endif

#endif // OUTPUT_FORMATTER_H
