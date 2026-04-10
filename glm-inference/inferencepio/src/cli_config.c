/**
 * CLI argument parser for inferencepio.
 * 
 * Supports:
 *   --model NAME        Model name (optional if single plugin)
 *   --weights PATH      Path to model weights (required for inference)
 *   --image PATH        Path to input image (required for inference)
 *   --prompt TEXT       Prompt text (default: "Text Recognition:")
 *   --max-tokens N      Max tokens (default: 512)
 *   --format FMT        Output format: text/json/markdown
 *   --list              List available models
 *   --verbose           Verbose output
 *   --help              Show help
 */

#include "cli_config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(void) {
    printf("inferencepio - OCR & Document Understanding CLI\n\n");
    printf("Usage: inferencepio [options]\n\n");
    printf("Options:\n");
    printf("  --model NAME       Model name (optional if single plugin)\n");
    printf("  --weights PATH     Path to model weights (.safetensors folder)\n");
    printf("  --image PATH       Path to input image\n");
    printf("  --prompt TEXT      Prompt text (default: \"Text Recognition:\")\n");
    printf("  --max-tokens N     Max tokens to generate (default: 512)\n");
    printf("  --format FMT       Output format: text/json/markdown\n");
    printf("  --list             List available models\n");
    printf("  --verbose, -v      Verbose output\n");
    printf("  --help, -h         Show this help\n\n");
    printf("Examples:\n");
    printf("  inferencepio --weights H:/GLM-OCR --image foto.png\n");
    printf("  inferencepio --model glm-ocr --weights H:/GLM-OCR --image doc.png --prompt \"Table Recognition:\"\n");
    printf("  inferencepio --list\n");
}

int cli_config_parse(CliConfig* config, int argc, char* argv[]) {
    if (!config) return -1;
    
    /* Set defaults */
    config->model_name[0] = '\0';
    config->weights_path[0] = '\0';
    config->image_path[0] = '\0';
    strcpy(config->prompt, "Text Recognition:");
    strcpy(config->output_format, "text");
    config->max_tokens = 512;
    config->list_mode = 0;
    config->verbose = 0;
    
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage();
            return 0;
        } else if (strcmp(argv[i], "--list") == 0) {
            config->list_mode = 1;
        } else if (strcmp(argv[i], "--verbose") == 0 || strcmp(argv[i], "-v") == 0) {
            config->verbose = 1;
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            strncpy(config->model_name, argv[++i], sizeof(config->model_name) - 1);
        } else if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
            strncpy(config->weights_path, argv[++i], sizeof(config->weights_path) - 1);
        } else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) {
            strncpy(config->image_path, argv[++i], sizeof(config->image_path) - 1);
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            strncpy(config->prompt, argv[++i], sizeof(config->prompt) - 1);
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            config->max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            strncpy(config->output_format, argv[++i], sizeof(config->output_format) - 1);
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage();
            return -1;
        }
    }
    
    return 1;
}

void cli_config_print(const CliConfig* config) {
    if (!config) return;
    
    printf("Configuration:\n");
    printf("  Model:       %s\n", config->model_name[0] ? config->model_name : "(auto)");
    printf("  Weights:     %s\n", config->weights_path[0] ? config->weights_path : "(none)");
    printf("  Image:       %s\n", config->image_path[0] ? config->image_path : "(none)");
    printf("  Prompt:      %s\n", config->prompt);
    printf("  Max tokens:  %d\n", config->max_tokens);
    printf("  Format:      %s\n", config->output_format);
    printf("  Verbose:     %s\n", config->verbose ? "yes" : "no");
}
