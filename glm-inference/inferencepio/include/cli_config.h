#ifndef CLI_CONFIG_H
#define CLI_CONFIG_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char model_name[256];       /* Model name (e.g., "glm-ocr") */
    char weights_path[1024];    /* Path to model weights (--weights) */
    char image_path[1024];      /* Path to input image (--image) */
    char prompt[256];           /* Prompt text (--prompt) */
    char output_format[32];     /* Output format: text/json/markdown */
    int max_tokens;             /* Max tokens to generate */
    int list_mode;              /* --list flag: show available models */
    int verbose;                /* Verbose output */
} CliConfig;

/**
 * Parse command line arguments.
 * 
 * @param config Output config structure
 * @param argc Argument count
 * @param argv Argument values
 * @return 1 on success, 0 for help, -1 on error
 */
int cli_config_parse(CliConfig* config, int argc, char* argv[]);

/**
 * Print config values (for --verbose).
 */
void cli_config_print(const CliConfig* config);

#ifdef __cplusplus
}
#endif

#endif // CLI_CONFIG_H
