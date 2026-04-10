#include "output_formatter.h"
#include "cli_config.h"
#include <stdio.h>
#include <string.h>

void output_print(const char* text, const CliConfig* config) {
    if (!text || !config) return;
    
    if (strcmp(config->output_format, "json") == 0) {
        printf("{\n  \"output\": \"%s\",\n  \"model\": \"%s\"\n}\n",
               text, config->model_name);
    } else if (strcmp(config->output_format, "markdown") == 0) {
        printf("## OCR Result\n\n```\n%s\n```\n", text);
    } else {
        printf("%s\n", text);
    }
}
