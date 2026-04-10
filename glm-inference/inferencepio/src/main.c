/**
 * inferencepio - OCR & Document Understanding CLI
 * 
 * Auto-discovers plugin DLLs in plugins/ folder.
 * Usage:
 *   inferencepio --weights H:/GLM-OCR --image foto.png
 *   inferencepio --model glm-ocr --weights H:/GLM-OCR --image doc.png
 *   inferencepio --list
 */

#include "plugin_loader.h"
#include "cli_config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#endif

static void get_exe_dir(char* buf, size_t size) {
#ifdef _WIN32
    GetModuleFileNameA(NULL, buf, (DWORD)size);
    /* Remove filename, keep directory */
    char* last_slash = strrchr(buf, '\\');
    if (last_slash) *last_slash = '\0';
#else
    strcpy(buf, ".");
#endif
}

static double get_time_ms(void) {
    return (double)clock() * 1000.0 / CLOCKS_PER_SEC;
}

int main(int argc, char* argv[]) {
    CliConfig config;
    int result = cli_config_parse(&config, argc, argv);
    if (result <= 0) return result < 0 ? 1 : 0;
    
    if (config.verbose) {
        cli_config_print(&config);
        printf("\n");
    }
    
    /* Get executable directory for plugins/ folder */
    char exe_dir[1024];
    get_exe_dir(exe_dir, sizeof(exe_dir));
    
    /* Auto-scan plugins/ folder */
    LoadedPlugin plugins[32];
    int plugin_count = 0;
    memset(plugins, 0, sizeof(plugins));
    
    int scan_result = plugin_scan_folder(exe_dir, plugins, 32, &plugin_count);
    
    /* Handle --list mode */
    if (config.list_mode) {
        printf("Available models (%d):\n", plugin_count);
        for (int i = 0; i < plugin_count; i++) {
            char info[1024];
            plugins[i].plugin->get_info(NULL, info, sizeof(info));
            printf("  %s - %s (%s)\n", 
                   plugins[i].plugin->model_name,
                   plugins[i].plugin->model_type,
                   plugins[i].path);
        }
        
        if (plugin_count == 0) {
            printf("  No plugins found in: %s\\plugins\\\n", exe_dir);
            printf("  Copy plugin DLLs to this folder and try again.\n");
        }
        
        /* Cleanup */
        for (int i = 0; i < plugin_count; i++) {
            plugin_free(&plugins[i]);
        }
        return 0;
    }
    
    /* Check plugins found */
    if (plugin_count == 0) {
        fprintf(stderr, "Error: No plugins found in %s\\plugins\\\n", exe_dir);
        fprintf(stderr, "Copy plugin DLLs to this folder and try again.\n");
        return 1;
    }
    
    /* Select plugin */
    model_plugin_t* plugin = NULL;
    int plugin_idx = -1;
    
    if (config.model_name[0]) {
        /* Find by name */
        for (int i = 0; i < plugin_count; i++) {
            if (strcmp(plugins[i].plugin->model_name, config.model_name) == 0) {
                plugin = plugins[i].plugin;
                plugin_idx = i;
                break;
            }
        }
        if (!plugin) {
            fprintf(stderr, "Error: Model '%s' not found. Available models:\n", config.model_name);
            for (int i = 0; i < plugin_count; i++) {
                fprintf(stderr, "  %s\n", plugins[i].plugin->model_name);
            }
            for (int i = 0; i < plugin_count; i++) plugin_free(&plugins[i]);
            return 1;
        }
    } else if (plugin_count == 1) {
        /* Auto-select single plugin */
        plugin = plugins[0].plugin;
        plugin_idx = 0;
    } else {
        /* Multiple plugins, need --model */
        fprintf(stderr, "Multiple models found. Use --model to select:\n");
        for (int i = 0; i < plugin_count; i++) {
            fprintf(stderr, "  %s\n", plugins[i].plugin->model_name);
        }
        for (int i = 0; i < plugin_count; i++) plugin_free(&plugins[i]);
        return 1;
    }
    
    if (config.verbose) {
        printf("Using model: %s\n", plugin->model_name);
    }
    
    /* Require --weights for inference */
    if (config.weights_path[0] == '\0') {
        fprintf(stderr, "Error: --weights PATH is required\n");
        for (int i = 0; i < plugin_count; i++) plugin_free(&plugins[i]);
        return 1;
    }
    
    /* Require --image for inference */
    if (config.image_path[0] == '\0') {
        fprintf(stderr, "Error: --image PATH is required\n");
        for (int i = 0; i < plugin_count; i++) plugin_free(&plugins[i]);
        return 1;
    }
    
    /* Initialize model with weights path */
    void* handle = NULL;
    double start_init = get_time_ms();
    int init_result = plugin->init(config.weights_path, &handle);
    double init_ms = get_time_ms() - start_init;
    
    if (init_result != 0 || !handle) {
        fprintf(stderr, "Error: Failed to initialize model from %s\n", config.weights_path);
        for (int i = 0; i < plugin_count; i++) plugin_free(&plugins[i]);
        return 1;
    }
    
    if (config.verbose) {
        printf("Model initialized in %.0f ms\n", init_ms);
    }
    
    /* Load image */
    FILE* f = fopen(config.image_path, "rb");
    if (!f) {
        fprintf(stderr, "Error: Cannot open image: %s\n", config.image_path);
        plugin->free(handle);
        for (int i = 0; i < plugin_count; i++) plugin_free(&plugins[i]);
        return 1;
    }
    
    fseek(f, 0, SEEK_END);
    long img_size = ftell(f);
    fseek(f, 0, SEEK_SET);
    
    uint8_t* img_data = (uint8_t*)malloc(img_size);
    fread(img_data, 1, img_size, f);
    fclose(f);
    
    if (config.verbose) {
        printf("Image loaded: %s (%ld bytes)\n", config.image_path, img_size);
    }
    
    /* Run inference */
    char* output_text = NULL;
    float confidence = 0.0f;
    
    double start_infer = get_time_ms();
    int infer_result = plugin->infer(handle, img_data, (int)img_size,
                                      config.prompt, config.max_tokens,
                                      &output_text, &confidence);
    double infer_ms = get_time_ms() - start_infer;
    
    if (infer_result != 0) {
        fprintf(stderr, "Error: Inference failed\n");
        free(img_data);
        plugin->free(handle);
        for (int i = 0; i < plugin_count; i++) plugin_free(&plugins[i]);
        return 1;
    }
    
    /* Print output */
    printf("%s\n", output_text ? output_text : "(empty output)");
    
    if (config.verbose) {
        printf("\n--- Stats ---\n");
        printf("  Init time:      %.0f ms\n", init_ms);
        printf("  Inference time: %.0f ms (%.1f s)\n", infer_ms, infer_ms / 1000.0);
        printf("  Confidence:     %.2f%%\n", confidence * 100.0f);
    }
    
    /* Cleanup */
    if (output_text) free(output_text);
    free(img_data);
    plugin->free(handle);
    for (int i = 0; i < plugin_count; i++) plugin_free(&plugins[i]);
    
    return 0;
}
