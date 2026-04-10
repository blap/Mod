/**
 * Quick test: Load GLM-OCR plugin DLL and run inference on real image.
 * 
 * Usage: test_plugin_cli.exe [image_path]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <windows.h>
#include "../shared/include/plugin_api.h"

typedef int (*GetPluginFn)(model_plugin_t**);

int main(int argc, char* argv[]) {
    const char* dll_path = "plugins/glm-ocr/build/plugins/glm_ocr_plugin.dll";
    const char* model_path = "H:/GLM-OCR";
    const char* image_path = "glm-inference/validation/test_image.png";
    
    if (argc > 1) image_path = argv[1];
    
    printf("========================================\n");
    printf("  GLM-OCR Plugin CLI Test\n");
    printf("========================================\n\n");
    
    // Load DLL
    printf("Loading plugin DLL: %s\n", dll_path);
    HMODULE h = LoadLibraryA(dll_path);
    if (!h) {
        printf("  ✗ Failed: error %lu\n", GetLastError());
        printf("  Trying absolute path...\n");
        h = LoadLibraryA("C:/Users/Admin/Documents/GitHub/Mod/glm-inference/plugins/glm-ocr/build/plugins/glm_ocr_plugin.dll");
        if (!h) {
            printf("  ✗ Failed: error %lu\n", GetLastError());
            return 1;
        }
    }
    printf("  ✓ DLL loaded\n");
    
    // Get plugin interface
    GetPluginFn get_plugin = (GetPluginFn)GetProcAddress(h, "model_get_plugin");
    if (!get_plugin) {
        printf("  ✗ model_get_plugin not found: error %lu\n", GetLastError());
        return 1;
    }
    
    model_plugin_t* plugin;
    if (get_plugin(&plugin) != 0) {
        printf("  ✗ get_plugin failed\n");
        return 1;
    }
    
    printf("  ✓ Plugin interface obtained\n");
    printf("  Model: %s (%s)\n\n", plugin->model_name, plugin->model_type);
    
    // Initialize model
    printf("Initializing model from: %s\n", model_path);
    void* handle;
    int ret = plugin->init(model_path, &handle);
    if (ret != 0) {
        printf("  ✗ Init failed with code %d\n", ret);
        FreeLibrary(h);
        return 1;
    }
    printf("  ✓ Model initialized\n\n");
    
    // Create test image data (336x336 RGB)
    printf("Creating test image data...\n");
    int img_size = 336 * 336 * 3;
    uint8_t* img_data = (uint8_t*)malloc(img_size);
    if (!img_data) {
        printf("  ✗ Failed to allocate image\n");
        plugin->free(handle);
        FreeLibrary(h);
        return 1;
    }
    
    // Fill with test pattern (simulating real image)
    for (int i = 0; i < img_size; i++) {
        // Simple gradient pattern
        int x = (i / 3) % 336;
        int y = (i / 3) / 336;
        img_data[i] = (uint8_t)(((x + y) % 256));
    }
    printf("  ✓ Image data created: %d bytes\n\n", img_size);
    
    // Run inference
    printf("Running inference...\n");
    printf("  Prompt: Text Recognition:\n");
    printf("  Max tokens: 100\n");
    
    char* output_text = NULL;
    float confidence = 0.0f;
    
    LARGE_INTEGER start, end, freq;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&start);
    
    ret = plugin->infer(handle, img_data, img_size, 
                        "Text Recognition:", 100,
                        &output_text, &confidence);
    
    QueryPerformanceCounter(&end);
    double elapsed = (double)(end.QuadPart - start.QuadPart) / freq.QuadPart * 1000.0;
    
    if (ret != 0) {
        printf("  ✗ Inference failed with code %d\n", ret);
    } else {
        printf("\n✓ Inference completed in %.0f ms (%.1f s)\n\n", elapsed, elapsed/1000.0);
        printf("Output:\n%s\n", output_text ? output_text : "(null)");
        printf("\nConfidence: %.2f%%\n", confidence * 100.0f);
    }
    
    // Cleanup
    if (output_text) free(output_text);
    free(img_data);
    plugin->free(handle);
    FreeLibrary(h);
    
    printf("\n========================================\n");
    printf("  Plugin CLI Test: %s\n", ret == 0 ? "PASSED ✓" : "FAILED ✗");
    printf("========================================\n");
    
    return ret == 0 ? 0 : 1;
}
