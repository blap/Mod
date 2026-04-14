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
#include <ole2.h>
#include <wincodec.h>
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
    
    /* Load and decode image to raw RGB (336x336x3) */
    int img_w = 336, img_h = 336;
    uint8_t* img_data = NULL;

#ifdef _WIN32
    /* Check for raw RGB file first - supports any dimensions divisible by 3 */
    {
        FILE* f = fopen(config.image_path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long fsize = ftell(f);
            fseek(f, 0, SEEK_SET);

            /* Raw RGB: size must be divisible by 3 */
            if (fsize > 0 && fsize % 3 == 0) {
                int total_pixels = fsize / 3;
                /* Try square root first */
                int side = (int)sqrt((double)total_pixels);

                /* Check if perfect square */
                if (side * side == total_pixels) {
                    img_w = side;
                    img_h = side;
                } else {
                    /* Find dimensions - prefer dimensions divisible by 14 (patch size) */
                    int best_w = 0, best_h = 0, best_score = 0;

                    /* Search for factor pairs */
                    for (int w = side; w >= 1; w--) {
                        if (total_pixels % w == 0) {
                            int h = total_pixels / w;
                            if (h < 1 || h > 4096) continue;

                            int score = 0;
                            /* Prefer dimensions divisible by 14 */
                            if (w % 14 == 0) score += 100;
                            if (h % 14 == 0) score += 100;
                            /* Prefer square-ish aspect ratio */
                            int aspect_diff = abs(w - h);
                            if (aspect_diff < 50) score += 50;
                            else if (aspect_diff < 200) score += 25;

                            if (score > best_score || (score == best_score && w > best_w)) {
                                best_w = w;
                                best_h = h;
                                best_score = score;
                            }
                        }
                    }

                    if (best_w > 0 && best_h > 0) {
                        img_w = best_w;
                        img_h = best_h;
                    }
                }

                if (img_w > 0 && img_h > 0 && img_w <= 4096 && img_h <= 4096) {
                    img_data = (uint8_t*)malloc(fsize);
                    if (img_data) {
                        size_t read = fread(img_data, 1, fsize, f);
                        if (read == (size_t)fsize) {
                            if (config.verbose) printf("  [DEBUG] Loaded raw RGB: %ld bytes (%dx%d)\n", fsize, img_w, img_h);
                        } else {
                            free(img_data);
                            img_data = NULL;
                        }
                    }
                }
            }
            fclose(f);
        }
    }
    
    /* If raw RGB didn't load, try WIC */
    if (!img_data) {
        CoInitialize(NULL);
        IWICImagingFactory* pFactory = NULL;
        if (SUCCEEDED(CoCreateInstance(&CLSID_WICImagingFactory, NULL, CLSCTX_INPROC_SERVER,
                                        &IID_IWICImagingFactory, (void**)&pFactory))) {
            IWICBitmapDecoder* pDecoder = NULL;
            /* Convert path to wide string */
            wchar_t wpath[1024];
            mbstowcs(wpath, config.image_path, 1024);
            
            if (SUCCEEDED(pFactory->lpVtbl->CreateDecoderFromFilename(pFactory, wpath, NULL,
                    GENERIC_READ, WICDecodeMetadataCacheOnDemand, &pDecoder))) {
                IWICBitmapFrameDecode* pFrame = NULL;
                if (SUCCEEDED(pDecoder->lpVtbl->GetFrame(pDecoder, 0, &pFrame))) {
                    UINT width, height;
                    pFrame->lpVtbl->GetSize(pFrame, &width, &height);
                    img_w = (int)width;
                    img_h = (int)height;
                    if (config.verbose) printf("  [DEBUG] WIC decoded image: %dx%d\n", img_w, img_h);
                    
                    /* Scale to 336x336 using WIC bitmap scaler */
                    IWICBitmapScaler* pScaler = NULL;
                    IWICBitmapSource* pSource = (IWICBitmapSource*)pFrame;
                    if (width != 336 || height != 336) {
                        if (SUCCEEDED(pFactory->lpVtbl->CreateBitmapScaler(pFactory, &pScaler))) {
                            pScaler->lpVtbl->Initialize(pScaler, pSource, 336, 336,
                                WICBitmapInterpolationModeHighQualityCubic);
                            pSource = (IWICBitmapSource*)pScaler;
                            img_w = 336;
                            img_h = 336;
                        }
                    }
                    
                    /* Convert to 32bpp BGRA (more reliable) */
                    IWICFormatConverter* pConverter = NULL;
                    if (SUCCEEDED(pFactory->lpVtbl->CreateFormatConverter(pFactory, &pConverter))) {
                        HRESULT hr = pConverter->lpVtbl->Initialize(pConverter, pSource,
                            &GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, NULL, 0,
                            WICBitmapPaletteTypeMedianCut);
                        
                        if (config.verbose) printf("  [DEBUG] WIC format convert: hr=%x\n", hr);
                        
                        if (SUCCEEDED(hr)) {
                            WICRect rect = {0, 0, (INT)img_w, (INT)img_h};
                            UINT stride = img_w * 4;  /* 32bpp = 4 bytes per pixel */
                            uint8_t* bgra_data = (uint8_t*)malloc(stride * img_h);
                            if (bgra_data) {
                                HRESULT hr2 = pConverter->lpVtbl->CopyPixels(pConverter, &rect, stride,
                                                           stride * img_h, bgra_data);
                                if (config.verbose) printf("  [DEBUG] WIC copy pixels: hr=%x\n", hr2);
                                
                                if (SUCCEEDED(hr2)) {
                                    /* Convert BGRA to RGB (drop alpha) */
                                    img_data = (uint8_t*)malloc(img_w * img_h * 3);
                                    if (img_data) {
                                        for (int i = 0; i < img_w * img_h; i++) {
                                            img_data[i * 3 + 0] = bgra_data[i * 4 + 2];  /* R */
                                            img_data[i * 3 + 1] = bgra_data[i * 4 + 1];  /* G */
                                            img_data[i * 3 + 2] = bgra_data[i * 4 + 0];  /* B */
                                        }
                                        
                                        /* Debug: check pixels */
                                        if (config.verbose) {
                                            printf("  [DEBUG] Image pixels: first 12 bytes: %d %d %d %d %d %d %d %d %d %d %d %d\n",
                                                   img_data[0], img_data[1], img_data[2], img_data[3], img_data[4], img_data[5],
                                                   img_data[6], img_data[7], img_data[8], img_data[9], img_data[10], img_data[11]);
                                            /* Check for variety */
                                            int unique_count = 0;
                                            for (int i = 0; i < img_w * img_h * 3 && i < 1000; i += 30) {
                                                if (img_data[i] < 200) unique_count++;
                                            }
                                            printf("  [DEBUG] Image non-white pixels in first 1000: %d/33\n", unique_count);
                                        }
                                    }
                                }
                                free(bgra_data);
                            }
                        }
                        pConverter->lpVtbl->Release(pConverter);
                    }
                    if (pScaler) pScaler->lpVtbl->Release(pScaler);
                    pFrame->lpVtbl->Release(pFrame);
                }
                pDecoder->lpVtbl->Release(pDecoder);
            }
            pFactory->lpVtbl->Release(pFactory);
        }
        CoUninitialize();
    }
#else
    /* Fallback: read raw file */
    {
        FILE* f = fopen(config.image_path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long fsize = ftell(f);
            fseek(f, 0, SEEK_SET);
            img_data = (uint8_t*)malloc(fsize);
            fread(img_data, 1, fsize, f);
            fclose(f);
        }
    }
#endif

    if (!img_data) {
        fprintf(stderr, "Error: Cannot decode image: %s\n", config.image_path);
        plugin->free(handle);
        for (int i = 0; i < plugin_count; i++) plugin_free(&plugins[i]);
        return 1;
    }

    if (config.verbose) {
        printf("Image loaded: %s (%dx%d, %d bytes RGB)\n", config.image_path, img_w, img_h, img_w * img_h * 3);
    }
    
    /* Run inference */
    char* output_text = NULL;
    float confidence = 0.0f;
    
    double start_infer = get_time_ms();
    int infer_result = plugin->infer(handle, img_data, img_w * img_h * 3,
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
