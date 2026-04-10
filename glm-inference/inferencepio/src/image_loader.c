#include "image_loader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* stb_image integration placeholder */
/* In production, include stb_image.h and use stbi_load/stbi_image_free */

static const char* g_supported_formats[] = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tga", ".hdr", ".psd", ".gif"
};

int image_load(const char* path, int target_size, Tensor* out) {
    if (!path || !out) return -1;

    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "image_load: cannot open '%s'\n", path);
        return -1;
    }
    fclose(f);

    /*
     * In production with stb_image:
     *   int w, h, channels;
     *   unsigned char* data = stbi_load(path, &w, &h, &channels, 3);
     *   if (!data) return -1;
     *   // Resize to target_size x target_size
     *   // Convert to bf16 tensor: [1, 3, 2, target_size, target_size]
     *   // stbi_image_free(data);
     */

    /* Placeholder: fill with dummy data */
    if (out->data) {
        for (size_t i = 0; i < out->size; i++) {
            out->data[i] = bf16_from_fp32(0.5f);
        }
    }

    return 0;
}

const char** image_supported_formats(int* count) {
    if (count) *count = (int)(sizeof(g_supported_formats) / sizeof(g_supported_formats[0]));
    return g_supported_formats;
}
