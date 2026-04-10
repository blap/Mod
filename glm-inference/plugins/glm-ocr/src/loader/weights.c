#include "weights.h"
#include <stdio.h>
#include <string.h>

/* ============================================================================
 * Legacy API (SafetensorsFile)
 * ============================================================================ */

int weights_load_into_tensor(Tensor* tensor, const SafetensorsFile* sf, const char* name) {
    if (!tensor || !sf || !name) return -1;

    const SafetensorInfo* info = safetensors_find(sf, name);
    if (!info) return -1;

    if (tensor->size != info->size) return -1;

    const bf16* src = (const bf16*)(sf->data + info->offset);
    memcpy(tensor->data, src, tensor->size * sizeof(bf16));
    return 0;
}

int weights_load_bf16_array(bf16* dst, const SafetensorsFile* sf, const char* name, int max_elements) {
    if (!dst || !sf || !name) return -1;

    uint64_t size = 0;
    const bf16* src = (const bf16*)safetensors_get_data(sf, name, &size);
    if (!src) return -1;

    int to_copy = (int)size;
    if (to_copy > max_elements) to_copy = max_elements;

    memcpy(dst, src, to_copy * sizeof(bf16));
    return to_copy;
}

int weights_list_tensors(const SafetensorsFile* sf, const char** out, int max_names) {
    if (!sf || !out) return 0;

    int count = 0;
    for (int i = 0; i < sf->num_tensors && count < max_names; i++) {
        if (sf->tensors[i].name) {
            out[count++] = sf->tensors[i].name;
        }
    }
    return count;
}

/* ============================================================================
 * Mmap API (SafetensorsMmap)
 * ============================================================================ */

int weights_mmap_load_into_tensor(Tensor* tensor, const SafetensorsMmap* sm, const char* name) {
    if (!tensor || !sm || !name) return -1;

    const SafetensorInfo* info = safetensors_mmap_find(sm, name);
    if (!info) return -1;

    if (tensor->size != info->size) {
        fprintf(stderr, "weights_mmap_load_into_tensor: size mismatch for '%s' "
                "(expected %zu, got %llu)\n", name, tensor->size, (unsigned long long)info->size);
        return -1;
    }

    const bf16* src = safetensors_mmap_get_data(sm, name, NULL);
    if (!src) return -1;

    memcpy(tensor->data, src, tensor->size * sizeof(bf16));
    return 0;
}

int weights_mmap_load_bf16_array(bf16* dst, const SafetensorsMmap* sm, const char* name, int max_elements) {
    if (!dst || !sm || !name) return -1;

    uint64_t size = 0;
    const bf16* src = safetensors_mmap_get_data(sm, name, &size);
    if (!src) return -1;

    int to_copy = (int)size;
    if (to_copy > max_elements) to_copy = max_elements;

    memcpy(dst, src, to_copy * sizeof(bf16));
    return to_copy;
}

const bf16* weights_mmap_get_bf16(const SafetensorsMmap* sm, const char* name, uint64_t* out_size) {
    return safetensors_mmap_get_data(sm, name, out_size);
}

int weights_mmap_validate_shape(const SafetensorsMmap* sm, const char* name,
                                 int expected_ndim, const int* expected_shape) {
    if (!sm || !name) return -1;

    const SafetensorInfo* info = safetensors_mmap_find(sm, name);
    if (!info) {
        fprintf(stderr, "weights_mmap_validate_shape: tensor '%s' not found\n", name);
        return -1;
    }

    if (info->ndim != expected_ndim) {
        fprintf(stderr, "weights_mmap_validate_shape: '%s' ndim mismatch "
                "(expected %d, got %d)\n", name, expected_ndim, info->ndim);
        return -1;
    }

    for (int i = 0; i < expected_ndim; i++) {
        if (info->shape[i] != expected_shape[i]) {
            fprintf(stderr, "weights_mmap_validate_shape: '%s' shape[%d] mismatch "
                    "(expected %d, got %d)\n", name, i, expected_shape[i], info->shape[i]);
            return -1;
        }
    }

    return 0;
}

void weights_mmap_print_summary(const SafetensorsMmap* sm) {
    if (!sm) {
        printf("[weights] No safetensors loaded\n");
        return;
    }

    printf("[weights] Safetensors summary: %d tensors, %.2f MB\n",
           sm->num_tensors, sm->file_size / (1024.0 * 1024.0));

    uint64_t total_params = 0;
    for (int i = 0; i < sm->num_tensors; i++) {
        const SafetensorInfo* info = &sm->tensors[i];
        total_params += info->size;

        if (i < 10 || i >= sm->num_tensors - 5) {
            /* Print first 10 and last 5 tensors */
            printf("  [%3d] %-60s [", i, info->name ? info->name : "(null)");
            for (int j = 0; j < info->ndim; j++) {
                if (j > 0) printf(", ");
                printf("%d", info->shape[j]);
            }
            printf("] (%.2f MB)\n", info->size * sizeof(bf16) / (1024.0 * 1024.0));
        } else if (i == 10) {
            printf("  ...\n");
        }
    }

    printf("  Total parameters: %llu (%.2f MB bf16)\n",
           (unsigned long long)total_params,
           total_params * sizeof(bf16) / (1024.0 * 1024.0));
}
