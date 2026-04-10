#ifndef PLUGIN_API_H
#define PLUGIN_API_H

#ifdef __cplusplus
extern "C" {
#endif

// Version of the plugin interface
#define PLUGIN_API_VERSION 1

/**
 * Standard plugin interface that ALL model DLLs must implement.
 * This enables the inferencepio CLI to load any model dynamically.
 */
typedef struct {
    int version;                        // Must be PLUGIN_API_VERSION
    const char* model_name;             // Human-readable name (e.g., "GLM-OCR")
    const char* model_type;             // Type identifier (e.g., "ocr", "vision", "language")
    
    // Lifecycle management
    /**
     * Initialize the model from a directory.
     * @param model_path Path to model directory (e.g., "H:/GLM-OCR")
     * @param model_handle Output handle for subsequent calls
     * @return 0 on success, negative on error
     */
    int (*init)(const char* model_path, void** model_handle);
    
    /**
     * Free model resources.
     * @param model_handle Handle from init()
     * @return 0 on success
     */
    int (*free)(void* model_handle);
    
    // Inference
    /**
     * Run inference on input data.
     * @param model_handle Handle from init()
     * @param input_data Input data (image pixels, text, etc.)
     * @param input_size Size of input_data in bytes
     * @param prompt Optional prompt text (e.g., "Text Recognition:")
     * @param max_tokens Maximum tokens to generate
     * @param output_text Output: generated text (caller must free)
     * @param confidence Output: confidence score (0.0-1.0), may be NULL
     * @return 0 on success, negative on error
     */
    int (*infer)(
        void* model_handle,
        const void* input_data,
        int input_size,
        const char* prompt,
        int max_tokens,
        char** output_text,
        float* confidence
    );
    
    // Information
    /**
     * Get model information as JSON string.
     * @param model_handle Handle from init()
     * @param buffer Output buffer
     * @param buffer_size Size of buffer
     * @return Number of bytes written, negative on error
     */
    int (*get_info)(void* model_handle, char* buffer, int buffer_size);
    
} model_plugin_t;

/**
 * Entry point that every plugin DLL must export.
 * The inferencepio CLI calls this to get the plugin interface.
 * 
 * Example implementation in plugin:
 *   __declspec(dllexport) int model_get_plugin(model_plugin_t** plugin) {
 *       *plugin = &my_plugin_instance;
 *       return 0;
 *   }
 */
typedef int (*model_get_plugin_fn)(model_plugin_t** plugin);

#ifdef __cplusplus
}
#endif

#endif // PLUGIN_API_H
