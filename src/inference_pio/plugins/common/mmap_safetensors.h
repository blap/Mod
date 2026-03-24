/**
 * Memory-Mapped Safetensors Reader
 * 
 * Zero-copy tensor access using memory-mapped files:
 * - Load tensors on-demand from disk
 * - OS-managed page caching
 * - Support for files > 4GB
 * - Thread-safe access
 * 
 * Usage:
 *   MmapSafetensorsReader reader("model.safetensors");
 *   const void* data = reader.get_tensor_data("layer.0.weight", &size);
 */

#ifndef MMAP_SAFETENSORS_H
#define MMAP_SAFETENSORS_H

#ifdef _WIN32
    #define WIN32_LEAN_AND_MEAN
    #include <windows.h>
    #include <fileapi.h>
#else
    #include <sys/mman.h>
    #include <fcntl.h>
    #include <unistd.h>
    #include <sys/stat.h>
#endif

#include <string>
#include <unordered_map>
#include <vector>
#include <mutex>
#include <cstdint>
#include <memory>

// Export macro for DLL
#ifdef _WIN32
    #ifdef BUILDING_MMAP_SAFETENSORS
        #define MMAP_EXPORT __declspec(dllexport)
    #else
        #define MMAP_EXPORT __declspec(dllimport)
    #endif
#else
    #define MMAP_EXPORT __attribute__((visibility("default")))
#endif

namespace inference_pio {

/**
 * Tensor metadata (always in RAM, small footprint < 10MB)
 */
struct TensorMetadata {
    std::string name;           // Tensor name (e.g., "model.layers.0.weight")
    std::string dtype;          // Data type (e.g., "F32", "F16", "BF16")
    std::vector<int> shape;     // Tensor shape
    size_t offset;              // Offset in file (after header)
    size_t num_bytes;           // Size in bytes
    size_t num_elements;        // Total number of elements
    
    TensorMetadata() 
        : offset(0), num_bytes(0), num_elements(1) {}
};

/**
 * Memory-mapped safetensors file reader
 * 
 * Opens safetensors file with memory mapping but does NOT load tensor data.
 * Only metadata is parsed and kept in RAM (< 10MB for typical models).
 * Tensor data is accessed via zero-copy pointers into the mmap region.
 */
class MMAP_EXPORT MmapSafetensorsReader {
public:
    /**
     * Open safetensors file with memory mapping
     * Does NOT load any tensor data - only metadata
     * 
     * @param path Path to .safetensors file
     */
    explicit MmapSafetensorsReader(const std::string& path);
    
    /**
     * Destructor - automatically unmaps file and closes handles
     */
    ~MmapSafetensorsReader();
    
    // Disable copy
    MmapSafetensorsReader(const MmapSafetensorsReader&) = delete;
    MmapSafetensorsReader& operator=(const MmapSafetensorsReader&) = delete;
    
    /**
     * Get tensor metadata by name
     * @param name Tensor name (e.g., "model.layers.0.input_layernorm.weight")
     * @return Pointer to metadata, or nullptr if not found
     */
    const TensorMetadata* get_tensor_metadata(const std::string& name) const;
    
    /**
     * Get tensor data pointer (zero-copy via mmap)
     * @param name Tensor name
     * @param out_size Output: size in bytes (optional)
     * @return Pointer to data (do NOT free, valid while reader exists), or nullptr if not found
     */
    const void* get_tensor_data(const std::string& name, size_t* out_size = nullptr) const;
    
    /**
     * Get all tensor keys
     * @return Vector of tensor names
     */
    std::vector<std::string> get_all_keys() const;
    
    /**
     * Get file size in bytes
     */
    size_t get_file_size() const { return file_size_; }
    
    /**
     * Get number of tensors in file
     */
    size_t get_num_tensors() const { return tensors_.size(); }
    
    /**
     * Check if file is valid and mapped
     */
    bool is_valid() const { return is_valid_; }
    
    /**
     * Get last error message
     */
    const std::string& get_error() const { return error_message_; }
    
    /**
     * Get data offset (after header)
     */
    size_t get_data_offset() const { return data_offset_; }

private:
    std::string path_;                  // File path
    void* mapped_data_;                 // Pointer to mapped data
    size_t file_size_;                  // File size in bytes
    size_t data_offset_;                // Offset where data starts (after header)
    bool is_valid_;                     // Whether file is valid
    std::string error_message_;         // Last error message
    
    // Metadata (always in RAM, typically < 10MB)
    std::unordered_map<std::string, TensorMetadata> tensors_;
    
    // Thread safety
    mutable std::mutex mutex_;
    
    // Platform-specific handles
#ifdef _WIN32
    HANDLE file_handle_;                // Windows file handle
    HANDLE mapping_handle_;             // Windows mapping handle
#else
    int fd_;                            // Linux file descriptor
#endif
    
    // Internal methods
    bool parse_header();                // Parse safetensors header JSON
    void cleanup();                     // Cleanup resources
};

}  // namespace inference_pio

// ============================================================================
// C API for Python binding
// ============================================================================

extern "C" {

/**
 * Create memory-mapped safetensors reader
 * @param path Path to .safetensors file
 * @return Pointer to reader, or nullptr on failure
 */
MMAP_EXPORT inference_pio::MmapSafetensorsReader* create_mmap_reader(const char* path);

/**
 * Free memory-mapped safetensors reader
 * @param reader Pointer to reader
 */
MMAP_EXPORT void free_mmap_reader(inference_pio::MmapSafetensorsReader* reader);

/**
 * Check if reader is valid
 * @param reader Pointer to reader
 * @return 1 if valid, 0 otherwise
 */
MMAP_EXPORT int mmap_reader_is_valid(inference_pio::MmapSafetensorsReader* reader);

/**
 * Get file size
 * @param reader Pointer to reader
 * @return File size in bytes
 */
MMAP_EXPORT size_t mmap_reader_get_file_size(inference_pio::MmapSafetensorsReader* reader);

/**
 * Get number of tensors
 * @param reader Pointer to reader
 * @return Number of tensors
 */
MMAP_EXPORT size_t mmap_reader_get_num_tensors(inference_pio::MmapSafetensorsReader* reader);

/**
 * Get tensor data (zero-copy)
 * @param reader Pointer to reader
 * @param name Tensor name
 * @param size Output: size in bytes
 * @return Pointer to data (do NOT free)
 */
MMAP_EXPORT const void* mmap_reader_get_tensor_data(
    inference_pio::MmapSafetensorsReader* reader,
    const char* name,
    size_t* size
);

/**
 * Get tensor info (shape, dtype, size)
 * @param reader Pointer to reader
 * @param name Tensor name
 * @param shape Output: shape array (caller must free)
 * @param ndim Output: number of dimensions
 * @param dtype Output: dtype string (max 16 chars)
 * @param data_size Output: size in bytes
 * @return 0 on success, -1 on failure
 */
MMAP_EXPORT int mmap_reader_get_tensor_info(
    inference_pio::MmapSafetensorsReader* reader,
    const char* name,
    int** shape,
    int* ndim,
    char* dtype,
    size_t* data_size
);

/**
 * Get all tensor keys
 * @param reader Pointer to reader
 * @param count Output: number of keys
 * @return Array of strings (caller must free with free_tensor_keys)
 */
MMAP_EXPORT char** mmap_reader_get_all_keys(
    inference_pio::MmapSafetensorsReader* reader,
    int* count
);

/**
 * Free array of tensor keys
 * @param keys Array of strings
 * @param count Number of keys
 */
MMAP_EXPORT void free_tensor_keys(char** keys, int count);

/**
 * Get last error message
 * @param reader Pointer to reader
 * @return Error message string
 */
MMAP_EXPORT const char* mmap_reader_get_error(inference_pio::MmapSafetensorsReader* reader);

/**
 * Get library version
 * @return Version string
 */
MMAP_EXPORT const char* get_mmap_safetensors_version();

}  // extern "C"

#endif  // MMAP_SAFETENSORS_H
