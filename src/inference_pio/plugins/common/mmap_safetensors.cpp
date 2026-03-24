/**
 * Memory-Mapped Safetensors Reader - Implementation
 * 
 * Zero-copy tensor access using memory-mapped files.
 * Supports Windows (CreateFileMapping) and Linux (mmap).
 */

#define BUILDING_MMAP_SAFETENSORS

#include "mmap_safetensors.h"
#include "exports.h"

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <new>  // for std::nothrow

// ============================================================================
// Simple JSON Parser for Safetensors Header
// ============================================================================

namespace {

/**
 * Skip whitespace in JSON string.
 */
const char* skip_whitespace(const char* p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

/**
 * Parse a JSON string value, returns pointer after closing quote.
 */
const char* parse_json_string(const char* p, std::string& out) {
    if (*p != '"') return nullptr;
    p++;  // Skip opening quote
    
    out.clear();
    while (*p && *p != '"') {
        if (*p == '\\' && *(p + 1)) {
            p++;  // Skip escape character
            switch (*p) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                default: out += *p; break;
            }
        } else {
            out += *p;
        }
        p++;
    }
    
    if (*p == '"') p++;  // Skip closing quote
    return p;
}

/**
 * Parse a JSON array of integers (for shape).
 */
const char* parse_json_int_array(const char* p, std::vector<int>& out) {
    out.clear();
    p = skip_whitespace(p);
    
    if (*p != '[') return nullptr;
    p++;  // Skip '['
    
    p = skip_whitespace(p);
    if (*p == ']') {
        p++;
        return p;
    }
    
    while (*p && *p != ']') {
        p = skip_whitespace(p);
        
        int negative = 0;
        if (*p == '-') {
            negative = 1;
            p++;
        }
        
        int value = 0;
        while (*p >= '0' && *p <= '9') {
            value = value * 10 + (*p - '0');
            p++;
        }
        
        if (negative) value = -value;
        out.push_back(value);
        
        p = skip_whitespace(p);
        if (*p == ',') {
            p++;
        } else if (*p == ']') {
            p++;
            break;
        }
    }
    
    return p;
}

/**
 * Parse a JSON uint64 value (for data offsets).
 */
const char* parse_json_uint64(const char* p, uint64_t& value) {
    p = skip_whitespace(p);
    
    value = 0;
    while (*p >= '0' && *p <= '9') {
        value = value * 10 + (*p - '0');
        p++;
    }
    
    return p;
}

/**
 * Find key in JSON object and extract substring for its value.
 * Returns pointer to start of value object/array/string.
 */
const char* find_json_key_value(const char* json, const char* key, const char*& value_start, const char*& value_end) {
    const char* p = json;
    p = skip_whitespace(p);
    
    if (*p != '{') return nullptr;
    p++;  // Skip '{'
    
    while (*p && *p != '}') {
        p = skip_whitespace(p);
        
        if (*p == '"') {
            // Parse key
            const char* key_start = ++p;
            while (*p && *p != '"') p++;
            
            std::string current_key(key_start, p - key_start);
            if (*p == '"') p++;
            
            p = skip_whitespace(p);
            if (*p != ':') continue;
            p++;
            p = skip_whitespace(p);
            
            // Check if this is the key we're looking for
            if (current_key == key) {
                value_start = p;
                
                // Find end of value
                if (*p == '"') {
                    // String value
                    p++;
                    while (*p && *p != '"') {
                        if (*p == '\\' && *(p + 1)) p += 2;
                        else p++;
                    }
                    if (*p == '"') p++;
                    value_end = p;
                    return p;
                } else if (*p == '[') {
                    // Array value
                    int depth = 1;
                    p++;
                    while (*p && depth > 0) {
                        if (*p == '[') depth++;
                        else if (*p == ']') depth--;
                        p++;
                    }
                    value_end = p;
                    return p;
                } else if (*p == '{') {
                    // Object value
                    int depth = 1;
                    p++;
                    while (*p && depth > 0) {
                        if (*p == '{') depth++;
                        else if (*p == '}') depth--;
                        p++;
                    }
                    value_end = p;
                    return p;
                } else {
                    // Primitive value (number, boolean, null)
                    while (*p && *p != ',' && *p != '}' && *p != ' ' && *p != '\n') p++;
                    value_end = p;
                    return p;
                }
            } else {
                // Skip this value
                if (*p == '"') {
                    char dummy[1024];
                    std::string dummy_str;
                    p = parse_json_string(p, dummy_str);
                } else if (*p == '[') {
                    int depth = 1;
                    p++;
                    while (*p && depth > 0) {
                        if (*p == '[') depth++;
                        else if (*p == ']') depth--;
                        p++;
                    }
                } else if (*p == '{') {
                    int depth = 1;
                    p++;
                    while (*p && depth > 0) {
                        if (*p == '{') depth++;
                        else if (*p == '}') depth--;
                        p++;
                    }
                } else {
                    while (*p && *p != ',' && *p != '}') p++;
                }
            }
            
            p = skip_whitespace(p);
            if (*p == ',') p++;
        } else if (*p == ',') {
            p++;
        } else {
            p++;
        }
    }
    
    return nullptr;
}

}  // anonymous namespace

// ============================================================================
// MmapSafetensorsReader Implementation
// ============================================================================

namespace inference_pio {

MmapSafetensorsReader::MmapSafetensorsReader(const std::string& path)
    : path_(path)
    , mapped_data_(nullptr)
    , file_size_(0)
    , data_offset_(0)
    , is_valid_(false)
#ifdef _WIN32
    , file_handle_(INVALID_HANDLE_VALUE)
    , mapping_handle_(nullptr)
#else
    , fd_(-1)
#endif
{
    // Open file and create memory mapping
#ifdef _WIN32
    // Windows implementation
    file_handle_ = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );
    
    if (file_handle_ == INVALID_HANDLE_VALUE) {
        DWORD error = GetLastError();
        error_message_ = "Failed to open file: " + path + " (error " + std::to_string(error) + ")";
        return;
    }
    
    // Get file size
    LARGE_INTEGER size;
    if (!GetFileSizeEx(file_handle_, &size)) {
        DWORD error = GetLastError();
        error_message_ = "Failed to get file size (error " + std::to_string(error) + ")";
        cleanup();
        return;
    }
    file_size_ = static_cast<size_t>(size.QuadPart);
    
    if (file_size_ == 0) {
        error_message_ = "File is empty";
        cleanup();
        return;
    }
    
    // Create file mapping
    mapping_handle_ = CreateFileMappingA(
        file_handle_,
        NULL,
        PAGE_READONLY,
        0,
        0,
        NULL
    );
    
    if (!mapping_handle_) {
        DWORD error = GetLastError();
        error_message_ = "Failed to create file mapping (error " + std::to_string(error) + ")";
        cleanup();
        return;
    }
    
    // Map view of file (zero-copy!)
    mapped_data_ = MapViewOfFile(
        mapping_handle_,
        FILE_MAP_READ,
        0,
        0,
        0
    );
    
    if (!mapped_data_) {
        DWORD error = GetLastError();
        error_message_ = "Failed to map view of file (error " + std::to_string(error) + ")";
        cleanup();
        return;
    }
    
#else
    // Linux/Unix implementation
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        int err = errno;
        error_message_ = "Failed to open file: " + path + " (error " + std::to_string(err) + ")";
        return;
    }
    
    // Get file size
    struct stat st;
    if (fstat(fd_, &st) < 0) {
        int err = errno;
        error_message_ = "Failed to stat file (error " + std::to_string(err) + ")";
        cleanup();
        return;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    
    if (file_size_ == 0) {
        error_message_ = "File is empty";
        cleanup();
        return;
    }
    
    // Memory map
    mapped_data_ = mmap(
        nullptr,
        file_size_,
        PROT_READ,
        MAP_PRIVATE,
        fd_,
        0
    );
    
    if (mapped_data_ == MAP_FAILED) {
        int err = errno;
        mapped_data_ = nullptr;
        error_message_ = "Failed to mmap file (error " + std::to_string(err) + ")";
        cleanup();
        return;
    }
#endif
    
    // Parse header (metadata only)
    if (!parse_header()) {
        cleanup();
        return;
    }
    
    is_valid_ = true;
}

MmapSafetensorsReader::~MmapSafetensorsReader() {
    cleanup();
}

void MmapSafetensorsReader::cleanup() {
#ifdef _WIN32
    if (mapped_data_) {
        UnmapViewOfFile(mapped_data_);
        mapped_data_ = nullptr;
    }
    if (mapping_handle_) {
        CloseHandle(mapping_handle_);
        mapping_handle_ = nullptr;
    }
    if (file_handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle(file_handle_);
        file_handle_ = INVALID_HANDLE_VALUE;
    }
#else
    if (mapped_data_ && mapped_data_ != MAP_FAILED) {
        munmap(mapped_data_, file_size_);
        mapped_data_ = nullptr;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
#endif
    
    tensors_.clear();
}

bool MmapSafetensorsReader::parse_header() {
    if (file_size_ < 8) {
        error_message_ = "File too small (size=" + std::to_string(file_size_) + " bytes, minimum=8)";
        return false;
    }
    
    // Read header size (first 8 bytes - uint64 little-endian)
    uint64_t header_size = 0;
    memcpy(&header_size, mapped_data_, sizeof(uint64_t));
    
    // Validate header size
    const size_t MAX_HEADER_SIZE = 100 * 1024 * 1024;  // 100MB max
    if (header_size > MAX_HEADER_SIZE) {
        error_message_ = "Invalid header size: " + std::to_string(header_size) + 
                         " bytes (max=" + std::to_string(MAX_HEADER_SIZE) + ")";
        return false;
    }
    
    if (header_size > file_size_ - 8) {
        error_message_ = "Invalid header size: " + std::to_string(header_size) + 
                         " bytes (file_size=" + std::to_string(file_size_) + ")";
        return false;
    }
    
    // Header JSON starts at offset 8
    const char* json_start = static_cast<const char*>(mapped_data_) + 8;
    data_offset_ = 8 + header_size;  // Data starts after header
    
    // Parse header JSON - extract tensor metadata
    const char* p = json_start;
    p = skip_whitespace(p);
    
    if (*p != '{') {
        error_message_ = "Invalid JSON header (expected '{')";
        return false;
    }
    
    // Parse each tensor entry
    size_t tensor_count = 0;
    const size_t MAX_TENSORS = 100000;
    
    while (*p && *p != '}' && tensor_count < MAX_TENSORS) {
        p = skip_whitespace(p);
        
        if (*p == '"') {
            // Parse tensor name
            const char* name_start = ++p;
            while (*p && *p != '"') {
                if (*p == '\\' && *(p + 1)) p += 2;
                else p++;
            }
            
            std::string tensor_name(name_start, p - name_start);
            if (*p == '"') p++;
            
            p = skip_whitespace(p);
            if (*p != ':') {
                error_message_ = "Expected ':' after tensor name";
                return false;
            }
            p++;
            p = skip_whitespace(p);
            
            // Parse tensor info object
            if (*p == '{') {
                const char* tensor_start = p;
                int depth = 1;
                p++;
                
                while (*p && depth > 0) {
                    if (*p == '{') depth++;
                    else if (*p == '}') depth--;
                    p++;
                }
                
                const char* value_start = nullptr;
                const char* value_end = nullptr;
                
                // Extract metadata
                TensorMetadata metadata;
                metadata.name = tensor_name;
                
                // Extract dtype
                if (find_json_key_value(tensor_start, "dtype", value_start, value_end)) {
                    std::string dtype_str(value_start + 1, value_end - value_start - 2);  // Remove quotes
                    metadata.dtype = dtype_str;
                } else {
                    metadata.dtype = "F32";  // Default
                }
                
                // Extract shape
                if (find_json_key_value(tensor_start, "shape", value_start, value_end)) {
                    std::string shape_str(value_start, value_end - value_start);
                    parse_json_int_array(shape_str.c_str(), metadata.shape);
                    
                    // Calculate number of elements
                    metadata.num_elements = 1;
                    for (int dim : metadata.shape) {
                        metadata.num_elements *= dim;
                    }
                }
                
                // Extract data_offsets
                if (find_json_key_value(tensor_start, "data_offsets", value_start, value_end)) {
                    std::string offsets_str(value_start, value_end - value_start);
                    
                    // Parse [start, end]
                    const char* op = offsets_str.c_str();
                    op = skip_whitespace(op);
                    if (*op == '[') {
                        op++;
                        uint64_t start_offset = 0, end_offset = 0;
                        op = parse_json_uint64(op, start_offset);
                        op = skip_whitespace(op);
                        if (*op == ',') op++;
                        op = parse_json_uint64(op, end_offset);
                        
                        metadata.offset = static_cast<size_t>(start_offset);
                        metadata.num_bytes = static_cast<size_t>(end_offset - start_offset);
                    }
                }
                
                // Store metadata
                tensors_[tensor_name] = std::move(metadata);
                tensor_count++;
            }
        } else if (*p == ',') {
            p++;
        } else {
            p++;
        }
    }
    
    if (tensor_count == 0) {
        error_message_ = "No tensors found in header";
        return false;
    }
    
    return true;
}

const TensorMetadata* MmapSafetensorsReader::get_tensor_metadata(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return nullptr;
    }
    return &it->second;
}

const void* MmapSafetensorsReader::get_tensor_data(const std::string& name, size_t* out_size) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        if (out_size) *out_size = 0;
        return nullptr;
    }
    
    const TensorMetadata& meta = it->second;
    
    // Calculate absolute offset (8-byte header size + header + data offset)
    size_t abs_offset = data_offset_ + meta.offset;
    
    // Validate offset
    if (abs_offset + meta.num_bytes > file_size_) {
        if (out_size) *out_size = 0;
        return nullptr;
    }
    
    if (out_size) {
        *out_size = meta.num_bytes;
    }
    
    return static_cast<const char*>(mapped_data_) + abs_offset;
}

std::vector<std::string> MmapSafetensorsReader::get_all_keys() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    std::vector<std::string> keys;
    keys.reserve(tensors_.size());
    
    for (const auto& pair : tensors_) {
        keys.push_back(pair.first);
    }
    
    return keys;
}

}  // namespace inference_pio

// ============================================================================
// C API for Python binding
// ============================================================================

extern "C" {

using namespace inference_pio;

MMAP_EXPORT MmapSafetensorsReader* create_mmap_reader(const char* path) {
    if (!path || path[0] == '\0') {
        return nullptr;
    }
    
    try {
        return new (std::nothrow) MmapSafetensorsReader(path);
    } catch (const std::bad_alloc& e) {
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

MMAP_EXPORT void free_mmap_reader(MmapSafetensorsReader* reader) {
    if (!reader) return;
    
    try {
        delete reader;
    } catch (...) {
        // Ignore exceptions in destructor
    }
}

MMAP_EXPORT int mmap_reader_is_valid(MmapSafetensorsReader* reader) {
    return reader && reader->is_valid() ? 1 : 0;
}

MMAP_EXPORT size_t mmap_reader_get_file_size(MmapSafetensorsReader* reader) {
    return reader ? reader->get_file_size() : 0;
}

MMAP_EXPORT size_t mmap_reader_get_num_tensors(MmapSafetensorsReader* reader) {
    return reader ? reader->get_num_tensors() : 0;
}

MMAP_EXPORT const void* mmap_reader_get_tensor_data(
    MmapSafetensorsReader* reader,
    const char* name,
    size_t* size
) {
    if (!reader || !name || name[0] == '\0') {
        if (size) *size = 0;
        return nullptr;
    }
    
    return reader->get_tensor_data(name, size);
}

MMAP_EXPORT int mmap_reader_get_tensor_info(
    MmapSafetensorsReader* reader,
    const char* name,
    int** shape,
    int* ndim,
    char* dtype,
    size_t* data_size
) {
    if (!reader || !name || name[0] == '\0') {
        return -1;
    }
    
    const TensorMetadata* meta = reader->get_tensor_metadata(name);
    if (!meta) {
        return -1;
    }
    
    if (shape) {
        *shape = static_cast<int*>(malloc(meta->shape.size() * sizeof(int)));
        if (*shape) {
            memcpy(*shape, meta->shape.data(), meta->shape.size() * sizeof(int));
        }
    }
    if (ndim) *ndim = static_cast<int>(meta->shape.size());
    if (dtype) {
        strncpy(dtype, meta->dtype.c_str(), 15);
        dtype[15] = '\0';
    }
    if (data_size) *data_size = meta->num_bytes;
    
    return 0;
}

MMAP_EXPORT char** mmap_reader_get_all_keys(
    MmapSafetensorsReader* reader,
    int* count
) {
    if (!reader || !count) {
        if (count) *count = 0;
        return nullptr;
    }
    
    try {
        std::vector<std::string> keys = reader->get_all_keys();
        *count = static_cast<int>(keys.size());
        
        if (keys.empty()) {
            return nullptr;
        }
        
        char** result = static_cast<char**>(malloc(keys.size() * sizeof(char*)));
        if (!result) {
            *count = 0;
            return nullptr;
        }
        
        for (size_t i = 0; i < keys.size(); i++) {
            result[i] = static_cast<char*>(malloc(keys[i].size() + 1));
            if (result[i]) {
                strcpy(result[i], keys[i].c_str());
            } else {
                // Cleanup on failure
                for (size_t j = 0; j < i; j++) {
                    if (result[j]) free(result[j]);
                }
                free(result);
                *count = 0;
                return nullptr;
            }
        }
        
        return result;
    } catch (...) {
        if (count) *count = 0;
        return nullptr;
    }
}

MMAP_EXPORT void free_tensor_keys(char** keys, int count) {
    if (!keys || count <= 0) return;
    
    for (int i = 0; i < count; i++) {
        if (keys[i]) free(keys[i]);
    }
    free(keys);
}

MMAP_EXPORT const char* mmap_reader_get_error(MmapSafetensorsReader* reader) {
    return reader ? reader->get_error().c_str() : "Invalid reader";
}

MMAP_EXPORT const char* get_mmap_safetensors_version() {
    return "1.0.0";
}

}  // extern "C"
