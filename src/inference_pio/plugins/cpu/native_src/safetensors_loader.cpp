/**
 * =============================================================================
 * SAFETENSORS LOADER - C++ IMPLEMENTATION
 * =============================================================================
 *
 * Modern C++ implementation of SafeTensors file format loader.
 * Features:
 * - RAII file handling
 * - Memory-mapped file support
 * - BF16/F16 to FP32 conversion
 * - Thread-safe context-based API
 * - Exception safety
 */

#ifndef SAFETENSORS_LOADER_CPP_H
#define SAFETENSORS_LOADER_CPP_H

#include <vector>
#include <string>
#include <memory>
#include <fstream>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

#ifdef _WIN32
    #include <windows.h>
    #define EXPORT_CPP __declspec(dllexport)
#else
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <fcntl.h>
    #include <unistd.h>
    #define EXPORT_CPP __attribute__((visibility("default")))
#endif

namespace inference_pio {

// ============================================================================
// Type Conversions
// ============================================================================

/**
 * Convert BF16 (Brain Floating Point) to FP32.
 * BF16: 1 sign bit, 8 exponent bits, 7 mantissa bits
 * FP32: 1 sign bit, 8 exponent bits, 23 mantissa bits
 */
inline float bf16_to_float(uint16_t bf16) {
    uint32_t result = static_cast<uint32_t>(bf16) << 16;
    float f;
    std::memcpy(&f, &result, sizeof(float));
    return f;
}

/**
 * Convert FP16 (IEEE 754 half precision) to FP32.
 */
inline float fp16_to_float(uint16_t h) {
    uint32_t s = (h >> 15) & 0x1;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t f;
    
    if (e == 0) {
        if (m == 0) {
            f = s << 31;
        } else {
            while (!(m & 0x400)) {
                m <<= 1;
                e--;
            }
            e++;
            m &= ~0x400;
            f = (s << 31) | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        if (m == 0) {
            f = (s << 31) | 0x7F800000;
        } else {
            f = (s << 31) | 0x7F800000 | (m << 13);
        }
    } else {
        f = (s << 31) | ((e + 112) << 23) | (m << 13);
    }
    
    float result;
    std::memcpy(&result, &f, sizeof(float));
    return result;
}

/**
 * Convert FP32 to BF16.
 */
inline uint16_t float_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return static_cast<uint16_t>(u >> 16);
}

// ============================================================================
// Tensor Info Structure
// ============================================================================

/**
 * Information about a tensor in the SafeTensors file.
 */
struct TensorInfo {
    std::string name;
    std::vector<int> shape;
    std::string dtype;
    int64_t data_offsets[2];  // [start, end]
    
    int64_t size() const {
        int64_t s = 1;
        for (int dim : shape) s *= dim;
        return s;
    }
    
    int64_t byte_size() const {
        return data_offsets[1] - data_offsets[0];
    }
};

// ============================================================================
// SafeTensors Context Class
// ============================================================================

/**
 * SafeTensors file loader context.
 * 
 * RAII-based file handling with memory-mapped file support.
 * Thread-safe for concurrent reads from different contexts.
 */
class EXPORT_CPP SafetensorsContext {
public:
    /**
     * Open a SafeTensors file.
     * 
     * @param filepath Path to the .safetensors file
     */
    explicit SafetensorsContext(const std::string& filepath)
        : filepath_(filepath), is_closed_(false) {
        
        #ifdef _WIN32
            hFile_ = INVALID_HANDLE_VALUE;
            hMap_ = NULL;
            mmap_addr_ = nullptr;
            mmap_size_ = 0;
        #else
            fd_ = -1;
            mmap_addr_ = nullptr;
            mmap_size_ = 0;
        #endif
        
        file_ = nullptr;
        header_size_ = 0;
        
        open_file(filepath);
    }
    
    ~SafetensorsContext() {
        close();
    }
    
    // Non-copyable
    SafetensorsContext(const SafetensorsContext&) = delete;
    SafetensorsContext& operator=(const SafetensorsContext&) = delete;
    
    // Movable
    SafetensorsContext(SafetensorsContext&& other) noexcept
        : filepath_(std::move(other.filepath_)),
          file_(other.file_),
          header_json_(std::move(other.header_json_)),
          header_size_(other.header_size_),
          is_closed_(other.is_closed_),
          tensors_(std::move(other.tensors_)) {
        
        #ifdef _WIN32
            hFile_ = other.hFile_;
            hMap_ = other.hMap_;
            mmap_addr_ = other.mmap_addr_;
            mmap_size_ = other.mmap_size_;
            other.hFile_ = INVALID_HANDLE_VALUE;
            other.hMap_ = NULL;
            other.mmap_addr_ = nullptr;
            other.mmap_size_ = 0;
        #else
            fd_ = other.fd_;
            mmap_addr_ = other.mmap_addr_;
            mmap_size_ = other.mmap_size_;
            other.fd_ = -1;
            other.mmap_addr_ = nullptr;
            other.mmap_size_ = 0;
        #endif
        
        other.file_ = nullptr;
        other.header_size_ = 0;
        other.is_closed_ = true;
    }
    
    /**
     * Check if the file is open.
     */
    bool is_open() const {
        return !is_closed_ && file_ != nullptr;
    }
    
    /**
     * Get tensor info by name.
     */
    const TensorInfo* get_tensor_info(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it != tensors_.end()) ? &it->second : nullptr;
    }
    
    /**
     * Get all tensor names.
     */
    std::vector<std::string> get_tensor_names() const {
        std::vector<std::string> names;
        names.reserve(tensors_.size());
        for (const auto& pair : tensors_) {
            names.push_back(pair.first);
        }
        return names;
    }
    
    /**
     * Load tensor data into buffer.
     * 
     * @param name Tensor name
     * @param buffer Output buffer (must be large enough)
     * @param size Number of elements to load
     * @return true if successful
     */
    bool load_tensor_data(const std::string& name, float* buffer, int64_t size) {
        if (is_closed_ || !file_) return false;
        
        auto it = tensors_.find(name);
        if (it == tensors_.end()) return false;
        
        const TensorInfo& info = it->second;
        
        int64_t data_start = 8 + header_size_ + info.data_offsets[0];
        int64_t bytes = info.byte_size();
        
        #ifdef _WIN32
            if (mmap_addr_) {
                if (data_start + bytes > static_cast<int64_t>(mmap_size_)) {
                    return false;
                }
                const uint8_t* ptr = static_cast<const uint8_t*>(mmap_addr_) + data_start;
                return convert_to_float(ptr, bytes, buffer, size, info.dtype);
            }
        #else
            if (mmap_addr_) {
                if (data_start + bytes > static_cast<int64_t>(mmap_size_)) {
                    return false;
                }
                const uint8_t* ptr = static_cast<const uint8_t*>(mmap_addr_) + data_start;
                return convert_to_float(ptr, bytes, buffer, size, info.dtype);
            }
        #endif
        
        // Fallback to fread
        #ifdef _WIN32
            _fseeki64(file_, data_start, SEEK_SET);
        #else
            fseeko(file_, data_start, SEEK_SET);
        #endif
        
        if (info.dtype == "F32") {
            return std::fread(buffer, sizeof(float), size, file_) == static_cast<size_t>(size);
        } else if (info.dtype == "BF16") {
            std::vector<uint16_t> temp(size);
            if (std::fread(temp.data(), sizeof(uint16_t), size, file_) != static_cast<size_t>(size)) {
                return false;
            }
            for (int64_t i = 0; i < size; ++i) {
                buffer[i] = bf16_to_float(temp[i]);
            }
            return true;
        } else if (info.dtype == "F16") {
            std::vector<uint16_t> temp(size);
            if (std::fread(temp.data(), sizeof(uint16_t), size, file_) != static_cast<size_t>(size)) {
                return false;
            }
            for (int64_t i = 0; i < size; ++i) {
                buffer[i] = fp16_to_float(temp[i]);
            }
            return true;
        }
        
        return false;
    }
    
    /**
     * Load tensor data as raw bytes.
     */
    bool load_tensor_raw(const std::string& name, void* buffer, int64_t size) {
        if (is_closed_ || !file_) return false;
        
        auto it = tensors_.find(name);
        if (it == tensors_.end()) return false;
        
        const TensorInfo& info = it->second;
        int64_t data_start = 8 + header_size_ + info.data_offsets[0];
        
        #ifdef _WIN32
            if (mmap_addr_) {
                if (data_start + size > static_cast<int64_t>(mmap_size_)) {
                    return false;
                }
                const uint8_t* ptr = static_cast<const uint8_t*>(mmap_addr_) + data_start;
                std::memcpy(buffer, ptr, size);
                return true;
            }
        #else
            if (mmap_addr_) {
                if (data_start + size > static_cast<int64_t>(mmap_size_)) {
                    return false;
                }
                const uint8_t* ptr = static_cast<const uint8_t*>(mmap_addr_) + data_start;
                std::memcpy(buffer, ptr, size);
                return true;
            }
        #endif
        
        #ifdef _WIN32
            _fseeki64(file_, data_start, SEEK_SET);
        #else
            fseeko(file_, data_start, SEEK_SET);
        #endif
        
        return std::fread(buffer, 1, size, file_) == static_cast<size_t>(size);
    }
    
    /**
     * Close the file and release resources.
     */
    void close() {
        if (is_closed_) return;
        is_closed_ = true;
        
        if (file_) {
            std::fclose(file_);
            file_ = nullptr;
        }
        
        header_json_.clear();
        
        #ifdef _WIN32
            if (mmap_addr_) {
                UnmapViewOfFile(mmap_addr_);
                mmap_addr_ = nullptr;
            }
            if (hMap_) {
                CloseHandle(hMap_);
                hMap_ = NULL;
            }
            if (hFile_ != INVALID_HANDLE_VALUE) {
                CloseHandle(hFile_);
                hFile_ = INVALID_HANDLE_VALUE;
            }
        #else
            if (mmap_addr_ && mmap_addr_ != MAP_FAILED) {
                munmap(mmap_addr_, mmap_size_);
                mmap_addr_ = nullptr;
            }
            if (fd_ != -1) {
                close(fd_);
                fd_ = -1;
            }
        #endif
    }
    
private:
    void open_file(const std::string& filepath) {
        #ifdef _WIN32
            file_ = std::fopen(filepath.c_str(), "rb");
            if (!file_) {
                throw std::runtime_errorr("Failed to open file: " + filepath);
            }
            
            // Read header size (8 bytes)
            if (std::fread(&header_size_, 8, 1, file_) != 1) {
                close();
                throw std::runtime_errorr("Failed to read header size");
            }
            
            // Read header JSON
            header_json_.resize(header_size_ + 1);
            if (std::fread(&header_json_[0], 1, header_size_, file_) != header_size_) {
                close();
                throw std::runtime_errorr("Failed to read header");
            }
            header_json_[header_size_] = '\0';
            
            // Memory map for faster access
            hFile_ = CreateFileA(filepath.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (hFile_ != INVALID_HANDLE_VALUE) {
                DWORD high = 0;
                DWORD low = GetFileSize(hFile_, &high);
                mmap_size_ = static_cast<size_t>(high) << 32 | low;
                
                hMap_ = CreateFileMappingA(hFile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
                if (hMap_) {
                    mmap_addr_ = MapViewOfFile(hMap_, FILE_MAP_READ, 0, 0, 0);
                    if (!mmap_addr_) {
                        CloseHandle(hMap_);
                        hMap_ = NULL;
                        CloseHandle(hFile_);
                        hFile_ = INVALID_HANDLE_VALUE;
                    }
                } else {
                    CloseHandle(hFile_);
                    hFile_ = INVALID_HANDLE_VALUE;
                }
            }
        #else
            file_ = std::fopen(filepath.c_str(), "rb");
            if (!file_) {
                throw std::runtime_errorr("Failed to open file: " + filepath);
            }
            
            // Read header size
            if (std::fread(&header_size_, 8, 1, file_) != 1) {
                close();
                throw std::runtime_errorr("Failed to read header size");
            }
            
            // Read header JSON
            header_json_.resize(header_size_ + 1);
            if (std::fread(&header_json_[0], 1, header_size_, file_) != header_size_) {
                close();
                throw std::runtime_errorr("Failed to read header");
            }
            header_json_[header_size_] = '\0';
            
            // Memory map
            fd_ = open(filepath.c_str(), O_RDONLY);
            if (fd_ != -1) {
                struct stat sb;
                if (fstat(fd_, &sb) != -1) {
                    mmap_size_ = sb.st_size;
                    mmap_addr_ = mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
                    if (mmap_addr_ == MAP_FAILED) {
                        mmap_addr_ = nullptr;
                        close(fd_);
                        fd_ = -1;
                    }
                } else {
                    close(fd_);
                    fd_ = -1;
                }
            }
        #endif
        
        // Parse header
        parse_header();
    }
    
    void parse_header() {
        // Simple JSON parsing for SafeTensors header
        // Format: {"tensor_name": {"dtype": "F32", "shape": [dim1, dim2], "data_offsets": [start, end]}, ...}
        
        const std::string& json = header_json_;
        size_t pos = 0;
        
        while (pos < json.size()) {
            // Find tensor name
            size_t name_start = json.find('"', pos);
            if (name_start == std::string::npos) break;
            name_start++;
            
            size_t name_end = json.find('"', name_start);
            if (name_end == std::string::npos) break;
            
            std::string name = json.substr(name_start, name_end - name_start);
            pos = name_end + 1;
            
            // Find dtype
            size_t dtype_pos = json.find("\"dtype\"", pos);
            if (dtype_pos == std::string::npos) break;
            
            size_t dtype_start = json.find('"', dtype_pos + 7) + 1;
            size_t dtype_end = json.find('"', dtype_start);
            std::string dtype = json.substr(dtype_start, dtype_end - dtype_start);
            
            // Find shape
            size_t shape_pos = json.find("\"shape\"", pos);
            if (shape_pos == std::string::npos) break;
            
            size_t shape_start = json.find('[', shape_pos) + 1;
            size_t shape_end = json.find(']', shape_start);
            std::string shape_str = json.substr(shape_start, shape_end - shape_start);
            
            std::vector<int> shape;
            size_t shape_pos_inner = 0;
            while (shape_pos_inner < shape_str.size()) {
                size_t num_start = shape_str.find_first_of("-0123456789", shape_pos_inner);
                if (num_start == std::string::npos) break;
                size_t num_end = shape_str.find_first_not_of("-0123456789", num_start);
                if (num_end == std::string::npos) num_end = shape_str.size();
                shape.push_back(std::stoi(shape_str.substr(num_start, num_end - num_start)));
                shape_pos_inner = num_end + 1;
            }
            
            // Find data_offsets
            size_t offsets_pos = json.find("\"data_offsets\"", pos);
            if (offsets_pos == std::string::npos) break;
            
            size_t offsets_start = json.find('[', offsets_pos) + 1;
            size_t offsets_end = json.find(']', offsets_start);
            std::string offsets_str = json.substr(offsets_start, offsets_end - offsets_start);
            
            size_t comma = offsets_str.find(',');
            int64_t offset_start = std::stoll(offsets_str.substr(0, comma));
            int64_t offset_end = std::stoll(offsets_str.substr(comma + 1));
            
            // Store tensor info
            TensorInfo info;
            info.name = name;
            info.shape = shape;
            info.dtype = dtype;
            info.data_offsets[0] = offset_start;
            info.data_offsets[1] = offset_end;
            
            tensors_[name] = info;
            
            pos = offsets_end + 1;
        }
    }
    
    bool convert_to_float(const uint8_t* ptr, int64_t bytes, float* buffer, 
                          int64_t size, const std::string& dtype) {
        if (dtype == "F32" && bytes == size * static_cast<int64_t>(sizeof(float))) {
            std::memcpy(buffer, ptr, bytes);
            return true;
        } else if (dtype == "BF16" && bytes == size * static_cast<int64_t>(sizeof(uint16_t))) {
            const uint16_t* temp = reinterpret_cast<const uint16_t*>(ptr);
            for (int64_t i = 0; i < size; ++i) {
                buffer[i] = bf16_to_float(temp[i]);
            }
            return true;
        } else if (dtype == "F16" && bytes == size * static_cast<int64_t>(sizeof(uint16_t))) {
            const uint16_t* temp = reinterpret_cast<const uint16_t*>(ptr);
            for (int64_t i = 0; i < size; ++i) {
                buffer[i] = fp16_to_float(temp[i]);
            }
            return true;
        }
        return false;
    }
    
    std::string filepath_;
    FILE* file_;
    std::string header_json_;
    uint64_t header_size_;
    bool is_closed_;
    std::unordered_map<std::string, TensorInfo> tensors_;
    
    #ifdef _WIN32
        HANDLE hFile_;
        HANDLE hMap_;
        void* mmap_addr_;
        size_t mmap_size_;
    #else
        int fd_;
        void* mmap_addr_;
        size_t mmap_size_;
    #endif
};

// ============================================================================
// Convenience Functions
// ============================================================================

/**
 * Load a tensor from a SafeTensors file.
 */
EXPORT_CPP bool load_safetensors_tensor(
    const std::string& filepath,
    const std::string& tensor_name,
    std::vector<float>& output,
    std::vector<int>& shape) {
    
    try {
        SafetensorsContext ctx(filepath);
        
        const TensorInfo* info = ctx.get_tensor_info(tensor_name);
        if (!info) return false;
        
        shape = info->shape;
        output.resize(info->size());
        
        return ctx.load_tensor_data(tensor_name, output.data(), info->size());
    } catch (...) {
        return false;
    }
}

/**
 * Get all tensor names from a SafeTensors file.
 */
EXPORT_CPP std::vector<std::string> get_safetensors_tensor_names(
    const std::string& filepath) {
    
    SafetensorsContext ctx(filepath);
    return ctx.get_tensor_names();
}

}  // namespace inference_pio

#endif  // SAFETENSORS_LOADER_CPP_H
