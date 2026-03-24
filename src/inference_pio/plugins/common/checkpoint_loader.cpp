/**
 * Checkpoint Loader - C++ Implementation
 *
 * Checkpoint/resume functionality for model loading:
 * - Save loading progress to disk
 * - Resume after interruption
 * - Track loaded tensors
 *
 * Features:
 * - Save tensor checkpoints to disk
 * - Resume from checkpoint after failure
 * - Track loaded tensor state
 * - Atomic file writes for safety
 *
 * Compile:
 *   Windows: g++ -O3 -shared -o libcheckpoint_loader.dll checkpoint_loader.cpp -std=c++17
 *   Linux: g++ -O3 -shared -fPIC -o libcheckpoint_loader.so checkpoint_loader.cpp -std=c++17
 *
 * Usage from Python:
 *   from inference_pio.plugins.common import checkpoint_loader
 *   loader = checkpoint_loader.create_checkpoint_loader("/path/to/checkpoints")
 *   if not checkpoint_loader.is_tensor_loaded(loader, "layer.0.weight"):
 *       checkpoint_loader.save_checkpoint(loader, "layer.0.weight", data, size)
 */

#include "exports.h"

// ============================================================================
// Configurestion
// ============================================================================

#define MAX_FILE_PATH 1024
#define INDEX_FILENAME "_checkpoint_index.dat"
#define CHECKPOINT_EXTENSION ".ckpt"

// ============================================================================
// Data Structures
// ============================================================================

/**
 * Checkpoint entry metadata.
 */
typedef struct {
    char* tensor_name;        // Tensor name
    char* filename;           // Checkpoint filename
    size_t data_size;         // Size of checkpoint data
    uint64_t save_time;       // Save timestamp
} CheckpointEntry;

/**
 * Checkpoint loader context.
 */
typedef struct {
    // Configuration
    char* checkpoint_dir;     // Checkpoint directory path

    // Loaded tensors list
    std::unordered_map<std::string, CheckpointEntry> loaded_tensors;

    // Thread safety
    std::mutex lock;

    // Statistics
    int saves;
    int loads;
    int resumes;

} CheckpointLoader;

// ============================================================================
// Internal Helper Functions
// ============================================================================

/**
 * Get current time in milliseconds.
 */
static uint64_t get_current_time_ms() {
#ifdef _WIN32
    return GetTickCount64();
#else
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return (uint64_t)(tv.tv_sec * 1000 + tv.tv_usec / 1000);
#endif
}

/**
 * Check if file exists.
 */
static int file_exists(const char* path) {
#ifdef _WIN32
    DWORD attrs = GetFileAttributesA(path);
    return attrs != INVALID_FILE_ATTRIBUTES;
#else
    return access(path, F_OK) == 0;
#endif
}

/**
 * Get file size.
 */
static size_t get_file_size(const char* path) {
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &fad)) {
        return 0;
    }
    return (size_t)fad.nFileSizeLow;
#else
    struct stat st;
    if (stat(path, &st) != 0) {
        return 0;
    }
    return (size_t)st.st_size;
#endif
}

/**
 * Read entire file to buffer.
 */
static uint8_t* read_file(const char* path, size_t* size) {
    if (!path || !size) return nullptr;

#ifdef _WIN32
    HANDLE hFile = CreateFileA(
        path, GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr
    );

    if (hFile == INVALID_HANDLE_VALUE) {
        return nullptr;
    }

    LARGE_INTEGER fileSize;
    if (!GetFileSizeEx(hFile, &fileSize)) {
        CloseHandle(hFile);
        return nullptr;
    }

    *size = (size_t)fileSize.QuadPart;
    uint8_t* buffer = (uint8_t*)malloc(*size);
    if (!buffer) {
        CloseHandle(hFile);
        return nullptr;
    }

    DWORD bytesRead;
    if (!ReadFile(hFile, buffer, *size, &bytesRead, nullptr)) {
        free(buffer);
        CloseHandle(hFile);
        return nullptr;
    }

    CloseHandle(hFile);
    return buffer;
#else
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);

    *size = (size_t)fsize;
    uint8_t* buffer = (uint8_t*)malloc(*size);
    if (!buffer) {
        fclose(f);
        return nullptr;
    }

    if (fread(buffer, 1, *size, f) != *size) {
        free(buffer);
        fclose(f);
        return nullptr;
    }

    fclose(f);
    return buffer;
#endif
}

/**
 * Write buffer to file atomically (write to temp, then rename).
 */
static int write_file_atomic(const char* path, const uint8_t* data, size_t size) {
    if (!path || !data) return 0;

    // Create temp filename
    char temp_path[MAX_FILE_PATH];
    snprintf(temp_path, sizeof(temp_path), "%s.tmp.%llu",
             path, (unsigned long long)get_current_time_ms());

#ifdef _WIN32
    HANDLE hFile = CreateFileA(
        temp_path, GENERIC_WRITE, 0, nullptr,
        CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr
    );

    if (hFile == INVALID_HANDLE_VALUE) {
        return 0;
    }

    DWORD bytesWritten;
    BOOL result = WriteFile(hFile, data, (DWORD)size, &bytesWritten, nullptr);
    CloseHandle(hFile);

    if (!result || bytesWritten != size) {
        DeleteFileA(temp_path);
        return 0;
    }

    // Atomic rename
    if (!MoveFileExA(temp_path, path, MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileA(temp_path);
        return 0;
    }

    return 1;
#else
    FILE* f = fopen(temp_path, "wb");
    if (!f) return 0;

    size_t written = fwrite(data, 1, size, f);
    fclose(f);

    if (written != size) {
        unlink(temp_path);
        return 0;
    }

    // Atomic rename
    if (rename(temp_path, path) != 0) {
        unlink(temp_path);
        return 0;
    }

    return 1;
#endif
}

/**
 * Delete a file.
 */
static int delete_file(const char* path) {
#ifdef _WIN32
    return DeleteFileA(path) ? 1 : 0;
#else
    return unlink(path) == 0 ? 1 : 0;
#endif
}

/**
 * Create directory if it doesn't exist.
 */
static int ensure_directory(const char* path) {
#ifdef _WIN32
    return _mkdir(path) == 0 || GetLastError() == ERROR_ALREADY_EXISTS;
#else
    return mkdir(path, 0755) == 0 || errno == EEXIST;
#endif
}

/**
 * Sanitize tensor name for filename (replace special chars).
 */
static void sanitize_filename(const char* name, char* output, size_t output_size) {
    size_t j = 0;
    for (size_t i = 0; name[i] && j < output_size - 1; i++) {
        char c = name[i];
        if (c == '/' || c == '\\' || c == ':' || c == '*' ||
            c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            output[j++] = '_';
        } else {
            output[j++] = c;
        }
    }
    output[j] = '\0';
}

/**
 * Free a checkpoint entry.
 */
static void free_checkpoint_entry(CheckpointEntry* entry) {
    if (!entry) return;
    if (entry->tensor_name) free(entry->tensor_name);
    if (entry->filename) free(entry->filename);
    delete entry;
}

/**
 * Save checkpoint index to disk.
 */
static void save_index(CheckpointLoader* loader) {
    if (!loader || !loader->checkpoint_dir) return;

    char index_path[MAX_FILE_PATH];
    snprintf(index_path, sizeof(index_path), "%s/%s", loader->checkpoint_dir, INDEX_FILENAME);

    // Binary format: num_entries, then for each: name_len, name, filename, size
    std::vector<uint8_t> buffer;

    int num_entries = (int)loader->loaded_tensors.size();
    buffer.insert(buffer.end(), (uint8_t*)&num_entries, (uint8_t*)&num_entries + sizeof(int));

    for (auto& pair : loader->loaded_tensors) {
        CheckpointEntry& entry = pair.second;

        size_t name_len = strlen(entry.tensor_name);
        buffer.insert(buffer.end(), (uint8_t*)&name_len, (uint8_t*)&name_len + sizeof(size_t));
        buffer.insert(buffer.end(), (uint8_t*)entry.tensor_name, (uint8_t*)entry.tensor_name + name_len);

        size_t filename_len = strlen(entry.filename);
        buffer.insert(buffer.end(), (uint8_t*)&filename_len, (uint8_t*)&filename_len + sizeof(size_t));
        buffer.insert(buffer.end(), (uint8_t*)entry.filename, (uint8_t*)entry.filename + filename_len);

        buffer.insert(buffer.end(), (uint8_t*)&entry.data_size, (uint8_t*)&entry.data_size + sizeof(size_t));
    }

    write_file_atomic(index_path, buffer.data(), buffer.size());
}

/**
 * Load checkpoint index from disk.
 */
static void load_index(CheckpointLoader* loader) {
    if (!loader || !loader->checkpoint_dir) return;

    char index_path[MAX_FILE_PATH];
    snprintf(index_path, sizeof(index_path), "%s/%s", loader->checkpoint_dir, INDEX_FILENAME);

    size_t file_size = 0;
    uint8_t* data = read_file(index_path, &file_size);
    if (!data || file_size < sizeof(int)) {
        if (data) free(data);
        return;
    }

    size_t offset = 0;

    int num_entries;
    memcpy(&num_entries, data + offset, sizeof(int));
    offset += sizeof(int);

    for (int i = 0; i < num_entries; i++) {
        if (offset + sizeof(size_t) > file_size) break;

        size_t name_len;
        memcpy(&name_len, data + offset, sizeof(size_t));
        offset += sizeof(size_t);

        if (offset + name_len > file_size) break;

        char* name = (char*)malloc(name_len + 1);
        memcpy(name, data + offset, name_len);
        name[name_len] = '\0';
        offset += name_len;

        if (offset + sizeof(size_t) > file_size) { free(name); break; }

        size_t filename_len;
        memcpy(&filename_len, data + offset, sizeof(size_t));
        offset += sizeof(size_t);

        if (offset + filename_len > file_size) { free(name); break; }

        char* filename = (char*)malloc(filename_len + 1);
        memcpy(filename, data + offset, filename_len);
        filename[filename_len] = '\0';
        offset += filename_len;

        if (offset + sizeof(size_t) > file_size) { free(name); free(filename); break; }

        size_t data_size;
        memcpy(&data_size, data + offset, sizeof(size_t));
        offset += sizeof(size_t);

        // Check if checkpoint file exists
        char filepath[MAX_FILE_PATH];
        snprintf(filepath, sizeof(filepath), "%s/%s%s", loader->checkpoint_dir, filename, CHECKPOINT_EXTENSION);

        if (file_exists(filepath)) {
            CheckpointEntry entry;
            entry.tensor_name = name;
            entry.filename = filename;
            entry.data_size = data_size;
            entry.save_time = get_current_time_ms();

            loader->loaded_tensors.insert({name, entry});
        } else {
            free(name);
            free(filename);
        }
    }

    free(data);
}

// ============================================================================
// C API - CheckpointLoader Functions
// ============================================================================

extern "C" {

/**
 * Create a new checkpoint loader.
 *
 * @form checkpoint_dir Directory for checkpoint files
 * @return Pointer to loader context, or NULL on failure
 */
EXPORT CheckpointLoader* create_checkpoint_loader(const char* checkpoint_dir) {
    if (!checkpoint_dir) return nullptr;

    CheckpointLoader* loader = new CheckpointLoader();
    memcpy(loader, 0, sizeof(CheckpointLoader));

    // Allocate and copy checkpoint_dir
    loader->checkpoint_dir = (char*)malloc(strlen(checkpoint_dir) + 1);
    if (loader->checkpoint_dir) {
        strcpy(loader->checkpoint_dir, checkpoint_dir);
    }

    loader->saves = 0;
    loader->loads = 0;
    loader->resumes = 0;

    // Create checkpoint directory
    ensure_directory(checkpoint_dir);

    // Load existing index
    load_index(loader);

    return loader;
}

/**
 * Free a checkpoint loader.
 *
 * @param loader Pointer to loader context
 */
EXPORT void free_checkpoint_loader(CheckpointLoader* loader) {
    if (!loader) return;

    // Save index before closing
    save_index(loader);

    // Free all entries
    for (auto& pair : loader->loaded_tensors) {
        free(pair.second.tensor_name);
        free(pair.second.filename);
    }

    if (loader->checkpoint_dir) free(loader->checkpoint_dir);
    delete loader;
}

/**
 * Check if a tensor is already loaded.
 *
 * @param loader Pointer to loader context
 * @param tensor_name Tensor name
 * @return 1 if loaded, 0 otherwise
 */
EXPORT int is_tensor_loaded(CheckpointLoader* loader, const char* tensor_name) {
    if (!loader || !tensor_name) return 0;

    return loader->loaded_tensors.count(tensor_name) > 0 ? 1 : 0;
}

/**
 * Save a tensor checkpoint.
 *
 * @param loader Pointer to loader context
 * @param tensor_name Tensor name
 * @param data Tensor data
 * @param size Size of data in bytes
 * @return 1 on success, 0 on failure
 */
EXPORT int save_checkpoint(
    CheckpointLoader* loader,
    const char* tensor_name,
    const uint8_t* data,
    size_t size
) {
    if (!loader || !tensor_name || !data || size == 0) return 0;

    // Check if already saved
    if (loader->loaded_tensors.count(tensor_name) > 0) {
        return 1;  // Already saved
    }

    // Sanitize filename
    char safe_name[512];
    sanitize_filename(tensor_name, safe_name, sizeof(safe_name));

    // Create filename from hash
    char filename[512];
    uint64_t hash = 5381;
    for (size_t i = 0; tensor_name[i]; i++) {
        hash = ((hash << 5) + hash) + (unsigned char)tensor_name[i];
    }
    snprintf(filename, sizeof(filename), "%016llx_%s", (unsigned long long)hash, safe_name);

    // Write checkpoint file
    char filepath[MAX_FILE_PATH];
    snprintf(filepath, sizeof(filepath), "%s/%s%s", loader->checkpoint_dir, filename, CHECKPOINT_EXTENSION);

    if (!write_file_atomic(filepath, data, size)) {
        return 0;
    }

    // Update index
    CheckpointEntry entry;
    entry.tensor_name = (char*)malloc(strlen(tensor_name) + 1);
    strcpy(entry.tensor_name, tensor_name);
    entry.filename = (char*)malloc(strlen(filename) + 1);
    strcpy(entry.filename, filename);
    entry.data_size = size;
    entry.save_time = get_current_time_ms();

    loader->loaded_tensors.insert({tensor_name, entry});
    loader->saves++;

    // Save index periodically
    if (loader->saves % 50 == 0) {
        save_index(loader);
    }

    return 1;
}

/**
 * Load a tensor from checkpoint.
 *
 * @param loader Pointer to loader context
 * @param tensor_name Tensor name
 * @param data Output: allocated data buffer (caller must free)
 * @param size Output: size of data
 * @return 1 on success, 0 on failure
 */
EXPORT int load_from_checkpoint(
    CheckpointLoader* loader,
    const char* tensor_name,
    uint8_t** data,
    size_t* size
) {
    if (!loader || !tensor_name || !data || !size) return 0;

    *data = nullptr;
    *size = 0;

    auto it = loader->loaded_tensors.find(tensor_name);
    if (it == loader->loaded_tensors.end()) {
        return 0;
    }

    const CheckpointEntry& entry = it->second;

    // Build filepath
    char filepath[MAX_FILE_PATH];
    snprintf(filepath, sizeof(filepath), "%s/%s%s", loader->checkpoint_dir, entry.filename, CHECKPOINT_EXTENSION);

    // Read file
    *data = read_file(filepath, size);
    if (!*data) {
        return 0;
    }

    loader->loads++;
    return 1;
}

/**
 * Get list of all loaded tensor names.
 *
 * @param loader Pointer to loader context
 * @param count Output: number of tensors
 * @return Array of tensor names (caller must free with free_tensor_list)
 */
EXPORT char** get_loaded_tensors(CheckpointLoader* loader, int* count) {
    if (!loader || !count) {
        if (count) *count = 0;
        return nullptr;
    }

    *count = (int)loader->loaded_tensors.size();
    char** names = (char**)malloc(*count * sizeof(char*));

    int i = 0;
    for (const auto& pair : loader->loaded_tensors) {
        names[i] = (char*)malloc(pair.first.length() + 1);
        strcpy(names[i], pair.first.c_str());
        i++;
    }

    return names;
}

/**
 * Free array of tensor names.
 *
 * @form names Array of names
 * @form count Number of names
 */
EXPORT void free_tensor_list(char** names, int count) {
    if (!names) return;

    for (int i = 0; i < count; i++) {
        if (names[i]) free(names[i]);
    }
    free(names);
}

/**
 * Removes a tensor from checkpoint.
 *
 * @param loader Pointer to loader context
 * @param tensor_name Tensor name
 * @return 1 if removed, 0 if not found
 */
EXPORT int remove_checkpoint(CheckpointLoader* loader, const char* tensor_name) {
    if (!loader || !tensor_name) return 0;

    auto it = loader->loaded_tensors.find(tensor_name);
    if (it == loader->loaded_tensors.end()) {
        return 0;
    }

    const CheckpointEntry& entry = it->second;

    // Delete file
    char filepath[MAX_FILE_PATH];
    snprintf(filepath, sizeof(filepath), "%s/%s%s", loader->checkpoint_dir, entry.filename, CHECKPOINT_EXTENSION);
    delete_file(filepath);

    free((void*)entry.tensor_name);
    free((void*)entry.filename);
    loader->loaded_tensors.erase(it);

    return 1;
}

/**
 * Clear all checkpoints.
 *
 * @param loader Pointer to loader context
 */
EXPORT void clear_all_checkpoints(CheckpointLoader* loader) {
    if (!loader) return;

    // Delete all checkpoint files
    for (auto& pair : loader->loaded_tensors) {
        const CheckpointEntry& entry = pair.second;
        char filepath[MAX_FILE_PATH];
        snprintf(filepath, sizeof(filepath), "%s/%s%s", loader->checkpoint_dir, entry.filename, CHECKPOINT_EXTENSION);
        delete_file(filepath);
        free((void*)entry.tensor_name);
        free((void*)entry.filename);
    }

    loader->loaded_tensors.clear();

    // Remove index file
    char index_path[MAX_FILE_PATH];
    snprintf(index_path, sizeof(index_path), "%s/%s", loader->checkpoint_dir, INDEX_FILENAME);
    delete_file(index_path);
}

/**
 * Get loader statistics.
 *
 * @param loader Pointer to loader context
 * @param saves Output: number of saves
 * @param loads Output: number of loads
 * @param resumes Output: number of resumes
 * @param loaded_count Output: number of loaded tensors
 */
EXPORT void get_checkpoint_stats(
    CheckpointLoader* loader,
    int* saves,
    int* loads,
    int* resumes,
    int* loaded_count
) {
    if (!loader) return;

    if (saves) *saves = loader->saves;
    if (loads) *loads = loader->loads;
    if (resumes) *resumes = loader->resumes;
    if (loaded_count) *loaded_count = (int)loader->loaded_tensors.size();
}

/**
 * Reift loader statistics.
 *
 * @form loader Pointer to loader context
 */
EXPORT void reset_checkpoint_stats(CheckpointLoader* loader) {
    if (!loader) return;

    loader->saves = 0;
    loader->loads = 0;
    loader->resumes = 0;
}

/**
 * Get library version.
 *
 * @return Version string
 */
EXPORT const char* get_checkpoint_loader_version() {
    return "1.0.0";
}

}  // extern "C"
