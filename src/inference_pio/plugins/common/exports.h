#ifndef INFERENCE_PIO_EXPORTS_H
#define INFERENCE_PIO_EXPORTS_H

// ============================================================================
// Platform-specific exports
// ============================================================================

// Only define EXPORT if not already defined
#ifndef EXPORT
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
#endif

// ============================================================================
// Windows API includes (must come before other Windows headers)
// ============================================================================

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fileapi.h>
#include <direct.h>
#include <io.h>
#endif

// ============================================================================
// Standard C++ includes
// ============================================================================

#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <thread>
#include <queue>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <random>

// ============================================================================
// OpenMP
// ============================================================================

#ifdef _OPENMP
#include <omp.h>
#endif

// ============================================================================
// POSIX includes (non-Windows)
// ============================================================================

#ifndef _WIN32
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <fcntl.h>
#include <dirent.h>
#include <errno.h>
#endif

// ============================================================================
// Helper macros for Windows/POSIX compatibility
// ============================================================================

#ifdef _WIN32
#define MKDIR(path) _mkdir(path)
#define STRCASECMP _stricmp
#else
#define MKDIR(path) mkdir(path, 0755)
#define STRCASECMP strcasecmp
#endif

#endif // INFERENCE_PIO_EXPORTS_H
