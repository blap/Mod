#ifndef PLUGIN_LOADER_H
#define PLUGIN_LOADER_H

#include "../../shared/include/plugin_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Dynamically loaded plugin.
 */
typedef struct {
    void* dll_handle;       /* HMODULE from LoadLibrary */
    model_plugin_t* plugin; /* Plugin interface */
    char path[512];         /* Full DLL path */
    int loaded;
} LoadedPlugin;

/**
 * Scan plugins/ folder next to executable and load all DLLs.
 * 
 * @param exe_dir Directory of the executable
 * @param plugins Output array of LoadedPlugin
 * @param max_plugins Size of plugins array
 * @param count Output: number of plugins loaded
 * @return 0 on success, -1 if no plugins found
 */
int plugin_scan_folder(const char* exe_dir, LoadedPlugin* plugins, int max_plugins, int* count);

/**
 * Free a loaded plugin.
 */
void plugin_free(LoadedPlugin* plugin);

#ifdef __cplusplus
}
#endif

#endif // PLUGIN_LOADER_H
