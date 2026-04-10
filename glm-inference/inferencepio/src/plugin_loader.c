/**
 * Plugin loader for inferencepio.
 * 
 * Auto-discovers plugin DLLs in plugins/ folder next to executable.
 */

#include "plugin_loader.h"
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

typedef int (*GetPluginFn)(model_plugin_t**);

int plugin_scan_folder(const char* exe_dir, LoadedPlugin* plugins, int max_plugins, int* count) {
    if (!exe_dir || !plugins || !count) return -1;
    
    *count = 0;
    
    char search_path[1024];
    snprintf(search_path, sizeof(search_path), "%s\\plugins\\*.dll", exe_dir);
    
#ifdef _WIN32
    WIN32_FIND_DATAA find_data;
    HANDLE hFind = FindFirstFileA(search_path, &find_data);
    
    if (hFind == INVALID_HANDLE_VALUE) {
        return -1;
    }
    
    do {
        if (*count >= max_plugins) break;
        
        char dll_path[1024];
        snprintf(dll_path, sizeof(dll_path), "%s\\plugins\\%s", exe_dir, find_data.cFileName);
        
        HMODULE h = LoadLibraryA(dll_path);
        if (h) {
            GetPluginFn fn = (GetPluginFn)GetProcAddress(h, "model_get_plugin");
            if (fn) {
                model_plugin_t* p;
                if (fn(&p) == 0) {
                    plugins[*count].dll_handle = h;
                    plugins[*count].plugin = p;
                    strncpy(plugins[*count].path, dll_path, sizeof(plugins[*count].path) - 1);
                    plugins[*count].loaded = 1;
                    (*count)++;
                }
            }
        }
    } while (FindNextFileA(hFind, &find_data));
    
    FindClose(hFind);
#endif
    
    return (*count > 0) ? 0 : -1;
}

void plugin_free(LoadedPlugin* plugin) {
    if (!plugin) return;
    
    if (plugin->dll_handle) {
#ifdef _WIN32
        FreeLibrary((HMODULE)plugin->dll_handle);
#endif
        plugin->dll_handle = NULL;
    }
    plugin->plugin = NULL;
    plugin->loaded = 0;
}
