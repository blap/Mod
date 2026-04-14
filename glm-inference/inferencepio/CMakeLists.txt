cmake_minimum_required(VERSION 3.20)
project(inferencepio LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ============================================================================
# inferencepio CLI
# ============================================================================
add_executable(inferencepio
    src/main.c
    src/plugin_loader.c
    src/cli_config.c
    src/output_formatter.c
    src/image_loader.c
)

target_include_directories(inferencepio PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../plugins/glm-ocr/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/../plugins/glm-ocr/src
)

if(MSVC)
    target_link_libraries(inferencepio PRIVATE windowscodecs.lib)
else()
    target_link_libraries(inferencepio PRIVATE m)
endif()

# Post-build: create plugins/ folder
add_custom_command(TARGET inferencepio POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
        $<TARGET_FILE_DIR:inferencepio>/plugins
    COMMENT "Creating plugins/ folder next to executable"
)

# ============================================================================
# Install
# ============================================================================
install(TARGETS inferencepio DESTINATION bin)
install(FILES config/models.json DESTINATION share/inferencepio)
