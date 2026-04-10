cmake_minimum_required(VERSION 3.20)
project(test_plugin_cli LANGUAGES C)

add_executable(test_plugin_cli
    test_plugin_cli.c
)

target_link_libraries(test_plugin_cli PRIVATE)
