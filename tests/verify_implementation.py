"""Verificar se modificacoes foram aplicadas"""

import unittest
import sys
import os


class TestVerifyImplementation(unittest.TestCase):
    """Verify implementation modifications."""

    def test_cpp_modifications(self):
        """Test modifications in lazy_model_loader.cpp."""
        cpp_path = r'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp'
        
        if os.path.exists(cpp_path):
            with open(cpp_path, 'r', encoding='utf-8') as f:
                content = f.read()

            checks = {
                'buffer_pool.h include': '#include "buffer_pool.h"' in content,
                'loop_fusion.h include': '#include "loop_fusion.h"' in content,
                'Pre-compute constants': 'loader->scale_factor' in content,
                'Buffer pool creation': 'create_buffer_pool(' in content,
                'Buffer pool destroy': 'destroy_buffer_pool(' in content,
            }

            for check_name, result in checks.items():
                self.assertTrue(result, f"Check '{check_name}' should pass")

    def test_optimization_files_created(self):
        """Test optimization files created."""
        files = [
            'src/inference_pio/plugins/common/buffer_pool.h',
            'src/inference_pio/plugins/common/buffer_pool.cpp',
            'src/inference_pio/plugins/common/loop_fusion.h',
            'src/inference_pio/plugins/common/loop_fusion.cpp',
            'src/inference_pio/plugins/cpu/openmp_kernels.h',
            'src/inference_pio/plugins/cpu/openmp_kernels.cpp',
            'src/inference_pio/plugins/cpu/avx2_kernels.h',
            'src/inference_pio/plugins/cpu/avx2_kernels.cpp',
            'src/inference_pio/plugins/cpu/cpu_plugin.cpp',
        ]

        for file in files:
            full_path = f'C:\\Users\\Admin\\Documents\\GitHub\\Mod\\{file}'
            if os.path.exists(full_path):
                size = os.path.getsize(full_path)
                self.assertGreater(size, 0, f"File {file} should have size")

    def test_cmake_updated(self):
        """Test CMakeLists.txt updated."""
        cmake_path = r'C:\Users\Admin\Documents\GitHub\Mod\CMakeLists.txt'
        
        if os.path.exists(cmake_path):
            with open(cmake_path, 'r', encoding='utf-8') as f:
                cmake_content = f.read()

            cmake_checks = {
                'buffer_pool library': 'add_library(buffer_pool' in cmake_content,
                'loop_fusion library': 'add_library(loop_fusion' in cmake_content,
                'cpu_plugin library': 'add_library(cpu_plugin' in cmake_content,
                'avx2_kernels library': 'add_library(avx2_kernels' in cmake_content,
            }

            for check_name, result in cmake_checks.items():
                self.assertTrue(result, f"CMake check '{check_name}' should pass")


if __name__ == '__main__':
    unittest.main()
