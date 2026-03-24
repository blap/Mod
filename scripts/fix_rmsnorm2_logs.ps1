# Script para adicionar logs de debug em RMSNorm2

$content = Get-Content 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Raw -Encoding UTF8

$oldRms = '    // ========================================================================
    // 4. RMSNorm2 (antes do MLP)
    // ========================================================================
    std::cout << "[LazyModelLoader] Applying RMSNorm2..." << std::endl;
    std::cout << "  hidden1: size=" << hidden1->size << ", ndim=" << hidden1->ndim << ", data=" << (void*)hidden1->data << std::endl;
    std::cout << "  rmsnorm2_weight: " << (weights->rmsnorm2_weight ? "OK" : "NULL");
    if (weights->rmsnorm2_weight) {
        std::cout << ", size=" << weights->rmsnorm2_weight->size << ", data=" << (void*)weights->rmsnorm2_weight->data << std::endl;
    } else {
        std::cout << std::endl;
    }

    // Verificar se rmsnorm2_weight est carregado
    if (!weights->rmsnorm2_weight || !weights->rmsnorm2_weight->data) {
        std::cerr << "[ERRO] RMSNorm2 weights not loaded!" << std::endl;
        return nullptr;
    }'

$newRms = '    // ========================================================================
    // 4. RMSNorm2 (antes do MLP)
    // ========================================================================
    std::cout << "[LazyModelLoader] Applying RMSNorm2..." << std::endl;
    std::cout << "  Layer " << layer_idx << " RMSNorm2 check:" << std::endl;
    std::cout << "    weights: " << (void*)weights << std::endl;
    std::cout << "    rmsnorm2_weight: " << (void*)weights->rmsnorm2_weight << std::endl;

    if (!weights->rmsnorm2_weight) {
        std::cerr << "[ERRO] rmsnorm2_weight is NULL!" << std::endl;
        return nullptr;
    }

    std::cout << "    rmsnorm2_weight->data: " << (void*)weights->rmsnorm2_weight->data << std::endl;

    if (!weights->rmsnorm2_weight->data) {
        std::cerr << "[ERRO] rmsnorm2_weight->data is NULL!" << std::endl;
        return nullptr;
    }

    // Verificar se data esta em regiao valida (mmap)
    uintptr_t data_addr = (uintptr_t)weights->rmsnorm2_weight->data;
    uintptr_t mmap_start = (uintptr_t)loader->mapped_data;
    uintptr_t mmap_end = mmap_start + loader->file_size;

    std::cout << "    data_addr: " << data_addr << std::endl;
    std::cout << "    mmap_range: [" << mmap_start << ", " << mmap_end << ")" << std::endl;

    if (data_addr < mmap_start || data_addr >= mmap_end) {
        std::cerr << "[ERRO] rmsnorm2_weight->data fora do mmap!" << std::endl;
        std::cerr << "      data: " << data_addr << std::endl;
        std::cerr << "      mmap: [" << mmap_start << ", " << mmap_end << ")" << std::endl;
        return nullptr;
    }

    std::cout << "    [OK] rmsnorm2_weight->data esta em regiao valida" << std::endl;

    std::cout << "  hidden1: size=" << hidden1->size << ", ndim=" << hidden1->ndim << ", data=" << (void*)hidden1->data << std::endl;

    // Verificar se rmsnorm2_weight est carregado
    if (!weights->rmsnorm2_weight || !weights->rmsnorm2_weight->data) {
        std::cerr << "[ERRO] RMSNorm2 weights not loaded!" << std::endl;
        return nullptr;
    }'

$content = $content.Replace($oldRms, $newRms)
$content | Out-File 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Encoding UTF8 -NoNewline

Write-Host "Logs RMSNorm2 adicionados"
