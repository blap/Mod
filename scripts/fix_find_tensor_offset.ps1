# Script para substituir find_tensor_offset() por parser JSON

$content = Get-Content 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Raw -Encoding UTF8

$oldFunc = 'static bool find_tensor_offset(LazyModelLoader* loader,
                                const std::string& name,
                                size_t& offset,
                                size_t& size) {
    // Em produo: usar hash map do header JSON
    // Aqui: busca linear simplificada

    // Hardcoded offsets para Qwen3-VL-2B (conhecidos)
    // Embedding: offset 8 + header_size
    if (name == "model.language_model.embed_tokens.weight") {
        offset = 8 + 1000000;  // Header ~1MB
        size = QWEN3_VOCAB_SIZE * QWEN3_HIDDEN_SIZE * 4;  // FP32
        return true;
    }

    // LM head (tied with embedding)
    if (name == "lm_head.weight") {
        offset = 8 + 1000000;  // Same as embedding (tied)
        size = QWEN3_VOCAB_SIZE * QWEN3_HIDDEN_SIZE * 4;
        return true;
    }

    // Camadas: offsets sequenciais
    if (name.find("model.language_model.layers.") == 0) {
        // Extrair ndice da camada
        size_t dot1 = name.find(''.'', 13);
        int layer_idx = std::stoi(name.substr(13, dot1 - 13));

        // Offset aproximado (cada camada ~100MB)
        offset = 8 + 1000000 + (layer_idx * 186000000);
        size = 186000000;  // ~186MB por camada (corrigido)

        return true;
    }

    return false;
}'

$newFunc = 'static bool find_tensor_offset(LazyModelLoader* loader,
                                const std::string& name,
                                size_t& offset,
                                size_t& size) {
    if (!loader || !loader->mapped_data || loader->file_size < 8) {
        std::cerr << "[ERRO] loader invlido" << std::endl;
        return false;
    }
    
    // Ler tamanho do header (primeiros 8 bytes)
    uint64_t header_size;
    std::memcpy(&header_size, loader->mapped_data, sizeof(uint64_t));
    
    if (header_size > loader->file_size - 8) {
        std::cerr << "[ERRO] header_size invlido: " << header_size << std::endl;
        return false;
    }
    
    // Header  JSON: {"tensor_name": {"data_offsets": [start, end]}, ...}
    const char* header_start = (const char*)loader->mapped_data + 8;
    std::string header(header_start, header_size);
    
    // Buscar nome do tensor no JSON
    std::string pattern = "\"" + name + "\":{";
    size_t pos = header.find(pattern);
    
    if (pos == std::string::npos) {
        // Tentar com espao aps :
        pattern = "\"" + name + "\": {";
        pos = header.find(pattern);
    }
    
    if (pos == std::string::npos) {
        std::cerr << "[ERRO] Tensor no encontrado: " << name << std::endl;
        return false;
    }
    
    // Buscar data_offsets dentro deste tensor
    std::string offsets_pattern = "\"data_offsets\":[";
    size_t offsets_pos = header.find(offsets_pattern, pos);
    
    if (offsets_pos == std::string::npos) {
        std::cerr << "[ERRO] data_offsets no encontrado: " << name << std::endl;
        return false;
    }
    
    // Parse offsets [start, end]
    size_t start_pos = offsets_pos + offsets_pattern.length();
    size_t comma_pos = header.find('','', start_pos);
    size_t end_pos = header.find('']'', comma_pos);
    
    if (comma_pos == std::string::npos || end_pos == std::string::npos) {
        std::cerr << "[ERRO] Formato data_offsets invlido: " << name << std::endl;
        return false;
    }
    
    // Extrair nmeros
    std::string start_str = header.substr(start_pos, comma_pos - start_pos);
    std::string end_str = header.substr(comma_pos + 1, end_pos - comma_pos - 1);
    
    // Converter para nmeros
    try {
        uint64_t start_offset = std::stoull(start_str);
        uint64_t end_offset = std::stoull(end_str);
        
        // Offset real = 8 (header size) + header_size + start_offset
        offset = 8 + header_size + start_offset;
        size = end_offset - start_offset;
        
        std::cout << "[DEBUG] " << name << ": [" << offset << ", " << (offset + size) << "] (" << size << " bytes)" << std::endl;
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[ERRO] Erro ao parsear offsets: " << e.what() << std::endl;
        return false;
    }
}'

$content = $content.Replace($oldFunc, $newFunc)
$content | Out-File 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Encoding UTF8 -NoNewline

Write-Host "Substituicao concluida"
