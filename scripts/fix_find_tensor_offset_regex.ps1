# Script robusto para substituir find_tensor_offset() por parser JSON

$content = Get-Content 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Raw -Encoding UTF8

# Pattern para encontrar a funcao inteira (do comentario até o fechamento)
$pattern = '(?s)/\*\*\s*\n\s*\* Find tensor offset by name \(simple linear search\)\.\s*\n\s*\*/\s*\nstatic bool find_tensor_offset\(LazyModelLoader\* loader,\s*\n\s*const std::string& name,\s*\n\s*size_t& offset,\s*\n\s*size_t& size\)\s*\{[^}]*\}'

$newFunc = '/**
 * Find tensor offset by name using JSON header parsing.
 * Header format: {"tensor_name": {"data_offsets": [start, end]}, ...}
 */
static bool find_tensor_offset(LazyModelLoader* loader,
                                const std::string& name,
                                size_t& offset,
                                size_t& size) {
    if (!loader || !loader->mapped_data || loader->file_size < 8) {
        std::cerr << "[ERRO] loader invalido" << std::endl;
        return false;
    }
    
    // Ler tamanho do header (primeiros 8 bytes)
    uint64_t header_size;
    std::memcpy(&header_size, loader->mapped_data, sizeof(uint64_t));
    
    if (header_size > loader->file_size - 8) {
        std::cerr << "[ERRO] header_size invalido: " << header_size << std::endl;
        return false;
    }
    
    // Header eh JSON: {"tensor_name": {"data_offsets": [start, end]}, ...}
    const char* header_start = (const char*)loader->mapped_data + 8;
    std::string header(header_start, header_size);
    
    // Buscar nome do tensor no JSON
    std::string pattern = "\"" + name + "\":{";
    size_t pos = header.find(pattern);
    
    if (pos == std::string::npos) {
        // Tentar com espaco apos :
        pattern = "\"" + name + "\": {";
        pos = header.find(pattern);
    }
    
    if (pos == std::string::npos) {
        std::cerr << "[ERRO] Tensor nao encontrado: " << name << std::endl;
        return false;
    }
    
    // Buscar data_offsets dentro deste tensor
    std::string offsets_pattern = "\"data_offsets\":[";
    size_t offsets_pos = header.find(offsets_pattern, pos);
    
    if (offsets_pos == std::string::npos) {
        std::cerr << "[ERRO] data_offsets nao encontrado: " << name << std::endl;
        return false;
    }
    
    // Parse offsets [start, end]
    size_t start_pos = offsets_pos + offsets_pattern.length();
    size_t comma_pos = header.find('','', start_pos);
    size_t end_pos = header.find('']'', comma_pos);
    
    if (comma_pos == std::string::npos || end_pos == std::string::npos) {
        std::cerr << "[ERRO] Formato data_offsets invalido: " << name << std::endl;
        return false;
    }
    
    // Extrair numeros
    std::string start_str = header.substr(start_pos, comma_pos - start_pos);
    std::string end_str = header.substr(comma_pos + 1, end_pos - comma_pos - 1);
    
    // Converter para numeros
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

$content = [regex]::Replace($content, $pattern, $newFunc)
$content | Out-File 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Encoding UTF8 -NoNewline

Write-Host "Substituicao com regex concluida"
