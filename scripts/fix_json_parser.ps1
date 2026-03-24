# Script para corrigir find_tensor_offset com parser JSON robusto

$content = Get-Content 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Raw -Encoding UTF8

$oldFunc = 'static bool find_tensor_offset(LazyModelLoader* loader,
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

$newFunc = 'static bool find_tensor_offset(LazyModelLoader* loader,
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

    if (header_size > loader->file_size - 8 || header_size == 0) {
        std::cerr << "[ERRO] header_size invalido: " << header_size << std::endl;
        return false;
    }

    // Header eh JSON: {"tensor_name": {"data_offsets": [start, end]}, ...}
    // Usar pointer direto para evitar copia de string grande
    const char* header_start = (const char*)loader->mapped_data + 8;
    
    // Buscar nome do tensor: "tensor_name"
    std::string tensor_key = "\"" + name + "\"";
    const char* key_pos = std::strstr(header_start, tensor_key.c_str());
    
    if (!key_pos) {
        std::cerr << "[ERRO] Tensor nao encontrado: " << name << std::endl;
        return false;
    }
    
    // Buscar data_offsets apos o nome do tensor
    const char* offsets_start = std::strstr(key_pos, "\"data_offsets\":");
    if (!offsets_start) {
        std::cerr << "[ERRO] data_offsets nao encontrado: " << name << std::endl;
        return false;
    }
    
    // Encontrar [ apos data_offsets:
    const char* bracket = std::strchr(offsets_start, ''['');
    if (!bracket || bracket >= header_start + header_size) {
        std::cerr << "[ERRO] Formato data_offsets invalido: " << name << std::endl;
        return false;
    }
    
    // Parse [start, end]
    const char* nums = bracket + 1;
    
    // Pular espacos em branco
    while (*nums == '' '' || *nums == ''\\t'' || *nums == ''\\n'' || *nums == ''\\r'') nums++;
    
    // Ler start offset
    char* end_ptr;
    uint64_t start_offset = std::strtoull(nums, &end_ptr, 10);
    if (end_ptr == nums) {
        std::cerr << "[ERRO] Erro ao parsear start offset: " << name << std::endl;
        return false;
    }
    
    // Encontrar comma
    const char* comma = std::strchr(end_ptr, '','');
    if (!comma) {
        std::cerr << "[ERRO] Comma nao encontrada: " << name << std::endl;
        return false;
    }
    
    // Ler end offset
    uint64_t end_offset = std::strtoull(comma + 1, &end_ptr, 10);
    if (end_ptr == comma + 1) {
        std::cerr << "[ERRO] Erro ao parsear end offset: " << name << std::endl;
        return false;
    }
    
    // Offset real = 8 (header size) + header_size + start_offset
    offset = 8 + header_size + start_offset;
    size = end_offset - start_offset;
    
    // Validar offset
    if (offset >= loader->file_size || offset + size > loader->file_size) {
        std::cerr << "[ERRO] Offset invalido para " << name << ": " << offset << " (file_size=" << loader->file_size << ")" << std::endl;
        return false;
    }

    std::cout << "[DEBUG] " << name << ": [" << offset << ", " << (offset + size) << "] (" << size << " bytes)" << std::endl;

    return true;
}'

$content = $content.Replace($oldFunc, $newFunc)
$content | Out-File 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Encoding UTF8 -NoNewline

Write-Host "Parser JSON corrigido"
