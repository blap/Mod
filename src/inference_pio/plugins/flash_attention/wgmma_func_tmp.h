__host__ __forceinline__ const char* wgmma_get_operation_string(
    int m, int n, int k
) {
    static char buffer[64];
    sprintf(buffer, "WGMMMA M%dN%dK%d", m, n, k);
    return buffer;
}
