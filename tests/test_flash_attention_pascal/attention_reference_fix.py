def attention_reference(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    scale: Optional[float] = None,
    causal: bool = False
) -> np.ndarray:
    """
    Implementação de referência de Flash Attention.

    Args:
        Q: Query [batch, heads, seq_len, head_dim]
        K: Key [batch, heads, seq_len, head_dim]
        V: Value [batch, heads, seq_len, head_dim]
        scale: Scaling factor (default: 1/sqrt(head_dim))
        causal: Usar causal mask

    Returns:
        np.ndarray: Output [batch, heads, seq_len, head_dim]
    """
    batch, heads, seq_len, head_dim = Q.shape

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # Calcular scores: [batch, heads, seq_len, seq_len]
    scores = np.einsum('bhqd,bhkd->bhqk', Q, K) * scale

    # Aplicar causal mask se necessário
    if causal:
        # Criar mask triangular inferior (-1e10 para posições futuras)
        mask = np.triu(np.full((seq_len, seq_len), -1e10), k=1)
        scores = scores + mask

    # Softmax sobre keys
    attn_weights = softmax_reference(scores, axis=-1)

    # Aplicar weights às values
    output = np.einsum('bhqk,bhkd->bhqd', attn_weights, V)

    return output
