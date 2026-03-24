#!/usr/bin/env python3
"""
Fused Operations - VERSAO COM PROTECAO DE MEMORIA

Operacoes fundidas com verificacoes rigorosas de memoria.
"""

from typing import Any, Tuple

from .memory_guard import check_memory_limit


def _flatten(lst):
    """Flatten nested list to 1D - VERSAO SEGURA PARA MEMORIA."""
    result = []
    for item in lst:
        if isinstance(item, list):
            # Verificar memoria antes de estender
            check_memory_limit(len(result) * 8 + 1000000, "_flatten extend")
            result.extend(_flatten(item))
        else:
            result.append(float(item))
    return result


class FusedOperations:
    """Fused operations with memory protection."""

    @staticmethod
    def fused_qkv_projection(
        x, qkv_weight, qkv_bias, num_heads: int, num_kv_heads: int, head_dim: int
    ) -> Tuple[Any, Any, Any]:
        """
        Fused QKV projection - COM PROTECAO DE MEMORIA RIGOROSA.
        """
        from inference_pio.core.engine.backend import Tensor

        # Converter para listas 1D COM VERIFICACAO
        x_list = _flatten(x.to_list() if isinstance(x, Tensor) else list(x))
        check_memory_limit(len(x_list) * 8, "x_list allocation")

        qkv_weight_list = _flatten(
            qkv_weight.to_list() if isinstance(qkv_weight, Tensor) else list(qkv_weight)
        )
        check_memory_limit(len(qkv_weight_list) * 8, "qkv_weight_list allocation")

        qkv_bias_list = _flatten(
            qkv_bias.to_list()
            if isinstance(qkv_bias, Tensor)
            else (list(qkv_bias) if qkv_bias else [])
        )
        check_memory_limit(len(qkv_bias_list) * 8, "qkv_bias_list allocation")

        # Dimensoes
        hidden_dim = len(x_list)
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim

        # VERIFICACAO CRITICA: Limitar tamanho maximo
        MAX_WEIGHT_SIZE = 50 * 1024 * 1024  # 50MB max para pesos
        if len(qkv_weight_list) > MAX_WEIGHT_SIZE:
            raise MemoryError(
                f"QKV weights too large: {len(qkv_weight_list)} elements > {MAX_WEIGHT_SIZE} max. "
                f"This would use {len(qkv_weight_list) * 8 / 1024 / 1024:.1f}MB"
            )

        # Projetar Q, K, V COM VERIFICACAO DE MEMORIA EM CADA ITERACAO
        # Usar abordagem chunked para evitar alocacoes grandes
        chunk_size = 256  # Processar em chunks de 256 elementos

        q_data = []
        for j in range(0, q_dim, chunk_size):
            chunk_end = min(j + chunk_size, q_dim)
            for chunk_j in range(j, chunk_end):
                weight_start = chunk_j * hidden_dim
                # Verificar bounds antes de acessar
                if weight_start + hidden_dim > len(qkv_weight_list):
                    raise IndexError(
                        f"Weight index out of bounds: {weight_start + hidden_dim} > {len(qkv_weight_list)}"
                    )
                val = sum(
                    x_list[i] * qkv_weight_list[weight_start + i]
                    for i in range(min(hidden_dim, len(x_list)))
                )
                q_data.append(val)

            # Check memoria a cada chunk
            check_memory_limit(len(q_data) * 8, f"q_data chunk {j // chunk_size}")

        k_data = []
        for j in range(0, kv_dim, chunk_size):
            chunk_end = min(j + chunk_size, kv_dim)
            for chunk_j in range(j, chunk_end):
                weight_start = q_dim * hidden_dim + chunk_j * hidden_dim
                if weight_start + hidden_dim > len(qkv_weight_list):
                    raise IndexError(
                        f"Weight index out of bounds: {weight_start + hidden_dim} > {len(qkv_weight_list)}"
                    )
                val = sum(
                    x_list[i] * qkv_weight_list[weight_start + i]
                    for i in range(min(hidden_dim, len(x_list)))
                )
                k_data.append(val)
            check_memory_limit(len(k_data) * 8, f"k_data chunk {j // chunk_size}")

        v_data = []
        for j in range(0, kv_dim, chunk_size):
            chunk_end = min(j + chunk_size, kv_dim)
            for chunk_j in range(j, chunk_end):
                weight_start = (q_dim + kv_dim) * hidden_dim + chunk_j * hidden_dim
                if weight_start + hidden_dim > len(qkv_weight_list):
                    raise IndexError(
                        f"Weight index out of bounds: {weight_start + hidden_dim} > {len(qkv_weight_list)}"
                    )
                val = sum(
                    x_list[i] * qkv_weight_list[weight_start + i]
                    for i in range(min(hidden_dim, len(x_list)))
                )
                v_data.append(val)
            check_memory_limit(len(v_data) * 8, f"v_data chunk {j // chunk_size}")

        # Adicionar bias com bounds checking
        bias_len = len(qkv_bias_list)
        for j in range(q_dim):
            if j < bias_len:
                q_data[j] += qkv_bias_list[j]
        for j in range(kv_dim):
            if q_dim + j < bias_len:
                k_data[j] += qkv_bias_list[q_dim + j]
            if q_dim + kv_dim + j < bias_len:
                v_data[j] += qkv_bias_list[q_dim + kv_dim + j]

        # Check final de memoria
        total_bytes = (len(q_data) + len(k_data) + len(v_data)) * 8
        check_memory_limit(total_bytes, "final qkv data")

        # Criar tensores
        q = Tensor([num_heads, head_dim])
        k = Tensor([num_kv_heads, head_dim])
        v = Tensor([num_kv_heads, head_dim])

        q.load(q_data)
        k.load(k_data)
        v.load(v_data)

        return q, k, v

    @staticmethod
    def fused_mlp(x, gate_weight, up_weight, down_weight, hidden_act: str = "silu", bias=None):
        """
        Fused MLP - COM PROTECAO DE MEMORIA RIGOROSA.
        """
        import math

        from inference_pio.core.engine.backend import Tensor

        # Converter para listas 1D COM VERIFICACAO
        x_list = _flatten(x.to_list() if isinstance(x, Tensor) else list(x))
        check_memory_limit(len(x_list) * 8, "x_list allocation")

        gw_list = _flatten(
            gate_weight.to_list() if isinstance(gate_weight, Tensor) else list(gate_weight)
        )
        check_memory_limit(len(gw_list) * 8, "gate_weight allocation")

        uw_list = _flatten(
            up_weight.to_list() if isinstance(up_weight, Tensor) else list(up_weight)
        )
        check_memory_limit(len(uw_list) * 8, "up_weight allocation")

        dw_list = _flatten(
            down_weight.to_list() if isinstance(down_weight, Tensor) else list(down_weight)
        )
        check_memory_limit(len(dw_list) * 8, "down_weight allocation")

        hidden_dim = len(x_list)

        # VERIFICACAO CRITICA: Limitar tamanho dos pesos
        MAX_WEIGHT_SIZE = 50 * 1024 * 1024  # 50MB max
        for name, w_list in [("gate", gw_list), ("up", uw_list), ("down", dw_list)]:
            if len(w_list) > MAX_WEIGHT_SIZE:
                raise MemoryError(
                    f"{name} weights too large: {len(w_list)} elements > {MAX_WEIGHT_SIZE} max"
                )

        # Calcular intermediate_size com validacao
        if hidden_dim == 0 or len(gw_list) < hidden_dim:
            raise ValueError(
                f"Invalid dimensions: hidden_dim={hidden_dim}, gw_list len={len(gw_list)}"
            )

        intermediate_size = len(gw_list) // hidden_dim

        # VERIFICACAO: Limitar intermediate_size
        MAX_INTERMEDIATE = 10000
        if intermediate_size > MAX_INTERMEDIATE:
            raise MemoryError(
                f"intermediate_size too large: {intermediate_size} > {MAX_INTERMEDIATE} max"
            )

        # Gate e Up projections COM CHUNKING
        chunk_size = 256
        gate = []
        for j in range(0, intermediate_size, chunk_size):
            chunk_end = min(j + chunk_size, intermediate_size)
            for chunk_j in range(j, chunk_end):
                weight_start = chunk_j * hidden_dim
                if weight_start + hidden_dim > len(gw_list):
                    raise IndexError(
                        f"Weight index out of bounds: {weight_start + hidden_dim} > {len(gw_list)}"
                    )
                val = sum(
                    x_list[i] * gw_list[weight_start + i]
                    for i in range(min(hidden_dim, len(x_list)))
                )
                gate.append(val)
            check_memory_limit(len(gate) * 8, f"gate chunk {j // chunk_size}")

        up = []
        for j in range(0, intermediate_size, chunk_size):
            chunk_end = min(j + chunk_size, intermediate_size)
            for chunk_j in range(j, chunk_end):
                weight_start = chunk_j * hidden_dim
                if weight_start + hidden_dim > len(uw_list):
                    raise IndexError(
                        f"Weight index out of bounds: {weight_start + hidden_dim} > {len(uw_list)}"
                    )
                val = sum(
                    x_list[i] * uw_list[weight_start + i]
                    for i in range(min(hidden_dim, len(x_list)))
                )
                up.append(val)
            check_memory_limit(len(up) * 8, f"up chunk {j // chunk_size}")

        # Ativacao SiLU
        if hidden_act == "silu":
            gate = [g / (1.0 + math.exp(-g)) for g in gate]

        # Element-wise multiplication
        hidden = [g * u for g, u in zip(gate, up)]

        # Down projection COM CHUNKING
        output = []
        for j in range(0, hidden_dim, chunk_size):
            chunk_end = min(j + chunk_size, hidden_dim)
            for chunk_j in range(j, chunk_end):
                weight_start = chunk_j * intermediate_size
                if weight_start + intermediate_size > len(dw_list):
                    raise IndexError(
                        f"Weight index out of bounds: {weight_start + intermediate_size} > {len(dw_list)}"
                    )
                val = sum(
                    hidden[i] * dw_list[weight_start + i]
                    for i in range(min(intermediate_size, len(hidden)))
                )
                output.append(val)
            check_memory_limit(len(output) * 8, f"output chunk {j // chunk_size}")

        # Adicionar bias com bounds checking
        if bias is not None:
            bias_list = _flatten(bias.to_list() if isinstance(bias, Tensor) else list(bias))
            for j in range(min(len(bias_list), hidden_dim)):
                output[j] += bias_list[j]

        # Check final
        check_memory_limit(len(output) * 8, "final output")

        result = Tensor([hidden_dim])
        result.load(output)
        return result

    @staticmethod
    def fused_rmsnorm_mlp(
        x,
        rms_weight,
        gate_weight,
        up_weight,
        down_weight,
        hidden_act: str = "silu",
        eps: float = 1e-6,
    ):
        """Fused RMSNorm + MLP com protecao de memoria."""
        import math

        from inference_pio.core.engine.backend import Tensor

        x_list = _flatten(x.to_list() if isinstance(x, Tensor) else list(x))
        check_memory_limit(len(x_list) * 8, "x_list rmsnorm")

        rms_w = _flatten(
            rms_weight.to_list() if isinstance(rms_weight, Tensor) else list(rms_weight)
        )
        check_memory_limit(len(rms_w) * 8, "rms_weight")

        # RMSNorm
        variance = sum(val * val for val in x_list) / len(x_list)
        x_norm = [
            val * rms_w[i % len(rms_w)] / math.sqrt(variance + eps) for i, val in enumerate(x_list)
        ]
        check_memory_limit(len(x_norm) * 8, "x_norm")

        # MLP
        x_norm_tensor = Tensor([len(x_norm)])
        x_norm_tensor.load(x_norm)
        return FusedOperations.fused_mlp(
            x_norm_tensor, gate_weight, up_weight, down_weight, hidden_act
        )


__all__ = ["FusedOperations"]
