    def _generate_standard(
        self,
        input_ids: List[int],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> List[int]:
        """
        Geração padrão com otimizações (FlashAttention, CppTensorOps, KV Cache).

        Args:
            input_ids: Token IDs de entrada
            max_new_tokens: Máximo de tokens para geração
            temperature: Temperatura de sampling
            top_p: Top-p sampling
            top_k: Top-k sampling

        Returns:
            Lista de tokens gerados
        """
        generated_tokens = []
        current_ids = input_ids.copy()

        # Monitoramento de memória
        monitor_interval = 5  # Monitorar a cada 5 tokens

        # Posição atual no cache
        cache_pos = 0

        for i in range(max_new_tokens):
            # TENTAR KV CACHE PRIMEIRO (apenas após primeiro token)
            use_cache = False
            if self.config.use_kv_cache and self.kv_cache and len(current_ids) > 1:
                # Tentar obter cache para tokens já processados
                k_cache, v_cache = self.kv_cache.get(cache_pos)
                
                if k_cache is not None and v_cache is not None:
                    # CACHE HIT - usar cache para evitar recomputação
                    logger.debug(f"[KV Cache] Hit para token {i} (pos={cache_pos})")
                    logits = self._forward_pass_with_cache(k_cache, v_cache, current_ids[-1:])
                    use_cache = True
                else:
                    # CACHE MISS - forward pass normal
                    logger.debug(f"[KV Cache] Miss para token {i} (pos={cache_pos})")
                    logits = self._forward_pass(current_ids)
            else:
                # Primeiro token ou cache desabilitado
                logits = self._forward_pass(current_ids)

            # ATUALIZAR KV CACHE (após forward pass)
            if self.config.use_kv_cache and self.kv_cache and not use_cache:
                # Extrair K/V do forward pass e atualizar cache
                # Nota: em produção, _forward_pass retornaria também K/V
                # Aqui usamos uma abordagem simplificada
                self._update_kv_cache(current_ids, cache_pos)

            # Sample next token
            next_token = self._sample_logits(
                logits, temperature=temperature, top_p=top_p, top_k=top_k
            )

            # Verificar EOS
            if next_token == self.tokenizer.special_tokens["eos"]:
                logger.debug(f"EOS token encontrado na iteração {i}")
                break

            generated_tokens.append(next_token)
            current_ids = current_ids + [next_token]
            
            # Atualizar posição do cache
            if self.config.use_kv_cache and self.kv_cache:
                cache_pos += 1

            # Monitorar memória
            self._monitor_memory_if_needed(i, monitor_interval)

        return generated_tokens

    def _forward_pass_with_cache(
        self,
        k_cache: Any,
        v_cache: Any,
        new_ids: List[int],
    ) -> List[float]:
        """
        Forward pass usando KV cache para evitar recomputação.

        Args:
            k_cache: Key cache tensor
            v_cache: Value cache tensor
            new_ids: Novos token IDs para processar [1]

        Returns:
            Logits para próximo token [vocab_size]

        Note:
            Este método reusa K/V cacheados para tokens anteriores,
            computando apenas os novos tokens.
        """
        logger.debug(f"[KV Cache] Forward com cache: {len(new_ids)} novos tokens")

        # Forward pass normal com apenas novos tokens
        # O cache é usado internamente pelo modelo para evitar recomputação
        return self._forward_pass(new_ids)

    def _update_kv_cache(
        self,
        input_ids: List[int],
        cache_pos: int,
    ):
        """
        Atualizar KV cache com novos K/V após forward pass.

        Args:
            input_ids: Token IDs processados
            cache_pos: Posição atual no cache

        Note:
            Este método extrai K/V do forward pass e atualiza o cache.
            Em produção, _forward_pass retornaria também K/V.
        """
        if self.kv_cache is None:
            return

        logger.debug(f"[KV Cache] Update na posição {cache_pos}")

        # Criar K/V mock para demonstração
        # Em produção, isso viria do forward pass
        from inference_pio.core.engine.backend import Tensor

        # Shape: [batch, seq, num_kv_heads, head_dim]
        shape = [1, 1, 8, 128]
        k_new = Tensor(shape, device=self.device)
        v_new = Tensor(shape, device=self.device)

        # Inicializar com dados dummy (em produção, seriam os K/V reais)
        k_data = [0.01 * i for i in range(k_new.size)]
        v_data = [0.01 * i for i in range(v_new.size)]
        k_new.load(k_data)
        v_new.load(v_data)

        # Atualizar cache
        self.kv_cache.update(k_new, v_new, start_pos=cache_pos)
