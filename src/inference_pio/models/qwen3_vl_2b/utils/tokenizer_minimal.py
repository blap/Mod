"""
Tokenizer Mínimo para Testes - Implementação em Python Puro

Este módulo fornece um tokenizer básico para testes sem dependências externas.
Implementa encode/decode usando vocabulário simples.
"""

from typing import Dict, List, Optional


class SimpleTokenizer:
    """
    Tokenizer simples para testes.
    
    Implementação em Python puro sem dependências externas.
    Usa mapeamento caractere-por-caractere para simplicidade.
    """

    def __init__(self):
        """Inicializar tokenizer com vocabulário básico."""
        # Vocabulário básico: caracteres ASCII + tokens especiais
        self.vocab_size = 151936
        
        # Tokens especiais
        self.bos_token_id = 151643
        self.eos_token_id = 151644
        self.pad_token_id = 151645
        self.unk_token_id = 151646
        
        # Mapeamento simples: caractere -> ID (para testes)
        self._char_to_id: Dict[str, int] = {}
        self._id_to_char: Dict[int, str] = {}
        
        # Inicializar mapeamento para caracteres imprimíveis
        base_id = 100  # Começar após tokens especiais
        for i in range(32, 127):  # Caracteres ASCII imprimíveis
            char = chr(i)
            self._char_to_id[char] = base_id + i
            self._id_to_char[base_id + i] = char
    
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: Optional[int] = None,
    ) -> List[int]:
        """
        Codificar texto para IDs de tokens.
        
        Args:
            text: Texto para codificar
            add_special_tokens: Adicionar tokens BOS/EOS
            truncation: Truncar se exceder max_length
            max_length: Comprimento máximo
            
        Returns:
            List[int]: Lista de IDs de tokens
        """
        if not text:
            return []
        
        # Codificar caractere por caractere
        token_ids = []
        for char in text:
            if char in self._char_to_id:
                token_ids.append(self._char_to_id[char])
            else:
                token_ids.append(self.unk_token_id)
        
        # Truncar se necessário
        if truncation and max_length is not None:
            if add_special_tokens:
                # Reservar espaço para BOS e EOS
                max_content_length = max_length - 2
            else:
                max_content_length = max_length
            
            if len(token_ids) > max_content_length:
                token_ids = token_ids[:max_content_length]
        
        # Adicionar tokens especiais
        if add_special_tokens:
            token_ids = [self.bos_token_id] + token_ids + [self.eos_token_id]
        
        return token_ids
    
    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Decodificar IDs de tokens para texto.
        
        Args:
            token_ids: Lista de IDs de tokens
            skip_special_tokens: Pular tokens especiais
            
        Returns:
            str: Texto decodificado
        """
        if not token_ids:
            return ""
        
        # Filtrar tokens especiais se necessário
        if skip_special_tokens:
            special_tokens = {
                self.bos_token_id,
                self.eos_token_id,
                self.pad_token_id,
                self.unk_token_id,
            }
            token_ids = [tid for tid in token_ids if tid not in special_tokens]
        
        # Decodificar caractere por caractere
        chars = []
        for token_id in token_ids:
            if token_id in self._id_to_char:
                chars.append(self._id_to_char[token_id])
            else:
                chars.append("?")  # Unknown character
        
        return "".join(chars)
    
    def get_vocab_size(self) -> int:
        """
        Obter tamanho do vocabulário.
        
        Returns:
            int: Tamanho do vocabulário
        """
        return self.vocab_size


# Singleton para testes
_tokenizer_instance: Optional[SimpleTokenizer] = None


def get_tokenizer() -> SimpleTokenizer:
    """
    Obter instância singleton do tokenizer.
    
    Returns:
        SimpleTokenizer: Instância do tokenizer
    """
    global _tokenizer_instance
    if _tokenizer_instance is None:
        _tokenizer_instance = SimpleTokenizer()
    return _tokenizer_instance
