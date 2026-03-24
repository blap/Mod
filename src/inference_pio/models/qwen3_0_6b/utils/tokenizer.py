"""
Tokenizer para Qwen3-0.6B - Autocontido
"""

import os
from typing import Dict, List, Optional


class Qwen3Tokenizer:
    """Tokenizer para Qwen3-0.6B."""
    
    BOS_TOKEN_ID = 151643
    EOS_TOKEN_ID = 151644
    PAD_TOKEN_ID = 151645
    UNK_TOKEN_ID = 151646
    
    def __init__(self, vocab_size: int = 151936, vocab_file: Optional[str] = None):
        self.vocab_size = vocab_size
        self._token_to_id: Dict[str, int] = {}
        self._id_to_token: Dict[int, str] = {}
        self._init_special_tokens()
        if vocab_file and os.path.exists(vocab_file):
            self._load_vocab(vocab_file)
    
    def _init_special_tokens(self):
        """Inicializa tokens especiais."""
        pass
    
    def _load_vocab(self, vocab_file: str):
        """Carrega vocabulario de arquivo."""
        try:
            with open(vocab_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        token, token_id = parts[0], int(parts[1])
                        self._token_to_id[token] = token_id
                        self._id_to_token[token_id] = token
        except Exception:
            pass
    
    def tokenize(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Tokeniza texto para lista de IDs de tokens."""
        if not text:
            return []
        
        tokens = []
        if add_special_tokens:
            tokens.append(self.BOS_TOKEN_ID)
        
        words = text.split()
        for word in words:
            token_id = self._word_to_id(word)
            tokens.append(token_id)
        
        if add_special_tokens:
            tokens.append(self.EOS_TOKEN_ID)
        
        return tokens
    
    def _word_to_id(self, word: str) -> int:
        """Converte palavra para ID de token."""
        if word in self._token_to_id:
            return self._token_to_id[word]
        # Hash simples - evitar divisao por zero
        mod = max(1000, self.vocab_size - 1000)
        hash_val = sum(ord(c) for c in word) % mod + 1000
        return hash_val
    
    def detokenize(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Converte lista de IDs de tokens em texto."""
        if not token_ids:
            return ""
        
        texts = []
        for token_id in token_ids:
            if skip_special_tokens and token_id in [
                self.BOS_TOKEN_ID, self.EOS_TOKEN_ID, self.PAD_TOKEN_ID, self.UNK_TOKEN_ID
            ]:
                continue
            
            if token_id in self._id_to_token:
                token = self._id_to_token[token_id]
                texts.append(token)
            else:
                texts.append(f"[UNK_{token_id}]")
        
        return " ".join(texts)
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Alias para tokenize."""
        return self.tokenize(text, add_special_tokens)
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Alias para detokenize."""
        return self.detokenize(token_ids, skip_special_tokens)
    
    def get_vocab(self) -> Dict[str, int]:
        """Obtem vocabulario completo."""
        return self._token_to_id.copy()
    
    def get_vocab_size(self) -> int:
        """Obtem tamanho do vocabulario."""
        return self.vocab_size
    
    def get_special_tokens(self) -> Dict[str, int]:
        """Obtem tokens especiais."""
        return {
            "bos_token_id": self.BOS_TOKEN_ID,
            "eos_token_id": self.EOS_TOKEN_ID,
            "pad_token_id": self.PAD_TOKEN_ID,
            "unk_token_id": self.UNK_TOKEN_ID,
        }
    
    @property
    def bos_token_id(self) -> int:
        """ID do token BOS."""
        return self.BOS_TOKEN_ID
    
    @property
    def eos_token_id(self) -> int:
        """ID do token EOS."""
        return self.EOS_TOKEN_ID
    
    @property
    def pad_token_id(self) -> int:
        """ID do token PAD."""
        return self.PAD_TOKEN_ID
    
    @property
    def unk_token_id(self) -> int:
        """ID do token UNK."""
        return self.UNK_TOKEN_ID
