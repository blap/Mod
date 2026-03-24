"""
Qwen3-VL-2B Tokenizer

Tokenizer implementation for Qwen3-VL-2B model.
Supports both C++ backend (high-performance) and Python fallback.

Vocabulary size: 151936
Special tokens:
- BOS: 151643
- EOS: 151645
- PAD: 151646
- UNK: 151647
- Image: 151655
- Video: 151656
- Vision Start: 151652
- Vision End: 151653

Usage:
    from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

    tokenizer = Qwen3VLTokenizer("models/Qwen3-VL-2B/tokenizer.json")
    input_ids = tokenizer.encode("Hello, how are you?")
    text = tokenizer.decode(input_ids)
"""

import json
import logging
import os
from typing import Dict, List, Optional, Union

# Import C++ tokenizer wrapper
try:
    from inference_pio.plugins.common.cpp_tokenizer_wrapper import CppTokenizer, cpp_tokenizer

    CPP_TOKENIZER_AVAILABLE = True
except ImportError:
    CPP_TOKENIZER_AVAILABLE = False
    CppTokenizer = None
    cpp_tokenizer = None

# Import libtokenizer wrapper (preferred)
try:
    from inference_pio.plugins.common.libtokenizer_wrapper import LibTokenizer, lib_tokenizer

    LIB_TOKENIZER_AVAILABLE = True
except ImportError:
    LIB_TOKENIZER_AVAILABLE = False
    LibTokenizer = None
    lib_tokenizer = None

logger = logging.getLogger(__name__)


# Special token IDs for Qwen3-VL-2B
SPECIAL_TOKENS = {
    "bos": 151643,
    "eos": 151645,
    "pad": 151646,
    "unk": 151647,
    "image": 151655,
    "video": 151656,
    "vision_start": 151652,
    "vision_end": 151653,
}


class Qwen3VLTokenizer:
    """
    Tokenizer for Qwen3-VL-2B model.

    Supports:
    - Fast C++ backend tokenization (when available)
    - Python fallback implementation
    - Special tokens handling
    - Batch encoding/decoding

    Attributes:
        vocab_size: Vocabulary size (151936)
        bos_token_id: BOS token ID
        eos_token_id: EOS token ID
        pad_token_id: PAD token ID
        unk_token_id: UNK token ID
    """

    def __init__(
        self,
        vocab_file: Optional[str] = None,
        merges_file: Optional[str] = None,
        use_cpp_backend: bool = True,
        special_tokens: Optional[Dict[str, int]] = None,
    ):
        """
        Initialize tokenizer.

        Args:
            vocab_file: Path to vocabulary file (JSON or TXT)
            merges_file: Path to BPE merges file (optional)
            use_cpp_backend: Use C++ backend if available
            special_tokens: Custom special tokens mapping
        """
        self.vocab_size = 151936
        self.use_cpp_backend = use_cpp_backend
        self.special_tokens = special_tokens or SPECIAL_TOKENS.copy()

        # LibTokenizer instance (preferred C++ backend)
        self.lib_tokenizer: Optional[LibTokenizer] = None

        # C++ tokenizer instance (fallback)
        self.cpp_tokenizer: Optional[CppTokenizer] = None

        # Python fallback vocab
        self.vocab: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: List[tuple] = []

        # Initialize libtokenizer backend if available (preferred)
        if use_cpp_backend and LIB_TOKENIZER_AVAILABLE:
            try:
                self.lib_tokenizer = LibTokenizer()

                # Initialize from vocab file if provided
                if vocab_file:
                    self._init_lib_tokenizer(vocab_file)

                logger.info("LibTokenizer backend initialized")

            except Exception as e:
                logger.warning(f"LibTokenizer initialization failed: {e}")
                self.lib_tokenizer = None

        # Initialize Python fallback vocab (needed for decode even with C++ backend)
        if vocab_file:
            self._init_python_tokenizer(vocab_file, merges_file)

        # Initialize CppTokenizer backend if libtokenizer not available
        if use_cpp_backend and not self.lib_tokenizer and CPP_TOKENIZER_AVAILABLE:
            try:
                self.cpp_tokenizer = CppTokenizer()

                # Set special tokens
                self.cpp_tokenizer.set_special_tokens(
                    self.special_tokens["bos"],
                    self.special_tokens["eos"],
                    self.special_tokens["pad"],
                    self.special_tokens["unk"],
                )

                # Initialize from vocab file if provided
                if vocab_file:
                    self._init_cpp_tokenizer(vocab_file)

                logger.info("C++ tokenizer backend initialized")

            except Exception as e:
                logger.warning(f"C++ tokenizer initialization failed: {e}, using Python fallback")
                self.cpp_tokenizer = None

    def _init_lib_tokenizer(self, vocab_file: str) -> bool:
        """
        Initialize LibTokenizer from vocabulary file.

        Args:
            vocab_file: Path to vocabulary file

        Returns:
            True if successful
        """
        if not self.lib_tokenizer:
            return False

        try:
            return self.lib_tokenizer.init_from_file(vocab_file)
        except Exception as e:
            logger.warning(f"LibTokenizer init_from_file failed: {e}")
            return False

    def _init_cpp_tokenizer(self, vocab_file: str) -> bool:
        """
        Initialize C++ tokenizer from vocabulary file.

        Args:
            vocab_file: Path to vocabulary file

        Returns:
            True if successful
        """
        if not self.cpp_tokenizer:
            return False

        try:
            # Check file format
            if vocab_file.endswith(".json"):
                # JSON format (HuggingFace tokenizer.json)
                return self._load_cpp_vocab_json(vocab_file)
            elif vocab_file.endswith(".txt"):
                # TXT format (one token per line)
                return self.cpp_tokenizer.init_from_file(vocab_file)
            else:
                # Try JSON first, then TXT
                if self._load_cpp_vocab_json(vocab_file):
                    return True
                return self.cpp_tokenizer.init_from_file(vocab_file)

        except Exception as e:
            logger.warning(f"Failed to initialize C++ tokenizer: {e}")
            return False

    def _load_cpp_vocab_json(self, vocab_file: str) -> bool:
        """
        Load vocabulary from HuggingFace tokenizer.json format.

        Args:
            vocab_file: Path to tokenizer.json

        Returns:
            True if successful
        """
        try:
            with open(vocab_file, "r", encoding="utf-8", errors="ignore") as f:
                tokenizer_data = json.load(f)

            # Extract vocabulary
            if not isinstance(tokenizer_data, dict):
                logger.warning(
                    f"Invalid tokenizer.json format: expected dict, got {type(tokenizer_data)}"
                )
                return False

            model_data = tokenizer_data.get("model", {})
            if not isinstance(model_data, dict):
                logger.warning(
                    f"Invalid tokenizer.json format: 'model' should be dict, got {type(model_data)}"
                )
                return False

            vocab = model_data.get("vocab", {})

            if not vocab:
                # Try flat structure
                vocab = tokenizer_data.get("vocab", {})

            if vocab:
                # Convert to list for C++ tokenizer
                vocab_list = [""] * len(vocab)
                for token, idx in vocab.items():
                    if 0 <= idx < len(vocab_list):
                        vocab_list[idx] = token

                # Initialize C++ tokenizer
                success = self.cpp_tokenizer.init_from_list(vocab_list)

                if success:
                    self.vocab_size = len(vocab_list)
                    logger.info(f"Loaded vocabulary with {self.vocab_size} tokens")

                return success

            return False

        except Exception as e:
            logger.warning(f"Failed to load vocab JSON: {e}")
            return False

    def _init_python_tokenizer(self, vocab_file: str, merges_file: Optional[str] = None):
        """
        Initialize Python fallback tokenizer.

        Args:
            vocab_file: Path to vocabulary file
            merges_file: Path to BPE merges file
        """
        try:
            if vocab_file.endswith(".json"):
                self._load_python_vocab_json(vocab_file)
            elif vocab_file.endswith(".txt"):
                self._load_python_vocab_txt(vocab_file)

            # Load BPE merges if provided
            if merges_file:
                self._load_bpe_merges(merges_file)

            logger.info(f"Python tokenizer initialized with {len(self.vocab)} tokens")

        except Exception as e:
            logger.warning(f"Python tokenizer initialization failed: {e}")

    def _load_python_vocab_json(self, vocab_file: str):
        """Load vocabulary from JSON file."""
        try:
            with open(vocab_file, "r", encoding="utf-8") as f:
                tokenizer_data = json.load(f)

            vocab = tokenizer_data.get("model", {}).get("vocab", {})
            if not vocab:
                vocab = tokenizer_data.get("vocab", {})

            self.vocab = vocab
            self.id_to_token = {idx: token for token, idx in vocab.items()}
            self.vocab_size = max(len(self.vocab), self.vocab_size)

        except Exception as e:
            logger.warning(f"Failed to load Python vocab JSON: {e}")

    def _load_python_vocab_txt(self, vocab_file: str):
        """Load vocabulary from TXT file (one token per line)."""
        try:
            with open(vocab_file, "r", encoding="utf-8") as f:
                lines = f.readlines()

            self.vocab = {line.strip(): idx for idx, line in enumerate(lines) if line.strip()}
            self.id_to_token = {idx: token for token, idx in self.vocab.items()}
            self.vocab_size = max(len(self.vocab), self.vocab_size)

        except Exception as e:
            logger.warning(f"Failed to load Python vocab TXT: {e}")

    def _load_bpe_merges(self, merges_file: str):
        """Load BPE merges file."""
        try:
            with open(merges_file, "r", encoding="utf-8") as f:
                lines = f.readlines()

            self.merges = []
            for line in lines:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split()
                    if len(parts) == 2:
                        self.merges.append((parts[0], parts[1]))

            logger.info(f"Loaded {len(self.merges)} BPE merges")

        except Exception as e:
            logger.warning(f"Failed to load BPE merges: {e}")

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = True,
        max_length: Optional[int] = None,
    ) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text string
            add_special_tokens: Add BOS/EOS tokens if True
            truncation: Truncate to max_length if True
            max_length: Maximum sequence length

        Returns:
            List of token IDs
        """
        if not text:
            return []

        # Try LibTokenizer backend first (preferred)
        if self.lib_tokenizer and self.lib_tokenizer.is_initialized():
            try:
                tokens = self.lib_tokenizer.encode(text, add_special_tokens=False)

                # Add special tokens manually if needed
                if add_special_tokens:
                    tokens = [self.special_tokens["bos"]] + tokens + [self.special_tokens["eos"]]

                # Truncate if needed
                if truncation and max_length:
                    tokens = tokens[:max_length]

                return tokens

            except Exception as e:
                logger.warning(f"LibTokenizer encode failed: {e}, trying C++ backend")

        # Try CppTokenizer backend
        if self.cpp_tokenizer and self.cpp_tokenizer.is_initialized():
            try:
                tokens = self.cpp_tokenizer.encode(text, add_special_tokens=False)

                # Add special tokens manually if needed
                if add_special_tokens:
                    tokens = [self.special_tokens["bos"]] + tokens + [self.special_tokens["eos"]]

                # Truncate if needed
                if truncation and max_length:
                    tokens = tokens[:max_length]

                return tokens

            except Exception as e:
                logger.warning(f"C++ encode failed: {e}, using Python fallback")

        # Python fallback
        tokens = self._encode_python(text)

        # Add special tokens
        if add_special_tokens:
            tokens = [self.special_tokens["bos"]] + tokens + [self.special_tokens["eos"]]

        # Truncate
        if truncation and max_length:
            tokens = tokens[:max_length]

        return tokens

    def _encode_python(self, text: str) -> List[int]:
        """
        Python fallback encoding.

        Uses simple word-level tokenization with vocab lookup.

        Args:
            text: Input text string

        Returns:
            List of token IDs
        """
        if not self.vocab:
            # No vocab loaded, use hash-based fallback
            return self._encode_hash_based(text)

        tokens = []

        # Try BPE encoding if merges available
        if self.merges:
            tokens = self._encode_bpe(text)
        else:
            # Word-level tokenization
            words = text.split()
            for word in words:
                # Try exact match
                if word in self.vocab:
                    tokens.append(self.vocab[word])
                else:
                    # Try lowercase
                    if word.lower() in self.vocab:
                        tokens.append(self.vocab[word.lower()])
                    else:
                        # Character-level fallback
                        for char in word:
                            if char in self.vocab:
                                tokens.append(self.vocab[char])
                            else:
                                tokens.append(self.special_tokens["unk"])

        return tokens

    def _encode_bpe(self, text: str) -> List[int]:
        """
        BPE (Byte-Pair Encoding) tokenization.

        Args:
            text: Input text string

        Returns:
            List of token IDs
        """
        # Split into characters
        word = tuple(text)

        # Apply merges
        for merge in self.merges:
            while True:
                try:
                    idx = word.index(merge)
                    word = word[:idx] + (merge[0] + merge[1],) + word[idx + 2 :]
                except ValueError:
                    break

        # Convert to IDs
        tokens = []
        for token in word:
            if token in self.vocab:
                tokens.append(self.vocab[token])
            else:
                tokens.append(self.special_tokens["unk"])

        return tokens

    def _encode_hash_based(self, text: str) -> List[int]:
        """
        Hash-based fallback encoding (no vocab required).

        Args:
            text: Input text string

        Returns:
            List of token IDs
        """
        tokens = []

        # Word-level tokenization
        words = text.split()
        for word in words:
            # Hash word to token ID
            token_id = abs(hash(word)) % 151000  # Keep within vocab range
            tokens.append(token_id)

        return tokens

    def decode(
        self,
        tokens: Union[List[int], int],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        """
        Decode token IDs to text.

        Args:
            tokens: List of token IDs or single ID
            skip_special_tokens: Skip BOS/EOS/PAD tokens if True
            clean_up_tokenization_spaces: Clean up extra spaces

        Returns:
            Decoded text string
        """
        if isinstance(tokens, int):
            tokens = [tokens]

        if not tokens:
            return ""

        # Use Python fallback for now (more stable)
        # C++ backend has memory management issues that need investigation
        return self._decode_python(tokens, skip_special_tokens, clean_up_tokenization_spaces)

    def _decode_python(
        self,
        tokens: List[int],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        """
        Python fallback decoding.

        Args:
            tokens: List of token IDs
            skip_special_tokens: Skip special tokens
            clean_up_tokenization_spaces: Clean up extra spaces

        Returns:
            Decoded text string
        """
        special_ids = set(self.special_tokens.values())

        result = []
        for token_id in tokens:
            if skip_special_tokens and token_id in special_ids:
                continue

            # Look up token string
            token_str = self.id_to_token.get(token_id, f"<tok_{token_id}>")
            result.append(token_str)

        text = "".join(result)

        if clean_up_tokenization_spaces:
            text = self._clean_up_text(text)

        return text

    def _clean_up_text(self, text: str) -> str:
        """
        Clean up tokenization artifacts.

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        # Remove extra spaces
        text = " ".join(text.split())

        # Fix common tokenization artifacts
        text = text.replace(" ,", ",")
        text = text.replace(" .", ".")
        text = text.replace(" ?", "?")
        text = text.replace(" !", "!")
        text = text.replace(" :", ":")
        text = text.replace(" ;", ";")
        text = text.replace(" '", "'")
        text = text.replace("' ", "'")
        text = text.replace("( ", "(")
        text = text.replace(" )", ")")

        return text

    def batch_encode(
        self,
        texts: List[str],
        add_special_tokens: bool = True,
        padding: bool = False,
        max_length: Optional[int] = None,
    ) -> List[List[int]]:
        """
        Encode batch of texts.

        Args:
            texts: List of text strings
            add_special_tokens: Add BOS/EOS tokens
            padding: Pad sequences to max_length
            max_length: Maximum sequence length

        Returns:
            List of token ID lists
        """
        encoded = []

        for text in texts:
            tokens = self.encode(text, add_special_tokens=add_special_tokens, max_length=max_length)
            encoded.append(tokens)

        # Pad if requested
        if padding and max_length:
            for i, tokens in enumerate(encoded):
                if len(tokens) < max_length:
                    encoded[i] = tokens + [self.special_tokens["pad"]] * (max_length - len(tokens))

        return encoded

    def batch_decode(
        self,
        token_lists: List[List[int]],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> List[str]:
        """
        Decode batch of token lists.

        Args:
            token_lists: List of token ID lists
            skip_special_tokens: Skip special tokens
            clean_up_tokenization_spaces: Clean up extra spaces

        Returns:
            List of decoded strings
        """
        return [
            self.decode(
                tokens,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            )
            for tokens in token_lists
        ]

    def convert_tokens_to_ids(self, tokens: Union[str, List[str]]) -> Union[int, List[int]]:
        """
        Convert token strings to IDs.

        Args:
            tokens: Token string or list of strings

        Returns:
            Token ID or list of IDs
        """
        if isinstance(tokens, str):
            return self.vocab.get(tokens, self.special_tokens["unk"])

        return [self.vocab.get(token, self.special_tokens["unk"]) for token in tokens]

    def convert_ids_to_tokens(self, ids: Union[int, List[int]]) -> Union[str, List[str]]:
        """
        Convert token IDs to strings.

        Args:
            ids: Token ID or list of IDs

        Returns:
            Token string or list of strings
        """
        if isinstance(ids, int):
            return self.id_to_token.get(ids, f"<tok_{ids}>")

        return [self.id_to_token.get(id_, f"<tok_{id_}>") for id_ in ids]

    @property
    def bos_token_id(self) -> int:
        """Get BOS token ID."""
        return self.special_tokens["bos"]

    @property
    def eos_token_id(self) -> int:
        """Get EOS token ID."""
        return self.special_tokens["eos"]

    @property
    def pad_token_id(self) -> int:
        """Get PAD token ID."""
        return self.special_tokens["pad"]

    @property
    def unk_token_id(self) -> int:
        """Get UNK token ID."""
        return self.special_tokens["unk"]

    @property
    def image_token_id(self) -> int:
        """Get image token ID."""
        return self.special_tokens["image"]

    @property
    def video_token_id(self) -> int:
        """Get video token ID."""
        return self.special_tokens["video"]

    def __len__(self) -> int:
        """Get vocabulary size."""
        return self.vocab_size


# Convenience function for creating tokenizer
def get_tokenizer(model_path: str, use_cpp_backend: bool = True) -> Qwen3VLTokenizer:
    """
    Create tokenizer from model path.

    Args:
        model_path: Path to model directory
        use_cpp_backend: Use C++ backend if available

    Returns:
        Qwen3VLTokenizer instance
    """
    # Try common tokenizer file locations
    tokenizer_files = [
        os.path.join(model_path, "tokenizer.json"),
        os.path.join(model_path, "vocab.json"),
        os.path.join(model_path, "vocab.txt"),
    ]

    vocab_file = None
    merges_file = None

    for file_path in tokenizer_files:
        if os.path.exists(file_path):
            vocab_file = file_path
            break

    # Check for merges file
    merges_path = os.path.join(model_path, "merges.txt")
    if os.path.exists(merges_path):
        merges_file = merges_path

    if not vocab_file:
        logger.warning(f"Tokenizer files not found in {model_path}, using fallback")
        return Qwen3VLTokenizer(use_cpp_backend=use_cpp_backend)

    return Qwen3VLTokenizer(
        vocab_file=vocab_file, merges_file=merges_file, use_cpp_backend=use_cpp_backend
    )


__all__ = [
    "Qwen3VLTokenizer",
    "get_tokenizer",
    "SPECIAL_TOKENS",
]
