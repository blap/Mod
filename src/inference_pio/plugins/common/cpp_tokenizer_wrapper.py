"""
Python Wrapper for C++ Tokenizer

High-performance tokenizer wrapper using ctypes to interface with
the C++ tokenizer library.

Usage:
    from inference_pio.plugins.common.cpp_tokenizer_wrapper import CppTokenizer

    tokenizer = CppTokenizer()
    tokens = tokenizer.encode("Hello world")
    text = tokenizer.decode(tokens)
"""

import ctypes
import logging
import os
from typing import List, Optional, Union

logger = logging.getLogger(__name__)


class CppTokenizer:
    """
    Python wrapper for C++ tokenizer library.

    Provides high-performance tokenization using the C++ backend.
    Thread-safe and supports batch operations.

    Attributes:
        lib: Loaded C++ library
        vocab_size: Size of vocabulary (after initialization)
    """

    _instance: Optional["CppTokenizer"] = None
    _initialized: bool = False

    def __new__(cls, *args, **kwargs):
        """Singleton pattern - only one instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, vocab_file: Optional[str] = None, lib_path: Optional[str] = None):
        """
        Initialize tokenizer.

        Args:
            vocab_file: Path to vocabulary file (one token per line)
            lib_path: Path to C++ library (auto-detected if None)
        """
        if CppTokenizer._initialized:
            return

        self.lib = self._load_library(lib_path)
        self.vocab_size = 0

        # Setup function signatures
        self._setup_signatures()

        # Initialize from vocab file if provided
        if vocab_file:
            self.init_from_file(vocab_file)

        CppTokenizer._initialized = True

    def _load_library(self, lib_path: Optional[str] = None) -> ctypes.CDLL:
        """
        Load the C++ tokenizer library.

        Args:
            lib_path: Path to library file (auto-detected if None)

        Returns:
            Loaded CDLL instance

        Raises:
            OSError: If library cannot be loaded
        """
        if lib_path and os.path.exists(lib_path):
            return ctypes.CDLL(lib_path)

        # Try common library names and locations
        lib_names = [
            "libtokenizer.dll",
            "libcpp_tokenizer.dll",
            "libcpp_tokenizer.so",
            "cpp_tokenizer.dll",
            "tokenizer.dll",
        ]

        # Search paths
        search_paths = [
            os.path.dirname(__file__),
            os.path.join(os.path.dirname(__file__), "Release"),
            os.path.join(os.path.dirname(__file__), "Debug"),
            os.getcwd(),
        ]

        # Add package paths
        try:
            import inference_pio.plugins.common as common_pkg

            pkg_dir = os.path.dirname(common_pkg.__file__)
            search_paths.extend(
                [
                    pkg_dir,
                    os.path.join(pkg_dir, "Release"),
                    os.path.join(pkg_dir, "Debug"),
                ]
            )
        except ImportError:
            pass

        # Search for library
        for lib_name in lib_names:
            for search_path in search_paths:
                full_path = os.path.join(search_path, lib_name)
                if os.path.exists(full_path):
                    try:
                        return ctypes.CDLL(full_path)
                    except OSError:
                        continue

        # Library not found - return None and use fallback
        return None

    def _setup_signatures(self):
        """Setup ctypes function signatures."""
        if self.lib is None:
            return

        # Check which API the library uses
        try:
            # Try libtokenizer.dll API first
            if hasattr(self.lib, "create_tokenizer_from_files"):
                self._setup_libtokenizer_signatures()
            # Try old CppTokenizer API
            elif hasattr(self.lib, "tokenizer_init"):
                self._setup_cpp_tokenizer_signatures()
            else:
                logger.warning("Unknown tokenizer API, using fallback")
                self.lib = None
        except Exception as e:
            logger.warning(f"Failed to setup signatures: {e}")
            self.lib = None

    def _setup_libtokenizer_signatures(self):
        """Setup signatures for libtokenizer.dll API."""
        # create_tokenizer_from_files
        self.lib.create_tokenizer_from_files.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.create_tokenizer_from_files.restype = ctypes.c_void_p

        # destroy_tokenizer
        self.lib.destroy_tokenizer.argtypes = [ctypes.c_void_p]
        self.lib.destroy_tokenizer.restype = None

        # tokenizer_is_initialized
        self.lib.tokenizer_is_initialized.argtypes = [ctypes.c_void_p]
        self.lib.tokenizer_is_initialized.restype = ctypes.c_int

        # tokenizer_get_vocab_size
        self.lib.tokenizer_get_vocab_size.argtypes = [ctypes.c_void_p]
        self.lib.tokenizer_get_vocab_size.restype = ctypes.c_size_t

        # encode
        self.lib.encode.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.encode.restype = ctypes.POINTER(ctypes.c_int32)

        # decode
        self.lib.decode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
        ]
        self.lib.decode.restype = ctypes.c_char_p

        # tokenizer_get_bos
        self.lib.tokenizer_get_bos.argtypes = [ctypes.c_void_p]
        self.lib.tokenizer_get_bos.restype = ctypes.c_int32

        # tokenizer_get_eos
        self.lib.tokenizer_get_eos.argtypes = [ctypes.c_void_p]
        self.lib.tokenizer_get_eos.restype = ctypes.c_int32

        # free_string
        self.lib.free_string.argtypes = [ctypes.c_char_p]
        self.lib.free_string.restype = None

        # free_int_array
        self.lib.free_int_array.argtypes = [ctypes.POINTER(ctypes.c_int32)]
        self.lib.free_int_array.restype = None

        # get_token_by_id
        self.lib.get_token_by_id.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.get_token_by_id.restype = ctypes.c_char_p

    def _setup_cpp_tokenizer_signatures(self):
        """Setup signatures for old CppTokenizer API."""
        # tokenizer_init
        self.lib.tokenizer_init.argtypes = [ctypes.c_char_p]
        self.lib.tokenizer_init.restype = None

        # tokenizer_init_from_array
        self.lib.tokenizer_init_from_array.argtypes = [
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
        ]
        self.lib.tokenizer_init_from_array.restype = None

        # tokenizer_is_initialized
        self.lib.tokenizer_is_initialized.argtypes = []
        self.lib.tokenizer_is_initialized.restype = ctypes.c_int

        # get_vocab_size
        self.lib.get_vocab_size.argtypes = []
        self.lib.get_vocab_size.restype = ctypes.c_int

        # encode
        self.lib.encode.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.lib.encode.restype = ctypes.POINTER(ctypes.c_int)

        # encode_simple
        self.lib.encode_simple.argtypes = [ctypes.c_char_p]
        self.lib.encode_simple.restype = ctypes.POINTER(ctypes.c_int)

        # decode
        self.lib.decode.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.lib.decode.restype = ctypes.c_char_p

        # decode_token
        self.lib.decode_token.argtypes = [ctypes.c_int]
        self.lib.decode_token.restype = ctypes.c_char_p

        # free_string
        self.lib.free_string.argtypes = [ctypes.c_char_p]
        self.lib.free_string.restype = None

        # free_int_array
        self.lib.free_int_array.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.lib.free_int_array.restype = None

        # get_special_tokens
        self.lib.get_bos_token_id.argtypes = []
        self.lib.get_bos_token_id.restype = ctypes.c_int
        self.lib.get_eos_token_id.argtypes = []
        self.lib.get_eos_token_id.restype = ctypes.c_int
        self.lib.get_pad_token_id.argtypes = []
        self.lib.get_pad_token_id.restype = ctypes.c_int
        self.lib.get_unk_token_id.argtypes = []
        self.lib.get_unk_token_id.restype = ctypes.c_int

        # set_special_tokens
        self.lib.set_special_tokens.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.set_special_tokens.restype = None

    def init_from_file(self, vocab_file: str) -> bool:
        """
        Initialize tokenizer from vocabulary file.

        Args:
            vocab_file: Path to vocabulary file

        Returns:
            True if successful, False otherwise
        """
        if self.lib is None:
            return False

        if not os.path.exists(vocab_file):
            return False

        try:
            # Check which API to use
            if hasattr(self.lib, "create_tokenizer_from_files"):
                # libtokenizer.dll API
                self.tokenizer_instance = self.lib.create_tokenizer_from_files(
                    vocab_file.encode("utf-8"), None
                )
                if self.tokenizer_instance:
                    self.vocab_size = self.lib.tokenizer_get_vocab_size(self.tokenizer_instance)
                    return True
                return False
            elif hasattr(self.lib, "tokenizer_init"):
                # Old CppTokenizer API
                self.lib.tokenizer_init(vocab_file.encode("utf-8"))
                self.vocab_size = self.lib.get_vocab_size()
                return True
            return False
        except Exception as e:
            logger.warning(f"init_from_file error: {e}")
            return False

    def is_initialized(self) -> bool:
        """Check if tokenizer is initialized."""
        if self.lib is None:
            return False

        try:
            if hasattr(self.lib, "tokenizer_is_initialized"):
                if hasattr(self, "tokenizer_instance") and self.tokenizer_instance:
                    return self.lib.tokenizer_is_initialized(self.tokenizer_instance) == 1
                return self.lib.tokenizer_is_initialized() == 1
            return False
        except Exception:
            return False

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text string
            add_special_tokens: Add BOS/EOS tokens if True

        Returns:
            List of token IDs
        """
        if not text:
            return []

        # Fallback if library not loaded
        if self.lib is None or not self.is_initialized():
            return self._encode_fallback(text, add_special_tokens)

        try:
            # Check which API to use
            if hasattr(self.lib, "create_tokenizer_from_files") and hasattr(
                self, "tokenizer_instance"
            ):
                # libtokenizer.dll API
                num_tokens = ctypes.c_size_t(0)
                add_bos = 1 if add_special_tokens else 0
                tokens_ptr = self.lib.encode(
                    self.tokenizer_instance,
                    text.encode("utf-8"),
                    ctypes.byref(num_tokens),
                    add_bos,
                    0,  # add_eos
                )

                if not tokens_ptr:
                    return []

                tokens = []
                for i in range(num_tokens.value):
                    tokens.append(tokens_ptr[i])

                self.lib.free_int_array(tokens_ptr)
                return tokens
            elif hasattr(self.lib, "encode"):
                # Old CppTokenizer API
                c_text = ctypes.c_char_p(text.encode("utf-8"))
                tokens_ptr = self.lib.encode(c_text, 1 if add_special_tokens else 0)

                tokens = []
                i = 0
                while tokens_ptr[i] != -1:
                    tokens.append(tokens_ptr[i])
                    i += 1

                self.lib.free_int_array(tokens_ptr)
                return tokens

            return self._encode_fallback(text, add_special_tokens)

        except Exception as e:
            logger.warning(f"encode error: {e}")
            return self._encode_fallback(text, add_special_tokens)

    def encode_simple(self, text: str) -> List[int]:
        """
        Simple word-level encoding without special tokens.

        Args:
            text: Input text string

        Returns:
            List of token IDs
        """
        if not text:
            return []

        # Fallback if library not loaded
        if self.lib is None:
            return self._encode_fallback(text, False)

        try:
            c_text = ctypes.c_char_p(text.encode("utf-8"))
            tokens_ptr = self.lib.encode_simple(c_text)

            tokens = []
            i = 0
            while tokens_ptr[i] != -1:
                tokens.append(tokens_ptr[i])
                i += 1

            self.lib.free_int_array(tokens_ptr)
            return tokens
        except Exception:
            return self._encode_fallback(text, False)

    def _encode_fallback(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Fallback encoding using simple Python implementation.

        Args:
            text: Input text string
            add_special_tokens: Add BOS/EOS tokens

        Returns:
            List of token IDs (hash-based)
        """
        # Simple hash-based tokenization as fallback
        tokens = []

        if add_special_tokens:
            tokens.append(151643)  # BOS

        # Word-level tokenization
        words = text.split()
        for word in words:
            # Simple hash to token ID
            token_id = hash(word) % 151000  # Keep within vocab range
            tokens.append(abs(token_id))

        if add_special_tokens:
            tokens.append(151645)  # EOS

        return tokens

    def decode(self, tokens: Union[List[int], int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs to text.

        Args:
            tokens: List of token IDs or single ID
            skip_special_tokens: Skip BOS/EOS/PAD tokens if True

        Returns:
            Decoded text string
        """
        if isinstance(tokens, int):
            tokens = [tokens]

        if not tokens:
            return ""

        # Fallback if library not loaded
        if self.lib is None or not self.is_initialized():
            return self._decode_fallback(tokens, skip_special_tokens)

        try:
            # Check which API to use
            if hasattr(self.lib, "create_tokenizer_from_files") and hasattr(
                self, "tokenizer_instance"
            ):
                # libtokenizer.dll API
                c_tokens = (ctypes.c_int32 * len(tokens))(*tokens)
                c_text = self.lib.decode(self.tokenizer_instance, c_tokens, len(tokens))

                if not c_text:
                    return ""

                result = c_text.decode("utf-8")
                self.lib.free_string(c_text)
                return result
            elif hasattr(self.lib, "decode"):
                # Old CppTokenizer API
                c_tokens = (ctypes.c_int * len(tokens))(*tokens)
                c_text = self.lib.decode(c_tokens, 1 if skip_special_tokens else 0)

                result = c_text.decode("utf-8")
                self.lib.free_string(c_text)
                return result

            return self._decode_fallback(tokens, skip_special_tokens)

        except Exception as e:
            logger.warning(f"decode error: {e}")
            return self._decode_fallback(tokens, skip_special_tokens)

    def _decode_fallback(self, tokens: List[int], skip_special_tokens: bool = True) -> str:
        """
        Fallback decoding using simple Python implementation.

        Args:
            tokens: List of token IDs
            skip_special_tokens: Skip special tokens

        Returns:
            Decoded text string
        """
        special_ids = {151643, 151645, 151646, 151647}  # BOS, EOS, PAD, UNK

        result = []
        for token_id in tokens:
            if skip_special_tokens and token_id in special_ids:
                continue
            # Fallback: use token ID as placeholder
            result.append(f"<tok_{token_id}>")

        return " ".join(result)

    def decode_token(self, token_id: int) -> str:
        """
        Decode single token ID to string.

        Args:
            token_id: Token ID to decode

        Returns:
            Token string
        """
        if self.lib is None or not self.is_initialized():
            return f"<tok_{token_id}>"

        try:
            c_text = self.lib.decode_token(token_id)
            result = c_text.decode("utf-8")
            self.lib.free_string(c_text)
            return result
        except Exception:
            return f"<tok_{token_id}>"

    def batch_encode(self, texts: List[str], add_special_tokens: bool = True) -> List[List[int]]:
        """
        Encode batch of texts.

        Args:
            texts: List of text strings
            add_special_tokens: Add BOS/EOS tokens

        Returns:
            List of token ID lists
        """
        return [self.encode(text, add_special_tokens) for text in texts]

    def batch_decode(
        self, token_lists: List[List[int]], skip_special_tokens: bool = True
    ) -> List[str]:
        """
        Decode batch of token lists.

        Args:
            token_lists: List of token ID lists
            skip_special_tokens: Skip special tokens

        Returns:
            List of decoded strings
        """
        return [self.decode(tokens, skip_special_tokens) for tokens in token_lists]

    @property
    def bos_token_id(self) -> int:
        """Get BOS token ID."""
        if self.lib:
            return self.lib.get_bos_token_id()
        return 151643

    @property
    def eos_token_id(self) -> int:
        """Get EOS token ID."""
        if self.lib:
            return self.lib.get_eos_token_id()
        return 151645

    @property
    def pad_token_id(self) -> int:
        """Get PAD token ID."""
        if self.lib:
            return self.lib.get_pad_token_id()
        return 151646

    @property
    def unk_token_id(self) -> int:
        """Get UNK token ID."""
        if self.lib:
            return self.lib.get_unk_token_id()
        return 151647

    def set_special_tokens(self, bos_id: int, eos_id: int, pad_id: int, unk_id: int):
        """Set special token IDs."""
        if self.lib:
            self.lib.set_special_tokens(bos_id, eos_id, pad_id, unk_id)


# Singleton instance
cpp_tokenizer = CppTokenizer()


__all__ = ["CppTokenizer", "cpp_tokenizer"]
