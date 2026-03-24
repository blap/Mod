"""
Python Wrapper for libtokenizer.dll

Direct wrapper for the C++ tokenizer library.

Usage:
    from inference_pio.plugins.common.libtokenizer_wrapper import LibTokenizer

    tokenizer = LibTokenizer()
    tokenizer.init_from_file("vocab.json")
    tokens = tokenizer.encode("Hello world")
    text = tokenizer.decode(tokens)
"""

import ctypes
import os
from typing import List, Optional, Union


class LibTokenizer:
    """
    Python wrapper for libtokenizer.dll.
    """

    _instance: Optional["LibTokenizer"] = None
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
            vocab_file: Path to vocabulary file (JSON or TXT)
            lib_path: Path to C++ library (auto-detected if None)
        """
        if LibTokenizer._initialized:
            return

        self.lib = self._load_library(lib_path)
        self.tokenizer = None
        self.vocab_size = 0

        # Setup function signatures
        self._setup_signatures()

        # Initialize from vocab file if provided
        if vocab_file and self.lib:
            self.init_from_file(vocab_file)

        LibTokenizer._initialized = True

    def _load_library(self, lib_path: Optional[str] = None) -> Optional[ctypes.CDLL]:
        """Load the C++ tokenizer library."""
        if lib_path and os.path.exists(lib_path):
            try:
                return ctypes.CDLL(lib_path)
            except OSError:
                return None

        # Try common library names and locations
        lib_names = ["libtokenizer.dll", "tokenizer.dll"]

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

        return None

    def _setup_signatures(self):
        """Setup ctypes function signatures."""
        if self.lib is None:
            return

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

    def init_from_file(self, vocab_file: str) -> bool:
        """Initialize tokenizer from vocabulary file."""
        if self.lib is None:
            return False

        if not os.path.exists(vocab_file):
            return False

        try:
            # Destroy existing tokenizer if any
            if self.tokenizer:
                self.lib.destroy_tokenizer(self.tokenizer)
                self.tokenizer = None

            # Create new tokenizer
            vocab_path_c = vocab_file.encode("utf-8")
            self.tokenizer = self.lib.create_tokenizer_from_files(vocab_path_c, None)

            if self.tokenizer:
                self.vocab_size = self.lib.tokenizer_get_vocab_size(self.tokenizer)
                return True
            return False

        except Exception as e:
            print(f"[LibTokenizer] init_from_file error: {e}")
            return False

    def is_initialized(self) -> bool:
        """Check if tokenizer is initialized."""
        if self.lib is None or self.tokenizer is None:
            return False
        return self.lib.tokenizer_is_initialized(self.tokenizer) == 1

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Encode text to token IDs."""
        if not text or self.tokenizer is None:
            return []

        try:
            num_tokens = ctypes.c_size_t(0)
            add_bos = 1 if add_special_tokens else 0
            add_eos = 0  # Don't add EOS by default

            tokens_ptr = self.lib.encode(
                self.tokenizer, text.encode("utf-8"), ctypes.byref(num_tokens), add_bos, add_eos
            )

            if not tokens_ptr:
                return []

            # Convert to Python list
            tokens = []
            for i in range(num_tokens.value):
                tokens.append(tokens_ptr[i])

            # Free C array
            self.lib.free_int_array(tokens_ptr)

            return tokens

        except Exception as e:
            print(f"[LibTokenizer] encode error: {e}")
            return []

    def decode(self, tokens: Union[List[int], int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text."""
        if isinstance(tokens, int):
            tokens = [tokens]

        if not tokens or self.tokenizer is None:
            return ""

        try:
            # Convert to C array
            c_tokens = (ctypes.c_int32 * len(tokens))(*tokens)
            c_text = self.lib.decode(self.tokenizer, c_tokens, len(tokens))

            if not c_text:
                return ""

            # Copy result
            result = c_text.decode("utf-8")

            # Free C string
            self.lib.free_string(c_text)

            return result

        except Exception as e:
            print(f"[LibTokenizer] decode error: {e}")
            return ""

    def decode_token(self, token_id: int) -> str:
        """Decode single token ID to string."""
        if self.tokenizer is None:
            return f"<tok_{token_id}>"

        try:
            # Use get_token_by_id
            self.lib.get_token_by_id.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.lib.get_token_by_id.restype = ctypes.c_char_p

            c_token = self.lib.get_token_by_id(self.tokenizer, token_id)
            if c_token:
                return c_token.decode("utf-8")
            return f"<tok_{token_id}>"

        except Exception:
            return f"<tok_{token_id}>"

    @property
    def bos_token_id(self) -> int:
        """Get BOS token ID."""
        if self.lib and self.tokenizer:
            return self.lib.tokenizer_get_bos(self.tokenizer)
        return 151643

    @property
    def eos_token_id(self) -> int:
        """Get EOS token ID."""
        if self.lib and self.tokenizer:
            return self.lib.tokenizer_get_eos(self.tokenizer)
        return 151645

    def __del__(self):
        """Cleanup."""
        if self.lib and self.tokenizer:
            try:
                self.lib.destroy_tokenizer(self.tokenizer)
            except Exception:
                pass


# Singleton instance
lib_tokenizer = LibTokenizer()


__all__ = ["LibTokenizer", "lib_tokenizer"]
