"""
Qwen3-VL-2B Constants - Model Architecture Configuration

All constants are plain Python values, no external dependencies.
"""

# ============================================================================
# Text Model Architecture
# ============================================================================

VOCAB_SIZE = 151936
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 5632
NUM_HIDDEN_LAYERS = 28
NUM_ATTENTION_HEADS = 16
NUM_KEY_VALUE_HEADS = 8
HEAD_DIM = 128  # hidden_size // num_attention_heads = 2048 // 16 = 128
RMS_NORM_EPS = 1e-6
ROPE_THETA = 10000.0
MAX_POSITION_EMBEDDINGS = 32768

# Interleaved MRoPE
MRope_DIMS = [24, 20, 20]
MROPE_SECTION = [24, 20, 20]  # Alias for compatibility
MROPE_INTERLEAVED = True

# ============================================================================
# Vision Encoder (SigLIP2-based)
# ============================================================================

VISION_HIDDEN_SIZE = 1024
VISION_NUM_HEADS = 16
VISION_NUM_LAYERS = 24
VISION_INTERMEDIATE_SIZE = 4096
VISION_IMAGE_SIZE = 384
VISION_PATCH_SIZE = 14
VISION_IN_CHANNELS = 3
VISION_NUM_POSITION_EMBEDDINGS = 729
VISION_LAYER_NORM_EPS = 1e-6
VISION_HIDDEN_ACT = "gelu_pytorch_tanh"

# ============================================================================
# Multimodal Projector
# ============================================================================

PROJECTOR_HIDDEN_SIZE = 2048
PROJECTOR_INTERMEDIATE_SIZE = 5632
DEEPSTACK_LAYERS = 3
DEEPSTACK_VISUAL_INDEXES = [0, 1, 2]  # First 3 decoder layers

# ============================================================================
# Generation Configuration
# ============================================================================

MAX_NEW_TOKENS = 512
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 50
DEFAULT_PAD_TOKEN_ID = 151643
DEFAULT_EOS_TOKEN_ID = 151645

# ============================================================================
# Model Paths
# ============================================================================

DEFAULT_MODEL_PATH = "models/Qwen3-VL-2B"
DEFAULT_CONFIG_PATH = "models/Qwen3-VL-2B/config.json"
DEFAULT_TOKENIZER_PATH = "models/Qwen3-VL-2B/tokenizer.json"

# ============================================================================
# Merger / Multimodal Projector
# ============================================================================

MERGER_HIDDEN_SIZE = 2048
MERGER_INTERMEDIATE_SIZE = 5632
MERGER_VISION_HIDDEN_SIZE = 1024
COMPRESSION_RATIO = 2  # 2x2 patch compression
MERGER_MERGED_HIDDEN_SIZE = 2048
MERGER_HIDDEN_ACT = "gelu_pytorch_tanh"
MERGER_LAYER_NORM_EPS = 1e-6

# ============================================================================
# Token IDs
# ============================================================================

IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656
VISION_START_TOKEN_ID = 151652
VISION_END_TOKEN_ID = 151653
BOS_TOKEN_ID = 151643
EOS_TOKEN_ID = 151645

# ============================================================================
# DeepStack
# ============================================================================

DEEPSTACK_VISUAL_INDEXES = [0, 1, 2]  # First 3 layers

# ============================================================================
# Optimization Flags
# ============================================================================

USE_FLASH_ATTENTION_2 = True
ENABLE_DISK_OFFLOADING = False
ENABLE_CONTINUOUS_NAS = False
ENABLE_ASYNC_MULTIMODAL = True

# ============================================================================
# Initialization
# ============================================================================

INITIALIZER_RANGE = 0.02
ATTENTION_DROPOUT = 0.0

# ============================================================================
# Data Types
# ============================================================================

DEFAULT_DTYPE = "float32"
DEFAULT_DEVICE = "cpu"

# ============================================================================
# Cache
# ============================================================================

USE_CACHE = True

# ============================================================================
# Metadata
# ============================================================================

MODEL_ARCHITECTURE = "qwen3_vl"
MODEL_TYPE = "vision-language"
TRANSFORMERS_VERSION = "4.37.0"
TIE_WORD_EMBEDDINGS = False

# ============================================================================
# GQA
# ============================================================================

ATTENTION_BIAS = False

# ============================================================================
# Model Name
# ============================================================================

MODEL_NAME = "Qwen3-VL-2B"
