import importlib.metadata
from .flash_triton import FlashAttentionFunc
from .naive_model import NaiveModel

__version__ = importlib.metadata.version("cs336-systems")

__all__ = ["FlashAttentionFunc", "NaiveModel"]