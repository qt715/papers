"""SMuT-Arch v2.1 (Track B): Hybrid Local-Window / 2D-GDN Bottom + Global-Top Edge ViT."""
from .smut_arch_vit import (
    CompressedTopKVCache,
    GatedDeltaNet2D,
    SMuTArchConfig,
    SMuTArchOutput,
    SMuTArchState,
    SMuTArchViT,
    WindowAttention2D,
    estimate_dense_v1_kv_bytes,
    estimate_smut_arch_kv_bytes,
)

__all__ = [
    "CompressedTopKVCache",
    "GatedDeltaNet2D",
    "SMuTArchConfig",
    "SMuTArchOutput",
    "SMuTArchState",
    "SMuTArchViT",
    "WindowAttention2D",
    "estimate_dense_v1_kv_bytes",
    "estimate_smut_arch_kv_bytes",
]
