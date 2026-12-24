"""Bundled SMuT v2 streaming KV staleness guard and evaluation harness helpers."""

from .bench_smut_v2_harnesses import (
    CoarseToFineFovealPipeline,
    FovealConfig,
    compute_log_mel_spectrogram,
    compute_screenspot_click_acc,
)
from .staleness_guard import StalenessGuardConfig, run_100_frame_drift_benchmark

__all__ = [
    "CoarseToFineFovealPipeline",
    "FovealConfig",
    "StalenessGuardConfig",
    "compute_log_mel_spectrogram",
    "compute_screenspot_click_acc",
    "run_100_frame_drift_benchmark",
]
