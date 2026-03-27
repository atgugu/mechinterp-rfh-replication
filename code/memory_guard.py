"""
Memory guard for ML experiments on Apple M3 Max (128GB unified memory).

Usage:
    from memory_guard import init_memory_guard, check_memory, estimate_cache_memory

    init_memory_guard()  # Call at script start — sets hard MPS limit
    check_memory("after model load")  # Print current usage

Configure via environment variables:
    ML_MEMORY_LIMIT_GB=60   # Hard limit for MPS allocations (default: 60)
    ML_MAX_SEQ_LEN=1500     # Max tokens before truncation (default: 1500)
"""

import os
import gc
import torch
import psutil

MAX_ML_MEMORY_GB = float(os.environ.get("ML_MEMORY_LIMIT_GB", "60"))
MAX_SEQ_LEN = int(os.environ.get("ML_MAX_SEQ_LEN", "5000"))

_initialized = False


def init_memory_guard():
    """Set hard MPS memory limit. Call once at script start."""
    global _initialized
    if _initialized:
        return

    if not torch.backends.mps.is_available():
        print("Memory guard: MPS not available, skipping")
        _initialized = True
        return

    recommended = torch.mps.recommended_max_memory() / 1e9
    fraction = MAX_ML_MEMORY_GB / recommended
    fraction = min(fraction, 1.0)
    torch.mps.set_per_process_memory_fraction(fraction)
    _initialized = True

    print(f"Memory guard: {MAX_ML_MEMORY_GB:.0f}GB limit "
          f"({fraction:.0%} of {recommended:.0f}GB recommended)")
    print(f"Max sequence length: {MAX_SEQ_LEN} tokens")
    check_memory("init")


def check_memory(label=""):
    """Print MPS and system memory usage. Returns MPS allocated in GB."""
    mps_gb = torch.mps.current_allocated_memory() / 1e9
    driver_gb = torch.mps.driver_allocated_memory() / 1e9
    sys_mem = psutil.virtual_memory()
    sys_used_gb = sys_mem.used / 1e9
    sys_pct = sys_mem.percent

    print(f"[MEM {label}] MPS: {mps_gb:.1f}GB (driver: {driver_gb:.1f}GB) | "
          f"System: {sys_used_gb:.0f}/{sys_mem.total/1e9:.0f}GB ({sys_pct:.0f}%)")

    if sys_pct > 85:
        print("  WARNING: System memory pressure >85%! Consider reducing workload.")
    if sys_pct > 92:
        print("  CRITICAL: System memory >92%! Risk of crash. Freeing caches...")
        torch.mps.empty_cache()
        gc.collect()

    return mps_gb


def estimate_cache_memory(n_layers, n_heads, seq_len, d_model, dtype_bytes=2):
    """Estimate TransformerLens cache memory in GB.

    Returns dict with component breakdown.
    """
    attn_patterns = n_layers * n_heads * seq_len * seq_len * dtype_bytes
    resid_stream = n_layers * seq_len * d_model * dtype_bytes
    total = (attn_patterns + resid_stream) / 1e9

    result = {
        "attn_patterns_gb": attn_patterns / 1e9,
        "resid_stream_gb": resid_stream / 1e9,
        "total_gb": total,
    }

    print(f"Cache estimate (seq_len={seq_len}):")
    print(f"  Attention patterns: {result['attn_patterns_gb']:.1f}GB")
    print(f"  Residual stream:    {result['resid_stream_gb']:.1f}GB")
    print(f"  Total:              {result['total_gb']:.1f}GB")

    if total > MAX_ML_MEMORY_GB * 0.3:
        print(f"  WARNING: Cache would use >{MAX_ML_MEMORY_GB*0.3:.0f}GB "
              f"({total/MAX_ML_MEMORY_GB:.0%} of memory budget)")

    return result


def cleanup_after_load(hf_model_ref):
    """Delete HF model reference and free memory after HookedTransformer conversion."""
    del hf_model_ref
    gc.collect()
    torch.mps.empty_cache()
    check_memory("after cleanup")


def truncate_tokens(tokens, model=None):
    """Truncate token tensor to MAX_SEQ_LEN. Returns truncated tensor."""
    if tokens.shape[1] <= MAX_SEQ_LEN:
        return tokens

    orig_len = tokens.shape[1]
    tokens = tokens[:, :MAX_SEQ_LEN]
    print(f"Truncated {orig_len} → {MAX_SEQ_LEN} tokens")
    return tokens
