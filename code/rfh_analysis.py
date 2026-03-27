#!/usr/bin/env python3
"""
Reasoning-Focus Head (RFH) Analysis for DeepSeek-R1-Distill-Qwen-14B.

Replicates the key finding from "From Reasoning to Answer" (EMNLP 2025):
Certain mid-layer attention heads consistently attend from answer tokens
to reasoning tokens — these are Reasoning-Focus Heads (RFHs).

Memory-safe: processes attention in layer chunks to stay within 60GB MPS limit.

Usage:
    source /opt/ml/venv/bin/activate
    python /opt/ml/rfh_analysis.py
"""

import sys
import os
os.environ["TRANSFORMERLENS_ALLOW_MPS"] = "1"

import json
import gc
import torch
import numpy as np
from pathlib import Path
from glob import glob

sys.path.insert(0, "/opt/ml")
sys.path.insert(0, "/opt/ml/repos/ACV/misc/R2A")

from memory_guard import (
    init_memory_guard, check_memory, cleanup_after_load,
    MAX_SEQ_LEN, MAX_ML_MEMORY_GB
)

init_memory_guard()

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_LOCAL = "/opt/ml/models/DeepSeek-R1-Distill-Qwen-7B"
ARCH_NAME = "Qwen/Qwen2.5-7B"
DEVICE = "mps"
TRACE_DIR = "/opt/ml/repos/ACV/misc/R2A/output/reasoning_traces"
OUTPUT_DIR = "/opt/ml/data"
LAYERS_PER_CHUNK = 14  # process 14 layers at a time (2 chunks for 28 layers)


def load_traces():
    """Load all valid 14B reasoning traces."""
    traces = []
    for fpath in sorted(glob(f"{TRACE_DIR}/MATH500/MATH-500_DeepSeek-R1-Distill-Qwen-7B_withR.jsonl")) + \
                  sorted(glob(f"{TRACE_DIR}/MATH-500_DeepSeek-R1-Distill-Qwen-7B_withR_*.jsonl")):
        with open(fpath) as f:
            for line in f:
                t = json.loads(line)
                resp = t.get("response", "")
                if "<think>" in resp and "</think>" in resp:
                    traces.append(t)
    print(f"Loaded {len(traces)} valid traces")
    return traces


def load_model():
    """Load model into TransformerLens."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformer_lens import HookedTransformer

    print(f"Loading model from {MODEL_LOCAL}...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_LOCAL, dtype=torch.float16, device_map="cpu", local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_LOCAL, local_files_only=True)
    check_memory("after HF load")

    model = HookedTransformer.from_pretrained(
        ARCH_NAME, hf_model=hf_model, tokenizer=tokenizer,
        device=DEVICE, dtype=torch.float16,
        n_ctx=4096,  # high ceiling — actual limit enforced by MAX_SEQ_LEN check
    )
    cleanup_after_load(hf_model)
    return model


def find_sections(text, model):
    """Find <think> and </think> token positions."""
    str_tokens = model.to_str_tokens(text)
    r_start = r_end = None
    for i, t in enumerate(str_tokens):
        if "<think>" in t and r_start is None:
            r_start = i
        if "</think>" in t:
            r_end = i
    if r_start is None or r_end is None:
        return None, None, None, None
    n_answer = len(str_tokens) - r_end - 1
    return str_tokens, r_start, r_end, n_answer


def compute_a2r_chunked(text, model):
    """Compute answer→reasoning attention per (layer, head), processing in chunks.

    Instead of caching all 48 layers' attention at once (~5GB),
    we run multiple forward passes, each hooking only LAYERS_PER_CHUNK layers.
    Memory per chunk: ~1.2GB instead of ~5GB.
    """
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads

    str_tokens, r_start, r_end, n_answer = find_sections(text, model)
    if r_start is None:
        return None

    tokens = model.to_tokens(text)
    if tokens.shape[1] > MAX_SEQ_LEN:
        return None  # too long

    answer_start = r_end + 1
    answer_end = tokens.shape[1]

    if answer_end - answer_start < 2:
        return None  # answer too short

    # Result array
    a2r = np.zeros((n_layers, n_heads))

    # Process in chunks of layers
    for chunk_start in range(0, n_layers, LAYERS_PER_CHUNK):
        chunk_end = min(chunk_start + LAYERS_PER_CHUNK, n_layers)
        chunk_layers = list(range(chunk_start, chunk_end))

        # Collect attention for this chunk only
        chunk_attn = {}

        def make_hook(layer_idx):
            def hook_fn(pattern, hook):
                # pattern: (batch, heads, seq, seq)
                # Compute mean attention from answer tokens to reasoning tokens
                a2r_slice = pattern[0, :, answer_start:answer_end, r_start+1:r_end]
                # Sum over reasoning positions, mean over answer positions
                a2r_val = a2r_slice.sum(dim=2).mean(dim=1)  # (heads,)
                chunk_attn[layer_idx] = a2r_val.detach().cpu().numpy()
            return hook_fn

        hooks = [
            (f"blocks.{l}.attn.hook_pattern", make_hook(l))
            for l in chunk_layers
        ]

        model.run_with_hooks(tokens, return_type=None, fwd_hooks=hooks)

        for l, vals in chunk_attn.items():
            a2r[l, :] = vals

        del chunk_attn
        torch.mps.empty_cache()

    return a2r


def main():
    print("=" * 60)
    print("RFH Analysis — DeepSeek-R1-Distill-Qwen-14B (48L, 40H)")
    print(f"Processing {LAYERS_PER_CHUNK} layers per chunk (memory-safe)")
    print("=" * 60)

    traces = load_traces()
    if not traces:
        print("No traces found. Run trace_collection.py first.")
        return

    # Load previous results if they exist (for incremental runs)
    prev_path = f"{OUTPUT_DIR}/all_a2r_7b.npy"
    prev_a2r = []
    prev_count = 0
    min_new_tokens = int(os.environ.get("MIN_NEW_TOKENS", "0"))
    if os.path.exists(prev_path) and min_new_tokens > 0:
        prev_a2r = list(np.load(prev_path))
        prev_count = len(prev_a2r)
        print(f"Loaded {prev_count} previous results. Only processing traces >= {min_new_tokens} tokens.")

    model = load_model()
    check_memory("model loaded")

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    all_a2r = list(prev_a2r)

    for i, trace in enumerate(traces):
        resp = trace["response"]
        tokens = model.to_tokens(resp)
        n_tok = tokens.shape[1]

        if n_tok > MAX_SEQ_LEN:
            print(f"  Trace {i}: {n_tok} tokens — skipping (>{MAX_SEQ_LEN})")
            continue

        # In incremental mode, skip traces that were already analyzed (short ones)
        if min_new_tokens > 0 and n_tok < min_new_tokens:
            continue

        print(f"  Trace {i}: {n_tok} tokens — ", end="", flush=True)

        try:
            a2r = compute_a2r_chunked(resp, model)
            if a2r is not None:
                all_a2r.append(a2r)
                print(f"OK (max a2r: {a2r.max():.3f})")
            else:
                print("skipped (no valid sections)")
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"OOM at {n_tok} tokens — skipping")
                torch.mps.empty_cache()
                gc.collect()
            else:
                raise

        check_memory(f"trace {i}")

    # Report results
    if not all_a2r:
        print("\nNo traces could be analyzed (all too long or missing sections).")
        print(f"Try increasing ML_MAX_SEQ_LEN (current: {MAX_SEQ_LEN}).")
        return

    avg_a2r = np.mean(all_a2r, axis=0)
    print(f"\n{'='*55}")
    print(f"RESULTS: Averaged across {len(all_a2r)} traces")
    print(f"{'='*55}")

    # Top 10 RFHs
    flat_indices = np.argsort(avg_a2r.flatten())[-10:][::-1]
    print(f"\nTop 10 Reasoning-Focus Heads:")
    print(f"{'Rank':>4} | {'Layer':>5}.{'Head':>4} | {'Avg A→R Attn':>13}")
    print("-" * 42)
    for rank, idx in enumerate(flat_indices, 1):
        layer = idx // n_heads
        head = idx % n_heads
        print(f"{rank:>4} | L{layer:>3}.H{head:<3} | {avg_a2r[layer, head]:>12.4f}")

    rfh_layers = [idx // n_heads for idx in flat_indices]
    print(f"\nRFH layer range: {min(rfh_layers)}-{max(rfh_layers)}")
    print(f"Mean RFH layer: {np.mean(rfh_layers):.1f}")
    print(f"Paper prediction (scaled): ~24-40 of 48")

    # Per-layer average
    layer_avg = avg_a2r.mean(axis=1)
    print(f"\nPer-layer mean A→R attention:")
    for layer in range(n_layers):
        bar = "█" * int(layer_avg[layer] / max(layer_avg.max(), 1e-8) * 30)
        if layer < 3 or layer >= n_layers - 3 or layer % 4 == 0:
            print(f"  L{layer:>3} | {layer_avg[layer]:.4f} | {bar}")

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(f"{OUTPUT_DIR}/avg_a2r_14b.npy", avg_a2r)
    np.save(f"{OUTPUT_DIR}/all_a2r_14b.npy", np.array(all_a2r))
    print(f"\nSaved to {OUTPUT_DIR}/")
    check_memory("final")


if __name__ == "__main__":
    main()
