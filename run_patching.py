#!/usr/bin/env python3
"""
Activation Patching Replication — Paper 1: "From Reasoning to Answer" (EMNLP 2025)

Patches residual stream activations from corrupted → clean reasoning traces,
one layer at a time, measuring Normalized Logit Difference (NLD) to prove
reasoning tokens causally influence the answer.

Usage:
    source /opt/ml/venv/bin/activate
    python /opt/ml/paper1_rfh_replication/run_patching.py
"""

import sys
import os

os.environ["TRANSFORMERLENS_ALLOW_MPS"] = "1"

# Set up paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(SCRIPT_DIR, "code")
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, "/opt/ml")

import json
import gc
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformer_lens import HookedTransformer

from memory_guard import init_memory_guard, check_memory, cleanup_after_load
from QAPairPatchingAnalyzer import QAPairPatchingAnalyzer, QAPairResult
from QAPairResultProcesser import QAPairResultProcesser

init_memory_guard()

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_LOCAL = "/opt/ml/models/DeepSeek-R1-Distill-Qwen-7B"
ARCH_NAME = "Qwen/Qwen2.5-7B"
MODEL_ALIAS = "qwen-7B"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MAX_PAIRS = int(os.environ.get("MAX_PAIRS", "0"))  # 0 = all


def load_model():
    """Load 7B model into HookedTransformer (same approach as RFH analysis)."""
    print(f"Loading model from {MODEL_LOCAL}...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_LOCAL, dtype=torch.float16, device_map="cpu", local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_LOCAL, local_files_only=True)
    check_memory("after HF load")

    model = HookedTransformer.from_pretrained(
        ARCH_NAME, hf_model=hf_model, tokenizer=tokenizer,
        device=DEVICE, dtype=torch.float16, n_ctx=4096,
    )
    cleanup_after_load(hf_model)
    print(f"Model: {model.cfg.n_layers} layers, {model.cfg.n_heads} heads")
    return model


def load_qa_pairs():
    """Load and process QA pair responses via QAPairResultProcesser, filter for qwen-7B."""
    fp = os.path.join(DATA_DIR, "3_sample_qa_pair_responses.jsonl")
    processer = QAPairResultProcesser(save_fp=fp, is_MATH500=False)
    df = processer.df
    df_qwen = df[df["model_alias"] == MODEL_ALIAS].copy()
    # Filter: both answers correct and indices valid
    df_valid = df_qwen[
        (df_qwen["is_answer_a_correct"] == 1) &
        (df_qwen["is_answer_b_correct"] == 1) &
        (df_qwen["is_answer_a_index_from_end_correct"] == 1) &
        (df_qwen["is_answer_b_index_from_end_correct"] == 1)
    ]
    print(f"Loaded {len(df_valid)} valid QA pairs for {MODEL_ALIAS} "
          f"(from {len(df_qwen)} total, {len(df)} all models)")
    return df_valid


def make_qa_result(row):
    """Convert DataFrame row to QAPairResult dataclass."""
    return QAPairResult(
        unique_id=row["unique_id"],
        model_alias=row["model_alias"],
        case_id=row["case_id"],
        question_a=row["question_a"],
        question_b=row["question_b"],
        comparator=row["comparator"],
        str_answers=row["str_answers"],
        gt_a=row["gt_a"],
        gt_b=row["gt_b"],
        response_a=row["response_a"],
        response_b=row["response_b"],
        answer_a=row["answer_a"],
        answer_b=row["answer_b"],
        answer_a_index_from_end=row["answer_a_index_from_end"],
        answer_b_index_from_end=row["answer_b_index_from_end"],
    )


def run_patching_on_pair(model, qa_row, pair_idx, total):
    """Run full patching pipeline on one QA pair."""
    qapr = make_qa_result(qa_row)

    print(f"\n--- Pair {pair_idx+1}/{total}: {qapr.unique_id} ---")

    # Paper params: answer_ending_version=0, probe_phrase_version=0,
    # is_probe_reasoning=1, is_probe_answer=0, is_probe_query=0, is_include_prior_reasoning=0
    qappa = QAPairPatchingAnalyzer(
        qapr=qapr,
        model=model,
        corrupted_avg_logit_diff_fp=os.path.join(DATA_DIR, "corrupted_avg_logit_diff.jsonl"),
        fine_grain_patching_fp=os.path.join(DATA_DIR, "3_fine_grain_patching.jsonl"),
        answer_ending_version=0,
        probe_phrase_version=0,
        is_probe_reasoning=1,
        is_probe_answer=0,
        is_probe_query=0,
        is_include_prior_reasoning=1,
        is_save=False,
        is_debug=False,
    )

    try:
        qappa.pre_processing()
        qappa.align_answer_ending_format()
        qappa.trim_reasoning_ending_format()
        qappa.padding()
        qappa.insert_probe_phrase()

        # Cache clean activations
        qappa.get_clean_cache()
        qappa.get_corrupted_cache()

        print(f"  Clean logit diff: {qappa.clean_average_logit_diff:.3f}")
        print(f"  Corrupt logit diff: {qappa.corrupted_average_logit_diff:.3f}")
        print(f"  Clean tokens: {qappa.clean_tokens.shape[1]}, Corrupt tokens: {qappa.corrupted_tokens.shape[1]}")
        print(f"  Reasoning backoff: {qappa.reasoning_backoff}, Answer backoff: {qappa.answer_backoff}")

        # Paper method: per-token patching on small region (reasoning end + answer end)
        qappa.hook_fine_grain_resid_auto(answer_backoff=3)

        # Extract per-layer NLD from results
        results = qappa.hook_fine_grain_results
        check_memory(f"pair {pair_idx}")

        return {
            "unique_id": qapr.unique_id,
            "case_id": qapr.case_id,
            "clean_logit_diff": qappa.clean_average_logit_diff,
            "corrupted_logit_diff": qappa.corrupted_average_logit_diff,
            "patching_results": results,
            "success": True,
        }
    except Exception as e:
        print(f"  ERROR: {e}")
        return {"unique_id": qapr.unique_id, "error": str(e), "success": False}
    finally:
        # Free cache memory
        qappa.clean_cache = None
        qappa.corrupted_cache = None
        torch.mps.empty_cache()
        gc.collect()


def summarize_results(all_results):
    """Aggregate and print summary of patching results."""
    successful = [r for r in all_results if r["success"]]
    print(f"\n{'='*60}")
    print(f"PATCHING RESULTS SUMMARY ({len(successful)}/{len(all_results)} pairs)")
    print(f"{'='*60}")

    if not successful:
        print("No successful pairs.")
        return

    # Aggregate per-layer NLD across all pairs
    n_layers = 28
    layer_nlds = {l: [] for l in range(n_layers)}

    for r in successful:
        results = r["patching_results"]
        for key, nld_list in results.items():
            if isinstance(nld_list, list) and len(nld_list) == n_layers:
                for layer in range(n_layers):
                    layer_nlds[layer].append(nld_list[layer])

    if any(layer_nlds[l] for l in range(n_layers)):
        print(f"\nPer-layer mean NLD (patching effect):")
        print(f"{'Layer':>6} | {'Mean NLD':>10} | {'N':>4} | Bar")
        print("-" * 50)
        for layer in range(n_layers):
            vals = layer_nlds[layer]
            if vals:
                mean_nld = np.mean(vals)
                bar = "█" * int(max(0, min(mean_nld, 1.0)) * 30)
                print(f"  L{layer:>3} | {mean_nld:>10.4f} | {len(vals):>4} | {bar}")

    clean_diffs = [f'{r["clean_logit_diff"]:.2f}' for r in successful[:5]]
    corrupt_diffs = [f'{r["corrupted_logit_diff"]:.2f}' for r in successful[:5]]
    print(f"\nClean logit diffs: {clean_diffs}...")
    print(f"Corrupt logit diffs: {corrupt_diffs}...")


def main():
    print("=" * 60)
    print("Activation Patching — DeepSeek-R1-Distill-Qwen-7B")
    print("Replicating Paper 1, Experiment 3")
    print("=" * 60)

    model = load_model()
    check_memory("model loaded")

    df_pairs = load_qa_pairs()
    if MAX_PAIRS > 0:
        df_pairs = df_pairs.head(MAX_PAIRS)
        print(f"Limited to {MAX_PAIRS} pairs")

    all_results = []
    for i, (idx, row) in enumerate(df_pairs.iterrows()):
        result = run_patching_on_pair(model, row, i, len(df_pairs))
        all_results.append(result)

    summarize_results(all_results)

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_fp = os.path.join(RESULTS_DIR, "patching_results.json")
    with open(out_fp, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {out_fp}")
    check_memory("final")


if __name__ == "__main__":
    main()
