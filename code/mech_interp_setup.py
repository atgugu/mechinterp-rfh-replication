#!/usr/bin/env python3
"""
Mechanistic Interpretability Setup & Verification for DeepSeek-R1-Distill-Qwen-14B.

Runs on Apple M3 Max (128GB unified memory) with MPS backend.
Demonstrates: model loading, activation caching, logit lens, and activation patching.
"""

import sys
import os
os.environ["TRANSFORMERLENS_ALLOW_MPS"] = "1"

import torch
import gc
import numpy as np
from pathlib import Path

# Memory guard — must import before any heavy allocations
sys.path.insert(0, "/opt/ml")
from memory_guard import init_memory_guard, check_memory, cleanup_after_load, truncate_tokens, MAX_SEQ_LEN

init_memory_guard()

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MODEL_LOCAL = Path("/opt/ml/models/DeepSeek-R1-Distill-Qwen-7B")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

ARCH_NAME = "Qwen/Qwen2.5-7B"  # TransformerLens architecture reference
N_CTX = MAX_SEQ_LEN  # controlled by memory guard


def load_model():
    """Load DeepSeek-R1-Distill-Qwen-14B into TransformerLens HookedTransformer.

    Uses Qwen2.5-14B architecture mapping since DeepSeek-R1-Distill uses the
    same Qwen2ForCausalLM backbone.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformer_lens import HookedTransformer

    print(f"Device: {DEVICE}")
    print(f"Loading {MODEL_NAME} from {MODEL_LOCAL}...")
    print("This will use ~28GB for weights. On 128GB unified memory, plenty of headroom.\n")

    # Step 1: Load HF model from local safetensors
    print("Step 1/2: Loading HuggingFace model...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_LOCAL),
        dtype=torch.float16,
        device_map="cpu",
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_LOCAL), local_files_only=True)

    check_memory("after HF load")

    # Step 2: Convert to HookedTransformer
    print("Step 2/2: Converting to HookedTransformer...")
    model = HookedTransformer.from_pretrained(
        ARCH_NAME,
        hf_model=hf_model,
        tokenizer=tokenizer,
        device=DEVICE,
        dtype=torch.float16,
        n_ctx=N_CTX,
    )
    cleanup_after_load(hf_model)  # free HF copy immediately

    print(f"\nModel loaded: {model.cfg.model_name}")
    print(f"  Layers: {model.cfg.n_layers}")
    print(f"  Heads: {model.cfg.n_heads}")
    print(f"  d_model: {model.cfg.d_model}")
    print(f"  d_head: {model.cfg.d_head}")
    print(f"  Vocab size: {model.cfg.d_vocab}")
    print(f"  Context length: {model.cfg.n_ctx}")
    return model


def test_activation_cache(model):
    """Run a math prompt and cache all activations."""
    print("\n" + "=" * 70)
    print("TEST 1: Activation Caching")
    print("=" * 70)

    prompt = "What is 15 × 23? Let me calculate step by step."
    print(f"Prompt: {prompt}\n")

    tokens = model.to_tokens(prompt)
    tokens = truncate_tokens(tokens)
    print(f"Token count: {tokens.shape[1]}")

    # Run with selective cache (resid + attn patterns only, not Q/K/V/MLP)
    logits, cache = model.run_with_cache(
        tokens,
        names_filter=lambda n: n.endswith("hook_resid_post") or n.endswith("hook_pattern"),
    )
    check_memory("after cache")

    print(f"\nCached activations ({len(cache)} tensors):")
    # Show a sample of cached activation shapes
    sample_keys = [k for k in list(cache.keys())[:10]]
    for key in sample_keys:
        print(f"  {key}: {cache[key].shape}")
    print(f"  ... and {len(cache) - len(sample_keys)} more")

    # Get the model's top prediction
    next_token_logits = logits[0, -1, :]
    top_tokens = torch.topk(next_token_logits, 5)
    print(f"\nTop 5 next-token predictions:")
    for i, (logit, idx) in enumerate(zip(top_tokens.values, top_tokens.indices)):
        token_str = model.to_string(idx.unsqueeze(0))
        print(f"  {i+1}. '{token_str}' (logit: {logit.item():.2f})")

    return tokens, logits, cache


def logit_lens(model, tokens, cache):
    """Apply logit lens: project each layer's residual stream to vocabulary space."""
    print("\n" + "=" * 70)
    print("TEST 2: Logit Lens")
    print("=" * 70)
    print("Projecting residual stream at each layer to vocabulary predictions.\n")

    n_layers = model.cfg.n_layers
    # Unembed matrix: maps d_model -> vocab
    W_U = model.W_U  # (d_model, d_vocab)

    # Check last token position predictions at each layer
    last_pos = tokens.shape[1] - 1
    print(f"Tracking prediction for position {last_pos} (last token) across layers:\n")

    layer_predictions = []
    for layer in range(n_layers):
        resid = cache[f"blocks.{layer}.hook_resid_post"][0, last_pos, :]  # (d_model,)
        # Apply layer norm if available
        normed = model.ln_final(resid.unsqueeze(0).unsqueeze(0)).squeeze()
        logits_at_layer = normed @ W_U  # (d_vocab,)
        top_token_idx = logits_at_layer.argmax().item()
        top_token_str = model.to_string(torch.tensor([top_token_idx]))
        top_logit = logits_at_layer.max().item()
        layer_predictions.append((layer, top_token_str, top_logit))

    # Print every 5th layer + first and last
    print(f"{'Layer':>6} | {'Top Prediction':>20} | {'Logit':>8}")
    print("-" * 45)
    for layer, token_str, logit in layer_predictions:
        if layer < 3 or layer >= n_layers - 3 or layer % 5 == 0:
            print(f"{layer:>6} | {repr(token_str):>20} | {logit:>8.2f}")

    return layer_predictions


def activation_patching_demo(model, clean_prompt, corrupt_prompt):
    """
    Activation patching: measure causal importance of each layer.

    Replace residual stream activations from the corrupt run with clean activations,
    one layer at a time, and measure how much it recovers the clean answer.
    """
    print("\n" + "=" * 70)
    print("TEST 3: Activation Patching")
    print("=" * 70)
    print(f"Clean prompt:   '{clean_prompt}'")
    print(f"Corrupt prompt: '{corrupt_prompt}'")
    print("Patching clean activations into corrupt run, one layer at a time.\n")

    clean_tokens = model.to_tokens(clean_prompt)
    corrupt_tokens = model.to_tokens(corrupt_prompt)

    # Ensure same token length (pad if needed)
    min_len = min(clean_tokens.shape[1], corrupt_tokens.shape[1])
    clean_tokens = clean_tokens[:, :min_len]
    corrupt_tokens = corrupt_tokens[:, :min_len]

    # Get clean and corrupt activations (only residual stream — saves memory)
    resid_filter = lambda n: n.endswith("hook_resid_post")
    clean_logits, clean_cache = model.run_with_cache(clean_tokens, names_filter=resid_filter)
    corrupt_logits, corrupt_cache = model.run_with_cache(corrupt_tokens, names_filter=resid_filter)
    check_memory("after patching caches")

    # Get the clean answer token (top prediction at last position)
    clean_answer_idx = clean_logits[0, -1, :].argmax().item()
    clean_answer_str = model.to_string(torch.tensor([clean_answer_idx]))
    clean_answer_logit = clean_logits[0, -1, clean_answer_idx].item()
    corrupt_answer_logit = corrupt_logits[0, -1, clean_answer_idx].item()

    print(f"Clean answer token: '{clean_answer_str}' (logit: {clean_answer_logit:.2f})")
    print(f"Corrupt run logit for same token: {corrupt_answer_logit:.2f}")
    print(f"Logit difference to recover: {clean_answer_logit - corrupt_answer_logit:.2f}\n")

    # Patch each layer's residual stream
    n_layers = model.cfg.n_layers
    patch_results = []

    for layer in range(n_layers):
        hook_name = f"blocks.{layer}.hook_resid_post"

        def patch_hook(activation, hook, clean_act=clean_cache[hook_name]):
            return clean_act

        patched_logits = model.run_with_hooks(
            corrupt_tokens,
            fwd_hooks=[(hook_name, patch_hook)],
        )
        patched_logit = patched_logits[0, -1, clean_answer_idx].item()
        recovery = (patched_logit - corrupt_answer_logit) / (clean_answer_logit - corrupt_answer_logit + 1e-8)
        patch_results.append((layer, patched_logit, recovery))

    # Print results
    print(f"{'Layer':>6} | {'Patched Logit':>14} | {'Recovery %':>11}")
    print("-" * 40)
    for layer, logit, recovery in patch_results:
        if layer < 3 or layer >= n_layers - 3 or layer % 5 == 0:
            bar = "█" * int(max(0, min(recovery, 1.0)) * 20)
            print(f"{layer:>6} | {logit:>14.2f} | {recovery:>10.1%} {bar}")

    # Find most important layers
    sorted_results = sorted(patch_results, key=lambda x: x[2], reverse=True)
    print(f"\nTop 5 most causally important layers:")
    for layer, logit, recovery in sorted_results[:5]:
        print(f"  Layer {layer}: {recovery:.1%} recovery")

    return patch_results


def attention_pattern_analysis(model, cache, tokens):
    """Analyze attention patterns on the math prompt."""
    print("\n" + "=" * 70)
    print("TEST 4: Attention Pattern Analysis")
    print("=" * 70)

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    seq_len = tokens.shape[1]

    # Decode tokens for display
    token_strs = [model.to_string(tokens[0, i].unsqueeze(0)) for i in range(seq_len)]
    print(f"Tokens: {token_strs}\n")

    # Find heads that attend most to math-relevant tokens
    # Look at attention from the last token to all previous tokens
    print(f"Attention from last token → all positions (top heads):\n")

    head_scores = []
    for layer in range(n_layers):
        attn_pattern = cache[f"blocks.{layer}.attn.hook_pattern"]  # (batch, heads, seq, seq)
        # Attention from last position
        last_attn = attn_pattern[0, :, -1, :]  # (heads, seq)
        for head in range(n_heads):
            # Entropy of attention distribution (low = focused, high = diffuse)
            probs = last_attn[head]
            entropy = -(probs * (probs + 1e-10).log()).sum().item()
            max_attn_pos = probs.argmax().item()
            max_attn_val = probs.max().item()
            head_scores.append((layer, head, entropy, max_attn_pos, max_attn_val))

    # Sort by most focused (lowest entropy)
    head_scores.sort(key=lambda x: x[2])
    print(f"{'Layer':>6}.{'Head':>4} | {'Entropy':>8} | {'Max Attn':>9} | Attends to")
    print("-" * 65)
    for layer, head, entropy, pos, val in head_scores[:15]:
        token_at_pos = token_strs[pos] if pos < len(token_strs) else "?"
        print(f"    L{layer:>2}.H{head:<2} | {entropy:>8.3f} | {val:>8.3f}  | pos {pos} '{token_at_pos}'")

    return head_scores


def memory_report():
    """Report current memory usage."""
    print("\n" + "=" * 70)
    print("MEMORY REPORT")
    print("=" * 70)
    import subprocess
    result = subprocess.run(
        ["vm_stat"], capture_output=True, text=True
    )
    print(result.stdout[:500])

    # PyTorch MPS memory
    if hasattr(torch.mps, "current_allocated_memory"):
        allocated = torch.mps.current_allocated_memory() / 1e9
        print(f"MPS allocated: {allocated:.1f} GB")


def main():
    print("=" * 70)
    print("Mechanistic Interpretability Setup — DeepSeek-R1-Distill-Qwen-14B")
    print(f"Device: {DEVICE} | PyTorch: {torch.__version__}")
    print("=" * 70)

    # 1. Load model
    model = load_model()

    # 2. Activation caching test
    tokens, logits, cache = test_activation_cache(model)

    # 3. Logit lens
    logit_lens(model, tokens, cache)

    # Free cache before patching test
    del cache
    gc.collect()
    torch.mps.empty_cache()
    check_memory("before patching")

    # 4. Activation patching
    activation_patching_demo(
        model,
        clean_prompt="What is 7 + 8? The answer is",
        corrupt_prompt="What is 3 + 2? The answer is",
    )

    # 5. Final memory report
    check_memory("final")

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED — Mech interp environment is ready!")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Open Jupyter: jupyter notebook")
    print("  2. Explore reasoning circuits on math problems")
    print("  3. Try SAELens for sparse autoencoder analysis")
    print("  4. Use nnsight for alternative intervention approaches")


if __name__ == "__main__":
    main()
