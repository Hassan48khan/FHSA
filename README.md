# FHSA — Fractal Hierarchical Sparse Attention

> A novel sparse attention mechanism that builds a **self-similar, multi-scale compression tree** over long contexts, enabling every query to dynamically focus across temporal scales from fine-grained local tokens to coarse distant summaries — within a single attention pass.

---

## Motivation

Existing efficient attention approaches (e.g. [Native Sparse Attention](https://arxiv.org/abs/2502.11089), [Longformer](https://arxiv.org/abs/2004.05150), [BigBird](https://arxiv.org/abs/2007.14062)) compress context at a **single fixed granularity**. This forces a hard trade-off: fine resolution misses distant context; coarse compression loses local detail.

FHSA breaks this trade-off by replacing the single compression pass with a **logarithmic-depth binary compression tree** — a fractal structure where each level doubles the receptive field. The model then learns, per query position and per head, exactly *which scale* to attend to, via a learned cross-scale gate.

---

## Architecture

```
Input Sequence  [token_0 ... token_N]
       │
       ├── Sliding Window Attention  (local, exact, always-on)
       │
       ├── Fractal Compression Tree
       │     Level 0: [base_block tokens → 1 summary]  ×  N/base_block
       │     Level 1: [2 level-0 summaries → 1 summary]  ×  N/(2·base)
       │     Level 2: [2 level-1 summaries → 1 summary]  ×  N/(4·base)
       │     ...
       │     Level L-1: receptive field = 2^(L-1) · base_block tokens
       │
       │     Each level → compressed attention output (one branch)
       │
       └── Cross-Scale Gate  (learned softmax over L+1 branches)
                  │
                  └── Weighted sum → output
```

### Key Components

| Component | Description |
|---|---|
| **FractalCompressionTree** | Builds `L` levels of compressed KV pairs. Level 0 uses a per-head MLP over `base_block` tokens; each subsequent level pools pairs of the previous level's tokens, doubling the receptive field. |
| **FractalLevelCompressor** | Per-level MLP compressor with *rotary-decoupled intra-block positional embeddings* — the compressor sees block-local positions independently of global sequence position. |
| **CrossScaleGate** | Lightweight linear head producing a softmax distribution over `L + 1` branches (L fractal levels + 1 sliding window). Initialised to prefer local context first; learns to shift attention to coarser levels when beneficial. |
| **Sliding Window** | Exact local attention over the last `sliding_window_size` tokens. Always present. Overlapping windows ensure no token is ever invisible. |

---

## Novel Contributions vs NSA

| Feature | NSA | **FHSA** |
|---|---|---|
| Compression levels | 1 | **L (logarithmic depth)** |
| Compressor receptive field | Fixed | **Doubles each level (fractal)** |
| Selection granularity | Single block size | **Per-level selection** |
| Branch combination | 3-way sigmoid gate | **L+1 softmax cross-scale gate** |
| Intra-block positions | Additive learned bias | **Additive bias + rotary (decoupled from global rope)** |
| Mem tokens | 1 set | **1 per fractal level** |

---

## Installation

```bash
pip install torch einops rotary-embedding-torch
```

Clone this repo and import directly:

```python
from fractal_sparse_attention import (
    FractalHierarchicalSparseAttention,
    FHSATransformerLayer,
    FHSATransformer,
)
```

---

## Quick Start

### As a drop-in attention layer

```python
import torch
from fractal_sparse_attention import FractalHierarchicalSparseAttention

attn = FractalHierarchicalSparseAttention(
    dim               = 512,
    dim_head          = 64,
    heads             = 8,
    kv_heads          = 2,           # GQA: 2 KV heads, 8 query heads
    sliding_window_size  = 64,
    base_block_size      = 8,        # level-0 receptive field
    num_fractal_levels   = 4,        # 4 scales: 8, 16, 32, 64 tokens
    num_selected_per_level = 4,
    selection_block_size = 8,
    compress_expand      = 1.5,
    causal               = True,
)

x = torch.randn(2, 1024, 512)
out = attn(x)                        # (2, 1024, 512)
```

### As a full language model

```python
from fractal_sparse_attention import FHSATransformer

model = FHSATransformer(
    num_tokens           = 32000,
    dim                  = 1024,
    depth                = 12,
    heads                = 16,
    dim_head             = 64,
    ff_mult              = 4.0,
    causal               = True,
    sliding_window_size  = 128,
    base_block_size      = 16,
    num_fractal_levels   = 4,
    num_selected_per_level = 8,
    selection_block_size = 16,
    compress_expand      = 1.0,
)

ids  = torch.randint(0, 32000, (1, 2048))
loss = model(ids, return_loss=True)
loss.backward()
```

### Inspect cross-scale gates

```python
attn = FractalHierarchicalSparseAttention(dim=256, heads=4, num_fractal_levels=3, ...)
x    = torch.randn(1, 512, 256)

out, gates = attn(x, return_fractal_gates=True)
# gates: (1, 4, 512, 4)  → 4 branches (sliding + 3 fractal levels) per head per position
print("Gate distribution (head 0, position 256):", gates[0, 0, 256])
```

---

## Hyperparameter Guide

| Parameter | Typical Range | Effect |
|---|---|---|
| `base_block_size` | 4 – 32 | Level-0 compression granularity. Smaller = more tokens, more detail retained. |
| `num_fractal_levels` | 2 – 6 | Depth of tree. 4 levels with `base=8` covers up to 128-token chunks. |
| `sliding_window_size` | 32 – 256 | Exact local window. Should be ≥ `base_block_size`. |
| `compress_expand` | 0.5 – 2.0 | Hidden size multiplier inside compressor MLP. |
| `num_selected_per_level` | 2 – 16 | Top-k fine-grained blocks retrieved per level. |
| `kv_heads` | ≤ `heads` | GQA ratio. `kv_heads = heads // 4` is a good starting point. |

**Receptive field per level:**
```
level 0: base_block_size tokens
level 1: 2 × base_block_size
level l: 2^l × base_block_size
```

With `base_block_size=16, num_fractal_levels=6`: level 5 spans **512 tokens** per compressed token.

---

## Complexity

| Component | Time Complexity | Memory |
|---|---|---|
| Sliding window | O(N · W) | O(N · W · d) |
| Fractal compression (all levels) | O(N · d) | O(log N · d) compressed tokens |
| Compressed attention (per level) | O(N · N/B_l) | O(N · N/B_l) |
| **Total** | O(N log N) | O(N log N) |

where `B_l = base_block · 2^l` is the level-l block size.

---

## Design Notes

### Why a Binary Tree?

Each compression level halves the number of tokens, mirroring how wavelet transforms and octrees achieve logarithmic depth with exponential coverage. This gives a **smooth spectrum of context distances** rather than the coarse single-scale coverage in prior work.

### Rotary-Decoupled Intra-Block Positions

In NSA and similar work, intra-block positions are typically learned additive biases. FHSA additionally applies a short-range rotary embedding *inside* the compressor, decoupled from the global rope applied to query/key pairs. This allows the compressor to be position-aware within each block without corrupting the global positional signal.

### Cross-Scale Gate Initialisation

The gate is initialised to weight the sliding window branch highest (bias ≈ 2.0) and penalise coarser levels increasingly (bias ≈ −lvl). This matches the empirical finding that models first learn local patterns; the gate shifts toward coarser levels only as training proceeds.

---

## Roadmap

- [ ] Triton kernel for fractal compression passes
- [ ] FlexAttention mask support per fractal level
- [ ] KV-cache for autoregressive inference
- [ ] Non-causal (bidirectional) mode for encoder models
- [ ] Gradient checkpointing for deep fractal trees
- [ ] Benchmark vs NSA / Longformer on long-context tasks (SCROLLS, ∞-Bench)

---

## Citation

If you use FHSA in your research, please cite:

```bibtex
@software{fhsa2025,
  title  = {FHSA: Fractal Hierarchical Sparse Attention},
  year   = {2025},
  url    = {https://github.com/your-org/fhsa},
  note   = {Novel sparse attention with multi-scale fractal compression tree}
}
```

This work builds on and is inspired by:

```bibtex
@article{yuan2025nsa,
  title  = {Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention},
  author = {Yuanzhong Xu et al.},
  year   = {2025}
}
```

---

## License

MIT License. See `LICENSE` for details.
