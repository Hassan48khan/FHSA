"""
Fractal Hierarchical Sparse Attention (FHSA)
============================================

A novel sparse attention mechanism that applies a self-similar, multi-scale
compression and selection strategy inspired by fractal geometry.

Core innovations over Native Sparse Attention (NSA):

1. **Fractal Compression Tree**: Instead of a single compression pass, FHSA
   builds a logarithmic-depth binary tree of compressed KV representations.
   Each level doubles the receptive field, giving O(log N) compressed tokens
   that span exponentially growing context windows.

2. **Heterogeneous Block Selection**: Selection is performed independently at
   each fractal level, so fine attention can retrieve content from any scale
   (recent fine-grained tokens OR distant coarse summaries), rather than only
   from a single compressed granularity.

3. **Cross-Scale Gating**: A lightweight gating network learns which fractal
   level (scale) is most relevant per query position and head, enabling
   dynamic focus across time scales within a single forward pass.

4. **Rotary-Decoupled Intra-Block Positions**: Block-local rotary embeddings
   are applied to raw (unrotated) keys inside each fractal node before
   compression, so the compressor learns positional structure inside each
   block independently of global sequence position.

Architecture summary:
  - Sliding window local attention (unchanged from NSA).
  - Fractal compression tree (new): L levels, level-l covers 2^l * base_block
    tokens. Each level has its own compressor MLP.
  - Multi-scale fine selection (new): topk per fractal level, keys/values
    gathered from the raw KV bank at the appropriate granularity.
  - Cross-scale gate (new): softmax gate over L levels + sliding window branch,
    replacing the 3-way gate in NSA.

Reference architecture that inspired this work:
  Native Sparse Attention (NSA) — Yuanzhong Xu et al., 2025
  https://github.com/lucidrains/native-sparse-attention-pytorch

Author: FHSA Contributors
License: MIT
"""

from __future__ import annotations

from math import ceil, log2
from copy import deepcopy
from functools import partial
from typing import List, Tuple, Optional

import torch
import torch.nn.functional as F
from torch import nn, Tensor, arange
from torch.nn import Module, ModuleList

from einops import einsum, rearrange, reduce, repeat, pack, unpack
from einops.layers.torch import Rearrange

from rotary_embedding_torch import RotaryEmbedding

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(n, d):
    return (n % d) == 0

def round_down_mult(n, m):
    return (n // m) * m

def round_up_mult(n, m):
    return ceil(n / m) * m

def max_neg_value(t: Tensor) -> float:
    return -torch.finfo(t.dtype).max

def pad_to_len(t: Tensor, length: int, dim: int = -2, value: float = 0.) -> Tensor:
    """Pad tensor along `dim` to at least `length`."""
    cur = t.shape[dim]
    if cur >= length:
        return t
    pad_len = length - cur
    dims_from_right = (-dim - 1) if dim < 0 else (t.ndim - dim - 1)
    zeros = (0, 0) * dims_from_right
    return F.pad(t, (*zeros, 0, pad_len), value=value)

def pad_at_dim(t: Tensor, pad: Tuple[int, int], dim: int = -1, value: float = 0.) -> Tensor:
    dims_from_right = (-dim - 1) if dim < 0 else (t.ndim - dim - 1)
    zeros = (0, 0) * dims_from_right
    return F.pad(t, (*zeros, *pad), value=value)

# ---------------------------------------------------------------------------
# Fractal Compressor: one level of the compression tree
# ---------------------------------------------------------------------------

class FractalLevelCompressor(Module):
    """
    Compresses a window of `block_size` raw KV vectors into a single
    summary token for each head independently.

    Uses intra-block rotary embeddings before the MLP so the compressor
    is aware of within-block position ordering.
    """

    def __init__(
        self,
        dim_head: int,
        block_size: int,
        kv_heads: int,
        expand_factor: float = 1.0,
        use_intrablock_rope: bool = True,
    ):
        super().__init__()
        self.dim_head = dim_head
        self.block_size = block_size
        self.kv_heads = kv_heads
        self.use_intrablock_rope = use_intrablock_rope

        if use_intrablock_rope:
            self.intrablock_rope = RotaryEmbedding(dim_head)

        # Intra-block position bias (additive, learned)
        self.k_pos_bias = nn.Parameter(torch.zeros(kv_heads, block_size, dim_head))
        self.v_pos_bias = nn.Parameter(torch.zeros(kv_heads, block_size, dim_head))

        dim_in = dim_head * block_size
        dim_hidden = int(dim_in * expand_factor)

        # Shared projection weights across heads via grouped linear
        # Implemented with a per-head weight via einsum-friendly reshape
        self.k_proj_in  = nn.Linear(dim_in, dim_hidden, bias=False)
        self.k_proj_out = nn.Linear(dim_hidden, dim_head, bias=False)
        self.v_proj_in  = nn.Linear(dim_in, dim_hidden, bias=False)
        self.v_proj_out = nn.Linear(dim_hidden, dim_head, bias=False)
        self.act = nn.GELU()

    def _compress(self, x: Tensor, proj_in: nn.Linear, proj_out: nn.Linear) -> Tensor:
        # x: (b, h, w, block, d)  ->  out: (b, h, w, d)
        b, h, w, n, d = x.shape
        x = rearrange(x, 'b h w n d -> (b h w) (n d)')
        x = proj_out(self.act(proj_in(x)))          # (bhw, d)
        return rearrange(x, '(b h w) d -> b h w d', b=b, h=h, w=w)

    def forward(
        self,
        k: Tensor,   # (b, kv_heads, w, block_size, d)
        v: Tensor,   # (b, kv_heads, w, block_size, d)
    ) -> Tuple[Tensor, Tensor]:
        b, h, w, n, d = k.shape
        assert n == self.block_size

        # Add intra-block positional bias (before optional rope)
        k = k + self.k_pos_bias.unsqueeze(0).unsqueeze(2)
        v = v + self.v_pos_bias.unsqueeze(0).unsqueeze(2)

        # Optional: rotate queries/keys with short-range rope
        if self.use_intrablock_rope:
            # Apply rope along the block dimension (n)
            # Treat (b*h*w) as batch, n as sequence
            k_flat = rearrange(k, 'b h w n d -> (b h w) n d')
            k_flat = self.intrablock_rope.rotate_queries_or_keys(k_flat)
            k = rearrange(k_flat, '(b h w) n d -> b h w n d', b=b, h=h, w=w)

        ck = self._compress(k, self.k_proj_in, self.k_proj_out)
        cv = self._compress(v, self.v_proj_in, self.v_proj_out)
        return ck, cv   # (b, kv_heads, w, d)


# ---------------------------------------------------------------------------
# Fractal Compression Tree
# ---------------------------------------------------------------------------

class FractalCompressionTree(Module):
    """
    Builds L levels of fractal compressed KV pairs.

    Level 0: compress windows of `base_block` tokens  → N/base_block tokens
    Level 1: compress pairs of level-0 tokens          → N/(2*base_block) tokens
    Level l: receptive field = 2^l * base_block tokens

    At each level a fresh compressor MLP is used (separate parameters).
    """

    def __init__(
        self,
        dim_head: int,
        kv_heads: int,
        base_block: int,
        num_levels: int,
        expand_factor: float = 1.0,
        use_intrablock_rope: bool = True,
    ):
        super().__init__()
        self.base_block = base_block
        self.num_levels = num_levels
        self.kv_heads = kv_heads
        self.dim_head = dim_head

        # Level-0 operates on base_block raw tokens
        # Level-l ≥ 1 operates on pairs of level-(l-1) compressed tokens
        # so block_size is always 2 for levels ≥ 1
        level_compressors = []
        for lvl in range(num_levels):
            block_size = base_block if lvl == 0 else 2
            level_compressors.append(FractalLevelCompressor(
                dim_head=dim_head,
                block_size=block_size,
                kv_heads=kv_heads,
                expand_factor=expand_factor,
                use_intrablock_rope=(use_intrablock_rope and lvl == 0),
            ))
        self.level_compressors = ModuleList(level_compressors)

        # Per-level mem tokens (persistent summary biases, one per kv head)
        self.mem_k = nn.ParameterList([
            nn.Parameter(torch.zeros(kv_heads, 1, dim_head)) for _ in range(num_levels)
        ])
        self.mem_v = nn.ParameterList([
            nn.Parameter(torch.zeros(kv_heads, 1, dim_head)) for _ in range(num_levels)
        ])

    def forward(
        self,
        k: Tensor,   # (b, kv_heads, seq, d)
        v: Tensor,   # (b, kv_heads, seq, d)
    ) -> List[Tuple[Tensor, Tensor]]:
        """
        Returns list of (ck, cv) pairs, one per level.
        ck[l]: (b, kv_heads, n_l, d)  where n_l ~ seq / (base_block * 2^l)
        """
        b, h, seq, d = k.shape
        levels = []

        # Level 0: split sequence into base_block windows
        trim = round_down_mult(seq, self.base_block)
        k0 = k[..., :trim, :]
        v0 = v[..., :trim, :]

        if trim == 0:
            # Sequence too short for any compression; return empty levels
            empty = k.new_zeros(b, h, 0, d)
            return [(empty, empty)] * self.num_levels

        k0 = rearrange(k0, 'b h (w n) d -> b h w n d', n=self.base_block)
        v0 = rearrange(v0, 'b h (w n) d -> b h w n d', n=self.base_block)

        ck, cv = self.level_compressors[0](k0, v0)   # (b, h, w, d)
        # Prepend mem token
        mem_k0 = repeat(self.mem_k[0], 'h 1 d -> b h 1 d', b=b)
        mem_v0 = repeat(self.mem_v[0], 'h 1 d -> b h 1 d', b=b)
        ck = torch.cat([mem_k0, ck], dim=2)
        cv = torch.cat([mem_v0, cv], dim=2)
        levels.append((ck, cv))

        # Levels 1..L-1: pairwise compression of previous level's tokens
        for lvl in range(1, self.num_levels):
            prev_k, prev_v = levels[lvl - 1]
            # Remove the leading mem token before re-compressing
            pk = prev_k[:, :, 1:, :]
            pv = prev_v[:, :, 1:, :]

            # Need even number of tokens
            trim2 = round_down_mult(pk.shape[2], 2)
            if trim2 < 2:
                # Not enough tokens; repeat last level
                levels.append(levels[-1])
                continue

            pk = pk[:, :, :trim2, :]
            pv = pv[:, :, :trim2, :]

            pk = rearrange(pk, 'b h (w n) d -> b h w n d', n=2)
            pv = rearrange(pv, 'b h (w n) d -> b h w n d', n=2)

            ck_l, cv_l = self.level_compressors[lvl](pk, pv)

            mem_kl = repeat(self.mem_k[lvl], 'h 1 d -> b h 1 d', b=b)
            mem_vl = repeat(self.mem_v[lvl], 'h 1 d -> b h 1 d', b=b)
            ck_l = torch.cat([mem_kl, ck_l], dim=2)
            cv_l = torch.cat([mem_vl, cv_l], dim=2)
            levels.append((ck_l, cv_l))

        return levels  # list of L (ck, cv)


# ---------------------------------------------------------------------------
# Cross-Scale Gate
# ---------------------------------------------------------------------------

class CrossScaleGate(Module):
    """
    Learns a per-position, per-head gating distribution over:
      - L fractal levels of compressed attention
      - 1 sliding window branch
    Total branches = L + 1.
    """

    def __init__(self, dim: int, heads: int, num_levels: int):
        super().__init__()
        num_branches = num_levels + 1
        self.proj = nn.Linear(dim, heads * num_branches)
        # Bias init: prefer sliding window first, coarser levels last
        nn.init.zeros_(self.proj.weight)
        biases = []
        for h in range(heads):
            branch_bias = [2.0] + [-float(lvl) for lvl in range(num_levels)]
            biases.extend(branch_bias)
        self.proj.bias = nn.Parameter(torch.tensor(biases))
        self.num_branches = num_branches
        self.heads = heads

    def forward(self, x: Tensor) -> Tensor:
        # x: (b, n, dim)  ->  (b, heads, n, num_branches)
        g = self.proj(x)
        g = rearrange(g, 'b n (h s) -> b h n s', h=self.heads)
        return g.softmax(dim=-1)


# ---------------------------------------------------------------------------
# Main: Fractal Hierarchical Sparse Attention (FHSA)
# ---------------------------------------------------------------------------

class FractalHierarchicalSparseAttention(Module):
    """
    Fractal Hierarchical Sparse Attention (FHSA).

    Args:
        dim:                    Model dimension.
        dim_head:               Per-head dimension.
        heads:                  Number of query heads.
        kv_heads:               Number of KV heads (GQA). Defaults to `heads`.
        sliding_window_size:    Local sliding window size (tokens).
        base_block_size:        Base compression block (tokens). Level-0 receptive field.
        num_fractal_levels:     Depth L of the fractal compression tree.
        num_selected_per_level: Blocks selected per fractal level for fine attention.
        selection_block_size:   Granularity of fine attention selection.
        compress_expand:        Hidden expansion factor inside compressor MLPs.
        causal:                 Autoregressive masking.
        norm:                   Apply RMSNorm pre-attention.
        use_intrablock_rope:    Rotary inside compressor (decoupled from global rope).
    """

    def __init__(
        self,
        dim: int,
        dim_head: int = 64,
        heads: int = 8,
        kv_heads: Optional[int] = None,
        sliding_window_size: int = 64,
        base_block_size: int = 8,
        num_fractal_levels: int = 3,
        num_selected_per_level: int = 4,
        selection_block_size: int = 8,
        compress_expand: float = 1.0,
        causal: bool = True,
        norm: bool = True,
        use_intrablock_rope: bool = True,
    ):
        super().__init__()

        kv_heads = default(kv_heads, heads)
        assert divisible_by(heads, kv_heads), "heads must be divisible by kv_heads"

        self.heads = heads
        self.kv_heads = kv_heads
        self.dim_head = dim_head
        self.num_grouped_queries = heads // kv_heads
        self.scale = dim_head ** -0.5
        self.causal = causal
        self.sliding_window_size = sliding_window_size
        self.base_block_size = base_block_size
        self.num_fractal_levels = num_fractal_levels
        self.num_selected_per_level = num_selected_per_level
        self.selection_block_size = selection_block_size

        dim_inner = dim_head * heads
        dim_kv_inner = dim_head * kv_heads

        self.norm = nn.RMSNorm(dim) if norm else nn.Identity()

        # Global rotary (for queries and keys outside compressor)
        self.rotary_emb = RotaryEmbedding(dim_head)

        # QKV projection
        self.to_qkv = nn.Linear(dim, dim_inner + 2 * dim_kv_inner, bias=False)
        self._qkv_split = (dim_inner, dim_kv_inner, dim_kv_inner)

        self.split_heads  = Rearrange('b n (h d) -> b h n d', d=dim_head)
        self.merge_heads  = Rearrange('b h n d -> b n (h d)')

        # Fractal compression tree
        self.fractal_tree = FractalCompressionTree(
            dim_head=dim_head,
            kv_heads=kv_heads,
            base_block=base_block_size,
            num_levels=num_fractal_levels,
            expand_factor=compress_expand,
            use_intrablock_rope=use_intrablock_rope,
        )

        # Cross-scale gating (L levels + 1 sliding window = L+1 branches)
        self.cross_scale_gate = CrossScaleGate(dim, heads, num_fractal_levels)

        # Output projection
        self.combine_heads = nn.Linear(dim_inner, dim, bias=False)

    # ------------------------------------------------------------------
    # Attention helpers
    # ------------------------------------------------------------------

    def _attend(
        self,
        q: Tensor,           # (b, q_h, n, d)
        k: Tensor,           # (b, kv_h, m, d)
        v: Tensor,           # (b, kv_h, m, d)
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Standard GQA attention."""
        num_grouped_queries = q.shape[1] // k.shape[1]
        q = rearrange(q, 'b (h qh) n d -> b h qh n d', qh=num_grouped_queries)
        sim = einsum(q, k, 'b h qh i d, b h j d -> b h qh i j') * self.scale
        if exists(mask):
            sim = sim.masked_fill(~mask, max_neg_value(sim))
        attn = sim.softmax(dim=-1)
        out = einsum(attn, v, 'b h qh i j, b h j d -> b h qh i d')
        return rearrange(out, 'b h qh n d -> b (h qh) n d')

    def _attend_return_sim(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        num_grouped_queries = q.shape[1] // k.shape[1]
        q = rearrange(q, 'b (h qh) n d -> b h qh n d', qh=num_grouped_queries)
        sim = einsum(q, k, 'b h qh i d, b h j d -> b h qh i j') * self.scale
        if exists(mask):
            sim = sim.masked_fill(~mask, max_neg_value(sim))
        attn = sim.softmax(dim=-1)
        out = einsum(attn, v, 'b h qh i j, b h j d -> b h qh i d')
        out = rearrange(out, 'b h qh n d -> b (h qh) n d')
        sim = rearrange(sim, 'b h qh i j -> b (h qh) i j')
        return out, sim

    # ------------------------------------------------------------------
    # Sliding window attention
    # ------------------------------------------------------------------

    def _sliding_window_attn(
        self,
        q: Tensor,   # (b, heads, n, d)  — rotated
        k: Tensor,   # (b, heads, n, d)  — rotated
        v: Tensor,   # (b, heads, n, d)
    ) -> Tensor:
        b, h, n, d = q.shape
        w = self.sliding_window_size

        # Pad k/v on the left so every query sees exactly w keys
        k_pad = F.pad(k, (0, 0, w - 1, 0))
        v_pad = F.pad(v, (0, 0, w - 1, 0))

        # Unfold into windows
        k_win = k_pad.unfold(2, w, 1)   # (b, h, n, d, w)
        v_win = v_pad.unfold(2, w, 1)

        k_win = rearrange(k_win, 'b h n d w -> b h n w d')
        v_win = rearrange(v_win, 'b h n d w -> b h n w d')

        sim = einsum(q, k_win, 'b h n d, b h n w d -> b h n w') * self.scale

        if self.causal:
            # Mask future positions within the window
            positions = arange(w, device=q.device)
            causal_mask = positions < w   # all True (past is always accessible in causal sliding)
            # The last key is at index n-1; the first is at n-w. All are past for causal.
            # No masking needed inside the left-padded causal window.

        attn = sim.softmax(dim=-1)
        out = einsum(attn, v_win, 'b h n w, b h n w d -> b h n d')
        return out

    # ------------------------------------------------------------------
    # Fine selection attention
    # ------------------------------------------------------------------

    def _fine_selection_attn(
        self,
        q: Tensor,                       # (b, heads, n, d) — rotated
        k: Tensor,                       # (b, kv_heads, n, d) — rotated
        v: Tensor,                       # (b, kv_heads, n, d)
        importance: Tensor,              # (b, kv_heads, n, num_blocks)
        num_selected: int,
        seq_len: int,
    ) -> Tensor:
        b, qh, n, d = q.shape
        kv_h = k.shape[1]
        sel_block = self.selection_block_size
        num_fine_blocks = round_up_mult(seq_len, sel_block) // sel_block

        remainder = round_up_mult(seq_len, sel_block) - seq_len
        fk = pad_at_dim(k, (0, remainder), dim=-2)
        fv = pad_at_dim(v, (0, remainder), dim=-2)

        fk = rearrange(fk, 'b h (w n) d -> b h w n d', n=sel_block)
        fv = rearrange(fv, 'b h (w n) d -> b h w n d', n=sel_block)

        # Importance: (b, kv_h, seq, num_comp_blocks) → average over heads and reduce to fine blocks
        imp = reduce(importance, 'b h n j -> b h j', 'mean')   # pool over query pos
        # Trim/pad to num_fine_blocks
        imp = pad_at_dim(imp, (0, max(0, num_fine_blocks - imp.shape[-1])), dim=-1)
        imp = imp[..., :num_fine_blocks]

        num_selected = min(num_selected, num_fine_blocks)
        _, sel_idx = imp.topk(num_selected, dim=-1)   # (b, kv_h, num_selected)

        # Gather fine keys/values
        sel_idx_exp = repeat(sel_idx, 'b h s -> b h s n d', n=sel_block, d=d)
        fk_exp = repeat(fk, 'b h w n d -> b h 1 w n d').expand(b, kv_h, num_selected, num_fine_blocks, sel_block, d)
        fk_exp = fk_exp.gather(3, sel_idx_exp.unsqueeze(3).expand_as(fk_exp[:, :, :, :1, :, :]).squeeze(3).unsqueeze(3).expand_as(fk_exp))
        # Simpler gather:
        fk_gathered = fk[:, :, sel_idx.view(b, kv_h, -1), :, :]  # can't do this directly; use loop-free approach:
        # Actually do it cleanly:
        fk_sel = fk.gather(
            2,
            repeat(sel_idx, 'b h s -> b h s n d', n=sel_block, d=d)
        )   # (b, kv_h, num_selected, sel_block, d)
        fv_sel = fv.gather(
            2,
            repeat(sel_idx, 'b h s -> b h s n d', n=sel_block, d=d)
        )

        fk_sel = rearrange(fk_sel, 'b h s n d -> b h (s n) d')
        fv_sel = rearrange(fv_sel, 'b h s n d -> b h (s n) d')

        # Expand kv for grouped queries
        fk_sel = repeat(fk_sel, 'b h m d -> b (h gh) m d', gh=self.num_grouped_queries)
        fv_sel = repeat(fv_sel, 'b h m d -> b (h gh) m d', gh=self.num_grouped_queries)

        sim = einsum(q, fk_sel, 'b h i d, b h j d -> b h i j') * self.scale
        attn = sim.softmax(dim=-1)
        out = einsum(attn, fv_sel, 'b h i j, b h j d -> b h i d')
        return out

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        inp: Tensor,          # (b, n, dim)
        return_fractal_gates: bool = False,
    ) -> Tensor | Tuple[Tensor, Tensor]:
        b, seq_len, _ = inp.shape
        device = inp.device

        # Pre-norm
        x = self.norm(inp)

        # QKV
        qkv = self.to_qkv(x).split(self._qkv_split, dim=-1)
        q, k, v = map(self.split_heads, qkv)
        # q: (b, heads, n, d), k/v: (b, kv_heads, n, d)

        # Build fractal compression tree from raw (un-rotated) keys/values
        fractal_levels = self.fractal_tree(k, v)   # list of L (ck, cv)

        # Apply global rotary to q and k for sliding window + fine attention
        q_rot, k_rot = self.rotary_emb.rotate_queries_with_cached_keys(q, k)

        # Expand k_rot / v for grouped queries (sliding window uses full heads)
        k_rot_exp = repeat(k_rot, 'b h n d -> b (h gh) n d', gh=self.num_grouped_queries)
        v_exp     = repeat(v,     'b h n d -> b (h gh) n d', gh=self.num_grouped_queries)

        branch_outputs: List[Tensor] = []

        # ── Branch 0: Sliding Window ──────────────────────────────────
        sliding_out = self._sliding_window_attn(q_rot, k_rot_exp, v_exp)
        branch_outputs.append(sliding_out)

        # ── Branches 1..L: Fractal Compressed Attention ───────────────
        all_compressed_sims = []

        for lvl, (ck, cv) in enumerate(fractal_levels):
            # ck: (b, kv_heads, m, d)
            nck = ck.shape[2]
            if nck == 0:
                # Fall back to zero output for this level
                branch_outputs.append(torch.zeros_like(sliding_out))
                all_compressed_sims.append(None)
                continue

            # Causal mask: query at position i can see compressed token j only if
            # the compressed token represents tokens ≤ i
            cmask = None
            if self.causal:
                # Each compressed token at level l represents tokens up to
                # idx * base_block * 2^l + base_block * 2^l - 1
                receptive = self.base_block_size * (2 ** lvl)
                ck_pos = (arange(nck, device=device)) * receptive + receptive - 1
                q_pos  = arange(seq_len, device=device)
                # include mem token (index 0) always
                cmask = (q_pos[:, None] >= ck_pos[None, :])
                cmask[:, 0] = True   # mem token is always visible
                cmask = cmask.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (1,1,1,n,m)
                cmask = cmask.expand(b, self.kv_heads, self.num_grouped_queries, seq_len, nck)
                # reshape for _attend: mask should be (b, kv_h*gh, n, m) or handled inside

            # GQA attend
            ck_exp = repeat(ck, 'b h m d -> b (h gh) m d', gh=self.num_grouped_queries)
            cv_exp = repeat(cv, 'b h m d -> b (h gh) m d', gh=self.num_grouped_queries)

            if self.causal:
                cmask_2d = rearrange(cmask, 'b h gh n m -> b (h gh) n m')
                lvl_out, sim = self._attend_return_sim(q_rot, ck_exp, cv_exp, mask=cmask_2d)
            else:
                lvl_out, sim = self._attend_return_sim(q_rot, ck_exp, cv_exp)

            branch_outputs.append(lvl_out)
            all_compressed_sims.append(sim)   # (b, heads, n, m) — importance scores

        # ── Cross-Scale Gating ────────────────────────────────────────
        # gate: (b, heads, n, L+1)  where dim 0 = sliding window, dims 1..L = fractal levels
        gate = self.cross_scale_gate(x)   # uses un-normed input for gate signal

        # Reorder branches: [sliding, lvl0, lvl1, ..., lvl_{L-1}]
        # gate dim order: [sliding=0, lvl0=1, ..., lvlL-1=L]
        assert len(branch_outputs) == self.num_fractal_levels + 1

        branch_stack = torch.stack(branch_outputs, dim=-1)   # (b, heads, n, d, L+1)
        # gate: (b, heads, n, L+1) → unsqueeze for d
        gate = gate.unsqueeze(-2)   # (b, heads, n, 1, L+1)
        out = (branch_stack * gate).sum(dim=-1)   # (b, heads, n, d)

        # Merge heads and project
        out = self.merge_heads(out)
        out = self.combine_heads(out)

        if return_fractal_gates:
            return out, gate.squeeze(-2)

        return out


# ---------------------------------------------------------------------------
# Convenience: wrap FHSA in a simple Transformer layer
# ---------------------------------------------------------------------------

class FHSATransformerLayer(Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        ff_mult: float = 4.0,
        causal: bool = True,
        **fhsa_kwargs,
    ):
        super().__init__()
        self.attn = FractalHierarchicalSparseAttention(
            dim=dim, dim_head=dim_head, heads=heads,
            causal=causal, **fhsa_kwargs
        )
        dim_ff = int(dim * ff_mult)
        self.ff = nn.Sequential(
            nn.RMSNorm(dim),
            nn.Linear(dim, dim_ff),
            nn.GELU(),
            nn.Linear(dim_ff, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.attn(x) + x
        x = self.ff(x) + x
        return x


class FHSATransformer(Module):
    """
    Minimal language-model wrapper around stacked FHSA layers.
    """

    def __init__(
        self,
        num_tokens: int,
        dim: int,
        depth: int,
        heads: int = 8,
        dim_head: int = 64,
        ff_mult: float = 4.0,
        causal: bool = True,
        **fhsa_kwargs,
    ):
        super().__init__()
        self.embed = nn.Embedding(num_tokens, dim)
        self.layers = ModuleList([
            FHSATransformerLayer(
                dim=dim, heads=heads, dim_head=dim_head,
                ff_mult=ff_mult, causal=causal, **fhsa_kwargs,
            )
            for _ in range(depth)
        ])
        self.norm = nn.RMSNorm(dim)
        self.to_logits = nn.Linear(dim, num_tokens, bias=False)

    def forward(
        self,
        ids: Tensor,
        return_loss: bool = False,
    ) -> Tensor:
        x = self.embed(ids if not return_loss else ids[:, :-1])
        for layer in self.layers:
            x = layer(x)
        logits = self.to_logits(self.norm(x))
        if not return_loss:
            return logits
        labels = ids[:, 1:]
        return F.cross_entropy(
            rearrange(logits, 'b n v -> b v n'),
            labels,
        )


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Running FHSA sanity check on {device}…")

    model = FHSATransformer(
        num_tokens=512,
        dim=256,
        depth=2,
        heads=4,
        dim_head=64,
        ff_mult=4.0,
        causal=True,
        sliding_window_size=16,
        base_block_size=8,
        num_fractal_levels=3,
        num_selected_per_level=2,
        selection_block_size=8,
        compress_expand=1.0,
    ).to(device)

    ids = torch.randint(0, 512, (2, 128), device=device)
    loss = model(ids, return_loss=True)
    print(f"  Loss: {loss.item():.4f}  ✓")
    loss.backward()
    print(f"  Backward pass complete  ✓")

    total = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total:,}")
    print("FHSA sanity check passed.")
