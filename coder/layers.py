# =============================================================================
# Common Layers — Sinusoidal Timestep Embedding, Edge-Biased Attention,
# SwiGLU FFN, Graph Transformer Block
# =============================================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# =============================================================================
# Timestep Embedding
# =============================================================================

class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding with MLP projection to d_model.

    Uses the standard sinusoidal position encoding from Vaswani et al.,
    scaled by 10000, then projected through a two-layer SiLU MLP.
    """

    def __init__(self, d_timestep: int, d_model: int):
        super().__init__()
        self.d_timestep = d_timestep
        self.mlp = nn.Sequential(
            nn.Linear(d_timestep, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: (B,) — timesteps in [0, 1]
        Returns: (B, d_model)
        """
        B = t.shape[0]
        device = t.device

        # Sinusoidal encoding
        half_dim = self.d_timestep // 2
        emb = math.log(10000) / (half_dim - 1) if half_dim > 1 else 0.0
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=t.dtype) * -emb)  # (half_dim,)
        emb = t[:, None] * emb[None, :]  # (B, half_dim)
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)  # (B, d_timestep)

        # If odd dimension, pad one extra zero
        if self.d_timestep % 2 == 1:
            emb = F.pad(emb, (0, 1))

        return self.mlp(emb)  # (B, d_model)


# =============================================================================
# Edge-Biased Multi-Head Self-Attention
# =============================================================================

class EdgeBiasedMultiheadAttention(nn.Module):
    """Multi-head self-attention with edge feature bias for molecular graphs.

    The attention score between node i and node j is:
        score(i,j) = (Q_i · K_j) / sqrt(d_head) + bias_ij
    where bias_ij is projected from edge features (bond type) through a learned
    linear layer, producing a per-head scalar.

    Shape convention: (B, N, D) for node features, (B, N, N, D) for edge features.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, \
            f"d_model={d_model} must be divisible by n_heads={n_heads}"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # Edge projection to per-head attention bias
        self.W_e = nn.Linear(d_model, n_heads, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_features: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x:              (B, N, d_model) — node features
        edge_features:  (B, N, N, d_model) or None — edge features for attention bias
        mask:           (B, N) — padding mask (True = real node, False = padding)
        Returns:        (B, N, d_model)
        """
        B, N, D = x.shape

        # Project to Q, K, V
        q = self.W_q(x)                                         # (B, N, d_model)
        k = self.W_k(x)                                         # (B, N, d_model)
        v = self.W_v(x)                                         # (B, N, d_model)

        # Reshape to multi-head: (B, n_heads, N, d_head)
        q = q.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale          # (B, n_heads, N, N)

        # Add edge bias if provided
        if edge_features is not None:
            edge_bias = self.W_e(edge_features)                 # (B, N, N, n_heads)
            edge_bias = edge_bias.permute(0, 3, 1, 2)          # (B, n_heads, N, N)
            attn = attn + edge_bias

        # Apply padding mask
        if mask is not None:
            attn_mask = mask[:, None, :] * mask[:, :, None]    # (B, N, N)
            attn = attn.masked_fill(~attn_mask.unsqueeze(1), float('-inf'))

        # Softmax with bf16/fp16 safety
        attn_weights = F.softmax(attn.float(), dim=-1).to(attn.dtype)  # (B, n_heads, N, N)
        # Guard against NaN from all-masked rows (padded query positions)
        attn_weights = attn_weights.nan_to_num(0.0)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        out = attn_weights @ v                                  # (B, n_heads, N, d_head)

        # Zero out padded positions
        if mask is not None:
            out = out * mask[:, None, :, None]                 # (B, 1, N, 1) broadcast

        # Reshape back to (B, N, d_model)
        out = out.transpose(1, 2).contiguous().view(B, N, D)   # (B, N, d_model)

        return self.W_o(out)                                    # (B, N, d_model)


# =============================================================================
# SwiGLU Feed-Forward Network
# =============================================================================

class SwiGLUFFN(nn.Module):
    """Feed-forward network with SwiGLU activation.

    SwiGLU(x) = SiLU(x · W_gate) ⊙ (x · W_up)
    Output = SwiGLU(x) · W_down

    Uses separate gate and up projections (no bias) for parameter efficiency,
    consistent with modern transformer practice.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.W_gate = nn.Linear(d_model, d_ff, bias=False)
        self.W_up = nn.Linear(d_model, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., d_model)
        Returns: (..., d_model)
        """
        gate = F.silu(self.W_gate(x))              # (..., d_ff)
        up = self.W_up(x)                           # (..., d_ff)
        hidden = gate * up                          # (..., d_ff)
        hidden = self.dropout(hidden)
        return self.W_down(hidden)                  # (..., d_model)


# =============================================================================
# Graph Transformer Block
# =============================================================================

class GraphTransformerBlock(nn.Module):
    """A single Graph Transformer block with Pre-LN structure.

    For each node:  x = x + EdgeBiasedMHSA(LN(x), edge_features=LN(edge))
                    x = x + SwiGLU_FFN(LN(x))
    For each edge:  edge = edge + SwiGLU_FFN(LN(edge))    (if edge_aware)

    Pre-norm (LayerNorm before each sub-layer) stabilises training at depth
    by ensuring gradients flow unimpeded through the residual path.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        edge_aware: bool = True,
    ):
        super().__init__()
        self.edge_aware = edge_aware

        # Node sub-layers
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = EdgeBiasedMultiheadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout)

        # Edge sub-layer
        if edge_aware:
            self.norm_edge = nn.LayerNorm(d_model)
            self.edge_ffn = SwiGLUFFN(d_model, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_features: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        x:               (B, N, d_model) — node hidden states
        edge_features:   (B, N, N, d_model) or None — edge hidden states
        mask:            (B, N) — padding mask
        Returns:         ((B, N, d_model), (B, N, N, d_model) or None)
        """
        # ---- Attention sub-layer ----
        x_res = self.norm1(x)                              # (B, N, d_model)
        if edge_features is not None and self.edge_aware:
            e_res = self.norm_edge(edge_features)           # (B, N, N, d_model)
        else:
            e_res = None

        attn_out = self.attn(x_res, edge_features=e_res, mask=mask)  # (B, N, d_model)
        x = x + attn_out                                    # (B, N, d_model)

        # ---- FFN sub-layer ----
        x_res = self.norm2(x)                               # (B, N, d_model)
        ffn_out = self.ffn(x_res)                           # (B, N, d_model)
        x = x + ffn_out                                     # (B, N, d_model)

        # ---- Edge FFN sub-layer ----
        if edge_features is not None and self.edge_aware:
            e_res = self.norm_edge(edge_features)           # (B, N, N, d_model)
            edge_update = self.edge_ffn(e_res)              # (B, N, N, d_model)
            edge_features = edge_features + edge_update      # (B, N, N, d_model)

        return x, edge_features


# =============================================================================
# Global Pooling
# =============================================================================

def global_pooling(
    x: torch.Tensor,
    mask: torch.Tensor,
    mode: str = 'sum',
) -> torch.Tensor:
    """Permutation-invariant global pooling over nodes.

    x:      (B, N, D) — node features
    mask:   (B, N) — padding mask (True = real)
    mode:   'sum' | 'mean'

    Returns: (B, D)
    """
    mask = mask.unsqueeze(-1).float()                       # (B, N, 1)
    x = x * mask                                            # (B, N, D)

    if mode == 'sum':
        return x.sum(dim=1)                                 # (B, D)
    elif mode == 'mean':
        return x.sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # (B, D)
    else:
        raise ValueError(f"Unknown pooling mode: {mode}")
