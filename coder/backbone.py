# =============================================================================
# DeFoG Backbone — Discrete Flow Matching Denoiser (BaseOperator)
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
from abc import ABC, abstractmethod

from config import DeFoGConfig
from layers import (
    SinusoidalTimestepEmbedding,
    GraphTransformerBlock,
)


# =============================================================================
# Abstract Base Operator
# =============================================================================

class BaseOperator(ABC, nn.Module):
    """Base class for the core novel operator in the architecture.

    For this project, the DeFoG denoiser is the core operator: it takes a
    noised molecular graph (discrete probability distributions over atom and
    bond types at each position) and a timestep t, and predicts the clean
    graph distribution p_θ(x_0 | x_t).
    """

    @abstractmethod
    def forward(self, *args, **kwargs) -> torch.Tensor:
        """Forward pass; shapes depend on the specific operator."""
        pass


# =============================================================================
# DeFoG Denoiser — Graph Transformer Backbone
# =============================================================================

class DeFoGDenoiser(BaseOperator):
    """DeFoG-style discrete flow matching denoiser backbone.

    Architecture overview:
        1. Project node and edge features to d_model
        2. Add sinusoidal timestep embedding to each node
        3. Stack of GraphTransformerBlocks with edge-biased attention
        4. Output heads: node logits → num_node_feats, edge logits → num_edge_feats

    Shape convention:
        Nodes:  (B, N_max, F_node) where F_node = num_node_feats (one-hot or prob.)
        Edges:  (B, N_max, N_max, F_edge) where F_edge = num_edge_feats (one-hot or prob.)
        Mask:   (B, N_max) — True for real nodes, False for padding
    """

    def __init__(self, config: DeFoGConfig):
        super().__init__()
        self.config = config
        graph = config.graph

        # --- Embedding layers ---
        self.node_embed = nn.Linear(graph.num_node_feats, config.d_model)
        if config.edge_aware:
            self.edge_embed = nn.Linear(graph.num_edge_feats, config.d_model)

        # --- Timestep embedding ---
        self.time_embed = SinusoidalTimestepEmbedding(
            config.d_timestep, config.d_model,
        )

        # --- Graph Transformer blocks ---
        self.blocks = nn.ModuleList([
            GraphTransformerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
                edge_aware=config.edge_aware,
            )
            for _ in range(config.n_layers)
        ])

        # --- Output heads ---
        self.node_out = nn.Linear(config.d_model, graph.num_node_feats)
        if config.edge_aware:
            self.edge_out = nn.Linear(config.d_model, graph.num_edge_feats)

        # --- NaN guard (training only) ---
        self._nan_guard = config.dtype == 'float32'  # only check in fp32 for speed

    def extract_hidden(
        self,
        node_feats: torch.Tensor,
        edge_feats: Optional[torch.Tensor],
        t: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run the backbone up to (but not including) the output heads.

        This is used by the property predictor in 'mlp_on_backbone' mode,
        so the predictor can access the backbone's internal representations
        without recomputing the full model.

        Args:
            node_feats: (B, N_max, num_node_feats) — node features (noised)
            edge_feats: (B, N_max, N_max, num_edge_feats) or None
            t: (B,) — timesteps in [0, 1]
            mask: (B, N_max) — padding mask
        Returns:
            Dict with 'node_hidden': (B, N_max, d_model) and optionally
            'edge_hidden': (B, N_max, N_max, d_model)
        """
        B, N, _ = node_feats.shape

        # 1. Timestep embedding
        t_emb = self.time_embed(t)                          # (B, d_model)

        # 2. Initial projections
        h_node = self.node_embed(node_feats)                # (B, N, d_model)
        h_node = h_node + t_emb.unsqueeze(1)                 # (B, N, d_model)

        if edge_feats is not None and self.config.edge_aware:
            h_edge = self.edge_embed(edge_feats)             # (B, N, N, d_model)
        else:
            h_edge = None

        # 3. Graph Transformer blocks
        for block in self.blocks:
            h_node, h_edge = block(h_node, edge_features=h_edge, mask=mask)

        # 4. NaN guard (only check non-padded positions)
        if self.training and self._nan_guard:
            valid_mask = mask.unsqueeze(-1)                     # (B, N, 1)
            valid_h = h_node * valid_mask
            assert not torch.isnan(valid_h).any(), \
                f"NaN in {self.__class__.__name__} node hidden (valid positions)"

        return {'node_hidden': h_node, 'edge_hidden': h_edge}

    def forward(
        self,
        node_feats: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
        edge_feats: Optional[torch.Tensor] = None,
        use_checkpoint: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Full forward pass: hidden states → output logits.

        Args:
            node_feats: (B, N_max, num_node_feats) — node features
            edge_feats: (B, N_max, N_max, num_edge_feats) or None
            t: (B,) — timesteps in [0, 1]
            mask: (B, N_max) — padding mask
            use_checkpoint: if True, use gradient checkpointing
        Returns:
            Dict with 'nodes' logits (B, N_max, num_node_feats) and
            'edges' logits (B, N_max, N_max, num_edge_feats)
        """
        if use_checkpoint:
            from torch.utils.checkpoint import checkpoint
            hidden = checkpoint(
                self._forward_hidden, node_feats, edge_feats, t, mask,
                use_reentrant=False,
            )
        else:
            hidden = self._forward_hidden(node_feats, edge_feats, t, mask)

        # Output heads
        node_logits = self.node_out(hidden['node_hidden'])  # (B, N, num_node_feats)
        edge_logits = None
        if hidden['edge_hidden'] is not None:
            edge_logits = self.edge_out(hidden['edge_hidden'])  # (B, N, N, num_edge_feats)

        # Mask out padding
        node_logits = node_logits * mask.unsqueeze(-1)       # (B, N, num_node_feats)
        if edge_logits is not None:
            edge_mask = (mask.unsqueeze(-1) * mask.unsqueeze(-2)).unsqueeze(-1)  # (B, N, N, 1)
            edge_logits = edge_logits * edge_mask

        return {'nodes': node_logits, 'edges': edge_logits}

    def _forward_hidden(
        self,
        node_feats: torch.Tensor,
        edge_feats: Optional[torch.Tensor],
        t: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward through all blocks (extract_hidden alias for checkpoint compat)."""
        return self.extract_hidden(node_feats, edge_feats, t, mask)


# =============================================================================
# Helper: parameter count
# =============================================================================

def count_params(model: nn.Module) -> None:
    """Print total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total:,} | Trainable: {trainable:,}")
