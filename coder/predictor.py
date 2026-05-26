# =============================================================================
# Property Predictors — Lightweight Networks for Guidance Signal
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod

from config import PropertyPredictorConfig, GraphConfig
from layers import global_pooling


# =============================================================================
# Abstract Base Property Predictor
# =============================================================================

class BasePropertyPredictor(ABC, nn.Module):
    """Abstract base for a property predictor used to guide generation.

    The predictor estimates a scalar property value from a (possibly partially
    noised) graph representation. During guided inference, we take gradients
    of the predicted property w.r.t. the input logits to steer generation
    toward higher property values.
    """

    @abstractmethod
    def forward(
        self,
        graph_rep: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        graph_rep: (B, D) — pooled graph representation
        t:         (B,) — noise levels (not always used by predictor)
        Returns:   (B,) — predicted scalar property value
        """
        pass


# =============================================================================
# MLP-on-Backbone Predictor (Option A, Default)
# =============================================================================

class MLPOnBackbonePredictor(BasePropertyPredictor):
    """Lightweight MLP head on top of frozen backbone hidden states.

    The backbone's pooled node hidden states already encode rich molecular
    features. This predictor is a simple 2-layer MLP that maps the pooled
    representation to a scalar property value.

    Architecture: LN → Linear(d_model, d_hidden) → SiLU → Dropout → Linear(d_hidden, 1)
    """

    def __init__(self, d_model: int, d_hidden: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 1),
        )

    def forward(self, graph_rep: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        graph_rep: (B, D) — pooled backbone hidden states
        t:         (B,) — noise levels (unused for MLP-backbone; included for API compat)
        Returns:   (B,) — predicted scalar property
        """
        out = self.net(graph_rep)                                # (B, 1)
        return out.squeeze(-1)                                   # (B,)


# =============================================================================
# Separate GNN Predictor (Option B)
# =============================================================================

class SeparateGNNPredictor(BasePropertyPredictor):
    """Independent lightweight GNN for property prediction.

    Uses a simple 3-layer message-passing network on the noised graph,
    independent of the DeFoG backbone. This is more expensive but may
    capture property-specific features that the backbone doesn't emphasise.

    Architecture:
        Node embed → 3x GCN layers → global pooling → MLP head → scalar
    """

    def __init__(
        self,
        graph_config: GraphConfig,
        d_hidden: int,
        n_layers: int = 3,
        pooling: str = 'mean',
        dropout: float = 0.1,
    ):
        super().__init__()
        self.graph_config = graph_config
        self.pooling = pooling

        # Node embedding
        self.node_embed = nn.Linear(graph_config.num_node_feats, d_hidden)

        # Simple GCN layers (linear message + aggregation)
        self.convs = nn.ModuleList([
            nn.Linear(d_hidden, d_hidden) for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(d_hidden) for _ in range(n_layers)
        ])

        # Timestep embedding for GNN (small, to condition on noise level)
        self.t_embed = nn.Sequential(
            nn.Linear(1, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
        )

        # Output head
        self.head = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden // 2, 1),
        )

    def forward(self, graph_rep: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Note: This version takes a pre-pooled graph representation for API
        compatibility with MLPOnBackbonePredictor. The actual GNN is run
        externally and the result is pooled before calling this forward.

        graph_rep: (B, d_hidden) — pooled node representations
        t:         (B,) — noise levels
        Returns:   (B,) — predicted scalar property
        """
        # Add timestep conditioning
        t_emb = self.t_embed(t[:, None])                         # (B, d_hidden)
        h = graph_rep + t_emb                                     # (B, d_hidden)
        out = self.head(h)                                        # (B, 1)
        return out.squeeze(-1)                                    # (B,)

    def run_gnn(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        mask: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Run the GNN on raw graph data and return pooled representation.

        This is called during inference before the forward() method.

        node_feats: (B, N, F_node)
        edge_feats: (B, N, N, F_edge) — for degree computation
        mask:       (B, N)
        t:          (B,)
        Returns:    (B, d_hidden) — pooled node representations
        """
        B, N, _ = node_feats.shape

        # Initial node embedding
        h = self.node_embed(node_feats)                          # (B, N, d_hidden)

        # Add timestep conditioning to each node
        t_emb = self.t_embed(t[:, None])                         # (B, d_hidden)
        h = h + t_emb.unsqueeze(1)                                # (B, N, d_hidden)

        # Simple GCN layers (mean aggregation)
        for conv, norm in zip(self.convs, self.norms):
            h_res = norm(h)
            h_msg = F.silu(conv(h_res))                           # (B, N, d_hidden)
            # Mean aggregation over all nodes (simplified GCN)
            h_agg = h_msg.mean(dim=1, keepdim=True)               # (B, 1, d_hidden)
            h = h + h_agg                                         # (B, N, d_hidden)

        # Global pooling
        graph_rep = global_pooling(h, mask, mode=self.pooling)    # (B, d_hidden)
        return graph_rep


# =============================================================================
# Multi-Property Predictor (Manages Multiple Property Heads)
# =============================================================================

class MultiPropertyPredictor(nn.Module):
    """Manager for multiple property predictors (one per target property).

    During inference, each property predictor provides a scalar prediction,
    and we compute gradients w.r.t. input logits for guidance.

    Supports two architectures:
        'mlp_on_backbone' — single frozen backbone, per-property MLP heads
        'separate_gnn'    — per-property GNN (parameter sharing in GNN, separate heads)
    """

    def __init__(
        self,
        config: PropertyPredictorConfig,
        graph_config: GraphConfig,
        d_model: int,
    ):
        super().__init__()
        self.config = config
        self.graph_config = graph_config
        self.architecture = config.architecture
        self.property_names = config.properties
        self.num_properties = config.num_properties()

        # Create per-property predictors
        if self.architecture == 'mlp_on_backbone':
            self.predictors = nn.ModuleList([
                MLPOnBackbonePredictor(d_model, config.d_hidden)
                for _ in range(self.num_properties)
            ])
        elif self.architecture == 'separate_gnn':
            # Shared GNN body, per-property heads
            self.gnn_body = SeparateGNNPredictor(
                graph_config, config.d_hidden, config.n_layers,
                config.predictor_pooling,
            )
            # Each property gets its own head (already in SeparateGNNPredictor for single; here multi-head)
            self.heads = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(config.d_hidden),
                    nn.Linear(config.d_hidden, config.d_hidden // 2),
                    nn.SiLU(),
                    nn.Linear(config.d_hidden // 2, 1),
                )
                for _ in range(self.num_properties)
            ])
            # Timestep embedding for GNN
            self.t_embed = nn.Sequential(
                nn.Linear(1, config.d_hidden),
                nn.SiLU(),
                nn.Linear(config.d_hidden, config.d_hidden),
            )
            self.node_embed = nn.Linear(graph_config.num_node_feats, config.d_hidden)
            self.convs = nn.ModuleList([
                nn.Linear(config.d_hidden, config.d_hidden)
                for _ in range(config.n_layers)
            ])
            self.norms = nn.ModuleList([
                nn.LayerNorm(config.d_hidden) for _ in range(config.n_layers)
            ])
        elif self.architecture == 'gradient_free':
            # Gradient-free guidance uses a precomputed look-up; no network needed
            # (Placeholder — see guidance.py for gradient-free fallback)
            self.predictors = nn.ModuleList()
        else:
            raise ValueError(f"Unknown predictor architecture: {self.architecture}")

    def forward(
        self,
        hidden_states: Dict[str, torch.Tensor],
        mask: torch.Tensor,
        t: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Predict all properties from backbone hidden states.

        Args:
            hidden_states: dict from extract_hidden with 'node_hidden' (B,N,d_model)
                           and optionally 'edge_hidden' (B,N,N,d_model)
            mask: (B, N) — padding mask
            t:    (B,) — noise levels
        Returns:
            dict mapping property names to scalar predictions: (B,)
        """
        if self.architecture == 'mlp_on_backbone':
            # Pool node hidden states
            node_hidden = hidden_states['node_hidden']            # (B, N, d_model)
            graph_rep = global_pooling(
                node_hidden, mask, mode=self.config.predictor_pooling,
            )                                                     # (B, d_model)

            preds = {}
            for prop_idx, name in enumerate(self.property_names):
                preds[name] = self.predictors[prop_idx](graph_rep, t)  # (B,)
            return preds

        elif self.architecture == 'separate_gnn':
            # We need node_feats/extracted features. This runs the GNN body.
            # For this branch, hidden_states should contain the original graph features.
            # Since we're in 'separate_gnn' mode, we expect node_feats in hidden_states.
            node_feats = hidden_states.get('node_feats',
                                           hidden_states['node_hidden'])
            # Actually for separate_gnn we need the raw node features, not hidden states.
            # This forward assumes pre-computed graph_rep from run_gnn_on_graph.
            # For compatibility, we pool and predict if graph_rep provided.
            graph_rep = hidden_states.get(
                'graph_rep',
                global_pooling(node_feats, mask, mode=self.config.predictor_pooling),
            )                                                     # (B, d_hidden)

            t_emb = self.t_embed(t[:, None])                     # (B, d_hidden)
            h = graph_rep + t_emb                                  # (B, d_hidden)

            preds = {}
            for prop_idx, name in enumerate(self.property_names):
                preds[name] = self.heads[prop_idx](h).squeeze(-1)  # (B,)
            return preds

        else:  # gradient_free
            raise NotImplementedError("Gradient-free guidance not yet implemented")

    def run_gnn_on_graph(
        self,
        node_feats: torch.Tensor,
        edge_feats: Optional[torch.Tensor],
        mask: torch.Tensor,
        t: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run the GNN on raw graph features (separate_gnn mode only).

        node_feats: (B, N, F_node)
        edge_feats: (B, N, N, F_edge) or None
        mask:       (B, N)
        t:          (B,)
        Returns:    dict with 'graph_rep': (B, d_hidden) and 'node_hidden': (B, N, d_hidden)
        """
        assert self.architecture == 'separate_gnn', \
            "run_gnn_on_graph only available in 'separate_gnn' mode"

        B, N, _ = node_feats.shape
        device = node_feats.device

        h = self.node_embed(node_feats)                           # (B, N, d_hidden)
        t_emb = self.t_embed(t[:, None])                          # (B, d_hidden)
        h = h + t_emb.unsqueeze(1)                                 # (B, N, d_hidden)

        for conv, norm in zip(self.convs, self.norms):
            h_res = norm(h)                                        # (B, N, d_hidden)
            h_msg = F.silu(conv(h_res))                            # (B, N, d_hidden)
            h_agg = h_msg.mean(dim=1, keepdim=True)                 # (B, 1, d_hidden)
            h = h + h_agg                                          # (B, N, d_hidden)

        graph_rep = global_pooling(h, mask, mode=self.config.predictor_pooling)  # (B, d_hidden)
        return {'graph_rep': graph_rep, 'node_hidden': h}

    def predict_from_graph_rep(
        self,
        graph_rep: torch.Tensor,
        t: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Predict properties from a pre-computed graph representation.

        graph_rep: (B, D) — pooled representation
        t:         (B,)
        Returns:   dict with property name → (B,) scalar
        """
        if self.architecture == 'mlp_on_backbone':
            preds = {}
            for prop_idx, name in enumerate(self.property_names):
                preds[name] = self.predictors[prop_idx](graph_rep, t)
            return preds
        elif self.architecture == 'separate_gnn':
            t_emb = self.t_embed(t[:, None])                      # (B, d_hidden)
            h = graph_rep + t_emb                                  # (B, d_hidden)
            preds = {}
            for prop_idx, name in enumerate(self.property_names):
                preds[name] = self.heads[prop_idx](h).squeeze(-1)  # (B,)
            return preds
        else:
            raise NotImplementedError("Gradient-free guidance not yet implemented")
