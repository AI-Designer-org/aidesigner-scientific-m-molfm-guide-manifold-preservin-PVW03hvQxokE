# =============================================================================
# FullModel — End-to-End Manifold-Preserving Guided Flow Matching
# =============================================================================
#
# Ties together all components:
#   - DeFoG backbone (unconditional discrete flow matching denoiser)
#   - Multi-property predictor (lightweight guidance signal)
#   - Guidance composer (weighted-sum gradient composition)
#   - Manifold projection (validity-enforcing post-guidance correction)
#   - Guided sampler (full inference loop)
#
# Training modes:
#   1. train_backbone() — train unconditional DeFoG backbone
#   2. train_predictor() — train property predictor on frozen backbone
#   3. sample() — run inference (unconditional, guided, or guided+projected)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from config import FullModelConfig, DeFoGConfig
from backbone import DeFoGDenoiser, BaseOperator, count_params
from flow_matching import (
    DiscreteFlowNoisingProcess,
    flow_matching_loss,
    sample_prior,
)
from predictor import MultiPropertyPredictor
from guidance import ManifoldProjection, GuidanceComposer
from sampler import GuidedSampler


# =============================================================================
# Full Model
# =============================================================================

class FullModel(nn.Module):
    """End-to-end model for manifold-preserving guided discrete flow matching.

    Usage:
        model = FullModel(config)
        model = model.to(device)

        # Phase 1: Train backbone (unconditional)
        model.train_backbone()
        for batch in dataloader:
            loss = model.backbone_step(batch)

        # Phase 2: Train predictor (frozen backbone)
        model.train_predictor()
        for batch in dataloader:
            loss = model.predictor_step(batch)

        # Phase 3: Guided sampling
        model.eval()
        model.sampler.sample_guided(B, device)
    """

    def __init__(self, config: FullModelConfig):
        super().__init__()
        self.config = config
        self.backbone_cfg = config.backbone

        # ---- Synchronise graph config across all components ----
        # The top-level config.graph is the canonical graph definition.
        # Ensure backbone and noising use the same graph dimensions.
        config.backbone.graph = config.graph

        # ---- Components ----
        self.backbone = DeFoGDenoiser(config.backbone)
        self.noising = DiscreteFlowNoisingProcess(config.backbone)

        self.predictor = MultiPropertyPredictor(
            config.predictor, config.graph, config.backbone.d_model,
        ) if config.predictor.enabled else None

        self.composer = GuidanceComposer(config.composer)
        self.projection = ManifoldProjection(config.projection, config.graph)

        self.sampler = GuidedSampler(
            self.backbone, self.predictor, self.composer,
            self.projection, config,
        )

        # ---- Training state ----
        self._backbone_optimizer = None
        self._predictor_optimizer = None
        self._backbone_scheduler = None
        self._predictor_scheduler = None
        self._train_step = 0

    # =========================================================================
    # Phase 1: Backbone Training (Unconditional Discrete Flow Matching)
    # =========================================================================

    def train_backbone(self) -> None:
        """Set model to backbone training mode: backbone train, predictor eval/frozen."""
        self.backbone.train()
        if self.predictor is not None:
            self.predictor.eval()

    def configure_backbone_optimizer(self) -> torch.optim.Optimizer:
        """Create the backbone optimizer with learning rate and weight decay."""
        cfg = self.backbone_cfg
        self._backbone_optimizer = torch.optim.AdamW(
            self.backbone.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        return self._backbone_optimizer

    def backbone_step(
        self,
        clean_graph: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Single backbone training step.

        Args:
            clean_graph: dict with 'nodes' (B,N,F_node) one-hot, 'edges' (B,N,N,F_edge) one-hot,
                        'mask' (B,N)
        Returns:
            (loss, loss_components_dict)
        """
        B = clean_graph['nodes'].shape[0]
        device = clean_graph['nodes'].device

        # 1. Sample noise level t ~ Uniform(0, 1)
        t = self.noising.sample_noise_level(B, device)           # (B,)

        # 2. Noise the clean graph
        noised = self.noising.noise_graph(clean_graph, t)         # (B, N, F_node), (B, N, N, F_edge)

        # 3. Backbone forward: predict clean logits from noised input
        clean_logits = self.backbone(
            node_feats=noised['nodes'],
            edge_feats=noised['edges'],
            t=t,
            mask=clean_graph['mask'],
            use_checkpoint=False,
        )

        # 4. Flow matching loss
        loss, components = flow_matching_loss(
            clean_logits, clean_graph, clean_graph['mask'], self.backbone_cfg,
        )

        return loss, components

    # =========================================================================
    # Phase 2: Property Predictor Training
    # =========================================================================

    def train_predictor(self) -> None:
        """Set model to predictor training mode: backbone frozen, predictor train."""
        self.backbone.eval()
        if self.predictor is not None:
            self.predictor.train()

    def requires_predictor_grad(self, requires_grad: bool = False) -> None:
        """Freeze or unfreeze the predictor."""
        if self.predictor is not None:
            for p in self.predictor.parameters():
                p.requires_grad_(requires_grad)

    def configure_predictor_optimizer(self) -> torch.optim.Optimizer:
        """Create the predictor optimizer."""
        cfg = self.config.predictor
        if self.predictor is None:
            raise ValueError("Predictor not enabled in config")
        self._predictor_optimizer = torch.optim.AdamW(
            self.predictor.parameters(),
            lr=cfg.predictor_lr,
            weight_decay=cfg.predictor_weight_decay,
        )
        return self._predictor_optimizer

    def predictor_step(
        self,
        clean_graph: Dict[str, torch.Tensor],
        properties: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Single predictor training step on MULTI-NOISE-LEVEL data.

        Key design choice: the predictor is trained on graphs at various
        noise levels so it can provide meaningful gradients at any point
        in the sampling loop. For each training step, we randomly select
        a noise level from {0.0, 0.1, 0.25, 0.5, 0.75}.

        Args:
            clean_graph: dict with 'nodes', 'edges', 'mask'
            properties: dict mapping property names to (B,) scalar targets
        Returns:
            MSE loss (scalar)
        """
        if self.predictor is None:
            raise ValueError("Predictor not enabled")

        B = clean_graph['nodes'].shape[0]
        device = clean_graph['nodes'].device

        # Random noise level
        noise_levels = self.config.predictor.noise_levels_for_training
        noise_level = noise_levels[torch.randint(0, len(noise_levels), (1,)).item()]
        t = torch.full((B,), noise_level, device=device)            # (B,)

        # Noise the graph
        noised = self.noising.noise_graph(clean_graph, t)

        # Forward through frozen backbone (no grad for backbone only)
        with torch.no_grad():
            if self.predictor.architecture == 'mlp_on_backbone':
                hidden = self.backbone.extract_hidden(
                    node_feats=noised['nodes'],
                    edge_feats=noised['edges'],
                    t=t,
                    mask=clean_graph['mask'],
                )
            elif self.predictor.architecture == 'separate_gnn':
                gnn_out = self.predictor.run_gnn_on_graph(
                    noised['nodes'], noised['edges'],
                    clean_graph['mask'], t,
                )
            else:
                raise NotImplementedError(
                    f"Predictor training for '{self.predictor.architecture}' not implemented"
                )

        # Predictor forward OUTSIDE no_grad so gradients flow to predictor params
        if self.predictor.architecture == 'mlp_on_backbone':
            predictions = self.predictor(hidden, clean_graph['mask'], t)
        elif self.predictor.architecture == 'separate_gnn':
            predictions = self.predictor.predict_from_graph_rep(
                gnn_out['graph_rep'], t,
            )

        # MSE loss for each property
        loss = torch.tensor(0.0, device=device)
        for prop_name in self.config.predictor.properties:
            if prop_name in properties:
                pred = predictions[prop_name]                      # (B,)
                target = properties[prop_name]                     # (B,)
                loss = loss + F.mse_loss(pred, target)

        return loss

    # =========================================================================
    # Sampling (Inference)
    # =========================================================================

    def sample(
        self,
        B: int,
        device: torch.device,
        mode: str = 'guided',
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Generate molecular graphs.

        Args:
            B: batch size
            device: torch device
            mode: 'unconditional' | 'guided' | 'guided_projected'
            **kwargs: passed through to sampler
        Returns:
            dict with one-hot 'nodes', 'edges', 'mask'
        """
        self.eval()

        if mode == 'unconditional':
            return self.sampler.sample_unconditional(B, device)
        elif mode == 'guided':
            return self.sampler.sample_guided(B, device, use_guidance=True, use_projection=False)
        elif mode == 'guided_projected':
            return self.sampler.sample_guided(B, device, use_guidance=True, use_projection=True)
        else:
            raise ValueError(f"Unknown sampling mode: {mode}")

    # =========================================================================
    # Utilities
    # =========================================================================

    def count_params(self) -> None:
        """Print parameter counts for all components."""
        print("=== Full Model ===")
        count_params(self)
        print("--- Backbone ---")
        count_params(self.backbone)
        if self.predictor is not None:
            print("--- Predictor ---")
            count_params(self.predictor)

    def forward(self, *args, **kwargs):
        """Forward pass delegates to sample (for nn.Module compatibility)."""
        return self.sample(*args, **kwargs)
