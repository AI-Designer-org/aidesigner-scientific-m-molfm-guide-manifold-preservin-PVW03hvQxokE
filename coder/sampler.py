# =============================================================================
# Guided Sampling Loop — Core Inference Pipeline
# =============================================================================
#
# Orchestrates the full guided sampling loop:
#   1. Sample from prior (t=1, fully noisy)
#   2. For each step (t → t-Δt):
#     a. DeFoG backbone forward → predict clean logits p_θ(x_0 | x_t)
#     b. [GUIDANCE] Property predictors → gradients → compose → perturb logits
#     c. [MANIFOLD PROJECTION] Project toward valid molecular manifold
#     d. Flow matching update → x_{t-Δt}
#   3. Decode final sample → one-hot graph
#
# Two sampling modes:
#   - Unconditional: steps 2b and 2c skipped
#   - Guided: all steps executed
#
# The gradient-based guidance requires gradients through the backbone
# (or predictor). For efficiency, we use `torch.enable_grad()` only
# during the guidance step, and `torch.no_grad()` for the rest.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Callable

from config import FullModelConfig
from backbone import DeFoGDenoiser
from flow_matching import (
    sample_prior,
    flow_update_probability,
    sample_categorical,
)
from predictor import MultiPropertyPredictor
from guidance import (
    ManifoldProjection,
    GuidanceComposer,
    apply_guidance_to_logits,
)


# =============================================================================
# Guided Sampler
# =============================================================================

class GuidedSampler(nn.Module):
    """Orchestrates the full guided sampling process for molecular graph generation.

    This module ties together the DeFoG backbone, property predictors,
    guidance composer, and manifold projection into a single sampling loop.

    The sampling loop supports:
        - Unconditional generation (no guidance, no projection)
        - Guided generation (property predictor gradients)
        - Guided + manifold projection (full pipeline)

    Shape convention throughout: same as backbone.
    """

    def __init__(
        self,
        backbone: DeFoGDenoiser,
        predictor: Optional[MultiPropertyPredictor],
        composer: GuidanceComposer,
        projection: ManifoldProjection,
        config: FullModelConfig,
    ):
        super().__init__()
        self.backbone = backbone
        self.predictor = predictor
        self.composer = composer
        self.projection = projection
        self.config = config

    def sample_unconditional(
        self,
        B: int,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Unconditional sampling: no guidance, no manifold projection.

        Args:
            B: batch size
            device: torch device
        Returns:
            dict with one-hot 'nodes', 'edges', 'mask'
        """
        return self._sample(B, device, use_guidance=False, use_projection=False)

    def sample_guided(
        self,
        B: int,
        device: torch.device,
        use_guidance: bool = True,
        use_projection: bool = True,
        guidance_strength: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Guided sampling with optional manifold projection.

        Args:
            B: batch size
            device: torch device
            use_guidance: if True, apply property predictor gradients
            use_projection: if True, apply manifold projection after guidance
            guidance_strength: override the default guidance strength (λ)
        Returns:
            dict with one-hot 'nodes', 'edges', 'mask'
        """
        return self._sample(
            B, device,
            use_guidance=use_guidance,
            use_projection=use_projection,
            guidance_strength=guidance_strength,
        )

    def _sample(
        self,
        B: int,
        device: torch.device,
        use_guidance: bool = True,
        use_projection: bool = True,
        guidance_strength: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Internal sampling method with configurable guidance and projection.

        The sampling loop iterates from t=1 (fully noisy) to t=0 (clean)
        in steps of Δt = 1/sampling_steps.

        At each step:
        1. Backbone predicts clean logits from current state
        2. [Guidance] Compute property gradients and perturb logits
        3. [Projection] Project toward valid molecular manifold
        4. Flow update: Euler step in probability space

        Note: Guidance requires gradients through the backbone + predictor,
        so we avoid decorating with @torch.no_grad() and use explicit
        torch.no_grad() contexts for non-gradient portions.
        """
        cfg = self.config.backbone
        graph_cfg = self.config.graph
        num_steps = cfg.sampling_steps
        dt = 1.0 / num_steps
        N_max = graph_cfg.max_atoms
        needs_grad = use_guidance and self.predictor is not None

        # --- Prior sample (fully noisy, t=1) ---
        x_t = sample_prior(B, N_max, graph_cfg, device)            # uniform probs

        # --- Sampling loop ---
        for step_idx in range(num_steps):
            t_val = 1.0 - step_idx * dt  # t goes from 1 → 0
            t_tensor = torch.full((B,), t_val, device=device)

            # ----- 1. Backbone forward (under no_grad to avoid conflicting
            #      with the guidance graph in step 2) -----
            with torch.no_grad():
                clean_logits = self.backbone(
                    node_feats=x_t['nodes'],
                    edge_feats=x_t['edges'],
                    t=t_tensor,
                    mask=x_t['mask'],
                    use_checkpoint=False,
                )

            # ----- 2. Guidance: property predictor gradients -----
            if needs_grad and step_idx < num_steps - 1:
                clean_logits = self._run_guidance(
                    x_t, clean_logits, t_val, B, device,
                    guidance_strength=guidance_strength,
                )

            # ----- 3. Manifold Projection (no grad) -----
            if use_projection:
                with torch.no_grad():
                    # Convert logits to probabilities
                    node_probs = F.softmax(clean_logits['nodes'].float(), dim=-1).to(
                        clean_logits['nodes'].dtype
                    )                                              # (B, N, F_node)
                    edge_probs = None
                    if clean_logits['edges'] is not None:
                        edge_probs = F.softmax(clean_logits['edges'].float(), dim=-1).to(
                            clean_logits['edges'].dtype
                        )                                          # (B, N, N, F_edge)

                    # Apply projection
                    node_probs, edge_probs = self.projection(
                        node_probs, edge_probs, x_t['mask'], float(t_val),
                    )

                    # Convert back to logits for flow update
                    eps = 1e-10
                    clean_logits['nodes'] = torch.log(node_probs.clamp(min=eps))
                    if edge_probs is not None and clean_logits['edges'] is not None:
                        clean_logits['edges'] = torch.log(edge_probs.clamp(min=eps))

            # ----- 4. Flow matching update: x_t → x_{t-Δt} (no grad) -----
            with torch.no_grad():
                x_t = flow_update_probability(
                    x_t, clean_logits, t_val, dt, cfg,
                )                                                 # updated probs

        # --- Final decoding to one-hot ---
        with torch.no_grad():
            samples = sample_categorical(x_t, x_t['mask'])
        return samples

    def _run_guidance(
        self,
        x_t: Dict[str, torch.Tensor],
        clean_logits: Dict[str, torch.Tensor],
        t: float,
        B: int,
        device: torch.device,
        guidance_strength: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Apply guidance: compute property gradients and perturb logits.

        This requires gradients through the backbone/predictor, so we
        enable gradient computation for this step.

        The key design: we make the logits require gradients, soft-sample
        the graph from them, run the predictor, and backprop to get
        gradients w.r.t. the logits.
        """
        assert self.predictor is not None

        gs = guidance_strength if guidance_strength is not None else \
            self.config.predictor.default_guidance_strength

        # Make logits require gradients for guidance
        guided_nodes = clean_logits['nodes'].detach().clone()
        guided_edges = clean_logits['edges'].detach().clone() if clean_logits['edges'] is not None else None
        guided_nodes.requires_grad_(True)
        if guided_edges is not None:
            guided_edges.requires_grad_(True)

        # --- Forward through predictor to get property predictions ---
        # We need to convert logits → soft samples for the predictor

        # Soft sample from logits (differentiable approximation)
        soft_nodes = F.softmax(guided_nodes.float(), dim=-1).to(guided_nodes.dtype)        # (B, N, F_node)
        soft_edges = None
        if guided_edges is not None:
            soft_edges = F.softmax(guided_edges.float(), dim=-1).to(guided_edges.dtype)    # (B, N, N, F_edge)

        # Create hidden state dict for predictor
        if self.predictor.architecture == 'mlp_on_backbone':
            # We need backbone hidden states for this feature
            hidden = self.backbone.extract_hidden(
                node_feats=soft_nodes,
                edge_feats=soft_edges,
                t=torch.full((B,), t, device=device),
                mask=x_t['mask'],
            )
            predictions = self.predictor(
                hidden, x_t['mask'],
                t=torch.full((B,), t, device=device),
            )
        elif self.predictor.architecture == 'separate_gnn':
            # Run separate GNN on soft samples
            gnn_out = self.predictor.run_gnn_on_graph(
                soft_nodes, soft_edges, x_t['mask'],
                t=torch.full((B,), t, device=device),
            )
            predictions = self.predictor.predict_from_graph_rep(
                gnn_out['graph_rep'],
                t=torch.full((B,), t, device=device),
            )
        else:
            raise NotImplementedError(
                f"Guidance for architecture '{self.predictor.architecture}' not implemented"
            )

        # --- Compute gradients for each property ---
        property_gradients: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for prop_name in self.predictor.property_names:
            pred = predictions[prop_name]                          # (B,)

            # Gradient of property w.r.t. logits
            grads = torch.autograd.grad(
                pred.sum(),
                [guided_nodes, guided_edges] if guided_edges is not None else [guided_nodes],
                create_graph=False,
                allow_unused=True,
                retain_graph=True,
            )

            # Gradient clipping
            grad_n = grads[0]                                      # (B, N, F_node) or None
            # Handle allow_unused=True: a gradient can be None if the tensor
            # was not part of the computation graph
            grad_e = grads[1] if guided_edges is not None else None  # (B, N, N, F_edge) or None

            if grad_n is None:
                grad_n = torch.zeros_like(guided_nodes)
            if grad_e is None and guided_edges is not None:
                grad_e = torch.zeros_like(guided_edges)

            # Clip overall gradient norm
            total_norm = grad_n.norm()
            if grad_e is not None:
                total_norm = total_norm + grad_e.norm()

            if total_norm > self.config.predictor.gradient_clip_guided:
                scale = self.config.predictor.gradient_clip_guided / total_norm.clamp(min=1e-8)
                grad_n = grad_n * scale
                if grad_e is not None:
                    grad_e = grad_e * scale

            if grad_e is not None:
                property_gradients.append((grad_n, grad_e))
            else:
                property_gradients.append((grad_n, torch.zeros_like(guided_edges if guided_edges is not None else guided_nodes)))

        # --- Compose gradients ---
        # Use per-property guidance strengths from predictor config
        weights = list(self.config.predictor.guidance_strength_per_property[:len(property_gradients)])
        composed_nodes, composed_edges = self.composer.compose(
            property_gradients,
            self.predictor.property_names,
            float(t),
            weights=weights,
        )

        # Exit gradient scope
        guided_nodes = guided_nodes.detach()
        if guided_edges is not None:
            guided_edges = guided_edges.detach()

        if composed_nodes is None:
            return clean_logits

        # --- Apply guidance perturbation ---
        perturbed_logits = apply_guidance_to_logits(
            clean_logits={'nodes': clean_logits['nodes'].detach().clone(),
                          'edges': clean_logits['edges'].detach().clone() if clean_logits['edges'] is not None else None},
            node_grad=composed_nodes,
            edge_grad=composed_edges,
            guidance_strength=gs,
            mask=x_t['mask'],
        )

        return perturbed_logits

    def forward(
        self,
        B: int,
        device: torch.device,
        use_guidance: bool = False,
        use_projection: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Forward alias for sampling (compatibility with nn.Module)."""
        return self._sample(B, device, use_guidance, use_projection)
