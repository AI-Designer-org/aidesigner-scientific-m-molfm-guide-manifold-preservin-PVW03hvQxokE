# =============================================================================
# Flow Matching — CTMC Discrete Flow: Noising, Loss, and Sampling Update
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from config import DeFoGConfig


# =============================================================================
# Prior Sampling
# =============================================================================

def sample_prior(
    B: int,
    N_max: int,
    config: 'GraphConfig',
    device: torch.device = torch.device('cpu'),
) -> Dict[str, torch.Tensor]:
    """Sample from the uniform prior over atom and bond types.

    Returns a dict with:
        'nodes': (B, N_max, num_node_feats) — uniform distribution
        'edges': (B, N_max, N_max, num_edge_feats) — uniform distribution
        'mask':  (B, N_max) — all True (no padding in prior)
    """
    num_node_feats = config.num_node_feats
    num_edge_feats = config.num_edge_feats

    node_prior = torch.full(
        (B, N_max, num_node_feats),
        1.0 / num_node_feats,
        device=device,
    )                                                       # (B, N_max, num_node_feats)

    edge_prior = torch.full(
        (B, N_max, N_max, num_edge_feats),
        1.0 / num_edge_feats,
        device=device,
    )                                                       # (B, N_max, N_max, num_edge_feats)

    mask = torch.ones(B, N_max, dtype=torch.bool, device=device)  # (B, N_max)

    return {'nodes': node_prior, 'edges': edge_prior, 'mask': mask}


# =============================================================================
# Discrete Flow Noising Process
# =============================================================================

class DiscreteFlowNoisingProcess:
    """CTMC (Continuous-Time Markov Chain) noising process.

    The forward process linearly interpolates between the data distribution
    and the uniform prior in probability space:
        p(x_t) = (1 - t) * p(x_0) + t * p(prior)

    For training, given a clean one-hot graph x_0 and a noise level t,
    we sample the noised representation x_t directly from this mixture.
    """

    def __init__(self, config: DeFoGConfig):
        self.config = config
        self.graph = config.graph

    def noise_graph(
        self,
        clean_graph: Dict[str, torch.Tensor],
        t: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Apply the forward noising process.

        Given clean one-hot features, produces noised probability vectors
        by mixing with the uniform prior: x_t = (1-t) * x_0 + t * prior.

        Args:
            clean_graph: dict with 'nodes' (B,N,F_node), 'edges' (B,N,N,F_edge), 'mask' (B,N)
                nodes and edges are one-hot encoded
            t: (B,) — noise levels in [0, 1]
        Returns:
            dict with noised 'nodes', 'edges', and 'mask'
        """
        B = clean_graph['nodes'].shape[0]
        device = clean_graph['nodes'].device
        t = t.to(device)

        # Expand t to broadcast over feature dims
        t_nodes = t[:, None, None]       # (B, 1, 1)
        t_edges = t[:, None, None, None]  # (B, 1, 1, 1)

        # Prior probabilities
        prior_nodes = 1.0 / self.graph.num_node_feats           # scalar
        prior_edges = 1.0 / self.graph.num_edge_feats           # scalar

        # Linear interpolation in probability space
        noised_nodes = (1.0 - t_nodes) * clean_graph['nodes'] + t_nodes * prior_nodes
        noised_edges = (1.0 - t_edges) * clean_graph['edges'] + t_edges * prior_edges

        return {
            'nodes': noised_nodes,      # (B, N, num_node_feats)
            'edges': noised_edges,      # (B, N, N, num_edge_feats)
            'mask': clean_graph['mask'],  # (B, N)
        }

    def sample_noise_level(self, B: int, device: torch.device) -> torch.Tensor:
        """Sample uniform noise levels t ~ Uniform(0, 1) for training.

        Returns: (B,) float tensor in [0, 1]
        """
        return torch.rand(B, device=device)  # (B,)


# =============================================================================
# Flow Matching Loss
# =============================================================================

def flow_matching_loss(
    clean_logits: Dict[str, Optional[torch.Tensor]],
    clean_graph: Dict[str, torch.Tensor],
    mask: torch.Tensor,
    config: DeFoGConfig,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Discrete flow matching cross-entropy loss.

    The model predicts p_θ(x_0 | x_t), and we compute CE against the true x_0.

    Loss = CE(node_types) + CE(bond_types)
         + aux_loss_weight * CE(charge)   (if charge_feat)
         + aux_loss_weight * CE(chirality) (if chirality_feat)

    Args:
        clean_logits: dict with 'nodes': (B, N, F_node) logits, 'edges': (B, N, N, F_edge) logits or None
        clean_graph:  dict with 'nodes': (B, N, F_node) one-hot, 'edges': (B, N, N, F_edge) one-hot
        mask:         (B, N) — padding mask
        config:       DeFoGConfig
    Returns:
        (total_loss, loss_components_dict)
    """
    B, N = mask.shape
    device = mask.device

    # ---- Node loss (atom types) ----
    node_logits = clean_logits['nodes']                          # (B, N, num_node_feats)
    node_targets = clean_graph['nodes']                           # (B, N, num_node_feats)

    # Cross-entropy: logits vs one-hot targets
    node_loss = F.cross_entropy(
        node_logits.reshape(-1, node_logits.shape[-1]),           # (B*N, num_node_feats)
        node_targets.reshape(-1, node_targets.shape[-1]).argmax(dim=-1),  # (B*N,)
        reduction='none',
    )                                                             # (B*N,)
    node_loss = node_loss.view(B, N)                              # (B, N)
    node_loss = (node_loss * mask).sum() / mask.sum().clamp(min=1)

    components = {'node_loss': node_loss.item() if node_loss.numel() == 1 else node_loss.mean().item()}

    # ---- Edge loss (bond types) ----
    if clean_logits['edges'] is not None:
        edge_logits = clean_logits['edges']                       # (B, N, N, num_edge_feats)
        edge_targets = clean_graph['edges']                        # (B, N, N, num_edge_feats)

        edge_loss = F.cross_entropy(
            edge_logits.reshape(-1, edge_logits.shape[-1]),       # (B*N*N, num_edge_feats)
            edge_targets.reshape(-1, edge_targets.shape[-1]).argmax(dim=-1),  # (B*N*N,)
            reduction='none',
        )                                                         # (B*N*N,)
        edge_loss = edge_loss.view(B, N, N)                       # (B, N, N)
        edge_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)       # (B, N, N)
        edge_loss = (edge_loss * edge_mask).sum() / edge_mask.sum().clamp(min=1)

        components['edge_loss'] = edge_loss.item() if edge_loss.numel() == 1 else edge_loss.mean().item()
    else:
        edge_loss = torch.tensor(0.0, device=device)

    total_loss = node_loss + edge_loss

    # ---- Auxiliary losses (charge, chirality) ----
    # These are treated as additional classification heads within the node features.
    # The first `num_atom_types` dims are the atom type; the rest are aux features.
    num_atom_types = config.graph.num_atom_types
    if config.graph.charge_feat or config.graph.chirality_feat:
        aux_logits = node_logits[:, :, num_atom_types:]          # (B, N, num_aux)
        aux_targets = node_targets[:, :, num_atom_types:]        # (B, N, num_aux)

        if aux_logits.shape[-1] > 0:
            # Charge (1 dim): binary classification (or regression)
            # Chirality (4 dims): 4-way classification
            # We treat each aux feature independently
            aux_loss = F.binary_cross_entropy_with_logits(
                aux_logits,
                aux_targets,
                reduction='none',
            )                                                    # (B, N, num_aux)
            aux_loss = aux_loss.mean(dim=-1)                     # (B, N)
            aux_loss = (aux_loss * mask).sum() / mask.sum().clamp(min=1)
            total_loss = total_loss + config.aux_loss_weight * aux_loss
            components['aux_loss'] = aux_loss.item() if aux_loss.numel() == 1 else aux_loss.mean().item()

    return total_loss, components


# =============================================================================
# CTMC Sampling Update (Probability-Flow ODE)
# =============================================================================

def flow_update_probability(
    x_t: Dict[str, torch.Tensor],
    clean_logits: Dict[str, Optional[torch.Tensor]],
    t: float,
    dt: float,
    config: DeFoGConfig,
) -> Dict[str, torch.Tensor]:
    """One-step probability-flow ODE update for discrete flow matching.

    The probability flow ODE in probability space is:
        dp_t / dt = prior - p_θ(x_0 | x_t)

    Discretized backward Euler:
        p_{t-Δt} = p_t + Δt * (p_θ - prior)

    Where p_θ = softmax(clean_logits) is the predicted clean distribution.

    Args:
        x_t: dict with current 'nodes' (B,N,F_node) and 'edges' (B,N,N,F_edge) probs
        clean_logits: dict with predicted clean logits for 'nodes' and 'edges'
        t: current noise level in [0, 1]
        dt: step size (Δt)
        config: DeFoGConfig
    Returns:
        dict with updated 'nodes' and 'edges' probability tensors
    """
    graph = config.graph

    # ---- Node update ----
    current_nodes = x_t['nodes']                                 # (B, N, F_node)
    pred_nodes = F.softmax(clean_logits['nodes'].float(), dim=-1).to(
        current_nodes.dtype
    )                                                            # (B, N, F_node)

    prior_nodes = torch.full_like(pred_nodes, graph.prior_node_probs)

    # Probability flow ODE update: p_{t-Δt} = p_t + Δt * (p_θ - prior)
    delta_nodes = pred_nodes - prior_nodes                        # (B, N, F_node)
    updated_nodes = current_nodes + dt * delta_nodes              # (B, N, F_node)

    # Clamp to valid probability simplex
    updated_nodes = updated_nodes.clamp(min=0.0)
    updated_nodes = updated_nodes / updated_nodes.sum(dim=-1, keepdim=True).clamp(min=1e-10)

    # ---- Edge update ----
    updated_edges = None
    if clean_logits['edges'] is not None:
        current_edges = x_t['edges']                              # (B, N, N, F_edge)
        pred_edges = F.softmax(clean_logits['edges'].float(), dim=-1).to(
            current_edges.dtype
        )                                                         # (B, N, N, F_edge)

        prior_edges = torch.full_like(pred_edges, graph.prior_edge_probs)

        delta_edges = pred_edges - prior_edges                     # (B, N, N, F_edge)
        updated_edges = current_edges + dt * delta_edges           # (B, N, N, F_edge)
        updated_edges = updated_edges.clamp(min=0.0)
        updated_edges = updated_edges / updated_edges.sum(dim=-1, keepdim=True).clamp(min=1e-10)

    return {'nodes': updated_nodes, 'edges': updated_edges, 'mask': x_t.get('mask')}


# =============================================================================
# Hard Categorical Sampling (for final decoding)
# =============================================================================

def sample_categorical(
    probs: Dict[str, torch.Tensor],
    mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Convert probability distributions to one-hot categorical samples.

    Args:
        probs: dict with 'nodes' (B,N,F_node) and 'edges' (B,N,N,F_edge) probs
        mask: (B, N) — padding mask
    Returns:
        dict with one-hot 'nodes' and 'edges'
    """
    # Sample nodes
    node_samples = F.one_hot(
        probs['nodes'].argmax(dim=-1),
        num_classes=probs['nodes'].shape[-1],
    ).float()                                                    # (B, N, F_node)
    node_samples = node_samples * mask.unsqueeze(-1)             # mask padding

    # Sample edges
    edge_samples = None
    if probs['edges'] is not None:
        edge_samples = F.one_hot(
            probs['edges'].argmax(dim=-1),
            num_classes=probs['edges'].shape[-1],
        ).float()                                                # (B, N, N, F_edge)
        edge_mask = (mask.unsqueeze(-1) * mask.unsqueeze(-2)).unsqueeze(-1)      # (B, N, N, 1)
        edge_samples = edge_samples * edge_mask

    return {'nodes': node_samples, 'edges': edge_samples, 'mask': mask}
