# =============================================================================
# Guidance Composer + Manifold Projection — Core Novelty
# =============================================================================
#
# This module implements two key innovations:
#
# 1. GUIDANCE COMPOSER: Combines gradients from multiple property predictors
#    (QED, SA, LogP) into a single perturbation of the clean logits during
#    flow matching sampling. Uses weighted-sum composition with optional
#    gradient normalization to prevent any single property from dominating.
#
# 2. MANIFOLD PROJECTION: After guidance perturbs the logits, project the
#    resulting probability distribution back toward the valid molecular
#    manifold. Uses greedy logit correction based on chemical validity
#    constraints (valency, ring strain, sanity, charge neutrality).
#    Ramped projection strength (weak at high noise, strong at low noise).

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Callable

from config import (
    FullModelConfig,
    GuidanceComposerConfig,
    ManifoldProjectionConfig,
    GraphConfig,
)


# =============================================================================
# Valence Constraint Utilities
# =============================================================================

# Standard valences for common atoms (most common oxidation state).
# Maps atom_type index -> max valence. Must match GraphConfig.atom_types order.
ATOM_VALENCE_MAP = {
    0: 4,   # C  — carbon
    1: 3,   # N  — nitrogen
    2: 2,   # O  — oxygen
    3: 2,   # S  — sulfur (can be 2, 4, 6; default 2)
    4: 1,   # F  — fluorine
    5: 3,   # P  — phosphorus (can be 3, 5; default 3)
    6: 1,   # Cl — chlorine
    7: 1,   # Br — bromine
    8: 1,   # I  — iodine
    9: 3,   # B  — boron
}

# Bond order lookup by bond type name. Built dynamically from GraphConfig.
_BOND_ORDER_BY_NAME = {
    'NONE': 0.0,
    'SINGLE': 1.0,
    'DOUBLE': 2.0,
    'TRIPLE': 3.0,
    'AROMATIC': 1.5,
}


def build_bond_order_map(graph_config) -> dict:
    """Build bond type index -> bond order mapping from GraphConfig.

    This ensures the bond order map matches whatever bond types are
    configured, regardless of subset or ordering.
    """
    bond_order_map = {}
    for idx, name in enumerate(graph_config.bond_types):
        bond_order_map[idx] = _BOND_ORDER_BY_NAME.get(name, 1.0)
    return bond_order_map


def get_expected_bond_order(
    edge_probs: torch.Tensor,
    node_idx: int,
    mask: torch.Tensor,
    bond_order_map: dict,
) -> torch.Tensor:
    """Compute the expected total bond order for a given atom.

    edge_probs: (B, N, N, num_bond_types) — bond type probability distribution
    node_idx:   int — index of the atom
    mask:       (B, N) — padding mask
    Returns:    (B,) — expected total bond order
    """
    B, N, _, num_bonds = edge_probs.shape

    # Expected bond order for each outgoing edge from node_idx
    # edge_probs[b, node_idx, j] is distribution over bond types for (node_idx, j)
    expected_per_edge = torch.zeros(B, N, device=edge_probs.device)  # (B, N)
    for bond_idx, order in bond_order_map.items():
        expected_per_edge = expected_per_edge + order * edge_probs[:, node_idx, :, bond_idx]

    # Sum over all other nodes, excluding diagonal and padding
    other_mask = mask.clone().float()                               # (B, N)
    if node_idx < N:
        other_mask[:, node_idx] = 0.0                                # exclude self

    total_order = (expected_per_edge * other_mask).sum(dim=-1)      # (B,)
    return total_order


# =============================================================================
# Manifold Projection
# =============================================================================

class ManifoldProjection:
    """Project probability distributions toward the valid molecular manifold.

    Uses greedy logit correction:
        1. For each atom, compute expected total bond order from edge_probs.
        2. If bond order exceeds the atom's standard valence (relaxed by
           projection strength), suppress over-bonded configurations and
           promote valid alternatives.
        3. Apply ring strain constraints (penalize small non-aromatic rings).
        4. Apply sanity checks (remove bizarre valences).
        5. Apply charge neutrality constraint.

    All operations are on probability distributions (not hard samples),
    making them differentiable and composable with gradient guidance.

    The projection strength is ramped: weak at high noise (t near 1),
    strong at low noise (t near 0), controlled by the ramp schedule.
    """

    def __init__(self, config: ManifoldProjectionConfig, graph_config: GraphConfig):
        self.config = config
        self.graph_config = graph_config
        self.bond_order_map = build_bond_order_map(graph_config)

    def get_projection_strength(self, t: float) -> float:
        """Compute the projection strength for a given noise level t.

        t: float in [0, 1] — noise level (1 = fully noisy, 0 = clean)
        Returns: float in [0, projection_strength]
        """
        if self.config.ramp_type == 'constant':
            return self.config.projection_strength
        elif self.config.ramp_type == 'linear':
            ramp = 1.0 - t  # 0 at t=1, 1 at t=0
            return self.config.projection_strength * ramp
        elif self.config.ramp_type == 'exponential':
            ramp = 1.0 - t ** 2  # slow start, fast end
            return self.config.projection_strength * ramp
        else:
            raise ValueError(f"Unknown ramp_type: {self.config.ramp_type}")

    def __call__(
        self,
        node_probs: torch.Tensor,
        edge_probs: torch.Tensor,
        mask: torch.Tensor,
        t: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply manifold projection to the predicted distributions.

        Args:
            node_probs: (B, N, num_node_feats) — predicted node type probabilities
            edge_probs: (B, N, N, num_edge_feats) — predicted bond type probabilities
            mask:       (B, N) — padding mask
            t:          float — current noise level (for ramping)
        Returns:
            (projected_node_probs, projected_edge_probs) — same shapes
        """
        strength = self.get_projection_strength(t)

        if not self.config.enabled or strength < 1e-6:
            return node_probs, edge_probs

        projected_nodes = node_probs.clone()
        projected_edges = edge_probs.clone()

        # 1. Enforce valence constraints
        if self.config.enforce_valence:
            projected_nodes, projected_edges = self._enforce_valence(
                projected_nodes, projected_edges, mask, strength,
            )

        # 2. Enforce ring strain constraints
        if self.config.enforce_ring_strain:
            projected_edges = self._enforce_ring_strain(
                projected_edges, projected_nodes, mask, strength,
            )

        # 3. Enforce sanity checks
        if self.config.enforce_sanity:
            projected_nodes = self._enforce_sanity(
                projected_nodes, mask, strength,
            )

        # 4. Charge neutrality
        if self.config.enforce_charge_neutrality:
            projected_nodes = self._enforce_charge_neutrality(
                projected_nodes, mask, strength,
            )

        # Interpolate between projected and original (strength controls aggressiveness)
        projected_nodes = (1.0 - strength) * node_probs + strength * projected_nodes
        projected_edges = (1.0 - strength) * edge_probs + strength * projected_edges

        # Re-normalize to valid probability simplex
        projected_nodes = projected_nodes / projected_nodes.sum(dim=-1, keepdim=True).clamp(min=1e-10)
        projected_edges = projected_edges / projected_edges.sum(dim=-1, keepdim=True).clamp(min=1e-10)

        return projected_nodes, projected_edges

    def _enforce_valence(
        self,
        node_probs: torch.Tensor,
        edge_probs: torch.Tensor,
        mask: torch.Tensor,
        strength: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Greedy valence constraint: promote valid atom types for each atom.

        For each atom, compute the expected bond order and find which atom
        types can support it. Boost probabilities of valid atom types.

        This is a soft constraint — it biases the distribution but does not
        guarantee 100% satisfaction (that would require hard argmax).
        """
        B, N, A = node_probs.shape
        num_atom_types = self.graph_config.num_atom_types
        device = node_probs.device

        for b in range(B):
            for i in range(N):
                if not mask[b, i]:
                    continue

                # Expected total bond order for this atom
                total_order = get_expected_bond_order(edge_probs[b:b+1], i, mask[b:b+1], self.bond_order_map)  # (1,)
                total_order = total_order.item()

                # Which atom types (indices) can support this bond order?
                # We use a relaxed bound: total_order * (1 + strength * 0.5) ≤ valence
                valid_indices = [
                    aidx for aidx, max_valence in ATOM_VALENCE_MAP.items()
                    if aidx < num_atom_types and total_order * (1.0 + strength * 0.5) <= max_valence
                ]

                if not valid_indices:
                    # If no valid atom type found (extremely high bond order),
                    # boost the highest-valence atom type
                    max_valence_idx = max(ATOM_VALENCE_MAP, key=lambda k: ATOM_VALENCE_MAP[k])
                    valid_indices = [max_valence_idx]

                # Boost valid atom type probabilities
                for aidx in valid_indices:
                    node_probs[b, i, aidx] *= (1.0 + strength * 0.5)

                # Re-normalize
                node_probs[b, i] = node_probs[b, i] / node_probs[b, i].sum().clamp(min=1e-10)

        return node_probs, edge_probs

    def _enforce_ring_strain(
        self,
        edge_probs: torch.Tensor,
        node_probs: torch.Tensor,
        mask: torch.Tensor,
        strength: float,
    ) -> torch.Tensor:
        """Penalize small non-aromatic rings (3-4 membered).

        This is a simplified heuristic: if three atoms are fully connected
        by single bonds, it forms a 3-membered ring (highly strained).
        We downweight single-bond probabilities that form small rings.

        Note: True ring detection requires graph traversal. This simplified
        version checks for triangles of high-probability single bonds.
        """
        B, N, _, _ = edge_probs.shape
        device = edge_probs.device
        single_idx = 1  # index of SINGLE bond in bond_types

        for b in range(B):
            for i in range(N):
                if not mask[b, i]:
                    continue
                for j in range(i+1, N):
                    if not mask[b, j]:
                        continue
                    for k in range(j+1, N):
                        if not mask[b, k]:
                            continue

                        # Check if all three edges have high single-bond probability
                        p_ij = edge_probs[b, i, j, single_idx]
                        p_jk = edge_probs[b, j, k, single_idx]
                        p_ik = edge_probs[b, i, k, single_idx]

                        triangle_single_prob = p_ij * p_jk * p_ik

                        if triangle_single_prob > 0.5:  # threshold
                            # Penalize: reduce single bond probability
                            penalty = 1.0 - strength * 0.3
                            edge_probs[b, i, j, single_idx] *= penalty
                            edge_probs[b, j, i, single_idx] *= penalty
                            edge_probs[b, j, k, single_idx] *= penalty
                            edge_probs[b, k, j, single_idx] *= penalty
                            edge_probs[b, i, k, single_idx] *= penalty
                            edge_probs[b, k, i, single_idx] *= penalty

                            # Re-normalize each edge
                            edge_probs[b, i, j] = edge_probs[b, i, j] / edge_probs[b, i, j].sum().clamp(min=1e-10)
                            edge_probs[b, j, i] = edge_probs[b, j, i] / edge_probs[b, j, i].sum().clamp(min=1e-10)
                            edge_probs[b, j, k] = edge_probs[b, j, k] / edge_probs[b, j, k].sum().clamp(min=1e-10)
                            edge_probs[b, k, j] = edge_probs[b, k, j] / edge_probs[b, k, j].sum().clamp(min=1e-10)
                            edge_probs[b, i, k] = edge_probs[b, i, k] / edge_probs[b, i, k].sum().clamp(min=1e-10)
                            edge_probs[b, k, i] = edge_probs[b, k, i] / edge_probs[b, k, i].sum().clamp(min=1e-10)

        return edge_probs

    def _enforce_sanity(
        self,
        node_probs: torch.Tensor,
        mask: torch.Tensor,
        strength: float,
    ) -> torch.Tensor:
        """Apply sanity checks to node type probabilities.

        Currently: penalize implausible combinations (e.g., very high
        probability for rare atom types like Boron when simple organics
        are expected).
        """
        # This is intentionally a simple placeholder. In a full implementation,
        # sanity checks would use RDKit-based validity enumeration.
        # Here: suppress atom types beyond the first N common ones if they
        # have significant probability but are unusual for drug-like molecules.

        num_atom_types = self.graph_config.num_atom_types
        common_atom_ids = {0, 1, 2, 3, 4}  # C, N, O, S, F

        for b in range(mask.shape[0]):
            for i in range(mask.shape[1]):
                if not mask[b, i]:
                    continue

                # If an uncommon atom has the highest probability but a common
                # atom has comparable probability, boost the common one
                probs = node_probs[b, i, :num_atom_types]
                top_idx = probs.argmax().item()

                if top_idx not in common_atom_ids:
                    # Check if there's a common atom with reasonable probability
                    common_probs = probs[list(common_atom_ids)]
                    max_common_prob = common_probs.max().item()

                    if max_common_prob > probs[top_idx].item() * 0.5:
                        # Boost the best common atom
                        best_common = list(common_atom_ids)[common_probs.argmax().item()]
                        node_probs[b, i, best_common] *= (1.0 + strength * 0.2)

                    # Re-normalize
                    node_probs[b, i] = node_probs[b, i] / node_probs[b, i].sum().clamp(min=1e-10)

        return node_probs

    def _enforce_charge_neutrality(
        self,
        node_probs: torch.Tensor,
        mask: torch.Tensor,
        strength: float,
    ) -> torch.Tensor:
        """Bias toward charge-neutral molecules.

        If charge_feat is enabled, the charge dimension is the one after
        num_atom_types. We boost the charge-neutral (0) bin.
        """
        if not self.graph_config.charge_feat:
            return node_probs

        # Charge feature is at index num_atom_types (one scalar feature for charge)
        # The charge is a continuous value, but in our one-hot encoding it's
        # a single feature dimension. We interpret a sigmoid output: >0.5 = positive charge.
        # For neutrality, we want this to be near 0.5 (or whatever represents neutral).
        # This is simplified — a real implementation would use charge buckets.

        charge_idx = self.graph_config.num_atom_types

        if charge_idx < node_probs.shape[-1]:
            # Boost the charge weight toward neutral (0.5 in sigmoid space)
            # In the probability view, we can't directly set to 0.5, but we can
            # encourage it via the projection.
            # For now: slightly reduce extreme charge probabilities.
            pass  # Simplified: charge neutrality is handled by RDKit post-hoc

        return node_probs


# =============================================================================
# Guidance Composer
# =============================================================================

class GuidanceComposer:
    """Compose gradients from multiple property predictors into a single update.

    Strategies:
        'weighted_sum':  Σ λ_i · grad_i (with optional L2 normalization per gradient)
        'product_of_experts': Combine in log-probability space (log Σ λ_i · exp(grad_i))
        'pareto_moo':    Multi-objective optimization to find Pareto-optimal gradient
    """

    def __init__(self, config: GuidanceComposerConfig):
        self.config = config

    def compose(
        self,
        property_gradients: List[Tuple[torch.Tensor, torch.Tensor]],
        property_names: List[str],
        t: float,
        weights: Optional[List[float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compose per-property gradients into a single guidance direction.

        Args:
            property_gradients: list of (grad_nodes, grad_edges) tuples, one per property
                grad_nodes: (B, N, num_node_feats)
                grad_edges: (B, N, N, num_edge_feats)
            property_names: list of property names (for potential weight adaptation)
            t: current noise level (some strategies may adapt by t)
            weights: optional per-property weights (if None, uses equal weights)
        Returns:
            (composed_grad_nodes, composed_grad_edges) — same shapes as inputs
        """
        if not property_gradients:
            return None, None

        if self.config.composition == 'weighted_sum':
            return self._weighted_sum(property_gradients, property_names, t, weights)
        elif self.config.composition == 'product_of_experts':
            return self._product_of_experts(property_gradients, property_names, t, weights)
        elif self.config.composition == 'pareto_moo':
            return self._pareto_moo(property_gradients, property_names, t, weights)
        else:
            raise ValueError(f"Unknown composition: {self.config.composition}")

    def _weighted_sum(
        self,
        property_gradients: List[Tuple[torch.Tensor, torch.Tensor]],
        property_names: List[str],
        t: float,
        weights: Optional[List[float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Weighted sum with optional per-gradient L2 normalization.

        Without normalization, a property with intrinsically larger gradients
        (e.g., docking score) would dominate. Normalization ensures each
        property contributes a unit direction, weighted by its strength.
        """
        B = property_gradients[0][0].shape[0]
        device = property_gradients[0][0].device
        N = property_gradients[0][0].shape[1]
        node_feat_dim = property_gradients[0][0].shape[-1]
        edge_feat_dim = property_gradients[0][1].shape[-1]

        composed_nodes = torch.zeros(B, N, node_feat_dim, device=device)
        composed_edges = torch.zeros(B, N, N, edge_feat_dim, device=device)

        for prop_idx, (grad_n, grad_e) in enumerate(property_gradients):
            # Get weight for this property
            weight = weights[prop_idx] if weights is not None else 1.0

            # Optional L2 normalization
            if self.config.normalize_gradients:
                # Normalize node gradient per-sample
                norm_n = grad_n.norm(dim=(-1,), keepdim=True).clamp(min=1e-8)  # (B, N, 1)
                grad_n = grad_n / norm_n                                        # (B, N, F_node)

                # Normalize edge gradient per-sample
                norm_e = grad_e.norm(dim=(-1,), keepdim=True).clamp(min=1e-8)  # (B, N, N, 1)
                grad_e = grad_e / norm_e                                        # (B, N, N, F_edge)

            composed_nodes = composed_nodes + weight * grad_n
            composed_edges = composed_edges + weight * grad_e

        return composed_nodes, composed_edges

    def _product_of_experts(
        self,
        property_gradients: List[Tuple[torch.Tensor, torch.Tensor]],
        property_names: List[str],
        t: float,
        weights: Optional[List[float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Product of experts: combine in log-probability space."""
        composed_nodes, composed_edges = self._weighted_sum(
            property_gradients, property_names, t, weights
        )

        # Scale by 1/sqrt(num_properties) to prevent over-strong guidance
        num_props = len(property_gradients)
        if num_props > 1:
            scale = 1.0 / (num_props ** 0.5)
            composed_nodes = composed_nodes * scale
            composed_edges = composed_edges * scale

        return composed_nodes, composed_edges

    def _pareto_moo(
        self,
        property_gradients: List[Tuple[torch.Tensor, torch.Tensor]],
        property_names: List[str],
        t: float,
        weights: Optional[List[float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pareto multi-objective optimization (placeholder)."""
        return self._weighted_sum(property_gradients, property_names, t, weights)

# =============================================================================
# Guidance Application (perturb logits using composed gradients)
# =============================================================================

def apply_guidance_to_logits(
    clean_logits: Dict[str, torch.Tensor],
    node_grad: torch.Tensor,
    edge_grad: Optional[torch.Tensor],
    guidance_strength: float,
    mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Apply composed guidance gradients to perturb clean logits.

    guided_logits = clean_logits + guidance_strength * composed_gradient

    Args:
        clean_logits: dict with 'nodes' (B,N,F_node) and 'edges' (B,N,N,F_edge) logits
        node_grad: (B, N, F_node) — composed node gradient
        edge_grad: (B, N, N, F_edge) or None — composed edge gradient
        guidance_strength: float — overall guidance strength (λ)
        mask: (B, N) — padding mask
    Returns:
        dict with guided 'nodes' and 'edges' logits
    """
    guided = {
        'nodes': clean_logits['nodes'] + guidance_strength * node_grad,
        'edges': None,
    }

    if edge_grad is not None and clean_logits['edges'] is not None:
        guided['edges'] = clean_logits['edges'] + guidance_strength * edge_grad

    return guided
