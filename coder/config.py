# =============================================================================
# Configuration Dataclasses — Manifold-Preserving Guidance for Discrete
# Graph Flow Matching (DeFoG + Guidance + Manifold Projection)
# =============================================================================

from dataclasses import dataclass, field
from typing import Optional, Tuple


# =============================================================================
# Graph Vocabulary
# =============================================================================

@dataclass
class GraphConfig:
    """Defines the molecular graph vocabulary (atom types, bond types)."""
    atom_types: Tuple[str, ...] = (
        'C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I', 'B',
    )
    bond_types: Tuple[str, ...] = (
        'NONE', 'SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC',
    )
    max_atoms: int = 64          # maximum number of nodes in a generated graph
    charge_feat: bool = True     # include formal charge as a node feature
    chirality_feat: bool = True  # include chiral tag as a node feature
    use_valence: bool = True     # expose valence constraints for manifold projection

    @property
    def num_atom_types(self) -> int:
        return len(self.atom_types)

    @property
    def num_bond_types(self) -> int:
        return len(self.bond_types)

    @property
    def num_node_feats(self) -> int:
        """Total node feature dimension = atom types + optional charge + optional chirality."""
        base = self.num_atom_types
        if self.charge_feat:
            base += 1   # charge bucket (one scalar, binned into categories in practice)
        if self.chirality_feat:
            base += 4   # CHI_TETRAHEDRAL_CW, CCW, CHI_OTHER, CHI_UNSPECIFIED
        return base

    @property
    def num_edge_feats(self) -> int:
        return self.num_bond_types

    @property
    def prior_node_probs(self) -> float:
        """Uniform probability for each node feature (prior distribution)."""
        return 1.0 / self.num_node_feats

    @property
    def prior_edge_probs(self) -> float:
        """Uniform probability for each edge feature (prior distribution)."""
        return 1.0 / self.num_edge_feats


# =============================================================================
# DeFoG Backbone
# =============================================================================

@dataclass
class DeFoGConfig:
    """DeFoG (Discrete Flow Matching for Graph Generation) backbone config."""
    # ===== Graph definition =====
    graph: GraphConfig = field(default_factory=GraphConfig)

    # ===== Backbone architecture =====
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024             # feed-forward hidden dim
    d_timestep: int = 128        # timestep embedding dim
    dropout: float = 0.1
    activation: str = 'silu'

    # ===== Graph mixing strategy =====
    mixer: str = 'graph_transformer'  # 'graph_transformer' | 'mpnn' | 'egt'
    edge_aware: bool = True           # edge features attend in attention
    graph_pooling: str = 'sum'        # 'sum' | 'mean' | 'cls' (virtual node)

    # ===== Flow matching specifics =====
    flow_type: str = 'ctmc'              # 'ctmc' | 'dirichlet'
    timesteps: int = 1000                # training discretization
    sampling_steps: int = 50             # inference steps (5% of 1000)
    noise_schedule: str = 'linear'       # 'linear' | 'cosine' | 'polynomial'
    distortion: float = 0.0              # DeFoG distortion parameter
    target_guidance: float = 0.0         # DeFoG target guidance strength (different from property guidance)

    # ===== Training =====
    batch_size: int = 128
    learning_rate: float = 2e-4
    warmup_steps: int = 5000
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    dtype: str = 'float32'

    # ===== Loss =====
    loss_type: str = 'cross_entropy'   # per-categorical-variable CE
    aux_loss_weight: float = 0.01      # auxiliary denoising loss weight


# =============================================================================
# Property Predictor
# =============================================================================

@dataclass
class PropertyPredictorConfig:
    """Lightweight GNN property predictor for guidance."""
    enabled: bool = True
    architecture: str = 'mlp_on_backbone'  # 'mlp_on_backbone' | 'separate_gnn' | 'gradient_free'

    # If 'separate_gnn' is used:
    d_hidden: int = 128
    n_layers: int = 3
    predictor_pooling: str = 'mean'

    # ===== Which properties to predict =====
    properties: Tuple[str, ...] = ('qed', 'sa', 'logp')

    # ===== Training =====
    predictor_lr: float = 1e-3
    predictor_weight_decay: float = 1e-5
    train_on_clean_only: bool = False
    noise_levels_for_training: Tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75)

    # ===== Guidance hyperparameters (inference) =====
    default_guidance_strength: float = 0.5
    guidance_strength_per_property: Tuple[float, ...] = (0.5, 0.3, 0.4)
    gradient_clip_guided: float = 5.0
    temperature: float = 1.0

    def num_properties(self) -> int:
        return len(self.properties)


# =============================================================================
# Manifold Projection
# =============================================================================

@dataclass
class ManifoldProjectionConfig:
    """Manifold projection operator to enforce graph validity constraints."""
    enabled: bool = True

    # ===== Constraints to enforce =====
    enforce_valence: bool = True
    enforce_ring_strain: bool = True
    enforce_sanity: bool = True
    enforce_charge_neutrality: bool = True

    # ===== Projection algorithm =====
    projection_method: str = 'greedy_logit_correction'
    projection_steps: int = 3
    projection_strength: float = 0.8

    # ===== Projection schedule =====
    ramp_type: str = 'linear'      # 'linear' | 'exponential' | 'constant'
    ramp_start: float = 0.0        # at t=1 (fully noisy), no projection
    ramp_end: float = 1.0          # at t=0 (fully denoised), full projection


# =============================================================================
# Guidance Composer
# =============================================================================

@dataclass
class GuidanceComposerConfig:
    """Composable multi-objective guidance strategy."""
    enabled: bool = True

    # ===== Composition strategy =====
    composition: str = 'weighted_sum'  # 'weighted_sum' | 'product_of_experts' | 'pareto_moo'
    normalize_gradients: bool = True

    # ===== Pareto multi-objective (if composition = 'pareto_moo') =====
    pareto_max_iter: int = 100
    pareto_lr: float = 0.01

    # ===== Dynamic weight adaptation =====
    adaptive_weights: bool = False
    weight_adapt_frequency: int = 10


# =============================================================================
# Evaluation
# =============================================================================

@dataclass
class EvalConfig:
    """Evaluation pipeline configuration."""
    # ===== Dataset =====
    dataset: str = 'MOSES'         # 'MOSES' | 'QM9' | 'ZINC250k'
    split: str = 'random'          # 'random' | 'scaffold'
    ood_eval: bool = True

    # ===== Metrics collected =====
    validity: bool = True
    property_satisfaction: bool = True
    fcd: bool = True
    diversity: bool = True
    sampling_efficiency: bool = True
    pareto_frontier: bool = True

    # ===== Property thresholds (for attainment rate) =====
    qed_threshold: float = 0.7
    sa_threshold: float = 4.0
    logp_lower: float = -0.5
    logp_upper: float = 3.0

    # ===== Sample sizes =====
    num_samples_id: int = 10000
    num_samples_ood: int = 5000
    num_samples_unconditional: int = 10000


# =============================================================================
# Top-Level Config
# =============================================================================

@dataclass
class FullModelConfig:
    """Top-level configuration for manifold-preserving guided flow matching."""
    graph: GraphConfig = field(default_factory=GraphConfig)
    backbone: DeFoGConfig = field(default_factory=DeFoGConfig)
    predictor: PropertyPredictorConfig = field(default_factory=PropertyPredictorConfig)
    projection: ManifoldProjectionConfig = field(default_factory=ManifoldProjectionConfig)
    composer: GuidanceComposerConfig = field(default_factory=GuidanceComposerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # ===== System =====
    seed: int = 42
    device: str = 'cuda'
    output_dir: str = './outputs'
    wandb_project: str = 'mol-flow-guidance'
    log_every: int = 100
    save_every: int = 1000
