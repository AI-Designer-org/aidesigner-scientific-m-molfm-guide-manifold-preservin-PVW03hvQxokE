# Architecture Design: Manifold-Preserving Guidance for Discrete Graph Flow Matching

---

## Domain Identification

| Layer | Domain | Role |
|---|---|---|
| **Core** | GenAI (Flow Matching) | Discrete flow matching over categorical graph variables via CTMC |
| **Core** | Graph ML | GNN/Graph Transformer backbone for molecular graph representation |
| **Applied** | Scientific ML | Drug discovery; molecular property prediction & generation |
| **Peripheral** | — | — |

---

## Upstream Research Lifecycle Contract

The research synthesis (stage 1) recommended the following primary direction:

> **Primary:** Inference-Time Guidance for Discrete Graph Flow Matching with Manifold Preservation
> **Hypothesis:** For discrete graph flow matching (DeFoG), composing lightweight property predictors with manifold-projection steps during inference produces higher-validity conditional molecules than either classifier-free guidance or post-hoc filtering, across both in-distribution and scaffold-novel (OOD) property conditions.

**Key design obligations derived from the research contract:**

| Obligation | Source |
|---|---|
| Discrete flow matching backbone (DeFoG-style) | Baseline requirement: reproduce DeFoG unconditional |
| Property predictor for partially noised graphs | Core novelty claim + blocking unknown |
| Manifold projection via graph-validity constraints | Core novelty claim |
| Composable multi-objective guidance | Novelty claim + evaluation requirement (Pareto frontier) |
| Scaffold-split OOD evaluation | Evaluation requirement from SCOPE-Bench |
| Validity rate, property satisfaction, FCD, diversity | Evaluation requirements |
| 5-10% of diffusion steps (few-step regime) | Baseline requirement; blocking unknown about steerability |

**Status:** `grounded` (novelty gap is real, gap analysis supported by multiple papers), `hypothesis` (the proposed solution is untested).

---

## ModelConfig Dataclass

```python
from dataclasses import dataclass, field
from typing import Optional, Tuple, List

# =============================================================================
# DeFoG Backbone — Discrete Flow Matching for Molecular Graphs
# =============================================================================

@dataclass
class GraphConfig:
    """Defines the molecular graph vocabulary (atom types, bond types)."""
    atom_types: Tuple[str, ...] = ('C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I', 'B')
    bond_types: Tuple[str, ...] = ('NONE', 'SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC')
    max_atoms: int = 64         # maximum number of nodes in a generated graph
    charge_feat: bool = True    # include formal charge as a node feature
    chirality_feat: bool = True # include chiral tag as a node feature
    use_valence: bool = True    # expose valence constraints for manifold projection

    @property
    def num_atom_types(self) -> int:
        return len(self.atom_types)

    @property
    def num_bond_types(self) -> int:
        return len(self.bond_types)

    @property
    def num_node_feats(self) -> int:
        base = self.num_atom_types
        if self.charge_feat:
            base += 1   # charge bucket
        if self.chirality_feat:
            base += 4   # CHI_TETRAHEDRAL_CW, CCW, CHI_OTHER, CHI_UNSPECIFIED
        return base

    @property
    def num_edge_feats(self) -> int:
        return self.num_bond_types


@dataclass
class DeFoGConfig:
    """DeFoG (Discrete Flow Matching for Graph Generation) backbone."""
    # ===== Graph definition =====
    graph: GraphConfig = field(default_factory=GraphConfig)

    # ===== Backbone architecture =====
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024           # feed-forward hidden dim
    d_timestep: int = 128      # timestep embedding dim
    dropout: float = 0.1
    activation: str = 'silu'

    # ===== Graph mixing strategy =====
    mixer: str = 'graph_transformer'  # 'graph_transformer' | 'mpnn' | 'egt'
    edge_aware: bool = True          # edge features attend in attention
    graph_pooling: str = 'sum'        # 'sum' | 'mean' | 'cls' (virtual node)

    # ===== Flow matching specifics =====
    flow_type: str = 'ctmc'           # 'ctmc' | 'dirichlet'
    timesteps: int = 1000             # training discretization
    sampling_steps: int = 50          # inference steps (5% of 1000)
    noise_schedule: str = 'linear'    # 'linear' | 'cosine' | 'polynomial'
    distortion: float = 0.0           # DeFoG distortion parameter (see paper)
    target_guidance: float = 0.0      # DeFoG target guidance strength

    # ===== Training =====
    batch_size: int = 128
    learning_rate: float = 2e-4
    warmup_steps: int = 5000
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    dtype: str = 'float32'

    # ===== Loss =====
    loss_type: str = 'cross_entropy'  # per-categorical-variable CE
    aux_loss_weight: float = 0.01     # auxiliary denoising loss weight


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
    properties: Tuple[str, ...] = ('qed', 'sa', 'logp', 'docking')  # QED, Synthetic Accessibility, LogP, Docking score

    # ===== Training =====
    predictor_lr: float = 1e-3
    predictor_weight_decay: float = 1e-5
    train_on_clean_only: bool = False    # False = train on partially noised graphs
    noise_levels_for_training: Tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75)
    # ^^ key design choice: train predictor on graphs at various noise levels

    # ===== Guidance hyperparameters (inference) =====
    default_guidance_strength: float = 0.5      # λ in guided logit perturbation
    guidance_strength_per_property: Tuple[float, ...] = (0.5, 0.3, 0.4, 1.0)
    gradient_clip_guided: float = 5.0           # max gradient norm for guidance
    temperature: float = 1.0                     # sampling temperature


@dataclass
class ManifoldProjectionConfig:
    """Manifold projection operator to enforce graph validity constraints."""
    enabled: bool = True

    # ===== Constraints to enforce =====
    enforce_valence: bool = True        # each atom's total bond order ≤ standard valence
    enforce_ring_strain: bool = True    # penalize small rings (3-4 membered) unless aromatic
    enforce_sanity: bool = True         # remove bizarre valences (e.g., C with 5 bonds)
    enforce_charge_neutrality: bool = True  # prefer neutral overall charge

    # ===== Projection algorithm =====
    projection_method: str = 'greedy_logit_correction'  # 'greedy_logit_correction' | 'constrained_opt' | 'rejection_sampling'
    projection_steps: int = 3                       # number of correction iterations
    projection_strength: float = 0.8                # how aggressively to enforce (0-1)

    # ===== Projection schedule =====
    ramp_type: str = 'linear'           # 'linear' | 'exponential' | 'constant'
    ramp_start: float = 0.0             # at t=1 (fully noisy), no projection
    ramp_end: float = 1.0               # at t=0 (fully denoised), full projection


@dataclass
class GuidanceComposerConfig:
    """Composable multi-objective guidance strategy."""
    enabled: bool = True

    # ===== Composition strategy =====
    composition: str = 'weighted_sum'   # 'weighted_sum' | 'product_of_experts' | 'pareto_moo'
    normalize_gradients: bool = True    # L2 normalize each property gradient before combining

    # ===== Pareto multi-objective (if composition = 'pareto_moo') =====
    pareto_max_iter: int = 100
    pareto_lr: float = 0.01

    # ===== Dynamic weight adaptation =====
    adaptive_weights: bool = False      # adjust weights during sampling
    weight_adapt_frequency: int = 10    # re-weight every N steps


@dataclass
class EvalConfig:
    """Evaluation pipeline configuration."""
    # ===== Dataset =====
    dataset: str = 'MOSES'              # 'MOSES' | 'QM9' | 'ZINC250k'
    split: str = 'random'               # 'random' | 'scaffold'
    ood_eval: bool = True               # scaffold-split OOD evaluation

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
    docking_threshold: float = -8.0  # kcal/mol (more negative = better)

    # ===== Sample sizes =====
    num_samples_id: int = 10000       # in-distribution samples
    num_samples_ood: int = 5000       # scaffold-novel samples
    num_samples_unconditional: int = 10000  # for unconditional baselines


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
```

---

## Architecture Overview

The system has **three phases** (training, predictor training, inference) and **four core blocks**:

1. **DeFoG Backbone** — discrete flow matching base generative model
2. **Property Predictors** — lightweight GNNs for guidance signal
3. **Manifold Projection** — graph-validity enforcing operator
4. **Guidance Composer** — multi-objective steering orchestrator

---

## Phase 1: DeFoG Backbone Training (Unconditional)

```
Graph Data (B, N_max, F_node), (B, N_max, N_max, F_edge)
       │
       ▼
┌──────────────────────────────────────────┐
│          Flow Noising Process            │
│  Linear interpolation: x_t = (1-t)*x_0   │
│                     + t*x_1 (prior)      │
│  Prior: uniform over atom/bond types     │
│  t ~ Uniform(0, 1) — one timestep        │
└──────────────┬───────────────────────────┘
               ▼
┌──────────────────────────────────────────┐
│        DeFoG Backbone (GNN)              │
│                                          │
│  Input: x_t (noised graph), t (scalar)   │
│  ┌────────────────────────────────────┐  │
│  │ Timestep Embedding (sinusoidal)    │  │
│  │     + MLP: → d_model              │  │
│  └──────────────┬─────────────────────┘  │
│                 ▼                        │
│  ┌────────────────────────────────────┐  │
│  │ Graph Transformer × n_layers      │  │
│  │ (Pre-norm, RoPE, edge-attention)  │  │
│  │ Each Block:                       │  │
│  │  LN → MHSA (edge-biased) → +      │  │
│  │  LN → FFN (Swish) → +             │  │
│  └──────────────┬─────────────────────┘  │
│                 ▼                        │
│  ┌────────────────────────────────────┐  │
│  │ Output Heads (MLPs)               │  │
│  │  Node head: → num_atom_types +    │  │
│  │              charge_logits        │  │
│  │  Edge head: → num_bond_types      │  │
│  └──────────────┬─────────────────────┘  │
└──────────────────┬────────────────────────┘
                   ▼
       Predicted clean distribution
       p_theta(x_0 | x_t)
                   │
                   ▼
┌──────────────────────────────────────────┐
│       Flow Matching Loss                 │
│  CE(p_theta(x_0|x_t), x_0_true)          │
│  = CE(node_types) + CE(bond_types)       │
│  + optional: CE(charge) + CE(chirality)  │
└──────────────────────────────────────────┘
```

### DeFoG Core Block Pseudocode

```python
def defog_backbone(noised_graph, timestep, config):
    """
    DeFoG backbone: predicts clean graph distribution from noised graph.

    Args:
        noised_graph: dict with 'nodes', 'edges', 'mask' tensors
            nodes: (B, N_max, d_in_node)
            edges: (B, N_max, N_max, d_in_edge)
            mask: (B, N_max) — padding mask
        timestep: (B,) float tensor in [0, 1]
    Returns:
        clean_logits: dict with 'nodes', 'edges' logits
    """
    B, N_max, _ = noised_graph['nodes'].shape

    # 1. Timestep embedding
    t_emb = sinusoidal_embedding(timestep, config.d_timestep)  # (B, d_timestep)
    t_emb = MLP(t_emb, config.d_timestep, config.d_model)       # (B, d_model)

    # 2. Initial node projections
    h_node = Linear(noised_graph['nodes'], config.d_model)      # (B, N_max, d_model)
    # Add timestep embedding to each node
    h_node = h_node + t_emb.unsqueeze(1)

    # 3. Edge features if edge-aware
    if config.edge_aware:
        h_edge = Linear(noised_graph['edges'], config.d_model)  # (B, N_max, N_max, d_model)
    else:
        h_edge = None

    # 4. Graph Transformer blocks
    for layer in range(config.n_layers):
        # Pre-norm
        h_node_res = LayerNorm(h_node)
        if h_edge is not None:
            h_edge_res = LayerNorm(h_edge)

        # Multi-head self-attention with edge bias
        h_node_out = graph_transformer_mhsa(
            h_node_res,
            edge_features=h_edge_res if config.edge_aware else None,
            attn_mask=noised_graph['mask'],
            n_heads=config.n_heads
        )
        h_node = h_node + h_node_out

        # FFN
        h_node_res = LayerNorm(h_node)
        h_node_ff = SwiGLU_FFN(h_node_res, config.d_ff)
        h_node = h_node + h_node_ff

        # Update edge features if edge-aware
        if config.edge_aware:
            h_edge_res = LayerNorm(h_edge)
            h_edge_update = edge_ffn(h_edge_res, config.d_ff)
            h_edge = h_edge + h_edge_update

    # 5. Output heads
    node_logits = Linear(h_node, config.graph.num_node_feats)   # (B, N_max, num_node_feats)
    edge_logits = Linear(h_edge, config.graph.num_edge_feats)   # (B, N_max, N_max, num_edge_feats)

    # Mask out padding
    node_logits = node_logits * noised_graph['mask'].unsqueeze(-1)
    edge_logits = edge_logits * (noised_graph['mask'].unsqueeze(-1)
                                  * noised_graph['mask'].unsqueeze(-2))

    return {'nodes': node_logits, 'edges': edge_logits}


def flow_matching_loss(clean_logits, clean_graph, mask, config):
    """
    Discrete flow matching loss (cross-entropy on categorical variables).

    x_t = (1-t) * x_0 + t * prior  — linear interpolation in probability space
    Model predicts p_theta(x_0 | x_t)
    """
    node_loss = cross_entropy(
        clean_logits['nodes'], clean_graph['nodes'], reduction='none'
    )  # (B, N_max)
    node_loss = (node_loss * mask).sum() / mask.sum()

    edge_loss = cross_entropy(
        clean_logits['edges'], clean_graph['edges'], reduction='none'
    )  # (B, N_max, N_max)
    # Symmetric mask
    edge_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)
    edge_loss = (edge_loss * edge_mask).sum() / edge_mask.sum()

    return node_loss + edge_loss
```

### Inductive Bias Statement

| Component | Bias | Justification |
|---|---|---|
| Pre-norm LayerNorm | Stabilizes training at deeper depths | Standard practice in graph transformers; avoids gradient explosion |
| Edge-biased attention | Messages depend on bond type, not just atom identity | Bond type (single/double/aromatic) is chemically essential |
| SwiGLU FFN | Gated activation improves representational capacity | Consistent with modern LLM and graph transformer practice |
| Sinusoidal timestep embedding + MLP | Smoothly varying conditioning signal | Positional encoding for time; standard in diffusion/flow matching |
| Graph Transformer (not simple MPNN) | Captures long-range interactions in molecular graphs | Molecules have important non-local structure (aromatic rings, long-range conjugation) |
| Sum pooling | Permutation-invariant graph readout | Standard for graph-level tasks; does not lose information like mean can |

---

## Phase 2: Property Predictor Training

```
┌──────────────────────────────────────────┐
│       Multi-Noise-Level Data Loading     │
│                                          │
│  At each training step, randomly select  │
│  a noise level t from {0.0, 0.1, 0.25,  │
│  0.5, 0.75} and noise the input graph.   │
│  This is critical: the predictor must    │
│  work on PARTIALLY NOISED graphs.        │
└──────────────┬───────────────────────────┘
               ▼ (for each selected noise level)
┌──────────────────────────────────────────┐
│      Frozen DeFoG Backbone (no grad)     │
│  p_theta(x_0 | x_t) — predicted clean    │
│  distribution from noised input          │
└──────────────┬───────────────────────────┘
               ▼
┌──────────────────────────────────────────┐
│      Property Predictor Network          │
│                                          │
│  Option A: MLP-on-backbone (shared)      │
│    Uses DeFoG backbone hidden states     │
│    → global pooling → MLP → scalar       │
│                                          │
│  Option B: Separate lightweight GNN      │
│    Independent message-passing network   │
│    on the same noised graph input        │
│    → pooling → MLP → scalar              │
│                                          │
│  Predicts: QED, SA, LogP, docking score  │
│  (one output head per property)          │
└──────────────┬───────────────────────────┘
               ▼
┌──────────────────────────────────────────┐
│  Property Prediction Loss (MSE)          │
│  ||f_phi(x_t, t) - y_true||^2           │
│  Aggregated across all noise levels      │
└──────────────────────────────────────────┘
```

### Property Predictor Pseudocode

```python
def train_property_predictor(defog_backbone, predictor, dataloader, config):
    """
    Train property predictor on partially noised graphs.
    Key design choice: predictor is trained on MULTIPLE noise levels
    so it can provide meaningful gradients at any point in the sampling loop.
    """
    defog_backbone.eval()  # freeze backbone
    predictor.train()

    for batch in dataloader:
        clean_graph = batch['graph']
        properties = batch['properties']  # dict of scalar targets

        # --- Noising at random level ---
        noise_level = np.random.choice(config.noise_levels_for_training)
        t = torch.full((batch_size,), noise_level, device=device)
        noised_graph = flow_noise_process(clean_graph, t, config)

        # --- Forward through frozen backbone ---
        with torch.no_grad():
            hidden_states = defog_backbone.extract_hidden(noised_graph, t)
            # hidden_states: dict with 'node_hidden' (B, N, d_model)
            #                         and optionally 'edge_hidden'

        # --- Predictor ---
        if config.architecture == 'mlp_on_backbone':
            # Global pooling over node hidden states
            graph_rep = global_pooling(
                hidden_states['node_hidden'],
                noised_graph['mask'],
                mode=config.predictor_pooling
            )  # (B, d_model)
            preds = predictor(graph_rep)  # (B, n_properties)

        elif config.architecture == 'separate_gnn':
            # Run separate GNN on the noised graph
            gnn_out = predictor.gnn(noised_graph, t)  # (B, N, d_hidden)
            graph_rep = global_pooling(gnn_out, noised_graph['mask'],
                                        mode=config.predictor_pooling)
            preds = predictor.head(graph_rep)

        # --- Loss ---
        loss = 0.0
        for i, prop in enumerate(config.properties):
            loss += F.mse_loss(preds[:, i], properties[prop])

        loss.backward()
        optimizer.step()


def property_predictor_forward(noised_graph, t, backbone, predictor, config):
    """
    Inference-time forward: get property predictions from noised graph.
    Used in the guidance loop.
    """
    with torch.set_grad_enabled(True):
        # Need gradients for guidance
        hidden_states = backbone.extract_hidden(noised_graph, t)

        if config.architecture == 'mlp_on_backbone':
            graph_rep = global_pooling(
                hidden_states['node_hidden'],
                noised_graph['mask'],
                mode=config.predictor_pooling
            )
            return predictor(graph_rep)  # (B, n_properties)
        else:
            gnn_out = predictor.gnn(noised_graph, t)
            graph_rep = global_pooling(gnn_out, noised_graph['mask'],
                                        mode=config.predictor_pooling)
            return predictor.head(graph_rep)
```

### Inductive Bias Statement

| Component | Bias | Justification |
|---|---|---|
| Train on multiple noise levels | Predictor must generalize across all sampling steps | A predictor trained only on clean graphs produces useless gradients at early (high-noise) steps |
| MLP-on-backbone (frozen) | Shared representations reduce parameter count | Backbone already learned rich molecular features; a lightweight head suffices |
| Separate predictor head per property | Minimal interference between property gradients | Each property has different sensitivity to molecular substructures |
| MSE loss | Standard regression objective for scalar properties | Matches property prediction literature; alternatives like rank loss are unnecessary |

---

## Phase 3: Guided Inference with Manifold Projection

```
Prior Distribution (fully noisy graph)
       │
       ▼
┌──────────────────────────────────────────────────────┐
│             Flow Matching Sampling Loop               │
│                                                       │
│  for step = sampling_steps-1 downto 0:               │
│      t = step / sampling_steps                        │
│                                                       │
│      ┌──────────────────────────────────────┐        │
│      │  1. DeFoG Backbone Forward           │        │
│      │     p_theta(x_0 | x_t)               │        │
│      └──────────────┬───────────────────────┘        │
│                     ▼                                 │
│      ┌──────────────────────────────────────┐        │
│      │  2. Compute Clean Graph Logits       │        │
│      └──────────────┬───────────────────────┘        │
│                     ▼                                 │
│      ┌──────────────────────────────────────┐        │
│      │  3. [GUIDANCE] Property Predictors   │        │
│      │     Forward pass through predictor   │        │
│      │     for each target property         │        │
│      │                                       │        │
│      │     grad_x = ∇_x_t f_i(x_t, t)       │        │
│      │     guided_logits = clean_logits     │        │
│      │         + Σ λ_i · grad_x_i          │        │
│      └──────────────┬───────────────────────┘        │
│                     ▼                                 │
│      ┌──────────────────────────────────────┐        │
│      │  4. [MANIFOLD PROJECTION]            │        │
│      │     Project guided_logits onto       │        │
│      │     valid molecular manifold:        │        │
│      │     - Valency constraints            │        │
│      │     - Ring strain checks             │        │
│      │     - Sanity filters                 │        │
│      │     - Charge neutrality              │        │
│      └──────────────┬───────────────────────┘        │
│                     ▼                                 │
│      ┌──────────────────────────────────────┐        │
│      │  5. Flow Matching Update Step        │        │
│      │     x_{t-Δt} = flow_step(x_t,        │        │
│      │         projected_logits, Δt)        │        │
│      └──────────────┬───────────────────────┘        │
└─────────────────────┴────────────────────────────────┘
                      │
                      ▼
            Generated Graph (x_0)
                      │
                      ▼
            Sanity Check & Post-processing
```

### Guided Sampling Pseudocode

```python
@torch.no_grad()
def guided_sampling(defog_backbone, predictors, composer, projector, config):
    """
    Full guided sampling loop with manifold projection.
    """
    B = config.eval.num_samples_id
    N_max = config.graph.max_atoms

    # 1. Initialize from prior (fully noisy)
    x_t = sample_prior(B, N_max, config.graph)  # uniform over atom/bond types

    # 2. Sampling loop
    dt = 1.0 / config.backbone.sampling_steps

    for step_idx in range(config.backbone.sampling_steps):
        t = 1.0 - step_idx * dt  # t goes from 1 → 0

        # --- Step 1: Backbone forward ---
        clean_logits = defog_backbone(x_t, t, config.backbone)

        # --- Step 2: Base clean distribution ---
        clean_probs = F.softmax(clean_logits['nodes'], dim=-1)  # (B, N, num_types)
        bond_probs  = F.softmax(clean_logits['edges'], dim=-1)  # (B, N, N, num_bond)

        # --- Step 3: Guidance (if enabled and not last step) ---
        if config.predictor.enabled and step_idx < config.backbone.sampling_steps - 1:
            guided_logits = apply_guidance(
                x_t, t, clean_logits,
                predictors, composer, config
            )
            clean_probs = F.softmax(guided_logits['nodes'], dim=-1)
            bond_probs  = F.softmax(guided_logits['edges'], dim=-1)

        # --- Step 4: Manifold Projection ---
        if config.projection.enabled:
            projection_strength = get_projection_strength(
                t, config.projection
            )  # Ramp-up: weak at high noise, strong at low noise
            clean_probs, bond_probs = manifold_projection(
                clean_probs, bond_probs,
                x_t,  # current state for context
                projection_strength,
                config
            )

        # --- Step 5: Flow matching update ---
        # Improved Euler / midpoint update for CTMC flow
        x_t = flow_update_ctmc(x_t, clean_probs, bond_probs, dt, config)

    # 3. Final decoding
    return decode_graph(x_t, config.graph)


def apply_guidance(x_t, t, clean_logits, predictors, composer, config):
    """
    Perturb clean logits toward higher property values.
    """
    guided_logits = {'nodes': clean_logits['nodes'].clone(),
                     'edges': clean_logits['edges'].clone()}
    guided_logits['nodes'].requires_grad_(True)
    guided_logits['edges'].requires_grad_(True)

    # Reconstruct graph representation from logits for predictor
    # (approximate: use argmax or soft samples)
    x_soft = {
        'nodes': F.softmax(guided_logits['nodes'], dim=-1),
        'edges': F.softmax(guided_logits['edges'], dim=-1),
        'mask': x_t['mask']
    }

    # Forward through predictors
    property_gradients = []
    for prop_idx, prop_name in enumerate(config.predictor.properties):
        pred = predictors[prop_name](x_soft, t)

        # Gradient w.r.t. logits
        grad = torch.autograd.grad(
            pred.sum(),
            [guided_logits['nodes'], guided_logits['edges']],
            create_graph=False
        )  # (grad_nodes, grad_edges)

        # Clip gradient norm
        grad_norm = torch.sqrt(
            grad[0].norm()**2 + grad[1].norm()**2
        )
        if grad_norm > config.predictor.gradient_clip_guided:
            scale = config.predictor.gradient_clip_guided / grad_norm
            grad = (g * scale for g in grad)

        property_gradients.append(grad)

    # Compose gradients
    composed_grad_nodes = torch.zeros_like(guided_logits['nodes'])
    composed_grad_edges = torch.zeros_like(guided_logits['edges'])
    strength = config.predictor.default_guidance_strength

    if config.composer.composition == 'weighted_sum':
        for prop_idx, (grad_n, grad_e) in enumerate(property_gradients):
            w = config.predictor.guidance_strength_per_property[prop_idx]
            if config.composer.normalize_gradients:
                # Normalize each gradient individually before weighting
                gn = grad_n / (grad_n.norm(dim=(-1,), keepdim=True) + 1e-8)
                ge = grad_e / (grad_e.norm(dim=(-1, -2,), keepdim=True) + 1e-8)
            else:
                gn, ge = grad_n, grad_e
            composed_grad_nodes = composed_grad_nodes + w * gn
            composed_grad_edges = composed_grad_edges + w * ge

    # Perturb clean logits
    guided_logits['nodes'] = guided_logits['nodes'] + strength * composed_grad_nodes
    guided_logits['edges'] = guided_logits['edges'] + strength * composed_grad_edges

    return guided_logits


def manifold_projection(node_probs, edge_probs, x_t, strength, config):
    """
    Project predicted distribution toward valid molecular manifold.

    The core novelty of this architecture.

    Strategy: greedy logit correction
    - For each atom position, check if the predicted atom type and bonds
      would violate valency constraints
    - If violation detected, reduce probability of offending configurations
      and redistribute to valid alternatives
    - Apply with ramped strength (weaker at high noise, stronger at low noise)
    """
    projected_nodes = node_probs.clone()
    projected_edges = edge_probs.clone()

    if not config.projection.enabled or strength < 1e-6:
        return projected_nodes, projected_edges

    # 1. Enforce valence constraints
    if config.projection.enforce_valence:
        projected_nodes, projected_edges = enforce_valence_constraints(
            projected_nodes, projected_edges,
            x_t, strength, config
        )

    # 2. Enforce ring strain constraints
    if config.projection.enforce_ring_strain:
        projected_edges = enforce_ring_strain(
            projected_edges, projected_nodes,
            x_t, strength, config
        )

    # 3. Enforce sanity checks
    if config.projection.enforce_sanity:
        projected_nodes = enforce_sanity(
            projected_nodes, x_t, strength, config
        )

    # 4. Charge neutrality
    if config.projection.enforce_charge_neutrality:
        projected_nodes = enforce_charge_neutrality(
            projected_nodes, x_t, strength, config
        )

    # Interpolate between projected and original (strength control)
    projected_nodes = (1 - strength) * node_probs + strength * projected_nodes
    projected_edges = (1 - strength) * edge_probs + strength * projected_edges

    # Re-normalize
    projected_nodes = projected_nodes / projected_nodes.sum(dim=-1, keepdim=True)
    projected_edges = projected_edges / projected_edges.sum(dim=-1, keepdim=True)

    return projected_nodes, projected_edges


def enforce_valence_constraints(node_probs, edge_probs, x_t, strength, config):
    """
    Greedy correction of valence violations.

    For each atom, compute expected total bond order from edge_probs.
    If it exceeds the atom's standard valence, suppress over-bonded
    configurations and promote alternatives.
    """
    atom_valence_map = {
        'C': 4, 'N': 3, 'O': 2, 'S': 2, 'F': 1,
        'P': 3, 'Cl': 1, 'Br': 1, 'I': 1, 'B': 3
    }
    bond_order_map = {'NONE': 0, 'SINGLE': 1, 'DOUBLE': 2, 'TRIPLE': 3, 'AROMATIC': 1.5}

    B, N, A = node_probs.shape
    # For each atom position, compute expected bond order
    for b in range(B):
        for i in range(N):
            if x_t['mask'][b, i] == 0:
                continue

            # Most likely atom type
            atom_idx = node_probs[b, i].argmax().item()
            # If we're in the middle of generation, atom type might not be final
            # Instead, consider all plausible atom types

            # Expected total bond order from this atom to all others
            total_bond_order = 0.0
            for j in range(N):
                if i == j or x_t['mask'][b, j] == 0:
                    continue
                for bond_idx, order in enumerate([0, 1, 2, 3, 1.5]):
                    total_bond_order += edge_probs[b, i, j, bond_idx] * order

            # Find the most likely atom type that can support this bond order
            valid_atoms = [
                aidx for aidx, max_val in atom_valence_map.items()
                if total_bond_order * (1 + strength * 0.5) <= max_val  # relaxed bound
            ]  # Note: this is a placeholder — real implementation uses atom indices

            if valid_atoms:
                # Boost valid atom type probabilities
                for aidx in valid_atoms:
                    node_probs[b, i, aidx] *= (1.0 + strength * 0.5)

    return node_probs, edge_probs


def get_projection_strength(t, proj_config):
    """Ramp manifold projection strength based on noise level."""
    if proj_config.ramp_type == 'constant':
        return proj_config.projection_strength
    elif proj_config.ramp_type == 'linear':
        # At t=1 (noisy): no projection; at t=0 (clean): full projection
        ramp = 1.0 - t  # 0 at t=1, 1 at t=0
        return proj_config.projection_strength * ramp
    elif proj_config.ramp_type == 'exponential':
        ramp = 1.0 - t**2
        return proj_config.projection_strength * ramp
```

---

## Full ASCII Architecture Diagram

```
TRAINING FLOW
=============

┌──────────────┐     ┌─────────────────┐     ┌───────────────────┐
│  Clean Graph │────►│ Noising Process │────►│  DeFoG Backbone  │
│  (x_0)       │     │ x_t = (1-t)x_0  │     │  Graph Transformer│
│  (B,N,F_node)│     │      + t·prior   │     │  ↓                │
│  (B,N,N,F_ed)│     └─────────────────┘     │  p_θ(x_0|x_t)     │
└──────────────┘                              └────────┬──────────┘
                                                       │
                                              ┌────────▼──────────┐
                                              │   Flow Loss (CE)  │
                                              │ Node CE + Edge CE │
                                              └───────────────────┘


PROPERTY PREDICTOR TRAINING
===========================

┌──────────────┐     ┌─────────────────┐     ┌───────────────────┐
│  Clean Graph │────►│ Noising (random │────►│  Frozen DeFoG     │
│  + Properties │     │  noise level)   │     │  Backbone (eval)  │
│  (QED, SA...) │     └─────────────────┘     └────────┬──────────┘
│              │                                       │ hidden states
└──────────────┘                                       ▼
                                              ┌───────────────────┐
                                              │ Property Predictor│
                                              │ Pool → MLP → pred │
                                              └────────┬──────────┘
                                                       │
                                              ┌────────▼──────────┐
                                              │  MSE Loss          │
                                              │  ||pred - y_true||²│
                                              └───────────────────┘


GUIDED INFERENCE (KEY NOVEL PIPELINE)
======================================

Prior (t=1): Uniform over atom/bond types
       │
       ▼
┌──────────────────────────────────────────────────────────────────┐
│                    SAMPLING LOOP (T steps)                       │
│                                                                  │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────────────┐     │
│  │   x_t    │──►│  DeFoG       │──►│    Clean Logits      │     │
│  │ (noised) │   │  Backbone    │   │  p_θ(x_0 | x_t)      │     │
│  └──────────┘   └──────┬───────┘   └──────────┬───────────┘     │
│                         │                      │                 │
│                         │          ┌───────────▼───────────┐    │
│                         │          │  GUIDANCE STAGE       │    │
│                         │          │                       │    │
│                         │          │  ┌─────────────────┐  │    │
│                         │          │  │ QED Predictor   │──┼───│──► λ₁·∇f₁
│                         │          │  └─────────────────┘  │    │
│                         │          │  ┌─────────────────┐  │    │
│                         │          │  │ SA Predictor    │──┼───│──► λ₂·∇f₂
│                         │          │  └─────────────────┘  │    │
│                         │          │  ┌─────────────────┐  │    │
│                         │          │  │ LogP Predictor  │──┼───│──► λ₃·∇f₃
│                         │          │  └─────────────────┘  │    │
│                         │          │  ┌─────────────────┐  │    │
│                         │          │  │ Docking Predictor│──┼───│──► λ₄·∇f₄
│                         │          │  └─────────────────┘  │    │
│                         │          │                       │    │
│                         │          │  Composer: Weighted   │    │
│                         │          │  Sum + Normalization  │    │
│                         │          └───────────┬───────────┘    │
│                         │                      │                 │
│                         │          ┌───────────▼───────────┐    │
│                         │          │  MANIFOLD PROJECTION  │    │
│                         │          │                       │    │
│                         │          │   1. Valency Check    │    │
│                         │          │   2. Ring Strain      │    │
│                         │          │   3. Sanity Filter    │    │
│                         │          │   4. Charge Neutral   │    │
│                         │          │                       │    │
│                         │          │   Ramping: weak at    │    │
│                         │          │   high noise, strong  │    │
│                         │          │   at low noise        │    │
│                         │          └───────────┬───────────┘    │
│                         │                      │                 │
│                         │          ┌───────────▼───────────┐    │
│                         └──────────┤  Flow Update Step    │    │
│                                    │  x_{t-Δt} = ...     │    │
│                                    └───────────┬───────────┘    │
│                                                ▼                │
│                                       t -= Δt                  │
│                                    [loop until t=0]            │
└──────────────────────────────────────────────────────────────────┘
                           │
                           ▼
                    ┌───────────────┐
                    │  Clean Graph  │
                    │  (x_0)        │
                    └───────┬───────┘
                            │
                    ┌───────▼───────┐
                    │ Sanity Check  │
                    │ & Decode to   │
                    │ RDKit Mol     │
                    └───────┬───────┘
                            │
                    ┌───────▼───────┐
                    │ Validation    │
                    │ - Validity %  │
                    │ - QED ≥ 0.7   │
                    │ - SA ≤ 4.0    │
                    │ - Diversity   │
                    │ - FCD         │
                    └───────────────┘
```

---

## Research-to-Architecture Traceability Table

| Research Contract Item | Architecture Decision | Evidence Status | Validation Hook |
|---|---|---|---|
| **Gap A:** Off-manifold drift under guidance (DIST, ACE for 3D; unsolved for discrete) | **ManifoldProjection** operator with valency/ring/sanity/charge constraints | `grounded` — DIST and ACE document this failure mode; no discrete-graph solution exists | Ablate `projection.enabled=False`, measure validity drop at same property satisfaction level |
| **Gap C:** No guidance for discrete flow matching (DeFoG authors note as future work) | **PropertyPredictor** + **GuidanceComposer** with weighted-sum gradient perturbation | `grounded` — DeFoG paper explicitly identifies this as open work | Compare against unconditional DeFoG + post-hoc filtering; measure property satisfaction attainment rate |
| **Gap B:** No invariant learning for flow matching under distribution shift (secondary) | Scaffold-split evaluation in **EvalConfig**; we do not implement invariant subgraph extraction (left as future work) | `grounded` — IC-MOL and SCOPE-Bench confirm the gap | `eval.split='scaffold'` vs. `'random'`, compare validity and property satisfaction gap |
| **Claim 2:** Manifold projection preserves conditioning signal | Ramped projection strength (`get_projection_strength`) — weak at high noise, strong near convergence | `hypothesis` — no prior validation | Ablate ramp schedule (constant vs. linear vs. none); measure property satisfaction vs. validity Pareto frontier |
| **Claim 3:** Composable multi-objective guidance yields Pareto-optimal tradeoffs | **GuidanceComposer** with `weighted_sum` and normalized gradients | `hypothesis` — CSGD shows this for score-based models; unverified for flow matching | Vary `guidance_strength_per_property`, measure Pareto frontier of (validity, QED, SA) |
| **Blocking unknown:** Steerability at few steps (5%) | `sampling_steps=50` (5% of 1000); predictor trained on multiple noise levels | `TODO: unverified` — the key empirical question | Sweep `sampling_steps` ∈ {10, 25, 50, 100, 200}; measure property satisfaction at each step count |
| **Baseline req:** Reproduce DeFoG unconditional | `DeFoGConfig` matches original paper architecture; `flow_type='ctmc'`, `loss_type='cross_entropy'` | `grounded` — DeFoG is published SOTA | Validate: validity ≥ 92.8% on MOSES, FCD comparable to published |
| **Eval req:** Property satisfaction (QED≥0.7, SA≤4.0, LogP∈[-0.5,3.0]) | `EvalConfig.property_thresholds` defines attainment rate | `grounded` — standard molecular generation evaluation | Automated eval pipeline in `EvalConfig` computes attainment rates |
| **Eval req:** OOD validity gap | `eval.split='scaffold'` for scaffold-split evaluation | `grounded` — SCOPE-Bench methodology | `eval.ood_eval=True`, compare validity_gap = Validity(ID) - Validity(OOD) |
| **Eval req:** Pareto frontier | `eval.pareto_frontier=True` records property satisfaction vs. validity tradeoff | `grounded` — standard for multi-objective evaluation | Sweep `guidance_strength` from 0 to 2.0, plot Pareto curve |
| **Blocking unknown:** Lightweight predictor on partially noised graphs | Predictor training on `noise_levels_for_training=(0.0, 0.1, 0.25, 0.5, 0.75)` | `TODO: unverified` — critical empirical unknown | Compare: predictor trained on clean-only vs. multi-noise; measure guidance effectiveness at early sampling steps |

---

## Design Decisions with Justification

### 1. Why graph transformer over MPNN for the backbone?

**Decision:** Graph Transformer with edge-biased attention.

**Justification:** Molecular graphs have long-range dependencies (conjugation across a molecule, distant functional groups influencing reactivity) that simple MPNNs (1-WL limited) cannot capture without many layers. Graph Transformers with edge features can attend to all atom pairs in a single layer, capturing both local bonding and global structure.

**Trade-off:** O(N²) attention complexity vs. MPNN's O(N·d). With max_atoms=64, N²=4096, which is negligible. The benefit (improved expressiveness) far outweighs the cost at this scale.

**Status:** `grounded` — DeFoG uses a transformer backbone; DiGress uses MPNN and is 1-WL limited.

### 2. Why pre-norm?

**Decision:** LayerNorm before each sub-layer (Pre-LN).

**Justification:** Pre-LN stabilizes training at depth by ensuring gradients flow through the residual path unimpeded. Standard in modern Transformers and Graph Transformers.

**Status:** `grounded` — well-established empirical finding.

### 3. Why MLP-on-backbone vs. separate GNN for property predictor?

**Decision:** Default to MLP-on-backbone (Option A), with separate GNN (Option B) as ablative alternative.

**Justification:**
- **MLP-on-backbone:** The DeFoG backbone already learns rich molecular representations. Extracting hidden states and adding a lightweight head should suffice. Much cheaper (frozen backbone, small head).
- **Separate GNN:** Needed if the backbone's representations are not aligned with property prediction (e.g., backbone captures generative features that are not property-relevant).

**Trade-off:** MLP-on-backbone is parameter-efficient but assumes backbone representations are property-predictive. Separate GNN is more expensive but may capture guidance-specific features.

**Status:** `hypothesis` — we hypothesize MLP-on-backbone suffices; ablation tests this.

### 4. Why train predictor on multiple noise levels?

**Decision:** Train predictor on graphs noised to {0.0, 0.1, 0.25, 0.5, 0.75} of the total noise.

**Justification:** At inference time, predictors must provide gradients from partially noised graph states. If trained only on clean graphs (t=0), the predictor's gradients at high noise (t near 1) will be uninformative or misleading.

**Status:** `hypothesis` — no prior work validates this for discrete graph guidance; this is a blocking unknown from the research contract.

### 5. Why ramped manifold projection (weak at high noise, strong at low noise)?

**Decision:** `get_projection_strength` ramps projection from 0 at t=1 to full strength at t=0.

**Justification:** At high noise levels, the graph distribution is far from any valid molecule, so aggressive projection would distort the distribution without meaningful guidance. At low noise levels, the graph is nearly determined and projection refinements are well-targeted.

**Status:** `hypothesis` — guided by intuition of the denoising process; no prior validation.

### 6. Why weighted-sum composition over product-of-experts?

**Decision:** `composition='weighted_sum'` as default.

**Justification:** In logit space, weighted sum of gradients is equivalent to product of experts in probability space (under log-linear approximation). Weighted sum is simpler, numerically stable, and allows per-property strength tuning via `guidance_strength_per_property`.

**Status:** `grounded` — CSGD uses equivalent formulation for score-based models.

### 7. Why gradient normalization before composition?

**Decision:** `normalize_gradients=True`.

**Justification:** Different property predictors may have vastly different gradient magnitudes (e.g., docking score gradients can be orders of magnitude larger than QED gradients). Without normalization, one property dominates the composed gradient. Normalization ensures each property contributes meaningfully.

**Status:** `grounded` — standard practice in multi-task learning and gradient surgery.

### 8. Why greedy logit correction for manifold projection?

**Decision:** `projection_method='greedy_logit_correction'`.

**Justification:** Constrained optimization on discrete distributions is NP-hard in general. Greedy correction (detect violation → increase probability of valid alternatives → re-normalize) is fast, differentiable-aware, and empirically effective for molecular generation.

**Trade-off:** Greedy may miss globally optimal corrections but is fast enough for 3 projection steps per sampling iteration (≤20% overhead target).

**Status:** `hypothesis` — effectiveness for discrete flow matching is unverified; a core contribution of this work.

### 9. Why CTMC flow (DeFoG) over Dirichlet flow?

**Decision:** `flow_type='ctmc'` following DeFoG.

**Justification:** CTMC (Continuous-Time Markov Chain) flow matching directly operates on discrete categorical variables, matching the discrete nature of atom/bond types. Dirichlet flow would require relaxation to continuous simplex, adding approximation error.

**Status:** `grounded` — DeFoG establishes CTMC flow matching as SOTA for discrete graph generation.

### 10. Why MOSES as primary dataset?

**Decision:** `eval.dataset='MOSES'` as primary benchmark.

**Justification:** MOSES is the standard molecular generation benchmark with 1.9M drug-like molecules, clear evaluation metrics, and published baselines including DeFoG (92.8% validity). QM9 is smaller (134k) and limited to small molecules (≤9 atoms), less realistic for drug discovery.

**Status:** `grounded` — standard practice.

---

## Domain-Specific Considerations

### GenAI (Flow Matching)

| Consideration | How Addressed |
|---|---|
| **Discrete flow path** | CTMC with linear interpolation between data and prior distributions; no relaxation to continuous space |
| **Sampling efficiency** | Target 50 steps (5% of diffusion). Tradeoff between speed and generation quality characterized in ablations |
| **Prior distribution** | Uniform over atom types and bond types (standard for DeFoG) |
| **Guidance interface** | Gradient-based perturbation of clean logits; composition via weighted sum with adaptive strength |
| **Conditioning modality** | Post-hoc property conditioning (not trained-in); flexible to any property with a trained predictor |

### Graph ML

| Consideration | How Addressed |
|---|---|
| **Expressiveness ceiling** | Graph Transformer (edge-biased) is beyond 1-WL because edge features break the 1-WL isomorphism limitation |
| **Permutation invariance** | Sum pooling (permutation invariant); node ordering is arbitrary. Graph Transformer with RoPE-like edge positional encoding preserves permutation equivariance of atom positions |
| **Edge features** | `edge_aware=True` — bond types attend in attention. Critical: a double bond vs. single bond fundamentally changes molecular properties |
| **Maximum graph size** | `max_atoms=64` covers ~99% of drug-like molecules in MOSES/ZINC. Padding used for variable-size graphs |
| **Sparsity handling** | Graphs are small (≤64 nodes) so full O(N²) attention is acceptable; no sampling or clustering needed |

### Scientific ML

| Consideration | How Addressed |
|---|---|
| **Physics constraints** | Soft constraints via manifold projection (valency, ring strain). Not hard-enforced — the projection biases the distribution but does not guarantee 100% validity |
| **Property prediction** | Multiple lightweight predictors (QED, SA, LogP, docking) trained jointly or separately. Docking requires a separate scoring function call |
| **OOD generalization** | Scaffold-split evaluation following SCOPE-Bench methodology. The manifold projection is expected to help OOD by maintaining validity even when the generator explores unfamiliar regions |
| **Validation** | RDKit-based validity checking (standard in the field); FCD measures distributional similarity to training data |
| **Docking** | Docking score guidance is computationally expensive; the architecture supports pre-computed proxy models or on-the-fly docking during sampling |

### RL-adjacent

| Consideration | How Addressed |
|---|---|
| **Guidance as reward** | The guidance strength λ can be interpreted as a temperature-like parameter controlling the reward-predictor tradeoff. Not a full RL framework but similar in spirit to reward-guided generation |
| **Exploration vs. exploitation** | Higher λ → stronger guidance → less exploration of diverse scaffolds. The Pareto evaluation maps this tradeoff explicitly |
| **Value function analogy** | Property predictors act like value functions estimating property(y | noisy_state). The gradient ∇f is analogous to an advantage-weighted update |

---

## Implementation Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **Numerical instability in gradient guidance** — softmax followed by gradient-through-softmax can produce vanishing/exploding gradients, especially in bf16 | Medium | High — guidance is ineffective | 1. Gradient clipping (`gradient_clip_guided=5.0`) 2. Logit-domain gradient (avoid softmax before grad) 3. Temperature scaling (`temperature=1.0`) |
| **Manifold projection destroys conditioning signal** — aggressive valency constraints may override the guidance perturbation, yielding unconditional-like samples | Medium | High — core claim falsified | 1. Ramped projection (weak at high noise) 2. `projection_steps` as tunable hyperparameter 3. Ablate projection strength to find Pareto-optimal point |
| **DeFoG backbone not steerable at 5% steps** — at very few sampling steps, the residual stochasticity may be too low for guidance to have any effect | High | Critical — blocking unknown | 1. Train predictor on multiple noise levels 2. Sweep `sampling_steps` in ablations 3. Consider more sampling steps at inference cost |
| **Property predictor gradient conflict** — two properties pull in opposite directions (e.g., QED vs. SA), causing guidance to cancel out | Medium | Medium — Pareto front may be poor | 1. Gradient normalization per property 2. Adaptive weight adjustment (`adaptive_weights=True`) 3. Characterize tradeoff via Pareto frontier evaluation |
| **Memory overhead of gradient-through-backbone** — backprop through the full DeFoG backbone for property gradients doubles memory | Medium | Medium — may limit batch size | 1. Use predictor architecture 'separate_gnn' (lighter, no backbone backprop) 2. Gradient checkpointing 3. Gradient accumulation |

---

## Suggested Ablations

Each ablation is a single-field `ModelConfig` change tied to a specific hypothesis. Ordered by "turn this off first":

---

### Ablation 1: Manifold Projection (Core Claim)

| Field | Baseline | Ablated | Hypothesis | Expected Metric Movement | Failure Interpretation | Owning Stage |
|---|---|---|---|---|---|---|
| `projection.enabled` | `True` | `False` | Manifold projection improves validity at equivalent property satisfaction | Validity drops ≥10% at same property attainment; or property satisfaction rises but validity collapses | If validity does not drop significantly: manifold projection is adding complexity without benefit. Reconsider claim. | `ml-research` — novelty claim may be overstated |
| `projection.enforce_valence` | `True` | `False` | Valence constraints are the most impactful projection | Validity drop; especially at low sampling steps | If not: other constraints (ring strain, sanity) matter more | `ml-architect` — incorrect projection design |

### Ablation 2: Guidance Strategy

| Field | Baseline | Ablated | Hypothesis | Expected Metric Movement | Failure Interpretation | Owning Stage |
|---|---|---|---|---|---|---|
| `predictor.enabled` | `True` | `False` | Guidance improves property satisfaction over unconditional sampling | Property attainment drops toward unconditional baseline | If property attainment does NOT drop: guidance framework is broken | `ml-coder` — predictor gradient flow bug |
| `composer.composition` | `'weighted_sum'` | `'product_of_experts'` | Product-of-experts gives better multi-objective control | Pareto front shifts; potentially better tradeoffs | If weighted_sum already dominates: no need for complex composition | `ml-architect` — design decision is robust |

### Ablation 3: Sampling Steps (Blocking Unknown)

| Field | Baseline | Ablated | Hypothesis | Expected Metric Movement | Failure Interpretation | Owning Stage |
|---|---|---|---|---|---|---|
| `backbone.sampling_steps` | `50` | Sweep: {10, 25, 50, 100, 200} | Steerability increases with more steps; 50 is adequate tradeoff | Validity and property attainment improve with more steps; diminishing returns after 100 | If 50-step guidance is no better than unconditional: the few-step regime is not steerable | `ml-research` — the few-step assumption needs revision |

### Ablation 4: Predictor Architecture

| Field | Baseline | Ablated | Hypothesis | Expected Metric Movement | Failure Interpretation | Owning Stage |
|---|---|---|---|---|---|---|
| `predictor.architecture` | `'mlp_on_backbone'` | `'separate_gnn'` | Backbone representations are property-predictive; separate GNN adds marginal benefit | Property attainment comparable; separate GNN is slower | If separate GNN significantly outperforms: backbone features are not property-aligned | `ml-architect` — redesign predictor interface |

### Ablation 5: Predictor Noise-Level Training

| Field | Baseline | Ablated | Hypothesis | Expected Metric Movement | Failure Interpretation | Owning Stage |
|---|---|---|---|---|---|---|
| `predictor.train_on_clean_only` | `False` | `True` | Multi-noise training is necessary for guidance at early sampling steps | Guidance effectiveness decays at fewer sampling steps (10-25) when predictor only sees clean graphs | If performance is similar: the backbone's representations are smooth enough across noise levels | `ml-architect` — simplify predictor training |

### Ablation 6: Gradient Normalization

| Field | Baseline | Ablated | Hypothesis | Expected Metric Movement | Failure Interpretation | Owning Stage |
|---|---|---|---|---|---|---|
| `composer.normalize_gradients` | `True` | `False` | Gradient normalization prevents one property from dominating | Single-property guidance is asymmetric (some properties dominate); normalization improves Pareto front | If no difference: gradient magnitudes are already well-balanced | `ml-architect` — design is robust |

### Ablation 7: Projection Ramp Schedule

| Field | Baseline | Ablated | Hypothesis | Expected Metric Movement | Failure Interpretation | Owning Stage |
|---|---|---|---|---|---|---|
| `projection.ramp_type` | `'linear'` | `'constant'` or `'exponential'` | Ramping is necessary to avoid destroying guidance signal at high noise | Constant projection degrades property satisfaction at comparable validity | If constant improves validity without harming property satisfaction: ramping is unnecessary | `ml-architect` — simplify manifold projection |

---

## Baseline and Evaluation Requirements

Carried forward from the research contract to the validator stage:

### Baselines to Implement
1. **Unconditional DeFoG** — reproduce published MOSES results (validity ≥ 92.8%)
2. **Classifier-free guidance** — adapted from DiGress's approach to the DeFoG backbone
3. **Post-hoc filtering** — generate unconditionally, filter by property threshold
4. **OOD evaluation** — scaffold-split version of MOSES following SCOPE-Bench

### Evaluation Metrics
| Metric | Target | Measurement |
|---|---|---|
| Validity rate (%) | ≥95% under guidance | RDKit valency/sanity check |
| QED attainment (%) | ≥0.7 threshold | RDKit QED |
| SA attainment (%) | ≤4.0 threshold | RDKit Synthetic Accessibility |
| LogP attainment (%) | ∈[-0.5, 3.0] | RDKit LogP |
| FCD | Comparable to unconditional | Fréchet ChemNet Distance |
| Diversity | ≥0.85 | Internal Tanimoto dissimilarity |
| OOD validity gap | <10% | Validity(ID) - Validity(scaffold-OOD) |
| Sampling efficiency | ≤0.5s per molecule | Wall-clock time |
| Pareto frontier | Dominates baselines | Property satisfaction vs. validity |

### Falsification Criteria (from research contract)
1. Manifold projection fails to improve validity over classifier-free guidance at same property satisfaction → **projection claim falsified**
2. Projection destroys conditioning signal (property satisfaction no better than unconditional) → **projection-claim interdependence falsified**
3. Composable guidance produces negative interference (worse than single-objective) → **composition claim falsified**

---

## Output Checklist

- [x] Domain identified (GenAI + Graph ML + Scientific ML)
- [x] Upstream research lifecycle contract read and preserved
- [x] ModelConfig dataclass with all hyperparameters
- [x] Pseudocode for all novel blocks (guidance, projection, composition)
- [x] ASCII architecture diagram for all three phases
- [x] Inductive bias justification (one sentence per decision)
- [x] Research-to-architecture traceability table
- [x] Claims labeled as `grounded`, `hypothesis`, or `TODO: unverified`
- [x] Domain-specific considerations addressed (GenAI, Graph ML, Scientific ML, RL-adjacent)
- [x] Implementation risk flags (5 identified)
- [x] Baseline and evaluation requirements carried forward to validator
- [x] Suggested ablations (each = single ModelConfig field change tied to a hypothesis)
