# API Reference

## config.py — Configuration dataclasses

### `class GraphConfig`
Defines the molecular graph vocabulary (atom types, bond types).

**Fields:**
- `atom_types: Tuple[str, ...]` — default `('C','N','O','S','F','P','Cl','Br','I','B')`; 10 standard atom types
- `bond_types: Tuple[str, ...]` — default `('NONE','SINGLE','DOUBLE','TRIPLE','AROMATIC')`; 5 bond types
- `max_atoms: int` — default 64; maximum number of nodes in a generated graph
- `charge_feat: bool` — default True; include formal charge as a node feature
- `chirality_feat: bool` — default True; include chiral tag as a node feature
- `use_valence: bool` — default True; expose valence constraints for manifold projection

**Properties:**
- `num_atom_types -> int` — length of atom_types tuple
- `num_bond_types -> int` — length of bond_types tuple
- `num_node_feats -> int` — atom types + 1(charge) + 4(chirality) = 15
- `num_edge_feats -> int` — length of bond_types = 5
- `prior_node_probs -> float` — 1/num_node_feats (uniform prior)
- `prior_edge_probs -> float` — 1/num_edge_feats (uniform prior)

### `class DeFoGConfig`
DeFoG (Discrete Flow Matching for Graph Generation) backbone config.

**Fields:**
- `graph: GraphConfig` — nested graph configuration (default factory)
- `d_model: int` — default 256; hidden dimension
- `n_layers: int` — default 6; number of GraphTransformer blocks
- `n_heads: int` — default 8; attention heads (d_model must be divisible)
- `d_ff: int` — default 1024; feed-forward hidden dimension
- `d_timestep: int` — default 128; timestep embedding dimension
- `dropout: float` — default 0.1
- `activation: str` — default 'silu'
- `mixer: str` — default 'graph_transformer'; 'graph_transformer' | 'mpnn' | 'egt'
- `edge_aware: bool` — default True; edge features attend in attention
- `graph_pooling: str` — default 'sum'; 'sum' | 'mean' | 'cls'
- `flow_type: str` — default 'ctmc'; 'ctmc' | 'dirichlet'
- `timesteps: int` — default 1000; training discretization
- `sampling_steps: int` — default 50; inference steps (5% of 1000)
- `noise_schedule: str` — default 'linear'; 'linear' | 'cosine' | 'polynomial'
- `distortion: float` — default 0.0; DeFoG distortion parameter
- `target_guidance: float` — default 0.0; DeFoG target guidance strength
- `batch_size: int` — default 128
- `learning_rate: float` — default 2e-4
- `warmup_steps: int` — default 5000
- `weight_decay: float` — default 1e-5
- `gradient_clip: float` — default 1.0
- `dtype: str` — default 'float32'
- `loss_type: str` — default 'cross_entropy'
- `aux_loss_weight: float` — default 0.01; auxiliary denoising loss weight

### `class PropertyPredictorConfig`
Lightweight GNN property predictor for guidance.

**Fields:**
- `enabled: bool` — default True
- `architecture: str` — default 'mlp_on_backbone'; 'mlp_on_backbone' | 'separate_gnn' | 'gradient_free'
- `d_hidden: int` — default 128; hidden dimension for separate GNN
- `n_layers: int` — default 3; layers for separate GNN
- `predictor_pooling: str` — default 'mean'
- `properties: Tuple[str, ...]` — default ('qed', 'sa', 'logp')
- `predictor_lr: float` — default 1e-3
- `predictor_weight_decay: float` — default 1e-5
- `train_on_clean_only: bool` — default False
- `noise_levels_for_training: Tuple[float, ...]` — default (0.0, 0.1, 0.25, 0.5, 0.75)
- `default_guidance_strength: float` — default 0.5
- `guidance_strength_per_property: Tuple[float, ...]` — default (0.5, 0.3, 0.4); one weight per property
- `gradient_clip_guided: float` — default 5.0
- `temperature: float` — default 1.0

**Method:**
- `num_properties() -> int` — number of tracked properties

### `class ManifoldProjectionConfig`
Manifold projection operator to enforce graph validity constraints.

**Fields:**
- `enabled: bool` — default True
- `enforce_valence: bool` — default True
- `enforce_ring_strain: bool` — default True
- `enforce_sanity: bool` — default True
- `enforce_charge_neutrality: bool` — default True
- `projection_method: str` — default 'greedy_logit_correction'; 'greedy_logit_correction' | 'constrained_opt' | 'rejection_sampling'
- `projection_steps: int` — default 3
- `projection_strength: float` — default 0.8
- `ramp_type: str` — default 'linear'; 'linear' | 'exponential' | 'constant'
- `ramp_start: float` — default 0.0
- `ramp_end: float` — default 1.0

### `class GuidanceComposerConfig`
Composable multi-objective guidance strategy.

**Fields:**
- `enabled: bool` — default True
- `composition: str` — default 'weighted_sum'; 'weighted_sum' | 'product_of_experts' | 'pareto_moo'
- `normalize_gradients: bool` — default True
- `pareto_max_iter: int` — default 100
- `pareto_lr: float` — default 0.01
- `adaptive_weights: bool` — default False
- `weight_adapt_frequency: int` — default 10

### `class EvalConfig`
Evaluation pipeline configuration.

**Fields:**
- `dataset: str` — default 'MOSES'; 'MOSES' | 'QM9' | 'ZINC250k'
- `split: str` — default 'random'; 'random' | 'scaffold'
- `ood_eval: bool` — default True
- `validity, property_satisfaction, fcd, diversity, sampling_efficiency, pareto_frontier: bool` — all default True
- `qed_threshold: float` — default 0.7
- `sa_threshold: float` — default 4.0
- `logp_lower, logp_upper: float` — default -0.5, 3.0
- `docking_threshold: float` — default -8.0
- `num_samples_id: int` — default 10000
- `num_samples_ood: int` — default 5000
- `num_samples_unconditional: int` — default 10000

### `class FullModelConfig`
Top-level configuration for manifold-preserving guided flow matching.

**Fields:**
- `graph: GraphConfig` — default factory
- `backbone: DeFoGConfig` — default factory
- `predictor: PropertyPredictorConfig` — default factory
- `projection: ManifoldProjectionConfig` — default factory
- `composer: GuidanceComposerConfig` — default factory
- `eval: EvalConfig` — default factory
- `seed: int` — default 42
- `device: str` — default 'cuda'
- `output_dir: str` — default './outputs'
- `wandb_project: str` — default 'mol-flow-guidance'
- `log_every: int` — default 100
- `save_every: int` — default 1000

---

## layers.py — Common neural network layers

### `class SinusoidalTimestepEmbedding(nn.Module)`
Sinusoidal timestep embedding with MLP projection to d_model.

**Constructor:** `SinusoidalTimestepEmbedding(d_timestep: int, d_model: int)`

**Methods:**
- `forward(t: torch.Tensor) -> torch.Tensor` — `t: (B,)` timesteps in [0,1]; returns `(B, d_model)`

### `class EdgeBiasedMultiheadAttention(nn.Module)`
Multi-head self-attention with edge feature bias for molecular graphs.
Score(i,j) = Q_i·K_j / sqrt(d_head) + bias_ij where bias_ij is projected from edge features.

**Constructor:** `EdgeBiasedMultiheadAttention(d_model: int, n_heads: int, dropout: float = 0.1)`

**Methods:**
- `forward(x: Tensor, edge_features: Optional[Tensor], mask: Optional[Tensor]) -> Tensor` — `x: (B,N,d_model)`, `edge_features: (B,N,N,d_model)`, `mask: (B,N)`; returns `(B,N,d_model)`

### `class SwiGLUFFN(nn.Module)`
Feed-forward network with SwiGLU activation: SwiGLU(x) = SiLU(x·W_gate) ⊙ (x·W_up); then W_down.

**Constructor:** `SwiGLUFFN(d_model: int, d_ff: int, dropout: float = 0.1)`

**Methods:**
- `forward(x: Tensor) -> Tensor` — `x: (..., d_model)`; returns `(..., d_model)`

### `class GraphTransformerBlock(nn.Module)`
Single Graph Transformer block with Pre-LN structure: x = x + MHSA(LN(x), edge), x = x + FFN(LN(x)); edge = edge + FFN(LN(edge)).

**Constructor:** `GraphTransformerBlock(d_model, n_heads, d_ff, dropout=0.1, edge_aware=True)`

**Methods:**
- `forward(x, edge_features=None, mask=None) -> Tuple[Tensor, Optional[Tensor]]` — returns `((B,N,d_model), (B,N,N,d_model) or None)`

### `def global_pooling(x: Tensor, mask: Tensor, mode: str = 'sum') -> Tensor`
Permutation-invariant global pooling over nodes.
`x: (B,N,D)`, `mask: (B,N)`; returns `(B,D)`.

---

## backbone.py — DeFoG denoiser backbone

### `class BaseOperator(ABC, nn.Module)`
Abstract base for the core novel operator in the architecture.

**Methods:**
- `forward(*args, **kwargs) -> Tensor` — abstract; shapes depend on the operator

### `class DeFoGDenoiser(BaseOperator)`
DeFoG-style discrete flow matching denoiser backbone. Graph transformer with edge-biased attention predicting clean distribution p_θ(x_0 | x_t).

**Constructor:** `DeFoGDenoiser(config: DeFoGConfig)`

**Methods:**
- `extract_hidden(node_feats, edge_feats, t, mask) -> Dict[str, Tensor]` — run backbone up to (not including) output heads. Returns `{'node_hidden': (B,N,d_model), 'edge_hidden': (B,N,N,d_model)}`. Used by property predictor in 'mlp_on_backbone' mode.
  - `node_feats: (B, N_max, num_node_feats)`
  - `edge_feats: (B, N_max, N_max, num_edge_feats) or None`
  - `t: (B,)` — timesteps in [0, 1]
  - `mask: (B, N_max)` — True for real nodes
- `forward(node_feats, t, mask, edge_feats=None, use_checkpoint=False) -> Dict[str, Tensor]` — full forward. Returns `{'nodes': (B,N,F_node) logits, 'edges': (B,N,N,F_edge) logits}`.
  - Masking: padding positions receive zero logits.
  - `use_checkpoint: bool` — enables `torch.utils.checkpoint.checkpoint` for memory saving.

### `def count_params(model: nn.Module) -> None`
Print total and trainable parameter counts.

---

## flow_matching.py — CTMC discrete flow matching

### `def sample_prior(B: int, N_max: int, config: GraphConfig, device) -> Dict[str, Tensor]`
Sample from the uniform prior over atom and bond types.
Returns `{'nodes': (B,N,F_node) uniform, 'edges': (B,N,N,F_edge) uniform, 'mask': (B,N) all True}`.

### `class DiscreteFlowNoisingProcess`
CTMC noising process: p(x_t) = (1-t) · p(x_0) + t · p(prior).

**Constructor:** `DiscreteFlowNoisingProcess(config: DeFoGConfig)`

**Methods:**
- `noise_graph(clean_graph, t) -> Dict[str, Tensor]` — apply forward noising. `clean_graph` has 'nodes' one-hot `(B,N,F_node)`, 'edges' one-hot `(B,N,N,F_edge)`, 'mask' `(B,N)`. `t: (B,)`. Returns dict with noised probability tensors.
- `sample_noise_level(B, device) -> Tensor` — sample t ~ Uniform(0, 1). Returns `(B,)`.

### `def flow_matching_loss(clean_logits, clean_graph, mask, config) -> Tuple[Tensor, Dict[str, Tensor]]`
Discrete flow matching cross-entropy loss. Loss = CE(node_types) + CE(bond_types) + aux_loss_weight * CE(charge+chirality).
Returns `(total_loss, components_dict)`. Components: 'node_loss', 'edge_loss', 'aux_loss'.

### `def flow_update_probability(x_t, clean_logits, t, dt, config) -> Dict[str, Tensor]`
One-step probability-flow ODE update: p_{t-Δt} = p_t + Δt · (p_θ - prior).
Returns dict with updated 'nodes' and 'edges' probability tensors. Both clamped and re-normalized.

### `def sample_categorical(probs, mask) -> Dict[str, Tensor]`
Convert probability distributions to one-hot categorical samples (argmax).

Shape invariants:
- `B ≥ 1`, `N ≤ config.graph.max_atoms`
- dtype in {float32, bfloat16}
- All probability tensors must sum to 1 on the last dimension over non-padded positions

---

## predictor.py — Property predictors

### `class BasePropertyPredictor(ABC, nn.Module)`
Abstract base for a property predictor used to guide generation.

**Methods:**
- `forward(graph_rep, t) -> Tensor` — `graph_rep: (B, D)`, `t: (B,)`; returns `(B,)` scalar prediction

### `class MLPOnBackbonePredictor(BasePropertyPredictor)`
Lightweight 2-layer MLP head on frozen backbone hidden states. LN → Linear(d_model, d_hidden) → SiLU → Dropout → Linear(d_hidden, 1).

**Constructor:** `MLPOnBackbonePredictor(d_model: int, d_hidden: int, dropout: float = 0.1)`

**Methods:**
- `forward(graph_rep, t) -> (B,)` — graph_rep: (B, d_model) (pooled backbone hidden states); t unused (included for API compat)

### `class SeparateGNNPredictor(BasePropertyPredictor)`
Independent lightweight 3-layer GNN for property prediction.

**Constructor:** `SeparateGNNPredictor(graph_config, d_hidden, n_layers=3, pooling='mean', dropout=0.1)`

**Methods:**
- `forward(graph_rep, t) -> (B,)` — graph_rep: (B, d_hidden) (pre-pooled); returns (B,)
- `run_gnn(node_feats, edge_feats, mask, t) -> (B, d_hidden)` — run GNN on raw graph data and return pooled representation

### `class MultiPropertyPredictor(nn.Module)`
Manager for multiple property predictors (one per target property).

**Constructor:** `MultiPropertyPredictor(config: PropertyPredictorConfig, graph_config: GraphConfig, d_model: int)`

**Methods:**
- `forward(hidden_states, mask, t) -> Dict[str, Tensor]` — predict all properties from backbone hidden states. Returns dict mapping property names to `(B,)` tensors.
  - For 'mlp_on_backbone': expects `hidden_states['node_hidden']: (B,N,d_model)`
  - For 'separate_gnn': expects `hidden_states['graph_rep']: (B,d_hidden)`
- `run_gnn_on_graph(node_feats, edge_feats, mask, t) -> Dict[str, Tensor]` — run GNN on raw features (separate_gnn mode only). Returns `{'graph_rep': (B,d_hidden), 'node_hidden': (B,N,d_hidden)}`
- `predict_from_graph_rep(graph_rep, t) -> Dict[str, Tensor]` — predict from pre-computed graph representation. `graph_rep: (B, D)`, returns dict of `(B,)` predictions.

---

## guidance.py — Guidance composer and manifold projection

### `class ManifoldProjection`
Project probability distributions toward the valid molecular manifold using greedy logit correction.

**Constructor:** `ManifoldProjection(config: ManifoldProjectionConfig, graph_config: GraphConfig)`

**Methods:**
- `get_projection_strength(t: float) -> float` — compute ramped projection strength for noise level t.
  - 'constant': always `projection_strength`
  - 'linear': `projection_strength * (1 - t)` — 0 at t=1, full at t=0
  - 'exponential': `projection_strength * (1 - t²)` — slow start, fast end
- `__call__(node_probs, edge_probs, mask, t) -> Tuple[Tensor, Tensor]` — apply manifold projection. Returns `(projected_node_probs, projected_edge_probs)`.
  - `node_probs: (B,N,F_node)` probabilities
  - `edge_probs: (B,N,N,F_edge)` probabilities
  - `mask: (B,N)` padding mask
  - `t: float` noise level for ramping
  - Constraints applied: valence, ring strain, sanity, charge neutrality (in order)
  - Final: `(1-strength) * orig + strength * projected`, then re-normalized

**Internal methods:**
- `_enforce_valence(node_probs, edge_probs, mask, strength)` — for each atom, compute expected bond order, boost valid atom type probabilities
- `_enforce_ring_strain(edge_probs, node_probs, mask, strength)` — penalize triangles of high single-bond probability (3-membered rings)
- `_enforce_sanity(node_probs, mask, strength)` — boost common drug-like atoms (C, N, O, S, F) over exotic ones
- `_enforce_charge_neutrality(node_probs, mask, strength)` — placeholder (deferred to RDKit post-hoc)

### `class GuidanceComposer`
Compose gradients from multiple property predictors into a single update.

**Constructor:** `GuidanceComposer(config: GuidanceComposerConfig)`

**Methods:**
- `compose(property_gradients, property_names, t, weights=None) -> Tuple[Tensor, Tensor]` — compose per-property gradients.
  - `property_gradients: list of (grad_nodes, grad_edges) tuples`
    - `grad_nodes: (B,N,F_node)`, `grad_edges: (B,N,N,F_edge)`
  - Returns `(composed_grad_nodes, composed_grad_edges)` — same shapes as inputs

**Internal methods:**
- `_weighted_sum(...)` — weighted sum with optional L2 per-gradient normalization
- `_product_of_experts(...)` — weighted_sum then scale by `1/sqrt(num_properties)`
- `_pareto_moo(...)` — placeholder; delegates to `_weighted_sum`

### `def apply_guidance_to_logits(clean_logits, node_grad, edge_grad, guidance_strength, mask) -> Dict[str, Tensor]`
Apply composed guidance gradients to perturb clean logits.
guided_logits = clean_logits + guidance_strength * composed_gradient.
Returns dict with 'nodes' and 'edges' guided logits.

---

## sampler.py — Guided sampling loop

### `class GuidedSampler(nn.Module)`
Orchestrates the full guided sampling process.

**Constructor:** `GuidedSampler(backbone, predictor, composer, projection, config: FullModelConfig)`

**Methods:**
- `sample_unconditional(B, device) -> Dict[str, Tensor]` — no guidance, no projection. Returns one-hot 'nodes', 'edges', 'mask'.
- `sample_guided(B, device, use_guidance=True, use_projection=True, guidance_strength=None) -> Dict[str, Tensor]` — guided sampling with optional projection.
- `forward(B, device, use_guidance=False, use_projection=False) -> Dict[str, Tensor]` — nn.Module forward alias for sampling.

**Internal:**
- `_sample(B, device, use_guidance, use_projection, guidance_strength)` — the core sampling loop:
  1. Prior sample (uniform, t=1)
  2. For each step (t → t-Δt):
     a. Backbone forward → clean logits
     b. [Guidance] Property gradients → compose → perturb logits
     c. [Projection] Project toward valid manifold
     d. Flow update (Euler step in probability space)
  3. Final one-hot decode
- `_run_guidance(x_t, clean_logits, t, B, device, guidance_strength)` — compute property gradients and perturb logits. Requires gradient tracking through backbone (mlp_on_backbone) or separate GNN.

---

## model.py — Full model

### `class FullModel(nn.Module)`
End-to-end model for manifold-preserving guided discrete flow matching.

**Constructor:** `FullModel(config: FullModelConfig)`

**Phases:**
1. `train_backbone()` — set backbone train, predictor eval
2. `train_predictor()` — set backbone eval (frozen), predictor train

**Methods:**
- `configure_backbone_optimizer() -> Optimizer` — AdamW with config LR and weight decay
- `configure_predictor_optimizer() -> Optimizer` — AdamW with predictor LR
- `backbone_step(clean_graph) -> Tuple[Tensor, Dict]` — single backbone training step. Samples t, noises graph, forward, loss, returns (loss, components).
  - `clean_graph: dict` with 'nodes' one-hot (B,N,F_node), 'edges' one-hot (B,N,N,F_edge), 'mask' (B,N)
- `predictor_step(clean_graph, properties) -> Tensor` — single predictor training step. Random noise level, frozen backbone, predictor forward, MSE loss.
  - `properties: dict` mapping property names to (B,) scalar targets
- `sample(B, device, mode='guided', **kwargs) -> Dict[str, Tensor]` — generate molecular graphs.
  - `mode`: 'unconditional' | 'guided' | 'guided_projected'
- `count_params() -> None` — print parameter counts for all components

**Shape invariants (backbone_step):**
- Input nodes: (B, N_max, F_node), one-hot float
- Input edges: (B, N_max, N_max, F_edge), one-hot float
- Input mask: (B, N_max), bool — True for real nodes
- Output loss: scalar

---

## eval.py — Evaluation metrics

### `class MetricsResult`
Result of a full evaluation run. Fields: `validity_rate`, `avg_qed`, `avg_sa`, `avg_logp`, `qed_attainment`, `sa_attainment`, `logp_attainment`, `fcd_score`, `diversity`, `sampling_time_per_mol`.

### `class MetricsCollector`
Collect and compute evaluation metrics for generated molecules.

**Constructor:** `MetricsCollector(config: EvalConfig, graph_config: GraphConfig)`

**Methods:**
- `evaluate_batch(batch_output, sampling_time=None) -> MetricsResult` — run full evaluation. Decodes to RDKit mols, computes validity, properties, attainment rates, sampling efficiency.
- `compute_diversity(mols) -> float` — internal Tanimoto dissimilarity via ECFP4 fingerprints. Requires RDKit. Returns float in [0, 1].
- `print_report(result, label) -> None` — formatted evaluation report.

### Utility functions

- `decode_onehot_to_mol(node_onehot, edge_onehot, mask, graph_config) -> List[Optional[Chem.Mol]]` — convert one-hot graph tensors to RDKit Mol objects
- `decode_batch_to_mols(batch_output, graph_config) -> List[Optional[Chem.Mol]]` — decode a batch of generated graphs
- `compute_qed(mol) -> Optional[float]` — QED via RDKit
- `compute_sa(mol) -> Optional[float]` — SA score (proxy using sp3 fraction; not the real SA score)
- `compute_logp(mol) -> Optional[float]` — LogP via RDKit
- `compute_all_properties(mol) -> Dict[str, Optional[float]]` — all three properties
- `check_validity(mol) -> bool` — RDKit-based validity check
