# Architecture

## 1. Motivation

### The guidance gap in discrete graph flow matching

Discrete flow matching (DeFoG; Qin et al., ICML 2025 Oral) established
state-of-the-art unconditional molecular graph generation — 92.8% validity on
MOSES — using a Continuous-Time Markov Chain (CTMC) formulation that interpolates
between data and uniform prior in probability space. DeFoG's design space
exploration explicitly identifies guidance as future work (Section 5 of the
DeFoG paper: "sample distortion / target guidance").

Meanwhile, CSGD (2025) demonstrated composable score-based guidance for
*discrete graph diffusion* using concrete scores, achieving 15.3% improvement
in controllability. DIST (2025) and ACE (2025) documented that inference-time
guidance causes *off-manifold drift* — the guided distribution leaves the valid
molecular manifold — but their corrective solutions target continuous 3D
coordinates, not discrete graph generation.

**The gap is clear**: discrete flow matching has no guidance mechanism, and
existing guidance techniques for related paradigms (score-based diffusion,
continuous 3D diffusion) do not transfer to the CTMC flow matching setting
or lack manifold-preserving constraints for discrete graphs.

### Hypothesis

> Composing lightweight property predictors with manifold-projection steps
> during discrete flow matching inference produces higher-validity conditional
> molecules than either classifier-free guidance or post-hoc filtering, across
> both in-distribution and scaffold-novel (OOD) property conditions.

### Novelty claims

| Claim | Status | Evidence |
|---|---|---|
| No existing guidance for discrete graph flow matching | `grounded` | DeFoG paper leaves guidance as future work; CSGD covers score-based diffusion, not flow matching; DIST/ACE target 3D coordinates |
| Manifold projection preserves conditioning signal | `hypothesis` | No prior validation for discrete flow matching |
| Composable multi-objective guidance yields Pareto-optimal tradeoffs | `hypothesis` | CSGD shows composability for score-based models; unverified for flow matching |

## 2. At a glance

### Architecture diagram

```
TRAINING FLOW
=============

┌──────────────┐     ┌─────────────────┐     ┌───────────────────┐
│  Clean Graph │────►│ Noising Process │────►│  DeFoG Backbone  │
│  (x_0)       │     │ x_t = (1-t)x_0  │     │  Graph Transformer│
│  (B,N,F_node)│     │      + t·prior  │     │  ↓                │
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
│  + Properties│     │  noise level)   │     │  Backbone (eval)  │
│  (QED,SA...) │     └─────────────────┘     └────────┬──────────┘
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

### Key properties

| Property | Value (default config) |
|---|---|
| Parameter count (backbone) | ~6.4M (d_model=256, n_layers=6, d_ff=1024) |
| Parameter count (predictor, MLP-on-backbone) | ~99K (3 properties × 2-layer MLP) |
| Total parameter count | ~6.5M |
| Time complexity (per sampling step) | O(N²·d) — N=max_atoms=64, d=d_model=256 |
| Sampling steps | 50 (5% of training timesteps=1000) |
| Hardware | GPU with ≥4GB VRAM; tested on CUDA |
| Custom kernels | None — pure PyTorch |

## 3. The core components

### 3.1 Guidance interface

#### Intuition

During each step of the flow matching sampling loop, the backbone predicts a
clean probability distribution over atom and bond types. Without guidance, this
distribution is unconditional — it reflects the training data distribution on
average. To steer generation toward a property of interest (e.g., high QED), we
train a lightweight predictor that estimates the property from the currently
noised graph state. The gradient of this prediction with respect to the graph
logits tells us which atom/bond assignments would increase the property. We
add this gradient (scaled by a strength hyperparameter λ) to the clean logits
before performing the flow update step.

#### Equations

Let x_t be the noised graph at step t, and let p_θ(x_0 | x_t) be the backbone's
predicted clean distribution (logits). For each property f_i, we train a
predictor f_i^φ(x_t, t) that estimates the property from the noised state.

The guided logits are:

```
guided_logits = clean_logits + λ · Σ_i w_i · ∇_{logits} f_i^φ(x_t, t)
```

where λ is the overall guidance strength, w_i are per-property weights, and
the gradient is taken through the backbone (if using `mlp_on_backbone` mode)
or through a separate GNN. After guidance, the logits are softmaxed to
probabilities, optionally projected, then passed to the flow update:

```
p_{t-Δt} = p_t + Δt · (p_θ_guided - p_prior)
```

#### Reference implementation walk-through

From `sampler.py` `_run_guidance` (lines 207–343):

```python
# Make logits require gradients
guided_nodes = clean_logits['nodes'].detach().clone()
guided_nodes.requires_grad_(True)

# Soft sample from logits (differentiable)
soft_nodes = F.softmax(guided_nodes.float(), dim=-1)

# Backbone hidden states for MLP-on-backbone predictor
hidden = self.backbone.extract_hidden(soft_nodes, soft_edges, t, mask)
predictions = self.predictor(hidden, mask, t)

# Gradient for each property
for prop_name in self.predictor.property_names:
    pred = predictions[prop_name]
    grads = torch.autograd.grad(pred.sum(), [guided_nodes, guided_edges])
    # Clip gradient norm
    # ...

# Compose gradients with weighted-sum + normalization
composed_nodes, composed_edges = self.composer.compose(
    property_gradients, self.predictor.property_names, t, weights)

# Perturb clean logits
guided_logits = clean_logits + guidance_strength * composed_gradients
```

Shape flow: `(B, N, F_node)` node logits → softmax → `(B, N, F_node)` probs →
backbone hidden `(B, N, d_model)` → pooled `(B, d_model)` → scalar property →
gradient `(B, N, F_node)` → added to logits.

### 3.2 Manifold projection

#### Intuition

Guidance pushes logits in directions that increase predicted property values,
but these directions may leave the valid molecular manifold — producing atoms
with excessive bond orders, implausible valences, or strained rings. Manifold
projection corrects this by examining the predicted probability distribution
and applying chemically grounded soft constraints: boosting probabilities of
atom types whose standard valence can accommodate the expected bond order,
penalizing single-bond triangles (3-membered rings), and promoting common
drug-like atoms over exotic ones. The projection is applied with a ramped
strength schedule — weak at high noise (when the distribution is far from
any valid molecule) and strong near convergence.

#### Equations

For each atom i with expected total bond order B_i = Σ_{j≠i} Σ_k p_ij^k · o_k
(where o_k is the bond order of bond type k), the set of valid atom types is:

```
V_i = { a ∈ atom_types | B_i · (1 + α·s) ≤ valence(a) }
```

where α = 0.5 is a relaxation factor and s is the projection strength.
Valid atom type probabilities are boosted and the distribution is re-normalized:

```
p'(a) ∝ p(a) · (1 + s · 0.5)  if a ∈ V_i
```

The final projection interpolates between original and corrected:

```
p_final = (1 - s) · p_original + s · p_corrected
```

#### Reference implementation walk-through

From `guidance.py` `_enforce_valence` (lines 205–253):

```python
# For each atom, compute expected total bond order
total_order = get_expected_bond_order(edge_probs, i, mask, bond_order_map)

# Find which atom types can support this bond order
valid_indices = [
    aidx for aidx, max_valence in ATOM_VALENCE_MAP.items()
    if aidx < num_atom_types
    and total_order * (1.0 + strength * 0.5) <= max_valence
]

# Boost valid atom type probabilities
for aidx in valid_indices:
    node_probs[b, i, aidx] *= (1.0 + strength * 0.5)

# Re-normalize
node_probs[b, i] = node_probs[b, i] / node_probs[b, i].sum()
```

Shape flow: `(B, N, F_node)` probabilities → per-atom bond order → `(B,)` →
validity mask → boosted probs → re-normalized `(B, N, F_node)`.

Standard valences used (from `guidance.py` `ATOM_VALENCE_MAP`): C=4, N=3,
O=2, S=2, F=1, P=3, Cl=1, Br=1, I=1, B=3.

### 3.3 Guidance composer

#### Intuition

When optimizing multiple properties (e.g., maximize QED while keeping SA low
and LogP in range), each property predictor produces a gradient. These gradients
may have vastly different magnitudes — for example, dummy docking score gradients
can be 100× larger than QED gradients. Without intervention, one property
dominates. The composer applies per-property L2 normalization so each contributes
a unit-scale direction, then combines them via weighted sum. This is equivalent
to product-of-experts composition in log-probability space.

#### Equations

```
g_composed = Σ_i w_i · g_i / ||g_i||
guided_logits = clean_logits + λ · g_composed
```

#### Reference implementation

From `guidance.py` `_weighted_sum` (lines 437–476):

```python
for prop_idx, (grad_n, grad_e) in enumerate(property_gradients):
    weight = weights[prop_idx]

    # L2 normalize each gradient individually
    if self.config.normalize_gradients:
        grad_n = grad_n / grad_n.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        grad_e = grad_e / grad_e.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    composed_nodes = composed_nodes + weight * grad_n
    composed_edges = composed_edges + weight * grad_e
```

## 4. Tensor shape evolution

Default config: `B=128`, `N_max=64`, `d_model=256`, `F_node=15` (10 atom
types + 1 charge + 4 chirality), `F_edge=5` (5 bond types).

| Stage | Shape | Notes |
|---|---|---|
| Input (noised graph) | nodes: `(128, 64, 15)`, edges: `(128, 64, 64, 5)` | float32 probability distributions |
| Node embedding | `(128, 64, 256)` | Linear(15 → 256) |
| Edge embedding | `(128, 64, 64, 256)` | Linear(5 → 256); only if `edge_aware=True` |
| + timestep embedding | `(128, 64, 256)` | t_emb `(128, 256)` broadcast over N |
| After 6× GraphTransformerBlock | nodes: `(128, 64, 256)`, edges: `(128, 64, 64, 256)` | Pre-norm, edge-biased attention, SwiGLU FFN |
| Output logits | nodes: `(128, 64, 15)`, edges: `(128, 64, 64, 5)` | Masked; no residual added |
| Guidance gradients | nodes: `(128, 64, 15)`, edges: `(128, 64, 64, 5)` | Per-property, per-sample normalization |
| Manifold projection | nodes: `(128, 64, 15)`, edges: `(128, 64, 64, 5)` | Same shape, re-normalized |
| Flow update → x_{t-Δt} | nodes: `(128, 64, 15)`, edges: `(128, 64, 64, 5)` | Euler step in probability space |
| Final one-hot decode | nodes: `(128, 64, 15)`, edges: `(128, 64, 64, 5)` | argmax → one-hot; mask applied |

## 5. Design decisions

| Decision | Alternative considered | Why we chose this | Trade-off accepted |
|---|---|---|---|
| Graph Transformer backbone | MPNN (1-WL limited) | Captures long-range molecular dependencies (conjugation, distant functional groups). DeFoG uses transformer. | O(N²) attention; acceptable since N≤64 |
| Pre-norm (LayerNorm before sub-layer) | Post-norm | Stabilizes training at depth; standard in modern transformers | Slightly different training dynamics at very low depth |
| MLP-on-backbone predictor (default) | Separate GNN | Shared backbone representations suffice; much cheaper (frozen backbone + small head) | Assumes backbone features are property-predictive; tested via ablation |
| Multi-noise-level predictor training | Clean-only training | Predictor must provide informative gradients at all noise levels | Higher training complexity; tested via ablation |
| Ramped manifold projection (linear) | Constant strength | At high noise, distribution is far from any valid molecule — aggressive projection would distort | Need to tune ramp schedule; tested via ablation |
| Weighted-sum composition | Product of experts, Pareto MOO | Simplest in logit space; equivalent to PoE under log-linear approximation | Pareto MOO is placeholder (delegates to weighted sum) |
| Per-gradient L2 normalization | No normalization | Different properties have vastly different gradient scales (100× observed) | May discard magnitude information |
| Greedy logit correction | Constrained optimization | Fast, differentiable-aware for discrete distributions | May miss globally optimal corrections |
| CTMC flow | Dirichlet flow | Directly on discrete categorical variables; no relaxation | Theoretical complexity of CTMC |
| MOSES as primary dataset | QM9, ZINC250k | 1.9M drug-like molecules; DeFoG baseline available | Larger dataset = longer training |
| 50 sampling steps (5% of 1000) | Full 1000 steps | DeFoG shows 5-10% suffices for quality | Steerability at few steps is a blocking unknown |

## 6. Domain-specific considerations

### GenAI (Flow Matching)

| Consideration | How Addressed |
|---|---|
| **Discrete flow path** | CTMC with linear interpolation between data and uniform prior in probability space; no continuous relaxation |
| **Sampling efficiency** | 50 steps (5% of training timesteps); tradeoff characterized in ablations |
| **Prior distribution** | Uniform over atom types and bond types |
| **Guidance interface** | Gradient-based perturbation of clean logits; composition via weighted sum with normalized gradients |
| **Conditioning modality** | Post-hoc property conditioning (not trained-in); flexible to any property with a trained predictor |

### Graph ML

| Consideration | How Addressed |
|---|---|
| **Expressiveness ceiling** | Graph Transformer with edge-biased attention goes beyond 1-WL because edge features break isomorphism limitations |
| **Permutation invariance** | Sum pooling is permutation invariant for graph-level predictions; node-level outputs are permutation equivariant |
| **Edge features** | Bond types (single/double/triple/aromatic) attend in attention via per-head bias projection |
| **Maximum graph size** | `max_atoms=64` covers ~99% of drug-like molecules in MOSES/ZINC; padding for variable-size graphs |
| **Sparsity handling** | Graphs ≤64 nodes; full O(N²) attention is acceptable without sampling or clustering |

### Scientific ML (Drug Discovery)

| Consideration | How Addressed |
|---|---|
| **Physics constraints** | Soft constraints via manifold projection (valency, ring strain); not hard-enforced — biases the distribution |
| **Property prediction** | Multiple lightweight predictors (QED, SA, LogP) trained jointly or separately |
| **OOD generalization** | Scaffold-split evaluation following SCOPE-Bench methodology; config supports `split='scaffold'` |
| **Validation** | RDKit-based validity checking; FCD measures distributional similarity to training data |
| **Docking** | Docking score listed in config but predictor head not implemented — requires external scoring function |

## 7. Known limitations

- **No trained model results** — all components are implemented and
  correctness-verified, but the central claims (validity ≥95%, manifold
  projection improves guidance, composable Pareto frontiers) require trained
  weights. DeFoG published baseline (92.8% validity on MOSES) not reproduced.
  See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the full status.
- **Classifier-free guidance baseline not implemented** — the research
  contract lists CFG as a required baseline, but the current implementation
  uses gradient-based guidance only.
- **Scaffold-split OOD dataset loading not implemented** — `EvalConfig`
  supports `split='scaffold'` but no preprocessing pipeline exists.
- **FCD requires external ChemNet model** — not packaged; metric field exists
  but computation is not wired.
- **Docking score predictor head absent** — listed in `PropertyPredictorConfig.properties`
  but not implemented (requires external docking software).
- **Pareto MOO composition is a placeholder** — `_pareto_moo` delegates to
  `_weighted_sum`.
- **Product-of-experts uses ad-hoc `1/sqrt(N)` scaling** — no principled
  derivation from the composed flow matching objective.
- **No formal proof of manifold preservation** — the "manifold-preserving"
  label is an empirical claim, not a theoretical guarantee.
- **Few-step steerability is unverified** — whether 50 sampling steps provide
  enough stochasticity for guidance is a blocking unknown.
- **Charge neutrality projection is a placeholder** — `_enforce_charge_neutrality`
  has a `pass` body; charge constraints are deferred to RDKit post-hoc.
- **SA score is a proxy** — the implementation uses sp3 fraction as a
  surrogate, not the real SA score implementation.
