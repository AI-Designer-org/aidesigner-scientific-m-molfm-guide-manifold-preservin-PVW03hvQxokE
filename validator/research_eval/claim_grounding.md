# Claim Grounding — Every Research Claim Mapped to Files, Commands, or `TODO: unverified`

This document maps every architectural, performance, and novelty claim from the research contract and architecture document to concrete artifacts (source files, test functions, benchmark commands, ablation results) or marks them as `TODO: unverified`.

---

## Novelty Claims (from Research Synthesis)

### Claim 1: No Existing Guidance for Discrete Graph Flow Matching

**Claim:** No existing guidance method for discrete graph flow matching addresses off-manifold drift through explicit graph-validity projection during inference.

**Status:** `grounded`

**Evidence:**
- `research_synthesis.md` §3 Gap A: Cites DeFoG (ICML 2025), CSGD (2025), DIST (2025), ACE (2025) as supporting evidence
- `architecture.md` Traceability Table Row 1: Maps to ManifoldProjection operator
- `guidance.py::ManifoldProjection`: Implementation of the projection operator
- `guidance.py::ManifoldProjection.__call__`: Orchestrates valence, ring strain, sanity, and charge constraints
- `guidance.py::enforce_valence_constraints`: Greedy logit correction implementation

**TODO: unverified aspects:**
- No concurrent work search since the research synthesis was written (real-time literature check needed)
- The claim is a negative claim ("no existing method") — harder to definitively prove

---

### Claim 2: Manifold Projection Preserves Conditioning Signal

**Claim:** Manifold projection through graph-validity constraints can be integrated into discrete flow matching sampling loops without destroying the conditioning signal from property predictors.

**Status:** `hypothesis`

**Evidence (implementation):**
- `guidance.py::ManifoldProjection.get_projection_strength`: Ramped schedule (weak at high noise, strong at low noise)
- `guidance.py::ManifoldProjection.__call__`: Interpolates projected and original distributions by `(1-strength) * orig + strength * proj`
- `sampler.py::GuidedSampler._sample`: Integrates projection after guidance, before flow update
- `sampler.py::GuidedSampler._run_guidance`: Computes property gradients independently of projection

**Validation command:**
```bash
# Ablation: compare guided-only vs guided+projected
python validator/run_ablations.py --ablation no_projection --fast
# Expected: validity drops >=10% at equivalent property satisfaction
```

**TODO: unverified — this is the central empirical question of the thesis.**
- No trained models exist to test whether projected guidance maintains property satisfaction
- The `no_projection` ablation is defined but not executed
- `test_model.py::TestSciMLBenchmarks::test_different_guidance_strengths` verifies that different strengths produce different samples, but does not measure property satisfaction

---

### Claim 3: Composable Multi-Objective Guidance for Discrete Flow Matching

**Claim:** Composable multi-objective guidance for discrete flow matching yields Pareto-optimal tradeoffs between conflicting molecular properties.

**Status:** `hypothesis`

**Evidence (implementation):**
- `guidance.py::GuidanceComposer`: Implements weighted_sum, product_of_experts, and pareto_moo composition strategies
- `guidance.py::GuidanceComposer._weighted_sum`: L2 normalization per gradient before composition
- `guidance.py::apply_guidance_to_logits`: Perturbs clean logits by composed gradient × guidance_strength
- `config.py::GuidanceComposerConfig`: Per-property strength tuning via `guidance_strength_per_property`
- `test_model.py::TestGenAIBenchmarks::test_guidance_composer_normalization`: Verifies normalization prevents scale domination
- `test_model.py::TestGradients::test_guidance_composer_gradient_composition`: Verifies differentiability through composer

**Validation command:**
```bash
# Test composition strategies
python validator/run_ablations.py --ablation product_of_experts --fast
# Sweep guidance strengths
python -c "
from validator.run_ablations import *
# Sweep guidance_strength from 0.0 to 2.0, measure Pareto frontier
"
```

**TODO: unverified aspects:**
- No trained models to measure actual Pareto front
- `product_of_experts` uses ad-hoc 1/sqrt(N) scaling rather than principled derivation
- `pareto_moo` strategy is a placeholder (delegates to weighted_sum)

---

## Architecture Design Claims (from architecture.md)

### Design Decision 1: Graph Transformer over MPNN

**Claim:** Graph Transformer with edge-biased attention captures long-range dependencies that MPNNs (1-WL limited) cannot.

**Status:** `grounded`

**Evidence:**
- `layers.py::EdgeBiasedMultiheadAttention`: Edge bias projection `W_e: d_model → n_heads`
- `layers.py::GraphTransformerBlock`: Edge features processed with separate FFN
- `backbone.py::DeFoGDenoiser.__init__`: Uses 6 GraphTransformerBlock layers
- `test_model.py::TestGraphMLBenchmarks::test_expressiveness_proxy`: Path vs. star graph differentiation

---

### Design Decision 2: Pre-Norm

**Claim:** Pre-LN stabilizes training at depth by ensuring gradients flow unimpeded through the residual path.

**Status:** `grounded`

**Evidence:**
- `layers.py::GraphTransformerBlock.forward`: LayerNorm applied before attention (`self.norm1(x)`) and before FFN (`self.norm2(x)`)
- `test_model.py::TestGradients::test_backbone_all_params_receive_gradients`: All 6-layer backbone parameters receive gradients

---

### Design Decision 3: MLP-on-Backbone Predictor

**Claim:** MLP-on-backbone suffices for property prediction; separate GNN adds marginal benefit.

**Status:** `hypothesis`

**Evidence (implementation):**
- `predictor.py::MLPOnBackbonePredictor`: 2-layer MLP (LN → Linear → SiLU → Dropout → Linear)
- `predictor.py::MultiPropertyPredictor`: Supports both architectures
- `test_model.py::TestShapes::test_property_predictor_output_shape`: Both produce correct shapes

**Validation command:**
```bash
python validator/run_ablations.py --ablation separate_gnn --fast
# Expected: property attainment comparable; separate GNN is slower
```

---

### Design Decision 4: Multi-Noise-Level Training

**Claim:** Training predictor on graphs noised to {0.0, 0.1, 0.25, 0.5, 0.75} is necessary for guidance at early sampling steps.

**Status:** `hypothesis` — blocking unknown from research contract

**Evidence (implementation):**
- `config.py::PropertyPredictorConfig.noise_levels_for_training`: 5 levels defined
- `config.py::PropertyPredictorConfig.train_on_clean_only`: Toggle for ablation
- `model.py::FullModel.predictor_step`: Random noise level selected per training step
- `ablation_runner.py::ABLATIONS['clean_only_training']`: Ablation changes to clean-only training

**Validation command:**
```bash
python validator/run_ablations.py --ablation clean_only_training --fast
# Expected: guidance effectiveness decays at few sampling steps (10-25)
```

---

### Design Decision 5: Ramped Manifold Projection

**Claim:** Ramping projection (weak at high noise, strong at low noise) is necessary to avoid destroying guidance signal.

**Status:** `hypothesis`

**Evidence (implementation):**
- `guidance.py::ManifoldProjection.get_projection_strength`: Implements 'constant', 'linear', 'exponential' ramps
- `guidance.py::ManifoldProjection.__call__`: Uses ramp_factor to control interpolation
- `test_model.py::TestSciMLProperties::test_manifold_projection_ramp_schedule`: Empirically verifies low_noise > high_noise perturbation
- `test_model.py::TestSciMLProperties::test_manifold_projection_produces_valid_probabilities`: Verifies projection always produces valid probability simplex

**Validation command:**
```bash
python validator/run_ablations.py --ablation constant_ramp --fast
# Expected: constant projection degrades property satisfaction at comparable validity
```

---

### Design Decision 6: Weighted-Sum Composition

**Claim:** Weighted sum of gradients with per-property normalization achieves composable multi-objective guidance.

**Status:** `grounded` (by CSGD for score-based models); `hypothesis` (for flow matching)

**Evidence (implementation):**
- `guidance.py::GuidanceComposer._weighted_sum`: Implementation with optional L2 normalization
- `guidance.py::apply_guidance_to_logits`: Applies composed gradient as `logits + λ * grad`
- `config.py::GuidanceComposerConfig.composition`: Defaults to 'weighted_sum'
- `test_model.py::TestGenAIBenchmarks::test_guidance_composer_normalization`: Verifies normalization

**Validation command:**
```bash
python validator/run_ablations.py --ablation product_of_experts --fast
python validator/run_ablations.py --ablation no_grad_norm --fast
```

---

### Design Decision 7: Gradient Normalization

**Claim:** L2 normalization per gradient prevents one property from dominating the composed update.

**Status:** `grounded` (standard multi-task learning practice)

**Evidence:**
- `guidance.py::GuidanceComposer._weighted_sum`: L2 norm per (batch, node) position
- `test_model.py::TestGenAIBenchmarks::test_guidance_composer_normalization`: Without normalization, a 100× larger gradient produces 57× larger composed gradient
- `test_model.py::TestGradients::test_guidance_composer_gradient_composition`: Differentiability through normalization

---

### Design Decision 8: Greedy Logit Correction

**Claim:** Greedy correction (detect violation → increase alternatives → re-normalize) is fast and effective for molecular validity constraints.

**Status:** `hypothesis`

**Evidence (implementation):**
- `guidance.py::ManifoldProjection._enforce_valence`: Computes expected bond order, boosts valid atom types
- `guidance.py::ManifoldProjection._enforce_ring_strain`: Triangle detection → penalty on single bonds
- `guidance.py::ManifoldProjection._enforce_sanity`: Common atom boosting (C, N, O, S, F)
- `guidance.py::ManifoldProjection._enforce_charge_neutrality`: Placeholder (not fully implemented)

---

### Design Decision 9: CTMC Flow

**Claim:** CTMC (Continuous-Time Markov Chain) flow matching directly operates on discrete categorical variables without relaxation.

**Status:** `grounded` (DeFoG established SOTA)

**Evidence:**
- `flow_matching.py::flow_update_probability`: Probability-flow ODE in probability space
- `flow_matching.py::DiscreteFlowNoisingProcess`: Linear interpolation between one-hot and uniform prior
- `flow_matching.py::flow_matching_loss`: Cross-entropy on categorical variables
- `test_model.py::TestGenAIProperties::test_forward_process_interpolation`: Exact linear interpolation verified

---

## Performance Claims

### Claim: Manifold-projected guidance achieves ≥95% validity

**Status:** `TODO: unverified`
**Evidence needed:** Trained DeFoG backbone + trained property predictors + guided sampling evaluation
**Grounding command:** `python -c "from eval import *; m=MetricsCollector(...); res=m.evaluate_batch(full_model.sample(B, device, mode='guided_projected')); print(res.validity_rate)"`

### Claim: Manifold projection adds ≤20% overhead to sampling time

**Status:** `TODO: unverified`
**Evidence needed:** Profiling with and without projection enabled
**Grounding command:** `python validator/profile_model.py --mode guided_sampling`

### Claim: Composable guidance yields Pareto-front improvements

**Status:** `TODO: unverified`
**Evidence needed:** Sweep guidance_strength from 0.0 to 2.0 with multiple properties, plot Pareto curve
**Grounding command:** `python validator/run_ablations.py --ablation no_projection,product_of_experts,no_grad_norm`

---

## Falsification Conditions

### Falsification 1: Manifold projection fails to improve validity over CFG

**Condition:** If `no_projection` ablation shows no validity difference from baseline
**Test:** `python validator/run_ablations.py --ablation no_projection`
**Owning stage:** `ml-research` — novelty claim may be overstated

### Falsification 2: Projection destroys conditioning signal

**Condition:** If property satisfaction with projection is no better than unconditional
**Test:** Compare `guided_projected` vs `unconditional` property attainment
**Owning stage:** `ml-architect` — incorrect projection design

### Falsification 3: Composable guidance causes negative interference

**Condition:** If multi-objective guidance is worse than single-objective on each individual property
**Test:** Compare multi-property vs single-property guidance attainment rates
**Owning stage:** `ml-architect` — composition strategy redesign needed

---

## Summary Table

| Claim | Grounding Status | Verification File | Train Required? |
|---|---|---|---|
| No existing discrete graph FM guidance | grounded | `research_synthesis.md §3` | No |
| Manifold projection preserves signal | hypothesis | `run_ablations.py::no_projection` | **Yes** |
| Composable multi-objective Pareto frontiers | hypothesis | `run_ablations.py::product_of_experts` | **Yes** |
| Graph Transformer > MPNN | grounded | `test_model.py::TestGraphMLBenchmarks::test_expressiveness_proxy` | No |
| Pre-LN stabilizes training | grounded | `layers.py::GraphTransformerBlock`, `test_model.py::TestGradients` | No |
| MLP-on-backbone suffices | hypothesis | `run_ablations.py::separate_gnn` | **Yes** |
| Multi-noise training needed | hypothesis | `run_ablations.py::clean_only_training` | **Yes** |
| Ramped projection necessary | hypothesis | `run_ablations.py::constant_ramp` | **Yes** |
| Weighted-sum composition works | grounded (CSGD) | `guidance.py`, `test_model.py::TestGenAIBenchmarks` | No |
| Gradient normalization needed | grounded (practice) | `test_model.py::TestGenAIBenchmarks::test_guidance_composer_normalization` | No |
| Greedy logit correction effective | hypothesis | `guidance.py::_enforce_valence` | **Yes** |
| CTMC flow > Dirichlet flow | grounded (DeFoG) | `flow_matching.py::flow_update_probability` | No |
| ≥95% validity with projection | TODO: unverified | `eval.py::MetricsCollector` | **Yes** |
| ≤20% sampling overhead | TODO: unverified | `profile_model.py` | **Yes** |
| Pareto frontier dominance | TODO: unverified | `run_ablations.py` (requires execution) | **Yes** |
