# Changelog

## [0.1.0] — 2026-05-26

### Added
- Initial implementation of MolFM-Guide — manifold-preserving guidance for discrete graph flow matching.
- **DeFoG backbone** (`backbone.py`): Graph Transformer with edge-biased attention, sinusoidal timestep embedding, SwiGLU FFN, and pre-norm structure. Predicts clean distribution p_theta(x_0 | x_t) from noised molecular graphs.
- **CTMC discrete flow matching** (`flow_matching.py`): Linear interpolation noising process, cross-entropy flow matching loss, and probability-flow ODE sampling update with simplex preservation.
- **Property predictors** (`predictor.py`): MLP-on-backbone (default) and separate GNN architectures for QED, SA, and LogP prediction. Multi-noise-level training support.
- **Guidance composer** (`guidance.py`): Weighted-sum composition with per-gradient L2 normalization, product-of-experts alternative, and Pareto MOO placeholder.
- **Manifold projection** (`guidance.py`): Greedy logit correction enforcing valency constraints (10-atom valence map), ring-strain penalties (triangle detection), sanity filters (common-atom boosting), and charge neutrality (placeholder). Ramped projection schedule (linear/exponential/constant).
- **Guided sampler** (`sampler.py`): Unconditional, guided, and guided+projected sampling modes. Gradient-based guidance computation through backbone or separate GNN.
- **Full model orchestrator** (`model.py`): Three-phase training (backbone, predictor, inference) with optimizer configuration, gradient checkpointing support, and bf16 compatibility.
- **Evaluation metrics** (`eval.py`): RDKit-based validity checking, QED/SA/LogP computation with attainment rates, internal diversity (Tanimoto dissimilarity), and formatted reporting.
- **Configuration dataclasses** (`config.py`): FullModelConfig with nested GraphConfig, DeFoGConfig, PropertyPredictorConfig, ManifoldProjectionConfig, GuidanceComposerConfig, and EvalConfig — all with documented defaults and property helpers.
- **Common layers** (`layers.py`): SinusoidalTimestepEmbedding, EdgeBiasedMultiheadAttention, SwiGLUFFN, GraphTransformerBlock, global_pooling.

### Testing
- Unit test suite (30+ tests):
  - `TestShapes` — output shapes for standard/edge-case inputs (variable batch, variable noise, all-padding)
  - `TestGradients` — all params receive gradients, no NaN grads, gradient composition works
  - `TestGenAIProperties` — flow matching correctness (noising, denoising, update direction, probability simplex)
  - `TestGraphMLProperties` — permutation invariance/equivariance, property predictor invariance
  - `TestSciMLProperties` — resolution matching, manifold projection validity and ramp schedule
  - `TestNumerics` — bf16 forward, extreme inputs, all-masked attention, zero edge features
  - `TestGenAIBenchmarks` — prior sampling statistics, guidance normalization and perturbation
  - `TestGraphMLBenchmarks` — expressiveness proxy (path vs star), projection consistency
  - `TestSciMLBenchmarks` — noising-then-denoising consistency, sampling loop no NaN, batch consistency
- Smoke test suite (20 tests): config creation, backbone forward, loss computation, gradient flow, both predictor architectures, manifold projection, unconditional and guided sampling, flow noising, flow update, guidance composer, edge-biased attention, timestep embedding, prior sampling, gradient checkpointing, bf16 compatibility, full-model training steps.

### Benchmark infrastructure
- Ablation runner (`run_ablations.py`): 9 named ablations with hypotheses, expected outcomes, and architect references. Supports `--dry-run`, `--fast`, and per-ablation execution.
- Profiling script (`profile_model.py`): Three modes (forward, train, guided_sampling) with configurable batch size, iterations, and memory tracking.
- Research evaluation artifacts: `scorecard.json`, `claim_grounding.md`, `experiment_coverage.md`, `rubric.md`.

### Domain-specific benchmarks
- GenAI: Prior sampling uniformity, guidance perturbation and normalization, categorical sample validity
- Graph ML: Expressiveness proxy (non-isomorphic graph discrimination), permutation invariance, manifold projection consistency
- Scientific ML: Noising-denoising consistency, manifold projection ramp schedule, all-mode sampling no-NaN

### Documentation
- README with highlights, quick start, repository layout, and citation.
- ARCHITECTURE with motivation, at-a-glance diagram, equations, reference implementations, shape evolution table, design decisions, domain-specific considerations, and known limitations.
- TRAINING with environment setup, hyperparameter tables, training recipe for all three phases, troubleshooting guide.
- BENCHMARKS with synthetic task results, ablation study, profiling expectations, research-quality evaluation, baseline status.
- API reference covering every public class and function across all modules.
- Docstrings on every public class and method with shape contracts, dtype restrictions, and residual behavior.
