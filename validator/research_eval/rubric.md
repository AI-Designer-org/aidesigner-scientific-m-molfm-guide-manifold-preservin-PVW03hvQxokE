# Research Quality Rubric — Manifold-Preserving Guidance for Discrete Graph Flow Matching

## Domain Overview

This project sits at the intersection of **Generative AI (Flow Matching)**, **Graph ML (Graph Neural Networks)**, and **Scientific ML (Drug Discovery)**. The core method is a novel inference-time guidance framework for discrete graph flow matching (DeFoG-based) that uses:

1. **Property predictors** trained on partially noised graphs to provide differentiable guidance signals
2. **Manifold projection** to enforce graph-validity constraints during sampling
3. **Composable multi-objective guidance** for simultaneous optimization of QED, SA, and LogP

---

## Scoring Rubric (0-5)

| Score | Meaning | Applied to This Project |
|---|---|---|
| 0 | Not addressed | Missing entirely |
| 1 | Mentioned but unsupported | Acknowledged but no implementation |
| 2 | Partially supported with major gaps | Implemented but key validation missing |
| 3 | Plausible and minimally supported | Implementation + shape/gradient tests + ablation design |
| 4 | Strong, with clear evidence and reproducible checks | Tests + ablations + at least one trained-result baseline |
| 5 | Publication-ready for this scaffold's scope | Trained models, all baselines, Pareto frontier, OOD evaluation |

---

## Domain-Specific Research Questions

### GenAI (Flow Matching)

1. **Scheduler correctness**: Does the noising process correctly implement linear interpolation between data and prior at all t ∈ [0, 1]? ✅ Verified in `test_11_flow_noising_process` and `TestGenAIProperties::test_forward_process_variance`.

2. **Denoiser target**: Does the backbone predict the clean distribution p_θ(x_0 | x_t)? ✅ Verified in `TestSciMLBenchmarks::test_noising_then_denoising_consistency`.

3. **Sample diversity**: Are generated samples diverse (not mode-collapsed)? ⚠️ Proxy metrics available (atom_entropy) but full diversity metric (Tanimoto dissimilarity) requires RDKit.

4. **Guidance interface**: Does the gradient-based guidance correctly perturb logits toward higher property values? ✅ Verified in `TestGenAIBenchmarks::test_guidance_perturbs_logits`. ⚠️ Property improvement (not just perturbation) requires trained models.

5. **Few-step sampling quality**: Are 50 steps sufficient for steerable generation? ❌ Not yet tested. The `sampling_steps` sweep ablation is defined but not executed.

### Graph ML

1. **Permutation invariance/equivariance**: Are node-level outputs permutation equivariant? ✅ Verified in `TestGraphMLProperties::test_permutation_invariance_backbone`. Are graph-level predictions permutation invariant? ✅ Verified in `TestGraphMLProperties::test_property_predictor_permutation_invariance`.

2. **Expressiveness ceiling**: Can the graph transformer distinguish non-isomorphic graphs? ✅ Verified in `TestGraphMLBenchmarks::test_expressiveness_proxy` (path vs. star graphs produce different outputs).

3. **Oversmoothing**: Does deep stacking collapse node features? ❌ Not directly tested. The backbone only has 6 layers on graphs ≤64 nodes, so oversmoothing is unlikely but unmeasured.

4. **Edge feature integration**: Does edge-biased attention incorporate bond type information? ✅ Verified implicitly through expressiveness tests and edge-aware shape checks.

### Scientific ML (Drug Discovery)

1. **Validity rate**: What fraction of generated molecules are chemically valid? ❌ Not measured. Requires RDKit and trained weights. The evaluation infrastructure (`eval.py::MetricsCollector`) supports it.

2. **Property satisfaction**: Do generated molecules meet QED ≥ 0.7, SA ≤ 4.0, LogP ∈ [-0.5, 3.0]? ❌ Not measured. Infrastructure in place but needs trained models.

3. **OOD robustness**: Does scaffold-split evaluation reveal degradation? ❌ Not implemented. Config supports `split='scaffold'` but dataset preprocessing is absent.

4. **FCD / Diversity**: Are generated molecules distributionally similar to training data? ❌ Not measured. FCD requires external ChemNet model; diversity requires RDKit.

### Baselines

1. **Unconditional DeFoG**: Is the backbone implementation correct? ✅ Shape/gradient tests pass. ❌ Published result (92.8% validity) not reproduced — requires training.

2. **Classifier-free guidance**: ❌ Not implemented. The research contract lists this as a required baseline.

3. **Post-hoc filtering**: ⚠️ Evaluation infrastructure supports computing property thresholds, but integrated filtering pipeline not implemented.

---

## Coverage Summary

### Implemented ✅
- Full DeFoG backbone (graph transformer, CTMC flow matching, noising, loss, sampling)
- Multi-property predictor (MLP-on-backbone and separate GNN modes, multi-noise training)
- Gradient-based guidance with composition (weighted sum, product of experts)
- Manifold projection (valence, ring strain, sanity, charge; ramped schedule)
- Guided sampling loop (unconditional, guided, guided + projected)
- 30+ pytest tests covering shapes, gradients, numerics, domain properties
- 9 defined ablations with hypotheses and expected outcomes
- Profiling (forward, train, guided sampling)
- Evaluation metrics collector (validity, QED, SA, LogP, FCD, diversity)

### Partially Implemented ⚠️
- OOD scaffold-split evaluation (config exists, dataset loading not implemented)
- Post-hoc filtering baseline (evaluation infrastructure exists, filtering pipeline absent)
- Property satisfaction attainment rates (metric computation exists, no model results)

### Not Implemented / Unverified ❌
- DeFoG published result reproduction (requires full training on MOSES)
- Classifier-free guidance baseline
- FCD computation with ChemNet (requires external dependencies)
- Ablation execution with trained models
- Docking score predictor head (listed in config but not implemented)
- Results figures/tables for thesis

---

## Key Open Questions for Research Continuation

1. **Is the few-step regime steerable?** This is the critical blocking unknown. If at 50 steps (5% of diffusion timesteps) the property predictor gradients are too noisy to steer generation, the entire approach fails.

2. **Does manifold projection help or hurt?** If the projection is too aggressive, it may destroy the conditioning signal. If too weak, validity may not improve meaningfully over unprojected guidance.

3. **Is multi-objective guidance Pareto-optimal?** Combining QED + SA + LogP guidance may produce samples that are worse on each individual property than single-objective guidance (negative interference). The Pareto frontier characterization is essential.

4. **Is gradient normalization sufficient?** Different properties (QED vs. SA vs. LogP) have different numerical scales. SGD-based gradient normalization may not be the optimal way to balance them.
