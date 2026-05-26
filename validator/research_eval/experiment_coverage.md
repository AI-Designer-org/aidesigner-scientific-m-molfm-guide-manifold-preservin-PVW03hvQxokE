# Experiment Coverage — Required vs. Implemented

This document maps the research contract's evaluation requirements, baseline requirements, and blocking unknowns to what has been implemented in the codebase and what remains TODO.

---

## Baselines Required by Research Contract

| Baseline | Required By | Implemented | Status | Files |
|---|---|---|---|---|
| Unconditional DeFoG on MOSES (validity ≥ 92.8%) | Research synthesis, Architecture traceability | Full backbone implementation; reproduction requires training | ⚠️ Implemented, unverified | `backbone.py`, `flow_matching.py`, `model.py` |
| Classifier-free guidance adapted from DiGress | Research synthesis | Not implemented | ❌ Missing | N/A |
| Post-hoc filtering (generate → filter) | Research synthesis | Property threshold metrics implemented; filtering pipeline not integrated | ⚠️ Partial | `eval.py::MetricsCollector` |
| OOD scaffold-split evaluation | Research synthesis, SCOPE-Bench | Config supports split='scaffold' and ood_eval toggle | ⚠️ Partial | `config.py::EvalConfig` |

---

## Evaluation Requirements from Research Contract

| Metric | Target | Implemented | Status | Files / Commands |
|---|---|---|---|---|
| Validity rate (%) | ≥95% under guidance | `eval.py::MetricsCollector` with RDKit validity check | ✅ Implemented | `python -c "from eval import *; m=MetricsCollector(...); m.evaluate_batch(...)"` |
| QED attainment (≥0.7) | Measured as % | `eval.py::compute_qed`, `MetricsCollector.evaluate_batch` | ✅ Implemented | Same as above |
| SA attainment (≤4.0) | Measured as % | `eval.py::compute_sa` (proxy impl — not real SA score) | ⚠️ Proxy implementation | `eval.py::compute_sa` uses sp3 fraction proxy |
| LogP attainment (∈[-0.5, 3.0]) | Measured as % | `eval.py::compute_logp` | ✅ Implemented | `eval.py::compute_logp` |
| FCD (Fréchet ChemNet Distance) | Comparable to unconditional | `MetricsResult.fcd_score` field exists, computation not wired | ❌ Missing | Requires external FCD library + ChemNet |
| Diversity (Tanimoto dissimilarity) | ≥0.85 | `MetricsCollector.compute_diversity` implemented | ✅ Implemented | `eval.py::MetricsCollector.compute_diversity` |
| OOD validity gap | <10% | Config support only; no scaffold-split dataset loading | ❌ Missing | Requires dataset preprocessing |
| Sampling efficiency | ≤0.5s per molecule | Profiling script measures wall-clock time | ✅ Implemented | `profile_model.py --mode guided_sampling` |
| Pareto frontier | Dominates baselines | `eval.pareto_frontier=True` in config; no plotting code | ⚠️ Partially implemented | Config supports it; no visualization code |

---

## Single-Field Ablations from Architect

| Ablation | Field Change | Hypothesis | Implemented | Status |
|---|---|---|---|---|
| No projection | `projection.enabled: True → False` | Validity drops ≥10% | `run_ablations.py::ABLATIONS['no_projection']` | ✅ Defined, ❌ Not executed |
| No valence | `projection.enforce_valence: True → False` | Validity drop | `run_ablations.py::ABLATIONS['no_valence']` | ✅ Defined, ❌ Not executed |
| No guidance | `predictor.enabled: True → False` | Property attainment drops | `run_ablations.py::ABLATIONS['no_guidance']` | ✅ Defined, ❌ Not executed |
| Product of experts | `composer.composition: weighted_sum → product_of_experts` | Pareto front shifts | `run_ablations.py::ABLATIONS['product_of_experts']` | ✅ Defined, ❌ Not executed |
| Sampling steps | `backbone.sampling_steps` sweep {10, 25, 50, 100} | Steerability increases with steps | `run_ablations.py` (3 entries for 10, 25, 100) | ✅ Defined, ❌ Not executed |
| Separate GNN | `predictor.architecture: mlp_on_backbone → separate_gnn` | Comparable property attainment | `run_ablations.py::ABLATIONS['separate_gnn']` | ✅ Defined, ❌ Not executed |
| Clean-only training | `predictor.train_on_clean_only: False → True` | Guidance decays at few steps | `run_ablations.py::ABLATIONS['clean_only_training']` | ✅ Defined, ❌ Not executed |
| No grad norm | `composer.normalize_gradients: True → False` | Asymmetric property dominance | `run_ablations.py::ABLATIONS['no_grad_norm']` | ✅ Defined, ❌ Not executed |
| Constant ramp | `projection.ramp_type: linear → constant` | Property satisfaction degrades | `run_ablations.py::ABLATIONS['constant_ramp']` | ✅ Defined, ❌ Not executed |

---

## Synthetic Benchmarks Implemented

| Benchmark | Domain | File | Description |
|---|---|---|---|
| Prior sampling statistics | GenAI | `test_model.py::TestGenAIBenchmarks::test_prior_sampling_statistics` | Verifies prior is uniform over 1000 samples |
| Guidance normalization | GenAI | `test_model.py::TestGenAIBenchmarks::test_guidance_composer_normalization` | Verifies normalization prevents scale domination |
| Guidance perturbation | GenAI | `test_model.py::TestGenAIBenchmarks::test_guidance_perturbs_logits` | Verifies guidance changes logits significantly |
| Categorical sample validity | GenAI | `test_model.py::TestGenAIBenchmarks::test_sample_categorical_validity` | Verifies one-hot decoding |
| Expressiveness proxy (path vs star) | Graph ML | `test_model.py::TestGraphMLBenchmarks::test_expressiveness_proxy` | Path graph vs star graph produce different outputs |
| Projection consistency | Graph ML | `test_model.py::TestGraphMLBenchmarks::test_manifold_projection_consistency` | Deterministic projection |
| Projection disabled | Graph ML | `test_model.py::TestGraphMLBenchmarks::test_manifold_projection_disabled` | Disabled = identity |
| Noising → denoising consistency | SciML | `test_model.py::TestSciMLBenchmarks::test_noising_then_denoising_consistency` | At t=0, loss near zero |
| No-NaN sampling | SciML | `test_model.py::TestSciMLBenchmarks::test_sampling_loop_no_nan` | All modes produce finite output |
| Guidance strength diversity | SciML | `test_model.py::TestSciMLBenchmarks::test_different_guidance_strengths` | Different strengths produce different samples |

---

## Metrics Reported

| Metric | Can Compute? | Requires Trained Model? | Requires RDKit? |
|---|---|---|---|
| Validity rate | Yes (`eval.py::MetricsCollector`) | Yes | Yes |
| Avg QED / SA / LogP | Yes | Yes | Yes |
| Property attainment rates | Yes | Yes | Yes |
| Atom type entropy | Yes (`ablations.py`) | No | No |
| Edge density proxy | Yes (`ablations.py`) | No | No |
| One-hot violations | Yes (`ablations.py`) | No | No |
| Sampling time | Yes (`profile_model.py`) | Yes | No |
| Diversity (Tanimoto) | Yes (`eval.py::compute_diversity`) | Yes | Yes |
| FCD | No (needs ChemNet) | Yes | Yes |
| Pareto frontier plots | No | Yes | Yes |

---

## Results Still `TODO: unverified`

1. **DeFoG published validity (92.8%)** — requires training backbone on MOSES for hundreds of epochs
2. **Guidance effectiveness** — requires training property predictor and running guided sampling
3. **Manifold projection benefit** — requires running `no_projection` ablation with trained models
4. **Few-step steerability** — requires running `sampling_steps` sweep
5. **Multi-objective Pareto frontier** — requires running guidance strength sweep with multiple properties
6. **OOD validity gap** — requires scaffold-split dataset and full evaluation pipeline
7. **FCD / diversity comparison** — requires trained unconditional + guided samples

---

## Can the Benchmark Suite Distinguish the Architecture from a Trivial Baseline?

**Partially.** The pytest suite can verify:
- That the model produces valid probability distributions (✅ tests exist)
- That gradients flow correctly (✅ tests exist)
- That permutation invariance holds (✅ tests exist)
- That the noising process is correct (✅ tests exist)
- That the flow update moves in the right direction (✅ tests exist)

But the suite **cannot yet** distinguish between:
- Manifold-projected guidance vs. unguided DeFoG (requires trained property predictors)
- Multi-objective guidance vs. single-objective (requires trained models and Pareto analysis)
- 50-step vs. 200-step guidance (requires running the ablation)
- This architecture vs. a simpler baseline (e.g., post-hoc filtering on DiGress)

The ablation runner is the tool designed to make these distinctions — but it requires trained weights.
