# Molecular Graph Generation with Diffusion / Flow Matching
## Research Synthesis for Master's Thesis

---

## 1. Domain Identification

| Domain | Relevance |
|---|---|
| **Generative AI (GenAI)** | Core — diffusion / flow matching over molecular graphs |
| **Graph ML (GNN)** | Core — graph neural network backbones for molecular representation |
| **Scientific ML (SciML)** | Applied — drug discovery, molecular property prediction |
| **LM** | Peripheral — some recent work uses in-context learning (DemoDiff) |

---

## 2. Landscape Summary

### Architecture Families for Molecular Graph Generation

| Family | Key Works | Core Idea | Status (2025–2026) |
|---|---|---|---|
| **Discrete Graph Diffusion** | DiGress (2023), MG-DIFF (2025), GrIDDD (2025) | Noise on discrete node/edge types via Markov chains | Mature; GrIDDD adds dynamic size changes |
| **Continuous (3D) Diffusion** | DiffSBDD, TargetDiff, EDM | Diffuse atom coordinates + types in 3D | Mature but high sampling cost |
| **Flow Matching (Continuous)** | DrugFlow (ICLR 2025), EQUIMF (Apr 2026), BWFlow (ICLR 2026) | ODE-based probability paths; faster sampling | Cutting edge; multi-domain hybrid models |
| **Discrete Flow Matching** | DeFoG (ICML 2025 Oral) | CTMC denoising with linear interpolation noising | Very recent; disentangles training from sampling |
| **Bayesian Flow Networks** | TopBF (Oct 2025) | Operates on distribution parameters, not embeddings | Emerging alternative |
| **Latent / Tokenized** | DMol, JTreeformer, NPE tokenizer | Compress graph to tokens/latents, then generate | Efficient but information-lossy |
| **In-Context Learning** | DemoDiff (0.7B params, Oct 2025) | Demonstration-conditioned diffusion | Novel paradigm; huge potential |
| **Invariant Conditional Gen** | IC-MOL (AAAI 2026) | Invariant learning + diffusion for OOD | First of its kind |

### Complexity / Properties Table

| Architecture Family | Time Complexity | Expressiveness | Parallelism | Hardware Fit | OOD Robustness |
|---|---|---|---|---|---|
| Discrete Graph Diffusion (DiGress) | O(T·N²·d) | 1-WL (GNN backbone) | Sequential (T steps) | GPU-friendly | Poor |
| Continuous 3D Diffusion | O(T·N²) | SE(3)-equivariant | Sequential (T steps) | GPU with fused kernels | Poor |
| Flow Matching (DrugFlow) | O(T·N²·d) | SE(3)-equivariant + domain-specific | Sequential (fewer T) | GPU-friendly | Untested |
| Discrete Flow Matching (DeFoG) | O(T·N²·d), T 5–10% of diffusion | Beyond 1-WL with transformer | Sequential (few steps) | GPU-friendly | Untested |
| Bayesian Flow (TopBF) | O(N²·d) per step | Competitive with diffusion | Sequential | GPU-friendly | Untested |
| Latent/Junction Tree | O(T·M²), M << N | Lossy (compressed) | Sequential | GPU-friendly | Untested |
| Invariant Conditional (IC-MOL) | O(T·N²·d) | SE(3) + invariant subgraph | Sequential | GPU-friendly | **Designed for OOD** |

---

## 3. Novelty Gaps

### Gap A: Inference-Time Guidance Causes Off-Manifold Drift in Graph Generation
- **What exists:** DIST (corrective sampling for 3D molecules) and ACE (marginal path collapse correction for composed diffusion models) address related problems but were designed for continuous 3D coordinates, not discrete graph generation.
- **What remains:** No guidance method exists for **discrete graph flow matching** (DeFoG-style) that provably stays on the valid molecular manifold. The "dense-concentrated" nature of molecular distributions means even small guidance perturbations produce invalid graphs.
- **Why it matters:** Practical drug discovery requires conditional generation (QED, LogP, docking score), and current methods trade validity for property satisfaction.
- **Status:** `grounded` — supported by Collapse of Generative Paths (Dec 2025), DIST (2025), CSGD (2025)

### Gap B: No Invariant Learning for Graph Flow Matching Under Distribution Shift
- **What exists:** IC-MOL (AAAI 2026) combines invariant learning with diffusion for conditional molecular generation under distribution shift. DeFoG (ICML 2025) does discrete flow matching for graphs. These are on separate tracks.
- **What remains:** No work applies invariant subgraph learning to **flow matching** (discrete or continuous) for OOD-robust molecular generation. IC-MOL uses slow diffusion; flow matching is ~10–20× faster at sampling.
- **Why it matters:** Drug discovery routinely encounters novel scaffolds (scaffold hopping is an OOD problem). Benchmark overestimation is documented (SCOPE-Bench, May 2026).
- **Status:** `grounded` — IC-MOL and DeFoG exist as separate contributions; their synthesis is open.

### Gap C: Composable Multi-Objective Guidance for Discrete Graph Flow Matching
- **What exists:** CSGD (2025) enables composable guidance for **score-based discrete diffusion**. DeFoG enables **discrete flow matching** but has no guidance framework.
- **What remains:** DeFoG's authors identify guidance as open work in their design space exploration. Combining multiple property objectives (QED + SA + docking) in a composable way for discrete flow matching is unsolved.
- **Why it matters:** Real drug discovery requires simultaneous optimization of multiple properties.
- **Status:** `grounded` — DeFoG paper explicitly leaves guidance as future work; CSGD covers only score-based diffusion, not flow matching.

### Gap D: Few-Step Generation Quality Degradation Under Guidance
- **What exists:** DeFoG achieves SOTA with 5–10% of diffusion steps. Consistency models distill diffusion to few steps. EQUIMF uses mean-velocity updates for few-step generation.
- **What remains:** All few-step methods show **quality degradation under strong guidance**. The tradeoff between sampling speed and conditional control is poorly characterized for molecular graphs.
- **Why it matters:** Real-time drug design feedback loops require both speed and control.
- **Status:** `hypothesis` — plausible from individual results but not systematically studied for graph flow matching.

### Gap E: Unified Benchmarking of Guidance Failure Modes
- **What exists:** SCOPE-Bench (May 2026) exposes OOD evaluation bias. ACE (Dec 2025) characterizes path collapse. DIST characterizes off-manifold drift.
- **What remains:** No unified benchmark measures: (1) property satisfaction, (2) validity rate, (3) diversity, (4) out-of-distribution robustness, and (5) sampling efficiency **simultaneously** for guided molecular graph generation.
- **Why it matters:** Competing guidance methods optimize different metrics; no apples-to-apples comparison exists.
- **Status:** `TODO: unverified` — would require creating a new benchmark suite.

---

## 4. Recommended Direction

### Primary: Inference-Time Guidance for Discrete Graph Flow Matching with Manifold Preservation

**Concrete hypothesis:**
> For discrete graph flow matching (DeFoG), composing lightweight property predictors with manifold-projection steps during inference produces higher-validity conditional molecules than either classifier-free guidance or post-hoc filtering, across both in-distribution and scaffold-novel (OOD) property conditions.

**Justification:**
1. **Timeliness:** DeFoG (ICML 2025 Oral) is the current SOTA for discrete graph flow matching but has no guidance mechanism — the authors explicitly note this as future work.
2. **Problem validity:** Off-manifold drift under guidance is a documented failure mode (DIST, ACE, Collapse of Generative Paths), but these solutions target continuous 3D coordinates, not discrete graphs.
3. **Feasibility:** A master's thesis can implement: (a) a DeFoG-style discrete flow matching backbone, (b) lightweight MLP/GNN property predictors on partially noised graphs, (c) manifold projection via validity constraints (valency checks, ring closure), and (d) composable multi-objective combination.
4. **Measurable baselines:** Unconditional DeFoG, classifier-free guidance (adapted from DiGress), and post-hoc filtering.

**Expected observable behavior:**
- The manifold-projected guidance achieves ≥95% validity at property satisfaction levels where standard guidance drops below 80% validity.
- Manifold projection adds ≤20% overhead to sampling time (vs. baseline guided sampling).
- Composability holds: combining two property predictors yields Pareto-front improvements over single-objective guidance.

**Falsification conditions:**
- Manifold projection fails to improve validity over classifier-free guidance at the same property satisfaction level.
- The projection step is so aggressive that it destroys the property signal (property satisfaction no better than unconditional sampling).
- Composable guidance produces worse results than single-objective guidance on each individual property (negative interference).

### Secondary Alternative: Invariant Subgraph Flow Matching for OOD Molecular Generation

If guidance is less appealing, an alternative combining IC-MOL's invariant subgraph approach with DeFoG's discrete flow matching for OOD-robust generation.

---

## 5. Research Lifecycle Contract

```yaml
task_level: level_1
domain: GenAI, Graph ML, Scientific ML
research_question: >
  Can manifold-preserving inference-time guidance for discrete graph flow matching
  achieve higher-validity conditional molecular generation than existing guidance
  methods, particularly under out-of-distribution scaffold conditions?
novelty_claims:
  - claim: >
      No existing guidance method for discrete graph flow matching addresses
      off-manifold drift through explicit graph-validity projection during inference.
    status: grounded
    evidence:
      - "DeFoG (ICML 2025) — no guidance framework; authors note as future work"
      - "CSGD (2025) — composable guidance for score-based diffusion, not flow matching"
      - "DIST (2025) — corrective sampling for 3D molecules, not discrete graphs"
      - "ACE (Dec 2025) — path collapse correction for continuous diffusion, not discrete"

  - claim: >
      Manifold projection through graph-validity constraints can be integrated
      into discrete flow matching sampling loops without destroying the
      conditioning signal from property predictors.
    status: hypothesis
    evidence:
      - "Valid molecular distributions are 'dense-concentrated' (DIST, 2025)"
      - "No published result validates or refutes this for discrete flow matching"

  - claim: >
      Composable multi-objective guidance for discrete flow matching yields
      Pareto-optimal tradeoffs between conflicting molecular properties.
    status: hypothesis
    evidence:
      - "CSGD shows composability for score-based models"
      - "DeFoG design space includes sample distortion / target guidance"
      - "No published result validates composability for flow matching on graphs"
known_related_work:
  - work: "DeFoG — Discrete Flow Matching for Graph Generation (ICML 2025 Oral)"
    covers: >
      Unconditional discrete graph generation with 5-10% of diffusion steps;
      92.8% validity on MOSES; design space exploration of distortion, target
      guidance, and stochasticity.
    leaves_open: >
      No conditional guidance mechanism. No manifold-preserving constraints.
      Composable multi-objective guidance unexplored.

  - work: "CSGD — Composable Score-based Graph Diffusion (2025)"
    covers: >
      First composable multi-condition guidance for discrete graph diffusion
      via concrete scores. 15.3% improvement in controllability.
    leaves_open: >
      Score-based only (not flow matching). No manifold projection. Guidance
      strength tuning remains fragile.

  - work: "DIST — Diffuse and Steer (2025)"
    covers: >
      Corrective sampling for 3D molecular diffusion models; realigns
      inference trajectories toward valid distributions.
    leaves_open: >
      Designed for continuous 3D coordinates. Not adapted to discrete graph
      generation or flow matching.

  - work: "ACE — Adaptive Path Correction (Dec 2025)"
    covers: >
      Formalizes Marginal Path Collapse in composed diffusion models;
      provides path existence criterion and correction.
    leaves_open: >
      Addresses only ratio-of-densities steering for continuous diffusion.
      Does not cover discrete state spaces or flow matching.

  - work: "IC-MOL — Invariant Conditional Generation (AAAI 2026)"
    covers: >
      First invariant learning + diffusion for OOD conditional molecular
      generation; disentangles invariant/variant subgraphs.
    leaves_open: >
      Uses slow diffusion (not flow matching). Invariant subgraph extraction
      is task-specific and requires property labels.

  - work: "DrugFlow (ICLR 2025)"
    covers: >
      Multi-domain (Euclidean + discrete + toroidal) flow matching for
      structure-based drug design; preference alignment via MDPA.
    leaves_open: >
      Focused on protein-pocket conditioning. No general guidance framework
      for unconditional-to-conditional adaptation. Complex multi-domain
      architecture is heavyweight.

  - work: "SCOPE-Bench (May 2026)"
    covers: >
      Rigorous OOD benchmark for molecular property prediction showing SOTA
      models degrade up to 8x under true distribution shift.
    leaves_open: >
      Benchmark for prediction, not generation. Confirms OOD is a critical
      blind spot for generative models too.

baseline_requirements:
  - "Unconditional DeFoG on MOSES and QM9 (reproduce published results)"
  - "Classifier-free guidance adapted from DiGress to DeFoG backbone"
  - "Post-hoc filtering (generate unconditionally, filter by property threshold)"
  - "For OOD evaluation: scaffold-split version of MOSES / ZINC250k following SCOPE-Bench methodology"

evaluation_requirements:
  - "Validity rate (%) — standard molecular graph validity (valency, sanity)"
  - "Property satisfaction: QED ≥ 0.7, SA ≤ 4.0, LogP ∈ [-0.5, 3.0] attainment rate (%)"
  - "FCD (Fréchet ChemNet Distance) — distributional similarity to training data"
  - "Diversity — internal diversity of generated set (Tanimoto dissimilarity)"
  - "OOD validity gap: Validity(in-distribution) - Validity(scaffold-novel) — lower is better"
  - "Sampling efficiency: wall-clock time per molecule vs. property satisfaction"
  - "Pareto frontier: property satisfaction vs. validity tradeoff curve"

blocking_unknowns:
  - "Whether a lightweight GNN property predictor trained on partially noised graphs
     produces gradients informative enough to guide generation (versus needing a
     full denoised reconstruction at each step)"
  - "Whether manifold projection (valency/ring constraints) conflicts destructively
     with the composable guidance signal when two or more properties are combined"
  - "Whether the DeFoG backbone at very few steps (5% of diffusion) has enough
     remaining stochasticity to be steerable — regime where guidance may have no effect"
  - "Whether scaffold-split evaluation reveals a qualitatively different failure mode
     from random-split evaluation for guided generation"

claim_status:
  grounded:
    - "DeFoG achieves SOTA unconditional discrete graph generation at 5-10% of diffusion steps"
    - "CSGD enables composable guidance for score-based graph diffusion"
    - "DIST and ACE document off-manifold drift and path collapse during guidance"
    - "IC-MOL is first to combine invariant learning with diffusion for OOD molecular generation"
    - "SCOPE-Bench shows scaffold-split evaluation reveals 8x degradation in 3D models"
  hypotheses:
    - "Manifold projection through graph-validity constraints integrates with flow matching sampling without destroying conditioning signal"
    - "Composable multi-objective guidance for discrete flow matching yields Pareto-optimal property tradeoffs"
    - "Few-step (5%) generation is steerable by property predictors on partially noised graphs"
  TODO_unverified:
    - "Whether a unified benchmark for guided molecular graph generation (covering validity, property satisfaction, diversity, OOD robustness, and sampling efficiency simultaneously) exists or needs to be constructed"
    - "Whether scaffold-split evaluation of guided generation reveals a fundamentally different failure mode from random-split evaluation"
```

---

## 6. Suggested Timeline (12–16 weeks)

| Phase | Duration | Activities |
|---|---|---|
| **Foundations** | Weeks 1–3 | Reproduce DeFoG on MOSES/QM9; implement property predictors; set up evaluation pipeline |
| **Core method** | Weeks 4–8 | Implement manifold-projected guidance; implement composable multi-objective combination |
| **OOD evaluation** | Weeks 9–10 | Scaffold-split evaluation; compare against baselines |
| **Analysis & ablation** | Weeks 11–12 | Ablate projection strength, number of steps, guidance composition |
| **Writing** | Weeks 13–16 | Thesis write-up; figures; related work positioning |

---

## 7. Key Papers to Read First

1. **DeFoG** — Yiming Qin et al., ICML 2025 Oral. *Discrete Flow Matching for Graph Generation.* [arXiv](https://arxiv.org/abs/...)
2. **CSGD** — *Composable Score-based Graph Diffusion Model for Multi-Conditional Molecular Generation.* 2025.
3. **DIST** — *Diffuse and Steer: Corrective Sampling for Stable 3D Molecular Generation.* 2025.
4. **ACE** — *On the Collapse of Generative Paths: A Criterion and Correction for Diffusion Steering.* Dec 2025.
5. **IC-MOL** — *Invariant Conditional Molecular Generation Under Distribution Shift.* AAAI 2026.
6. **DrugFlow** — *Multi-Domain Distribution Learning for Structure-Based Drug Design.* ICLR 2025.
7. **SCOPE-Bench** — *Rethinking Molecular OOD Generalization via Target-Aware Source Selection.* May 2026.
8. **EQUIMF** — *Equivariant Efficient Joint Discrete and Continuous MeanFlow for Molecular Graph Generation.* Apr 2026.
9. **CanonFlow** — *Rethinking Diffusion Models with Symmetries through Canonicalization.* Feb 2026.
10. **STGG+** — *Any-Property-Conditional Molecule Generation with Self-Criticism using Spanning Trees.* 2025.
