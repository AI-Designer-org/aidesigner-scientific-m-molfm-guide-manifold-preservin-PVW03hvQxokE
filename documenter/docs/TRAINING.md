# Training & Reproduction

## Environment

- Python: 3.10+
- PyTorch: 2.0+ (tested with 2.1+)
- CUDA: 11.8+, tested on NVIDIA GPU with ≥4 GB VRAM
- RDKit: 2023.09+ (optional, for evaluation metrics)

```bash
# Create environment
python -m venv .venv && source .venv/bin/activate

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install pytest

# Optional: RDKit for molecular evaluation
conda install -c conda-forge rdkit

# Verify
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

No `requirements.txt` file is included in the repository. The only hard
dependencies are `torch` and `pytest`; RDKit is optional (evaluation degrades
gracefully when absent).

## Default hyperparameters

### Graph configuration

| Field | Default | Rationale |
|---|---|---|
| `atom_types` | 10 types (C, N, O, S, F, P, Cl, Br, I, B) | Covers >99% of drug-like molecules |
| `bond_types` | 5 types (NONE, SINGLE, DOUBLE, TRIPLE, AROMATIC) | Standard chemical bond types |
| `max_atoms` | 64 | Covers ~99% of MOSES/ZINC molecules |
| `charge_feat` | True | Formal charge is chemically relevant |
| `chirality_feat` | True | Stereochemistry matters for drug activity |

### DeFoG backbone

| Field | Default | Rationale |
|---|---|---|
| `d_model` | 256 | Sufficient capacity for ≤64 atom graphs |
| `n_layers` | 6 | Depth needed for long-range interactions |
| `n_heads` | 8 | Standard for d_model=256 |
| `d_ff` | 1024 | 4× d_model, standard SwiGLU expansion |
| `d_timestep` | 128 | Adequate for sinusoidal timestep encoding |
| `dropout` | 0.1 | Light regularization |
| `flow_type` | 'ctmc' | Matches DeFoG SOTA formulation |
| `timesteps` | 1000 | Training discretization (DeFoG standard) |
| `sampling_steps` | 50 | Inference steps = 5% of training timesteps |
| `noise_schedule` | 'linear' | DeFoG default |
| `learning_rate` | 2e-4 | Standard for AdamW with transformers |
| `warmup_steps` | 5000 | Linear warmup stabilizes early training |
| `weight_decay` | 1e-5 | Light regularization |
| `gradient_clip` | 1.0 | Global norm clipping |
| `batch_size` | 128 | Fits GPU with N≤64 graphs |

### Property predictor

| Field | Default | Rationale |
|---|---|---|
| `architecture` | 'mlp_on_backbone' | Uses frozen backbone features; parameter-efficient |
| `d_hidden` | 128 | Sufficient for scalar property prediction |
| `n_layers` | 3 | For separate_gnn mode |
| `properties` | ('qed', 'sa', 'logp') | Three standard drug-likeness metrics |
| `predictor_lr` | 1e-3 | Higher LR for small predictor head |
| `train_on_clean_only` | False | Train on multiple noise levels (key design choice) |
| `noise_levels_for_training` | (0.0, 0.1, 0.25, 0.5, 0.75) | Covers the full range of the sampling loop |
| `default_guidance_strength` | 0.5 | Default λ for single-property guidance |
| `gradient_clip_guided` | 5.0 | Prevents extreme guidance perturbations |

### Manifold projection

| Field | Default | Rationale |
|---|---|---|
| `enabled` | True | Projection is a core contribution |
| `projection_method` | 'greedy_logit_correction' | Fast, differentiable-aware |
| `projection_strength` | 0.8 | How aggressively to enforce constraints (0–1) |
| `projection_steps` | 3 | Number of correction iterations |
| `ramp_type` | 'linear' | Weak at high noise, strong at low noise |

### Guidance composer

| Field | Default | Rationale |
|---|---|---|
| `composition` | 'weighted_sum' | Simplest in logit space |
| `normalize_gradients` | True | Prevents one property from dominating |

## Recommended training recipe

### Phase 1: Train unconditional DeFoG backbone

| Setting | Value | Notes |
|---|---|---|
| Optimizer | AdamW | β1=0.9, β2=0.999 |
| Peak LR | 2e-4 | Linear warmup over 5000 steps, cosine decay |
| Batch size | 128 | Gradient accumulation as needed |
| Weight decay | 1e-5 | Applied to all params |
| Grad clip | 1.0 | Global norm |
| Precision | float32 | bf16 compatible (tested) but float32 recommended |
| Training steps | O(500K–1M) | Until validation loss plateaus |
| Dataset | MOSES | 1.9M drug-like molecules |
| Expected validity | ≥92.8% | To match DeFoG published SOTA |

```python
from config import FullModelConfig
from model import FullModel

cfg = FullModelConfig()
model = FullModel(cfg).to('cuda')
model.train_backbone()
optimizer = model.configure_backbone_optimizer()

for batch in dataloader:          # yields clean_graph dict
    loss, components = model.backbone_step(batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.backbone.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()
```

### Phase 2: Train property predictors

| Setting | Value | Notes |
|---|---|---|
| Optimizer | AdamW | β1=0.9, β2=0.999 |
| Peak LR | 1e-3 | Higher LR for small predictor head |
| Batch size | 128 | Same as backbone |
| Noise levels | {0.0, 0.1, 0.25, 0.5, 0.75} | Randomly selected per step |
| Training steps | O(100K) | Until validation MSE plateaus |
| Backbone | Frozen (eval mode) | No gradients through backbone |

```python
model.train_predictor()
optimizer = model.configure_predictor_optimizer()

for batch, properties in dataloader:
    loss = model.predictor_step(batch, properties)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

### Phase 3: Guided sampling

```python
model.eval()

# Unconditional
samples = model.sample(B, device, mode='unconditional')

# Guided (no projection)
samples = model.sample(B, device, mode='guided')

# Guided + manifold projection (full pipeline)
samples = model.sample(B, device, mode='guided_projected')
```

## Expected behavior

> TODO: unverified — no reference training run has been completed. Numbers below
> are targets from the research contract that require trained weights.

| Metric | Target |
|---|---|
| Unconditional validity on MOSES | ≥92.8% (match DeFoG) |
| Guided validity (λ=0.5, no projection) | ≥80% |
| Guided + projected validity (λ=0.5) | ≥95% |
| QED attainment (≥0.7) | ≥40% with guidance (vs. ~20% unconditional) |
| SA attainment (≤4.0) | ≥50% |
| Sampling time per molecule | ≤0.5s (50 steps, batch=128) |

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss NaN in first steps | Extreme input values or bf16 | Verify float32 training; check mask handling |
| `TestCausality` would fail if implemented | Future token leakage | Not applicable — flow matching has no causal structure |
| Backbone gradients all zero | Disconnected computation graph | Check that `noised['nodes']` and `noised['edges']` require gradients |
| Guidance gradients all zero | Predictor not receiving gradient path | Verify predictor architecture matches sampling mode (`mlp_on_backbone` requires backbone hidden states) |
| Manifold projection has no effect | `projection.enabled=False` or strength=0 | Check ramp schedule; verify `t` is in correct range [0,1] |
| Predictor loss not decreasing | Backbone frozen but predictor features not predictive | Try `separate_gnn` architecture; check noise level distribution |
| OOM in guided sampling | Gradient-through-backbone doubles memory | Use `predictor.architecture='separate_gnn'`; reduce batch size; enable gradient checkpointing |
| Validity lower than unconditional | Guidance too strong or projection disabled | Sweep `guidance_strength` from 0.1 to 1.0; re-enable projection |
| Multi-objective guidance worse than single-objective | Gradient conflict or no normalization | Verify `normalize_gradients=True`; try `product_of_experts` composition |
| Slow sampling | 50 loops × O(N²·d) | Reduce `sampling_steps` (ablation) or `max_atoms` |
| NaN in log-mel | Not applicable for molecular graph generation | N/A — audio-specific issue |
| CTC loss ∞ | Not applicable for flow matching | N/A — LM-specific issue |
| Node features collapse to same value | Not observed at 6 layers | If occurs at deeper stacks, add skip connections |
| Model worse than naive last-value | Not applicable (no temporal structure) | N/A — time-series-specific issue |
