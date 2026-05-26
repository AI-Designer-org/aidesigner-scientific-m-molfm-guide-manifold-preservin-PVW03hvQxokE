#!/usr/bin/env python3
# =============================================================================
# Ablation Runner — Manifold-Preserving Guidance for Discrete Graph Flow
# Matching: Single-Field Config Changes Tied to Architectural Hypotheses
# =============================================================================
#
# Usage:
#   python run_ablations.py                            # run all ablations
#   python run_ablations.py --ablation manifold        # run one group
#   python run_ablations.py --ablation guidance_steps  # run one ablation
#   python run_ablations.py --dry-run                  # list only
#
# Each ablation is a single-field FullModelConfig change (or sweep).
# Results are written to outputs/ablations_{timestamp}.json.
#
# Ablation Catalog (from architect's traceability table):
#   1. manifold        — project.enabled: True → False (core claim)
#   2. valence         — project.enforce_valence: True → False
#   3. guidance        — predictor.enabled: True → False
#   4. composition     — composer.composition: 'weighted_sum' → 'product_of_experts'
#   5. sampling_steps  — backbone.sampling_steps sweep {10, 25, 50, 100}
#   6. predictor_arch  — predictor.architecture: 'mlp_on_backbone' → 'separate_gnn'
#   7. noise_training  — predictor.train_on_clean_only: False → True
#   8. grad_norm       — composer.normalize_gradients: True → False
#   9. ramp_schedule   — projection.ramp_type: 'linear' → 'constant'/'exponential'
# =============================================================================

import copy
import json
import time
import math
import argparse
from dataclasses import replace
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'coder'))

from config import (
    FullModelConfig, GraphConfig, DeFoGConfig,
    PropertyPredictorConfig, ManifoldProjectionConfig,
    GuidanceComposerConfig, EvalConfig,
)
from model import FullModel


# =============================================================================
# Baseline Config
# =============================================================================

def get_baseline_config() -> FullModelConfig:
    """Return the baseline config for ablation comparisons."""
    return FullModelConfig(
        graph=GraphConfig(
            atom_types=('C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I', 'B'),
            bond_types=('NONE', 'SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC'),
            max_atoms=32,
            charge_feat=True,
            chirality_feat=True,
        ),
        backbone=DeFoGConfig(
            d_model=256,
            n_layers=6,
            n_heads=8,
            d_ff=1024,
            d_timestep=128,
            dropout=0.1,
            edge_aware=True,
            graph_pooling='sum',
            flow_type='ctmc',
            timesteps=1000,
            sampling_steps=50,
            noise_schedule='linear',
            distortion=0.0,
            target_guidance=0.0,
        ),
        predictor=PropertyPredictorConfig(
            enabled=True,
            architecture='mlp_on_backbone',
            d_hidden=128,
            n_layers=3,
            properties=('qed', 'sa', 'logp'),
            default_guidance_strength=0.5,
            guidance_strength_per_property=(0.5, 0.3, 0.4),
            gradient_clip_guided=5.0,
            temperature=1.0,
            train_on_clean_only=False,
            noise_levels_for_training=(0.0, 0.1, 0.25, 0.5, 0.75),
        ),
        projection=ManifoldProjectionConfig(
            enabled=True,
            enforce_valence=True,
            enforce_ring_strain=True,
            enforce_sanity=True,
            enforce_charge_neutrality=True,
            projection_method='greedy_logit_correction',
            projection_steps=3,
            projection_strength=0.8,
            ramp_type='linear',
        ),
        composer=GuidanceComposerConfig(
            enabled=True,
            composition='weighted_sum',
            normalize_gradients=True,
        ),
        eval=EvalConfig(
            dataset='MOSES',
            split='random',
            ood_eval=False,
            num_samples_id=100,
            num_samples_ood=50,
            num_samples_unconditional=100,
        ),
    )


# =============================================================================
# Ablation Definitions
# =============================================================================
# Each ablation is a dict with:
#   'name': unique identifier
#   'config_fn': function(cfg) -> modified cfg (single field change)
#   'hypothesis': what we expect to learn
#   'architect_ref': which decision/claim this tests

ABLATIONS = {}

# --- Ablation 1: Manifold Projection (Core Claim) ---
ABLATIONS['no_projection'] = {
    'name': 'no_projection',
    'config_fn': lambda cfg: replace(cfg, projection=replace(
        cfg.projection, enabled=False
    )),
    'hypothesis': (
        "Manifold projection improves validity at equivalent property satisfaction. "
        "Without it, guidance causes off-manifold drift → lower validity."
    ),
    'architect_ref': 'Gap A — off-manifold drift under guidance (DIST, ACE)',
    'expected': 'Validity drops >=10% at same property attainment',
}

# --- Ablation 2: Valence Constraints ---
ABLATIONS['no_valence'] = {
    'name': 'no_valence',
    'config_fn': lambda cfg: replace(cfg, projection=replace(
        cfg.projection, enforce_valence=False
    )),
    'hypothesis': (
        "Valence constraints are the most impactful projection component. "
        "Removing them should cause the largest validity drop among projection ablations."
    ),
    'architect_ref': 'Design Decision — greedy logit correction for valence',
    'expected': 'Validity drops, especially at low sampling steps',
}

# --- Ablation 3: Guidance Disabled ---
ABLATIONS['no_guidance'] = {
    'name': 'no_guidance',
    'config_fn': lambda cfg: replace(cfg, predictor=replace(
        cfg.predictor, enabled=False
    )),
    'hypothesis': (
        "Guidance improves property satisfaction over unconditional sampling. "
        "Without guidance, property attainment drops toward unconditional baseline."
    ),
    'architect_ref': 'Core novelty — property predictor guidance',
    'expected': 'Property attainment drops toward unconditional baseline',
}

# --- Ablation 4: Product-of-Experts Composition ---
ABLATIONS['product_of_experts'] = {
    'name': 'product_of_experts',
    'config_fn': lambda cfg: replace(cfg, composer=replace(
        cfg.composer, composition='product_of_experts'
    )),
    'hypothesis': (
        "Product-of-experts gives better multi-objective control than weighted sum. "
        "Pareto front shifts toward better tradeoffs."
    ),
    'architect_ref': 'Design Decision 6 — weighted_sum vs product_of_experts',
    'expected': 'Pareto front shifts; potentially better tradeoffs',
}

# --- Ablation 5: Sampling Steps Sweep (Blocking Unknown) ---
def _sweep_sampling_steps(cfg, steps):
    return replace(cfg, backbone=replace(cfg.backbone, sampling_steps=steps))

ABLATIONS['sampling_steps_10'] = {
    'name': 'sampling_steps_10',
    'config_fn': lambda cfg: _sweep_sampling_steps(cfg, 10),
    'hypothesis': (
        "Steerability increases with more steps. At 10 steps (1% of diffusion), "
        "residual stochasticity may be too low for guidance."
    ),
    'architect_ref': 'Blocking unknown — few-step steerability',
    'expected': 'Validity and property attainment improve with more steps',
}
ABLATIONS['sampling_steps_25'] = {
    'name': 'sampling_steps_25',
    'config_fn': lambda cfg: _sweep_sampling_steps(cfg, 25),
    'hypothesis': 'Intermediate step count — expected to show partial steerability.',
    'architect_ref': 'Blocking unknown — few-step steerability',
    'expected': 'Mid-range validity and property attainment',
}
ABLATIONS['sampling_steps_100'] = {
    'name': 'sampling_steps_100',
    'config_fn': lambda cfg: _sweep_sampling_steps(cfg, 100),
    'hypothesis': (
        'Higher step count should give best steerability but slower sampling. '
        'Diminishing returns beyond 100 steps expected.'
    ),
    'architect_ref': 'Blocking unknown — few-step steerability',
    'expected': 'Highest validity and property attainment; diminishing returns',
}

# --- Ablation 6: Separate GNN Predictor ---
ABLATIONS['separate_gnn'] = {
    'name': 'separate_gnn',
    'config_fn': lambda cfg: replace(cfg, predictor=replace(
        cfg.predictor, architecture='separate_gnn'
    )),
    'hypothesis': (
        "MLP-on-backbone suffices; separate GNN adds marginal benefit. "
        "Backbone representations are property-predictive."
    ),
    'architect_ref': 'Design Decision 3 — MLP-on-backbone vs separate GNN',
    'expected': 'Property attainment comparable; separate GNN is slower',
}

# --- Ablation 7: Clean-Only Predictor Training ---
ABLATIONS['clean_only_training'] = {
    'name': 'clean_only_training',
    'config_fn': lambda cfg: replace(cfg, predictor=replace(
        cfg.predictor, train_on_clean_only=True,
        noise_levels_for_training=(0.0,),
    )),
    'hypothesis': (
        "Multi-noise training is necessary for guidance at early sampling steps. "
        "Clean-only predictor produces uninformative gradients at high noise."
    ),
    'architect_ref': 'Design Decision 4 — multi-noise-level training',
    'expected': 'Guidance effectiveness decays at fewer sampling steps (10-25)',
}

# --- Ablation 8: No Gradient Normalization ---
ABLATIONS['no_grad_norm'] = {
    'name': 'no_grad_norm',
    'config_fn': lambda cfg: replace(cfg, composer=replace(
        cfg.composer, normalize_gradients=False
    )),
    'hypothesis': (
        "Gradient normalization prevents one property from dominating. "
        "Without it, Pareto front is asymmetric."
    ),
    'architect_ref': 'Design Decision 7 — gradient normalization',
    'expected': 'Single-property guidance is asymmetric; some properties dominate',
}

# --- Ablation 9: Constant Projection Ramp ---
ABLATIONS['constant_ramp'] = {
    'name': 'constant_ramp',
    'config_fn': lambda cfg: replace(cfg, projection=replace(
        cfg.projection, ramp_type='constant'
    )),
    'hypothesis': (
        "Ramping is necessary to avoid destroying guidance signal at high noise. "
        "Constant projection degrades property satisfaction."
    ),
    'architect_ref': 'Design Decision 5 — ramped manifold projection',
    'expected': 'Constant projection degrades property satisfaction at comparable validity',
}


# =============================================================================
# Evaluation Functions
# =============================================================================

def compute_metrics_on_samples(samples, cfg):
    """Compute simple evaluation metrics without requiring RDKit.

    Returns a dict of proxy metrics that can be computed from tensors alone.
    """
    metrics = {}
    B = samples['nodes'].shape[0]
    mask = samples['mask']

    # One-hot validity: are samples properly one-hot?
    node_sum = samples['nodes'].sum(dim=-1)
    oh_error = (node_sum - mask.float()).abs().sum().item()
    metrics['one_hot_violations'] = oh_error / B

    # Proportion of non-NONE bonds (bond type index > 0) as a proxy for graph density
    edge_not_none = (samples['edges'][..., 1:].sum(dim=-1) > 0).float()
    edge_mask = (mask.unsqueeze(-1) * mask.unsqueeze(-2))
    edge_density = (edge_not_none * edge_mask).sum(dim=(1, 2)) / edge_mask.sum(dim=(1, 2)).clamp(min=1)
    metrics['edge_density_mean'] = edge_density.mean().item()
    metrics['edge_density_std'] = edge_density.std().item()

    # Atom type diversity (entropy of atom type distribution)
    atom_counts = samples['nodes'][..., :cfg.graph.num_atom_types].sum(dim=1)  # (B, num_atom_types)
    atom_probs = atom_counts / atom_counts.sum(dim=-1, keepdim=True).clamp(min=1)
    entropy = -(atom_probs * atom_probs.clamp(min=1e-10).log()).sum(dim=-1)
    metrics['atom_entropy_mean'] = entropy.mean().item()
    max_entropy = math.log(cfg.graph.num_atom_types)
    metrics['atom_entropy_fraction'] = (entropy.mean().item() / max_entropy)

    return metrics


def evaluate_unconditional(model, cfg, device):
    """Evaluate unconditional sampling."""
    B = cfg.eval.num_samples_unconditional
    start = time.time()
    samples = model.sample(B, device, mode='unconditional')
    elapsed = time.time() - start

    metrics = compute_metrics_on_samples(samples, cfg)
    metrics['sampling_time'] = elapsed
    metrics['samples_per_sec'] = B / max(elapsed, 1e-6)

    return metrics


def evaluate_guided(model, cfg, device, mode='guided_projected'):
    """Evaluate guided sampling."""
    B = cfg.eval.num_samples_id
    start = time.time()
    samples = model.sample(B, device, mode=mode)
    elapsed = time.time() - start

    metrics = compute_metrics_on_samples(samples, cfg)
    metrics['sampling_time'] = elapsed
    metrics['samples_per_sec'] = B / max(elapsed, 1e-6)

    return metrics


# =============================================================================
# Ablation Runner
# =============================================================================

def run_ablation(name: str, ablation_cfg: FullModelConfig, device: torch.device,
                 fast: bool = False) -> Dict:
    """Run a single ablation: instantiate model, sample, evaluate.

    Args:
        name: ablation identifier
        ablation_cfg: modified config
        device: torch device
        fast: if True, use minimal sample sizes
    Returns:
        dict with ablation results
    """
    print(f"\n{'=' * 60}")
    print(f"  Ablation: {name}")
    print(f"{'=' * 60}")

    # Adjust eval config for fast mode
    if fast:
        ablation_cfg = replace(ablation_cfg, eval=replace(
            ablation_cfg.eval,
            num_samples_id=10,
            num_samples_ood=5,
            num_samples_unconditional=10,
        ))

    # Instantiate model
    model = FullModel(ablation_cfg).to(device)
    model.eval()

    # Count parameters
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    results = {
        'name': name,
        'config': {
            'sampling_steps': ablation_cfg.backbone.sampling_steps,
            'predictor_enabled': ablation_cfg.predictor.enabled,
            'predictor_arch': ablation_cfg.predictor.architecture,
            'projection_enabled': ablation_cfg.projection.enabled,
            'projection_ramp': ablation_cfg.projection.ramp_type,
            'composition': ablation_cfg.composer.composition,
            'normalize_gradients': ablation_cfg.composer.normalize_gradients,
        },
        'params': params,
        'trainable': trainable,
    }

    # Run unconditional evaluation
    unconditional_metrics = evaluate_unconditional(model, ablation_cfg, device)
    results['unconditional'] = unconditional_metrics
    print(f"  Unconditional: entropy_frac={unconditional_metrics['atom_entropy_fraction']:.3f}, "
          f"edge_density={unconditional_metrics['edge_density_mean']:.3f}")

    # Run guided evaluation (if predictor enabled)
    if ablation_cfg.predictor.enabled:
        guided_metrics = evaluate_guided(model, ablation_cfg, device, mode='guided_projected')
        results['guided_projected'] = guided_metrics
        print(f"  Guided+Projected: entropy_frac={guided_metrics['atom_entropy_fraction']:.3f}, "
              f"edge_density={guided_metrics['edge_density_mean']:.3f}")
    else:
        # Without predictor, skip guided evaluation
        pass

    return results


def run_all_ablations(ablations_to_run: Optional[List[str]] = None,
                      fast: bool = False, device_str: str = 'auto') -> Dict:
    """Run selected (or all) ablations and return results dict.

    Args:
        ablations_to_run: list of ablation keys, or None for all
        fast: if True, use minimal samples
        device_str: 'auto', 'cuda', or 'cpu'
    Returns:
        dict mapping ablation name → results
    """
    if device_str == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)

    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    baseline_cfg = get_baseline_config()

    # Determine which ablations to run
    keys = ablations_to_run if ablations_to_run else list(ABLATIONS.keys())

    results = {}
    for key in keys:
        if key not in ABLATIONS:
            print(f"[WARN] Unknown ablation: {key}. Skipping.")
            continue

        ablation = ABLATIONS[key]
        ablation_cfg = ablation['config_fn'](copy.deepcopy(baseline_cfg))

        result = run_ablation(key, ablation_cfg, device, fast=fast)
        result['hypothesis'] = ablation['hypothesis']
        result['architect_ref'] = ablation.get('architect_ref', '')
        result['expected'] = ablation.get('expected', '')
        results[key] = result

    # Also run baseline
    print(f"\n{'=' * 60}")
    print(f"  Baseline (all enabled)")
    print(f"{'=' * 60}")
    baseline_result = run_ablation('baseline', baseline_cfg, device, fast=fast)
    baseline_result['hypothesis'] = 'Baseline — all components enabled'
    results['baseline'] = baseline_result

    return results


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Run ablation experiments for manifold-preserving guided flow matching')
    parser.add_argument('--ablation', type=str, default=None,
                        help='Run specific ablation or group (default: all)')
    parser.add_argument('--fast', action='store_true', default=True,
                        help='Use minimal samples for quick testing')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: auto, cuda, cpu')
    parser.add_argument('--output-dir', type=str, default='./outputs',
                        help='Output directory for results')
    parser.add_argument('--dry-run', action='store_true',
                        help='List ablations without running')

    args = parser.parse_args()

    # Determine which ablations to run
    if args.ablation:
        # Single ablation or comma-separated list
        ablations = [a.strip() for a in args.ablation.split(',')]
    else:
        ablations = None

    if args.dry_run:
        print("Available ablations:")
        for key, ab in ABLATIONS.items():
            print(f"  {key}: {ab['hypothesis'][:80]}...")
        print(f"\n  baseline: all components enabled")
        return

    # Run
    results = run_all_ablations(
        ablations_to_run=ablations,
        fast=args.fast,
        device_str=args.device,
    )

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = os.path.join(args.output_dir, f'ablations_{timestamp}.json')

    # Convert non-serializable types
    def serialize(obj):
        if isinstance(obj, (torch.Tensor,)):
            return obj.item() if obj.numel() == 1 else obj.tolist()
        return str(obj)

    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=serialize)

    print(f"\n{'=' * 60}")
    print(f"  Results saved to: {out_path}")
    print(f"{'=' * 60}")

    # Print summary table
    print(f"\n{'Ablation':<25} {'Uncond Entropy':<18} {'Guided Entropy':<18}")
    print(f"{'-' * 25} {'-' * 18} {'-' * 18}")
    for name, result in results.items():
        uncond_frac = result.get('unconditional', {}).get('atom_entropy_fraction', 0)
        guided_frac = result.get('guided_projected', {}).get('atom_entropy_fraction', 0)
        uncond_str = f"{uncond_frac:.3f}" if uncond_frac else "N/A"
        guided_str = f"{guided_frac:.3f}" if guided_frac else "N/A"
        print(f"{name:<25} {uncond_str:<18} {guided_str:<18}")


if __name__ == '__main__':
    main()
