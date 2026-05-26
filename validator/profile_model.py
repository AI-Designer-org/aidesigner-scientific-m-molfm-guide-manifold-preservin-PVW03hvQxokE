#!/usr/bin/env python3
# =============================================================================
# Profiling Script — Memory, FLOPs, and Latency for the Full Model
# =============================================================================
#
# Uses torch.profiler to profile forward and training passes, reporting:
#   - Memory usage (per-operator and total)
#   - Self CPU / CUDA time
#   - Estimated FLOPs
#
# Usage:
#   python profile_model.py                         # default: forward mode
#   python profile_model.py --mode train            # forward + backward
#   python profile_model.py --profile-memory        # track memory (slower)
#   python profile_model.py --iterations 20         # more iterations
#   python profile_model.py --output profiler_out   # save trace
#
# Reference:
#   - Forward pass: ~2 × params FLOPs (inference)
#   - Training pass: ~6 × params FLOPs (fwd + bwd) — Kaplan et al.
# =============================================================================

import argparse
import math
import time

import torch
import torch.nn.functional as F

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'coder'))

from config import (
    FullModelConfig, GraphConfig, DeFoGConfig,
    PropertyPredictorConfig, ManifoldProjectionConfig,
    GuidanceComposerConfig, EvalConfig,
)
from backbone import DeFoGDenoiser
from flow_matching import DiscreteFlowNoisingProcess, flow_matching_loss
from model import FullModel


def get_profile_config() -> FullModelConfig:
    """Full-size config for realistic profiling results."""
    return FullModelConfig(
        graph=GraphConfig(
            atom_types=('C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I', 'B'),
            bond_types=('NONE', 'SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC'),
            max_atoms=64,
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
        ),
        predictor=PropertyPredictorConfig(
            enabled=True,
            architecture='mlp_on_backbone',
            d_hidden=128,
            n_layers=3,
            properties=('qed', 'sa', 'logp'),
        ),
        projection=ManifoldProjectionConfig(
            enabled=True,
            enforce_valence=True,
            enforce_ring_strain=True,
            enforce_sanity=True,
            enforce_charge_neutrality=True,
        ),
        composer=GuidanceComposerConfig(
            enabled=True,
            composition='weighted_sum',
            normalize_gradients=True,
        ),
        eval=EvalConfig(dataset='MOSES', split='random', ood_eval=False),
    )


def build_sample_input(cfg, device, B=4, N=64):
    """Build a clean graph and noised version for profiling."""
    graph = cfg.graph
    F_node = graph.num_node_feats
    F_edge = graph.num_edge_feats

    # Clean one-hot graph
    node_oh = F.one_hot(
        torch.randint(0, F_node, (B, N), device=device), F_node
    ).float()
    edge_oh = F.one_hot(
        torch.randint(0, F_edge, (B, N, N), device=device), F_edge
    ).float()
    mask = torch.ones(B, N, dtype=torch.bool, device=device)
    node_oh = node_oh * mask.unsqueeze(-1)
    edge_mask = (mask.unsqueeze(-1) * mask.unsqueeze(-2)).unsqueeze(-1)
    edge_oh = edge_oh * edge_mask

    clean_graph = {'nodes': node_oh, 'edges': edge_oh, 'mask': mask}

    # Noised version
    noising = DiscreteFlowNoisingProcess(cfg.backbone)
    t = torch.rand(B, device=device)
    noised = noising.noise_graph(clean_graph, t)

    return clean_graph, noised, t


def run_profile_forward(backbone, noised, t, mask):
    """Run backbone forward pass."""
    return backbone(
        node_feats=noised['nodes'],
        edge_feats=noised['edges'],
        t=t,
        mask=mask,
        use_checkpoint=False,
    )


def run_profile_train(backbone, noised, clean, t, mask, backbone_cfg):
    """Run one training step: forward + loss + backward."""
    logits = backbone(
        node_feats=noised['nodes'],
        edge_feats=noised['edges'],
        t=t,
        mask=mask,
        use_checkpoint=False,
    )
    loss, _ = flow_matching_loss(logits, clean, mask, backbone_cfg)
    loss.backward()
    return loss


def main():
    parser = argparse.ArgumentParser(description='Profile the molecular graph flow matching model')
    parser.add_argument('--mode', type=str, default='forward',
                        choices=['forward', 'train', 'guided_sampling'],
                        help='Profiling mode')
    parser.add_argument('--profile-memory', action='store_true', default=False,
                        help='Track memory per operator (slower, higher overhead)')
    parser.add_argument('--iterations', type=int, default=10,
                        help='Number of profiling iterations')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size for profiling inputs')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disable CUDA even if available')
    parser.add_argument('--output', type=str, default=None,
                        help='Save profiler trace to output file')
    args = parser.parse_args()

    # Device setup
    use_cuda = torch.cuda.is_available() and not args.no_cuda
    device = torch.device('cuda' if use_cuda else 'cpu')
    if use_cuda:
        print(f"CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("Running on CPU")

    # Config and model
    cfg = get_profile_config()
    print(f"Model config: d_model={cfg.backbone.d_model}, "
          f"n_layers={cfg.backbone.n_layers}, "
          f"n_heads={cfg.backbone.n_heads}")

    # Build model and sample input
    if args.mode == 'guided_sampling':
        model = FullModel(cfg).to(device)
        model.eval()
        B = args.batch_size

        print(f"\nProfiling guided sampling ({args.iterations} iterations, B={B})...")

        # Warmup
        with torch.no_grad():
            for _ in range(3):
                _ = model.sample(B, device, mode='guided_projected')

        # Timed execution
        start = time.time()
        for _ in range(args.iterations):
            with torch.no_grad():
                samples = model.sample(B, device, mode='guided_projected')
        elapsed = time.time() - start

        avg_time = elapsed / args.iterations
        molecules_per_sec = B / avg_time
        print(f"  Avg sampling time: {avg_time * 1000:.1f} ms per batch of {B}")
        print(f"  Molecules per second: {molecules_per_sec:.1f}")
        print(f"  Time per molecule: {avg_time / B * 1000:.1f} ms")

        # Parameter & FLOPs summary
        total_params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        flop_estimate = 2 * total_params * cfg.backbone.sampling_steps / 1e9  # GFLOPs per sample

        print(f"\n  Total params: {total_params:,}")
        print(f"  Trainable:    {trainable:,}")
        print(f"  Est. inference FLOPs (all steps): {flop_estimate:.1f} GFLOPs")
        print(f"  Memory (model): {total_params * 4 / 1024**2:.1f} MB (fp32)")

        return

    # ---- Non-sampling profiling (backbone forward/train) ----
    backbone = DeFoGDenoiser(cfg.backbone).to(device)
    B = args.batch_size
    N = cfg.graph.max_atoms

    clean, noised, t = build_sample_input(cfg, device, B=B, N=N)
    mask = clean['mask']

    print(f"\nInput shapes:")
    print(f"  nodes: ({B}, {N}, {cfg.graph.num_node_feats})")
    print(f"  edges: ({B}, {N}, {N}, {cfg.graph.num_edge_feats})")

    if args.mode == 'train':
        backbone.train()
        print(f"Mode: TRAIN (forward + loss + backward)")
    else:
        backbone.eval()
        print(f"Mode: FORWARD (inference)")

    # Warmup
    print(f"\nWarming up ({args.iterations} iterations)...")
    for _ in range(min(args.iterations, 5)):
        if args.mode == 'train':
            backbone.zero_grad()
            _ = run_profile_train(backbone, noised, clean, t, mask, cfg.backbone)
        else:
            with torch.no_grad():
                _ = run_profile_forward(backbone, noised, t, mask)

    # Profiling
    from torch.profiler import profile, record_function, ProfilerActivity

    activities = [ProfilerActivity.CPU]
    if use_cuda:
        activities.append(ProfilerActivity.CUDA)

    sort_key = "self_cuda_time_total" if use_cuda else "self_cpu_time_total"
    profile_memory = args.profile_memory

    print(f"\nRunning profiler ({args.iterations} iterations, "
          f"memory={'yes' if profile_memory else 'no'})...")

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=profile_memory,
        with_stack=True,
    ) as prof:
        for iter_idx in range(args.iterations):
            with record_function(f"iteration_{args.mode}_{iter_idx}"):
                if args.mode == 'train':
                    backbone.zero_grad()
                    loss = run_profile_train(backbone, noised, clean, t, mask, cfg.backbone)
                else:
                    with torch.no_grad():
                        out = run_profile_forward(backbone, noised, t, mask)

    # Summary
    print(f"\n{'=' * 80}")
    print(f"  Profiler Results — mode={args.mode}, batch_size={B}")
    print(f"{'=' * 80}")

    # Top operators by time/memory
    print(prof.key_averages().table(sort_by=sort_key, row_limit=15))

    # Save trace
    if args.output:
        trace_path = f"{args.output}_trace.json"
        prof.export_chrome_trace(trace_path)
        print(f"\nChrome trace saved to: {trace_path}")
        print(f"  View at: chrome://tracing")

    # Parameter & FLOPs summary
    total_params = sum(p.numel() for p in backbone.parameters())
    trainable_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)

    if args.mode == 'train':
        mult = 6  # fwd + bwd (Kaplan et al.)
    else:
        mult = 2  # fwd only

    flop_estimate = mult * total_params / 1e9

    print(f"\n{'=' * 80}")
    print(f"  Summary")
    print(f"{'=' * 80}")
    print(f"  Total params:   {total_params:,}")
    print(f"  Trainable:      {trainable_params:,}")
    print(f"  Est. {args.mode} FLOPs:  {flop_estimate:.2f} GFLOPs ({mult}× params)")
    print(f"  Memory (fp32):  {total_params * 4 / 1024**2:.1f} MB")
    print(f"  Memory (bf16):  {total_params * 2 / 1024**2:.1f} MB")

    # If CUDA, also show CUDA memory
    if use_cuda:
        print(f"  CUDA mem (reserved): {torch.cuda.memory_reserved(device) / 1024**2:.0f} MB")
        print(f"  CUDA mem (allocated): {torch.cuda.memory_allocated(device) / 1024**2:.0f} MB")

    # Full model profile (if train mode, include predictor)
    if args.mode == 'train':
        full_model = FullModel(cfg).to(device)
        full_model.train_backbone()
        total = sum(p.numel() for p in full_model.parameters())
        trainable = sum(p.numel() for p in full_model.parameters() if p.requires_grad)
        print(f"\n  Full model (backbone + predictor):")
        print(f"    Total params:  {total:,}")
        print(f"    Trainable:     {trainable:,}")
        print(f"    Est. train FLOPs: {6 * total / 1e9:.2f} GFLOPs")


if __name__ == '__main__':
    main()
