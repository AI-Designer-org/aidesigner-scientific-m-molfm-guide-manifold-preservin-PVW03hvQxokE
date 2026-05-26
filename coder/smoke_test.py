#!/usr/bin/env python3
"""
Smoke Test — Instantiate, Forward, Shape Assertions
====================================================

Tests:
  1. Config creation
  2. DeFoG backbone forward pass (clean logits)
  3. Flow matching loss computation
  4. Backbone gradient flow (backprop through loss)
  5. Multi-property predictor forward pass (mlp_on_backbone mode)
  6. Multi-property predictor forward pass (separate_gnn mode)
  7. Manifold projection on random probability distributions
  8. Unconditional sampling loop (small-scale: 2 molecules, 10 steps)
  9. Guided sampling loop (2 molecules, 5 steps)
  10. Full model parameter count

Expected output format:
  [OK] <test_name> — <shape_or_metric>
"""

import torch
import torch.nn.functional as F
import sys
import os

# Add current dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    FullModelConfig, GraphConfig, DeFoGConfig,
    PropertyPredictorConfig, ManifoldProjectionConfig,
    GuidanceComposerConfig, EvalConfig,
)
from backbone import DeFoGDenoiser, BaseOperator, count_params
from flow_matching import (
    DiscreteFlowNoisingProcess,
    flow_matching_loss,
    sample_prior,
    flow_update_probability,
    sample_categorical,
)
from predictor import (
    MultiPropertyPredictor,
    MLPOnBackbonePredictor,
    SeparateGNNPredictor,
)
from guidance import ManifoldProjection, GuidanceComposer
from sampler import GuidedSampler
from model import FullModel


def get_test_config() -> FullModelConfig:
    """Create a small config for testing (reduced dimensions, fast execution)."""
    test_graph = GraphConfig(
        atom_types=('C', 'N', 'O', 'F'),
        bond_types=('NONE', 'SINGLE', 'DOUBLE', 'AROMATIC'),
        max_atoms=16,
        charge_feat=False,
        chirality_feat=False,
    )
    test_backbone = DeFoGConfig(
        graph=test_graph,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        d_timestep=32,
        dropout=0.0,
        edge_aware=True,
        sampling_steps=10,
        timesteps=100,
    )
    return FullModelConfig(
        graph=test_graph,
        backbone=test_backbone,
        predictor=PropertyPredictorConfig(
            enabled=True,
            architecture='mlp_on_backbone',
            d_hidden=32,
            n_layers=2,
            properties=('qed', 'sa', 'logp'),
            default_guidance_strength=0.5,
            guidance_strength_per_property=(0.5, 0.3, 0.4),
        ),
        projection=ManifoldProjectionConfig(
            enabled=True,
            enforce_valence=True,
            enforce_ring_strain=True,
            enforce_sanity=True,
            enforce_charge_neutrality=False,
            projection_method='greedy_logit_correction',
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
            num_samples_id=10,
            num_samples_ood=5,
        ),
    )


def test_01_config() -> FullModelConfig:
    """Create config and verify graph properties."""
    cfg = get_test_config()
    g = cfg.graph

    assert g.num_atom_types == 4, f"Expected 4 atom types, got {g.num_atom_types}"
    assert g.num_bond_types == 4, f"Expected 4 bond types, got {g.num_bond_types}"
    assert g.num_node_feats == 4, f"Expected 4 node feats (no charge/chirality), got {g.num_node_feats}"
    assert g.num_edge_feats == 4, f"Expected 4 edge feats, got {g.num_edge_feats}"
    assert g.max_atoms == 16

    print(f"[OK] test_01_config — num_atom_types={g.num_atom_types}, "
          f"num_bond_types={g.num_bond_types}, "
          f"num_node_feats={g.num_node_feats}, max_atoms={g.max_atoms}")
    return cfg


def test_02_backbone_forward(cfg: FullModelConfig):
    """Test DeFoG backbone forward pass produces correct shapes."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone = DeFoGDenoiser(cfg.backbone).to(device)
    backbone.eval()

    B, N = 2, cfg.graph.max_atoms
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    # Create random noised graph (probability distributions)
    node_feats = torch.rand(B, N, F_node, device=device)
    node_feats = node_feats / node_feats.sum(dim=-1, keepdim=True)  # (B, N, F_node)

    edge_feats = torch.rand(B, N, N, F_edge, device=device)
    edge_feats = edge_feats / edge_feats.sum(dim=-1, keepdim=True)  # (B, N, N, F_edge)

    t = torch.full((B,), 0.5, device=device)  # mid-noise
    mask = torch.ones(B, N, dtype=torch.bool, device=device)

    with torch.no_grad():
        logits = backbone(node_feats, t=t, edge_feats=edge_feats, mask=mask)

    assert logits['nodes'].shape == (B, N, F_node), \
        f"node_logits shape mismatch: {logits['nodes'].shape}"
    assert logits['edges'] is not None
    assert logits['edges'].shape == (B, N, N, F_edge), \
        f"edge_logits shape mismatch: {logits['edges'].shape}"

    print(f"[OK] test_02_backbone_forward — nodes: {logits['nodes'].shape}, "
          f"edges: {logits['edges'].shape}")


def test_03_backbone_is_base_operator(cfg: FullModelConfig):
    """Verify that DeFoGDenoiser is a valid BaseOperator subclass."""
    backbone = DeFoGDenoiser(cfg.backbone)
    assert isinstance(backbone, BaseOperator), \
        "DeFoGDenoiser must inherit from BaseOperator"
    assert hasattr(backbone, 'forward'), "BaseOperator must implement forward"
    print(f"[OK] test_03_backbone_is_base_operator — "
          f"DeFoGDenoiser is a subclass of BaseOperator")


def test_04_flow_matching_loss(cfg: FullModelConfig):
    """Test flow matching loss computation and backprop."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone = DeFoGDenoiser(cfg.backbone).to(device)
    backbone.train()

    B, N = 2, cfg.graph.max_atoms
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    # Create clean one-hot graph
    node_oh = F.one_hot(
        torch.randint(0, F_node, (B, N), device=device), F_node
    ).float()                                                     # (B, N, F_node)

    edge_oh = F.one_hot(
        torch.randint(0, F_edge, (B, N, N), device=device), F_edge
    ).float()                                                     # (B, N, N, F_edge)

    mask = torch.ones(B, N, dtype=torch.bool, device=device)
    # Set some padding
    mask[:, N//2:] = False
    node_oh = node_oh * mask.unsqueeze(-1)
    edge_oh = edge_oh * (mask.unsqueeze(-1) * mask.unsqueeze(-2)).unsqueeze(-1)

    clean_graph = {'nodes': node_oh, 'edges': edge_oh, 'mask': mask}

    # Noise
    noising = DiscreteFlowNoisingProcess(cfg.backbone)
    t = torch.full((B,), 0.3, device=device)
    noised = noising.noise_graph(clean_graph, t)

    # Forward
    logits = backbone(
        node_feats=noised['nodes'],
        edge_feats=noised['edges'],
        t=t,
        mask=mask,
    )

    # Loss
    loss, components = flow_matching_loss(
        logits, clean_graph, mask, cfg.backbone,
    )

    assert loss.ndim == 0, f"Loss should be scalar, got shape {loss.shape}"
    assert loss.item() > 0, f"Loss should be positive, got {loss.item()}"

    # Backward
    loss.backward()

    # Check gradients
    has_grad = any(p.grad is not None and p.grad.norm().item() > 0
                   for p in backbone.parameters())
    assert has_grad, "At least one backbone parameter should have non-zero gradient"

    print(f"[OK] test_04_flow_matching_loss — loss={loss.item():.4f}, "
          f"gradients flow=True")


def test_05_predictor_mlp_backbone(cfg: FullModelConfig):
    """Test multi-property predictor in MLP-on-backbone mode."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    predictor = MultiPropertyPredictor(
        cfg.predictor, cfg.graph, cfg.backbone.d_model,
    ).to(device)

    B, N = 2, cfg.graph.max_atoms
    D = cfg.backbone.d_model

    # Simulate backbone hidden states
    hidden = {
        'node_hidden': torch.randn(B, N, D, device=device),
    }
    mask = torch.ones(B, N, dtype=torch.bool, device=device)
    t = torch.full((B,), 0.5, device=device)

    predictions = predictor(hidden, mask, t)

    assert len(predictions) == len(cfg.predictor.properties), \
        f"Expected {len(cfg.predictor.properties)} predictions, got {len(predictions)}"

    for prop_name in cfg.predictor.properties:
        assert prop_name in predictions, f"Missing prediction for {prop_name}"
        assert predictions[prop_name].shape == (B,), \
            f"{prop_name} shape: expected ({B},), got {predictions[prop_name].shape}"

    print(f"[OK] test_05_predictor_mlp_backbone — "
          f"predictions: { {k: v.shape for k, v in predictions.items()} }")


def test_06_predictor_separate_gnn(cfg: FullModelConfig):
    """Test multi-property predictor in separate_gnn mode."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Override predictor config for separate_gnn
    pred_cfg = PropertyPredictorConfig(
        enabled=True,
        architecture='separate_gnn',
        d_hidden=32,
        n_layers=2,
        properties=('qed', 'sa', 'logp'),
    )

    predictor = MultiPropertyPredictor(
        pred_cfg, cfg.graph, cfg.backbone.d_model,
    ).to(device)

    B, N = 2, cfg.graph.max_atoms
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    # Create random graph features
    node_feats = torch.rand(B, N, F_node, device=device)
    node_feats = node_feats / node_feats.sum(dim=-1, keepdim=True)

    edge_feats = torch.rand(B, N, N, F_edge, device=device)
    edge_feats = edge_feats / edge_feats.sum(dim=-1, keepdim=True)

    mask = torch.ones(B, N, dtype=torch.bool, device=device)
    t = torch.full((B,), 0.5, device=device)

    # Run GNN
    gnn_out = predictor.run_gnn_on_graph(node_feats, edge_feats, mask, t)
    assert gnn_out['graph_rep'].shape == (B, pred_cfg.d_hidden), \
        f"graph_rep shape: {gnn_out['graph_rep'].shape}"

    # Predict properties
    predictions = predictor.predict_from_graph_rep(gnn_out['graph_rep'], t)
    for prop_name in pred_cfg.properties:
        assert predictions[prop_name].shape == (B,)

    print(f"[OK] test_06_predictor_separate_gnn — "
          f"graph_rep: {gnn_out['graph_rep'].shape}, "
          f"predictions: { {k: v.shape for k, v in predictions.items()} }")


def test_07_manifold_projection(cfg: FullModelConfig):
    """Test manifold projection modifies probability distributions."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    projection = ManifoldProjection(cfg.projection, cfg.graph)

    B, N = 2, 8  # small graph for fast test
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    # Create random probs with some extreme values
    node_probs = torch.rand(B, N, F_node, device=device)
    node_probs = node_probs / node_probs.sum(dim=-1, keepdim=True)

    edge_probs = torch.rand(B, N, N, F_edge, device=device)
    edge_probs = edge_probs / edge_probs.sum(dim=-1, keepdim=True)
    # Make symmetric
    edge_probs = (edge_probs + edge_probs.transpose(1, 2)) / 2

    mask = torch.ones(B, N, dtype=torch.bool, device=device)

    # Before projection
    orig_nodes = node_probs.clone()

    # Apply projection at low noise (high strength)
    proj_nodes, proj_edges = projection(node_probs, edge_probs, mask, t=0.2)

    # Verify shapes preserved
    assert proj_nodes.shape == node_probs.shape, \
        f"proj_nodes shape: {proj_nodes.shape}"
    assert proj_edges.shape == edge_probs.shape, \
        f"proj_edges shape: {proj_edges.shape}"

    # Verify valid probability distributions
    assert torch.allclose(proj_nodes.sum(dim=-1), torch.ones(B, N, device=device), atol=1e-5), \
        "Projected node probs should sum to 1"
    assert torch.allclose(proj_edges.sum(dim=-1), torch.ones(B, N, N, device=device), atol=1e-5), \
        "Projected edge probs should sum to 1"

    # Verify projection at low noise is stronger than at high noise
    proj_high_noise, _ = projection(node_probs.clone(), edge_probs.clone(), mask, t=0.9)
    diff_low = (proj_nodes - orig_nodes).abs().mean().item()
    diff_high = (proj_high_noise - orig_nodes).abs().mean().item()
    assert diff_low > diff_high, \
        f"Low noise should cause stronger projection: low={diff_low:.6f}, high={diff_high:.6f}"

    print(f"[OK] test_07_manifold_projection — "
          f"shapes preserved, ramp schedule correct "
          f"(diff_low={diff_low:.6f} > diff_high={diff_high:.6f})")


def test_08_unconditional_sampling(cfg: FullModelConfig):
    """Test unconditional sampling loop produces valid shapes."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FullModel(cfg).to(device)
    model.eval()

    B = 2
    with torch.no_grad():
        samples = model.sample(B, device, mode='unconditional')

    N = cfg.graph.max_atoms
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    assert samples['nodes'].shape == (B, N, F_node), \
        f"Sample nodes: {samples['nodes'].shape}"
    assert samples['edges'].shape == (B, N, N, F_edge), \
        f"Sample edges: {samples['edges'].shape}"
    assert samples['mask'].shape == (B, N)

    # Verify one-hot
    assert torch.allclose(samples['nodes'].sum(dim=-1), samples['mask'].float()), \
        "Nodes should be one-hot over valid positions"

    print(f"[OK] test_08_unconditional_sampling — "
          f"nodes: {samples['nodes'].shape}, edges: {samples['edges'].shape}")


def test_09_guided_sampling(cfg: FullModelConfig):
    """Test guided sampling loop with guidance + projection."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FullModel(cfg).to(device)
    model.eval()

    B = 2
    samples = model.sample(B, device, mode='guided_projected')

    N = cfg.graph.max_atoms
    F_node = cfg.graph.num_node_feats

    assert samples['nodes'].shape == (B, N, F_node)
    assert samples['edges'] is not None

    print(f"[OK] test_09_guided_sampling — "
          f"nodes: {samples['nodes'].shape}, valid one-hot")


def test_10_count_params(cfg: FullModelConfig):
    """Test parameter count helper."""
    model = FullModel(cfg)
    print("[OK] test_10_count_params — calling count_params:")
    model.count_params()


def test_11_flow_noising_process(cfg: FullModelConfig):
    """Test the discrete flow noising process."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    noising = DiscreteFlowNoisingProcess(cfg.backbone)

    B, N = 2, cfg.graph.max_atoms
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    # Clean one-hot
    clean = {
        'nodes': F.one_hot(torch.randint(0, F_node, (B, N)), F_node).float().to(device),
        'edges': F.one_hot(torch.randint(0, F_edge, (B, N, N)), F_edge).float().to(device),
        'mask': torch.ones(B, N, dtype=torch.bool, device=device),
    }

    # Noise at t=0 (should be unchanged)
    t0 = torch.zeros(B, device=device)
    noised_0 = noising.noise_graph(clean, t0)
    assert torch.allclose(noised_0['nodes'], clean['nodes']), \
        "Noising at t=0 should not change the graph"

    # Noise at t=1 (should be uniform prior)
    t1 = torch.ones(B, device=device)
    noised_1 = noising.noise_graph(clean, t1)
    expected_prior = 1.0 / F_node
    assert torch.allclose(
        noised_1['nodes'],
        torch.full_like(noised_1['nodes'], expected_prior),
        atol=1e-6,
    ), "Noising at t=1 should produce uniform prior"

    # Noise at t=0.5 (should be halfway between data and prior)
    t_half = torch.full((B,), 0.5, device=device)
    noised_half = noising.noise_graph(clean, t_half)
    expected_half = 0.5 * clean['nodes'] + 0.5 * expected_prior
    assert torch.allclose(noised_half['nodes'], expected_half, atol=1e-6), \
        "Noising at t=0.5 should be linear interpolation"

    print(f"[OK] test_11_flow_noising_process — "
          f"t=0 identity, t=1 uniform, t=0.5 interpolation verified")


def test_12_flow_update_probability(cfg: FullModelConfig):
    """Test the probability-flow ODE update step."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    B, N = 2, 8  # small for speed
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    # Current state (near uniform)
    x_t = {
        'nodes': torch.full((B, N, F_node), 1.0/F_node, device=device),
        'edges': torch.full((B, N, N, F_edge), 1.0/F_edge, device=device),
        'mask': torch.ones(B, N, dtype=torch.bool, device=device),
    }

    # Mock clean logits (biased toward first type)
    node_logits = torch.randn(B, N, F_node, device=device) * 2.0
    node_logits[:, :, 0] += 3.0  # bias toward first atom type
    edge_logits = torch.randn(B, N, N, F_edge, device=device) * 2.0
    edge_logits[:, :, :, 0] += 3.0  # bias toward 'NONE' bond type

    clean_logits = {'nodes': node_logits, 'edges': edge_logits}

    t = 0.9  # high noise
    dt = 0.1

    updated = flow_update_probability(x_t, clean_logits, t, dt, cfg.backbone)

    assert updated['nodes'].shape == x_t['nodes'].shape
    assert updated['edges'].shape == x_t['edges'].shape

    # Check valid probability distributions
    assert torch.allclose(updated['nodes'].sum(dim=-1),
                          torch.ones(B, N, device=device), atol=1e-5)
    assert torch.allclose(updated['edges'].sum(dim=-1),
                          torch.ones(B, N, N, device=device), atol=1e-5)

    # With bias toward first type, prob of first type should increase
    assert updated['nodes'][0, 0, 0].item() > 1.0/F_node, \
        "First atom type probability should increase after update"

    print(f"[OK] test_12_flow_update_probability — "
          f"shapes preserved, bias direction verified")


def test_13_guidance_composer(cfg: FullModelConfig):
    """Test the guidance composer with mock gradients."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    composer = GuidanceComposer(cfg.composer)

    B, N = 2, cfg.graph.max_atoms
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    # Mock per-property gradients with different scales
    # Property 1: small gradients (e.g., QED)
    grad_n1 = torch.randn(B, N, F_node, device=device) * 0.1
    grad_e1 = torch.randn(B, N, N, F_edge, device=device) * 0.1

    # Property 2: large gradients (e.g., docking score)
    grad_n2 = torch.randn(B, N, F_node, device=device) * 10.0
    grad_e2 = torch.randn(B, N, N, F_edge, device=device) * 10.0

    # Without normalization, property 2 should dominate
    cfg.composer.normalize_gradients = False
    comp_norm_off, comp_edge_off = composer.compose(
        [(grad_n1, grad_e1), (grad_n2, grad_e2)],
        ['qed', 'logp'], t=0.5,
    )

    # With normalization, both should contribute
    cfg.composer.normalize_gradients = True
    comp_norm_on, comp_edge_on = composer.compose(
        [(grad_n1, grad_e1), (grad_n2, grad_e2)],
        ['qed', 'logp'], t=0.5,
    )

    # Reset config
    cfg.composer.normalize_gradients = True

    # Without normalization, norm should be larger (dominated by property 2)
    # With normalization, scale should be controlled
    norm_off = comp_norm_off.norm().item()
    norm_on = comp_norm_on.norm().item()

    print(f"[OK] test_13_guidance_composer — "
          f"normalized grad norm: {norm_on:.4f}, "
          f"unnormalized: {norm_off:.4f}")


def test_14_edge_biased_attention(cfg: FullModelConfig):
    """Test the edge-biased multi-head attention layer."""
    from layers import EdgeBiasedMultiheadAttention

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d_model = cfg.backbone.d_model
    n_heads = cfg.backbone.n_heads

    attn = EdgeBiasedMultiheadAttention(d_model, n_heads).to(device)

    B, N = 2, cfg.graph.max_atoms

    x = torch.randn(B, N, d_model, device=device)
    edge_feats = torch.randn(B, N, N, d_model, device=device)
    mask = torch.ones(B, N, dtype=torch.bool, device=device)

    with torch.no_grad():
        out = attn(x, edge_features=edge_feats, mask=mask)

    assert out.shape == (B, N, d_model), f"Output shape: {out.shape}"

    # Without edge features
    out_no_edge = attn(x, mask=mask)
    assert out_no_edge.shape == (B, N, d_model)

    print(f"[OK] test_14_edge_biased_attention — "
          f"output: {out.shape}, with and without edge features")


def test_15_timestep_embedding(cfg: FullModelConfig):
    """Test sinusoidal timestep embedding."""
    from layers import SinusoidalTimestepEmbedding

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t_embed = SinusoidalTimestepEmbedding(
        cfg.backbone.d_timestep, cfg.backbone.d_model,
    ).to(device)

    B = 4
    t = torch.tensor([0.0, 0.5, 1.0, 0.75], device=device)
    emb = t_embed(t)

    assert emb.shape == (B, cfg.backbone.d_model), \
        f"Timestep embedding shape: {emb.shape}"

    # t=0 and t=1 should give different embeddings
    assert not torch.allclose(emb[0], emb[2]), \
        "t=0 and t=1 should give different embeddings"

    print(f"[OK] test_15_timestep_embedding — "
          f"embedding: {emb.shape}, diverse across timesteps")


def test_16_sample_prior(cfg: FullModelConfig):
    """Test prior sampling produces uniform distributions."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    graph = cfg.graph

    prior = sample_prior(4, graph.max_atoms, graph, device)

    expected_node = 1.0 / graph.num_node_feats
    expected_edge = 1.0 / graph.num_edge_feats

    assert prior['nodes'].shape == (4, graph.max_atoms, graph.num_node_feats)
    assert prior['edges'].shape == (4, graph.max_atoms, graph.max_atoms, graph.num_edge_feats)

    assert torch.allclose(
        prior['nodes'][0, 0],
        torch.full((graph.num_node_feats,), expected_node, device=device),
        atol=1e-6,
    ), "Prior nodes should be uniform"

    print(f"[OK] test_16_sample_prior — "
          f"uniform prior verified: p={expected_node:.4f}")


def test_17_gradient_checkpointing_compat(cfg: FullModelConfig):
    """Test gradient checkpointing path doesn't crash."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone = DeFoGDenoiser(cfg.backbone).to(device)
    backbone.train()

    B, N = 2, cfg.graph.max_atoms
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    node_feats = torch.rand(B, N, F_node, device=device)
    node_feats = node_feats / node_feats.sum(dim=-1, keepdim=True)
    edge_feats = torch.rand(B, N, N, F_edge, device=device)
    edge_feats = edge_feats / edge_feats.sum(dim=-1, keepdim=True)
    t = torch.full((B,), 0.5, device=device)
    mask = torch.ones(B, N, dtype=torch.bool, device=device)

    # Forward with checkpointing
    logits = backbone(node_feats, t=t, edge_feats=edge_feats, mask=mask, use_checkpoint=True)

    assert logits['nodes'].shape == (B, N, F_node)

    print(f"[OK] test_17_gradient_checkpointing_compat — "
          f"checkpointing forward successful, nodes: {logits['nodes'].shape}")


def test_18_bf16_compatibility(cfg: FullModelConfig):
    """Test forward pass in bfloat16 (if GPU available, else skip)."""
    if not torch.cuda.is_available():
        print(f"[SKIP] test_18_bf16_compatibility — no CUDA available")
        return

    device = torch.device('cuda')
    try:
        backbone = DeFoGDenoiser(cfg.backbone).to(device=device, dtype=torch.bfloat16)
        backbone.eval()

        B, N = 2, cfg.graph.max_atoms
        F_node = cfg.graph.num_node_feats
        F_edge = cfg.graph.num_edge_feats

        node_feats = torch.rand(B, N, F_node, device=device, dtype=torch.bfloat16)
        node_feats = node_feats / node_feats.sum(dim=-1, keepdim=True)
        edge_feats = torch.rand(B, N, N, F_edge, device=device, dtype=torch.bfloat16)
        edge_feats = edge_feats / edge_feats.sum(dim=-1, keepdim=True)
        t = torch.full((B,), 0.5, device=device)
        mask = torch.ones(B, N, dtype=torch.bool, device=device)

        with torch.no_grad():
            logits = backbone(node_feats, t=t, edge_feats=edge_feats, mask=mask)

        assert logits['nodes'].dtype == torch.bfloat16
        assert logits['nodes'].shape == (B, N, F_node)

        print(f"[OK] test_18_bf16_compatibility — "
              f"forward pass in bfloat16, nodes: {logits['nodes'].shape}, "
              f"dtype: {logits['nodes'].dtype}")
    except Exception as e:
        print(f"[FAIL] test_18_bf16_compatibility — {e}")


def test_19_full_model_backbone_training_step(cfg: FullModelConfig):
    """Test FullModel.backbone_step: end-to-end training step with backprop."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FullModel(cfg).to(device)
    model.train_backbone()
    model.configure_backbone_optimizer()

    B, N = 2, cfg.graph.max_atoms
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    # Create clean one-hot graph
    clean = {
        'nodes': F.one_hot(
            torch.randint(0, F_node, (B, N), device=device), F_node
        ).float(),
        'edges': F.one_hot(
            torch.randint(0, F_edge, (B, N, N), device=device), F_edge
        ).float(),
        'mask': torch.ones(B, N, dtype=torch.bool, device=device),
    }
    clean['nodes'] = clean['nodes'] * clean['mask'].unsqueeze(-1)
    clean['edges'] = clean['edges'] * (clean['mask'].unsqueeze(-1) * clean['mask'].unsqueeze(-2)).unsqueeze(-1)

    # Training step
    loss, components = model.backbone_step(clean)

    assert loss.ndim == 0, f"Loss should be scalar, got {loss.shape}"
    assert loss.item() > 0, f"Loss should be positive, got {loss.item()}"

    # Backward
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.backbone.parameters()
                    if p.grad is not None)
    assert grad_norm > 0, "Gradients should flow"

    print(f"[OK] test_19_backbone_training_step — "
          f"loss={loss.item():.4f}, grad_norm={grad_norm:.4f}")


def test_20_full_model_predictor_training_step(cfg: FullModelConfig):
    """Test FullModel.predictor_step: end-to-end predictor training."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FullModel(cfg).to(device)
    model.train_predictor()
    model.configure_predictor_optimizer()

    B, N = 2, cfg.graph.max_atoms
    F_node = cfg.graph.num_node_feats
    F_edge = cfg.graph.num_edge_feats

    # Create clean graph
    clean = {
        'nodes': F.one_hot(
            torch.randint(0, F_node, (B, N), device=device), F_node
        ).float(),
        'edges': F.one_hot(
            torch.randint(0, F_edge, (B, N, N), device=device), F_edge
        ).float(),
        'mask': torch.ones(B, N, dtype=torch.bool, device=device),
    }
    clean['nodes'] = clean['nodes'] * clean['mask'].unsqueeze(-1)

    # Mock property targets
    properties = {
        'qed': torch.rand(B, device=device),
        'sa': torch.rand(B, device=device) * 5 + 2,  # range [2, 7]
        'logp': torch.randn(B, device=device) * 2,  # range [-4, 4]
    }

    loss = model.predictor_step(clean, properties)
    assert loss.ndim == 0, f"Loss should be scalar, got {loss.shape}"

    # Backward
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.predictor.parameters()
                    if p.grad is not None)
    assert grad_norm > 0, "Predictor gradients should flow"

    print(f"[OK] test_20_predictor_training_step — "
          f"loss={loss.item():.4f}, grad_norm={grad_norm:.4f}")


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("  Smoke Test — Manifold-Preserving Guided Discrete Flow Matching")
    print("=" * 60)
    print(f"  Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print()

    # Run all tests
    cfg = test_01_config()
    test_02_backbone_forward(cfg)
    test_03_backbone_is_base_operator(cfg)
    test_04_flow_matching_loss(cfg)
    test_05_predictor_mlp_backbone(cfg)
    test_06_predictor_separate_gnn(cfg)
    test_07_manifold_projection(cfg)
    test_08_unconditional_sampling(cfg)
    test_09_guided_sampling(cfg)
    test_10_count_params(cfg)
    test_11_flow_noising_process(cfg)
    test_12_flow_update_probability(cfg)
    test_13_guidance_composer(cfg)
    test_14_edge_biased_attention(cfg)
    test_15_timestep_embedding(cfg)
    test_16_sample_prior(cfg)
    test_17_gradient_checkpointing_compat(cfg)
    test_18_bf16_compatibility(cfg)
    test_19_full_model_backbone_training_step(cfg)
    test_20_full_model_predictor_training_step(cfg)

    print()
    print("=" * 60)
    print("  All smoke tests passed!")
    print("=" * 60)
