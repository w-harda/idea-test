"""Pure-CPU unit & integration tests for GH-PushPull-Smooth-Aug-v1 (no CUDA)."""
from dataclasses import asdict
import json
import sys
from pathlib import Path
import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "prototypes/attribute_image_generator_v2_20261014"))

from condition_schema import build as build_condition
from image_only_generator import ImageOnlyGenerator
from tbps.artifacts import ArtifactError, ArtifactStore, FileRef, digest, json_bytes, sha_file
from tbps.alternating.formal_state import tensor_bytes
from tbps.alternating.parents import cpu_restore_only, no_optimizer_steps
from tbps.alternating.state import tree_sha
from tbps.augmented_attraction.objectives import ProfileKL, Settings, scalars
from tbps.augmented_attraction.views import ViewSettings, apply_views, recipe
from tbps.augmented_smooth.audit_math import audit_attraction, audit_view_bank
from tbps.augmented_smooth.generator import (
    BlurDownsample2d,
    ChannelSpatialRMSNorm2d,
    GaussianOutputBlur2d,
    SmoothImageGeneratorV2,
    SpectralCappedConv2d,
    build_generator,
)
from tbps.augmented_smooth.multiview_training import train_single_sample
from tbps.augmented_smooth.settings import SmoothSettings
from tbps.augmented_smooth.smooth_loss import grad_l2_terms, recompute_grad_l2_cpu
from tbps.augmented_smooth.store import FreshJournal, prune_owned, read_ledger


def test_smooth_settings_validation():
    s = SmoothSettings()
    assert s.record()["output_blur_kernel"] == 7 and s.record()["grad_l2_weight"] == 0.02
    assert SmoothSettings.from_dict(s.record()) == s
    with pytest.raises(ArtifactError):
        SmoothSettings(output_blur_kernel=4)
    with pytest.raises(ArtifactError):
        SmoothSettings(grad_l2_weight=-0.1)


def test_generator_budget_determinism_blur_and_gradients():
    torch.manual_seed(7)
    base = ImageOnlyGenerator(width=16, blocks=2)
    torch.manual_seed(42)
    g_blur = build_generator(base, SmoothSettings())
    torch.manual_seed(42)
    g_noblur = build_generator(base, SmoothSettings(output_blur_kernel=0))
    assert not torch.cuda.is_initialized()
    sha_train = tree_sha(g_blur.state_dict())
    g_blur.eval()
    assert tree_sha(g_blur.state_dict()) == sha_train
    g_blur.train()

    x = torch.rand(2, 3, 96, 64)
    d_blur = g_blur(x)
    d_noblur = g_noblur(x)
    assert d_blur.shape == x.shape and torch.isfinite(d_blur).all()
    assert float(d_blur.detach().abs().max()) <= 8.0 / 255.0 + 1e-7
    assert torch.equal(d_blur, g_blur(x))

    # Output Gaussian blur reduces spatial high-frequency gradient energy on random inputs
    assert float(grad_l2_terms(x, (x + d_blur).clamp(0, 1), SmoothSettings())["grad_l2_raw"]) < float(
        grad_l2_terms(x, (x + d_noblur).clamp(0, 1), SmoothSettings())["grad_l2_raw"]
    )

    # Constant flat region should remain smooth without InstNorm zero-mean splitting explosions
    flat = torch.full((1, 3, 64, 48), 0.5)
    d_flat = g_blur(flat)
    assert float(grad_l2_terms(flat, (flat + d_flat).clamp(0, 1), SmoothSettings())["tv_l1_levels"]) < 0.05

    # Non-zero gradients flow cleanly through output Gaussian blur and RMS norm
    d_blur.square().mean().backward()
    grads = [p.grad for p in g_blur.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0 for g in grads)


def test_spectral_capped_conv_and_antialias_downsample():
    conv = SpectralCappedConv2d(8, 8, kernel_size=3, padding=1)
    with torch.no_grad():
        conv.weight.mul_(25.0)
    w_eff = conv._effective_weight().reshape(8, -1)
    sigma = float(torch.linalg.matrix_norm(w_eff, ord=2))
    assert sigma <= 1.005

    ds = BlurDownsample2d(3)
    x = torch.rand(1, 3, 32, 24)
    y = ds(x)
    assert y.shape == (1, 3, 16, 12) and torch.isfinite(y).all()

    blur = GaussianOutputBlur2d(kernel_size=7, sigma=1.5)
    z = torch.full((1, 3, 32, 24), 0.999)
    assert torch.allclose(blur(z), z, atol=1e-6)


def test_grad_l2_loss_matches_fp64_cpu_recomputation():
    torch.manual_seed(11)
    orig = torch.rand(3, 3, 48, 32)
    adv = (orig + (torch.rand_like(orig) * 2 - 1) * (8.0 / 255.0)).clamp(0, 1)
    s = SmoothSettings(grad_l2_weight=0.02)
    t = grad_l2_terms(orig, adv, s)
    c = recompute_grad_l2_cpu(orig, adv, s)
    assert abs(float(t["grad_l2_raw"]) - c["grad_l2_raw"]) < 1e-6
    assert abs(float(t["grad_l2_weighted"]) - c["grad_l2_weighted"]) < 1e-7
    assert abs(float(t["tv_l1_levels"]) - c["tv_l1_levels"]) < 1e-5
    assert abs(float(t["mae_rgb_levels"]) - c["mae_rgb_levels"]) < 1e-5


class _TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("proj", torch.randn(3, 512))

    def forward(self, x):
        return F.normalize(x.mean((2, 3)) @ self.proj, dim=1)


def test_three_view_k_plus_one_kl_training_and_audit_math():
    torch.manual_seed(12)
    s = SmoothSettings()
    g = build_generator(ImageOnlyGenerator(width=8, blocks=1), s)
    opt = torch.optim.Adam(g.parameters(), lr=2e-4, betas=(0.5, 0.999))
    enc = _TinyEncoder().eval().requires_grad_(False)

    anchors = F.normalize(torch.randn(8, 512), dim=1)
    cfg = asdict(Settings())

    views = torch.rand(3, 3, 64, 48)
    with torch.no_grad():
        clean_feats = enc(views).detach().clone()
    anchors[0] = clean_feats[0]
    profile = ProfileKL(anchors, Settings())

    z_t = F.normalize(torch.randn(512), dim=0)
    jvps = F.normalize(torch.randn(2, 512), dim=1)
    sample_id = {
        "row_id": "cuhk:1:0", "image_rel_path": "cam/a.jpg", "caption_index": 0,
        "split": "train", "role": "train", "pid": 1, "caption": "a person",
    }
    cond = build_condition(sample_id, ["a0", "a1"], [0.5, 0.4], [0.5 / 0.9, 0.4 / 0.9], jvps, z_t)

    obs_events = []
    out = train_single_sample(
        g, enc, opt, views, cond,
        observer=lambda e: obs_events.append(e["record"]),
        profile=profile, clean_features=clean_feats, smooth_settings=s,
    )
    assert out["K"] == 2 and out["optimizer_steps"] == 3 and len(obs_events) == 3
    for rec in out["records"]:
        assert rec["finite_gradients"] and rec["cumulative_linf"] <= 8.0 / 255.0 + 1e-7
        assert abs(rec["total"] - (rec["attack_total"] + rec["smooth"]["grad_l2_weighted"])) < 1e-6

    # Build a full round ledger and run audit_attraction + tamper check
    view_bank = F.normalize(torch.randn(8, 3, 512), dim=-1)
    bank_feats = view_bank[:, 0].clone()
    texts = F.normalize(torch.randn(3, 512), dim=1)
    ident = {
        "original_caption_sha256": "a" * 64, "context_caption_sha256": "b" * 64,
        "selected_g_ids": ["a0", "a1"], "scores": [0.5, 0.4],
        "source_space_sha256": "c" * 64, "anchor_mapping_sha256": "d" * 64,
    }
    plan = recipe(ViewSettings(), "cuhk:1:0", 1, 384, 128)
    g_entry = {
        "row_id": "cuhk:1:0", "G_before": "G0", "G_after": "G1", "K": 2, "optimizer_steps": 3,
        "smooth_control": s.record(), "records": out["records"],
        "weights": {"lambda_global": 1.0, "lambda_local": 1.0, "lambda_retain": 1.0},
        "gradient_observations": [{"record": {k: v for k, v in r.items() if k != "attraction"}, "gradient_sha256": "f" * 64} for r in out["records"]],
        "attraction": {
            "teacher_H_state": "H0", "anchor_sha256": tree_sha(anchors), "candidate_count": 8,
            "settings": cfg, "condition_identity": digest(ident),
            "partner_text_feature": z_t.tolist(), "view_recipe": plan, "clean_view_sha256": "e" * 64,
        },
    }

    def h_vals(a, b, p):
        t = profile.terms(a, b, p)
        return {**scalars(t), "per_view": [scalars({k: v[j:j + 1] for k, v in t.items()}) for j in range(3)]}

    hv = [h_vals(x[None].expand(3, -1), texts[:1].expand(3, -1), view_bank[0]) for x in texts[1:]]
    h_entry = {
        "row_id": "cuhk:1:0", "optimizer_steps_this_step": 1, "IRRA_text_samples": 3, "gradient_norm": 0.1,
        "H_state_sha256_before": "H0-leg", "H_state_sha256_after": "H1-leg", "sequence_log_prob": -2.5,
        "attraction": {
            "teacher_G_state": "G1", "settings": cfg, "anchor_sha256": tree_sha(anchors), "candidate_count": 8,
            "R_sim_optimized": False, "R_rank_optimized": False, "text_features": texts.tolist(),
            "partner_image_feature": view_bank[0, 0].tolist(), "partner_view_features": view_bank[0].tolist(),
            "view_bank_sha256": tree_sha(view_bank), "sampled": hv[0], "greedy": hv[1],
        },
    }
    for name, v in zip(("sampled", "greedy"), hv):
        h_entry[name + "_reward"] = {"total": v["reward"], **{k: v[k] for k in ("pull_kl", "push_kl", "baseline_pull_kl", "pull_gain")}}
    h_entry["advantage"] = hv[0]["reward"] - hv[1]["reward"]
    h_entry["SCST_loss"] = -h_entry["advantage"] * h_entry["sequence_log_prob"]

    train_ids = ["cuhk:1:0"] + [f"u{i}" for i in range(7)]
    ledger = {
        "round": 1, "G_before": "G0", "G_after": "G1", "H_before": "H0", "H_after": "H1",
        "condition_H_state": "H0", "g_orders": [["cuhk:1:0"]], "h_orders": [["cuhk:1:0"]],
        "G": [g_entry], "H": [h_entry], "conditions": [{"row": "cuhk:1:0", "identity": ident}],
        "bank": {"ordered_train_ids": train_ids},
        "bank_view_inputs": [
            {"row": row, "input_sha256": "e" * 64,
             "recipe_sha256": digest(recipe(ViewSettings(), row, 1, 384, 128)),
             "feature_sha256": tree_sha(view_bank[i]), "view_linf": [0.01, 0.01, 0.01]}
            for i, row in enumerate(train_ids)
        ],
    }
    rep = audit_attraction(ledger, cfg, None, None, anchors, bank_feats, view_bank, asdict(ViewSettings()), s)
    assert rep["G_steps_independently_recomputed"] == 3 and rep["H_steps_independently_recomputed"] == 1

    ledger["G"][0]["records"][0]["smooth"]["grad_l2_raw"] += 0.5
    with pytest.raises(ArtifactError):
        audit_attraction(ledger, cfg, None, None, anchors, bank_feats, view_bank, asdict(ViewSettings()), s)


def test_store_commit_attaches_rollout_and_view_inputs_and_audit_view_bank(tmp_path):
    import torchvision.transforms.functional  # noqa: F401
    base = tmp_path / "tbps-framework-gh-pushpull-smooth-aug-v1-test"
    run = base / "smoke"
    action = {"original": "caption", "adversarial": "caption", "K": 0, "edits": [], "native_action": {"fixed_NOOP": True}}
    ArtifactStore(run / "round_io/round_0001", new_base=base).publish("rollout_0000", {"action.json": json_bytes(action)}, {})

    original = torch.rand(1, 3, 384, 128)
    plan = recipe(ViewSettings(), "r0", 1, 384, 128)
    clean = apply_views(original, plan)
    v = F.normalize(torch.randn(3, 4), dim=1)
    payload = {
        "original": original, "adversarial": original.clone(), "effective_delta": torch.zeros_like(original),
        "feature": v[:1].clone(), "augmented_original": clean[1:].clone(),
        "augmented_adversarial": clean[1:].clone(), "augmented_effective_delta": torch.zeros_like(clean[1:]),
        "view_features": v,
    }
    bank = ArtifactStore(run / "B/bank_1", new_base=base)
    bank.publish("image_0000", {"data.pt": tensor_bytes(payload), "metadata.json": json_bytes({"view_recipe": plan})}, {})
    view_entries = [{"row": "r0", "input_sha256": tree_sha(clean), "recipe_sha256": digest(plan),
                     "feature_sha256": tree_sha(v), "view_linf": [0.0, 0.0, 0.0]}]
    bank.publish(
        "completed",
        {"features.pt": tensor_bytes(v[:1].clone()), "view_features.pt": tensor_bytes(torch.stack([v])),
         "view_inputs.json": json_bytes({"entries": view_entries})},
        {"round": 1},
    )
    bank_ref = FileRef(str(run / "B/bank_1/completed/manifest.json"), sha_file(run / "B/bank_1/completed/manifest.json"))

    init_state = {"G": {"w": torch.tensor([0.0])}, "H": {"h": torch.tensor([0.0])},
                  "cursor": {"round": 0, "g_updates": 0, "h_visits": 0, "h_updates": 0},
                  "training_configuration": {"smooth_control": SmoothSettings().record()}}
    state = {"G": {"w": torch.tensor([1.0])}, "H": {"h": torch.tensor([2.0])},
             "cursor": {"round": 1, "g_updates": 1, "h_visits": 1, "h_updates": 1},
             "training_configuration": {"smooth_control": SmoothSettings().record()}}
    ledger = {
        "round": 1, "G_before": tree_sha(init_state["G"]), "G_after": tree_sha(state["G"]),
        "H_before": tree_sha(init_state["H"]), "H_after": tree_sha(state["H"]),
        "g_orders": [["r0"]], "h_orders": [["r0"]],
        "G": [{"row_id": "r0", "optimizer_steps": 1}], "H": [{"row_id": "r0", "optimizer_steps_this_step": 1}],
        "conditions": [{"row": "r0", "identity": {"original_caption_sha256": "a" * 64}, "evidence": {"new_JVPs": 0}}],
        "bank": {"g_state_sha256": tree_sha(state["G"]), "ordered_train_ids": ["r0"]},
    }
    j = FreshJournal(run, "cfgsha", base)
    j.initialize({"schema": "test"}, init_state)
    j.begin(1, init_state)
    j.commit(1, state, ledger, bank_ref)

    loaded = read_ledger(run / "ledgers/round_0001/ledger.json")
    assert list(loaded["conditions"])[0]["G_rollout"] == action
    assert loaded["bank_view_inputs"] == view_entries

    allowed = list(bank.root.glob("image_*/data.pt")) + [bank.root / "completed/view_features.pt"]
    with cpu_restore_only(allowed), no_optimizer_steps(), torch.no_grad():
        vrep = audit_view_bank(run, {"round": 1, "bank_view_inputs": view_entries},
                               {"prototype": {"train_ids": ["r0"]}, "output_base": str(base)}, SmoothSettings())
    assert vrep["total_view_images"] == 3 and vrep["exact_recipe_pixel_replay"] and vrep["bank_mean_grad_l2_raw"] == 0.0

    prunable = run / "round_0001"
    prunable.mkdir()
    (prunable / "tmp.txt").write_text("ok", encoding="utf-8")
    prune_owned(prunable, run)
    assert not prunable.exists()
    outside = base / "outside"
    outside.mkdir()
    with pytest.raises(ValueError):
        prune_owned(outside, run)


def test_saturated_output_blur_passes_zero_tolerance_budget_projection():
    from budget_projection import DEFAULT_EPSILON, add_projected_delta

    torch.manual_seed(42)
    g = SmoothImageGeneratorV2(width=16, blocks=2, settings=SmoothSettings())
    conv = g.output[-1] if isinstance(g.output, torch.nn.Sequential) else g.output
    x = torch.rand(3, 3, 384, 128)
    for sign in (50.0, -50.0):
        with torch.no_grad():
            conv.weight.zero_()
            conv.bias.fill_(sign)
        delta = g(x)
        assert float(delta.detach().double().abs().max()) <= DEFAULT_EPSILON
        adv = add_projected_delta(x, x, delta)
        assert adv.shape == x.shape and torch.isfinite(adv).all()
