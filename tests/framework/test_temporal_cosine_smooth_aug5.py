"""CPU unit & integration tests for GH-Temporal-Cosine-Smooth-Aug5-v1 (no CUDA)."""
from dataclasses import asdict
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
from tbps.artifacts import ArtifactError, digest
from tbps.alternating.state import tree_sha
from tbps.temporal_cosine.objectives import Settings, ProfileCosine, TemporalProfile, scalars
from tbps.temporal_cosine.views import ViewSettings, recipe
from tbps.temporal_cosine_smooth.settings import SmoothSettings
from tbps.temporal_cosine_smooth.generator import (
    ChannelSpatialRMSNorm2d,
    SmoothImageGenerator,
    SpectralCappedConv2d,
    build_generator,
)
from tbps.temporal_cosine_smooth.smooth_loss import recompute_tv_cpu, tv_terms
from tbps.temporal_cosine_smooth.multiview_training import train_single_sample
from tbps.temporal_cosine_smooth.audit_math import audit_attraction
from tbps.temporal_cosine_smooth.preview import compute_delta_stats, render_preview
from tbps.temporal_cosine_smooth.rounds import legacy_sha


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    torch.set_num_threads(2)
    def deny(*a, **k):
        raise AssertionError("CPU tests cannot initialize CUDA")
    monkeypatch.setattr(torch.cuda, "_lazy_init", deny)
    yield
    assert not torch.cuda.is_initialized()


def test_settings_validation_and_roundtrip():
    s = SmoothSettings()
    assert SmoothSettings.from_dict(s.record()) == s
    with pytest.raises(ArtifactError):
        SmoothSettings.from_dict({"unknown": 1})
    with pytest.raises(ArtifactError):
        SmoothSettings(tv_weight=-0.1)
    with pytest.raises(ArtifactError):
        SmoothSettings(tv_eps=0.0)
    with pytest.raises(ArtifactError):
        SmoothSettings(norm_mode="batch")


def test_channel_rms_allows_nonzero_mean_unlike_instance_norm():
    rms = ChannelSpatialRMSNorm2d(3)
    inorm = torch.nn.InstanceNorm2d(3, affine=True, track_running_stats=False)
    x = torch.ones(1, 3, 16, 16) * 0.4 + 0.01 * torch.randn(1, 3, 16, 16)
    y_rms = rms(x)
    y_in = inorm(x)
    assert abs(float(y_rms.mean())) > 0.5
    assert abs(float(y_in.mean())) < 1e-5


def test_spectral_capped_conv_bounds_norm_and_has_no_hooks_or_buffer_drift():
    torch.manual_seed(1)
    conv = SpectralCappedConv2d(8, 12, 3, stride=1, capped=True, reflect=True)
    with torch.no_grad():
        conv.weight.mul_(25.0)
    w_eff = conv.spectral_weight().flatten(1)
    sigma = torch.linalg.matrix_norm(w_eff, ord=2)
    assert float(sigma) <= 1.005
    assert not conv._forward_pre_hooks and not conv._forward_hooks
    u0_before = conv.u0.clone()
    x = torch.randn(2, 8, 24, 16, requires_grad=True)
    y = conv(x)
    y.sum().backward()
    assert x.grad.norm() > 0 and conv.weight.grad.norm() > 0
    assert torch.equal(conv.u0, u0_before)


def test_smooth_generator_bounds_and_state_invariance():
    torch.manual_seed(42)
    base = ImageOnlyGenerator(width=16, blocks=2)
    s = SmoothSettings()
    g = build_generator(base, s)
    assert isinstance(g, SmoothImageGenerator)
    before = tree_sha(g.state_dict())
    x = torch.rand(2, 3, 48, 32, requires_grad=True)
    delta = g(x)
    assert delta.shape == x.shape
    assert float(delta.abs().max()) <= 8 / 255 + 1e-7
    delta.square().mean().backward()
    assert x.grad.norm() > 0
    g.eval()
    with torch.no_grad():
        _ = g(x.detach())
    assert tree_sha(g.state_dict()) == before
    off = SmoothSettings(reflection_padding=False, spectral_norm=False, norm_mode="instance", antialias_downsample=False)
    assert isinstance(build_generator(base, off), ImageOnlyGenerator)


def test_tv_terms_match_cpu_fp64_and_penalize_stripes():
    s = SmoothSettings(tv_weight=0.05, tv_eps=0.001)
    orig = torch.full((2, 3, 32, 32), 0.5)
    flat = (orig + 4 / 255).clamp(0, 1)
    stripes = orig.clone()
    stripes[:, :, :, ::2] = (orig[:, :, :, ::2] + 8 / 255).clamp(0, 1)
    stripes[:, :, :, 1::2] = (orig[:, :, :, 1::2] - 8 / 255).clamp(0, 1)

    t_flat = tv_terms(orig, flat, s)
    t_str = tv_terms(orig, stripes, s)
    c_str = recompute_tv_cpu(orig, stripes, s)
    c_flat = recompute_tv_cpu(orig, flat, s)
    assert float(t_flat["tv_raw"]) < 1e-6
    assert float(t_str["tv_raw"]) > 0.5
    assert abs(float(t_str["tv_raw"]) - c_str["tv_raw"]) < 1e-6
    assert abs(float(t_str["tv_weighted"]) - c_str["tv_weighted"]) < 1e-6
    assert c_flat["tv_l1_levels"] < 1e-6 and c_str["tv_l1_levels"] > 7.5


class DummyEncoder(torch.nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.proj = torch.nn.Linear(3, dim, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return F.normalize(self.proj(x.mean(dim=(-2, -1))), dim=1)


@pytest.mark.parametrize("k,accum", [(0, True), (1, True), (3, True), (7, True), (3, False)])
def test_train_single_sample_accumulation_and_k_modes(k, accum):
    torch.manual_seed(7)
    base = ImageOnlyGenerator(width=8, blocks=1)
    s = SmoothSettings(accumulate_sample_steps=accum)
    g = build_generator(base, s)
    opt = torch.optim.Adam(g.parameters(), lr=2e-4, betas=(0.5, 0.999))
    enc = DummyEncoder(dim=512).eval()
    views = torch.rand(5, 3, 32, 24)
    clean_feat = enc(views).detach()
    prev_feat = F.normalize(torch.randn(5, 512), dim=1)
    anchors = F.normalize(torch.randn(4, 512), dim=1)
    profile = TemporalProfile(ProfileCosine(anchors, Settings()), prev_feat)
    identity = {
        "row_id": "cuhk:1:0", "image_rel_path": "train/1.jpg", "caption_index": 0,
        "split": "train", "role": "train", "pid": 1, "caption": "a person",
    }
    scores = [0.5 - 0.05 * i for i in range(k)]
    tot = sum(scores)
    weights = [x / tot for x in scores] if k else []
    jvps = F.normalize(torch.randn(max(k, 1), 512), dim=1)[:k] if k else torch.zeros(0, 512)
    z_t = F.normalize(torch.randn(512), dim=0)
    cond = build_condition(identity, [f"a{i}" for i in range(k)], scores, weights, jvps, z_t)
    observed = []

    def obs(ev):
        ev["record"]["smooth_cpu"] = recompute_tv_cpu(views, ev["adversarial"], s)
        observed.append(ev["record"])

    out = train_single_sample(g, enc, opt, views, cond, observer=obs,
                              profile=profile, clean_features=clean_feat, smooth_settings=s)
    assert out["serial_passes"] == k + 1
    assert out["optimizer_steps"] == (1 if accum else k + 1)
    assert len(observed) == k + 1
    step_counts = [v["step"] for v in opt.state_dict()["state"].values()]
    assert step_counts and all(sc == (1 if accum else k + 1) for sc in step_counts)


def test_audit_attraction_dual_hash_tv_and_corruption_rejection():
    torch.manual_seed(12)
    s = SmoothSettings()
    anchors = F.normalize(torch.randn(8, 4), dim=1)
    bank = F.normalize(torch.randn(8, 5, 4), dim=-1)
    previous = F.normalize(torch.randn(5, 4), dim=1)
    texts = F.normalize(torch.randn(3, 4), dim=1)
    cfg = asdict(Settings())
    profile = ProfileCosine(anchors, Settings())
    clean = F.normalize(torch.randn(5, 4), dim=1)
    clean[0] = anchors[0]
    def terms(a, prev, partner, cln):
        values = TemporalProfile(profile, prev, cln).terms(a, cln, partner)
        return {**scalars(values), "per_view": [scalars({k: v[i:i + 1] for k, v in values.items()}) for i in range(5)]}
    p = recipe(ViewSettings(), "r", 2, 384, 128)
    gv = terms(bank[0], previous, texts[1:2].expand(5, -1), clean)
    tv_cpu = {"tv_raw": 0.12, "tv_weighted": 0.006, "mae_rgb_levels": 2.0, "tv_l1_levels": 0.5, "linf": 0.01}
    rec = {
        "phase": "joint", "global": gv["loss"], "local": 0.0, "retain": 0.0,
        "attack_total": gv["loss"], "total": gv["loss"] + 0.006,
        "smooth": {"tv_raw": 0.12, "tv_weighted": 0.006, "tv_weight": 0.05, "tv_eps": 0.001},
        "smooth_cpu": tv_cpu, "optimizer_step_applied": True,
        "finite_gradients": True, "G_gradient_l2": 0.5, "cumulative_linf": 0.01,
        "attraction": {
            "phase": "joint", "image_feature": bank[0, 0].tolist(),
            "view_features": bank[0].tolist(), "previous_view_features": previous.tolist(),
            "clean_view_features": clean.tolist(), "view_linf": [0.01] * 5, **gv,
        },
    }
    ident = {"original_caption_sha256": "a" * 64, "context_caption_sha256": "b" * 64,
             "selected_g_ids": [], "scores": [], "source_space_sha256": "c" * 64, "anchor_mapping_sha256": "d" * 64}
    temporal = {"previous_G": "G1", "previous_H": "H1", "reference_round": 1,
                "previous_text": texts[1].tolist(), "previous_image_views": previous.tolist(),
                "clean_image": anchors[0].tolist(), "clean_views": clean.tolist()}
    g = {
        "row_id": "r", "G_before": "G1", "G_after": "G2", "K": 0, "serial_passes": 1, "optimizer_steps": 1,
        "smooth_control": s.record(), "records": [rec],
        "weights": {"lambda_global": 1.0, "lambda_local": 1.0, "lambda_retain": 1.0},
        "gradient_observations": [{"record": {k: v for k, v in rec.items() if k != "attraction"}}],
        "attraction": {
            "teacher_H_state": "H1", "anchor_sha256": tree_sha(anchors), "candidate_count": 8,
            "settings": cfg, "condition_identity": digest(ident),
            "partner_text_feature": texts[1].tolist(), "view_recipe": p, "clean_view_sha256": "e" * 64,
        },
        "temporal": {**temporal, "bootstrap": None, "reference_G_samples": 5, "reference_encoder_samples": 5},
    }
    hv = [terms(x[None].expand(5, -1), texts[1:2].expand(5, -1), previous, clean) for x in texts[1:]]
    scores = texts @ bank[:, 0].T
    margins = scores[:, 0] - scores[:, 1:].max(1).values
    raw = [{"R_rank": float(margins[0] - margins[i])} for i in (1, 2)]
    h_leg1 = legacy_sha({"w": torch.tensor([1.0])})
    h_leg2 = legacy_sha({"w": torch.tensor([2.0])})
    h = {
        "row_id": "r", "optimizer_steps_this_step": 1, "IRRA_text_samples": 3, "gradient_norm": 0.1,
        "H_state_sha256_before": h_leg1, "H_state_sha256_after": h_leg2, "sequence_log_prob": -3.0,
        "temporal": temporal,
        "attraction": {
            "teacher_G_state": "G1", "current_bank_G_state": "G2", "settings": cfg,
            "anchor_sha256": tree_sha(anchors), "candidate_count": 8,
            "R_sim_optimized": False, "R_rank_optimized": True, "positive_indices": [0], "paired_index": 0,
            "text_features": texts.tolist(), "partner_image_feature": previous[0].tolist(),
            "partner_view_features": previous.tolist(), "view_bank_sha256": tree_sha(bank),
            "sampled": hv[0], "greedy": hv[1], "old_rewards_diagnostic_only": raw,
        },
        "sampled_reward": {
            "R_rank": raw[0]["R_rank"], "cosine_reward": hv[0]["reward"],
            "total": hv[0]["reward"] + raw[0]["R_rank"],
            **{k: hv[0][k] for k in ("push_cosine", "pull_cosine", "clean_image_cosine")},
        },
        "greedy_reward": {
            "R_rank": raw[1]["R_rank"], "cosine_reward": hv[1]["reward"],
            "total": hv[1]["reward"] + raw[1]["R_rank"],
            **{k: hv[1][k] for k in ("push_cosine", "pull_cosine", "clean_image_cosine")},
        },
        "advantage": (hv[0]["reward"] + raw[0]["R_rank"]) - (hv[1]["reward"] + raw[1]["R_rank"]),
        "SCST_loss": 3.0 * ((hv[0]["reward"] + raw[0]["R_rank"]) - (hv[1]["reward"] + raw[1]["R_rank"])),
    }
    log = {
        "round": 2, "G_before": "G1", "G_after": "G2", "H_before": "H1", "H_after": "H2",
        "H_legacy_before": h_leg1, "H_legacy_after": h_leg2, "condition_H_state": "H1",
        "g_orders": [["r"]], "h_orders": [["r"]], "G": [g], "H": [h],
        "conditions": [{"row": "r", "identity": ident}],
        "bank": {"ordered_train_ids": ["r"] + [f"u{i}" for i in range(7)]},
        "bank_view_inputs": [
            {"row": row, "input_sha256": "e" * 64,
             "recipe_sha256": digest(recipe(ViewSettings(), row, 2, 384, 128)),
             "feature_sha256": tree_sha(bank[i]), "view_linf": [0.01] * 5}
            for i, row in enumerate(["r"] + [f"u{i}" for i in range(7)])
        ],
    }
    rep = audit_attraction(log, cfg, None, None, anchors, bank[:, 0], bank, asdict(ViewSettings()),
                           s, train_pids=list(range(8)), h_legacy_before=h_leg1, h_legacy_after=h_leg2)
    assert rep["G_passes_independently_recomputed"] == 1 and rep["H_steps_independently_recomputed"] == 1
    log["H"][0]["H_state_sha256_before"] = "0" * 64
    with pytest.raises(ArtifactError):
        audit_attraction(log, cfg, None, None, anchors, bank[:, 0], bank, asdict(ViewSettings()),
                         s, train_pids=list(range(8)), h_legacy_before=h_leg1, h_legacy_after=h_leg2)


def test_preview_render_and_delta_stats(tmp_path):
    base = ImageOnlyGenerator(width=8, blocks=1)
    g = build_generator(base, SmoothSettings())
    clean = torch.rand(1, 3, 48, 32)
    def gen_once(m, x):
        d = m(x)
        adv = (x + d).clamp(0, 1)
        return {"delta": d, "adversarial": adv, "effective_delta": adv - x}
    out_base = tmp_path / "tbps-framework-test"
    out_dir = out_base / "preview"
    rep = render_preview([{"id": "cuhk:1:0", "pixels": clean}], [("Smooth", g)],
                         out_dir, generate_once=gen_once, output_base=out_base)
    assert len(rep["samples"]) == 1
    assert (out_dir / "sample_000/comparison.png").is_file()
    stats = compute_delta_stats(clean, clean)
    assert stats["mae_rgb_levels"] == 0.0 and stats["tv_l1_levels"] == 0.0


def test_store_commit_attaches_g_rollout_and_bank_view_inputs(tmp_path):
    import json
    from tbps.artifacts import ArtifactStore, FileRef, json_bytes, sha_file
    from tbps.alternating.formal_state import tensor_bytes
    from tbps.temporal_cosine_smooth.store import FreshJournal, prune_owned, read_ledger

    base = tmp_path / "tbps-framework-gh-temporal-cosine-smooth-aug5-v2-test"
    run = base / "smoke"
    rollout_action = {
        "original": "a man in red",
        "adversarial": "a man in rеd",
        "edits": [{"position": 10}],
        "K": 1,
        "native_action": {"fixed_NOOP": False},
    }
    io_store = ArtifactStore(run / "round_io/round_0001", new_base=str(base))
    io_store.publish("rollout_0000", {"action.json": json_bytes(rollout_action)}, {"row": "r0"})

    features = torch.randn(1, 512)
    view_features = torch.randn(1, 5, 512)
    view_entries = [{
        "row": "r0",
        "input_sha256": "a" * 64,
        "recipe_sha256": "b" * 64,
        "feature_sha256": tree_sha(view_features[0]),
        "view_linf": [0.01] * 5,
    }]
    bank_store = ArtifactStore(run / "B/bank_1", new_base=str(base))
    bank_store.publish(
        "completed",
        {
            "features.pt": tensor_bytes(features),
            "view_features.pt": tensor_bytes(view_features),
            "view_inputs.json": json_bytes({"entries": view_entries}),
        },
        {"round": 1},
    )
    bank_manifest_p = run / "B/bank_1/completed/manifest.json"
    bank_ref = FileRef(str(bank_manifest_p), sha_file(bank_manifest_p))

    init_state = {
        "G": {"w": torch.tensor([0.0])},
        "H": {"h": torch.tensor([0.0])},
        "cursor": {"round": 0, "g_updates": 0, "h_visits": 0, "h_updates": 0},
        "training_configuration": {"smooth_control": asdict(SmoothSettings())},
    }
    state = {
        "G": {"w": torch.tensor([1.0])},
        "H": {"h": torch.tensor([2.0])},
        "cursor": {"round": 1, "g_updates": 1, "h_visits": 1, "h_updates": 1},
        "training_configuration": {"smooth_control": asdict(SmoothSettings())},
    }
    ledger = {
        "round": 1,
        "G_before": tree_sha(init_state["G"]),
        "G_after": tree_sha(state["G"]),
        "H_before": tree_sha(init_state["H"]),
        "H_after": tree_sha(state["H"]),
        "g_orders": [["r0"]],
        "h_orders": [["r0"]],
        "G": [{"row_id": "r0", "optimizer_steps": 1, "serial_passes": 1}],
        "H": [{"row_id": "r0", "optimizer_steps_this_step": 1}],
        "conditions": [{"row": "r0", "identity": {"original_caption_sha256": "c" * 64}, "evidence": {"new_JVPs": 0}}],
        "bank": {"g_state_sha256": tree_sha(state["G"]), "ordered_train_ids": ["r0"]},
    }

    journal = FreshJournal(run, "cfgsha", str(base))
    journal.initialize({"schema": "test"}, init_state)
    journal.begin(1, init_state)
    journal.commit(1, state, ledger, bank_ref)

    ledger_path = run / "ledgers/round_0001/ledger.json"
    raw_summary = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert "conditions" not in raw_summary
    assert set(raw_summary["sharded_arrays"]) == {"G", "H", "conditions"}

    loaded = read_ledger(ledger_path)
    loaded_conditions = list(loaded["conditions"])
    assert len(loaded_conditions) == 1
    assert loaded_conditions[0]["G_rollout"] == rollout_action
    assert loaded["bank_view_inputs"] == view_entries
    assert loaded["bank_features_sha256"] == sha_file(run / "ledgers/round_0001/bank_features.pt")
    assert loaded["bank_view_features_sha256"] == sha_file(run / "ledgers/round_0001/bank_view_features.pt")

    prunable = run / "round_0001"
    prunable.mkdir()
    (prunable / "tmp.txt").write_text("ok", encoding="utf-8")
    prune_owned(prunable, run)
    assert not prunable.exists()

    outside = base / "outside"
    outside.mkdir()
    with pytest.raises(ValueError):
        prune_owned(outside, run)
