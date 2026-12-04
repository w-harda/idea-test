"""CPU mathematical and real-step checks for Fixed-JVP + H-Sync (S_raw distill + fixed-JVP attr reward)."""
import copy, importlib.util
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from tbps.artifacts import ArtifactError, ArtifactStore, FileRef, digest, json_bytes, read_json, sha_file
from tbps.alternating.contracts import Anchor, ConditionIdentity, Edit, TextTrace, text_sha
from tbps.alternating.formal_state import tensor_bytes
from tbps.alternating.state import tree_sha
from tbps.augmented_attraction.objectives import ProfileKL, Settings
from tbps.augmented_attraction.views import ViewSettings, recipe
from tbps.fixed_jvp_hsync_aug.audit_math import audit_attraction
from tbps.fixed_jvp_hsync_aug.backend import FixedJVPHSyncBackend
from tbps.fixed_jvp_hsync_aug.h_sync import SyncedBoundAlignmentReward, build_row_sync_target, distill_kl_loss, train_step
from tbps.fixed_jvp_hsync_aug.run import no_historical_weights
from tbps.fixed_jvp_hsync_aug.sources import HSYNC_SETTINGS, JVP_POLICY, load, validate_baseline_binding
from tbps.fixed_jvp_hsync_aug.store import FreshJournal, prune_owned, read_ledger

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs/framework/gh_fixed_jvp_hsync_aug_v1_attempt2.server.json"


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    def deny(*a, **k):
        raise AssertionError("unexpected CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", deny)
    torch.set_num_threads(2)
    yield
    assert not torch.cuda.is_initialized()


@pytest.fixture(scope="module")
def native():
    from tbps.alternating.fresh_sources import fresh_bundle
    from tbps.alternating.native_sources import native_session, strict_import_preflight

    f, c = load(CFG, "smoke")
    strict_import_preflight(c)
    bundle = fresh_bundle(f, c)
    proof = read_json(read_json(f["fixed_resources"]["baseline_reference"]["path"])["initial_proof"]["path"])
    assert bundle.report["initial_G"] == proof["initial_G"] and bundle.report["initial_H"] == proof["initial_H"]
    with native_session(c, reuse=bundle.modules) as session:
        yield f, c, bundle, session


@pytest.mark.parametrize("k", [1, 3, 7])
def test_build_row_sync_target_exact_anchor_and_unit_jvps(native, k):
    f, c, bundle, session = native
    entries = read_json(c["prototype"]["g_manifest"])["entries"]
    qual = read_json(Path(c["prototype"]["history_root"]) / "qualification/train.json")["entries"]
    qmap = {x["identity"]["row_id"]: x for x in qual}
    entry = next(e for e in entries if e["role"] == "train" and e["K"] == k and qmap[e["row_id"]]["eligible"])
    qentry = qmap[entry["row_id"]]
    target = build_row_sync_target(qentry, entry, gamma=3.0, label_smoothing=0.05)
    m = len(qentry["attributes"])
    assert target["K_G"] == k
    assert target["target_probs"].shape == (m,)
    assert float(target["target_probs"].sum()) == pytest.approx(1.0, abs=1e-6)
    assert bool((target["target_probs"] >= 0.05 / m - 1e-7).all())
    assert target["v_hat"].shape == (k, 512)
    assert torch.allclose(target["v_hat"].norm(dim=1), torch.ones(k), atol=1e-5)


def test_distill_kl_loss_gradients_and_shift_invariance(native):
    f, c, bundle, session = native
    entries = read_json(c["prototype"]["g_manifest"])["entries"]
    qual = read_json(Path(c["prototype"]["history_root"]) / "qualification/train.json")["entries"]
    qmap = {x["identity"]["row_id"]: x for x in qual}
    entry = next(e for e in entries if e["role"] == "train" and e["K"] == 3 and qmap[e["row_id"]]["eligible"])
    qentry = qmap[entry["row_id"]]
    example = session.import_module("formal_training.data").example_from(qentry)
    target = build_row_sync_target(qentry, entry)

    policy = copy.deepcopy(bundle.h).train()
    policy.zero_grad(set_to_none=True)
    kl, logits, sp = distill_kl_loss(policy, example, target["target_probs"], gamma=3.0, center_logits=True)
    assert float(kl.detach()) >= 0.0
    assert len(logits) == len(sp) == len(example.attributes)
    assert sum(sp) == pytest.approx(1.0, abs=1e-5)
    kl.backward()
    for prefix in ("attribute_head.", "encoder.", "byte_embedding."):
        grads = [p.grad for n, p in policy.named_parameters() if n.startswith(prefix) and p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads)
    # Centering guarantees shift invariance: attribute_head bias receives exact 0 net gradient!
    assert abs(float(policy.attribute_head.bias.grad.item())) <= 1e-7


def test_real_h_sync_train_step_and_independent_fp64_audit(native):
    f, c, bundle, session = native
    entries = read_json(c["prototype"]["g_manifest"])["entries"]
    qual = read_json(Path(c["prototype"]["history_root"]) / "qualification/train.json")["entries"]
    qmap = {x["identity"]["row_id"]: x for x in qual}
    entry = next(e for e in entries if e["role"] == "train" and e["K"] == 3 and qmap[e["row_id"]]["eligible"])
    row = entry["row_id"]
    qentry = qmap[row]
    example = session.import_module("formal_training.data").example_from(qentry)
    sync_target = build_row_sync_target(qentry, entry)

    torch.manual_seed(11)
    anchors = F.normalize(torch.randn(16, 512), dim=1)
    profile = ProfileKL(anchors, Settings(temperature=0.07, pull_weight=1.0, push_weight=1.0))
    partner_views = F.normalize(torch.randn(3, 512), dim=1)
    clean_text = F.normalize(torch.randn(1, 512), dim=1)
    sample_text = F.normalize(torch.randn(1, 512), dim=1)
    greedy_text = F.normalize(torch.randn(1, 512), dim=1)
    feats = torch.cat([clean_text, sample_text, greedy_text], dim=0)

    class MockRuntime:
        def assert_frozen(self):
            pass

    class MockBaseReward:
        runtime = MockRuntime()

        def evaluate_many(self, original, variants):
            self.features = feats.clone()
            @dataclass
            class Raw:
                total: float = 0.0
            return Raw(), Raw()

        def diagnostics(self):
            return {"IRRA_text_samples": 3}

    policy = copy.deepcopy(bundle.h)
    opt = session.import_module("phase4_training").optimizer_for(policy, read_json(f["fixed_resources"]["H_original_config"]["path"]))
    sampler = torch.Generator().manual_seed(42)
    h_before = tree_sha(policy.state_dict())
    log, out_feats = train_step(
        session.import_module("phase4_training"),
        policy,
        opt,
        example,
        sampler,
        lambda _k: MockBaseReward(),
        1,
        row,
        profile,
        partner_views,
        sync_target,
        HSYNC_SETTINGS,
    )
    assert tree_sha(policy.state_dict()) != h_before
    assert log["sampled_reward"]["total"] == pytest.approx(
        log["sampled_reward"]["pushpull_reward"] + 3.0 * log["sampled_reward"]["attr_reward"], abs=1e-6
    )
    assert log["greedy_reward"]["total"] == pytest.approx(
        log["greedy_reward"]["pushpull_reward"] + 3.0 * log["greedy_reward"]["attr_reward"], abs=1e-6
    )
    assert log["total_H_loss"] == pytest.approx(log["SCST_loss"] + 0.1 * log["distill_kl"], abs=1e-6)

    # Feed into audit_math.audit_attraction (with 1-row matching G/bank fixture) to verify full FP64 audit!
    view_bank = torch.stack([partner_views] + [torch.ones(3, 512) for _ in range(15)])
    bank_feats = view_bank[:, 0].clone()
    log["bank_sha256"] = tree_sha(bank_feats)
    log["attraction"].update(
        teacher_G_state="0" * 64,
        anchor_sha256=tree_sha(anchors),
        view_bank_sha256=tree_sha(view_bank),
        settings=f["attraction"],
    )
    ledger = {
        "round": 1,
        "G_before": "0" * 64,
        "G_after": "0" * 64,
        "condition_H_state": "d" * 64,
        "G": [],
        "H": [log],
        "conditions": [],
        "g_orders": [[]],
        "h_orders": [[row]],
        "bank": {"ordered_train_ids": [row] + [f"dummy:{i}" for i in range(15)], "g_state_sha256": "0" * 64, "adversarial_sha256": tree_sha(bank_feats)},
        "bank_view_inputs": [
            {"row": r, "recipe_sha256": digest(recipe(ViewSettings(), r, 1, 384, 128)), "feature_sha256": tree_sha(partner_views if i == 0 else torch.ones(3, 512)), "view_linf": [0.01, 0.01, 0.01]}
            for i, r in enumerate([row] + [f"dummy:{j}" for j in range(15)])
        ],
    }
    report = audit_attraction(
        ledger,
        f["attraction"],
        None,
        None,
        anchors,
        bank_feats,
        view_bank,
        f["augmentation"],
        sync_targets={row: sync_target},
        h_sync_cfg=HSYNC_SETTINGS,
    )
    assert report["H_steps_independently_recomputed"] == 1
    assert report["H_sync_distill_and_attr_recomputed"] == 1

    bad = copy.deepcopy(ledger)
    bad["H"][0]["distill_kl"] += 0.05
    with pytest.raises(ValueError):
        audit_attraction(
            bad, f["attraction"], None, None, anchors, bank_feats, view_bank, f["augmentation"], sync_targets={row: sync_target}, h_sync_cfg=HSYNC_SETTINGS
        )


def test_fixed_jvp_inheritance_in_hsync_backend(native, tmp_path):
    f, c, bundle, session = native
    entries = read_json(c["prototype"]["g_manifest"])["entries"]
    qual = read_json(Path(c["prototype"]["history_root"]) / "qualification/train.json")["entries"]
    qmap = {x["identity"]["row_id"]: x for x in qual}
    entry = next(e for e in entries if e["role"] == "train" and e["K"] == 3 and qmap[e["row_id"]]["eligible"])
    row = entry["row_id"]
    payload = torch.load(entry["tensor_path"], map_location="cpu", weights_only=True)
    md = read_json(entry["metadata_path"])
    selected = md["source_selection"]["selected_attributes"]
    identity = ConditionIdentity(
        text_sha(entry["caption"]),
        text_sha(entry["caption"]),
        tuple(payload["selected_instance_ids"]),
        tuple(payload["S_raw"].tolist()),
        c["condition_space_sha256"],
        digest(selected),
    )
    b = FixedJVPHSyncBackend.__new__(FixedJVPHSyncBackend)
    b.c = c
    b.p = c["prototype"]
    b.bundle = bundle
    b.native = bundle.bindings
    b.counts = {"G": 0, "IRRA_image": 0, "IRRA_text": 0, "reader": 0, "H": 0, "JVP": 0}
    owned_base = tmp_path / "tbps-framework-test"
    b.store = ArtifactStore(owned_base / "round_io", new_base=owned_base)
    b.gentries = {row: entry}
    b.original = {row: SimpleNamespace(identity=identity, payload=payload)}
    cls = bundle.bindings.get("attribute_interface").AttributeInstance
    b.instances = {
        row: tuple(cls(**{key: a[key] for key in cls.__dataclass_fields__ if key in a and key != "semantic_representation"}) for a in selected)
    }
    b.conditions_log = []
    noop = TextTrace(entry["caption"], entry["caption"], tuple(Anchor(**a) for a in qmap[row]["attributes"]), (), 0, digest({"noop": row}))
    out = b.condition("B", row, noop)
    assert out.evidence["fixed_initial_JVP"] is True and b.counts["JVP"] == 0 and b.counts["reader"] == 0


def test_configuration_and_store_guards(tmp_path):
    f, c = load(CFG, "smoke")
    assert f["jvp_policy"] == JVP_POLICY
    assert f["h_sync"] == HSYNC_SETTINGS
    assert c["smoke"]["max_JVPs"] == 0 and c["smoke"]["max_reader_forwards"] == 0
    assert c["smoke"]["max_H_forwards"] == 28

    bad = copy.deepcopy(f)
    bad["h_sync"]["distill_weight"] = 0.5
    with pytest.raises((ArtifactError, ValueError)):
        validate_baseline_binding(bad)

    owned = tmp_path / "tbps-framework-gh-fixed-jvp-hsync-aug-v1-20261204"
    run = owned / "smoke"
    journal = FreshJournal(run, "f" * 64, owned)
    assert journal.run == run
    with pytest.raises(ValueError):
        prune_owned(tmp_path / "other/round_1", run)
    attempt2_run = tmp_path / "tbps-framework-gh-fixed-jvp-hsync-aug-v1-attempt2-20261204/smoke"
    (attempt2_run / "round_1").mkdir(parents=True)
    prune_owned(attempt2_run / "round_1", attempt2_run)
    assert not (attempt2_run / "round_1").exists()
    with no_historical_weights(owned):
        with pytest.raises(ValueError):
            torch.load("/home/lzf/ldx/outputs/tbps-framework-gh-fixed-jvp-pushpull-aug-v1-20261203/train/checkpoints/round_10/G.pt", map_location="cpu")


def test_cpu_audit_preimport_keeps_neural_and_cuda_guard_strict():
    from torchvision.transforms import functional as TF
    from PIL import Image
    from tbps.alternating.parents import cpu_restore_only

    module = nn.Linear(2, 2)
    image = Image.new("RGB", (8, 8), (100, 120, 140))
    with cpu_restore_only(()):
        value = TF.to_tensor(TF.resize(image, [384, 128]))
        assert value.shape == (3, 384, 128) and value.device.type == "cpu"
        with pytest.raises((AssertionError, RuntimeError, ValueError)):
            module(torch.ones(1, 2))
    assert not torch.cuda.is_initialized()
