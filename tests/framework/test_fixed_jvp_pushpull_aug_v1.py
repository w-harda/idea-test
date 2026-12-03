"""CPU mathematical and real-step checks for Fixed-JVP + Push-Pull + Augmentation."""
import copy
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
from tbps.augmented_attraction.views import ViewSettings
from tbps.fixed_jvp_aug.backend import FixedJVPBackend
from tbps.fixed_jvp_aug.run import no_historical_weights
from tbps.fixed_jvp_aug.sources import JVP_POLICY, load, validate_baseline_binding
from tbps.fixed_jvp_aug.store import FreshJournal, prune_owned, read_ledger

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs/framework/gh_fixed_jvp_pushpull_aug_v1.server.json"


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


class TinyG(nn.Module):
    def __init__(self):
        super().__init__()
        self.v = nn.Parameter(torch.tensor([0.001, -0.001, 0.0005])[None, :, None, None])

    def forward(self, x):
        return self.v.tanh().expand_as(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.randn(3, 512))

    def forward(self, x):
        return F.normalize(x.mean((2, 3)) @ self.w, dim=1)


@pytest.mark.parametrize("k", [1, 3])
def test_fixed_jvp_condition_updates_only_zt_and_keeps_initial_jvp_exact(native, tmp_path, k):
    f, c, bundle, session = native
    entries = read_json(c["prototype"]["g_manifest"])["entries"]
    qual = read_json(Path(c["prototype"]["history_root"]) / "qualification/train.json")["entries"]
    qmap = {x["identity"]["row_id"]: x for x in qual}
    entry = next(e for e in entries if e["role"] == "train" and e["K"] == k and qmap[e["row_id"]]["eligible"])
    row = entry["row_id"]
    payload = torch.load(entry["tensor_path"], map_location="cpu", weights_only=True)
    md = read_json(entry["metadata_path"])
    selected = md["source_selection"]["selected_attributes"]
    anchors = tuple(Anchor(**{key: a[key] for key in Anchor.__dataclass_fields__}) for a in selected)
    identity = ConditionIdentity(
        text_sha(entry["caption"]),
        text_sha(entry["caption"]),
        tuple(payload["selected_instance_ids"]),
        tuple(payload["S_raw"].tolist()),
        c["condition_space_sha256"],
        digest(selected),
    )

    qentry = qmap[row]
    caption = qentry["caption"]
    attrs = tuple(Anchor(**a) for a in qentry["attributes"])
    constraints = bundle.bindings.get("constraints")
    pairs = {(a, b) for a, bs in constraints.CONFUSABLES.items() for b in bs}
    edit = None
    for idx, ch in enumerate(caption):
        if ch in constraints.CONFUSABLES:
            for a in attrs:
                if a.char_start <= idx < a.char_end:
                    rep = constraints.CONFUSABLES[ch][0]
                    adv_caption = caption[:idx] + rep + caption[idx + 1 :]
                    edit = Edit(a.h_id, idx, ch, rep)
                    break
        if edit is not None:
            break
    assert edit is not None

    b = FixedJVPBackend.__new__(FixedJVPBackend)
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
    adv_vec = F.normalize(torch.linspace(-1.0, 1.0, 512)[None], dim=1)

    class MockVictim:
        def encode_texts(self, texts):
            assert list(texts) == [adv_caption]
            b.counts["IRRA_text"] += len(texts)
            return adv_vec.clone()

    b.victim = MockVictim()
    trace = TextTrace(caption, adv_caption, attrs, (edit,), max(1, len(attrs)), digest({"test": row}))
    trace.validate(pairs)
    out = b.condition("B", row, trace)
    assert b.counts["reader"] == 0
    assert b.counts["JVP"] == 0
    assert b.counts["IRRA_text"] == 1
    assert out.evidence["mode"] == "fixed_initial_jvp_updated_zt"
    assert out.evidence["fixed_initial_JVP"] is True
    assert out.evidence["new_JVPs"] == 0
    assert out.evidence["new_text_encodings"] == 1
    assert out.evidence["fresh_localization"] is False
    assert out.evidence["old_JVP_relabelled"] is False
    assert out.evidence["z_t_source"] == "current_H_adversarial_caption"
    assert torch.equal(out.payload["attribute_jvps"], payload["attribute_jvps"])
    assert torch.equal(out.payload["v_local"], payload["v_local"])
    assert torch.equal(out.payload["S_raw"], payload["S_raw"])
    assert torch.equal(out.payload["score_weights"], payload["score_weights"])
    assert out.payload["selected_instance_ids"] == payload["selected_instance_ids"]
    assert torch.allclose(out.payload["z_t"], adv_vec.reshape(-1), atol=1e-6)
    assert not torch.equal(out.payload["z_t"], payload["z_t"])

    noop_trace = TextTrace(caption, caption, attrs, (), 0, digest({"noop": row}))
    noop_out = b.condition("B", row, noop_trace)
    assert b.counts["IRRA_text"] == 1
    assert b.counts["reader"] == 0 and b.counts["JVP"] == 0
    assert noop_out.evidence["mode"] == "NOOP_identity_reuse"
    assert noop_out.evidence["new_text_encodings"] == 0
    assert torch.equal(noop_out.payload["z_t"], payload["z_t"])
    assert torch.equal(noop_out.payload["attribute_jvps"], payload["attribute_jvps"])


@pytest.mark.parametrize("k", [0, 1, 3])
def test_multiview_G_training_uses_updated_zt_with_fixed_initial_JVP_and_strict_budget(native, k):
    from tbps.augmented_attraction.multiview_training import train_single_sample
    f, c, bundle, session = native
    entries = read_json(c["prototype"]["g_manifest"])["entries"]
    entry = next(e for e in entries if e["role"] == "train" and e["K"] == k)
    payload = torch.load(entry["tensor_path"], map_location="cpu", weights_only=True)
    alt = copy.deepcopy(payload)
    new_zt = F.normalize(torch.randn_like(payload["z_t"]), dim=0)
    alt["z_t"] = new_zt

    torch.manual_seed(7)
    clean_bank = F.normalize(torch.randn(64, 512), dim=1)
    profile = ProfileKL(clean_bank, Settings(temperature=0.07, pull_weight=1.0, push_weight=1.0))
    image = 0.2 + 0.6 * torch.rand(3, 3, 384, 128)
    enc = Encoder().eval()
    with torch.no_grad():
        clean_feats = enc(image)

    g1 = TinyG()
    g2 = copy.deepcopy(g1)
    r1 = train_single_sample(g1, enc, torch.optim.Adam(g1.parameters(), lr=2e-4), image, payload, profile=profile, clean_features=clean_feats)
    r2 = train_single_sample(g2, enc, torch.optim.Adam(g2.parameters(), lr=2e-4), image, alt, profile=profile, clean_features=clean_feats)

    assert r1["optimizer_steps"] == r2["optimizer_steps"] == k + 1
    assert any(not torch.isclose(torch.tensor(a["global"]), torch.tensor(b["global"])) for a, b in zip(r1["records"], r2["records"]))
    # First step starts from identical current=image, so local/retain match exactly with fixed initial JVP.
    assert r1["records"][0]["local"] == pytest.approx(r2["records"][0]["local"], abs=1e-7)
    assert r1["records"][0]["retain"] == pytest.approx(r2["records"][0]["retain"], abs=1e-7)
    assert all(rec["cumulative_linf"] <= 8 / 255 and rec["finite_gradients"] for rec in r1["records"] + r2["records"])


def test_configuration_preserves_standard_and_locks_fixed_jvp():
    f, c = load(CFG, "smoke")
    assert f["jvp_policy"] == JVP_POLICY
    assert f["attraction"] == {"temperature": 0.07, "pull_weight": 1.0, "push_weight": 1.0}
    assert c["smoke"]["max_JVPs"] == 0
    assert c["smoke"]["max_reader_forwards"] == 0
    assert f["rounds"] == 60 and f["test_rounds"] == [10, 20, 30, 40, 50, 60]

    invalid = copy.deepcopy(f)
    invalid["attraction"]["pull_weight"] = 0.0
    with pytest.raises(ArtifactError):
        validate_baseline_binding(invalid)

    invalid = copy.deepcopy(f)
    invalid["jvp_policy"] = "recompute"
    with pytest.raises(ArtifactError):
        validate_baseline_binding(invalid)

    invalid = copy.deepcopy(f)
    invalid["augmentation"]["local_rows"] = 2
    with pytest.raises(ArtifactError):
        validate_baseline_binding(invalid)


def test_store_prune_and_no_historical_weights(tmp_path):
    owned = tmp_path / "tbps-framework-gh-fixed-jvp-pushpull-aug-v1-20261203"
    run = owned / "smoke"
    journal = FreshJournal(run, "f" * 64, owned)
    state = {
        "G": {"v": torch.ones(1)},
        "H": {"v": torch.ones(1)},
        "parents": {"source": "fixed"},
        "cursor": {"round": 0},
        "training_configuration": {
            "attraction": {"temperature": 0.07, "pull_weight": 1.0, "push_weight": 1.0},
            "jvp_policy": JVP_POLICY,
        },
    }
    journal.initialize({"fixture": True}, state)
    for index in (1, 2):
        journal.begin(index, state)
        state = copy.deepcopy(state)
        state["cursor"]["round"] = index
        state["G"]["v"].add_(1)
        bank = ArtifactStore(run / "B" / f"bank_{index}", new_base=owned)
        views = torch.randn(2, 3, 4)
        bank.publish(
            "completed",
            {
                "features.pt": tensor_bytes(views[:, 0].clone()),
                "view_features.pt": tensor_bytes(views),
                "view_inputs.json": json_bytes({"entries": [{"row": "r", "fixture": True}]}),
                "identity.json": json_bytes({"round": index}),
            },
            {"G": tree_sha(state["G"])},
        )
        io = ArtifactStore(run / "round_io" / f"round_{index:04d}", new_base=owned)
        action = {"original": "caption", "adversarial": "caption", "K": 0, "edits": [], "native_action": {"fixed_NOOP": True}}
        io.publish("rollout_0000", {"action.json": json_bytes(action)}, {})
        log = {"round": index, "G": [], "H": [], "conditions": [{"row": "r"}], "g_orders": [["r"]], "bank": {"g_state_sha256": tree_sha(state["G"])}}
        manifest = bank.root / "completed/manifest.json"
        journal.commit(index, state, log, FileRef(str(manifest), sha_file(manifest)))
    assert not (run / "B/bank_1").exists()
    assert list(read_ledger(run / "ledgers/round_0001/ledger.json")["conditions"])[0]["G_rollout"] == action
    weight = torch.load(run / "checkpoints/round_01/G.pt", map_location="cpu", weights_only=True)
    assert weight["schema"] == "gh-fixed-jvp-pushpull-aug-eval-weight-1"
    assert weight["jvp_policy"] == JVP_POLICY
    with pytest.raises(ValueError):
        prune_owned(tmp_path / "other_run/round_1", owned / "smoke")

    outside_pt = tmp_path / "conditions_full_sample.pt"
    torch.save({"ok": True}, outside_pt)
    with no_historical_weights(owned):
        assert torch.load(outside_pt, map_location="cpu", weights_only=True)["ok"]
        with pytest.raises(ValueError):
            torch.load("/home/lzf/ldx/outputs/tbps-framework-gh-pushpull-aug-v1-20261111/train/checkpoints/round_10/G.pt", map_location="cpu")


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


def test_fixed_jvp_audit_math_checks_policy_and_preserves_pushpull(native):
    import importlib.util
    from dataclasses import asdict
    from tbps.fixed_jvp_aug.audit_math import audit_attraction

    path = ROOT / "tests/framework/test_gh_pushpull_aug_v1.py"
    spec = importlib.util.spec_from_file_location("fixed_jvp_legacy_fixture", path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    log, cfg, anchors, bank, views = fixture.fixture_ledger()
    log["conditions"][0]["evidence"] = {"fixed_initial_JVP": True, "new_JVPs": 0}
    report = audit_attraction(log, cfg, None, None, anchors, bank, views, asdict(ViewSettings()))
    assert report["G_steps_independently_recomputed"] == 1
    assert report["H_steps_independently_recomputed"] == 1
    assert report["fixed_jvp"]["new_JVPs"] == 0
    assert report["fixed_jvp"]["conditions_checked"] == 1

    bad = copy.deepcopy(log)
    bad["conditions"][0]["evidence"]["new_JVPs"] = 1
    with pytest.raises(ValueError):
        audit_attraction(bad, cfg, None, None, anchors, bank, views, asdict(ViewSettings()))


def test_fixed_jvp_k0_noop_and_truncation_rejection(native, tmp_path):
    f, c, bundle, session = native
    entries = read_json(c["prototype"]["g_manifest"])["entries"]
    entry = next(e for e in entries if e["role"] == "train" and e["K"] == 0)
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
    b = FixedJVPBackend.__new__(FixedJVPBackend)
    b.c = c
    b.p = c["prototype"]
    b.bundle = bundle
    b.native = bundle.bindings
    b.counts = {"G": 0, "IRRA_image": 0, "IRRA_text": 0, "reader": 0, "H": 0, "JVP": 0}
    owned_base = tmp_path / "tbps-framework-test"
    b.store = ArtifactStore(owned_base / "round_io", new_base=owned_base)
    b.gentries = {row: entry}
    b.original = {row: SimpleNamespace(identity=identity, payload=payload)}
    b.instances = {row: ()}
    b.conditions_log = []
    noop_trace = TextTrace(entry["caption"], entry["caption"], (), (), 0, digest({"k0": row}))
    out = b.condition("B", row, noop_trace)
    assert out.payload["K"] == 0 and out.evidence["mode"] == "NOOP_identity_reuse"
    assert b.counts["IRRA_text"] == 0 and b.counts["reader"] == 0 and b.counts["JVP"] == 0
