"""独立来源与CPU预检；保持Fixed-JVP并新增H侧S_raw蒸馏与固定干净JVP属性奖励。"""
from dataclasses import asdict
from pathlib import Path
from tbps.alternating import fresh_sources as old
from tbps.augmented_attraction.objectives import Settings, require
from tbps.augmented_attraction.views import ViewSettings

Grant = old.Grant
JVP_POLICY = "fixed_initial_clean_jvp_with_updated_adv_zt"
HSYNC_SETTINGS = {
    "distill_weight": 0.1,
    "distill_gamma": 3.0,
    "distill_label_smoothing": 0.05,
    "distill_center_logits": True,
    "attr_reward_weight": 3.0,
    "attr_reward_mode": "abs_unit_jvp_delta",
}


def validate_baseline_binding(f):
    require(
        f["attraction"] == {"temperature": 0.07, "pull_weight": 1.0, "push_weight": 1.0},
        "must preserve exact standard Push-Pull attraction weights",
    )
    require(f.get("jvp_policy") == JVP_POLICY, "explicit fixed initial JVP policy required")
    require(f.get("h_sync") == HSYNC_SETTINGS, "explicit locked H-Sync settings required")
    reference = old.read_json(f["fixed_resources"]["baseline_reference"]["path"])
    for item in [reference["configuration"], reference["initial_proof"]] + [
        ref for row in reference["results"] for ref in (row["summary"], row["audit_manifest"])
    ]:
        old.checked(old.FileRef(**item))
    fixed_jvp = reference["fixed_jvp_r10"]
    for key in ("summary", "audit_manifest"):
        old.checked(old.FileRef(**fixed_jvp[key]))
    baseline = old.read_json(reference["configuration"]["path"])
    require(
        baseline["method"] == "GH-PushPull-Augmentation-v1"
        and baseline["attraction"] == f["attraction"],
        "fixed Push-Pull+Aug baseline required",
    )
    fields = (
        "rounds",
        "test_rounds",
        "seed",
        "g_passes_per_round",
        "h_passes_per_round",
        "g_learning_rate",
        "h_learning_rate",
        "g_scheduler",
        "h_scheduler",
        "checkpoint_interval",
        "image_epsilon",
        "precision",
        "text_budget",
        "initialization",
        "augmentation",
        "smoke_rows",
        "resources",
        "attraction",
    )
    require(all(f[key] == baseline[key] for key in fields), "all other standard experiment settings unchanged")
    require(
        all(f["fixed_resources"][key] == value for key, value in baseline["fixed_resources"].items()),
        "same frozen data/model/condition resources",
    )
    expected = old.copy.deepcopy(baseline["native_template"])
    expected["prototype"]["schema"] = f["native_template"]["prototype"]["schema"]
    require(expected == f["native_template"], "native template differs only in ablation protocol identity")


def augment(f, c):
    require(f["method"] == "GH-FixedJVP-HSync-Aug-v1", "explicit H-Sync ablation method identity")
    validate_baseline_binding(f)
    settings = Settings(**f["attraction"])
    c["attraction"] = asdict(settings)
    c["jvp_policy"] = JVP_POLICY
    c["h_sync"] = dict(HSYNC_SETTINGS)
    c["training_configuration"]["attraction"] = asdict(settings)
    c["training_configuration"]["jvp_policy"] = JVP_POLICY
    c["training_configuration"]["h_sync"] = dict(HSYNC_SETTINGS)
    upstreams = old.read_json(f["fixed_resources"]["augmentation_upstreams"]["path"])
    for upstream in upstreams["upstreams"].values():
        for item in upstream["files"]:
            old.checked(old.FileRef(item["path"], item["sha256"]))
    c["augmentation"] = asdict(ViewSettings(**f["augmentation"]))
    c["training_configuration"]["augmentation"] = c["augmentation"]
    k = sum(
        e["K"]
        for e in old.read_json(c["prototype"]["g_manifest"])["entries"]
        if e["role"] == "train" and e["row_id"] in c["prototype"]["samples"]
    )
    q = old.read_json(Path(c["prototype"]["history_root"]) / "qualification/train.json")["entries"]
    eligible = {e["identity"]["row_id"]: e["eligible"] for e in q}
    eligible_count = sum(eligible[row] for row in c["prototype"]["samples"])
    n = len(c["prototype"]["samples"])
    rounds = c["prototype"]["rounds"]
    v = c["augmentation"]["views"]
    c["smoke"]["max_G_forwards"] = rounds * v * (k + n + 2048)
    c["smoke"]["max_IRRA_images"] = rounds * v * (k + 2 * n + 2048)
    c["smoke"]["max_JVPs"] = 0
    c["smoke"]["max_reader_forwards"] = 0
    c["smoke"]["max_IRRA_texts"] = rounds * (n + 3 * eligible_count)
    # G-phase h_rollout (+1) + H greedy (+1) + H sampled (+1) + distill forward (+1) = 4 per eligible row.
    c["smoke"]["max_H_forwards"] = rounds * 4 * eligible_count
    return f, c


def load(path, scope):
    return augment(*old.load(path, scope))


def preflight(path, scope):
    f, c, b, g, report = old.preflight(path, scope)
    augment(f, c)
    report.update(
        status="GH_FIXED_JVP_HSYNC_AUG_CPU_PREFLIGHT_PASS",
        method=f["method"],
        jvp_policy=JVP_POLICY,
        h_sync=dict(HSYNC_SETTINGS),
        attraction=f["attraction"],
        phase_order="G1 -> current G1 three-view Bank -> H1(SCST+S_raw distill+FixedJVP attr reward) -> update z_t only -> G2",
        GPU_experiment_started=False,
        augmentation=f["augmentation"],
        original_Train_rows=len(c["prototype"]["samples"]),
        augmented_Train_views=3 * len(c["prototype"]["samples"]),
        actual_neural_sample_limits=c["smoke"],
        max_JVPs=0,
        max_reader_forwards=0,
    )
    reference = old.read_json(f["fixed_resources"]["baseline_reference"]["path"])
    proof = old.read_json(reference["initial_proof"]["path"])
    require(
        b.report["initial_G"] == proof["initial_G"] and b.report["initial_H"] == proof["initial_H"],
        "same standard seed42 G/H initialization",
    )
    require(not b.g_adam.state_dict()["state"] and not b.h_adam.state_dict()["state"], "empty G/H Adam")
    report.update(
        baseline_initialization_exact=True,
        ablation_change="Fixed-JVP + Scheme1 S_raw attribute-head distillation + Scheme2A fixed-JVP attribute disruption reward",
    )
    return f, c, b, g, report
