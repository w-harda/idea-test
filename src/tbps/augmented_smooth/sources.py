"""Independent sources and CPU preflight for GH-PushPull-Smooth-Aug-v1."""
from dataclasses import asdict
import copy
from tbps.alternating import fresh_sources as old
from tbps.alternating.contracts import require
from tbps.augmented_attraction.objectives import Settings
from tbps.augmented_attraction.views import ViewSettings
from .bundle import configure_fresh_bundle
from .settings import SmoothSettings

Grant = old.Grant


def augment(f, c):
    require(f["method"] == "GH-PushPull-Smooth-Aug-v1", "explicit smooth attraction method identity")
    settings = Settings(**f["attraction"])
    c["attraction"] = asdict(settings)
    c["training_configuration"]["attraction"] = asdict(settings)
    smooth = SmoothSettings.from_dict(f["smooth_control"])
    c["smooth_control"] = smooth.record()
    c["training_configuration"]["smooth_control"] = smooth.record()
    upstreams = old.read_json(f["fixed_resources"]["augmentation_upstreams"]["path"])
    for upstream in upstreams["upstreams"].values():
        for item in upstream["files"]:
            old.checked(old.FileRef(item["path"], item["sha256"]))
    c["augmentation"] = asdict(ViewSettings(**f["augmentation"]))
    c["training_configuration"]["augmentation"] = copy.deepcopy(c["augmentation"])
    require(c["augmentation"]["views"] == 3, "three-view protocol required")
    k = sum(
        e["K"]
        for e in old.read_json(c["prototype"]["g_manifest"])["entries"]
        if e["role"] == "train" and e["row_id"] in c["prototype"]["samples"]
    )
    n = len(c["prototype"]["samples"])
    rounds = c["prototype"]["rounds"]
    v = c["augmentation"]["views"]
    c["smoke"]["max_G_forwards"] = rounds * v * (k + n + 2048)
    c["smoke"]["max_IRRA_images"] = rounds * v * (k + 2 * n + 2048)
    return f, c


def load(path, scope):
    return augment(*old.load(path, scope))


def preflight(path, scope):
    f, c, b, g, report = old.preflight(path, scope)
    augment(f, c)
    smooth = SmoothSettings.from_dict(f["smooth_control"])
    c = configure_fresh_bundle(b, f, c, smooth)
    report.update(
        status="GH_PUSHPULL_SMOOTH_AUG_CPU_PREFLIGHT_PASS",
        method=f["method"],
        attraction=f["attraction"],
        smooth_control=smooth.record(),
        phase_order="G1 -> current G1 three-view Bank -> H1 -> current H1 context -> G2",
        GPU_experiment_started=False,
        augmentation=f["augmentation"],
        original_Train_rows=len(c["prototype"]["samples"]),
        augmented_Train_views=3 * len(c["prototype"]["samples"]),
        actual_neural_sample_limits=c["smoke"],
        initialization=b.report,
    )
    return f, c, b, g, report
