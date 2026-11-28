"""Independent source verification, smooth G installation, and CPU preflight."""
from dataclasses import asdict
from tbps.alternating import fresh_sources as old
from tbps.temporal_cosine.objectives import Settings, require
from tbps.temporal_cosine.views import ViewSettings
from .bundle import configure_fresh_bundle
from .settings import SmoothSettings

Grant = old.Grant


def augment(f, c):
    require(f["method"] == "GH-Temporal-Cosine-Smooth-Aug5-v1", "explicit smooth cosine method identity")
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
    c["training_configuration"]["augmentation"] = c["augmentation"]
    k = sum(
        e["K"]
        for e in old.read_json(c["prototype"]["g_manifest"])["entries"]
        if e["role"] == "train" and e["row_id"] in c["prototype"]["samples"]
    )
    n = len(c["prototype"]["samples"])
    rounds = c["prototype"]["rounds"]
    v = c["augmentation"]["views"]
    c["smoke"]["max_G_reference_samples"] = rounds * v * n
    c["smoke"]["max_G_forwards"] = rounds * v * (k + n + 2048)
    c["smoke"]["max_IRRA_images"] = rounds * v * (k + 3 * n + 2048)
    return f, c


def load(path, scope):
    return augment(*old.load(path, scope))


def preflight(path, scope):
    f, c, b, g, report = old.preflight(path, scope)
    augment(f, c)
    smooth = SmoothSettings.from_dict(f["smooth_control"])
    configure_fresh_bundle(b, f, c, smooth)
    k = sum(
        e["K"]
        for e in old.read_json(c["prototype"]["g_manifest"])["entries"]
        if e["role"] == "train" and e["row_id"] in c["prototype"]["samples"]
    )
    n = len(c["prototype"]["samples"])
    g_updates = n if smooth.accumulate_sample_steps else (k + n)
    report.update(
        status="GH_TEMPORAL_COSINE_SMOOTH_AUG_CPU_PREFLIGHT_PASS",
        method=f["method"],
        attraction=f["attraction"],
        smooth_control=f["smooth_control"],
        initialization=b.report,
        G_serial_passes_per_round=k + n,
        G_updates_per_round=g_updates,
        phase_order="freeze G_prev/H_prev -> G five-view smooth+TV update -> current bank rank feedback -> H prev-partner cosine SCST",
        GPU_experiment_started=False,
        augmentation=f["augmentation"],
        original_Train_rows=n,
        augmented_Train_views=5 * n,
        actual_neural_sample_limits=c["smoke"],
    )
    return f, c, b, g, report
