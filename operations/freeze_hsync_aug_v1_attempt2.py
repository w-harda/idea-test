"""Freeze an unconsumed Attempt 2 Fixed-JVP+H-Sync ablation reusing existing baseline reference."""
from pathlib import Path
import copy, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbps.artifacts import json_bytes, read_json, sha_file
from tbps.fixed_jvp_hsync_aug.sources import HSYNC_SETTINGS, JVP_POLICY


def ref(p):
    return {"path": str(p), "sha256": sha_file(p)}


def freeze():
    standard = Path("/home/lzf/ldx/projects/idea-test-tbps-gh-pushpull-augmentation-v1-20261111/configs/framework/gh_pushpull_aug_v1.server.json")
    out = Path("/home/lzf/ldx/outputs/tbps-framework-gh-fixed-jvp-hsync-aug-v1-attempt2-20261204")
    cfg = ROOT / "configs/framework/gh_fixed_jvp_hsync_aug_v1_attempt2.server.json"
    rp = ROOT / "configs/framework/gh_fixed_jvp_hsync_aug_v1.baseline.json"
    if out.exists() or cfg.exists():
        raise ValueError("refuse consumed/frozen Attempt 2 rebinding")
    if not rp.exists():
        raise ValueError("missing existing baseline reference")
    f = copy.deepcopy(read_json(standard))
    tools = [
        ROOT / "operations/gh_fixed_jvp_hsync_aug_v1.py",
        ROOT / "operations/freeze_hsync_aug_v1_attempt2.py",
        ROOT / "operations/run_hsync_aug_v1_attempt2_supervisor.py",
    ]
    f.update(
        name="GH-FixedJVP-HSync-Aug-v1",
        method="GH-FixedJVP-HSync-Aug-v1",
        jvp_policy=JVP_POLICY,
        h_sync=dict(HSYNC_SETTINGS),
        attraction={"temperature": 0.07, "pull_weight": 1.0, "push_weight": 1.0},
        output_base=str(out),
        outputs={k: str(out / k) for k in ("smoke", "train")},
        controls={k: "/home/lzf/ldx/tmp/gh_fixed_jvp_hsync_aug_v1_attempt2_" + k + "_20261204" for k in ("smoke", "train")},
        audits={k: str(out / (k + "_cpu_audit")) for k in ("smoke", "train")},
        test_output=str(out / "test"),
        producers={str(p): sha_file(p) for p in (ROOT / "src/tbps").rglob("*.py")},
        tools={str(p): sha_file(p) for p in tools},
        authorization={
            "implementation_and_CPU_verification": True,
            "GPU_experiment": True,
            "automatic_training": True,
            "new_Test": True,
            "fresh_sixty_rounds": False,
            "round_10_only": True,
            "six_Joint_Tests_after_prefix_audit": False,
            "retry_real_failure": False,
        },
    )
    f["fixed_resources"]["baseline_reference"] = ref(rp)
    f["native_template"]["prototype"]["schema"] = "gh-fixed-jvp-hsync-aug-v1-protocol-1"
    cfg.write_bytes(json_bytes(f))
    print(cfg, sha_file(cfg), flush=True)


if __name__ == "__main__":
    freeze()
