"""Freeze GH-PushPull-Smooth-Aug-v1 server configuration."""
from pathlib import Path
import copy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbps.artifacts import json_bytes, read_json, sha_file


def main():
    old = Path("/home/lzf/ldx/projects/idea-test-tbps-gh-pushpull-augmentation-v1-20261111/configs/framework/gh_pushpull_aug_v1.server.json")
    f = copy.deepcopy(read_json(old))
    base = "/home/lzf/ldx/outputs/tbps-framework-gh-pushpull-smooth-aug-v1-v2-20261130"
    cfg = ROOT / "configs/framework/gh_pushpull_smooth_aug_v1.server.json"
    f.update(
        name="GH-PushPull-Smooth-Aug-v1",
        method="GH-PushPull-Smooth-Aug-v1",
        output_base=base,
        test_output=base + "/test",
        outputs={k: base + "/" + k for k in ("smoke", "train")},
        audits={k: base + "/" + k + "_cpu_audit" for k in ("smoke", "train")},
        controls={k: f"/home/lzf/ldx/tmp/gh_pushpull_smooth_aug_v1_v2_{k}_20261130" for k in ("smoke", "train")},
        attraction={"temperature": 0.07, "pull_weight": 1.0, "push_weight": 1.0},
        augmentation={
            "seed": 42, "views": 3, "local_rows": 4, "local_cols": 2,
            "global_chain": 3, "rotation_degrees": 5.0, "translation_fraction": 0.04,
        },
        smooth_control={
            "reflection_padding": True,
            "norm_mode": "channel_rms",
            "antialias_downsample": True,
            "spectral_norm": False,
            "output_blur_kernel": 7,
            "output_blur_sigma": 1.5,
            "grad_l2_weight": 0.02,
        },
        producers={str(p): sha_file(p) for p in sorted((ROOT / "src/tbps").rglob("*.py"))},
        tools={
            **f.get("tools", {}),
            **{str(p): sha_file(p) for p in sorted((ROOT / "operations").glob("gh_pushpull_smooth_aug_v1*.py"))},
        },
        authorization={
            "GPU_experiment": True,
            "automatic_training": True,
            "fresh_sixty_rounds": True,
            "implementation_and_CPU_verification": True,
            "new_Test": True,
            "retry_real_failure": False,
            "six_Joint_Tests_after_prefix_audit": True,
            "r10_validation_stop_boundary": True,
        },
    )
    f["native_template"]["prototype"]["schema"] = "gh-pushpull-smooth-aug-v1-protocol-1"
    cfg.write_bytes(json_bytes(f))
    print(str(cfg), sha_file(cfg), flush=True)


if __name__ == "__main__":
    main()
