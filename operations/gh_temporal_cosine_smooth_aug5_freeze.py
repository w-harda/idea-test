"""Freeze GH-Temporal-Cosine-Smooth-Aug5-v1 server configuration."""
from pathlib import Path
import copy
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbps.artifacts import json_bytes, read_json, sha_file


def main():
    old = ROOT / "configs/framework/gh_temporal_cosine_aug5.server.json"
    f = copy.deepcopy(read_json(old))
    base = "/home/lzf/ldx/outputs/tbps-framework-gh-temporal-cosine-smooth-aug5-v2-20261129"
    cfg = ROOT / "configs/framework/gh_temporal_cosine_smooth_aug5.server.json"
    baseline_g10 = Path("/home/lzf/ldx/outputs/tbps-framework-gh-pushpull-aug-v1-20261111/train/checkpoints/round_10/G.pt")
    if not baseline_g10.is_file():
        raise FileNotFoundError(str(baseline_g10))
    f.update(
        name="GH-Temporal-Cosine-Smooth-Aug5-v1",
        method="GH-Temporal-Cosine-Smooth-Aug5-v1",
        output_base=base,
        test_output=base + "/test",
        outputs={k: base + "/" + k for k in ("smoke", "train")},
        audits={k: base + "/" + k + "_cpu_audit" for k in ("smoke", "train")},
        controls={k: f"/home/lzf/ldx/tmp/gh_temporal_cosine_smooth_aug5_v2_{k}_20261129" for k in ("smoke", "train")},
        smooth_control={
            "reflection_padding": True,
            "spectral_norm": True,
            "norm_mode": "channel_rms",
            "antialias_downsample": True,
            "tv_weight": 0.05,
            "tv_eps": 0.001,
            "accumulate_sample_steps": True,
        },
        preview={
            "rows": [38917, 37132, 37135, 37136],
            "baseline_G10": {"path": str(baseline_g10), "sha256": sha_file(baseline_g10)},
            "output": base + "/preview_round_10",
            "selection": "fixed before training; no Test-feedback selection",
        },
        producers={str(p): sha_file(p) for p in sorted((ROOT / "src/tbps").rglob("*.py"))},
        tools={
            **f.get("tools", {}),
            **{str(p): sha_file(p) for p in sorted((ROOT / "operations").glob("gh_temporal_cosine_smooth_aug5*.py"))},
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
    f["native_template"]["prototype"]["schema"] = "gh-temporal-cosine-smooth-aug5-protocol-1"
    cfg.write_bytes(json_bytes(f))
    print(str(cfg), sha_file(cfg), flush=True)


if __name__ == "__main__":
    main()
