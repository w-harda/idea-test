"""Freeze an unconsumed Fixed-JVP ablation from the fixed Push-Pull+Aug standard."""
from pathlib import Path
import copy, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbps.artifacts import json_bytes, read_json, sha_file


def ref(p):
    return {"path": str(p), "sha256": sha_file(p)}


def freeze():
    standard = Path("/home/lzf/ldx/projects/idea-test-tbps-gh-pushpull-augmentation-v1-20261111/configs/framework/gh_pushpull_aug_v1.server.json")
    archive = Path("/home/lzf/ldx/outputs/tbps-framework-gh-pushpull-aug-v1-20261111")
    out = Path("/home/lzf/ldx/outputs/tbps-framework-gh-fixed-jvp-pushpull-aug-v1-20261203")
    cfg = ROOT / "configs/framework/gh_fixed_jvp_pushpull_aug_v1.server.json"
    if out.exists() or cfg.exists():
        raise ValueError("refuse consumed/frozen Attempt rebinding")
    f = copy.deepcopy(read_json(standard))
    reference = {
        "schema": "fixed-jvp-fixed-standard-reference-1",
        "configuration": ref(standard),
        "standard_commit": "052d2472cf921a01e7a8b59be22800415d9f4128",
        "initial_proof": ref(archive / "train/initial_state/proof.json"),
        "results": [
            {
                "round": n,
                "summary": ref(archive / "test" / f"round_{n:02d}/completed/summary.json"),
                "audit_manifest": ref(archive / "test" / f"round_{n:02d}/cpu_audit/completed/manifest.json"),
            }
            for n in (10, 20, 30, 40, 50, 60)
        ],
    }
    rp = ROOT / "configs/framework/gh_fixed_jvp_pushpull_aug_v1.baseline.json"
    rp.write_bytes(json_bytes(reference))
    f.update(
        name="GH-FixedJVP-PushPull-Aug-v1",
        method="GH-FixedJVP-PushPull-Aug-v1",
        jvp_policy="fixed_initial_clean_jvp_with_updated_adv_zt",
        attraction={"temperature": 0.07, "pull_weight": 1.0, "push_weight": 1.0},
        output_base=str(out),
        outputs={k: str(out / k) for k in ("smoke", "train")},
        controls={k: "/home/lzf/ldx/tmp/gh_fixed_jvp_pushpull_aug_v1_" + k + "_20261203" for k in ("smoke", "train")},
        audits={k: str(out / (k + "_cpu_audit")) for k in ("smoke", "train")},
        test_output=str(out / "test"),
        producers={str(p): sha_file(p) for p in (ROOT / "src/tbps").rglob("*.py")},
        tools={str(p): sha_file(p) for p in (ROOT / "operations").glob("gh_fixed_jvp_pushpull_aug_v1*.py")},
        authorization={
            "implementation_and_CPU_verification": True,
            "GPU_experiment": True,
            "automatic_training": True,
            "new_Test": True,
            "fresh_sixty_rounds": True,
            "six_Joint_Tests_after_prefix_audit": True,
            "retry_real_failure": False,
        },
    )
    f["fixed_resources"]["baseline_reference"] = ref(rp)
    f["native_template"]["prototype"]["schema"] = "gh-fixed-jvp-pushpull-aug-v1-protocol-1"
    cfg.write_bytes(json_bytes(f))
    print(cfg, sha_file(cfg), flush=True)


if __name__ == "__main__":
    freeze()
