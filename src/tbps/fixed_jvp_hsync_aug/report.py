"""三方配对 Joint 白盒对比：固定标准版 vs Fixed-JVP vs Fixed-JVP+H-Sync。"""
from pathlib import Path
from tbps.artifacts import ArtifactStore, FileRef, checked, json_bytes, read_json, sha_file
from tbps.augmented_attraction.objectives import require
from .sources import load

METRICS = ("R@1", "R@5", "R@10", "mAP")


def publish(path, endpoint=10):
    f, c = load(path, "test")
    require(endpoint in f["test_rounds"], "predeclared comparison endpoint")
    ref = read_json(f["fixed_resources"]["baseline_reference"]["path"])
    baseline = {row["round"]: row for row in ref["results"]}
    fj_item = ref["fixed_jvp_r10"]
    for key in ("summary", "audit_manifest"):
        checked(FileRef(**fj_item[key]))
    fj_sum = read_json(fj_item["summary"]["path"])
    fj_aud = read_json(Path(fj_item["audit_manifest"]["path"]).parent / "report.json")
    require(fj_aud["status"] == "GH_FIXED_JVP_AUG_JOINT_TEST_CPU_AUDIT_PASS" and fj_aud["metrics"] == fj_sum["metrics"], "audited Fixed-JVP R10")

    rows = []
    sources = [FileRef(**fj_item["summary"]), FileRef(**fj_item["audit_manifest"])]
    for n in (i for i in f["test_rounds"] if i <= endpoint):
        item = baseline[n]
        for key in ("summary", "audit_manifest"):
            checked(FileRef(**item[key]))
        standard = read_json(item["summary"]["path"])
        std_audit = read_json(Path(item["audit_manifest"]["path"]).parent / "report.json")
        require(std_audit["status"] == "GH_AUG_JOINT_TEST_CPU_AUDIT_PASS" and std_audit["metrics"] == standard["metrics"], "audited standard Joint")
        root = Path(f["test_output"]) / f"round_{n:02d}"
        ArtifactStore(root / "cpu_audit", new_base=f["output_base"]).verify("completed")
        current = read_json(root / "completed/summary.json")
        audit = read_json(root / "cpu_audit/completed/report.json")
        require(
            audit["status"] == "GH_FIXED_JVP_HSYNC_AUG_JOINT_TEST_CPU_AUDIT_PASS"
            and audit["metrics"] == current["metrics"]
            and audit["configuration_sha256"] == sha_file(path),
            "audited Fixed-JVP H-Sync Joint",
        )
        require(all(v["gallery"] == 3074 and v["query"] == 6156 and v["round"] == n for v in (standard, current, std_audit, audit)), "same full data")
        row = {
            "round": n,
            "PushPull_Aug_Standard": standard["metrics"],
            "FixedJVP_PushPull_Aug": fj_sum["metrics"] if n == 10 else None,
            "FixedJVP_HSync_Aug": current["metrics"],
            "delta_hsync_minus_standard": {key: current["metrics"][key] - standard["metrics"][key] for key in METRICS},
            "delta_hsync_minus_fixed_jvp": ({key: current["metrics"][key] - fj_sum["metrics"][key] for key in METRICS} if n == 10 else None),
        }
        rows.append(row)
        sources.extend(
            [
                FileRef(**item["summary"]),
                FileRef(**item["audit_manifest"]),
                FileRef(str(root / "cpu_audit/completed/manifest.json"), sha_file(root / "cpu_audit/completed/manifest.json")),
            ]
        )
    text = (
        "# Fixed-JVP＋H-Sync 对比 固定标准版 与 Fixed-JVP\n\n"
        "完整 CUHK-PEDES／IRRA Joint 白盒（3074 Gallery / 6156 Query）。H 侧同时加入方案 1（中心化 `S_raw` KL 蒸馏，weight=0.1）"
        "与方案 2A（固定单位干净 JVP 偏移破坏奖励，weight=3.0），G 侧保持 Fixed-JVP。检索分数越低表示攻击越强；单 seed42 轨迹。\n\n"
        "| 轮次 | 标准 R@1 | FixedJVP R@1 | HSync R@1 | vs标准 | vsFixedJVP | 标准 mAP | FixedJVP mAP | HSync mAP | vs标准 | vsFixedJVP |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    for row in rows:
        a, fjm, b = row["PushPull_Aug_Standard"], row["FixedJVP_PushPull_Aug"], row["FixedJVP_HSync_Aug"]
        ds, df = row["delta_hsync_minus_standard"], row["delta_hsync_minus_fixed_jvp"]
        fjr1 = f"{fjm['R@1']:.4f}" if fjm else "-"
        fjmap = f"{fjm['mAP']:.4f}" if fjm else "-"
        dfr1 = f"{df['R@1']:+.4f}" if df else "-"
        dfmap = f"{df['mAP']:+.4f}" if df else "-"
        text += (
            f'| {row["round"]} | {a["R@1"]:.4f} | {fjr1} | {b["R@1"]:.4f} | {ds["R@1"]:+.4f} | {dfr1} '
            f'| {a["mAP"]:.4f} | {fjmap} | {b["mAP"]:.4f} | {ds["mAP"]:+.4f} | {dfmap} |\n'
        )
    report = {
        "status": "FIXED_JVP_HSYNC_PAIRED_PREFIX_AUDITED",
        "endpoint": endpoint,
        "modes": ["Joint"],
        "jvp_policy": f["jvp_policy"],
        "h_sync": f["h_sync"],
        "configuration_sha256": sha_file(path),
        "baseline": ref["configuration"],
        "rows": rows,
        "Test_feedback": False,
    }
    ArtifactStore(Path(f["output_base"]) / "comparison", new_base=f["output_base"]).publish(
        f"through_{endpoint:02d}",
        {"REPORT.md": text.encode(), "metrics.json": json_bytes(report)},
        {"endpoint": endpoint, "configuration": sha_file(path)},
        sources=tuple(sources),
    )
    return report
