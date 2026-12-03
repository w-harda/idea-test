"""仅对比固定 Push-Pull＋Aug 标准版的配对 Joint 白盒结果。"""
from pathlib import Path
from tbps.artifacts import ArtifactStore, FileRef, checked, json_bytes, read_json, sha_file
from tbps.augmented_attraction.objectives import require
from .sources import load

METRICS = ("R@1", "R@5", "R@10", "mAP")


def publish(path, endpoint=60):
    f, c = load(path, "test")
    require(endpoint in f["test_rounds"], "predeclared comparison endpoint")
    ref = read_json(f["fixed_resources"]["baseline_reference"]["path"])
    baseline = {row["round"]: row for row in ref["results"]}
    rows = []
    sources = []
    for n in (i for i in f["test_rounds"] if i <= endpoint):
        item = baseline[n]
        for key in ("summary", "audit_manifest"):
            checked(FileRef(**item[key]))
        standard = read_json(item["summary"]["path"])
        std_audit = read_json(Path(item["audit_manifest"]["path"]).parent / "report.json")
        require(std_audit["status"] == "GH_AUG_JOINT_TEST_CPU_AUDIT_PASS" and std_audit["metrics"] == standard["metrics"], "audited standard Joint reference")
        root = Path(f["test_output"]) / f"round_{n:02d}"
        ArtifactStore(root / "cpu_audit", new_base=f["output_base"]).verify("completed")
        current = read_json(root / "completed/summary.json")
        audit = read_json(root / "cpu_audit/completed/report.json")
        require(
            audit["status"] == "GH_FIXED_JVP_AUG_JOINT_TEST_CPU_AUDIT_PASS"
            and audit["metrics"] == current["metrics"]
            and audit["configuration_sha256"] == sha_file(path),
            "audited Fixed-JVP Joint",
        )
        require(all(v["gallery"] == 3074 and v["query"] == 6156 and v["round"] == n for v in (standard, current, std_audit, audit)), "same full data and matched round")
        row = {
            "round": n,
            "PushPull_Aug_RecomputeJVP": standard["metrics"],
            "FixedJVP_PushPull_Aug": current["metrics"],
            "delta_fixed_minus_standard": {key: current["metrics"][key] - standard["metrics"][key] for key in METRICS},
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
        "# Fixed-JVP＋Push-Pull＋Aug 对比固定 Push-Pull＋Aug（每轮重算 JVP）\n\n"
        "完整 CUHK-PEDES／IRRA Joint 白盒；各节点匹配轮次与预算。唯一改动：H 改写文本后不重算 SlotReader/JVP，直接保留初始干净属性 JVP（仅更新对抗文本全局特征 z_t）。"
        "检索分数越低表示攻击越强，delta = FixedJVP − Standard；单 seed42 轨迹。\n\n"
        "| 轮次 | 标准 R@1 | 固定JVP R@1 | delta | 标准 mAP | 固定JVP mAP | delta |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
    )
    for row in rows:
        a, b, d = row["PushPull_Aug_RecomputeJVP"], row["FixedJVP_PushPull_Aug"], row["delta_fixed_minus_standard"]
        text += f'| {row["round"]} | {a["R@1"]:.4f} | {b["R@1"]:.4f} | {d["R@1"]:+.4f} | {a["mAP"]:.4f} | {b["mAP"]:.4f} | {d["mAP"]:+.4f} |\n'
    report = {
        "status": "FIXED_JVP_PAIRED_PREFIX_AUDITED",
        "endpoint": endpoint,
        "modes": ["Joint"],
        "jvp_policy": f["jvp_policy"],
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
