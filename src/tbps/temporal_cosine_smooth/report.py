"""Publish verified Round 10 or 6-node Joint Test results against the fixed standard baseline."""
from pathlib import Path
import csv
import io
import json
from tbps.artifacts import read_json, sha_file
from tbps.alternating.contracts import require
from .sources import load


def publish(path):
    f, _ = load(path, "test")
    root = Path(__file__).resolve().parents[3]
    rows = []
    sources = []
    for n in f["test_rounds"]:
        d = Path(f["test_output"]) / f"round_{n:02d}"
        audit_p = d / "cpu_audit/completed/report.json"
        sum_p = d / "completed/summary.json"
        if not (audit_p.exists() and sum_p.exists()):
            continue
        a = read_json(audit_p)
        s = read_json(sum_p)
        require(a["status"] == "GH_TEMPORAL_COSINE_SMOOTH_AUG_JOINT_TEST_CPU_AUDIT_PASS"
                and a["metrics"] == s["metrics"] and a["round"] == n
                and a["gallery"] == 3074 and a["query"] == 6156,
                "verified Joint Test result")
        rows.append({"Round": n, "G": f"G{n}", "H": f"H{n}", **s["metrics"]})
        sources.extend([{"path": str(audit_p), "sha256": sha_file(audit_p)},
                        {"path": str(sum_p), "sha256": sha_file(sum_p)}])
    require(bool(rows), "at least one audited test round required")
    out = root / "docs/framework/results/gh_temporal_cosine_smooth_aug5"
    out.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (out / "METRICS.csv").write_text(stream.getvalue())
    evidence = {
        "schema": "gh-temporal-cosine-smooth-aug5-results-1",
        "configuration_sha256": sha_file(path),
        "fixed_baseline": "GH-PushPull-Augmentation-v1",
        "smooth_control": f["smooth_control"],
        "metrics": rows,
        "sources": sources,
    }
    (out / "SOURCE_EVIDENCE.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    return {"status": "SMOOTH_RESULTS_WRITTEN", "rows": rows, "dir": str(out)}
