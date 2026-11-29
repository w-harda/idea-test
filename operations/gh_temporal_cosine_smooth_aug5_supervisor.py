"""Safe handoff -> Smoke/audit -> Joint Smoke/audit -> R10 train -> R10 audit -> R10 preview -> R10 Joint Test/audit."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import time
import traceback

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PY = "/home/lzf/ldx/envs/tbps-image/bin/python"
CFG = ROOT / "configs/framework/gh_temporal_cosine_smooth_aug5.server.json"
CTL = Path("/home/lzf/ldx/tmp/gh_temporal_cosine_smooth_aug5_v3_20261129")


def proc_state(pid, proc=Path("/proc")):
    try:
        return (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return None


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def atomic(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def await_handoff(status):
    handoff_path = CTL / "handoff.json"
    if not handoff_path.exists():
        return
    handoff = json.loads(handoff_path.read_text())
    sup, pid = handoff["supervisor_pid"], handoff.get("child_pid")
    while pid is not None:
        require(proc_state(sup) in (None, "T", "t", "Z"), "Original recovery supervisor must stay paused")
        state = proc_state(pid)
        if state in (None, "Z"):
            break
        status("WAIT_OLD_COSINE_BOUNDARY", old_child_pid=pid, old_supervisor_pid=sup)
        time.sleep(5)
    from tbps.artifacts import ArtifactStore, read_json, sha_file
    old_run = Path(handoff["old_train_output"])
    if old_run.exists():
        require(not list(old_run.glob("FAIL*")), "old cosine run reported FAIL during handoff")
        latest_p = old_run / "boundaries/latest.json"
        if latest_p.exists():
            r = read_json(latest_p)["round"]
            store = ArtifactStore(old_run, new_base=handoff["old_output_base"])
            store.verify(f"stopped_{r}")
            ArtifactStore(old_run / "boundaries", new_base=handoff["old_output_base"]).verify(f"round_{r:04d}")
            ArtifactStore(old_run / "boundaries", new_base=handoff["old_output_base"]).verify(f"stopped_{r:04d}")
            atomic(CTL / "handoff_completed.json", {
                "phase": f"OLD_COSINE_PAUSED_AT_ROUND_{r}",
                "time": time.time(),
                "old_supervisor_pid": sup,
                "old_child_pid": pid,
                "committed_round": r,
                "boundary_manifest_sha256": sha_file(old_run / f"boundaries/round_{r:04d}/manifest.json"),
                "resume_command": handoff["resume_supervisor_command"],
                "old_artifacts_preserved": True,
            })
            return
    atomic(CTL / "handoff_completed.json", {
        "phase": "OLD_COSINE_PAUSED_BEFORE_BOUNDARY",
        "time": time.time(),
        "old_supervisor_pid": sup,
        "old_child_pid": pid,
        "resume_command": handoff["resume_supervisor_command"],
        "old_artifacts_preserved": True,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-authorized-pipeline", action="store_true")
    require(ap.parse_args().allow_authorized_pipeline, "explicit pipeline authorization required")
    CTL.mkdir(parents=True, exist_ok=True)
    with (CTL / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        configuration = json.loads(CFG.read_text())
        require(all(configuration["authorization"][k] for k in (
            "GPU_experiment", "automatic_training", "new_Test", "r10_validation_stop_boundary"
        )), "frozen authorization required")
        from tbps.artifacts import sha_file
        identity = {
            "pid": os.getpid(), "ppid": os.getppid(), "pgid": os.getpgid(0),
            "sid": os.getsid(0), "tty": os.ttyname(0) if os.isatty(0) else None,
            "configuration_sha256": sha_file(CFG),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "time": time.time(),
        }
        with (CTL / "started.json").open("x") as out:
            json.dump(identity, out, indent=2)
        env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "MPLCONFIGDIR": str(CTL / "matplotlib"),
            "XDG_CACHE_HOME": str(CTL / "cache"),
            "CUDA_CACHE_PATH": str(CTL / "cuda_cache"),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }

        def status(phase, **extra):
            atomic(CTL / "status.json", {**identity, "phase": phase, "time": time.time(), **extra})
            print(phase, json.dumps(extra), flush=True)

        def child(label, args, expected=0):
            status(label)
            with (CTL / (label + ".log")).open("x") as out:
                p = subprocess.Popen(
                    [PY, "-u", "-B", str(ROOT / "operations/gh_temporal_cosine_smooth_aug5.py"),
                     "--config", str(CFG), *args],
                    cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                )
                atomic(CTL / "child.json", {"pid": p.pid, "label": label, "time": time.time()})
                rc = p.wait()
            (CTL / (label + ".exit")).write_text(str(rc) + "\n")
            require(rc == expected, f"{label} exit {rc}, expected {expected}; stopped without retry")

        try:
            await_handoff(status)
            child("00_cpu_preflight", ["--action", "preflight", "--scope", "train"])
            child("01_smoke", ["--action", "smoke", "--allow-gpu"])
            child("02_smoke_audit", ["--action", "audit", "--scope", "smoke"])
            child("03_joint_smoke", ["--action", "test-smoke", "--round", "1", "--allow-gpu"])
            child("04_joint_smoke_audit", ["--action", "test-smoke-audit", "--round", "1"])
            child("05_train_to_10", ["--action", "train", "--allow-gpu", "--stop-after-round", "10"], expected=3)
            child("06_audit_train_10", ["--action", "audit", "--scope", "train", "--round", "10"])
            child("07_preview_10", ["--action", "preview", "--round", "10", "--allow-gpu"])
            child("08_test_10", ["--action", "test", "--round", "10", "--allow-gpu"])
            child("09_audit_test_10", ["--action", "test-audit", "--round", "10"])
            audit_r10 = json.loads(
                (Path(configuration["test_output"]) / "round_10/cpu_audit/completed/report.json").read_text()
            )
            preview_r10 = json.loads(
                (Path(configuration["preview"]["output"]) / "completed/preview_manifest.json").read_text()
            )
            atomic(CTL / "results_round_10.json", {"test_audit": audit_r10, "preview": preview_r10})
            status("SUCCESS_R10_PREVIEW_AND_JOINT_TEST_PASS", endpoint=10, metrics=audit_r10["metrics"])
        except BaseException as exc:
            error = traceback.format_exc()
            with (CTL / "FAIL").open("x") as out:
                out.write(error)
            status("FAIL_STOPPED_NO_RETRY", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
