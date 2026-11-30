"""Preflight -> Smoke/audit -> Joint Smoke/audit -> R10 train -> R10 audit -> R10 Joint Test/audit."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PY = "/home/lzf/ldx/envs/tbps-image/bin/python"
CFG = ROOT / "configs/framework/gh_pushpull_smooth_aug_v1.server.json"
CTL = Path("/home/lzf/ldx/tmp/gh_pushpull_smooth_aug_v1_v2_20261130")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def atomic(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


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
                    [PY, "-u", "-B", str(ROOT / "operations/gh_pushpull_smooth_aug_v1.py"),
                     "--config", str(CFG), *args],
                    cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                )
                atomic(CTL / "child.json", {"pid": p.pid, "label": label, "time": time.time()})
                rc = p.wait()
            (CTL / (label + ".exit")).write_text(str(rc) + "\n")
            require(rc == expected, f"{label} exit {rc}, expected {expected}; stopped without retry")

        try:
            child("00_cpu_preflight", ["--action", "preflight", "--scope", "train"])
            child("01_smoke", ["--action", "smoke", "--allow-gpu"])
            child("02_smoke_audit", ["--action", "audit", "--scope", "smoke"])
            child("03_joint_smoke", ["--action", "test-smoke", "--round", "1", "--allow-gpu"])
            child("04_joint_smoke_audit", ["--action", "test-smoke-audit", "--round", "1"])
            child("05_train_to_10", ["--action", "train", "--allow-gpu", "--stop-after-round", "10"], expected=3)
            child("06_audit_train_10", ["--action", "audit", "--scope", "train", "--round", "10"])
            child("07_test_10", ["--action", "test", "--round", "10", "--allow-gpu"])
            child("08_audit_test_10", ["--action", "test-audit", "--round", "10"])
            audit_r10 = json.loads(
                (Path(configuration["test_output"]) / "round_10/cpu_audit/completed/report.json").read_text()
            )
            train_r10 = json.loads(
                (Path(configuration["audits"]["train"]) / "round_10/completed/report.json").read_text()
            )
            atomic(CTL / "results_round_10.json", {
                "test_audit": audit_r10,
                "latest_bank_audit": train_r10["latest_bank_audit"]["augmentation"],
            })
            status("SUCCESS_R10_JOINT_TEST_PASS", endpoint=10, metrics=audit_r10["metrics"])
        except BaseException as exc:
            error = traceback.format_exc()
            with (CTL / "FAIL").open("x") as out:
                out.write(error)
            status("FAIL_STOPPED_NO_RETRY", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
