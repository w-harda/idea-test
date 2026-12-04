"""一次性Smoke→第10轮→Joint Test_10→三方对比；任何真实错误停止，无重试/外部进程干预。"""
from pathlib import Path
import argparse, fcntl, json, os, subprocess, time

ROOT = Path(__file__).resolve().parents[1]
PY = "/home/lzf/ldx/envs/tbps-image/bin/python"
CFG = ROOT / "configs/framework/gh_fixed_jvp_hsync_aug_v1_attempt2.server.json"
CTL = Path("/home/lzf/ldx/tmp/gh_fixed_jvp_hsync_aug_v1_attempt2_r10_20261204")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-authorized-r10", action="store_true")
    a = ap.parse_args()
    if not a.allow_authorized_r10:
        raise ValueError("explicit Round-10-only H-Sync authorization required")
    CTL.mkdir(parents=True, exist_ok=True)
    with (CTL / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLCONFIGDIR": str(CTL / "matplotlib"),
            "XDG_CACHE_HOME": str(CTL / "cache"),
            "CUDA_CACHE_PATH": str(CTL / "cuda_cache"),
        }

        def status(phase, **extra):
            v = {"phase": phase, "time": time.time(), "max_round": 10, **extra}
            tmp = CTL / "status.pending"
            tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2))
            os.replace(tmp, CTL / "status.json")
            with (CTL / "status.log").open("a") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S") + " " + phase + "\n")

        def child(label, args, expected=0):
            status(label)
            with (CTL / (label + ".log")).open("x") as out:
                p = subprocess.Popen(
                    [PY, "-u", "-B", str(ROOT / "operations/gh_fixed_jvp_hsync_aug_v1.py"), "--config", str(CFG), *args],
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
                (CTL / "child.json").write_text(json.dumps({"pid": p.pid, "label": label, "time": time.time()}))
                rc = p.wait()
            (CTL / (label + ".exit")).write_text(str(rc) + "\n")
            if rc != expected:
                raise RuntimeError(label + " exit " + str(rc) + " expected " + str(expected) + "; stopped without retry")

        with (CTL / "started.json").open("x") as f:
            json.dump(
                {
                    "pid": os.getpid(),
                    "ppid": os.getppid(),
                    "pgid": os.getpgid(0),
                    "sid": os.getsid(0),
                    "tty": os.ttyname(0) if os.isatty(0) else None,
                    "time": time.time(),
                    "configuration_sha256": __import__("hashlib").sha256(CFG.read_bytes()).hexdigest(),
                    "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "max_round": 10,
                },
                f,
            )
        try:
            child("01_smoke", ["--action", "smoke", "--allow-gpu"])
            child("02_smoke_audit", ["--action", "audit", "--scope", "smoke"])
            child("03_joint_smoke", ["--action", "test-smoke", "--round", "1", "--allow-gpu"])
            child("04_joint_smoke_audit", ["--action", "test-smoke-audit", "--round", "1"])
            child("train_to_10", ["--action", "train", "--allow-gpu", "--stop-after-round", "10"], expected=3)
            child("audit_train_10", ["--action", "audit", "--scope", "train", "--round", "10"])
            child("test_10", ["--action", "test", "--round", "10", "--allow-gpu"])
            child("audit_test_10", ["--action", "test-audit", "--round", "10"])
            child("compare_10", ["--action", "report", "--round", "10"])
            cfg = json.loads(CFG.read_text())
            q = Path(cfg["test_output"]) / "round_10/cpu_audit/completed/report.json"
            rows = [json.loads(q.read_text())] if q.exists() else []
            (CTL / "results_so_far.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
            status("SUCCESS_ROUND_10_ONLY_STOPPED", endpoint=10)
        except SystemExit:
            raise
        except BaseException as e:
            status("FAIL_STOPPED_NO_RETRY", error=repr(e))
            raise


if __name__ == "__main__":
    main()
