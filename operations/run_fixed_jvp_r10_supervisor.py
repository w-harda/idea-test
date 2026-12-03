"""仅执行至第10轮（含Smoke、第10轮训练/审计、第10轮Joint Test/审计及对比），完成后停止。"""
from pathlib import Path
import argparse, fcntl, json, os, subprocess, time

ROOT = Path(__file__).resolve().parents[1]
PY = "/home/lzf/ldx/envs/tbps-image/bin/python"
CFG = ROOT / "configs/framework/gh_fixed_jvp_pushpull_aug_v1.server.json"
OUT = Path("/home/lzf/ldx/outputs/tbps-framework-gh-fixed-jvp-pushpull-aug-v1-20261203")
CTL = Path("/home/lzf/ldx/tmp/gh_fixed_jvp_pushpull_aug_v1_r10_20261203")


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def check_no_failures():
    roots = [
        OUT / "smoke",
        OUT / "train",
        OUT / "test/smoke",
        OUT / "test/round_10",
    ]
    for d in roots:
        if d.exists():
            fails = list(d.glob("FAIL*"))
            if fails:
                raise RuntimeError(f"existing FAIL marker detected without auto-retry: {fails[0]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-authorized-r10", action="store_true")
    ap.add_argument("--wait-pid", type=int, default=0)
    a = ap.parse_args()
    if not a.allow_authorized_r10:
        raise ValueError("explicit Round-10-only authorization required")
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
                    [PY, "-u", "-B", str(ROOT / "operations/gh_fixed_jvp_pushpull_aug_v1.py"), "--config", str(CFG), *args],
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
                    "wait_pid": a.wait_pid,
                },
                f,
            )

        try:
            if a.wait_pid > 0 and pid_alive(a.wait_pid):
                status("waiting_active_child", wait_pid=a.wait_pid)
                while pid_alive(a.wait_pid):
                    time.sleep(5)

            check_no_failures()
            stages = [
                ("01_smoke", OUT / "smoke/generated/manifest.json", OUT / "smoke", ["--action", "smoke", "--allow-gpu"], 0),
                ("02_smoke_audit", OUT / "smoke_cpu_audit/completed/manifest.json", OUT / "smoke_cpu_audit", ["--action", "audit", "--scope", "smoke"], 0),
                ("03_joint_smoke", OUT / "test/smoke/completed/manifest.json", OUT / "test/smoke", ["--action", "test-smoke", "--round", "1", "--allow-gpu"], 0),
                ("04_joint_smoke_audit", OUT / "test/smoke/cpu_audit/completed/manifest.json", OUT / "test/smoke/cpu_audit", ["--action", "test-smoke-audit", "--round", "1"], 0),
                ("train_to_10", OUT / "train/stopped_10/manifest.json", OUT / "train", ["--action", "train", "--allow-gpu", "--stop-after-round", "10"], 3),
                ("audit_train_10", OUT / "train_cpu_audit/round_10/completed/manifest.json", OUT / "train_cpu_audit/round_10", ["--action", "audit", "--scope", "train", "--round", "10"], 0),
                ("test_10", OUT / "test/round_10/completed/manifest.json", OUT / "test/round_10", ["--action", "test", "--round", "10", "--allow-gpu"], 0),
                ("audit_test_10", OUT / "test/round_10/cpu_audit/completed/manifest.json", OUT / "test/round_10/cpu_audit", ["--action", "test-audit", "--round", "10"], 0),
                ("compare_10", OUT / "comparison/through_10/manifest.json", OUT / "comparison/through_10", ["--action", "report", "--round", "10"], 0),
            ]
            for label, done_manifest, target_dir, args, expected in stages:
                check_no_failures()
                if done_manifest.exists():
                    continue
                if target_dir.exists():
                    raise RuntimeError(f"partial directory without completion manifest ({target_dir}); stopped without retry")
                child(label, args, expected=expected)

            q = OUT / "test/round_10/cpu_audit/completed/report.json"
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
