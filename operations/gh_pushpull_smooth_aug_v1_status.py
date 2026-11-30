"""Read-only status check for GH-PushPull-Smooth-Aug-v1."""
from pathlib import Path
import datetime
import json

ROOT = Path(__file__).resolve().parents[1]
CTL = Path("/home/lzf/ldx/tmp/gh_pushpull_smooth_aug_v1_v2_20261130")


def main():
    print(datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat())
    cfg = json.loads((ROOT / "configs/framework/gh_pushpull_smooth_aug_v1.server.json").read_text())
    for p in (
        CTL / "status.json",
        CTL / "child.json",
        Path(cfg["controls"]["smoke"]) / "status.json",
        Path(cfg["controls"]["train"]) / "status.json",
        CTL / "results_round_10.json",
    ):
        if p.exists():
            print(str(p), p.read_text())
    child = CTL / "child.json"
    if child.exists():
        c = json.loads(child.read_text())
        print("CHILD_EXISTS", Path("/proc", str(c["pid"])).exists())
        log = CTL / (c["label"] + ".log")
        if log.exists():
            with log.open("rb") as h:
                h.seek(max(0, log.stat().st_size - 3500))
                print("LATEST_LOG", h.read().decode(errors="replace"))


if __name__ == "__main__":
    main()
