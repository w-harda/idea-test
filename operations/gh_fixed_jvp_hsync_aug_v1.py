"""Fixed-JVP + H-Sync 10轮实验：来源预检、授权训练、独立审计及原生Joint对比。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbps.fixed_jvp_hsync_aug.run import main

if __name__ == "__main__":
    main()
