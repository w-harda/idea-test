"""Explicit entrypoint for GH-Temporal-Cosine-Smooth-Aug5-v1."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbps.temporal_cosine_smooth.run import main
if __name__ == "__main__":
    main()
