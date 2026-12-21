"""Generate dataset, fit reference model, evaluate, write outputs/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from defectlens.cli import run_demo

if __name__ == "__main__":
    run_demo()
