"""Rebuild everything from the raw data:  python run_all.py"""
import subprocess
import sys
from pathlib import Path

for s in ["01_prepare_hwai", "02_prepare_external", "03_train_classical", "04_train_distilbert",
          "05_evaluate", "06_figures", "07_build_notebook", "08_build_report"]:
    print(f"\n===== {s} =====", flush=True)
    subprocess.run([sys.executable, str(Path(__file__).parent / "src" / f"{s}.py")], check=True)
