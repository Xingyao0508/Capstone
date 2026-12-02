"""Run the full analysis in order: backtest -> diagnostics -> July policy -> July generalizability -> clean selection -> tests."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for step in ["scripts/01_backtest.py", "scripts/02_segment_diagnostics.py", "scripts/03_july_policy.py",
             "scripts/04_july_generalizability.py", "scripts/05_clean_selection.py"]:
    print(f"\n===== {step} =====", flush=True)
    subprocess.run([sys.executable, str(ROOT / step)], check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], check=True)
