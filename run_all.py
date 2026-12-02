"""Run the full analysis in dependency order, then the tests.

00 July timing audit -> 01 rolling backtest -> 02 segment diagnostics -> 04 July generalization audit ->
05 clean selection -> 06 random FREE_SHIP benchmark -> 07 blend validation -> 08 why FREE_SHIP is hard to beat ->
09 policy selection -> 03 July deployment (uses the 09 decision) -> pytest
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["00_verify_july_timing", "01_backtest", "02_segment_diagnostics", "04_july_generalizability", "05_clean_selection",
         "06_random_freeship_benchmark", "07_blend_validation", "08_why_free_ship", "09_policy_selection", "03_july_policy"]
for step in STEPS:
    print(f"\n===== scripts/{step}.py =====", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / f"{step}.py")], check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", str(ROOT / "tests")], check=True)
