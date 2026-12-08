"""Reconstruct and check archived numerical results without GPU inference."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CHECKS = [
    ("MRBI geometry and selective validation", "verify_mrbi_stage48.py", []),
    ("Matched residual evaluation", "adaptive_query/verify_adaptive_query.py", []),
    ("Calibration reuse", "persistence/verify_persistence.py", []),
    ("Extended reuse and ImageNet training", "stage54/verify_stage54.py", []),
    ("ImageNet accuracy tests", "stage54/verify_imagenet_accuracy.py", []),
    ("Secondary comparisons", "verify_secondary_stage45.py", []),
    ("Directional error", "directional/summarize_directional_stage39.py", []),
    ("ImageNet paired comparisons", "imagenet_paired/analyze_paired.py", []),
    ("Fixed-budget multistart", "multistart/summarize_multistart.py", ["multistart"]),
]

def main():
    # tu nek putanje ostanu kak jesu, svaki check cita svoje fileove
    for name, script, args in CHECKS:
        print(f"\n=== {name} ===", flush=True)
        # keep archived inputs constaant; dont re-run training here
        subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, check=True)
    print("\nAll archived numerical checks completed.", flush=True)

if __name__ == "__main__":
    main()
