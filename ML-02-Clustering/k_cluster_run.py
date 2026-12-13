import subprocess
import sys

steps = [
    "load_data.py",
    "preprocess.py",
    "k_mean.py",
    "tune_kmean.py",
    "evaluation.py",
    "plot_result.py",
]

for step in steps:
    print("\n==========", step, "==========")
    subprocess.run([sys.executable, step], check=True)

print("\nDone! See results/ (csv) and figures/ (png)")
