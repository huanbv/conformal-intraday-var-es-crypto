"""Run the conformal layer, the benchmarks and the evaluation from the stored base forecasts (results/wf_<year>_<horizon>.parquet), in order.

    python run_all.py            # everything
    python run_all.py --no-tune  # keep results/tuned.json

Steps: rate selection on 2022 (risk.py tune), calibration and benchmarks on the test years (risk.py run), evaluation tables (analyze.py),
the controlled study at matched rates (rate_study.py), a recomputation of one asset compared with the stored results (verify_repro.py),
and the numerical check of Propositions 1 to 3 (check_propositions.py).
"""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def step(*args):
    t0 = time.time()
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)
    print(f"   done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    if "--no-tune" not in sys.argv:
        step("risk.py", "tune")
    step("risk.py", "run")
    step("analyze.py")
    step("rate_study.py")
    step("verify_repro.py")
    step("check_propositions.py")
    print("ALL STEPS DONE")
