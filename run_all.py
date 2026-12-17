"""Run every script and write its printed output to output/<script>.txt.

Usage:  python run_all.py
Compare the results with expected_output/ (Monte Carlo values agree to the quoted
statistical accuracy; all other values agree to the printed digits).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["s1_parallel_temperature.py", "s1_coil_magnet.py", "s2_conditioned_ft.py", "s3_offline_bound.py",
           "s4_realtime_bound.py", "s5_cold_resistor_di.py", "s6_offline_damping.py",
           "s7_optical_loss.py", "fig2_tradeoff.py"]

if __name__ == "__main__":
    out = os.path.join(HERE, "output")
    os.makedirs(out, exist_ok=True)
    for name in SCRIPTS:
        args = [sys.executable, os.path.join(HERE, "scripts", name)]
        if name.startswith("fig"):
            args.append(out)
        res = subprocess.run(args, cwd=os.path.join(HERE, "scripts"),
                             capture_output=True, text=True)
        with open(os.path.join(out, name.replace(".py", ".txt")), "w") as f:
            f.write(res.stdout)
        status = "ok" if res.returncode == 0 else "FAILED"
        print(f"{name:28s} {status}")
        if res.returncode != 0:
            print(res.stderr)
