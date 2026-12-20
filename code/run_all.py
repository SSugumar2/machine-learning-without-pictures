# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
# Runs every code file and reports the result.  Usage: python code/run_all.py
import pathlib
import subprocess
import sys

here = pathlib.Path(__file__).parent
files = sorted(p for p in here.glob("*/*.py"))
bad = []
for p in files:
    r = subprocess.run([sys.executable, "-B", str(p)], capture_output=True, text=True)
    passed = r.stdout.count("PASS: ")
    print(f"{'PASS' if r.returncode == 0 else 'FAIL'}: {p.parent.name}/{p.name}, {passed} checks")
    if r.returncode:
        bad.append(p.name)
        print(r.stdout, r.stderr)
print(f"{len(files)} files, {len(bad)} failed.")
sys.exit(1 if bad else 0)
