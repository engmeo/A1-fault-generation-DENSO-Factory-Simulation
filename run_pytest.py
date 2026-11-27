import subprocess, sys, os

def run_case(name, args, timeout=600):
    with open(f"pytest_{name}.txt", "w") as f:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        r = subprocess.run([sys.executable, "-u", "-m", "pytest", "-s"] + args,
                           stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=env)
        f.write("\nRC: " + str(r.returncode) + "\n")
    return r.returncode

# Run the full sensor_drift test suite
rc = run_case("sensor_drift_full", ["tests/test_sensor_drift.py", "-q", "--tb=short"], timeout=600)
print("sensor_drift_full rc:", rc)
sys.exit(rc)
