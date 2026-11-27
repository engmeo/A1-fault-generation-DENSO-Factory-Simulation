import subprocess, sys
with open("demo_output.txt", "w") as f:
    r = subprocess.run([sys.executable, "-u", "-c",
                        "import sys; sys.path.insert(0, '.'); from scripts.run_sensor_drift_demo import main; main()"],
                       stdout=f, stderr=subprocess.STDOUT, timeout=300,
                       cwd=r"c:\A1-fault-generation")
    f.write("\nRC: " + str(r.returncode) + "\n")
sys.exit(r.returncode)
