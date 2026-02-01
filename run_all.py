import subprocess

# List of scripts to run in order
pipeline = ['data.py', 'mlr_rf.py', 'dl.py']

print("=== STARTING QSAR ANALYSIS PIPELINE ===")

for script in pipeline:
    print(f"\n--- EXECUTING: {script} ---")
    process = subprocess.run(['python', script], capture_output=True, text=True)
    
    if process.returncode == 0:
        print(process.stdout)
    else:
        print(f"ERROR in {script}:")
        print(process.stderr)

print("=== PIPELINE EXECUTION FINISHED ===")