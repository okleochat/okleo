import os
import subprocess
import sys

# --- CONFIG ---
BASE_DIR = os.path.abspath(os.getcwd())
RVC_PATH = os.path.join(BASE_DIR, "rvc_core")

# Input/Output
INPUT_AUDIO = os.path.join(BASE_DIR, "assets/morgan_freeman.wav")
OUTPUT_WAV = os.path.join(BASE_DIR, "rvc_debug_output.wav")

# THE EXACT FILENAME FROM YOUR LS COMMAND
MODEL_NAME = "russel_v1_test.pth" 

def run_debug():
    print(f"--- Starting RVC Debug Inference ---")
    print(f"Input: {INPUT_AUDIO}")
    print(f"Using Model: {MODEL_NAME}")
    
    if not os.path.exists(INPUT_AUDIO):
        print(f"Error: Input file {INPUT_AUDIO} not found! Run the wget command first.")
        return

    # Prepare environment
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{RVC_PATH}:{env.get('PYTHONPATH', '')}"
    
    # We use 'rmvpe' as the pitch extractor because it's the best at reducing metallic noise
    cmd = [
        "python3", "tools/infer_cli.py",
        "--input_path", INPUT_AUDIO,
        "--opt_path", OUTPUT_WAV,
        "--model_name", MODEL_NAME,
        "--f0method", "rmvpe",
        "--device", "cuda:0",
        "--is_half", "True",
        "--filter_radius", "3",
        "--resample_sr", "0",
        "--index_rate", "0.5",  # Lowered to 0.5 to reduce "robotic" artifacts
        "--protect", "0.33"
    ]

    try:
        subprocess.run(cmd, cwd=RVC_PATH, env=env, check=True)
        print(f"\n--- SUCCESS ---")
        print(f"Check your file here: {OUTPUT_WAV}")
    except subprocess.CalledProcessError as e:
        print(f"\n--- FAILED ---")
        print(f"RVC exit code: {e.returncode}. Check if the .pth is inside rvc_core/assets/weights/")

if __name__ == "__main__":
    run_debug()
