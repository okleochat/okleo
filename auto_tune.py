import os
import sys
import numpy as np
import torch
import librosa
import soundfile as sf

# 1. Setup paths so we can import the RVC modules
current_dir = os.getcwd()
sys.path.append(os.path.join(current_dir, "rvc_core"))

# 2. Import the RMVPE class you found
try:
    from infer.lib.rmvpe import RMVPE
except ImportError:
    print("Error: Could not find rvc_core/infer/lib/rmvpe.py. Make sure you are in ~/voice-engine")
    sys.exit(1)

def get_median_pitch(audio_path, rmvpe_model):
    """
    Extracts the median F0 (pitch) from an audio file, ignoring silence.
    """
    try:
        # Load audio and resample to 16k (Required by RMVPE)
        audio, sr = librosa.load(audio_path, sr=16000)
        
        # Convert to numpy and then tensor if needed, but RMVPE handles numpy
        # The infer_from_audio expects a numpy array or tensor
        f0 = rmvpe_model.infer_from_audio(audio, thred=0.03)
        
        # Filter out 0 (silence) and extremely low frequencies (< 50Hz)
        f0_clean = f0[f0 > 50]
        
        if len(f0_clean) == 0:
            return 0
            
        return np.median(f0_clean)
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return 0

def scan_dataset(directory, rmvpe_model):
    """
    Scans an entire directory of wav files to get the Model's "Base Pitch"
    """
    pitches = []
    print(f"--- Scanning Dataset: {directory} ---")
    files = [f for f in os.listdir(directory) if f.endswith(".wav")]
    
    for idx, file in enumerate(files):
        path = os.path.join(directory, file)
        pitch = get_median_pitch(path, rmvpe_model)
        if pitch > 0:
            pitches.append(pitch)
        
        # Optional: Print progress every 10 files
        if idx % 10 == 0:
            print(f"Processed {idx}/{len(files)}...")

    if not pitches:
        raise Exception("No valid pitch detected in dataset.")
        
    return np.median(pitches)

def calculate_transpose(target_hz, source_hz):
    """
    Calculates semitone shift required.
    """
    if source_hz == 0 or target_hz == 0:
        return 0
    semitones = 12 * np.log2(target_hz / source_hz)
    return round(semitones)

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # CONFIGURATION
    # 1. Path to your RMVPE .pt model (You need to verify this path exists)
    rmvpe_pt_path = "rvc_core/assets/rmvpe/rmvpe.pt" 
    
    # 2. Path to Russel's Training Data (The wav files)
    model_data_dir = "data/russel-oABstNmhjCQzDEssM4UxsjicJmf2/rvc_source"
    
    # 3. Path to the User's recorded sample (Change this to test)
    user_audio_path = "assets/base_speaker.wav" 

    # INIT MODEL
    print("Loading RMVPE Model...")
    if not os.path.exists(rmvpe_pt_path):
        # Fallback for some directory structures
        rmvpe_pt_path = "rvc_core/assets/rmvpe.pt"
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rmvpe = RMVPE(rmvpe_pt_path, is_half=False, device=device)

    # STEP 1: Get Target Pitch (Russell)
    # Ideally, you run this ONCE and save the value (e.g. 110Hz) to a config file
    print(f"Calculating Base Pitch for Model: {model_data_dir}")
    target_pitch = scan_dataset(model_data_dir, rmvpe)
    print(f"✅ MODEL BASE PITCH: {target_pitch:.2f} Hz")

    # STEP 2: Get Source Pitch (User)
    if os.path.exists(user_audio_path):
        print(f"Calculating Pitch for User: {user_audio_path}")
        source_pitch = get_median_pitch(user_audio_path, rmvpe)
        print(f"✅ USER PITCH: {source_pitch:.2f} Hz")

        # STEP 3: Calculate
        transpose_val = calculate_transpose(target_pitch, source_pitch)
        print("------------------------------------------------")
        print(f"Recommended Transpose Setting: {transpose_val}")
        print("------------------------------------------------")
    else:
        print(f"⚠️ User file '{user_audio_path}' not found. Please record a test sample.")
