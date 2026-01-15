import sys
import os
import torch
import torchaudio
import json

# --- 1. SYSTEM PATH SETUP ---
# This ensures Python can find the LLVC folder and its internal modules
current_dir = os.path.abspath(os.path.dirname(__file__))
llvc_path = os.path.join(current_dir, 'LLVC')
sys.path.insert(0, current_dir)
sys.path.insert(0, llvc_path)

try:
    from LLVC.model import Net as Generator
    print("✅ Successfully imported LLVC Generator")
except Exception as e:
    print(f"❌ Import Error: {e}")
    sys.exit(1)

def test_inference():
    # --- 2. FILE AND MODEL SETTINGS ---
    USER_ID = "tom_hardy-M0cZAUOSEoM3fOMIeU8cUDLcsXy1"
    BASE_DIR = os.path.join(current_dir, "data", USER_ID)
    CHECKPOINT = os.path.join(BASE_DIR, "checkpoints", "G_5000.pth")
    CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
    
    # Input is your Morgan Freeman file; Output is the result
    INPUT_WAV = os.path.join(current_dir, "assets", "morgan_freeman.wav")
    OUTPUT_WAV = "morgan_to_hardy_test.wav"

    if not os.path.exists(INPUT_WAV):
        print(f"❌ Error: Could not find input file at {INPUT_WAV}")
        return

    # --- 3. LOAD CONFIGURATION ---
    if not os.path.exists(CONFIG_PATH):
        print(f"❌ Error: Config file missing at {CONFIG_PATH}")
        return

    with open(CONFIG_PATH, "r") as f:
        full_config = json.load(f)
    
    # We unpack 'model_params' directly into the Generator
    model_params = full_config['model_params']
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # --- 4. INITIALIZE MODEL & LOAD WEIGHTS ---
    model = Generator(**model_params).to(device)
    
    print(f"⏳ Loading Tom Hardy weights (Step 5000) from: {os.path.basename(CHECKPOINT)}")
    if not os.path.exists(CHECKPOINT):
        print(f"❌ Error: Checkpoint {CHECKPOINT} not found!")
        return

    state = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    # Handle both raw state_dicts and 'model' wrapped dictionaries
    actual_weights = state['model'] if 'model' in state else state
    model.load_state_dict(actual_weights)
    model.eval()

    # --- 5. AUDIO PRE-PROCESSING ---
    print(f"👉 Processing input: {os.path.basename(INPUT_WAV)}")
    wav, sr = torchaudio.load(INPUT_WAV)
    
    # LLVC requires 16,000Hz Mono
    if sr != 16000:
        wav = torchaudio.transforms.Resample(sr, 16000)(wav)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    
    # Input must be [Batch, Channels, Time] -> [1, 1, Samples]
    inp = wav.unsqueeze(0).to(device)

    # --- 6. RUN NEURAL CONVERSION ---
    print("🚀 Converting: Morgan Freeman ➔ Tom Hardy...")
    with torch.no_grad():
        # LLVC's forward() returns (output_audio, enc_buf, dec_buf, out_buf, ctx)
        # We only need the first element (the audio)
        model_output = model(inp)
        res = model_output[0]
        
    # --- 7. FORMAT AND SAVE OUTPUT ---
    # The fix: Ensure output is 2D [1, samples] so torchaudio doesn't crash
    final_audio = res.squeeze(0).cpu().view(1, -1)
    
    torchaudio.save(OUTPUT_WAV, final_audio, 16000)
    
    print(f"\n✨ CONVERSION COMPLETE!")
    print(f"Resulting file: {os.path.join(current_dir, OUTPUT_WAV)}")

if __name__ == "__main__":
    test_inference()
