import sys
import os
import torch
import numpy as np
import soundfile as sf
import json

# Setup paths to find your LLVC modules
current_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, current_dir)
sys.path.insert(0, os.path.join(current_dir, 'LLVC'))

from LLVC.model import Net as Generator

def run_test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Path to your Tom Hardy model and the base speaker file
    user_id = "tom_hardy-M0cZAUOSEoM3fOMIeU8cUDLcsXy1"
    model_path = f"data/{user_id}/checkpoints/G_5000.pth"
    config_path = f"data/{user_id}/config.json"
    input_wav = "assets/base_speaker.wav" 
    output_wav = "test_output.wav"

    if not os.path.exists(input_wav):
        print(f"❌ Error: {input_wav} not found!")
        return

    # 1. Load Config and Model
    with open(config_path, "r") as f:
        config = json.load(f)
    
    model = Generator(**config['model_params']).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict['model'] if 'model' in state_dict else state_dict)
    model.eval()

    # 2. Initialize Persistent Buffers
    with torch.no_grad():
        enc_buf, dec_buf, out_buf = model.init_buffers(1, device)
        conv_ctx = model.convnet_pre.init_ctx_buf(1, device)

    # 3. Load the Base Speaker Audio
    audio, sr = sf.read(input_wav)
    if sr != 16000:
        # LLVC is strictly 16k. If the base speaker isn't 16k, we must resample.
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

    # 4. Chunked Processing (Exactly how the stream works)
    chunk_size = model.L * model.dec_chunk_size
    output_audio = []

    print(f"🚀 Converting {input_wav} using model {model_path}...")

    with torch.no_grad():
        for i in range(0, len(audio) - chunk_size, chunk_size):
            chunk = audio[i:i+chunk_size]
            inp = torch.FloatTensor(chunk).unsqueeze(0).unsqueeze(0).to(device)
            
            # Use the stateful forward pass
            res, enc_buf, dec_buf, out_buf, conv_ctx = model(
                inp, 
                init_enc_buf=enc_buf, 
                init_dec_buf=dec_buf, 
                init_out_buf=out_buf, 
                convnet_pre_ctx=conv_ctx, 
                pad=(not model.lookahead)
            )
            output_audio.append(res.squeeze().cpu().numpy())

    # 5. Save the result
    final_audio = np.concatenate(output_audio)
    sf.write(output_wav, final_audio, 16000)
    print(f"✅ DONE! Saved to: {output_wav}")

if __name__ == "__main__":
    run_test()
