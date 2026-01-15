# pitch_manager.py
import os
import sys
import numpy as np
import librosa
import torch

# Ensure RVC path is available
current_dir = os.getcwd()
rvc_path = os.path.join(current_dir, "rvc_core")
sys.path.append(rvc_path)

from infer.lib.rmvpe import RMVPE

class PitchManager:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.rmvpe = None
        self._load_rmvpe()

    def _load_rmvpe(self):
        # paths based on your structure
        pt_path = os.path.join("rvc_core", "assets", "rmvpe", "rmvpe.pt")
        if not os.path.exists(pt_path):
             pt_path = os.path.join("rvc_core", "assets", "rmvpe.pt")
        
        print(f"Loading RMVPE for PitchManager from {pt_path}...")
        self.rmvpe = RMVPE(pt_path, is_half=False, device=self.device)

    def get_median_pitch(self, audio_path):
        try:
            audio, sr = librosa.load(audio_path, sr=16000)
            f0 = self.rmvpe.infer_from_audio(audio, thred=0.03)
            f0_clean = f0[f0 > 50] # Filter silence/low rumble
            if len(f0_clean) == 0: return 0
            return np.median(f0_clean)
        except Exception as e:
            print(f"Pitch Error: {e}")
            return 0

    def scan_model_dataset(self, model_name):
        # Points to: data/model_name/rvc_source
        dataset_dir = os.path.join("data", model_name, "rvc_source")
        
        pitches = []
        if not os.path.exists(dataset_dir):
            return 0
            
        files = [f for f in os.listdir(dataset_dir) if f.endswith(".wav")]
        # Limit scan to first 20 files to save time
        for file in files[:20]:
            path = os.path.join(dataset_dir, file)
            p = self.get_median_pitch(path)
            if p > 0: pitches.append(p)
            
        if not pitches: return 0
        return np.median(pitches)

    def calculate_transpose(self, model_name, user_audio_path):
        # 1. Get Model Pitch
        target_hz = self.scan_model_dataset(model_name)
        if target_hz == 0: return 0 # Fallback
        
        # 2. Get User Pitch
        source_hz = self.get_median_pitch(user_audio_path)
        if source_hz == 0: return 0
        
        # 3. Calculate Semitones
        semitones = 12 * np.log2(target_hz / source_hz)
        return round(semitones)
