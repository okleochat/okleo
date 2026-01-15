import os
import subprocess
import traceback
import shutil
from pydub import AudioSegment

class VoiceOrchestrator:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.base_dir = os.path.abspath(os.getcwd())
        # Ensure this points to your actual RVC root folder
        self.rvc_path = os.path.join(self.base_dir, "rvc_core") 

        self.user_root = os.path.join(self.base_dir, "data", model_name)
        self.rvc_source_dir = os.path.join(self.user_root, "rvc_source")
        # Logs go inside the RVC folder structure
        self.exp_dir = os.path.join(self.rvc_path, "logs", model_name)

        os.makedirs(self.rvc_source_dir, exist_ok=True)
        os.makedirs(self.exp_dir, exist_ok=True)

    def prepare_audio(self, input_path: str):
        """Converts input audio to standard wav for RVC."""
        print(f"--- Preparing Audio: {input_path} ---")
        audio = AudioSegment.from_file(input_path)
        # RVC v2 48k typically expects 48000Hz mono
        audio = audio.set_frame_rate(48000).set_channels(1)
        out = os.path.join(self.rvc_source_dir, "reference.wav")
        audio.export(out, format="wav")
        return out
    
    def generate_filelist(self):
        """Generates the 5-column filelist.txt, including MUTE/SILENCE entries."""
        gt_wavs_dir = os.path.join(self.exp_dir, "0_gt_wavs")
        feature_dir = os.path.join(self.exp_dir, "3_feature768")
        f0_dir = os.path.join(self.exp_dir, "2a_f0")
        f0f_dir = os.path.join(self.exp_dir, "2b-f0nsf")
        filelist_path = os.path.join(self.exp_dir, "filelist.txt")

        valid_entries = []
    
        # 1. Validation
        for d in [gt_wavs_dir, feature_dir, f0_dir, f0f_dir]:
            if not os.path.exists(d):
                print(f"[ERROR] Directory missing: {d}")
                raise FileNotFoundError(f"Missing required data folder: {os.path.basename(d)}")

        # 2. Match User Files
        files = sorted([f for f in os.listdir(gt_wavs_dir) if f.endswith(".wav")])
    
        for filename in files:
            # RVC naming convention: filename.wav -> feature filename.npy
            basename_with_ext = filename 
            basename_no_ext = filename.replace(".wav", "") 
        
            wav_path = os.path.join(gt_wavs_dir, basename_with_ext)
            npy_path = os.path.join(feature_dir, f"{basename_no_ext}.npy")
            f0_path = os.path.join(f0_dir, f"{basename_with_ext}.npy")
            f0f_path = os.path.join(f0f_dir, f"{basename_with_ext}.npy")
        
            if os.path.exists(npy_path) and os.path.exists(f0_path) and os.path.exists(f0f_path):
                valid_entries.append(f"{wav_path}|{npy_path}|{f0_path}|{f0f_path}|0")
    
        # 3. Add Mute/Silence Entries (CRITICAL UPDATE)
        # We look for the 'mute' folder in logs. Standard RVC includes this.
        mute_dir = os.path.join(self.rvc_path, "logs", "mute")
        
        # Paths based on standard RVC 'mute' folder structure
        mute_wav = os.path.join(mute_dir, "0_gt_wavs", "mute48k.wav")
        mute_feat = os.path.join(mute_dir, "3_feature768", "mute.npy")
        mute_f0 = os.path.join(mute_dir, "2a_f0", "mute.wav.npy")
        mute_f0nsf = os.path.join(mute_dir, "2b-f0nsf", "mute.wav.npy")

        if os.path.exists(mute_wav) and os.path.exists(mute_feat):
            # We add the mute entry twice (common RVC practice for stability)
            mute_entry = f"{mute_wav}|{mute_feat}|{mute_f0}|{mute_f0nsf}|0"
            valid_entries.append(mute_entry)
            valid_entries.append(mute_entry)
            print("[INFO] Added silence/mute data to filelist.")
        else:
            print(f"[WARNING] Mute data not found at {mute_dir}. Training may produce static in silence.")

        if not valid_entries:
            raise Exception("No valid file pairs found. Check if feature extraction succeeded.")

        with open(filelist_path, "w", encoding="utf-8") as f:
            f.write("\n".join(valid_entries))
        
        print(f"[INFO] Generated filelist.txt with {len(valid_entries)} entries.")

    def execute(self, reference_audio_path: str):
        try:
            print(f"--- [START] Orchestration for {self.model_name} ---")

            # --- 0. ENV SETUP ---
            rvc_env = os.environ.copy()
            rvc_env["PYTHONPATH"] = f"{self.rvc_path}:{rvc_env.get('PYTHONPATH', '')}"
            rvc_env["TORCH_LOAD_WEIGHTS_ONLY"] = "FALSE"

            # --- 1. PREPARE AUDIO ---
            self.prepare_audio(reference_audio_path)

            # --- 2. RVC PREPROCESSING ---
            print("--- Running Preprocess ---")
            # Changed 3.7 to 3.0 to match Colab standard (safer split length)
            subprocess.run(
                f"python infer/modules/train/preprocess.py {self.rvc_source_dir} 48000 2 {self.exp_dir} False 3.0", 
                env=rvc_env, cwd=self.rvc_path, shell=True, check=True
            )

            # --- 3. EXTRACT F0 ---
            print("--- Extracting F0 ---")
            subprocess.run(
                f"python infer/modules/train/extract/extract_f0_print.py {self.exp_dir} 2 rmvpe", 
                env=rvc_env, cwd=self.rvc_path, shell=True, check=True
            )

            # --- 4. EXTRACT FEATURES ---
            print("--- Extracting Features ---")
            subprocess.run(
                f"python infer/modules/train/extract_feature_print.py cuda:0 1 0 {self.exp_dir} v2 False", 
                env=rvc_env, cwd=self.rvc_path, shell=True, check=True
            )

            # --- 4.5 GENERATE FILELIST (Updated) ---
            print("--- Generating Filelist ---")
            self.generate_filelist()

            # 4.6 ---- Create Config ----
            config_src = os.path.join(self.rvc_path, "configs", "v2", "48k.json") 
            config_dst = os.path.join(self.exp_dir, "config.json")
            if not os.path.exists(config_dst):
                # Ensure we have a default config to copy
                if os.path.exists(config_src):
                    shutil.copy(config_src, config_dst)
                    print("   ✅ Config.json initialized.")
                else:
                    print(f"[WARNING] Could not find base config at {config_src}")

            # --- 5. RVC TRAINING ---
            print("--- Training RVC Target Voice ---")
            cmd_t = (
                f"python infer/modules/train/train.py -se 25 -te 250 "
                f"-pg assets/pretrained_v2/f0G48k.pth -pd assets/pretrained_v2/f0D48k.pth "
                f"-g 0 -bs 4 -e {self.model_name} -sr 48k -sw 0 -v v2 -f0 1 -l 0 -c 0"
            )
            subprocess.run(cmd_t, env=rvc_env, cwd=self.rvc_path, shell=True, check=True)

            # --- 6. INDEX TRAINING ---
            print("--- Training Index ---")
            try:
                feature_dir_for_index = os.path.join(self.exp_dir, "3_feature768")
                
                # The script you cat'd takes the feature dir as the first argument
                index_cmd = f"python tools/infer/train-index-v2.py {feature_dir_for_index}"
                
                print(f"Running index command: {index_cmd}")
                subprocess.run(index_cmd, env=rvc_env, cwd=self.rvc_path, shell=True, check=True)
                
                # Based on the script provided, it saves to logs/model_name/added_IVF...index
                print(f"--- [SUCCESS] Index generated. Check {self.exp_dir} for added_*.index file ---")
                
            except subprocess.CalledProcessError as e:
                print(f"[WARNING] Index training failed with code {e.returncode}. Is 'sklearn' installed?")
                print(f"Command was: {e.cmd}")

            print(f"[DONE] RVC training complete: {self.model_name}")

        except subprocess.CalledProcessError as e:
            print(f"[FATAL] Subprocess failed with return code {e.returncode}")
            print(f"Command: {e.cmd}")
            traceback.print_exc()
            raise
        except Exception:
            print("[FATAL] RVC training failed")
            traceback.print_exc()
            raise
