# =========================
# inference.py (DROP-IN READY)
# =========================
# High-Quality Realtime RVC Inference
# FIXES: Clicks, Pops, Stuttering, and Latency
# METHOD: Rolling Context + GPU Resampling
# NOTE: Preserves your pathing and calling conventions exactly.

import os
import sys
import traceback
import numpy as np
import torch
import torchaudio.transforms as T
from collections import deque
from multiprocessing import Queue
from typing import Optional

# --------------------------------------------------
# PATH SETUP (PRESERVED)
# --------------------------------------------------
BASE_DIR = os.path.abspath(os.getcwd())
RVC_PATH = os.path.join(BASE_DIR, "rvc_core")

if RVC_PATH not in sys.path:
    sys.path.insert(0, RVC_PATH)

# --------------------------------------------------
# RVC IMPORTS
# --------------------------------------------------
from configs.config import Config
from tools.rvc_for_realtime import RVC

# --------------------------------------------------
# CONSTANTS & CONFIGURATION
# --------------------------------------------------
IN_SR = 44100          # Input Sample Rate (Browser/Microphone)
HUBERT_SR = 16000      # RVC Internal Sample Rate (Fixed)
MODEL_SR = 40000       # Fallback model SR

# LATENCY VS QUALITY TUNING
BLOCK_SIZE = 4096      # samples at IN_SR
HISTORY_LEN_16K = 4800 # frames at 16k (~300ms)

# --------------------------------------------------
# ENGINE
# --------------------------------------------------
class RVCRealtimeEngine:
    def __init__(self, model_name: str, transpose: int = 0, device: Optional[str] = None):
        self.model_name = model_name
        self.transpose = transpose

        # Device detection (allow override)
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        if self.device == "cpu":
            print("WARNING: Running RVC on CPU. Latency will be high.")

        # Queues (some RVC implementations expect these)
        self.inp_q = Queue()
        self.opt_q = Queue()

        # Config Setup
        self.config = Config()
        self.config.device = torch.device(self.device)
        self.config.is_half = (self.device != "cpu" and torch.cuda.is_available())
        self.config.use_jit = False

        # Paths (preserved)
        self.weights_root = os.path.join(RVC_PATH, "assets", "weights")
        self.logs_root = os.path.join(RVC_PATH, "logs")

        # Runtime Buffers
        self.input_buffer = deque()
        self.history_len = HISTORY_LEN_16K
        self.history_buffer = torch.zeros(self.history_len, dtype=torch.float32, device=self.config.device)

        # Load Model and resamplers
        self._load_model_path()
        self._find_index_path()
        self._init_rvc()
        self._init_resamplers()

    # --------------------------------------------------
    # INITIALIZATION HELPERS
    # --------------------------------------------------
    def _load_model_path(self):
        self.pth_path = None
        if not os.path.exists(self.weights_root):
            raise FileNotFoundError(f"Weights directory not found: {self.weights_root}")

        for f in os.listdir(self.weights_root):
            if self.model_name in f and f.endswith(".pth"):
                self.pth_path = os.path.join(self.weights_root, f)
                break

        if not self.pth_path:
            raise FileNotFoundError(f"Model '{self.model_name}' not found in {self.weights_root}")
        print(f"RVC: Loaded model {self.pth_path}")

    def _find_index_path(self):
        self.index_path = ""
        self.index_rate = 0.0
        if not os.path.exists(self.logs_root):
            return
        for folder in os.listdir(self.logs_root):
            if folder == self.model_name or self.model_name in folder:
                folder_path = os.path.join(self.logs_root, folder)
                if os.path.isdir(folder_path):
                    for f in os.listdir(folder_path):
                        if f.endswith(".index") and "added" in f:
                            self.index_path = os.path.join(folder_path, f)
                            self.index_rate = 0.75
                            print(f"RVC: Found index {f}")
                            return

    def _init_rvc(self):
        # Initialize the backend RVC wrapper
        self.rvc = RVC(
            key=self.transpose,
            pth_path=self.pth_path,
            index_path=self.index_path,
            index_rate=self.index_rate,
            n_cpu=1,
            inp_q=self.inp_q,
            opt_q=self.opt_q,
            config=self.config,
        )

        # Try to read target SR from RVC instance; fallback to MODEL_SR
        self.tgt_sr = getattr(self.rvc, "tgt_sr", MODEL_SR)
        try:
            self.tgt_sr = int(self.tgt_sr)
        except Exception:
            self.tgt_sr = MODEL_SR

        print(f"RVC: Model Target SR is {self.tgt_sr}")

    def _init_resamplers(self):
        # Torchaudio Resample modules. Move them to the same device as model for GPU resampling.
        self.resampler_in = T.Resample(orig_freq=IN_SR, new_freq=HUBERT_SR).to(self.config.device)
        self.resampler_out = T.Resample(orig_freq=self.tgt_sr, new_freq=IN_SR).to(self.config.device)

    # --------------------------------------------------
    # PROCESSING
    # --------------------------------------------------
    def process(self, pcm16: bytes) -> Optional[bytes]:
        """
        Accepts raw PCM16 bytes (mono). Returns PCM16 bytes (mono) or None if not enough data yet.
        This implementation ensures:
          - correct shapes and devices for rvc_for_realtime.RVC.infer
          - padding to satisfy RMVPE/STFT and internal conv kernels
          - history-based rolling context to reduce clicks/pops
          - robust fallback to alternative pitch extractors if RMVPE fails
        """
        if not pcm16:
            return None

        # Bytes -> float32 numpy in [-1,1]
        arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        if arr.ndim != 1:
            # If stereo, take first channel
            arr = arr.reshape(-1, 2)[:, 0]

        self.input_buffer.extend(arr.tolist())

        # Wait until we have a full block
        if len(self.input_buffer) < BLOCK_SIZE:
            return None

        # Pop exactly BLOCK_SIZE samples
        chunk = np.array([self.input_buffer.popleft() for _ in range(BLOCK_SIZE)], dtype=np.float32)

        with torch.no_grad():
            # Move to device
            chunk_tensor = torch.from_numpy(chunk).to(self.config.device)

            # Resample to 16k (for HuBERT / pitch extraction)
            chunk_16k = self.resampler_in(chunk_tensor)

            # Normalize shape: Resample may return [time] or [1, time] or [channels, time]
            if chunk_16k.dim() == 2 and chunk_16k.shape[0] == 1:
                chunk_16k = chunk_16k.squeeze(0)
            elif chunk_16k.dim() == 2 and chunk_16k.shape[0] > 1:
                # If multi-channel, take first channel
                chunk_16k = chunk_16k[0]

            chunk_16k = chunk_16k.to(dtype=torch.float32)

            # Ensure history is 1D
            if self.history_buffer.dim() > 1:
                self.history_buffer = self.history_buffer.flatten()

            # Build combined input (history + current chunk)
            combined_input = torch.cat([self.history_buffer, chunk_16k], dim=0)

            # --- Compute block_frame_16k and f0_extractor_frame like RVC.infer ---
            block_frame_16k = int(chunk_16k.shape[0])  # samples at 16k
            # RVC.infer computes p_len = input_wav.shape[0] // 160 (feature frames)
            # and uses f0_extractor_frame = block_frame_16k + 800 then rounds for rmvpe
            f0_extractor_frame = block_frame_16k + 800
            f0_extractor_frame = 5120 * ((f0_extractor_frame - 1) // 5120 + 1) - 160

            # Ensure combined_input length >= f0_extractor_frame and STFT minimum
            MIN_STFT_LEN = 1024
            required_len = max(MIN_STFT_LEN, f0_extractor_frame)
            if combined_input.shape[0] < required_len:
                pad_len = required_len - combined_input.shape[0]
                combined_input = torch.cat([torch.zeros(pad_len, device=self.config.device), combined_input], dim=0)

            # Ensure combined_input is 1D torch tensor on the model device and correct dtype
            combined_input = combined_input.to(self.config.device).float()

            # --- Convert sample counts to feature-frame counts before calling infer ---
            # RVC.infer expects skip_head and return_length in feature frames (p_len units),
            # not raw audio samples. Feature frame size = 160 samples at 16k.
            frame_unit = 160
            skip_head_frames = int(self.history_buffer.shape[0]) // frame_unit
            return_length_frames = int(block_frame_16k) // frame_unit
            if skip_head_frames < 0:
                skip_head_frames = 0
            if return_length_frames <= 0:
                # ensure at least 1 frame to avoid zero-length slicing
                return_length_frames = 1

            # --- Call RVC.infer with robust fallback strategy ---
            out_tensor = None
            try:
                # Primary attempt: RMVPE (fast, preferred)
                out_tensor = self.rvc.infer(
                    combined_input,
                    block_frame_16k,
                    skip_head_frames,
                    return_length_frames,
                    "rmvpe",
                )
            except Exception as e_first:
                # Log full traceback for debugging
                print("[RVC ERROR] infer (rmvpe) raised:", repr(e_first))
                traceback.print_exc()

                # Fallback 1: FCPE (if available) - more robust in some environments
                try:
                    print("[RVC INFO] Falling back to fcpe pitch extractor for this block")
                    out_tensor = self.rvc.infer(
                        combined_input,
                        block_frame_16k,
                        skip_head_frames,
                        return_length_frames,
                        "fcpe",
                    )
                except Exception as e_fallback:
                    print("[RVC ERROR] infer (fcpe fallback) raised:", repr(e_fallback))
                    traceback.print_exc()

                    # Fallback 2: Parselmouth / pyworld (pm) or harvest path
                    try:
                        print("[RVC INFO] Falling back to parselmouth/pyworld pitch extractor for this block")
                        out_tensor = self.rvc.infer(
                            combined_input,
                            block_frame_16k,
                            skip_head_frames,
                            return_length_frames,
                            "pm",
                        )
                    except Exception as e_last:
                        print("[RVC ERROR] All infer attempts failed for this block. Last exception:", repr(e_last))
                        traceback.print_exc()
                        # Give up on this block; return None so caller can continue
                        return None

            # Normalize output: rvc.infer returns a torch tensor (infered_audio.squeeze().float())
            if isinstance(out_tensor, (tuple, list)):
                out_tensor = out_tensor[0]
            if isinstance(out_tensor, np.ndarray):
                out_tensor = torch.from_numpy(out_tensor).to(self.config.device)

            if not isinstance(out_tensor, torch.Tensor):
                print("[RVC ERROR] infer returned unexpected type:", type(out_tensor))
                return None

            # Ensure 1D float tensor on device
            out_tensor = out_tensor.to(self.config.device).float()
            if out_tensor.dim() > 1:
                out_tensor = out_tensor.squeeze()
            out_tensor = out_tensor.flatten()

            # Update history: keep last HISTORY_LEN_16K frames of combined_input (16k frames)
            tail = combined_input[-self.history_len:]
            self.history_buffer = tail.to(dtype=torch.float32, device=self.config.device)

            # Resample model output (model SR -> IN_SR)
            result_tensor = self.resampler_out(out_tensor)
            if result_tensor.dim() > 1:
                result_tensor = result_tensor.squeeze(0)
            result_np = result_tensor.cpu().numpy()

            # Clip and convert to int16 bytes
            result_np = np.clip(result_np, -1.0, 1.0)
            pcm16_out = (result_np * 32767.0).astype(np.int16).tobytes()
            return pcm16_out
