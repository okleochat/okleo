import os
import subprocess
from pydub import AudioSegment
import librosa
import numpy as np

# =========================
# CONFIG — EDIT ONLY THESE
# =========================

USER_ID = "tom_hardy-M0cZAUOSEoM3fOMIeU8cUDLcsXy1"

BASE_DIR = os.path.abspath(os.getcwd())
DATA_DIR = os.path.join(BASE_DIR, "data", USER_ID)

BASE_SPEAKER_WAV = os.path.join(BASE_DIR, "assets", "base_speaker.wav")
RVC_MODEL_NAME = f"{USER_ID}.pth"

RVC_DIR = os.path.join(BASE_DIR, "rvc_core")
RVC_WEIGHTS = os.path.join(RVC_DIR, "assets", "weights", RVC_MODEL_NAME)

CHUNK_MS = 5000        # 5 seconds
TARGET_SR = 16000

# Split ratios (guaranteed non-empty)
TRAIN_RATIO = 0.85
VAL_RATIO   = 0.10
DEV_RATIO   = 0.05

# =========================
# SAFETY CHECKS
# =========================

assert os.path.exists(BASE_SPEAKER_WAV), "Missing base speaker wav"
assert os.path.exists(RVC_WEIGHTS), "Missing RVC model"

for d in ["train", "val", "dev"]:
    os.makedirs(os.path.join(DATA_DIR, d), exist_ok=True)

# =========================
# PITCH ANALYSIS (ONCE)
# =========================

def detect_pitch_shift(wav):
    y, sr = librosa.load(wav, sr=TARGET_SR)
    f0, _, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
    )
    avg = np.nanmedian(f0)
    if avg > 170:
        return -10
    elif avg < 100:
        return 10
    return 0

pitch_shift = detect_pitch_shift(BASE_SPEAKER_WAV)
print(f"[INFO] Detected pitch shift: {pitch_shift}")

# =========================
# STEP 1: RVC INFERENCE
# =========================

converted_wav = os.path.join(DATA_DIR, "full_converted.wav")

cmd = (
    f"python tools/infer_cli.py "
    f"--input_path {BASE_SPEAKER_WAV} "
    f"--opt_path {converted_wav} "
    f"--model_name {RVC_MODEL_NAME} "
    f"--f0method pm "
    f"--f0up_key {pitch_shift} "
    f"--device cuda:0 "
    f"--is_half False "
    f"--resample_sr {TARGET_SR}"
)

print("[INFO] Running RVC inference...")
subprocess.run(cmd, cwd=RVC_DIR, shell=True, check=True)

# =========================
# STEP 2: LOAD & ALIGN AUDIO
# =========================

src = AudioSegment.from_wav(BASE_SPEAKER_WAV)
tgt = AudioSegment.from_wav(converted_wav)

src = src.set_frame_rate(TARGET_SR).set_channels(1)
tgt = tgt.set_frame_rate(TARGET_SR).set_channels(1)

min_len = min(len(src), len(tgt))
src = src[:min_len]
tgt = tgt[:min_len]

chunks_src = []
chunks_tgt = []

for start in range(0, min_len, CHUNK_MS):
    end = start + CHUNK_MS
    if end > min_len:
        break

    s = src[start:end]
    t = tgt[start:end]

    if len(s) < CHUNK_MS or len(t) < CHUNK_MS:
        continue

    chunks_src.append(s)
    chunks_tgt.append(t)

assert len(chunks_src) == len(chunks_tgt)


total = len(chunks_src)
print(f"[INFO] Total chunks: {total}")

# =========================
# STEP 3: SPLIT & EXPORT
# =========================

for i, (s, t) in enumerate(zip(chunks_src, chunks_tgt)):
    if len(s) < CHUNK_MS:
        continue

    r = i / total
    if r < TRAIN_RATIO:
        split = "train"
    elif r < TRAIN_RATIO + VAL_RATIO:
        split = "val"
    else:
        split = "dev"

    prefix = f"{USER_ID}_{i:04d}"

    s.export(
        os.path.join(DATA_DIR, split, f"{prefix}_original.wav"),
        format="wav"
    )
    t.export(
        os.path.join(DATA_DIR, split, f"{prefix}_converted.wav"),
        format="wav"
    )

print("[SUCCESS] LLVC dataset generated correctly.")
