import os
from pydub import AudioSegment
from pydub.utils import make_chunks

# Adjusted for the root voice-engine directory
input_file = "assets/base_speaker.wav"
train_dir = "data/tom_hardy-M0cZAUOSEoM3fOMIeU8cUDLcsXy1/train"
val_dir = "data/tom_hardy-M0cZAUOSEoM3fOMIeU8cUDLcsXy1/val"

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

print("Loading Hardy audio...")
audio = AudioSegment.from_file(input_file)
# Force Mono and 16kHz for the LLVC model
audio = audio.set_frame_rate(16000).set_channels(1)

# 5-second chunks are perfect for LLVC
chunks = make_chunks(audio, 5000)

for i, chunk in enumerate(chunks):
    if len(chunk) < 2000: continue
    
    # 5% to validation, 95% to training
    target = val_dir if i % 20 == 0 else train_dir
    chunk.export(os.path.join(target, f"clean_hardy_{i:04d}.wav"), format="wav")

print(f"Success: {len(chunks)} clean files ready for training.")
