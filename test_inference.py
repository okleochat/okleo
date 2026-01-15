import os
import wave
from inference import RVCRealtimeEngine

MODEL_NAME = "russel-oABstNmhjCQzDEssM4UxsjicJmf2" 
INPUT_WAV = "assets/base_speaker.wav"
OUTPUT_WAV = "output_russel.wav"

def run_test():
    print(f"🚀 Initializing Engine for: {MODEL_NAME}")
    try:
        # The engine will now load the manually fixed file
        engine = RVCRealtimeEngine(MODEL_NAME)
    except Exception as e:
        print(f"❌ Failed to start engine: {e}")
        return

    with wave.open(INPUT_WAV, 'rb') as wf:
        raw_bytes = wf.readframes(wf.getnframes())
    
    print(f"🎤 Processing audio...")
    output_pcm = engine.process(raw_bytes)

    if output_pcm:
        with wave.open(OUTPUT_WAV, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(output_pcm)
        print(f"✅ Success! Saved to {OUTPUT_WAV}")

if __name__ == "__main__":
    run_test()
