# debug_train.py
from orchestrator import RVCOrchestrator
import os

model_id = "russel-oABstNmhjCQzDEssM4UxsjicJmf2"
orchestrator = RVCOrchestrator(model_id)

# Point to a file we KNOW exists based on your 'ls' output
existing_chunk = os.path.join(os.getcwd(), "rvc_core/logs", model_id, "0_gt_wavs/0_0.wav")

if os.path.exists(existing_chunk):
    print(f"✅ Found data chunks. Starting orchestrator for debugging...")
    # This will trigger the orchestrator logic
    orchestrator.execute(existing_chunk)
else:
    print(f"❌ Still can't find the file at: {existing_chunk}")
