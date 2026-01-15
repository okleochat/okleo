import torch
import os

# Paths
MODEL_NAME = "russel-oABstNmhjCQzDEssM4UxsjicJmf2"
INPUT_PTH = f"rvc_core/assets/weights/{MODEL_NAME}.pth"
OUTPUT_PTH = INPUT_PTH # We will overwrite the "bad" one

def manual_fix():
    print(f"📦 Loading current checkpoint: {INPUT_PTH}")
    checkpoint = torch.load(INPUT_PTH, map_location="cpu")

    # Extract weights (Try 'weight' first, then fallback to 'model')
    if "weight" in checkpoint:
        weights = checkpoint["weight"]
    elif "model" in checkpoint:
        weights = checkpoint["model"]
    else:
        print("❌ Could not find weights in the file!")
        return

    # Create the PERFECT inference dictionary
    # The last number (40000) is now a STRICT integer to fix the 'pos 3' error
    inference_dict = {
        "weight": weights,
        "config": [
            1024, 2048, 768, 2, 8, 2, 512, 
            0.11, 0.11, 0.11, 
            1, [3, 7, 11], 
            [[1, 3, 5], [1, 3, 5], [1, 3, 5]], 
            [16, 16, 4, 4], [400, 200, 20, 20], 
            768, 2, 40000 # Strict Int
        ],
        "info": "Manual Fixed Export",
        "version": "v2",
        "f0": 1
    }

    # Save the clean version
    torch.save(inference_dict, OUTPUT_PTH)
    print(f"✅ Success! {MODEL_NAME}.pth is now inference-ready with strict types.")

if __name__ == "__main__":
    manual_fix()
