import torch
import os

checkpoint_path = "/home/jeoffreyduke/voice-engine/rvc_core/logs/russel-oABstNmhjCQzDEssM4UxsjicJmf2/G_12420.pth"
output_path = "/home/jeoffreyduke/voice-engine/rvc_core/assets/weights/russel_v1_test.pth"

print(f"📦 Loading Generator checkpoint...")
checkpoint = torch.load(checkpoint_path, map_location="cpu")

# RVC V1 40k - 18 Parameter Alignment
# This satisfies SynthesizerTrnMs256NSFsid.__init__
rvc_v1_18_params = [
    1025,        # spec_channels
    32,          # segment_size
    192,         # inter_channels
    192,         # hidden_channels
    768,         # filter_channels
    2,           # n_heads
    6,           # n_layers
    3,           # kernel_size
    0.1,         # p_dropout
    "1",         # resblock
    [3, 7, 11],  # resblock_kernel_sizes
    [[1, 3, 5], [1, 3, 5], [1, 3, 5]], # resblock_dilation_sizes
    [10, 10, 2, 2], # upsample_initial_channel
    512,            # upsample_rates
    [16, 16, 4, 4], # upsample_kernel_sizes
    1,              # spk_embed_dim
    256,            # gin_channels
    40000           # sr (Sample Rate)
]

extract = {
    "weight": checkpoint["model"],
    "config": rvc_v1_18_params,
    "info": "Fixed V1 18-parameter extraction",
    "version": "v1",
    "f0": 1
}

os.makedirs(os.path.dirname(output_path), exist_ok=True)
torch.save(extract, output_path)
print(f"✅ Success! V1 model saved to: {output_path}")
