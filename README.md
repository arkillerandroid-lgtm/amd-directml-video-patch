# AMD DirectML Video Generation Patch (Conv3D Workaround) 🚀

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DirectML-red)
![Windows](https://img.shields.io/badge/OS-Windows-blue)

A pure Python monkey-patch to fix the `RuntimeError: input must be 4-dimensional` when trying to generate video on AMD GPUs using DirectML on Windows.

## 🚨 The Problem

If you are an AMD user on Windows trying to run Zeroscope, VideoCrafter, AnimateDiff, or any other video generation model using `torch-directml`, you will immediately hit this error:

```
RuntimeError: input must be 4-dimensional
```

**Why does this happen?** 
Microsoft's `torch-directml` currently lacks support for 3D Convolutions (`F.conv3d`), which require 5D tensors (Batch, Channels, Frames, Height, Width). The underlying driver falls back to throwing an error because it expects 4D spatial tensors (Images).

## 🛠️ The Solution

This repository provides a **pure Python pseudo-3D workaround**. It intercepts all calls to `torch.nn.functional.conv3d` and dynamically decomposes them into 2D operations (`conv2d`) that the AMD DirectML driver can process natively.

It flattens the temporal dimension (Frames) into the batch dimension, processes the spatial convolution across all frames simultaneously, and rebuilds the 5D tensor before handing it back to PyTorch.

### Benefits
- **No C++ compilation required:** Just drop the python script in your project.
- **No Linux/ROCm required:** Generates video natively on Windows.
- **No driver modifications:** Runs in user-space.

### Limitations
- **Pseudo-3D:** Because we discard the temporal depth of the convolution kernel to make it fit in 2D, inter-frame coherence is approximated. The video will generate, but motion might have slight flickering compared to native 3D convolutions.
- **Slower Rendering:** Bypassing native implementations means VRAM and computation are handled less efficiently.
- **VRAM Heavy:** You MUST use `pipeline.enable_attention_slicing(slice_size=1)` and keep resolutions low (e.g., 256x448 @ 8 frames) to fit within 16GB VRAM.

## 📦 Usage

1. Copy `directml_conv3d_patch.py` to your project folder.
2. Import it at the **very top** of your main script, immediately after importing `torch`.

```python
import torch
import torch_directml
from diffusers import DiffusionPipeline

# Import the patch to automatically bridge Conv3D to Conv2D
import directml_conv3d_patch 

# Setup your pipeline
device = torch_directml.device()
pipeline = DiffusionPipeline.from_pretrained("cerspense/zeroscope_v2_576w", torch_dtype=torch.float16)

# CRITICAL: Slice attention to save VRAM when doing pseudo-3D
pipeline.enable_attention_slicing(slice_size=1)
pipeline = pipeline.to(device)

# Generate video
video_frames = pipeline("A massive fire dragon soaring over the ocean", num_inference_steps=20, height=256, width=448, num_frames=8).frames[0]
```

## 📜 Story
This workaround was developed during a pair-programming session exploring local AI generation on an AMD RX 9060 XT. We realized that instead of giving up on Windows, we could write a software bridge to force the hardware to process the math. 

## ⚖️ License
MIT License - Feel free to use it, share it, and improve it! Let's push for native AMD support together.
