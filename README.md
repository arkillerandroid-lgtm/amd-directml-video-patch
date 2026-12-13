# AMD DirectML Conv3D Patch (Windows)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DirectML-red)
![Windows](https://img.shields.io/badge/OS-Windows-blue)

A pure-Python monkey-patch that implements **mathematically exact `conv3d` via `conv2d`** to work around `RuntimeError: input must be 4-dimensional` when running 3D/video models on AMD GPUs with `torch-directml` on Windows.

## The Problem

When running video diffusion models (such as `cerspense/zeroscope_v2_576w`, ModelScope, or AnimateDiff) on Windows using `torch-directml`, PyTorch raises:

```text
RuntimeError: input must be 4-dimensional
```

`torch-directml` does not currently implement native 3D convolutions (`torch.nn.functional.conv3d`) on 5D tensors `(B, C, D, H, W)`.

## How This Patch Works

`directml_conv3d_patch.py` intercepts calls to `torch.nn.functional.conv3d`:

1. It attempts the native `conv3d` call first (so CPU/CUDA/ROCm or future DirectML builds run natively).
2. If the backend raises `RuntimeError`, it falls back to `conv3d_via_conv2d`, which computes the **exact** 3D convolution by:
   - Padding the temporal dimension `D` using `torch.zeros` + `torch.cat` (avoiding 5D `F.pad` issues on DirectML).
   - Iterating over each temporal kernel slice `kt` in `0 .. kD - 1`, flattening `(B, D_out)` into the batch dimension, running `F.conv2d`, and accumulating the sum (applying `bias` only once).
   - Supporting arbitrary `stride`, `padding` (int, 3-tuple, `"same"`, `"valid"`), `dilation`, and `groups`.

### Verification

Run the included unit test suite to verify numerical equivalence against PyTorch's native CPU `F.conv3d` (and against DirectML if `torch-directml` is installed):

```bash
python test_patch.py
```

Verified on Windows with an AMD RX 9060 XT (`torch-directml`) across 7 CPU test cases and a DirectML GPU test (`max_diff <= 2e-5` in `float32`).

## Honest Limitations

This is a **compatibility workaround**, not a performance solution:

- **Very slow rendering:** `torch-directml` has high overhead on Windows, and decomposing `conv3d` into multiple `conv2d` calls adds extra dispatch/memory overhead. Generating a short 8-frame clip (`256x448`, 20 steps) can take ~1 hour on `torch-directml`.
- **High VRAM usage:** You will typically need `pipeline.enable_attention_slicing(slice_size=1)` and low resolution/frame counts.
- **Better alternatives for speed:** If your goal is fast production video generation on AMD hardware, consider **ROCm** (Linux/WSL2 or supported Windows builds), **ZLUDA**, or **Vulkan-based** runtimes (e.g., ComfyUI with compatible backends) instead of `torch-directml`.

## Usage

1. Place `directml_conv3d_patch.py` in your project directory.
2. Import it after `torch` and before running your pipeline:

```python
import torch
import torch_directml
from diffusers import DiffusionPipeline

import directml_conv3d_patch  # Automatically patches F.conv3d

device = torch_directml.device()
pipeline = DiffusionPipeline.from_pretrained(
    "cerspense/zeroscope_v2_576w",
    torch_dtype=torch.float16,
)
pipeline.enable_attention_slicing(slice_size=1)
pipeline = pipeline.to(device)

video_frames = pipeline(
    "A cat running at sunset, cinematic lighting",
    num_inference_steps=20,
    height=256,
    width=448,
    num_frames=8,
).frames[0]
```

## Sample Videos & Visual Comparison (v1 vs v2)

Generated locally on an **AMD RX 9060 XT** (Windows + `torch-directml`) using `cerspense/zeroscope_v2_576w` (`448x256`, 8 frames):

- **`gato_v2_exacto.mp4`** — Generated with **v2 (exact Conv3D)** in 10 steps (32.1 min, ~192 s/it). Notice the stable background and continuous forward motion across frames.
- **`gato_corriendo.mp4`** & **`video_dragon.mp4`** — Generated with **v1 (pseudo-3D approximation)** in 20 steps (~64 min), which discarded temporal kernel weights and caused pose/angle jumps between frames.

### v2 — Exact Conv3D (8 frames)
![v2 Exact Conv3D frames](gato_v2_grid.jpg)

### v1 — Pseudo-3D Approximation (8 frames)
![v1 Pseudo-3D frames](gato_v1_grid.jpg)

## License

MIT License.
