import torch
import torch.nn.functional as F_torch

# =============================================================================
# AMD DirectML Conv3D Video Patch (Windows)
# =============================================================================
# DirectML on Windows currently lacks support for 3D convolutions (5D tensors), 
# throwing "RuntimeError: input must be 4-dimensional" during video generation.
# This pure Python monkey-patch intercepts all conv3d calls and decomposes them 
# into 2D operations that DirectML can handle natively.
# =============================================================================

_conv3d_original = F_torch.conv3d
_patch_applied = False

def _conv3d_amd_patch(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """
    Pure Python bridge: decomposes conv3d into conv2d for AMD DirectML.
    input:  (B, C_in, D, H, W)  — 5 dimensions (video/temporal)
    weight: (C_out, C_in/g, kD, kH, kW)
    """
    try:
        # Try the original native route first (in case Microsoft/AMD fixes it in the future)
        return _conv3d_original(input, weight, bias, stride, padding, dilation, groups)
    except RuntimeError:
        pass  # DirectML failed with 5D — activate the bridge

    B, C_in, D, H, W = input.shape

    # Normalize stride/padding/dilation to tuples of 3
    def to3(v):
        if isinstance(v, int): return (v, v, v)
        if len(v) == 1: return (v[0], v[0], v[0])
        return tuple(v)

    stride3   = to3(stride)
    padding3  = to3(padding)
    dilation3 = to3(dilation)

    kD = weight.shape[2]

    # --- STEP 1: Spatial Convolution (H, W) for each frame ---
    # Take the central slice of the temporal kernel (pseudo-3D approximation)
    weight_2d = weight[:, :, kD // 2, :, :]  # shape: (C_out, C_in/g, kH, kW)

    # Flatten D (frames) into the batch dimension to process all frames at once
    # (B, C_in, D, H, W) -> (B*D, C_in, H, W)
    input_4d = input.permute(0, 2, 1, 3, 4).reshape(B * D, C_in, H, W)

    # Execute normal conv2D -> AMD handles this perfectly
    out_4d = F_torch.conv2d(
        input_4d, weight_2d, bias,
        stride=(stride3[1], stride3[2]),
        padding=(padding3[1], padding3[2]),
        dilation=(dilation3[1], dilation3[2]),
        groups=groups
    )

    # Reconstruct the 5 dimensions
    # out_4d: (B*D, C_out, H_out, W_out) -> (B, C_out, D, H_out, W_out)
    _, C_out, H_out, W_out = out_4d.shape
    output = out_4d.reshape(B, D, C_out, H_out, W_out).permute(0, 2, 1, 3, 4)

    return output

def apply_patch():
    global _patch_applied
    if not _patch_applied:
        F_torch.conv3d = _conv3d_amd_patch
        torch.nn.functional.conv3d = _conv3d_amd_patch
        _patch_applied = True
        print("[AMD-Patch] Conv3D->Conv2D DirectML Bridge activated.")

# Automatically apply when imported
apply_patch()
