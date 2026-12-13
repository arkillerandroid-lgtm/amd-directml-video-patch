import torch
import torch.nn.functional as F_torch

# =============================================================================
# AMD DirectML Exact Conv3D-via-Conv2D Patch (Windows)
# =============================================================================
# Microsoft's torch-directml currently lacks native support for 3D convolutions
# (5D tensors), raising "RuntimeError: input must be 4-dimensional" when running
# video diffusion models (e.g., Zeroscope, ModelScope, AnimateDiff).
#
# This pure-Python monkey-patch intercepts torch.nn.functional.conv3d calls and
# computes the mathematically exact 3D convolution by decomposing it into kD
# shifted 2D convolutions summed along the temporal (depth) axis.
# =============================================================================

_conv3d_original = F_torch.conv3d
_patch_applied = False


def _to_3tuple(value):
    if isinstance(value, int):
        return (value, value, value)
    if len(value) == 1:
        return (value[0], value[0], value[0])
    if len(value) == 3:
        return tuple(value)
    raise ValueError(f"Expected int or 1/3-element tuple, got {value!r}")


def conv3d_via_conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """
    Exact 3D convolution implemented using 2D convolutions.

    Args:
        input:  (B, C_in, D, H, W)
        weight: (C_out, C_in // groups, kD, kH, kW)
        bias:   (C_out,) or None
        stride, padding, dilation: int, 3-tuple, or (for padding) "valid"/"same"
        groups: int
    Returns:
        Tensor of shape (B, C_out, D_out, H_out, W_out), mathematically equivalent
        to torch.nn.functional.conv3d.
    """
    if input.ndim != 5:
        raise ValueError(f"Expected 5D input (B, C, D, H, W), got shape {tuple(input.shape)}")

    B, C_in, D, H, W = input.shape
    kD, kH, kW = weight.shape[2], weight.shape[3], weight.shape[4]

    sD, sH, sW = _to_3tuple(stride)
    dD, dH, dW = _to_3tuple(dilation)

    if isinstance(padding, str):
        if padding == "valid":
            pD_left = pD_right = 0
            pH, pW = 0, 0
            spatial_padding = (0, 0)
        elif padding == "same":
            if (sD, sH, sW) != (1, 1, 1):
                raise ValueError("padding='same' is not supported for strided convolutions")
            total_pD = dD * (kD - 1)
            pD_left = total_pD // 2
            pD_right = total_pD - pD_left
            spatial_padding = "same"
        else:
            raise ValueError(f"Invalid padding string: {padding!r}")
    else:
        pD, pH, pW = _to_3tuple(padding)
        pD_left = pD_right = pD
        spatial_padding = (pH, pW)

    D_padded = D + pD_left + pD_right
    D_out = (D_padded - dD * (kD - 1) - 1) // sD + 1
    if D_out <= 0:
        raise RuntimeError(
            f"Calculated output depth {D_out} is too small for input depth {D} "
            f"and kernel depth {kD}"
        )

    # Pad along the temporal axis using zeros + cat (avoids 5D F.pad issues on DirectML)
    if pD_left > 0 or pD_right > 0:
        parts = []
        if pD_left > 0:
            parts.append(torch.zeros((B, C_in, pD_left, H, W), dtype=input.dtype, device=input.device))
        parts.append(input)
        if pD_right > 0:
            parts.append(torch.zeros((B, C_in, pD_right, H, W), dtype=input.dtype, device=input.device))
        x = torch.cat(parts, dim=2)
    else:
        x = input

    # Fast path: single temporal slice (kD == 1)
    if kD == 1:
        end = (D_out - 1) * sD + 1
        x_slice = x[:, :, 0:end:sD, :, :]
        x_4d = x_slice.permute(0, 2, 1, 3, 4).reshape(B * D_out, C_in, H, W)
        w_2d = weight[:, :, 0, :, :]
        out_4d = F_torch.conv2d(
            x_4d,
            w_2d,
            bias=bias,
            stride=(sH, sW),
            padding=spatial_padding,
            dilation=(dH, dW),
            groups=groups,
        )
        _, C_out, H_out, W_out = out_4d.shape
        return out_4d.reshape(B, D_out, C_out, H_out, W_out).permute(0, 2, 1, 3, 4)

    # General exact path: sum kD shifted 2D convolutions across the temporal kernel
    out_4d = None
    for kt in range(kD):
        start = kt * dD
        end = start + (D_out - 1) * sD + 1
        x_slice = x[:, :, start:end:sD, :, :]
        x_4d = x_slice.permute(0, 2, 1, 3, 4).reshape(B * D_out, C_in, H, W)
        w_2d = weight[:, :, kt, :, :]

        partial = F_torch.conv2d(
            x_4d,
            w_2d,
            bias=bias if kt == 0 else None,
            stride=(sH, sW),
            padding=spatial_padding,
            dilation=(dH, dW),
            groups=groups,
        )
        out_4d = partial if out_4d is None else out_4d + partial

    _, C_out, H_out, W_out = out_4d.shape
    return out_4d.reshape(B, D_out, C_out, H_out, W_out).permute(0, 2, 1, 3, 4)


def _conv3d_amd_patch(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """
    Intercepts F.conv3d: tries native execution first, and falls back to the exact
    conv2d decomposition if the backend (e.g., DirectML) raises a RuntimeError.
    """
    try:
        return _conv3d_original(input, weight, bias, stride, padding, dilation, groups)
    except RuntimeError:
        return conv3d_via_conv2d(input, weight, bias, stride, padding, dilation, groups)


def apply_patch():
    global _patch_applied
    if not _patch_applied:
        F_torch.conv3d = _conv3d_amd_patch
        torch.nn.functional.conv3d = _conv3d_amd_patch
        _patch_applied = True
        print("[AMD-Patch] Exact Conv3D->Conv2D DirectML bridge activated.")


def remove_patch():
    global _patch_applied
    if _patch_applied:
        F_torch.conv3d = _conv3d_original
        torch.nn.functional.conv3d = _conv3d_original
        _patch_applied = False


# Automatically apply when imported
apply_patch()
