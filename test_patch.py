import torch
import directml_conv3d_patch as patch


def run_cpu_equivalence_tests():
    torch.manual_seed(42)
    orig_conv3d = patch._conv3d_original

    cases = [
        # (B, C_in, D, H, W), (C_out, kD, kH, kW), stride, padding, dilation, groups, use_bias
        ((1, 4, 8, 16, 16), (6, 3, 3, 3), 1, 1, 1, 1, True),
        ((2, 4, 8, 12, 12), (8, 3, 1, 1), 1, (1, 0, 0), 1, 1, True),   # temporal conv (Zeroscope/ModelScope)
        ((1, 4, 8, 12, 12), (4, 1, 3, 3), 1, (0, 1, 1), 1, 1, False),  # spatial-only conv
        ((2, 6, 9, 14, 14), (6, 3, 3, 3), (2, 2, 1), (1, 1, 0), 1, 2, True),  # strided + grouped
        ((1, 4, 10, 14, 14), (5, 3, 3, 3), 1, (2, 1, 1), (2, 1, 1), 1, True), # dilated temporal
        ((1, 3, 7, 10, 10), (4, 5, 3, 3), 1, "same", 1, 1, True),
        ((1, 3, 7, 10, 10), (4, 3, 3, 3), 1, "valid", 1, 1, False),
    ]

    for idx, (in_shape, w_cfg, stride, padding, dilation, groups, use_bias) in enumerate(cases, 1):
        B, C_in, D, H, W = in_shape
        C_out, kD, kH, kW = w_cfg
        x = torch.randn(B, C_in, D, H, W, dtype=torch.float32)
        w = torch.randn(C_out, C_in // groups, kD, kH, kW, dtype=torch.float32)
        b = torch.randn(C_out, dtype=torch.float32) if use_bias else None

        ref = orig_conv3d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)
        out = patch.conv3d_via_conv2d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)

        max_diff = (ref - out).abs().max().item()
        assert ref.shape == out.shape, f"Case {idx}: shape mismatch {ref.shape} vs {out.shape}"
        assert torch.allclose(ref, out, atol=1e-4, rtol=1e-4), f"Case {idx}: max_diff={max_diff}"
        print(f"[PASS] CPU case {idx}: shape={tuple(out.shape)}, max_diff={max_diff:.2e}")


def run_directml_test():
    try:
        import torch_directml
    except ImportError:
        print("[SKIP] torch_directml not installed; skipping GPU test.")
        return

    device = torch_directml.device()
    torch.manual_seed(0)
    x_cpu = torch.randn(1, 8, 8, 16, 16, dtype=torch.float32)
    w_cpu = torch.randn(8, 8, 3, 3, 3, dtype=torch.float32)
    b_cpu = torch.randn(8, dtype=torch.float32)

    ref = patch._conv3d_original(x_cpu, w_cpu, b_cpu, stride=1, padding=1)

    # Run via monkey-patched torch.nn.functional.conv3d on DirectML
    out_dml = torch.nn.functional.conv3d(
        x_cpu.to(device), w_cpu.to(device), b_cpu.to(device), stride=1, padding=1
    ).cpu()

    max_diff = (ref - out_dml).abs().max().item()
    assert ref.shape == out_dml.shape, f"DirectML shape mismatch: {ref.shape} vs {out_dml.shape}"
    assert torch.allclose(ref, out_dml, atol=1e-3, rtol=1e-3), f"DirectML max_diff={max_diff}"
    print(f"[PASS] DirectML GPU test: shape={tuple(out_dml.shape)}, max_diff={max_diff:.2e}")


if __name__ == "__main__":
    run_cpu_equivalence_tests()
    run_directml_test()
    print("All tests passed!")
