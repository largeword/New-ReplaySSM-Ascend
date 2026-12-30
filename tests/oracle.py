# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent FP64 CPU recurrence and mixed tolerances from vLLM-Ascend.

The recurrence updates the full state after each token. Never derive expected
values by composing the kernel's correction records or reading its checkpoint.
"""

import json

import torch


def check_accuracy(actual, expected, record_property, label):
    """Apply the mixed-tolerance and worst-element gates to each output."""
    tolerances = {
        torch.float16: (2**-9, 2**-9, 0.1),
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float32: (2**-10, 2**-16, 0.01),
    }
    rtol, atol, floor = tolerances[actual.dtype]
    assert actual.shape == expected.shape
    actual_cpu = actual.detach().to(device="cpu", dtype=torch.float64)
    expected_cpu = expected.detach().to(device="cpu", dtype=torch.float64)
    assert torch.isfinite(actual_cpu).all() and torch.isfinite(expected_cpu).all(), label
    error = (actual_cpu - expected_cpu).abs()
    passed = (error <= atol + rtol * expected_cpu.abs()).count_nonzero().item()
    ratio = passed / error.numel() if error.numel() else 1.0
    maximum = error.max().item() if error.numel() else 0.0
    limit = max(floor, 32 * torch.finfo(actual.dtype).eps)
    metrics = {
        "dtype": str(actual.dtype),
        "elements": error.numel(),
        "matched": passed,
        "rtol": rtol,
        "atol": atol,
        "pass_ratio": ratio,
        "max_abs_error": maximum,
        "max_abs_error_limit": limit,
    }
    if record_property is not None:
        record_property(f"accuracy/{label}", json.dumps(metrics))
    assert ratio >= 0.99, f"{label}: mixed tolerance: {metrics}"
    assert maximum <= limit, f"{label}: maximum error: {metrics}"
    return metrics


def model_inputs(device, tokens, hk, hv, key, value):
    packed = torch.randn(1, tokens, 2 * hk * key + hv * value, dtype=torch.bfloat16, device=device)
    q, k, v = packed.split((hk * key, hk * key, hv * value), dim=-1)
    a_log = torch.linspace(-0.4, 0.3, hv, device=device)
    bias = torch.linspace(-0.2, 0.2, hv, device=device)
    a = torch.randn(tokens, hv, device=device, dtype=torch.bfloat16)
    b = torch.randn(1, tokens, hv, device=device, dtype=torch.bfloat16)
    return a_log, a, b, bias, q.unflatten(-1, (hk, key)), k.unflatten(-1, (hk, key)), v.unflatten(-1, (hv, value))


def cpu_reference(inputs, checkpoint, offsets, pages, *, normalize=True, scale=None, sp_beta=1.0, threshold=20.0):
    """Forward token recurrence with per-value-head GDN decay and GQA."""
    a_log, a, b, bias, q, k, v = (tensor.detach().cpu().double() for tensor in inputs)
    initial = checkpoint.detach().cpu().double()
    ratio = v.shape[2] // k.shape[2]
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    if normalize:
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    q = (q[0] * scale).repeat_interleave(ratio, dim=1)
    k = k[0].repeat_interleave(ratio, dim=1)
    x = a.reshape_as(b[0]) + bias
    softplus = torch.nn.functional.softplus(x, beta=sp_beta, threshold=threshold)
    decay = (-a_log.exp() * softplus).exp()
    beta = b[0].sigmoid()
    output = torch.zeros_like(v)
    histories, records = {}, {}
    for row, page in enumerate(pages):
        if page <= 0:
            continue
        state = initial[page]
        states, tokens = [state], []
        for token in range(offsets[row], offsets[row + 1]):
            decayed = state * decay[token, :, None, None]
            key = k[token]
            residual = beta[token, :, None] * (v[0, token] - torch.einsum("hvk,hk->hv", decayed, key))
            state = decayed + torch.einsum("hv,hk->hvk", residual, key)
            output[0, token] = torch.einsum("hvk,hk->hv", state, q[token])
            tokens.append(torch.cat((residual, key, decay[token, :, None]), dim=-1))
            states.append(state)
        histories[row] = states
        if tokens:
            records[page] = torch.stack(tokens, dim=1)
    return output, histories, records
