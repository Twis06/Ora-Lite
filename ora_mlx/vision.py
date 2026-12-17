# Ora-Lite | Offline MLX port for Apple Silicon.
"""Ora Qwen3.5 image encoder on Metal. Reads unmodified HF vision tensors."""

from itertools import groupby
from math import isqrt
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _patch_positions(grid, merge, side, head_dim):
    """Block-major coordinates, bilinear table lookups and two-axis RoPE."""
    coords = []
    sizes = []
    for t, h, w in grid:
        if min(t, h, w) < 1 or h % merge or w % merge:
            raise ValueError(f"Invalid patch grid {grid} for merge size {merge}")
        # Each merge*merge block is already consecutive in the processor output.
        hw = np.indices((h, w), dtype=np.int32).reshape(2, h // merge, merge, w // merge, merge)
        hw = hw.transpose(1, 3, 2, 4, 0).reshape(-1, 2)
        coords.extend([hw] * t)
        sizes.append(np.broadcast_to([h, w], (h * w * t, 2)))
    pos = np.concatenate(coords).astype(np.float32)
    shape = np.concatenate(sizes).astype(np.float32)
    src = pos * (side - 1) / np.maximum(shape - 1, 1)
    lo = np.floor(src).astype(np.int32)
    hi = np.minimum(lo + 1, side - 1)
    y, x = lo.T
    y1, x1 = hi.T
    dy, dx = (src - lo.astype(np.float32)).T
    index = np.stack((y * side + x, y * side + x1, y1 * side + x, y1 * side + x1), axis=1)
    coeff = np.stack(((1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx), axis=1)

    freq = 10000.0 ** (-np.arange(head_dim // 4, dtype=np.float32) / (head_dim // 4))
    angle = (pos[:, :, None] * freq).reshape(len(pos), 1, head_dim // 2)
    return mx.array(index), mx.array(coeff), mx.array(np.cos(angle)), mx.array(np.sin(angle))


@mx.compile
def _rotate(x, cos, sin):
    a, b = mx.split(x.astype(mx.float32), 2, axis=-1)
    return mx.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1).astype(x.dtype)


def _attend(qkv, heads, segments, cos, sin):
    # Only pack consecutive equal-length views together. Attention never crosses cameras.
    n = qkv.shape[0]
    d = qkv.shape[-1] // (3 * heads)
    q, k, v = qkv.reshape(n, 3, heads, d).transpose(1, 0, 2, 3)
    q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
    outputs = []
    start = 0
    for batch, length in segments:
        end = start + batch * length
        inputs = [
            a[start:end].reshape(batch, length, heads, d).transpose(0, 2, 1, 3)
            for a in (q, k, v)
        ]
        out = mx.fast.scaled_dot_product_attention(*inputs, scale=d**-0.5)
        outputs.append(out.transpose(0, 2, 1, 3).reshape(-1, heads * d))
        start = end
    return mx.concatenate(outputs, axis=0) if len(outputs) > 1 else outputs[0]


class VisionEncoder:
    def __init__(self, weights, *, heads=16, merge=2, depth=27):
        self.w = weights
        self.heads = heads
        self.merge = merge
        self.depth = depth
        self._grid = None
        self.side = isqrt(self.w["pos_embed.weight"].shape[0])
        # The Conv3d kernel spans exactly one non-overlapping flattened patch.
        patch = self.w["patch_embed.proj.weight"]
        self.hidden = patch.shape[0]
        self.w["patch_embed.proj.weight"] = patch.reshape(self.hidden, -1)
        if self.hidden % (4 * heads) or self.side**2 != self.w["pos_embed.weight"].shape[0]:
            raise ValueError("Invalid vision head width or embedding grid")
        names = ["patch_embed.proj", "merger.norm", "merger.linear_fc1", "merger.linear_fc2"]
        names.extend(
            f"blocks.{i}.{name}"
            for i in range(depth)
            for name in (
                "norm1",
                "norm2",
                "attn.qkv",
                "attn.proj",
                "mlp.linear_fc1",
                "mlp.linear_fc2",
            )
        )
        expected = {f"{name}.{attr}" for name in names for attr in ("weight", "bias")}
        missing = expected - self.w.keys()
        if missing:
            raise ValueError(f"Missing vision tensors: {sorted(missing)}")

    def _linear(self, x, key):
        return mx.addmm(self.w[key + ".bias"], x, self.w[key + ".weight"].T)

    def _norm(self, x, key):
        return mx.fast.layer_norm(x, self.w[key + ".weight"], self.w[key + ".bias"], 1e-6)

    def _prepare_grid(self, grid):
        # Cache geometry only. Never reuse image features, even for a repeated camera.
        idx, coeff, cos, sin = _patch_positions(
            grid, self.merge, self.side, self.hidden // self.heads
        )
        table = self.w["pos_embed.weight"]
        position = (table[idx] * coeff[..., None]).sum(axis=1).astype(table.dtype)
        lengths = (h * w for t, h, w in grid for _ in range(t))
        self._segments = [(len(list(group)), length) for length, group in groupby(lengths)]
        self._position, self._cos, self._sin = position, cos, sin
        self._grid = grid

    def __call__(self, pixel_values, image_grid_thw):
        """Encode normalized patches from Ora's adapter into [merged tokens, hidden]."""
        grid = tuple(tuple(row) for row in image_grid_thw.tolist())
        expected = (
            sum(t * h * w for t, h, w in grid),
            self.w["patch_embed.proj.weight"].shape[1],
        )
        if not grid or tuple(pixel_values.shape) != expected:
            raise ValueError(f"Expected patches {expected}, got {pixel_values.shape}")
        if grid != self._grid:
            self._prepare_grid(grid)
        if hasattr(pixel_values, "detach"):
            pixel_values = pixel_values.detach().cpu().contiguous()
        patches = mx.array(pixel_values, dtype=self.w["patch_embed.proj.weight"].dtype)
        x = self._linear(patches, "patch_embed.proj") + self._position
        for i in range(self.depth):
            key = f"blocks.{i}."
            qkv = self._linear(self._norm(x, key + "norm1"), key + "attn.qkv")
            attn = _attend(qkv, self.heads, self._segments, self._cos, self._sin)
            x = x + self._linear(attn, key + "attn.proj")
            z = self._linear(self._norm(x, key + "norm2"), key + "mlp.linear_fc1")
            x = x + self._linear(nn.gelu_approx(z), key + "mlp.linear_fc2")
        features = self._norm(x, "merger.norm").reshape(-1, self.hidden * self.merge**2)
        return self._linear(
            nn.gelu(self._linear(features, "merger.linear_fc1")), "merger.linear_fc2"
        )


def load_vision(path, *, heads=16, merge=2, depth=27):
    """Load just the standalone vision safetensors file, preserving its weight precision."""
    path = Path(path)
    if path.is_dir():
        path = path / "vision.safetensors"
    raw = mx.load(str(path))
    weights = {k.rsplit("visual.", 1)[-1]: v for k, v in raw.items()}
    encoder = VisionEncoder(weights, heads=heads, merge=merge, depth=depth)
    mx.eval(encoder.w)
    return encoder
