"""Prefill profiles for batch-one offline inference."""

import mlx.core as mx
import numpy as np
import torch


def configure(policy, name):
    """Configure a newly loaded policy before starting its first session."""
    if name == "original":
        return
    if name not in ("tail", "late28"):
        raise ValueError(name)
    from opt_kernel import install

    install(policy.lm)
    policy.profile = name


class VisualInput:
    def __init__(self, profile):
        self.profile = profile
        self.previous = None
        self.thin = None

    def encode(self, inputs, image_id, vision, initial, info):
        ids, positions, pixels, grid = inputs
        # If a plan requests another turn on this frame, reuse only an exact match.
        info["same_pixels"] = (
            self.previous is not None
            and torch.equal(grid, self.previous[0])
            and torch.equal(pixels, self.previous[1])
        )
        if info["same_pixels"]:
            features = self.previous[2]
        else:
            features = vision(pixels, grid)
            mx.eval(features)
            self.previous = (grid.clone(), pixels.clone(), features)
        self.thin = None
        if self.profile == "late28" and not initial:
            indices = np.flatnonzero(ids != image_id).astype(np.int32)
            info["late_tokens"] = len(indices)
            info["thin_after_layer"] = 28
            self.thin = (28, mx.array(indices))
        return ids, positions, features
