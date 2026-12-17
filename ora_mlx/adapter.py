# Ora-Lite | Offline MLX port for Apple Silicon.
"""Official Ora preprocessing and FSQ decoding on CPU. No station connection."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

LAB = Path(os.environ.get("ORALAB", Path.home() / ".cache/ora-lab")).resolve()
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(LAB / "Ora"))
# The pinned checkout must precede the adapter imports.
from ora.data.norm_stats import NormStatsRegistry
from ora.data.types import (
    BaseObservation,
    ImageContent,
    Message,
    RobotStateContent,
    TextContent,
)
from ora.models.qwen3_5.mrope import compute_mrope_positions
from ora.models.qwen3_5_action.adapter import Qwen3_5ActionModelAdapter
from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
START = 248077
END = START + 4096


class Adapter:
    def __init__(self, path=LAB / "bf16"):
        raw = json.loads((path / "ora_config.json").read_text())
        cfg = Qwen3_5ActionModelCfg.model_validate(
            Qwen3_5ActionModelCfg.resolve_checkpoint_artifacts(path, raw)
        )
        self.adapter = Qwen3_5ActionModelAdapter(cfg)
        self.stats = NormStatsRegistry.from_json(str(path / "norm_stats.json")).get(EMBODIMENT)
        self.tok = self.adapter.processor.tokenizer
        # Just as in serving/sglang/serve.py, the upstream adapter checks a
        # parameter's device to select where its input tensors should live.
        self.device_anchor = torch.nn.Linear(1, 1, bias=False)
        self.think, self.stop, self.done, self.image, self.reserved = [
            self.tok.convert_tokens_to_ids(key)
            for key in (
                "<think>",
                "<|im_end|>",
                "<|robot_task_done|>",
                "<|image_pad|>",
                "<|vision_pad|>",
            )
        ]
        self.closure = [self.stop, *self.tok.encode("\n", add_special_tokens=False)]
        if (self.adapter.text_vocabulary_size, self.done, len(self.tok)) != (
            START,
            END,
            END + 2,
        ):
            raise ValueError("Wrong Ora vocabulary")

    @torch.inference_mode()
    def prepare(self, images, state, prompt):
        if state.shape != (20,) or not np.isfinite(state).all():
            raise ValueError("Expected one finite 20D bimanual state")
        content = []
        for key, rgb in zip(CAMERAS, images, strict=True):
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError("Expected uint8 RGB camera frames in HWC layout")
            content.append(TextContent(type="text", text=key + ": "))
            content.append(ImageContent(type="image", image=Image.fromarray(rgb), key=key))
        content.append(
            RobotStateContent(
                type="robot_state",
                state=torch.as_tensor(state, dtype=torch.float32),
                stats=self.stats.state,
            )
        )
        if prompt:
            content.append(TextContent(type="text", text=prompt))
        obs = BaseObservation(
            kind="vla",
            messages=[Message(role="user", content=content)],
            embodiment_id=EMBODIMENT,
        )
        inputs, _ = self.adapter._prepare_decode_inputs(
            obs, self.device_anchor, enable_thinking=True, is_action_generation=True
        )
        ids = inputs["input_ids"][0]
        grid = inputs["image_grid_thw"]
        positions = compute_mrope_positions(ids, inputs["mm_token_type_ids"][0], grid, 2)
        return (
            ids.numpy().astype(np.int32),
            positions.numpy().astype(np.int32),
            inputs["pixel_values"],
            grid,
        )

    @torch.inference_mode()
    def decode(self, tokens):
        if len(tokens) != 5 or not all(START <= t < END for t in tokens):
            raise ValueError("Expected five Ora action tokens")
        out = self.adapter._finalize_action(tokens, self.stats.action, False).actions.numpy()
        if out.shape != (5, 20) or not np.isfinite(out).all():
            raise ValueError("Invalid decoded action block")
        return out
