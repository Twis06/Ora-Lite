# Ora-Lite | Offline MLX port for Apple Silicon.
"""Batch-one offline Ora policy, including automatic text/action routing."""

from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from adapter import Adapter, START, END, LAB
from language import load_language
from vision import load_vision


def elapsed(start):
    return round(1000 * (perf_counter() - start), 3)


class Policy:
    def __init__(self, directory):
        self.io = Adapter()
        self.vision = load_vision(directory)
        self.lm = load_language(directory, LAB / "bf16/config.json")
        mx.synchronize()

    def session(self):
        return Session(self)


class Session:
    """Keep reasoning turns, evict action KV, carry the recurrent state forward."""

    def __init__(self, policy):
        self.io, self.vision, self.lm = policy.io, policy.vision, policy.lm
        self.visual_input = None
        self.fast_decode = getattr(policy, "fast_decode", False)
        if getattr(policy, "profile", None) is not None:
            from optimize import VisualInput

            self.visual_input = VisualInput(policy.profile)
        self.cache = self.lm.make_cache()
        self.position = 0

    def _step(self, ids, action_only=False):
        pos = mx.arange(self.position, self.position + len(ids), dtype=mx.int32)
        self.position += len(ids)
        return self.lm.forward(
            self.lm.embed(mx.array([ids])),
            mx.broadcast_to(pos, (3, len(ids))),
            self.cache,
            vocab_slice=(START, END) if action_only else None,
        )

    def _finish(self, ids):
        # Consume the final token and forced closure before timing stops.
        logits = self._step([*ids, *self.io.closure], action_only=True)
        mx.eval(logits, [layer.state for layer in self.cache])
        mx.synchronize()

    def _prefill(self, images, state, prompt, info, compact=False):
        start = perf_counter()
        ids, positions, pixels, grid = self.io.prepare(images, state, prompt)
        info["preprocess_ms"] = elapsed(start)
        start = perf_counter()
        if self.visual_input is not None:
            ids, positions, features = self.visual_input.encode(
                (ids, positions, pixels, grid),
                self.io.image,
                self.vision,
                self.position == 0 or bool(prompt),
                info,
            )
        else:
            features = self.vision(pixels, grid)
        mx.eval(features)
        info["input_tokens"] = len(ids)
        info["vision_ms"] = elapsed(start)
        start = perf_counter()
        slots = np.flatnonzero(ids == self.io.image).astype(np.int32)
        if len(slots) != features.shape[0] or len(slots) == 0:
            raise ValueError("Image feature count differs from Ora placeholders")
        info["visual_tokens"] = len(slots)
        embeds = self.lm.embed(mx.array(ids[None]))
        embeds[0, mx.array(slots), :] = features.astype(embeds.dtype)
        pos = mx.array(positions + self.position)
        self.position += int(positions.max()) + 1
        options = {}
        if self.visual_input is not None and self.visual_input.thin is not None:
            options["thin"] = self.visual_input.thin
        if compact:
            options["route_rows"] = (START, END, self.io.think)
        logits = self.lm.forward(embeds, pos, self.cache, **options)
        mx.eval(logits, [layer.state for layer in self.cache])
        info["prefill_ms"] = elapsed(start)
        return logits

    def _device_codes(self, first):
        # The codes remain autoregressive. Keep the four dependent argmaxes on Metal.
        codes = [first.reshape(1)]
        valid = []
        for _ in range(4):
            position = mx.full((3, 1), self.position, dtype=mx.int32)
            self.position += 1
            scores = self.lm.forward(
                self.lm.embed((codes[-1] + START).reshape(1, 1)),
                position,
                self.cache,
                vocab_slice=(START, END),
            )
            next_id = mx.argmax(scores).astype(mx.int32).reshape(1)
            valid.append(mx.isfinite(scores[next_id]))
            codes.append(next_id)
        ids = mx.concatenate(codes) + START
        ok = mx.all(mx.concatenate(valid))
        mx.eval(ids, ok)
        if not ok.item():
            raise FloatingPointError("Non-finite action score")
        return ids.tolist()

    def _generate_text(self, limit, info):
        token = self.io.think
        for i in range(limit):
            logits = self._step([token])
            # Support for reasoning text plus the task completion sentinel.
            scores = logits[:START]
            scores[self.io.reserved] = -float("inf")
            token = int(mx.argmax(mx.concatenate([scores, logits[END : END + 1]])).item())
            if token == START:
                info["text_tokens"] = i + 2
                return "done"
            if token == self.io.stop:
                self._finish([])
                info["text_tokens"] = i + 2  # includes <think> and <|im_end|>
                return "text"
        info["text_tokens"] = limit + 1
        return "text_limit"

    def turn(self, images, state, prompt="", *, mode="auto", max_text=768, trace=None):
        """Run one observed turn. In auto mode the model selects its own route."""
        start = perf_counter()
        saved_position = self.position
        prior = [(c, c.offset) for c in self.cache if isinstance(c, KVCache)]
        info = {}
        compact = self.fast_decode and trace is None
        logits = self._prefill(images, state, prompt, info, compact)
        if trace is not None:
            trace(logits)
        route_start = perf_counter()
        supports = (
            logits
            if compact
            else mx.concatenate(
                [
                    logits[START:END],
                    logits[self.io.think : self.io.think + 1],
                    logits[END : END + 1],
                ]
            )
        )
        finite = mx.all(mx.isfinite(logits))
        choice = mx.argmax(supports).astype(mx.int32)
        mx.eval(finite, choice)
        if not finite.item():
            raise FloatingPointError("Non-finite first-token scores")
        first = int(choice.item())
        info["model_route"] = (
            "action" if first < 4096 else ("text" if first == 4096 else "done")
        )
        info["route"] = "action" if mode == "direct" else info["model_route"]
        if info["route"] == "text":
            info["route"] = self._generate_text(max_text, info)
            info["text_ms"] = elapsed(route_start)
        elif info["route"] == "action":
            if self.fast_decode:
                index = choice if first < 4096 else mx.argmax(supports[:4096]).astype(mx.int32)
                tokens = self._device_codes(index)
            else:
                tokens = [START + int(mx.argmax(logits[START:END]).item())]
                for _ in range(4):
                    scores = self._step([tokens[-1]], action_only=True)
                    token = int(mx.argmax(scores).item())
                    if not mx.isfinite(scores[token]).item():
                        raise FloatingPointError("Non-finite action score")
                    tokens.append(START + token)
            info["codes_ms"] = elapsed(route_start)
            finish_start = perf_counter()
            self._finish([tokens[-1]])
            for c, offset in prior:
                c.trim(c.offset - offset)
            self.position = saved_position
            info["close_ms"] = elapsed(finish_start)
            decode_start = perf_counter()
            block = self.io.decode(tokens)
            info["fsq_ms"] = elapsed(decode_start)
            info["tokens"] = tokens
            info["block"] = block.tolist()
            info["end_delta_mm"] = (block[-1].reshape(2, 10)[:, :3] * 1000).round(3).tolist()
        info["total_ms"] = elapsed(start)
        return info
