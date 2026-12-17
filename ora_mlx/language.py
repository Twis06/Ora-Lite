# Ora-Lite | Offline MLX port for Apple Silicon.
"""Batch-one Ora decoder on MLX. Positions are explicit even during cached decoding."""

from contextvars import ContextVar
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs


class _InterleavedRoPE:
    """Use the same (time, height, width) phases for Q and K in all full layers."""

    def __init__(self, args):
        params = args.rope_parameters
        dim = int(args.head_dim * args.partial_rotary_factor)
        sections = params["mrope_section"]
        if (
            dim % 2
            or len(sections) != 3
            or sum(sections) != dim // 2
            or not params.get("mrope_interleaved", True)
            or params.get("type", "default") != "default"
        ):
            raise ValueError("Expected Qwen3.5 interleaved MRoPE with default frequencies")
        # Qwen3.5 assigns every third frequency to H or W within those
        # sections. T owns the remaining frequencies, including any tail.
        self.axes = mx.array(
            [i % 3 if i // 3 < sections[i % 3] else 0 for i in range(dim // 2)]
        )
        self.inv_freq = mx.array(
            [args.rope_theta ** (-i / dim) for i in range(0, dim, 2)], dtype=mx.float32
        )
        self.phases = ContextVar("ora_rotary_phases")

    def tables(self, positions, dtype):
        coords = mx.take(positions, self.axes, axis=0).T.astype(mx.float32)
        angles = coords * self.inv_freq
        return mx.cos(angles).astype(dtype), mx.sin(angles).astype(dtype)

    def __call__(self, x, *, offset=0):
        # MLX-LM passes the number of cached tokens as offset. A visual grid
        # spans fewer rotary positions than tokens, so use the caller's IDs.
        cos, sin = self.phases.get()
        half = cos.shape[-1]
        a, b, rest = mx.split(x, [half, 2 * half], axis=-1)
        return mx.concatenate([a * cos - b * sin, b * cos + a * sin, rest], axis=-1)


class OraLanguage(TextModel):
    """MLX-LM provides the gated delta layers, causal masking, KV and recurrent state."""

    def __init__(self, args: TextModelArgs):
        super().__init__(args)
        self._mrope = _InterleavedRoPE(args)
        for layer in self.layers:
            if not layer.is_linear:
                layer.self_attn.rope = self._mrope

    def embed(self, ids: mx.array) -> mx.array:
        return self.model.embed_tokens(ids)

    def forward(self, embeds, positions, cache, vocab_slice=None, thin=None, route_rows=None):
        """Run a prompt or continuation and return only the final logits.

        embeds: [1, T, hidden]. positions: [3, T] absolute MRoPE indices.
        cache: separate make_cache() result per session, updated in place.
        vocab_slice: optional (start, stop) for action-only continuation.
        """
        if embeds.ndim != 3 or embeds.shape[0] != 1 or embeds.shape[2] != self.args.hidden_size:
            raise ValueError("Expected embeddings [1, T, hidden_size]")
        if embeds.shape[1] == 0 or positions.shape != (3, embeds.shape[1]):
            raise ValueError("Expected nonempty absolute MRoPE positions [3, T]")
        if len(cache) != len(self.layers):
            raise ValueError("Cache must have one entry per layer")
        if vocab_slice is not None and not (
            0 <= vocab_slice[0] < vocab_slice[1] <= self.args.vocab_size
        ):
            raise ValueError("Invalid output vocabulary interval")

        tables = self._mrope.tables(positions, embeds.dtype)
        token = self._mrope.phases.set(tables)
        try:
            if thin is None:
                h = self.model(None, cache=cache, input_embeddings=embeds)[:, -1, :]
            else:
                # Single unpadded observation. Earlier layers see every token. Later
                # layers evaluate the selected positions only, with original MRoPE.
                split, indices = thin
                if not (0 < split < len(self.layers)) or embeds.shape[1] < 2:
                    raise ValueError("Invalid thinning request")
                h = embeds
                for i, (layer, state) in enumerate(zip(self.layers, cache, strict=True)):
                    if i == split:
                        h = h[:, indices]
                        self._mrope.phases.set(tuple(table[indices] for table in tables))
                    h = layer(h, mask=None if layer.is_linear else "causal", cache=state)
                h = self.model.norm(h[:, -1, :])
        finally:
            self._mrope.phases.reset(token)

        head = self.lm_head

        def project(rows):
            if not isinstance(head, nn.QuantizedLinear):
                return h @ head.weight[rows].T
            return mx.quantized_matmul(
                h,
                head.weight[rows],
                scales=head.scales[rows],
                biases=head.biases[rows],
                transpose=True,
                group_size=head.group_size,
                bits=head.bits,
                mode=head.mode,
            )

        if route_rows is not None:
            # 4096 action IDs, the think token, then the task-completion sentinel.
            start, end, think = route_rows
            if vocab_slice is not None or not (0 <= think < start < end < self.args.vocab_size):
                raise ValueError("Invalid routing vocabulary")
            active = project(slice(start, end + 1))
            logits = mx.concatenate(
                [active[:, :-1], project(slice(think, think + 1)), active[:, -1:]], axis=-1
            )
        elif vocab_slice is not None:
            logits = project(slice(*vocab_slice))
        else:
            logits = head(h)
        return logits[0].astype(mx.float32)


def load_language(path, config_path=None):
    """Load converted, sanitized MLX affine Q4 weights with strict key/shape checks."""
    path = Path(path).expanduser()
    if path.is_dir():
        path /= "text.safetensors"
    if config_path is None:
        config_path = path.with_name("config.json")
        if not config_path.is_file():
            config_path = Path.home() / ".cache/ora-lab/bf16/config.json"
    cfg = json.loads(Path(config_path).expanduser().read_text())["text_config"]
    args = TextModelArgs.from_dict(cfg)
    if args.tie_word_embeddings:
        raise ValueError("Ora expects separate input embeddings and LM head")
    expected = [
        "full_attention" if (i + 1) % args.full_attention_interval == 0 else "linear_attention"
        for i in range(args.num_hidden_layers)
    ]
    if cfg.get("layer_types", expected) != expected:
        raise ValueError("Unexpected hybrid attention layout")
    # MLX initializes lazily. Replace every parameter before materializing any
    # tensors to avoid allocating the 9B random full-precision model.
    model = OraLanguage(args)
    nn.quantize(model, group_size=64, bits=4)
    model.load_weights(str(path), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model
