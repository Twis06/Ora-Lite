# Ora-Lite | Offline MLX port for Apple Silicon.
"""Final-tile prefill shortcut for the final full-attention layer in OraLanguage.

All preceding layers and all final K/V entries are retained. No downstream layer
consumes the earlier final outputs, so only a tail needs to run Q, attention, O
and the MLP. A tile instead of one token keeps the tiled matrix kernel path.
"""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import scaled_dot_product_attention


class _LastBlock(nn.Module):
    def __init__(self, block, tile=96):
        super().__init__()
        self.block = block
        self.is_linear = False
        self.tile = tile

    def __call__(self, x, mask=None, cache=None):
        b, n, _ = x.shape
        if n <= self.tile or b != 1 or not isinstance(mask, str) or mask != "causal":
            return self.block(x, mask=mask, cache=cache)
        m = self.tile
        layer = self.block
        a = layer.self_attn
        normalized = layer.input_layernorm(x)
        # Every key and value remains available to subsequent tokens.
        shape = (b, n, a.num_key_value_heads, a.head_dim)
        k = a.k_norm(a.k_proj(normalized).reshape(shape)).transpose(0, 2, 1, 3)
        v = a.v_proj(normalized).reshape(shape).transpose(0, 2, 1, 3)
        k = a.rope(k)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        qg = a.q_proj(normalized[:, -m:]).reshape(b, m, a.num_attention_heads, -1)
        q, g = mx.split(qg, 2, axis=-1)
        q = a.q_norm(q).transpose(0, 2, 1, 3)
        phases = a.rope.phases
        mark = phases.set(tuple(table[-m:] for table in phases.get()))
        try:
            q = a.rope(q)
        finally:
            phases.reset(mark)
        # MLX causal masking aligns the right ends of query and key sequences.
        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=a.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, m, -1)
        h = x[:, -m:] + a.o_proj(out * mx.sigmoid(g.reshape(b, m, -1)))
        return h + layer.mlp(layer.post_attention_layernorm(h))


def install(lm, *, tile=96):
    """Install after loading weights. Only use with last-token-logit inference."""
    last = lm.model.layers[-1]
    if isinstance(last, _LastBlock):
        last = last.block
    if last.is_linear or not hasattr(last.self_attn.rope, "phases") or tile < 1:
        raise ValueError("Expected a final Ora MRoPE attention layer and positive tile length")
    lm.model.layers[-1] = _LastBlock(last, tile)
    lm.model.layers[-1].eval()
    return lm
