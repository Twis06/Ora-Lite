# Ora-Lite | Offline MLX port for Apple Silicon.
# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "huggingface-hub>=1.0", "safetensors", "numpy"]
# ///
"""Convert the published Ora policy to MLX with one matrix in memory at a time.

The default input is Amazon-FAR/Ora-FP8. --source also accepts the pinned BF16
checkpoint. Both use the same vision, tokenizer and model architecture.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import mlx.core as mx

DEFAULT_CACHE = Path.home() / ".cache" / "ora-mlx"
FP8_REVISION = "cc37182a6e944782cbc5cf7ae8285c9306c48510"
BF16_REVISION = "88b958391af7f29bcbbd166727d104d45391b713"
FP8_SHA = "85912ff233e3101fd32b92c773e9b238399a8637ac2651e601d552ccfa9c077c"
BF16_SHA = "0e2b03e6a19cdfa0ba7eb0df8831ab181622934b37a345f7688bdf3a9bad6884"
GROUP_SIZE = 64
BITS = 4

# Qwen3.5 uses 1 + weight in these RMSNorms only. linear_attn.norm is gated
# RMSNorm, whose multiplier is already stored directly.
OFFSET_NORMS = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    "model.norm.weight",
)


def source_path(cache: Path) -> Path:
    existing = cache / "FP8.safetensors"
    if existing.is_file():
        return existing
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id="Amazon-FAR/Ora-FP8", revision=FP8_REVISION, filename="model.safetensors"
        )
    )


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class TensorWriter:
    """Stream tensors sequentially, then backfill the safetensors JSON header."""

    HEADER = 192 * 1024 - 8
    TYPES = {mx.uint32: "U32", mx.bfloat16: "BF16", mx.float32: "F32"}

    def __init__(self, file):
        self.file = file
        self.file.seek(8 + self.HEADER)
        self.header = {}

    def add(self, key, value):
        if key in self.header:
            raise ValueError(f"Duplicate tensor {key}")
        value = mx.contiguous(value)
        mx.eval(value)
        start = self.file.tell() - (8 + self.HEADER)
        size = self.file.write(memoryview(value))
        if size != value.nbytes:
            raise OSError(f"Short write of {key}")
        self.header[key] = {
            "dtype": self.TYPES[value.dtype],
            "shape": value.shape,
            "data_offsets": [start, start + size],
        }

    def finish(self):
        data = json.dumps(self.header, separators=(",", ":")).encode()
        if len(data) > self.HEADER:
            raise ValueError("Safetensors index exceeds reserved space")
        self.file.seek(0)
        self.file.write(self.HEADER.to_bytes(8, "little"))
        self.file.write(data.ljust(self.HEADER, b" "))
        self.file.flush()


def convert_one(tensors, key, writer):
    value = tensors.pop(key)
    name = key.replace("model.language_model.", "model.")
    if value.dtype == mx.uint8:
        # Weight-only path in Ora's expand_row_weights. The w8a8 patch tensors
        # apply only when activations are also quantized to FP8.
        scale = tensors.pop(key.removesuffix(".weight") + ".row_scale")
        if scale.shape != (value.shape[0],):
            raise ValueError(f"Invalid row scales for {key}")
        value = (mx.from_fp8(value, mx.float32) * scale[:, None]).astype(mx.bfloat16)
    if value.ndim == 2:
        packed, scales, biases = mx.quantize(value, GROUP_SIZE, BITS)
        mx.eval(packed, scales, biases)
        prefix = name.removesuffix(".weight")
        writer.add(name, packed)
        writer.add(prefix + ".scales", scales)
        writer.add(prefix + ".biases", biases)
    else:
        if name.endswith(".conv1d.weight"):
            value = value.moveaxis(2, 1)
        elif name.endswith(OFFSET_NORMS):
            value = value + 1
        writer.add(name, value)


def convert(source: Path, cache: Path):
    """Only publish artifacts after the source hash and output layouts check out."""
    from safetensors import safe_open

    start = time.perf_counter()
    if source.resolve() in {
        (cache / name).resolve()
        for name in ("text.safetensors", "vision.safetensors", "conversion.json")
    }:
        raise ValueError("Use a separate path for the source checkpoint")
    print(f"Verifying {source}", flush=True)
    digest = sha256(source)
    if digest not in {FP8_SHA, BF16_SHA}:
        raise ValueError(f"Expected a pinned Ora FP8 or BF16 policy, got SHA256 {digest}")
    # mx.load is lazy. Pop each array after use to keep memory bounded even
    # when the full-precision source would exceed the Mac's unified memory.
    mx.set_cache_limit(160 * 2**20)
    tensors = mx.load(str(source))
    vkeys = sorted(k for k in tensors if k.startswith("model.visual."))
    keys = sorted(
        k
        for k in tensors
        if not k.startswith("model.visual.")
        and not k.endswith((".row_scale", ".w8a8_indices", ".w8a8_values"))
    )
    if len(vkeys) != 333 or len(keys) != 427:
        raise ValueError(f"Unexpected model layout ({len(vkeys)} vision, {len(keys)} text)")
    manifest = {
        "source": "Amazon-FAR/Ora-FP8" if digest == FP8_SHA else "Amazon-FAR/Ora-BF16",
        "revision": FP8_REVISION if digest == FP8_SHA else BF16_REVISION,
        "source_sha256": digest,
        "mlx": mx.__version__,
        "group_size": GROUP_SIZE,
        "bits": BITS,
        "quantization": "affine",
        "sha256": {},
    }
    for kind, entries in (("vision", vkeys), ("text", keys)):
        dest = cache / f"{kind}.safetensors"
        with NamedTemporaryFile(dir=cache, delete=False) as file:
            tmp = Path(file.name)
            try:
                writer = TensorWriter(file)
                for i, key in enumerate(entries, 1):
                    if kind == "vision":
                        writer.add(key, tensors.pop(key))
                    else:
                        convert_one(tensors, key, writer)
                    if i % 100 == 0 or i == len(entries):
                        print(
                            f"{kind}: {i}/{len(entries)} • {time.perf_counter() - start:.1f}s",
                            flush=True,
                        )
                writer.finish()
                with safe_open(str(tmp), framework="numpy") as saved:
                    if set(saved.keys()) != set(writer.header):
                        raise ValueError(f"Unexpected {kind} tensor layout")
                manifest["sha256"][dest.name] = sha256(tmp)
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
    with NamedTemporaryFile(dir=cache, mode="w", delete=False) as file:
        file.write(json.dumps(manifest, indent=2) + "\n")
    os.replace(file.name, cache / "conversion.json")
    print(
        f"Done in {time.perf_counter() - start:.1f}s, peak MLX {mx.get_peak_memory() / 2**30:.2f} GiB"
    )
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--source", type=Path, help="Existing official model.safetensors")
    args = parser.parse_args()
    cache = args.cache.expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    source = args.source.expanduser() if args.source else source_path(cache)
    convert(source, cache)


if __name__ == "__main__":
    main()
