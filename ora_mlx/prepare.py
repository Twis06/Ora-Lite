# Ora-Lite | Offline MLX port for Apple Silicon.
"""Fetch and verify the pinned Ora Python source and policy sidecar files."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

LAB = Path(os.environ.get("ORALAB", Path.home() / ".cache/ora-lab"))
CODE = "a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da"
ASSETS = "88b958391af7f29bcbbd166727d104d45391b713"


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {path}")


def prepare():
    dest = LAB / "bf16"
    dest.mkdir(exist_ok=True, parents=True)
    repo = LAB / "Ora"
    git = ["git", "-C", str(repo)]
    if not repo.exists():
        with tempfile.TemporaryDirectory(dir=LAB) as tmp:
            checkout = Path(tmp) / "repo"
            subprocess.run(["git", "init", "-q", checkout], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    checkout,
                    "fetch",
                    "--depth",
                    "1",
                    "https://github.com/amazon-far/Ora.git",
                    CODE,
                ],
                check=True,
            )
            subprocess.run(["git", "-C", checkout, "checkout", "--detach", CODE], check=True)
            checkout.rename(repo)
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != CODE:
        raise ValueError("Different existing Ora checkout. Set ORALAB to an unused directory.")
    for name, digest in json.loads(Path(__file__).with_name("assets.json").read_text()).items():
        out = dest / name
        if out.exists():
            verify(out, digest)
            continue
        url = f"https://huggingface.co/Amazon-FAR/Ora-BF16/resolve/{ASSETS}/{name}"
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            path = Path(tmp) / name
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", path, url], check=True)
            verify(path, digest)
            path.replace(out)
    print("Ora checkout and assets verified", LAB)


if __name__ == "__main__":
    prepare()
