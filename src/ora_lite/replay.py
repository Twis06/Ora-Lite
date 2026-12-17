"""A10G benchmark for the two exact, separately distributed R10d archives."""

from __future__ import annotations

import hashlib
import os
import sys
import tarfile
import tempfile
from pathlib import Path
from time import perf_counter_ns

from .metrics import summarize

RUNTIME = "0d42b1fc80f5cec434bed55024617f8fce6f2bb0979f2e17971666946a41f3de"
INPUT = "93438282169373ff1bf79483e39ba91362a18e5dedba2170a584689468f1d19f"
CASES = ("fig5-left-blue-rim", "fig5-right-green-handle")


def extract(path, expected, root):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Unrecognized archive " + Path(path).name)
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:gz") as tf:
            tf.extractall(root, filter="data")


def collect(samples, engine=None):
    import numpy as np

    def load(name):
        return dict(np.load(samples / (name + ".npz"), allow_pickle=False))

    raw = {"schema": 1, "source": "R10d / captured A10G replay", "modes": {}}
    if engine:
        raw["source"] = (
            engine.torch.cuda.get_device_name(0)
            + " / fresh replay / torch "
            + str(engine.torch.__version__)
        )
    lights = {}
    for mode in ("shared", "known", "official"):
        official = mode == "official"
        gold = load(mode + "-gold")
        times = []
        saved = {}
        truth = {}
        cases = []
        for name in ["official"] if official else CASES:
            v = load(name)
            prompt = str(v["prompt"])
            h = int("right hand" in prompt.lower())
            mirror = np.array([1, -1 if h else 1, 1])
            cases.extend(
                (name, j, (rgb, state, prompt))
                for j, (rgb, state) in enumerate(zip(v["rgb"], v["state"]))
            )
            for i, j in enumerate(v["frame"]):
                truth[name, int(j)] = (h, mirror, v["target"][i], v["grip"][i])
        if engine:
            model = engine.start(mode == "known")
            sync = engine.torch.cuda.synchronize
            for _, _, obs in cases[:5]:
                model.raw(obs)
            sync()
            for iteration in range(1 if official else 6):
                for name, j, obs in cases:
                    t = perf_counter_ns()
                    if j == 0:
                        model.reset()
                    pred = model.raw(obs)
                    sync()
                    times.append((perf_counter_ns() - t) / 1e6)
                    if iteration == 0:
                        saved[name, j] = pred
                    else:
                        np.testing.assert_allclose(saved[name, j], pred, atol=3e-5)
            del model
        else:
            times = gold["times"].tolist()
        keys = list(zip(gold["groups"], gold["frames"]))
        if len(set(keys)) != len(keys) or set(keys) != set(truth):
            raise ValueError("Scoring frame mismatch")
        y = np.stack([saved[k] for k in keys]) if engine else gold["pred"]
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite prediction")
        np.testing.assert_array_equal(
            y[:, :, [9, 19]] > 0.5, gold["prior"][:, :, [9, 19]] > 0.5
        )
        dist = []
        blue = []
        closed = []
        correct = 0
        for (name, j), row in zip(keys, y):
            hand, sign, target, grip = truth[name, j]
            act = row.reshape(5, 2, 10)[:, hand]
            e = np.linalg.norm(act[:, :3] * 1000 * sign - target, axis=1)
            dist.extend(e)
            correct += int(((act[:, 9] > 0.5) == (grip > 0.5)).sum())
            if name == CASES[0]:
                blue.extend(e)
                closed.extend(e[grip > 0.5])

        def numbers(xs):
            return [round(float(x), 7) for x in sorted(xs)]

        raw["modes"][mode] = dict(
            ms=numbers(times),
            mm=numbers(dist),
            blue_mm=numbers(blue),
            blue_closed_mm=numbers(closed),
            grip_correct=correct,
        )
        lights[mode] = float(np.max(abs(y - gold["pred"])))
    return raw, lights


def replay(runtime, samples):
    """Run in a dedicated CLI process. The historical engine uses project-relative files."""
    with tempfile.TemporaryDirectory(prefix="oralite-") as tmp:
        root = Path(tmp)
        extract(runtime, RUNTIME, root)
        extract(samples, INPUT, root)
        original = Path.cwd()
        sys.path.insert(0, str(root / "ora-lite3-aws"))
        try:
            import infer_cloud as engine

            raw, delta = collect(root / "replay-set", engine)
            return dict(**summarize(raw), max_abs_output_difference=delta)
        finally:
            os.chdir(original)
            sys.path.pop(0)
